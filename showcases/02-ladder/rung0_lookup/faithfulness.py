"""
faithfulness.py — frontier #1, the FAITHFULNESS LAW (the scale-unblocker), with the exact equation as ORACLE.

At gpt2 scale we will NOT have the exact equation — only CHEAP reads (the additive DLA / attribution). So the load-bearing
question: when does the ADDITIVE read (σ-fixed, direct-path) equal the CAUSAL effect (the real margin change when the
component is removed — σ moves AND downstream propagates), and what PREDICTS the gap? On the tiny model BOTH are exact, so
we can derive the law and the predictor, then carry the predictor up.

For the selection margin m(a,q) = logit[answer] - logit[other-candidate], per component C:
  additive[C] = dla_dir_through_lnf(C's write, ..., U[ans]-U[comp])         (the cheap read; σ held fixed; direct path)
  causal[C]   = m(full) - m(C zero-ablated, re-forwarded)                    (the truth; σ moves + downstream propagates)
  predictors  = ln_shadow_factor(C)  +  a CO-CARRY index (does removing C get compensated downstream?)
THE LAW: additive ≈ causal for an LN-faithful, non-co-carried writer; additive OVERSTATES for LN-shadow (σ-inflating) and
co-carried/selector components — the LN-shadow factor + co-carry predict the gap. Grain-dependent (component vs neuron).
Also folds the LEAK-CAUSE: the L1 head's exact contribution at q=2 across a (why a in {0,4}). float64 = exact.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import dla_dir_through_lnf, ln_shadow_factor                       # noqa: E402
from native_compiler import recon_forward                                         # noqa: E402  (the from-weights carve-out)
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG); m = m.double().eval()                        # double for the from-weights carve-out
T = spec["table"]; K = cfg.vocab_size; POS = task.POS
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
def comp(a, q): return T[q] if a % 2 == 0 else (q + 1) % K
D = cfg.n_embd; NH = cfg.n_head; DH = D // NH; L = cfg.n_layer
gamma = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double()
WO = {i: m.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(L)}
COMPS = [f"L{i}h{h}" for i in range(L) for h in range(NH)] + ["mlp0", "mlp1"]

def inp(a, q): return torch.tensor([[a, 0, 0, 0, q]])

def margin_and_writes(a, q):
    """Clean forward: the margin + each component's write at POS + the final-LN sigma + resid (for LN-shadow)."""
    cap = {}
    hk = []
    for i in range(L):
        hk.append(m.transformer.h[i].attn.c_proj.register_forward_pre_hook(
            lambda mod, ar, i=i: cap.__setitem__(f"z{i}", ar[0][0, POS].detach().double())))
        hk.append(m.transformer.h[i].mlp.register_forward_hook(
            lambda mod, ip, o, i=i: cap.__setitem__(f"mlp{i}", o[0, POS].detach().double())))
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("rf", ar[0][0, POS].detach().double())))
    with torch.no_grad():
        lg = m(inp(a, q)).logits[0, POS].double()
    for h in hk:
        h.remove()
    sig = float((cap["rf"] - cap["rf"].mean()).pow(2).mean().add(1e-5).sqrt())
    writes = {}
    for i in range(L):
        for h in range(NH):
            sl = slice(h * DH, (h + 1) * DH); writes[f"L{i}h{h}"] = cap[f"z{i}"][sl] @ WO[i][sl, :]
        writes[f"mlp{i}"] = cap[f"mlp{i}"]
    return float(lg[ans(a, q)] - lg[comp(a, q)]), writes, sig, cap["rf"].numpy()

def causal_zero(a, q, C):
    """The CAUSAL effect of C at the read position: the from-weights carve-out (recon_forward), no hook (σ moves + downstream propagates)."""
    key = ("mlp", int(C[3:])) if C.startswith("mlp") else ("h", int(C[1]), int(C[3]))
    lg = recon_forward(m, [a, 0, 0, 0, q], remove={key}, remove_pos=POS)[0][POS]
    return float(lg[ans(a, q)] - lg[comp(a, q)])

# ---- (A) component grain: additive (cheap) vs causal (truth), with predictors, over all cells ----
print(f"T = {T}\n=== (A) FAITHFULNESS at the COMPONENT grain: additive (DLA) vs causal (zero-ablate re-forward) ===")
rows = []
for a in range(2):                                                      # parity reps for the law (a=0 even, a=1 odd)
    for q in range(K):
        if ans(a, q) == comp(a, q):
            continue
        m_full, W, sig, rf = margin_and_writes(a, q)
        d = (U[ans(a, q)] - U[comp(a, q)])
        rn = float(np.linalg.norm(rf))
        for C in COMPS:
            add = dla_dir_through_lnf(W[C], gamma, sig, d)
            cau = m_full - causal_zero(a, q, C)
            lns = ln_shadow_factor(rf, W[C].numpy(), gamma.numpy())
            nf = float(np.linalg.norm(W[C].numpy())) / rn                # the component's magnitude as a fraction of the residual (σ-rescaling proxy)
            rows.append({"cell": f"{'e' if a%2==0 else 'o'}q{q}", "C": C, "add": add, "cau": cau, "lnsh": lns, "nf": nf})
add = np.array([r["add"] for r in rows]); cau = np.array([r["cau"] for r in rows]); lns = np.array([r["lnsh"] for r in rows])
nf = np.array([r["nf"] for r in rows]); gap = np.abs(add - cau)
print(f"  overall corr(additive, causal) over {len(rows)} (cell,component) pairs = {np.corrcoef(add, cau)[0,1]:+.3f}")
print(f"  the GAP |additive - causal| vs predictors:  corr(gap, 1-LN_shadow) = {np.corrcoef(gap, 1-lns)[0,1]:+.3f}  "
      f"| corr(gap, component magnitude / |residual|) = {np.corrcoef(gap, nf)[0,1]:+.3f}  <- the σ-rescaling predictor")
# split by LN-shadow: faithful (lnsh high) vs shadow (lnsh low)
faith = lns > 0.6; print(f"  LN-FAITHFUL components (shadow>0.6, n={faith.sum()}): corr(add,cau) = {np.corrcoef(add[faith], cau[faith])[0,1]:+.3f}, mean gap {gap[faith].mean():.2f}")
print(f"  LN-SHADOW   components (shadow<=0.6, n={(~faith).sum()}): corr(add,cau) = {np.corrcoef(add[~faith], cau[~faith])[0,1]:+.3f}, mean gap {gap[~faith].mean():.2f}")
# the biggest additive-overstaters (co-carried / selector): big additive, small causal
overs = sorted(rows, key=lambda r: -(abs(r["add"]) - abs(r["cau"])))[:6]
print(f"  TOP additive-OVERSTATERS (big additive, small causal = co-carried/selector — the NOTE-8 trap):")
for r in overs:
    print(f"    {r['cell']:>4} {r['C']:>5}: additive {r['add']:+6.1f}  causal {r['cau']:+6.1f}  (LN-shadow {r['lnsh']:.2f})")

# ---- (B) neuron grain inside mlp0/mlp1: additive vs single-kill, PR predictor (the directional result -> a law) ----
from exact_atlas import neuron_decompose, participation_ratio
print(f"\n=== (B) FAITHFULNESS at the NEURON grain (mlp0/mlp1): additive vs single-kill, predicted by PARTICIPATION RATIO ===")
def neuron_faith(a, q, Li):
    m_full, W, sig, rf = margin_and_writes(a, q); d = (U[ans(a, q)] - U[comp(a, q)])
    mlp = m.transformer.h[Li].mlp
    cap = {}; h0 = mlp.c_fc.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("c", ar[0][0, POS].detach().double()))
    with torch.no_grad():
        m(inp(a, q))
    h0.remove()
    nd = neuron_decompose(cap["c"], mlp.c_fc.weight.detach().double(), mlp.c_fc.bias.detach().double(), mlp.act,
                          mlp.c_proj.weight.detach().double(), mlp.c_proj.bias.detach().double(), gamma, sig, d, d)
    add_n = nd["contrib"].numpy()                                       # per-neuron additive
    cau_n = np.zeros(len(add_n))
    base = m_full
    for j in range(len(add_n)):                                        # single-kill causal per neuron — the read-position carve-out, no hook
        lg = recon_forward(m, [a, 0, 0, 0, q], remove={("neuron", Li, j)}, remove_pos=POS)[0][POS]
        cau_n[j] = base - float(lg[ans(a, q)] - lg[comp(a, q)])
    return participation_ratio(add_n), float(np.corrcoef(add_n, cau_n)[0, 1])
for Li, nm in [(0, "mlp0 (generator)"), (1, "mlp1 (selector)")]:
    prs = []; cors = []
    for a in range(2):
        for q in (0, 2, 5):                                            # a spread incl. the fragile q=2
            if ans(a, q) == comp(a, q):
                continue
            pr, c = neuron_faith(a, q, Li); prs.append(pr); cors.append(c)
    print(f"  {nm}: mean PR {np.mean(prs):.1f}, mean corr(additive, single-kill) {np.mean(cors):+.2f}  "
          f"({'CONCENTRATED -> additive faithful' if np.mean(prs) < 20 else 'SPREAD -> additive misleading'})")

# ---- (C) the LEAK-CAUSE, exact: the L1 head's contribution at q=2 across a (why a in {0,4}) ----
print(f"\n=== (C) LEAK-CAUSE (exact): each component's contribution to the (succ=3 vs leak=1) margin at q=2, by a ===")
print(f"  {'a':>2} {'margin':>7} | " + " ".join(f"{C:>6}" for C in ["L1h0", "L1h1", "L1h2", "L1h3", "mlp0", "mlp1"]))
for a in range(K):
    if ans(a, 2) == comp(a, 2):
        continue
    m_full, W, sig, rf = margin_and_writes(a, 2); d = (U[ans(a, 2)] - U[comp(a, 2)])
    cs = {C: dla_dir_through_lnf(W[C], gamma, sig, d) for C in ["L1h0", "L1h1", "L1h2", "L1h3", "mlp0", "mlp1"]}
    print(f"  {a:>2} {m_full:>+7.1f} | " + " ".join(f"{cs[C]:>+6.1f}" for C in ["L1h0", "L1h1", "L1h2", "L1h3", "mlp0", "mlp1"]))

json.dump({"component_rows": rows}, open(os.path.join(HERE, "faithfulness.json"), "w"), indent=1)
print(f"\nwrote faithfulness.json")
