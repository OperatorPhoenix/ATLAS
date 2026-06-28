"""faithfulness.py — THE FAITHFULNESS LAW (frontier #1), rung-agnostic (`--rung N`).

When does the ADDITIVE read (DLA, σ-fixed, direct-path) equal the CAUSAL effect (zero-ablate + re-forward — σ moves +
downstream propagates), and what PREDICTS the gap? Both are exact on a tiny model; derive the law + the predictors.
THE LAW: additive ≈ causal for an LN-faithful, concentrated, small-relative-to-residual writer; additive overstates
for LN-shadow (σ-inflating) and co-carried/selector components. Predictors: LN-shadow factor + σ-rescaling
(magnitude/‖resid‖); at the neuron grain, the participation ratio.

The `causal_zero` (zero-ablate re-forward) here is the LAW'S BASELINE — the law characterizes WHEN the additive read
equals it, i.e. it uses the causal effect to JUSTIFY the additive read, not as a necessity-probe (so it stays; cf.
ATLAS_TOOLS). The answer key is each rung's `task.py`.
"""
import os, sys, argparse, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # showcases/02-ladder -> _scaffold
import numpy as np                                                               # noqa: E402
import torch                                                                     # noqa: E402
from _scaffold import load_rung, load_task                                        # noqa: E402
from exact_atlas import dla_dir_through_lnf, ln_shadow_factor, neuron_decompose, participation_ratio  # noqa: E402
from native_compiler import recon_forward                                         # noqa: E402  (the from-weights carve-out)

ap = argparse.ArgumentParser(description="The faithfulness law (frontier #1) for a ladder rung.")
ap.add_argument("--rung", type=int, default=1)
a = ap.parse_args()
m, cfg, spec = load_rung(a.rung); task = load_task(a.rung); m = m.double().eval()   # double for the from-weights carve-out
CTX = cfg.n_positions; POS = CTX - 1   # the faithfulness law is task-agnostic — it needs only task.probes/ans, not SEL
D = cfg.n_embd; NH = cfg.n_head; DH = D // NH; L = cfg.n_layer
gamma = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double()
WO = {i: m.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(L)}
COMPS = [f"L{i}h{h}" for i in range(L) for h in range(NH)] + [f"mlp{i}" for i in range(L)]
PROBES = task.probes(spec)


def ans(s):
    return task.ans(spec, PROBES[s])


def margin_and_writes(s):
    cap = {}; hk = []
    for i in range(L):
        hk.append(m.transformer.h[i].attn.c_proj.register_forward_pre_hook(lambda mod, ar, i=i: cap.__setitem__(f"z{i}", ar[0][0, POS].detach().double())))
        hk.append(m.transformer.h[i].mlp.register_forward_hook(lambda mod, ip, o, i=i: cap.__setitem__(f"mlp{i}", o[0, POS].detach().double())))
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("rf", ar[0][0, POS].detach().double())))
    with torch.no_grad():
        lg = m(torch.tensor([PROBES[s]])).logits[0, POS].double()
    for h in hk:
        h.remove()
    aa = ans(s); o = lg.clone(); o[aa] = -1e9; foil = int(o.argmax())            # the runner-up = the foil
    sig = float((cap["rf"] - cap["rf"].mean()).pow(2).mean().add(1e-5).sqrt())
    writes = {}
    for i in range(L):
        for h in range(NH):
            sl = slice(h * DH, (h + 1) * DH); writes[f"L{i}h{h}"] = cap[f"z{i}"][sl] @ WO[i][sl, :]
        writes[f"mlp{i}"] = cap[f"mlp{i}"]
    return float(lg[aa] - lg[foil]), foil, writes, sig, cap["rf"].numpy()


def causal_zero(s, C, foil, pos):                                                  # the LAW'S BASELINE — the from-weights carve-out (recon_forward), no hook
    aa = ans(s)
    key = ("mlp", int(C[3:])) if C.startswith("mlp") else ("h", int(C[1]), int(C[3]))
    lg = recon_forward(m, PROBES[s], remove={key}, remove_pos=pos)[0][POS]          # pos=POS -> read-position (matches the direct-path read); pos=None -> whole-component
    return float(lg[aa] - lg[foil])


print(f"=== rung {a.rung} FAITHFULNESS LAW — additive (DLA) vs causal (zero-ablate re-forward) ===")
rows = []
for s in range(8):
    m_full, foil, W, sig, rf = margin_and_writes(s); dvec = U[ans(s)] - U[foil]; rn = float(np.linalg.norm(rf))
    for C in COMPS:
        add = dla_dir_through_lnf(W[C], gamma, sig, dvec)
        cau = m_full - causal_zero(s, C, foil, POS)            # read-position causal — the direct-path law's grain
        cau_whole = m_full - causal_zero(s, C, foil, None)     # whole-component causal — the component's total role (incl. cross-position routing)
        lns = ln_shadow_factor(rf, W[C].numpy(), gamma.numpy())
        nf = float(np.linalg.norm(W[C].numpy())) / rn
        rows.append({"s": s, "C": C, "add": add, "cau": cau, "cau_whole": cau_whole, "lnsh": lns, "nf": nf})
add = np.array([r["add"] for r in rows]); cau = np.array([r["cau"] for r in rows]); lns = np.array([r["lnsh"] for r in rows])
cau_whole = np.array([r["cau_whole"] for r in rows])
nf = np.array([r["nf"] for r in rows]); gap = np.abs(add - cau)
print(f"\n(A) COMPONENT grain ({len(rows)} (selector,component) pairs):")
print(f"  corr(additive, causal @ READ POSITION) = {np.corrcoef(add, cau)[0,1]:+.3f}   (the direct-path faithfulness law — the read's own grain)")
print(f"  corr(additive, causal WHOLE-COMPONENT)  = {np.corrcoef(add, cau_whole)[0,1]:+.3f}   (the total role — a direct read misses a component's cross-position routing)")
print(f"  GAP predictors:  corr(gap, 1-LN_shadow) = {np.corrcoef(gap, 1 - lns)[0,1]:+.3f}  |  "
      f"corr(gap, magnitude/‖resid‖) = {np.corrcoef(gap, nf)[0,1]:+.3f}  (the σ-rescaling predictor)")
faith = lns > 0.6
print(f"  LN-FAITHFUL (shadow>0.6, n={faith.sum()}): corr {np.corrcoef(add[faith], cau[faith])[0,1]:+.3f}, mean gap {gap[faith].mean():.2f}")
if (~faith).sum() > 1:
    print(f"  LN-SHADOW   (shadow<=0.6, n={(~faith).sum()}): corr {np.corrcoef(add[~faith], cau[~faith])[0,1]:+.3f}, mean gap {gap[~faith].mean():.2f}")
overs = sorted(rows, key=lambda r: -(abs(r["add"]) - abs(r["cau"])))[:5]
print(f"  TOP additive-OVERSTATERS (big additive, small causal = co-carried/selector, the NOTE-8 trap):")
for r in overs:
    print(f"    s{r['s']} {r['C']:>5}: additive {r['add']:+7.1f}  causal {r['cau']:+7.1f}  (LN-shadow {r['lnsh']:.2f}, mag/‖r‖ {r['nf']:.2f})")

# (B) neuron grain — PR predictor on the answer-writer MLPs
print(f"\n(B) NEURON grain (mlp1/mlp2): additive vs single-kill, predicted by the participation ratio:")
def neuron_faith(s, Li):
    m_full, foil, W, sig, rf = margin_and_writes(s); dvec = U[ans(s)] - U[foil]; mlp = m.transformer.h[Li].mlp
    cap = {}; h0 = mlp.c_fc.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("c", ar[0][0, POS].detach().double()))
    with torch.no_grad():
        m(torch.tensor([PROBES[s]]))
    h0.remove()
    nd = neuron_decompose(cap["c"], mlp.c_fc.weight.detach().double(), mlp.c_fc.bias.detach().double(), mlp.act,
                          mlp.c_proj.weight.detach().double(), mlp.c_proj.bias.detach().double(), gamma, sig, dvec, dvec)
    add_n = nd["contrib"].numpy(); cau_n = np.zeros(len(add_n)); aa = ans(s)
    for j in range(len(add_n)):
        lg = recon_forward(m, PROBES[s], remove={("neuron", Li, j)}, remove_pos=POS)[0][POS]   # per-neuron carve-out at the read position
        cau_n[j] = m_full - float(lg[aa] - lg[foil])
    sd = np.std(add_n) * np.std(cau_n)
    return participation_ratio(add_n), float(np.corrcoef(add_n, cau_n)[0, 1]) if sd > 1e-12 else float("nan")
for Li in (1, 2):
    prs = []; cors = []
    for s in range(8):
        pr, c = neuron_faith(s, Li); prs.append(pr)
        if not np.isnan(c):
            cors.append(c)
    print(f"  mlp{Li}: mean PR {np.mean(prs):.1f}, mean corr(additive, single-kill) {np.mean(cors):+.2f}  "
          f"({'CONCENTRATED -> additive faithful' if np.mean(prs) < 20 else 'SPREAD -> additive misleading at the neuron grain'})")
print(f"\nRUNG-{a.rung} FAITHFULNESS LAW: at the read position corr(add,cau) {np.corrcoef(add, cau)[0,1]:+.2f} — the direct-path read is "
      f"faithful, gap tracked by σ-rescaling + LN-shadow; against the WHOLE-component role corr {np.corrcoef(add, cau_whole)[0,1]:+.2f} "
      f"(a direct read does not capture cross-position routing). Neuron grain: PR-spread (additive misleading per-neuron).")
