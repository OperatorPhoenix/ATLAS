"""
transform_exact.py — frontier #3, the EXACT NATIVE read of the q->answer transform. NO ablation.

Method correction: the ablation 'causal confirmation' was field-standard (zero a pool, watch argmax) and
its 'distributed/no-lookup' negative is the ablation SHADOW. The native object is the EXACT additive decomposition:
every logit = the sum of each component's write through ln_f (residual -> 0 BY CONSTRUCTION). The model is
deterministic, so the transform is EXACTLY knowable. Read it, don't poke it.

Per cell (parity, q): decode each component's TOTAL write {embed, L0 heads, mlp0, L1 heads, mlp1, biases} -> the token
it pushes, and its EXACT contribution to the answer logit via the native `dla_dir_through_lnf`. GATE-R: the contributions
SUM to the logit. Then read mlp0's transform across q (even -> succ(q)? odd -> T[q]?) directly off the exact write.
Native readers only (`dla_dir_through_lnf`, `decode_direction_to_tokens`, `ln_forward`); gpt2-shaped saved model.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import dla_dir_through_lnf, decode_direction_to_tokens           # noqa: E402  NATIVE exact-trace primitives
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = spec["table"]; K = cfg.vocab_size
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
D = cfg.n_embd; NH = cfg.n_head; DH = D // NH; POS = task.POS
gamma = m.transformer.ln_f.weight.detach().double(); beta = m.transformer.ln_f.bias.detach().double()
U = m.lm_head.weight.detach().double()
WO = {L: m.transformer.h[L].attn.c_proj.weight.detach().double() for L in (0, 1)}     # [d_model,d_model] Conv1D
def inp(a, q): return torch.tensor([[a, 0, 0, 0, q]])

def exact_components(a, q):
    """Capture every component's WRITE to the residual at the query position (pos 4), exactly."""
    cap = {}
    hk = [m.transformer.h[0].register_forward_pre_hook(lambda mod, ar: cap.__setitem__("embed", ar[0][0, POS].detach().double()))]
    for L in (0, 1):
        hk.append(m.transformer.h[L].attn.c_proj.register_forward_pre_hook(
            lambda mod, ar, L=L: cap.__setitem__(f"z{L}", ar[0][0, POS].detach().double())))     # attn c_proj input (per-head z)
        hk.append(m.transformer.h[L].mlp.register_forward_hook(
            lambda mod, ip, o, L=L: cap.__setitem__(f"mlp{L}", o[0, POS].detach().double())))     # mlp write
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("residf", ar[0][0, POS].detach().double())))
    with torch.no_grad():
        lg = m(inp(a, q)).logits[0, POS].double()
    for h in hk:
        h.remove()
    comp = {"embed": cap["embed"]}
    for L in (0, 1):
        for h in range(NH):
            sl = slice(h * DH, (h + 1) * DH)
            comp[f"L{L}h{h}"] = cap[f"z{L}"][sl] @ WO[L][sl, :]                                    # exact per-head OV write
        comp[f"L{L}_attnbias"] = m.transformer.h[L].attn.c_proj.bias.detach().double()             # the attn c_proj bias (was missing -> GATE-R gap)
        comp[f"mlp{L}"] = cap[f"mlp{L}"]
    sigma = float((cap["residf"] - cap["residf"].mean()).pow(2).mean().add(1e-5).sqrt())
    return comp, sigma, lg

def decode_tok(w, top=1):
    return [int(t) for t, _ in decode_direction_to_tokens(np.asarray(w), U.numpy(), topk=top, ln_gain=gamma.numpy())]

# ---- per-cell exact decomposition: contribution + write-decode of every component; GATE-R on the answer logit ----
order = ["embed", "L0h0", "L0h1", "L0h2", "L0h3", "L0_attnbias", "mlp0",
         "L1h0", "L1h1", "L1h2", "L1h3", "L1_attnbias", "mlp1"]
print(f"T = {T}  | EXACT additive decomposition of the answer logit (NO ablation); decode each component's write.")
print(f"  per cell: the component CONTRIBUTIONS to logit[answer] (GATE-R sum == logit) + each component's decoded token.\n")
gate_max = 0.0; mlp0_decode = {}; cells = [(a, q) for a in (0, 1) for q in range(K)]
rows = []
for (a, q) in cells:
    comp, sigma, lg = exact_components(a, q); tok = ans(a, q)
    contribs = {c: dla_dir_through_lnf(comp[c], gamma, sigma, U[tok]) for c in order}
    bias_c = float(beta @ U[tok])
    recon = sum(contribs.values()) + bias_c                                  # GATE-R: == logit[answer] - mean term
    raw = float(lg[tok]); gate = abs(recon - raw); gate_max = max(gate_max, gate)
    mlp0_decode[(a, q)] = decode_tok(comp["mlp0"], top=2)
    top3 = sorted(contribs.items(), key=lambda kv: -kv[1])[:3]
    rows.append({"a": a, "q": q, "answer": tok, "mlp0_writes": mlp0_decode[(a, q)],
                 "mlp1_writes": decode_tok(comp["mlp1"], 2), "top3_contrib": [(c, round(v, 2)) for c, v in top3]})
    print(f"  {('e' if a%2==0 else 'o')+'q'+str(q):>5}->{tok}: mlp0 writes {mlp0_decode[(a,q)]}  mlp1 writes {decode_tok(comp['mlp1'],2)}  "
          f"| top-3 contrib {[(c, round(v,2)) for c,v in top3]}")
print(f"\nGATE-R (exact sum reconstructs logit[answer]): max |recon - logit| = {gate_max:.1e} (-> 0 by construction)")

# ---- THE TRANSFORM, read EXACTLY off mlp0's write: even -> succ(q)? odd -> T[q]? ----
print(f"\n=== THE q->ANSWER TRANSFORM, read EXACTLY off mlp0's total write (no ablation) ===")
print(f"  {'q':>2} | {'even: mlp0 writes':>18} {'want succ':>9} {'ok':>3} | {'odd: mlp0 writes':>17} {'want T':>7} {'ok':>3}")
ev_ok = od_ok = 0
for q in range(K):
    ew = mlp0_decode[(0, q)][0]; ow = mlp0_decode[(1, q)][0]
    es = (q + 1) % K; ot = T[q]
    ev_ok += (ew == es); od_ok += (ow == ot)
    print(f"  {q:>2} | {str(mlp0_decode[(0,q)]):>18} {es:>9} {'Y' if ew==es else '.':>3} | "
          f"{str(mlp0_decode[(1,q)]):>17} {ot:>7} {'Y' if ow==ot else '.':>3}")
print(f"\n  mlp0's top-decoded write == the answer token:  even/succ {ev_ok}/8 ;  odd/T {od_ok}/8")

# ---- THE MECHANISM: mlp0 = CANDIDATE GENERATOR (writes BOTH succ(q) & T[q], parity-blind); mlp1+parity = SELECTOR ----
# Exact test: each component's contribution to logit[succ(q)] and logit[T[q]], for EVEN vs ODD input. If mlp0 is the
# candidate generator its contributions to s AND t are ~parity-INVARIANT (it doesn't know the parity); if mlp1 is the
# selector its s/t contributions FLIP with parity (boost s when even, t when odd). Exact (dla_dir_through_lnf), no ablation.
print(f"\n=== MECHANISM: mlp0 = candidate-generator (parity-BLIND, writes both succ & T) ; mlp1+parity = SELECTOR ===")
print(f"  per q: each component's EXACT contribution to logit[succ] and logit[T], EVEN/ODD input")
print(f"  {'q':>2} {'s':>2} {'t':>2} | {'mlp0->s e/o':>13} {'mlp0->t e/o':>13} | {'mlp1->s e/o':>13} {'mlp1->t e/o':>13}")
mech = []
m0_inv = []; m1_flip = []
for q in range(K):
    s = (q + 1) % K; t = T[q]
    ce, sige, _ = exact_components(0, q); co, sigo, _ = exact_components(1, q)
    def C(comp, sig, tok, key): return dla_dir_through_lnf(comp[key], gamma, sig, U[tok])
    m0se, m0so = C(ce, sige, s, "mlp0"), C(co, sigo, s, "mlp0")
    m0te, m0to = C(ce, sige, t, "mlp0"), C(co, sigo, t, "mlp0")
    m1se, m1so = C(ce, sige, s, "mlp1"), C(co, sigo, s, "mlp1")
    m1te, m1to = C(ce, sige, t, "mlp1"), C(co, sigo, t, "mlp1")
    deg = " (s==t)" if s == t else ""
    print(f"  {q:>2} {s:>2} {t:>2} | {m0se:+6.1f}/{m0so:+6.1f} {m0te:+6.1f}/{m0to:+6.1f} | "
          f"{m1se:+6.1f}/{m1so:+6.1f} {m1te:+6.1f}/{m1to:+6.1f}{deg}")
    if s != t:
        m0_inv.append((abs(m0se - m0so) + abs(m0te - m0to)) / 2)                 # mlp0 parity-invariance (small = blind)
        m1_flip.append(((m1se - m1te) - (m1so - m1to)) / 2)                       # mlp1 selector flip (large + = selects s for even, t for odd)
    mech.append({"q": q, "s": s, "t": t, "mlp0_s": [m0se, m0so], "mlp0_t": [m0te, m0to],
                 "mlp1_s": [m1se, m1so], "mlp1_t": [m1te, m1to]})
print(f"\n  mlp0 parity-invariance (mean |even-odd| of its s,t contributions): {np.mean(m0_inv):.2f}  (small => candidate-generator is parity-BLIND)")
print(f"  mlp1 selector-flip   (mean [(s-t)_even - (s-t)_odd]/2):           {np.mean(m1_flip):+.2f}  (large + => mlp1 SELECTS succ for even, T for odd)")

json.dump({"T": T, "rows": rows, "gate_r_max": gate_max, "mechanism": mech,
           "mlp0_parity_invariance": float(np.mean(m0_inv)), "mlp1_selector_flip": float(np.mean(m1_flip)),
           "mlp0_decode": {f"{a},{q}": mlp0_decode[(a, q)] for a, q in cells}},
          open(os.path.join(HERE, "transform_exact.json"), "w"), indent=1)
print(f"\nwrote transform_exact.json")
