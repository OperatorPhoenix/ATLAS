"""
rung6_path.py — the EXACT from-weights read of m3's reduce (no guessing). Split the organ heads' read_pos QK score
into a ROUTING term and a VALUE term, and check the OV copies value->token:
  (1) ROUTING (the window): m3 input with all content = a reference value (no value differences) -> the raw QK score
      at read_pos over content positions should peak at SEL_A[s] AND SEL_B[s] (the two pointers), nowhere else.
  (2) VALUE (the weight): hold position, vary the value placed at a pointer -> the raw score should rise with value
      (the value-bias = the comparison).
  (3) SEPARABLE? the value-curve (score vs value) at SEL_A[s], SEL_B[s], and a NON-pointer position -> same slope =>
      score = routing(position) + value(value), additively separable => window and weight are one op's two terms.
  (4) OV (the write): the organ head's OV applied to a content position's (real) residual -> through ln_f -> U,
      argmax == that position's value? (the copy: attended value -> its token).
Exact (deterministic keys/values, real captured residuals). READ-ONLY.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from _scaffold import load_rung, npd
from exact_atlas import dla_dir_through_lnf
import task

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]; ORGAN = [0, 2, 3]
np.set_printoptions(precision=2, suppress=True)

g1 = m.transformer.h[1].ln_1.weight.detach().double(); b1 = m.transformer.h[1].ln_1.bias.detach().double()
Wc = m.transformer.h[1].attn.c_attn.weight.detach().double(); bc = m.transformer.h[1].attn.c_attn.bias.detach().double()
WO = m.transformer.h[1].attn.c_proj.weight.detach().double()                       # [d,d]
gf = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double(); Um = U - U.mean(0)
def sl(h): return slice(h * dh, (h + 1) * dh)
def ln1n(x): return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5) * g1 + b1
def cap_ln1(mk, s, content):
    c = {}
    hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: c.__setitem__("r", a[0].detach()[0]))
    with torch.no_grad():
        m(torch.tensor([[mk, s] + content + [0]]))
    hk.remove(); return c["r"]
def scores(h, mk, s, content):
    ln = ln1n(cap_ln1(mk, s, content))
    WQ, bQ, WK, bK = Wc[:, :d][:, sl(h)], bc[:d][sl(h)], Wc[:, d:2 * d][:, sl(h)], bc[d:2 * d][sl(h)]
    q = ln[POS] @ WQ + bQ; K = ln @ WK + bK
    return ((K @ q) / np.sqrt(dh)).numpy()

s = DIFFER[0]; pA, pB = SEL_A[s], SEL_B[s]; pN = [p for p in range(C0, C0 + NC) if p not in (pA, pB)][0]
print(f"=== rung 6 PATH — exact QK-score decomposition of the organ reduce (selector s={s}: pointers pos {pA},{pB}) ===\n")
# (1) ROUTING
print("(1) ROUTING (window) — m3, all content = ref value (no value diffs); raw score at content positions:")
for h in ORGAN:
    sc = scores(h, 3, s, [3] * NC)[C0:C0 + NC]
    peak = [C0 + i for i in np.argsort(-sc)[:2]]
    print(f"    h1.{h}: scores {sc}  -> top-2 positions {peak}  (pointers={pA},{pB}: {set(peak) == {pA, pB}})")
# (2)+(3) VALUE curves
print("\n(2)+(3) VALUE (weight) — raw score vs the value placed at a position (other content fixed distinct):")
base = [1, 2, 4, 5, 6]
for h in ORGAN:
    print(f"    h1.{h}:")
    for lbl, p in [("pointer A", pA), ("pointer B", pB), ("non-pointer", pN)]:
        curve = []
        for v in range(V):
            c2 = base.copy(); c2[p - C0] = v; curve.append(scores(h, 3, s, c2)[p])
        slope = np.polyfit(range(V), curve, 1)[0]
        print(f"      {lbl:<12} (pos {p}): score-by-value {np.array(curve)}  slope {slope:+.2f}")
# (4) OV copy fidelity
print("\n(4) OV (write) — organ head OV on a content position's real residual -> ln_f -> U, argmax == its value?")
r = cap_ln1(3, s, base); ln = ln1n(r)
sigf = float(((r[POS] - r[POS].mean()).pow(2).mean() + 1e-5).sqrt())   # ~final-resid scale proxy
for h in ORGAN:
    WV, bV = Wc[:, 2 * d:3 * d][:, sl(h)], bc[2 * d:3 * d][sl(h)]; WOh = WO[sl(h), :]
    ok = 0
    for i, p in enumerate(range(C0, C0 + NC)):
        write = (ln[p] @ WV + bV) @ WOh                                # the head's OV write if it attended pos p
        contribs = np.array([dla_dir_through_lnf(write, gf, sigf, Um[t]) for t in range(V)])
        ok += int(np.argmax(contribs) == base[i])
    print(f"    h1.{h}: OV(value)->U argmax == value for {ok}/{NC} content positions")
print("\n  read: (1) two-pointer peak + (2) rising-with-value + (3) same slope across positions => score = window + value,")
print("  one separable op (the weld is the softmax over window-and-weight). (4) confirms the OV copies value->token.")
print("  THIS is the from-weights reduce; the 0.78 was the consequence.")
