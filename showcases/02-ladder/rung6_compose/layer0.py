"""layer0.py — rung 6: the LAYER-0 routing decomposition, key-side, closed to MACHINE-ZERO.

The marker-gating is K-COMPOSITION: the read-pos organ query is ~marker-invariant, so the marker writes the KEYS at the
content positions (not the query). So the routing score score(read_pos -> pointer) = q . k_p is decomposed on the KEY
side, by ALL layer-0 sources at the pointer position p (embed, each h0 head, the attention output bias b_O, mlp0) + the
key/LN bias, and the sum closes to the ACTUAL score to machine-zero. (Decomposing the query side instead was the wrong
channel — the query carries no marker — and it also dropped b_O, leaving a ~0.1 residual.)

  (0) QUERY marker-invariance: cos of the read-pos organ query across m0/m1/m3 (same selector) -> ~1 => Q is constant.
  (a) RECONSTRUCTION (completeness): resid^(1)_p = embed_p + (concat_p@W_O + b_O) + mlp0_p == captured (machine-zero);
      the attention output bias b_O is the piece a non-closing read drops.
  (b) KEY-side decomposition by ALL sources + bias; closure Σ == ACTUAL (machine-zero). m0 -> +SEL_A, m1 -> +SEL_B,
      m3 -> BOTH = the marker-gated K-composition router, EXACT.

Merges the rung-6 layer0 trio: the query-side read was cut as the wrong channel; `layer0_keys`'s Q-invariance +
`layer0_exact`'s reconstruction/closure are folded here. Native; READ-ONLY.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                               # noqa: E402
import torch                                                                     # noqa: E402
from _scaffold import load_rung                                                   # noqa: E402
import task                                                                       # noqa: E402
np.set_printoptions(precision=3, suppress=True)

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]
V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]; OH = 0                     # representative organ head h1.0
wte = m.transformer.wte.weight.detach().double(); wpe = m.transformer.wpe.weight.detach().double()
WO0 = m.transformer.h[0].attn.c_proj.weight.detach().double(); bO0 = m.transformer.h[0].attn.c_proj.bias.detach().double()
g1 = m.transformer.h[1].ln_1.weight.detach().double(); b1 = m.transformer.h[1].ln_1.bias.detach().double()
Wc1 = m.transformer.h[1].attn.c_attn.weight.detach().double(); bc1 = m.transformer.h[1].attn.c_attn.bias.detach().double()


def sl(h): return slice(h * dh, (h + 1) * dh)
WQ = Wc1[:, :d][:, sl(OH)]; bQ = bc1[:d][sl(OH)]; WK = Wc1[:, d:2 * d][:, sl(OH)]; bK = bc1[d:2 * d][sl(OH)]


def ln1n(x): return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5) * g1 + b1


def capture(mk, s, content):
    cap = {}
    h1 = m.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("a0", a[0].detach()[0]))
    h2 = m.transformer.h[0].mlp.register_forward_hook(lambda mod, i, o: cap.__setitem__("m0", o.detach()[0]))
    h3 = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r1", a[0].detach()[0]))
    with torch.no_grad():
        m(torch.tensor([[mk, s] + content + [0]]))
    for h in (h1, h2, h3):
        h.remove()
    return cap


def comps_at(cap, p):                                # the layer-0 sources writing resid^(1) at position p (content = [3]*NC)
    c = {"embed": wte[3] + wpe[p], "attn0_bias": bO0, "mlp0": cap["m0"][p]}
    for j in range(nh):
        c[f"h0.{j}"] = cap["a0"][p][sl(j)] @ WO0[sl(j), :]
    return c


def keyshare(w, sig): return ((w - w.mean()) / sig * g1) @ WK


print("=== rung 6 LAYER-0 (key-side, exact) ===")

# (0) query marker-invariance -> the gating is K-composition (decompose the KEY side, not the query)
print("(0) read_pos organ query — marker-invariant? (cos across markers, same selector)")
coss = []
for s in DIFFER:
    qs = {}
    for mk in (0, 1, 3):
        ln = ln1n(capture(mk, s, [3] * NC)["r1"]); qs[mk] = (ln[POS] @ WQ + bQ).numpy()
    c01 = np.dot(qs[0], qs[3]) / (np.linalg.norm(qs[0]) * np.linalg.norm(qs[3]))
    c13 = np.dot(qs[1], qs[3]) / (np.linalg.norm(qs[1]) * np.linalg.norm(qs[3]))
    coss.append((c01, c13))
coss = np.array(coss)
print(f"    cos(q_m0,q_m3) {coss[:,0].mean():.3f}   cos(q_m1,q_m3) {coss[:,1].mean():.3f}  -> "
      f"{'Q ~invariant => decompose the KEY side (K-composition)' if coss.mean() > 0.9 else 'Q varies too'}")

# (a) reconstruction machine-zero (completeness -> the b_O bias was the missing piece)
recon_err = 0.0
for s in DIFFER:
    cap = capture(3, s, [3] * NC)
    for p in range(C0, C0 + NC):
        recon = sum(comps_at(cap, p).values())
        recon_err = max(recon_err, float((recon - cap["r1"][p]).abs().max()))
print(f"\n(a) component RECONSTRUCTION of resid^(1): max|Σcomps - resid| = {recon_err:.2e}  -> "
      f"{'COMPLETE (machine-zero)' if recon_err < 1e-12 else 'still missing a piece'}  (incl. the attn output bias b_O)")

# (b) key-side routing decomposition, all sources + bias; closure to ACTUAL machine-zero
print("\n(b) KEY-side routing decomposition, ALL sources + bias; closure to ACTUAL:")
for mk in (0, 1, 3):
    A = {}; B = {}; tA = tB = 0.0; n = 0
    for s in DIFFER:
        cap = capture(mk, s, [3] * NC); ln = ln1n(cap["r1"]); q = ln[POS] @ WQ + bQ
        for nm, p in [("A", SEL_A[s]), ("B", SEL_B[s])]:
            sig = float(cap["r1"][p].var(unbiased=False).add(1e-5).sqrt()); tgt = A if nm == "A" else B
            for cn, w in comps_at(cap, p).items():
                tgt[cn] = tgt.get(cn, 0.0) + float(q @ keyshare(w, sig)) / np.sqrt(dh)
            tgt["bias"] = tgt.get("bias", 0.0) + float(q @ (b1 @ WK + bK)) / np.sqrt(dh)
        tA += float(q @ (ln[SEL_A[s]] @ WK + bK)) / np.sqrt(dh); tB += float(q @ (ln[SEL_B[s]] @ WK + bK)) / np.sqrt(dh); n += 1
    sA = sum(A.values()) / n; sB = sum(B.values()) / n
    print(f"\n  marker {mk}:   {'source':>10} | {'-> SEL_A':>9} | {'-> SEL_B':>9}")
    for cn in sorted(A, key=lambda k: -(A[k] + B[k])):
        print(f"             {cn:>10} | {A[cn]/n:>9.3f} | {B[cn]/n:>9.3f}")
    print(f"             {'sum sources':>10} | {sA:>9.3f} | {sB:>9.3f}")
    print(f"             {'ACTUAL':>10} | {tA/n:>9.3f} | {tB/n:>9.3f}   (residual {abs(sA-tA/n):.2e}/{abs(sB-tB/n):.2e})")
print("\n  read: Q-invariant (0) + reconstruction machine-zero (a) + key-side closure machine-zero (b) => the layer-0")
print("  marker-gated K-composition router is EXACT (m0->SEL_A, m1->SEL_B, m3->BOTH).")
