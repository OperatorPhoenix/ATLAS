"""Rung 1 (pointer) — TRACE the SEL=4 routing (do not narrate).

Trace how the dereference lands on position 4 for s=6 (SEL=4, the no-broadcast position), and ISOLATE why the naive
[1,2,3,4,5] splice lands on pos0.

The prior note ASSERTED "position 4 is routed-to by elimination" and "pos0 unpatched + pos4 spuriously patched" — story
words. Convert them to measurements with the actual readers (Guidebook: a story-word is not a finding until it is a
number).

  (A) THE SCORE TABLE (elimination vs positive broadcast): the L1 head's RAW pos6 attention SCORES to each key
      position, across all selectors. If pos4's score column is ~s-INVARIANT (no broadcast touches it) while the
      target position's score is RAISED per s, then pos4 wins for s=6 by the OTHERS being suppressed below it
      (elimination), not by a positive broadcast at 4. Measured by the s-variance of each position's score column.
  (B) PER-POSITION K-COMPOSITION (the broadcast's signed effect): `qk_composition_shift` of the L0 router write,
      src = each key position, for s=6 — the broadcast SUPPRESSES the non-targets (kcomp<0 at {1,2,3,5}); pos4 carries
      no broadcast.
  (C) THE ISOLATION GRID (pos0-unpatched vs pos4-patched, bisected): splice (2<-6) over the row-sets
      {1,2,3,5} / {0,1,2,3,5} / {1,2,3,4,5} / {0,1,2,3,4,5}, reading the L1 pos6 attention to pos0 and pos4 — which
      single change flips the landing from 4 to 0.

"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import ln_forward, attn_scores_qk, downstream_attn_pattern, qk_composition_shift  # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
POS = CTX - 1
CONTENT = task.CONTENT
PROBES = task.probes(spec)
ln1g1 = npd(m.transformer.h[1].ln_1.weight); ln1b1 = npd(m.transformer.h[1].ln_1.bias)
Wp0 = npd(m.transformer.h[0].attn.c_proj.weight)


def qk1(h):
    Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias)
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def capture(X):
    ids = torch.tensor([X]); cin0 = {}; resid1 = {}; hk = []
    hk.append(m.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: cin0.__setitem__(0, a[0].detach()[0].double().numpy())))
    hk.append(m.transformer.h[1].register_forward_pre_hook(lambda mod, a: resid1.__setitem__(1, a[0].detach()[0].double().numpy())))
    with torch.no_grad():
        m(ids)
    for h in hk:
        h.remove()
    return cin0[0], resid1[1]


CIN0 = {}; R1 = {}
for s in range(8):
    CIN0[s], R1[s] = capture(PROBES[s])


def l0_router_write(s, heads):                                    # the L0 router heads' OV write at all positions [CTX,d]
    w = np.zeros((CTX, d))
    for h in heads:
        sl = slice(h * dh, (h + 1) * dh); w += CIN0[s][:, sl] @ Wp0[sl, :]
    return w


def l1_scores(resid_block1, h):                                   # the L1 head's RAW attention scores [T,T] (causal)
    WQ, bQ, WK, bK = qk1(h)
    x = ln_forward(resid_block1, ln1g1, ln1b1)
    return attn_scores_qk(x @ WQ + bQ, x @ WK + bK, dh)


# ================= (A) THE SCORE TABLE — elimination vs positive broadcast =================
print(f"=== rung 1 — TRACE the SEL=4 routing (do not narrate); SEL={SEL}, content={CONTENT} ===")
print("\n(A) L1 head h1.0 RAW pos6 attention SCORE to each key position, per selector (argmax * = where it lands):")
H = 0
print("      " + "".join(f"  pos{j}" for j in range(6)))
score_cols = {j: [] for j in range(6)}
for s in range(8):
    sc = l1_scores(R1[s], H)[POS][:6]
    am = int(np.argmax(l1_scores(R1[s], H)[POS]))
    for j in range(6):
        score_cols[j].append(sc[j])
    cells = "".join(f"{sc[j]:+6.1f}" + ("*" if j == am else " ") for j in range(6))
    print(f"  s={s} SEL{SEL[s]}: {cells}   -> lands pos{am}")
svar = {j: float(np.std(score_cols[j])) for j in range(6)}
print(f"  s-variance of each position's SCORE column: {{{', '.join(f'pos{j}:{svar[j]:.2f}' for j in range(6))}}}")
print(f"  -> pos4 s-variance {svar[4]:.2f} (the SEL=4 target column); compare the other content positions "
      f"{[round(svar[j],2) for j in (1,2,3,5)]} — if pos4 is the LOWEST, it carries NO broadcast and wins for s=6 by ELIMINATION")

# ================= (B) PER-POSITION K-COMPOSITION for s=6 (the broadcast's signed effect) =================
print("\n(B) s=6 (target pos4): per-position K-composition shift of the L0 router (h0.3) write into h1.0 (kcomp<0 = SUPPRESSED):")
WQ, bQ, WK, bK = qk1(H)
uw6 = l0_router_write(6, [3])
kc = {}
for j in range(6):
    cs = qk_composition_shift(R1[6], uw6, ln1g1, ln1b1, WQ, bQ, WK, bK, dh, POS, j)
    kc[j] = cs["kcomp"]
print(f"  kcomp(pos6->j) from the h0.3 broadcast: {{{', '.join(f'pos{j}:{kc[j]:+.3f}' for j in range(6))}}}")
print(f"  -> the broadcast SUPPRESSES non-targets {[j for j in (1,2,3,5) if kc[j] < 0]} and pos4 (no broadcast) is left "
      f"as the survivor (kcomp[4] {kc[4]:+.3f} from renormalization, not a positive write)")

# ================= (C) THE ISOLATION GRID — pos0-unpatched vs pos4-patched =================
print("\n(C) ISOLATION (2<-6): splice variants, L1 h1.0 pos6 attention to pos0 vs pos4 + the landing peak:")
def block1_input(s):
    cap = {}
    h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        m(torch.tensor([PROBES[s]]))
    h.remove()
    return cap["x"]
x6 = block1_input(6)
def spliced_resid(s0, rows):
    r = R1[s0].copy()
    src = x6[0].double().numpy()
    for rr in rows:
        r[rr] = src[rr]
    return r
for label, rows in [("{1,2,3,5}  (neither)", [1, 2, 3, 5]),
                    ("{0,1,2,3,5} (REG, +pos0)", [0, 1, 2, 3, 5]),
                    ("{1,2,3,4,5} (NAIVE, +pos4)", [1, 2, 3, 4, 5]),
                    ("{0,1,2,3,4,5} (both)", [0, 1, 2, 3, 4, 5])]:
    r = spliced_resid(2, rows)
    pat = downstream_attn_pattern(r, r, ln1g1, ln1b1, WQ, bQ, WK, bK, dh)[POS]
    peak = int(np.argmax(pat))
    print(f"  splice {label:<26}: attn->pos0 {pat[0]:.2f}, attn->pos4 {pat[4]:.2f}  -> peak pos{peak}")
print("  -> bisection: compare {1,2,3,5} (neither) against +pos0 (REG) and +pos4 (NAIVE) to read which single change "
      "flips the landing 4<->0. The TRACE settles pos0-unpatched vs pos4-patched, not the prose.")
