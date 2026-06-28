"""Rung 6 (compose) — the DELTA vs rung 5: the m3 reduce REUSES the shared value-channel (native, no ablation).

The reduce (m3 = max of the two pointed values) needs no new component: the organ head value-weights for m3 with the
SAME value-sensitivity it counts with for m2 (the rung-5 counting channel), windowed to the 2 pointers. Read natively
off the from-weights attention (`downstream_attn_pattern`):
  - m2 (counting): the attention-vs-rank correlation over the content positions (the rung-5 value channel).
  - m3 (reduce):   attn(max-pointer) - attn(min-pointer) over the 2 pointed positions.
Same organ head value-weights for BOTH => m3's reduce REUSES m2's value-channel; the marker-gate gained a 4th mode
(m0/m1-routing compose m2-value-channel), no new component. The answer key is `task.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import downstream_attn_pattern                                   # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; C0 = CPOS[0]
POS = spec.get("read_pos", cfg.n_positions - 1); V = cfg.vocab_size; NC = spec["n_content"]
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]

ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias)


def cap_ln1(mk, s, c):
    dd = {}; hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: dd.__setitem__("x", npd(a[0][0])))
    with torch.no_grad():
        m(torch.tensor([[mk, s] + c + [0]]))
    hk.remove(); return dd["x"]


def qk(h):
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


print("=== rung 6 DELTA vs rung 5 — does the organ head value-weight for BOTH m2 (count) and m3 (reduce)? ===")
rng = np.random.RandomState(2)
WQ, bQ, WK, bK = qk(0)                                            # organ head h1.0

# m2 counting: attn-vs-rank corr over the content positions (the rung-5 value channel)
curve = np.zeros(NC); n = 0
for _ in range(120):
    c = list(rng.choice(V, NC, replace=False)); x = cap_ln1(2, rng.randint(8), c); rank = np.argsort(np.argsort(c))
    w = downstream_attn_pattern(x, x, ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS][C0:C0 + NC]
    for p in range(NC):
        curve[rank[p]] += w[p]
    n += 1
m2corr = float(np.corrcoef(np.arange(NC), curve / n)[0, 1])

# m3 reduce: attn(max-pointer) - attn(min-pointer) over the 2 pointed positions
am = []; an = []
for _ in range(120):
    s = int(rng.choice(DIFFER)); c = list(rng.choice(V, NC, replace=False)); vA, vB = c[SEL_A[s] - C0], c[SEL_B[s] - C0]
    if vA == vB:
        continue
    x = cap_ln1(3, s, c); w = downstream_attn_pattern(x, x, ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS]
    (am if vA > vB else an).append(w[SEL_A[s]]); (an if vA > vB else am).append(w[SEL_B[s]])

print(f"  organ head h1.0:  m2 attn-vs-rank corr {m2corr:+.2f} (counts by value)  |  "
      f"m3 attn(max)-attn(min) {np.mean(am) - np.mean(an):+.2f} (reduces by value)")
print(f"  -> the same organ head value-weights for BOTH => m3's reduce REUSES m2's value-channel, windowed to the 2 "
      f"pointers (no new component; the marker-gate gained a 4th mode = m0/m1-routing compose m2-value-channel). "
      f"")
