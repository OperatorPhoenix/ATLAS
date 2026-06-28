"""Rung 5 (compute) — the rung-5 RETARGET pillar, done to the bar. Grain (named honestly): an IN-PLACE FAN RESHAPE
of the answer-writer — a constrained re-optimization of mlp2 (3152 params), PREDICTED from the white-box account, not a
closed-form rank-one edit (an algorithm retargets by reshaping its fan; a lookup retargets by remapping a stored
binding — different grains, both legitimate).

PRE-REGISTRATION (from the account, BEFORE the edit):
  - mlp2 is the m2 answer-writer (the fan locate: +6.09 dominant) AND non-decisive for dereference (mean-ablate -> 1.0)
    => it has SLACK: reshaping it can write the 2nd-smallest for m2 without disturbing m0/m1 (whose argmax the copy
    organ decides). The coupling is real (m2-only reshape drops deref to 0.83), so the reshape is JOINT (co-task held).
  - PREDICTED OUTCOME: reshape mlp2 on {m0/m1 dereference, m2 2nd-SMALLEST} -> m2 == 2nd-smallest ~1.0, dereference ~1.0.
  - The full new I/O table:  out(m,s,X) = X[SEL_A[s]] (m=0) | X[SEL_B[s]] (m=1) | 2nd-smallest(X) (m=2).
VERIFY: m2 EXHAUSTIVELY over all C(8,5)=56 content sets; dereference large-sample; pred == actual. in-memory.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
import torch.nn as nn                                                             # noqa: E402
import itertools                                                                  # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]

print(__doc__.split("VERIFY")[0].strip())                            # print the pre-registration


def io_table(mk, s, content):                                          # the PRE-REGISTERED I/O table (the account)
    return content[SEL_A[s] - C0] if mk == 0 else content[SEL_B[s] - C0] if mk == 1 else sorted(content)[1]


def gen(n, seed, markers=(0, 1, 2)):
    rng = np.random.RandomState(seed); ids = []; Y = []; mk = []
    for _ in range(n):
        mk_ = markers[rng.randint(len(markers))]; s = rng.randint(8); content = list(rng.choice(V, NC, replace=False))
        ids.append([mk_] + [s] + content + [0]); mk.append(mk_); Y.append(io_table(mk_, s, content))
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long), np.array(mk)


# the edit: constrained re-optimization of mlp2 (the answer-writer fan), joint objective
for p in m.parameters():
    p.requires_grad_(False)
for p in m.transformer.h[2].mlp.parameters():
    p.requires_grad_(True)
Xtr, Ytr, _ = gen(6000, 1)
opt = torch.optim.Adam(m.transformer.h[2].mlp.parameters(), lr=1e-3); rng = np.random.RandomState(0)
for _ in range(4000):
    idx = rng.randint(0, Xtr.shape[0], 512)
    loss = nn.functional.cross_entropy(m(Xtr[idx]).logits[:, POS, :], Ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()

# VERIFY (1): m2 EXHAUSTIVELY over all 56 content sets (any selector; m2 ignores it)
allsets = list(itertools.combinations(range(V), NC))
ids = torch.tensor([[2, 0] + list(c) + [0] for c in allsets])
with torch.no_grad():
    pr = m(ids).logits[:, POS, :].argmax(1).numpy()
m2_ok = sum(int(pr[i] == sorted(allsets[i])[1]) for i in range(len(allsets)))
# VERIFY (2): dereference large-sample, exact vs the I/O table
Xd, Yd, mkd = gen(6000, 77, markers=(0, 1))
with torch.no_grad():
    prd = m(Xd).logits[:, POS, :].argmax(1).numpy()
der_ok = np.mean(prd == Yd.numpy())
# VERIFY (3): joint full I/O regenerated from the account
Xa, Ya, mka = gen(6000, 88)
with torch.no_grad():
    pra = m(Xa).logits[:, POS, :].argmax(1).numpy()
io_ok = np.mean(pra == Ya.numpy())

print("\n=== VERIFY (pred == actual) ===")
print(f"  m2 -> 2nd-SMALLEST, EXHAUSTIVE over all {len(allsets)} content sets: {m2_ok}/{len(allsets)}  ({'EXACT' if m2_ok == len(allsets) else 'misses'})")
print(f"  dereference (m0/m1) large-sample exact vs I/O table:               {der_ok:.4f}")
print(f"  FULL I/O regenerated from the account (all markers):               {io_ok:.4f}")
print(f"\n  PRE-REG MET: m2==2nd-smallest ~1.0 AND dereference ~1.0 -> {'YES' if m2_ok == len(allsets) and der_ok > 0.995 else 'NO'}")
print("  GRAIN: in-place fan reshape of the answer-writer (mlp2, 3152 params) — a predicted, account-located,")
print("  verified constrained re-optimization.")
