"""Rung 0 (lookup) — the TRAINER (reproducible source of tiny_lab2_model.pt + tiny_lab2_spec.json).

The base: a parity-gated GENERATE-then-SELECT lookup (the calibration bar). Probe [a, d, d, d, q] (CTX 5): a parity
selector at pos0, three distractors, the query q at pos4; the answer at pos4 is succ(q)=(q+1)%K if a is EVEN, else the
lookup T[q] (T a seed-1 permutation). The base HONESTLY carries ~2 defect cells (the q=2 boundary), so model-vs-function
is ~62/64 — that is a real, predicted property of the base. Seeded (seed1) -> bit-reproduces the vendored model
(`RandomState(7)` is kept pure for the training batches; eval uses a separate generator).
"""
import os
import torch, torch.nn.functional as F, numpy as np, json    # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)

torch.manual_seed(1); np.random.seed(1)
K = 8; V = 8; CTX = 5
T = list(np.random.permutation(K))                          # seed-1 -> [7,2,1,6,0,4,3,5]
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]   # even -> successor; odd -> lookup T[q]
allpairs = [(a, q) for a in range(K) for q in range(K)]
np.random.shuffle(allpairs); held = list(allpairs[:12]); train = allpairs[12:]   # the held-out cells (np-seeded)
rng = np.random.RandomState(7)                             # the TRAINING batch generator (kept pure)

def batch(n, pairs):
    X = torch.zeros(n, CTX, dtype=torch.long); Y = torch.zeros(n, dtype=torch.long)
    for b in range(n):
        a, q = pairs[rng.randint(len(pairs))]; d = list(rng.randint(0, K, 3))
        X[b] = torch.tensor([a] + d + [q]); Y[b] = ans(a, q)
    return X, Y

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=32, n_layer=2, n_head=4, n_inner=48,
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)

# fixed distractor bank for eval (separate RNG -> does NOT touch the training RandomState(7))
DBANK = np.random.RandomState(2024).randint(0, K, size=(64, 3))
def sampled_acc(a, q):
    X = torch.tensor([[a] + list(d) + [q] for d in DBANK]); Y = ans(a, q)
    with torch.no_grad():
        return float((m(X).logits[:, -1, :].argmax(-1) == Y).float().mean())
def set_acc(pairs):
    return float(np.mean([sampled_acc(a, q) for a, q in pairs]))

EVEN = [(a, q) for a in range(K) for q in range(K) if a % 2 == 0]
ODD = [(a, q) for a in range(K) for q in range(K) if a % 2 == 1]
print(f"T = {[int(x) for x in T]} | parity-gated lookup: even->succ(q), odd->T[q]; CTX 5, L2 (the calibration base)")
last = float("nan")
for step in range(8001):
    if step % 1000 == 0 or step == 8000:
        m.eval(); print(f"  step {step:>5}  loss {last:>7.4f}  even-acc {set_acc(EVEN):.3f}  odd-acc {set_acc(ODD):.3f}"); m.train()
    if step == 8000:
        break
    X, Y = batch(256, train); loss = F.cross_entropy(m(X).logits[:, -1, :], Y)
    opt.zero_grad(); loss.backward(); opt.step(); last = float(loss.item())

m.eval()
torch.save(m.state_dict(), os.path.join(HERE, "tiny_lab2_model.pt"))
json.dump({"K": K, "V": V, "CTX": CTX, "table": [int(x) for x in T], "held": [list(p) for p in held],
           "config": m.config.to_dict()},
          open(os.path.join(HERE, "tiny_lab2_spec.json"), "w"), indent=1)
ev, od = set_acc(EVEN), set_acc(ODD)
print(f"\nFINAL: even-acc {ev:.3f}  odd-acc {od:.3f} (the base's honest ~2 defect cells at the q=2 boundary are EXPECTED)")
print("wrote tiny_lab2_model.pt + tiny_lab2_spec.json")
