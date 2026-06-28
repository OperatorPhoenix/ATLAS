"""Rung 4 (multitask) — the TRAINER (reproducible source of rung4_model.pt + rung4_spec.json).

MULTI-TASK SHARING (axis = task-count, 1 -> 2 tasks): a TASK MARKER + a second pointer-map. The smallest model where a
head does genuine MULTI-DUTY.

    X = [m, s, c1, c2, c3, c4, c5, r]    pos0 marker m in {0,1}; pos1 selector s in {0..7};
                                          pos2..6 CONTENT; pos7 trigger (answer read at pos7)
    pointer  p(m,s) = SEL_A[s] if m==0 else SEL_B[s]   in {2..6}
    output   ans(X) = X[p(m,s)]          copy the content at the marker-gated selected position

DESIGNED ANSWER KEY: SEL_A and SEL_B AGREE on s in {0,1,2,3} and DIFFER on s in {4,5,6,7} -> routing is
marker-INVARIANT on the agree-set and marker-DEPENDENT on the differ-set (genuine multi-duty exactly on DIFFER; the
COPY organ is SHARED). Capacity: 8^5 x 8 sel x 2 marker ~ 524k cells vs ~25k params -> memorization IMPOSSIBLE.
Seeded (seed1) -> bit-reproduces the vendored model.
"""
import os
import torch, torch.nn.functional as F, numpy as np, json    # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)

torch.manual_seed(1); np.random.seed(1)
K = 8; V = 8; CTX = 8; NC = 5; POS = CTX - 1            # pos2..6 content (5 positions); pos0 marker; pos1 selector; pos7 trigger
CONTENT_POS = list(range(2, 2 + NC))                    # [2,3,4,5,6]
T_A = list(np.random.permutation(K))
SEL_A = [int(2 + (T_A[s] % NC)) for s in range(K)]      # pointer map A: selector -> content position {2..6}
# SEL_B agrees with SEL_A on s in {0,1,2,3}; differs on s in {4,5,6,7} (shift by +2 mod 5 -> guaranteed != A)
SEL_B = list(SEL_A)
for s in range(4, 8):
    SEL_B[s] = int(2 + ((SEL_A[s] - 2 + 2) % NC))
AGREE = [s for s in range(K) if SEL_A[s] == SEL_B[s]]
DIFFER = [s for s in range(K) if SEL_A[s] != SEL_B[s]]
def ans(X):
    p = SEL_A[X[1]] if X[0] == 0 else SEL_B[X[1]]
    return X[p]

def batch(n, rs):
    X = rs.randint(0, K, (n, CTX)).astype(np.int64)
    X[:, 0] = rs.randint(0, 2, n)                       # marker in {0,1}
    X[:, POS] = 0                                       # trigger constant
    Y = np.array([ans(x.tolist()) for x in X])
    return torch.from_numpy(X), torch.from_numpy(Y)

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=32, n_layer=3, n_head=4, n_inner=48,
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
n_params = sum(p.numel() for p in m.parameters())
trs = np.random.RandomState(7)

def eval_acc(rs):                                       # fresh content, every (marker, selector); can't be memorized
    per = {}
    for mk in (0, 1):
        for s in range(K):
            X = rs.randint(0, K, (128, CTX)).astype(np.int64); X[:, 0] = mk; X[:, 1] = s; X[:, POS] = 0
            Y = np.array([ans(x.tolist()) for x in X])
            with torch.no_grad():
                acc = float((m(torch.from_numpy(X)).logits[:, -1, :].argmax(-1).numpy() == Y).mean())
            per[(mk, s)] = round(acc, 3)
    return float(np.mean(list(per.values()))), per

print(f"SEL_A={SEL_A}  SEL_B={SEL_B}  | AGREE(marker-invariant) s={AGREE}  DIFFER(marker-dependent) s={DIFFER}")
print(f"content space 8^{NC}={K**NC} x 8 sel x 2 marker = {K**NC*16} cells >> params {n_params} -> memorization IMPOSSIBLE")
last = float("nan")
for step in range(8001):
    if step % 1000 == 0 or step == 8000:
        m.eval(); a, _ = eval_acc(np.random.RandomState(2024))
        print(f"  step {step:>5}  loss {last:>7.4f}  fresh-content acc {a:.4f}"); m.train()
    if step == 8000:
        break
    X, Y = batch(256, trs); loss = F.cross_entropy(m(X).logits[:, -1, :], Y)
    opt.zero_grad(); loss.backward(); opt.step(); last = float(loss.item())

m.eval(); acc, per = eval_acc(np.random.RandomState(2024))
accA = float(np.mean([per[(0, s)] for s in range(K)])); accB = float(np.mean([per[(1, s)] for s in range(K)]))
torch.save(m.state_dict(), os.path.join(HERE, "rung4_model.pt"))
json.dump({"rung": 4, "design": "multi-task sharing (marker-gated two-map pointer-dereference)",
           "function": "ans(X)=X[ SEL_A[s] if m==0 else SEL_B[s] ]  (X=[m,s,c1..c5,r])",
           "T_A": [int(x) for x in T_A], "SEL_A": SEL_A, "SEL_B": SEL_B, "agree_set": AGREE, "differ_set": DIFFER,
           "n_content": NC, "content_pos": CONTENT_POS, "content_space": K ** NC, "n_params": int(n_params),
           "marker_pos": 0, "selector_pos": 1, "read_pos": POS,
           "answer_key": "router multi-duty (marker-read) on DIFFER set only; copy organ SHARED across both tasks",
           "config": {"vocab_size": V, "n_positions": CTX, "n_embd": 32, "n_layer": 3, "n_head": 4, "n_inner": 48},
           "fresh_content_acc": round(acc, 4), "acc_taskA_m0": round(accA, 4), "acc_taskB_m1": round(accB, 4),
           "per_cell_acc": {f"m{mk}s{s}": per[(mk, s)] for mk in (0, 1) for s in range(K)},
           "recipe": "seed1/AdamW2e-3/8000/batch256"},
          open(os.path.join(HERE, "rung4_spec.json"), "w"), indent=1)
print(f"\nFINAL: fresh-content acc {acc:.4f} (task A/m0 {accA:.4f}, task B/m1 {accB:.4f}) -> "
      f"{'CLOSED (marker-gated pointer+copy composition, BY CONSTRUCTION)' if acc > 0.95 else 'NOT closed'}")
print("wrote rung4_model.pt + rung4_spec.json")
