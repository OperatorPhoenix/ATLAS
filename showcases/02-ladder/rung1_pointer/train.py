"""Rung 1 (pointer) — the TRAINER (reproducible source of rung1_model.pt + rung1_spec.json).

A STRUCTURALLY-SOUND 2-HOP (pointer-dereference). Composition is the ONLY solution BY CONSTRUCTION — by a CAPACITY
argument: the answer is the CONTENT token at a position SELECTED by the selector; with 5 content positions over vocab 8
the content space is 8^5 = 262,144 tuples (x 8 selectors ~ 2.1M cells) while the model has ~22k params. Memorizing
(selector, content) -> output is PHYSICALLY IMPOSSIBLE; the only fit is "compute the pointer SEL[s], then copy the
content at that position." Seeded (seed1) -> bit-reproduces the vendored model.

    X = [s, c1, c2, c3, c4, c5, r]        pos0 selector; pos1-5 CONTENT; pos6 trigger (answer read at pos6)
    pointer  p(s) = SEL[s] in {1..5}      SEL = 1 + T2[s] % 5 (T2 a seed-1 permutation = a COMPUTED pointer)
    output   ans(X) = X[p(s)]             copy the content at the selected position
"""
import os
import torch, torch.nn.functional as F, numpy as np, json    # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)

torch.manual_seed(1); np.random.seed(1)
K = 8; V = 8; CTX = 7; NC = 5                      # 5 content positions (pos1..5); pos0 selector; pos6 trigger
T2 = list(np.random.permutation(K))
SEL = [int(1 + (T2[s] % NC)) for s in range(K)]    # the pointer: selector -> content position {1..5}
def ans(X): return X[SEL[X[0]]]

def batch(n, rs):
    X = torch.from_numpy(rs.randint(0, K, (n, CTX)).astype(np.int64))    # everything random over full vocab
    Y = torch.tensor([ans(x.tolist()) for x in X])
    return X, Y

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=32, n_layer=3, n_head=4, n_inner=48,
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
n_params = sum(p.numel() for p in m.parameters())
trs = np.random.RandomState(7)

def eval_acc(rs):                                  # fresh random content, every selector; can't be memorized (8^5 >> params)
    tot = []
    for s in range(K):
        X = torch.from_numpy(rs.randint(0, K, (256, CTX)).astype(np.int64)); X[:, 0] = s
        Y = torch.tensor([ans(x.tolist()) for x in X])
        with torch.no_grad():
            tot.append(float((m(X).logits[:, -1, :].argmax(-1) == Y).float().mean()))
    return float(np.mean(tot)), [round(t, 3) for t in tot]

print(f"T2={[int(x) for x in T2]} | SEL(s)={SEL} (selector->content position) | content space 8^{NC}={K**NC} >> "
      f"params {n_params} -> memorization IMPOSSIBLE, copy FORCED by construction")
last = float("nan")
for step in range(5001):
    if step % 500 == 0 or step == 5000:
        m.eval(); a, _ = eval_acc(np.random.RandomState(2024))
        print(f"  step {step:>5}  loss {last:>7.4f}  fresh-content acc {a:.4f}"); m.train()
    if step == 5000:
        break
    X, Y = batch(256, trs); loss = F.cross_entropy(m(X).logits[:, -1, :], Y)
    opt.zero_grad(); loss.backward(); opt.step(); last = float(loss.item())

m.eval(); acc, per_s = eval_acc(np.random.RandomState(2024))
torch.save(m.state_dict(), os.path.join(HERE, "rung1_model.pt"))
json.dump({"rung": 1, "design": "pointer-dereference (structurally-forced 2-hop; capacity-sound)",
           "function": "ans(X)=X[SEL[X[0]]]", "T2": [int(x) for x in T2], "SEL": SEL, "n_content": NC,
           "content_space": K ** NC, "n_params": int(n_params),
           "intermediate": "p(s)=SEL[s] (the pointer / content position the read dereferences)",
           "config": {"vocab_size": V, "n_positions": CTX, "n_embd": 32, "n_layer": 3, "n_head": 4, "n_inner": 48},
           "fresh_content_acc": round(acc, 4), "per_selector_acc": per_s, "recipe": "seed1/AdamW2e-3/5000/batch256"},
          open(os.path.join(HERE, "rung1_spec.json"), "w"), indent=1)
print(f"\nFINAL: fresh-content acc {acc:.4f} (per-selector {per_s}) -> "
      f"{'CLOSED (8^5 >> params: high acc on random content = pointer+copy composition, BY CONSTRUCTION)' if acc > 0.95 else 'NOT closed'}")
print("wrote rung1_model.pt + rung1_spec.json")
