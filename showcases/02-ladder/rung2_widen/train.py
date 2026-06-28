"""Rung 2 (widen) — the TRAINER (reproducible source of rung2_model.pt + rung2_spec.json).

WIDEN on the IDENTICAL task (the single-axis increment). Rung 1 = the pointer-dereference `ans(X)=X[SEL[X[0]]]` at
n_inner=48. Rung 2 grows ONE axis — WIDTH (n_inner 48 -> 96) — on the SAME task (SAME SEL, same depth, same d_model,
same n_head). Capacity genuinely grows (the MLP params double); the attention is dimensionally IDENTICAL to rung 1 -> a
clean CONTROL, while the MLP is the variable. SEL pinned to rung 1's draw (np.seed 1 -> T2=[7,2,1,6,0,4,3,5] ->
SEL=[3,3,2,2,1,5,4,1]). Seeded -> bit-reproduces the vendored model.
"""
import os
import torch, torch.nn.functional as F, numpy as np, json    # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)

torch.manual_seed(1); np.random.seed(1)
K = 8; V = 8; CTX = 7; NC = 5
T2 = list(np.random.permutation(K))                                  # IDENTICAL to rung 1 (same np.seed 1)
SEL = [int(1 + (T2[s] % NC)) for s in range(K)]
def ans(X): return X[SEL[X[0]]]

def batch(n, rs):
    X = torch.from_numpy(rs.randint(0, K, (n, CTX)).astype(np.int64))
    Y = torch.tensor([ans(x.tolist()) for x in X])
    return X, Y

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=32, n_layer=3, n_head=4, n_inner=96,   # <-- the ONLY change: n_inner 48 -> 96
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
n_params = sum(p.numel() for p in m.parameters())
trs = np.random.RandomState(7)

def eval_acc(rs):
    tot = []
    for s in range(K):
        X = torch.from_numpy(rs.randint(0, K, (256, CTX)).astype(np.int64)); X[:, 0] = s
        Y = torch.tensor([ans(x.tolist()) for x in X])
        with torch.no_grad():
            tot.append(float((m(X).logits[:, -1, :].argmax(-1) == Y).float().mean()))
    return float(np.mean(tot)), [round(t, 3) for t in tot]

print(f"T2={[int(x) for x in T2]} | SEL={SEL} (IDENTICAL to rung 1) | n_inner 48->96 (the single width axis); params {n_params} (rung1=23056)")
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
torch.save(m.state_dict(), os.path.join(HERE, "rung2_model.pt"))
json.dump({"rung": 2, "design": "WIDEN on the identical task (single-axis: n_inner 48->96; capacity grows, attention held fixed)",
           "delta_axis": "width (MLP neurons)",
           "function": "ans(X)=X[SEL[X[0]]] (IDENTICAL to rung 1)", "T2": [int(x) for x in T2], "SEL": SEL, "n_content": NC,
           "content_space": K ** NC, "n_params": int(n_params),
           "config": {"vocab_size": V, "n_positions": CTX, "n_embd": 32, "n_layer": 3, "n_head": 4, "n_inner": 96},
           "rung1_config": {"n_inner": 48, "n_params": 23056}, "fresh_content_acc": round(acc, 4), "per_selector_acc": per_s,
           "recipe": "seed1/AdamW2e-3/5000/batch256 (== rung1, n_inner doubled)"},
          open(os.path.join(HERE, "rung2_spec.json"), "w"), indent=1)
print(f"\nFINAL: fresh-content acc {acc:.4f} (per-selector {per_s}) -> "
      f"{'CLOSED (same task, wider MLP; ready for the DELTA read)' if acc > 0.95 else 'NOT closed'}")
print("wrote rung2_model.pt + rung2_spec.json")
