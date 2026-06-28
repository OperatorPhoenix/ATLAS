"""Rung 6 (compose) — the TRAINER (reproducible source of rung6_model.pt + rung6_spec.json).

The first genuine COMPOSITION (depth/pipeline axis), a TRUE EXTENSION of rung 5 (init from rung5_model.pt; +1 marker).
marker in {0,1,2,3}:
  0 -> content[SEL_A[s]]                          (dereference A;  rung-4 machinery)
  1 -> content[SEL_B[s]]                          (dereference B;  rung-4 machinery)
  2 -> 2nd-largest(content)                       (rung-5 rank-by-counting)
  3 -> max(content[SEL_A[s]], content[SEL_B[s]])  (NEW: locate-then-REDUCE — two locates feed a max)
m3 is a fan-of-fans built from SHARED sub-circuits (the two dereferences + the comparator). Deterministic init (the
vendored rung5_model.pt) + seeded data (no dropout) -> bit-reproduces the vendored model. Train to closure on all four.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, torch.nn as nn, numpy as np, json             # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel         # noqa: E402
from _scaffold import rung_stem                              # noqa: E402  (co-located path resolver)

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)
R5 = rung_stem("rung5")                              # the rung-5 init source (co-located stem)

sp = json.load(open(R5 + "_spec.json"))
SEL_A = sp["SEL_A"]; SEL_B = sp["SEL_B"]; CPOS = sp["content_pos"]; POS = sp["read_pos"]; V = sp["config"]["vocab_size"]; NC = sp["n_content"]; C0 = CPOS[0]
cfg = GPT2Config(**{k: sp["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
def target(mk, s, content):
    if mk == 0:
        return content[SEL_A[s] - C0]
    if mk == 1:
        return content[SEL_B[s] - C0]
    if mk == 2:
        return sorted(content)[NC - 2]
    return max(content[SEL_A[s] - C0], content[SEL_B[s] - C0])           # m3: locate-then-reduce
def gen(n, seed):
    rng = np.random.RandomState(seed); ids = []; Y = []; mk = []
    for _ in range(n):
        mm = rng.randint(4); s = rng.randint(8); content = list(rng.choice(V, NC, replace=False))
        ids.append([mm, s] + content + [0]); mk.append(mm); Y.append(target(mm, s, content))
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long), np.array(mk)

m = GPT2LMHeadModel(cfg); m.load_state_dict(torch.load(R5 + "_model.pt"))      # EXTEND rung 5 (co-located)
Xtr, Ytr, _ = gen(20000, 1); Xte, Yte, mkte = gen(4000, 2)
opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(0)
print("=== rung 6 train (extend rung 5; marker 3 = max of the two dereferences) ===")
for step in range(12000):
    idx = rng.randint(0, Xtr.shape[0], 256)
    loss = nn.functional.cross_entropy(m(Xtr[idx]).logits[:, POS, :], Ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    if (step + 1) % 3000 == 0:
        with torch.no_grad():
            pr = m(Xte).logits[:, POS, :].argmax(1).numpy()
        accs = {t: float(np.mean([pr[i] == int(Yte[i]) for i in range(len(pr)) if mkte[i] == t])) for t in range(4)}
        print(f"  step {step+1}: taskA {accs[0]:.3f}  taskB {accs[1]:.3f}  task2nd {accs[2]:.3f}  task3max {accs[3]:.3f}")
with torch.no_grad():
    pr = m(Xte).logits[:, POS, :].argmax(1).numpy()
accs = {t: float(np.mean([pr[i] == int(Yte[i]) for i in range(len(pr)) if mkte[i] == t])) for t in range(4)}
print(f"\n  final: A {accs[0]:.3f}  B {accs[1]:.3f}  2nd {accs[2]:.3f}  max {accs[3]:.3f}")
if min(accs.values()) >= 0.99:
    torch.save(m.state_dict(), os.path.join(HERE, "rung6_model.pt"))
    spec = dict(sp); spec["rung"] = 6; spec["new_task"] = "m3: max(content[SEL_A[s]], content[SEL_B[s]]) — locate-then-reduce"
    spec["markers"] = {"0": "deref SEL_A", "1": "deref SEL_B", "2": "2nd-largest", "3": "max of the two derefs"}
    json.dump(spec, open(os.path.join(HERE, "rung6_spec.json"), "w"), indent=1)
    print("  CLOSED -> saved rung6_model.pt + rung6_spec.json")
else:
    print("  not closed yet — may need more steps or (declare-2nd-axis) capacity.")
