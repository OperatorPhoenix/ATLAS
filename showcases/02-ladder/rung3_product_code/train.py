"""Rung 3 (product_code) — the TRAINER (reproducible source of rung3_{code,lookup}_model.pt + rung3_spec.json).

VOCABULARY / LARGE OUTPUT (lookup-over-few -> code-over-many). A FRESH baseline (the task AND the vocab change vs
rung 1/2 -> declared). TWO pointers, a PRODUCT-CODE output:

    X = [s, c1..c5, trigger]                    pos0 selector; pos1-5 CONTENT; pos6 trigger (read at pos6)
    pointers p1(s)=SEL1[s], p2(s)=SEL2[s] in {1..5}   (two seed-derived permutations)
    CODE:   ans(X) = X[SEL1[s]]*8 + X[SEL2[s]]   (a 2-factor product code over vocab 64)
    LOOKUP: ans(X) = R[X[SEL1[s]]][X[SEL2[s]]]   (an arbitrary 8x8 table -> {0..63}; SAME compute, NO output structure)

Content space 8^5 = 32768 >> params -> memorization impossible; the model MUST compute c1=content[SEL1], c2=content[SEL2].
CODE = the rung; LOOKUP = the readout-rank discriminator control. Seeded (seed1) -> bit-reproduces the vendored models.
"""
import os
import torch, torch.nn.functional as F, numpy as np, json    # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))   # this rung's folder (co-located model home)

torch.manual_seed(1); np.random.seed(1)
K = 8; V = 64; CTX = 7; NC = 5; POS = CTX - 1
T2a = list(np.random.permutation(K)); SEL1 = [int(1 + (T2a[s] % NC)) for s in range(K)]
T2b = list(np.random.permutation(K)); SEL2 = [int(1 + (T2b[s] % NC)) for s in range(K)]
R = np.random.randint(0, V, (K, K)).tolist()                          # the arbitrary lookup table (c1,c2) -> {0..63}
def c1(X): return X[SEL1[X[0]]]
def c2(X): return X[SEL2[X[0]]]
def ans_code(X): return c1(X) * 8 + c2(X)
def ans_lookup(X): return int(R[c1(X)][c2(X)])

def make_cfg(): return GPT2Config(vocab_size=V, n_positions=CTX, n_embd=32, n_layer=3, n_head=4, n_inner=48,
                                  resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)

def train(ans_fn, tag, steps=6000):
    torch.manual_seed(1)
    m = GPT2LMHeadModel(make_cfg()); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    trs = np.random.RandomState(7)
    def eval_acc(rs):
        tot = []
        for s in range(K):
            X = torch.from_numpy(rs.randint(0, K, (256, CTX)).astype(np.int64)); X[:, 0] = s    # content in {0..7}
            Y = torch.tensor([ans_fn(x.tolist()) for x in X])
            with torch.no_grad():
                tot.append(float((m(X).logits[:, -1, :].argmax(-1) == Y).float().mean()))
        return float(np.mean(tot))
    last = float("nan")
    for step in range(steps + 1):
        if step % 1000 == 0 or step == steps:
            m.eval(); a = eval_acc(np.random.RandomState(2024)); print(f"  [{tag}] step {step:>5} loss {last:>7.4f} fresh-content acc {a:.4f}"); m.train()
        if step == steps:
            break
        X = torch.from_numpy(trs.randint(0, K, (256, CTX)).astype(np.int64))
        Y = torch.tensor([ans_fn(x.tolist()) for x in X])
        loss = F.cross_entropy(m(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step(); last = float(loss.item())
    m.eval(); return m, eval_acc(np.random.RandomState(99))

print(f"SEL1={SEL1} SEL2={SEL2} | vocab {V}; CODE ans=c1*8+c2, LOOKUP ans=R[c1][c2]; 8^5 >> params -> code/compute FORCED")
mc, acc_c = train(ans_code, "CODE")
ml, acc_l = train(ans_lookup, "LOOKUP")
torch.save(mc.state_dict(), os.path.join(HERE, "rung3_code_model.pt"))
torch.save(ml.state_dict(), os.path.join(HERE, "rung3_lookup_model.pt"))
json.dump({"rung": 3, "design": "large output / product-code (FRESH baseline; 2 pointers, vocab 64)",
           "delta_axis": "vocabulary / large output", "SEL1": SEL1, "SEL2": SEL2, "R": R, "vocab": V,
           "function_code": "ans=X[SEL1[s]]*8+X[SEL2[s]]", "function_lookup": "ans=R[X[SEL1[s]]][X[SEL2[s]]]",
           "config": {"vocab_size": V, "n_positions": CTX, "n_embd": 32, "n_layer": 3, "n_head": 4, "n_inner": 48},
           "code_acc": round(acc_c, 4), "lookup_acc": round(acc_l, 4)},
          open(os.path.join(HERE, "rung3_code_spec.json"), "w"), indent=1)
print(f"\nFINAL: CODE acc {acc_c:.4f}, LOOKUP acc {acc_l:.4f} -> "
      f"{'both CLOSED (ready for the readout-rank read)' if min(acc_c, acc_l) > 0.95 else 'NOT both closed — interrogate'}")
print("wrote rung3_{code,lookup}_model.pt + rung3_code_spec.json")
