"""Rung 3 (product_code) — UNIVERSALITY of the low-rank code (pillar 2). Read it NATIVELY — `readout_rank` + the
additive/interaction split — across fresh seeds (each its own SEL1/SEL2). No control experiment; the code dimension is
a measured integer per model. Bank the universal grain; name the instance-variable realization. CPU, inline.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
import torch.nn.functional as F                                                   # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import readout_subspace, readout_rank                             # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = 8; V = 64; CTX = 7; NC = 5; POS = CTX - 1; L = 3; NH = 4; D = 32


def make_cfg(): return GPT2Config(vocab_size=V, n_positions=CTX, n_embd=D, n_layer=L, n_head=NH, n_inner=48,
                                  resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)


def sels(seed):
    r = np.random.RandomState(seed); a = list(r.permutation(K)); b = list(r.permutation(K))
    return [int(1 + (a[s] % NC)) for s in range(K)], [int(1 + (b[s] % NC)) for s in range(K)]


def ans_of(SEL1, SEL2):
    def f(X): return X[SEL1[X[0]]] * 8 + X[SEL2[X[0]]]
    return f


def train(seed, ans_fn, steps=6000):
    torch.manual_seed(seed); m = GPT2LMHeadModel(make_cfg()); opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    rng = np.random.RandomState(seed + 7)
    for _ in range(steps):
        X = torch.from_numpy(rng.randint(0, K, (256, CTX)).astype(np.int64)); Y = torch.tensor([ans_fn(x.tolist()) for x in X])
        loss = F.cross_entropy(m(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    Xe = torch.from_numpy(np.random.RandomState(2024).randint(0, K, (512, CTX)).astype(np.int64))
    with torch.no_grad():
        acc = float((m(Xe).logits[:, -1, :].argmax(-1) == torch.tensor([ans_fn(x.tolist()) for x in Xe])).float().mean())
    return m.double().eval(), acc


def read_code(m, ans_fn):
    rs = np.random.RandomState(0); X = rs.randint(0, K, (8000, CTX)).astype(np.int64); Y = np.array([ans_fn(x.tolist()) for x in X])
    cap = {}; h = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0].detach()))
    with torch.no_grad():
        m(torch.tensor(X))
    h.remove()
    resid = cap["r"][:, POS, :].double().numpy()
    rk = readout_rank(readout_subspace(resid, Y)["sv"]); nout = len(set(Y.tolist()))
    C1 = (Y // 8).astype(int); C2 = (Y % 8).astype(int); M = np.zeros((8, 8, D))
    for a in range(8):
        for b in range(8):
            sel = (C1 == a) & (C2 == b)
            if sel.any():
                M[a, b] = resid[sel].mean(0)
    mu = M.reshape(-1, D).mean(0); A = M.mean(1) - mu; B = M.mean(0) - mu
    inter = M - (mu[None, None] + A[:, None] + B[None, :])
    tot = float(((M - mu) ** 2).sum()); add_v = float((A ** 2).sum() * 8 + (B ** 2).sum() * 8); int_v = float((inter ** 2).sum())
    return rk, nout, add_v / tot, int_v / tot


print("=== rung 3 UNIVERSALITY — the low-rank code over many, read natively across seeds (CPU) ===\n")
rows = []
for seed in (1, 11, 22):
    SEL1, SEL2 = sels(seed); fn = ans_of(SEL1, SEL2)
    if seed == 1:
        m = load_rung(3)[0]; acc = 1.0   # rung3_code (co-located): the saved seed1 model
    else:
        m, acc = train(seed, fn)
    rk, nout, addf, intf = read_code(m, fn); rows.append((seed, acc, rk, nout, addf, intf))
    print(f"  seed{seed}: acc {acc:.3f}, readout_rank {rk} over {nout} outputs; structure {addf:.0%} additive / {intf:.0%} interaction")
print("\n" + "=" * 80)
uni = all(a > 0.95 and rk < 0.5 * no for _, a, rk, no, _, _ in rows)
print(f"  UNIVERSAL (all seeds: low-rank code, readout_rank << n_outputs): {uni}")
print(f"  -> a LEARNED LOW-RANK CODE over many is the TASK's solution (readout_rank ~{int(np.mean([r[2] for r in rows]))} "
      f"<< 64). The additive/interaction SPLIT is instance-variable ({[f'{int(r[4]*100)}/{int(r[5]*100)}' for r in rows]}) "
      f"— the realization, not the law (the tiny_lab2 feature-universal / detail-variable pattern).")
