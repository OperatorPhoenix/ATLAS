"""Rung 3 (product_code) — GENESIS / formation of the product code (native; readout_rank + the additive/interaction split).

Does the LOW-RANK CODE form gradually or jump, and before/after accuracy? Train fresh saving checkpoints, and at each
read readout_rank (the exact between-class subspace dimension) + the additive/interaction split off the residual geometry.
Native readers only.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root -> engine (editable install)
import torch, torch.nn.functional as F, numpy as np                              # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from exact_atlas import readout_subspace, readout_rank                           # noqa: E402

K = 8; V = 64; CTX = 7; NC = 5; POS = CTX - 1; L = 3; NH = 4; D = 32
torch.manual_seed(1); np.random.seed(1)
T2a = list(np.random.permutation(K)); SEL1 = [int(1 + (T2a[s] % NC)) for s in range(K)]
T2b = list(np.random.permutation(K)); SEL2 = [int(1 + (T2b[s] % NC)) for s in range(K)]
def ans_fn(X): return X[SEL1[X[0]]] * 8 + X[SEL2[X[0]]]
def npd(t): return t.detach().double().numpy()

def read_code(m):
    m = m.double().eval(); rs = np.random.RandomState(0); X = rs.randint(0, K, (6000, CTX)).astype(np.int64)
    Y = np.array([ans_fn(x.tolist()) for x in X])
    cap = {}; h = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0].detach()))
    with torch.no_grad():
        m(torch.tensor(X))
    h.remove(); resid = cap["r"][:, POS, :].double().numpy()
    rk = readout_rank(readout_subspace(resid, Y)["sv"]); nout = len(set(Y.tolist()))
    C1 = (Y // 8).astype(int); C2 = (Y % 8).astype(int); M = np.zeros((8, 8, D))
    for a in range(8):
        for b in range(8):
            sel = (C1 == a) & (C2 == b)
            if sel.any():
                M[a, b] = resid[sel].mean(0)
    mu = M.reshape(-1, D).mean(0); A = M.mean(1) - mu; B = M.mean(0) - mu
    inter = M - (mu[None, None] + A[:, None] + B[None, :]); tot = float(((M - mu) ** 2).sum())
    add_v = float((A ** 2).sum() * 8 + (B ** 2).sum() * 8)
    return rk, nout, add_v / tot, float((inter ** 2).sum()) / tot

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=D, n_layer=L, n_head=NH, n_inner=48, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(7)
print(f"=== rung 3 GENESIS — the product-code formation over training; SEL1={SEL1} SEL2={SEL2} ===\n")
print(f"{'step':>5} {'acc':>6} | {'readout_rank/nout':>18} | {'additive/interaction':>20}")
for step in range(3001):
    if step % 500 == 0:
        m.eval()
        Xe = torch.from_numpy(np.random.RandomState(2024).randint(0, K, (256, CTX)).astype(np.int64))
        with torch.no_grad():
            acc = float((m(Xe).logits[:, -1, :].argmax(-1) == torch.tensor([ans_fn(x.tolist()) for x in Xe])).float().mean())
        rk, nout, addf, intf = read_code(m)
        print(f"{step:>5} {acc:>6.3f} | {f'{rk}/{nout}':>18} | {f'{addf:.0%}/{intf:.0%}':>20}")
        m.train()
    if step == 3000:
        break
    X = torch.from_numpy(rng.randint(0, K, (256, CTX)).astype(np.int64)); Y = torch.tensor([ans_fn(x.tolist()) for x in X])
    loss = F.cross_entropy(m(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
print("\n  -> the FORMATION: does the LOW-RANK code (readout_rank << nout) form WITH accuracy, and does the additive/")
print("     interaction split settle early or drift? (the genesis read).")
