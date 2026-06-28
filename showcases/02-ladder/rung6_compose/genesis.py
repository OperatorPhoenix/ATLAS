"""Rung 6 (compose) — GENESIS / formation of m3 (the rung-6 increment; native).

Init from rung 5, train all 4 tasks with checkpoints, and at each read the 4 task accs + the welded-reduce signature
(best L1 head's attn(max)-attn(min) for m3). Does the value-weighted welded reduce CO-FORM with m3 accuracy, or does
accuracy arrive first (distributed / mlp2) and the welded head sharpen post-convergence? Native readers only.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import json                                                                       # noqa: E402
import torch, torch.nn as nn, numpy as np                                        # noqa: E402
from _scaffold import rung_stem                                                    # noqa: E402  (co-located paths; also puts the repo root on sys.path)
from exact_atlas import downstream_attn_pattern                                   # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402

R5 = rung_stem("rung5"); R6 = rung_stem("rung6")
sp = json.load(open(R6 + "_spec.json"))
SEL_A = sp["SEL_A"]; SEL_B = sp["SEL_B"]; CPOS = sp["content_pos"]; POS = sp["read_pos"]; V = sp["config"]["vocab_size"]; NC = sp["n_content"]; C0 = CPOS[0]
nh = sp["config"]["n_head"]; d = sp["config"]["n_embd"]; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
cfg = GPT2Config(**{k: sp["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
def tgt(mk, s, c):
    return c[SEL_A[s] - C0] if mk == 0 else c[SEL_B[s] - C0] if mk == 1 else sorted(c)[NC - 2] if mk == 2 else max(c[SEL_A[s] - C0], c[SEL_B[s] - C0])
def gen(n, seed):
    rng = np.random.RandomState(seed); ids = []; Y = []; mk = []; cs = []
    for _ in range(n):
        mm = rng.randint(4); s = rng.randint(8); c = list(rng.choice(V, NC, replace=False))
        ids.append([mm, s] + c + [0]); Y.append(tgt(mm, s, c)); mk.append(mm); cs.append(c)
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long), np.array(mk), cs
Xe, Ye, mke, cse = gen(2000, 7)
def npd(t): return t.detach().double().numpy()
def read(m):
    with torch.no_grad():
        pr = m(Xe).logits[:, POS, :].argmax(1).numpy()
    accs = {t: float(np.mean([pr[i] == int(Ye[i]) for i in range(len(pr)) if mke[i] == t])) for t in range(4)}
    ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
    Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias)
    def cap(s, c):
        dd = {}; hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: dd.__setitem__("x", npd(a[0][0])))
        with torch.no_grad():
            m(torch.tensor([[3, s] + c + [0]]))
        hk.remove(); return dd["x"]
    rng = np.random.RandomState(1); best = -1.0
    for h in range(nh):
        sl = slice(h * dh, (h + 1) * dh); WQ, bQ, WK, bK = Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
        am = []; an = []
        for _ in range(80):
            s = int(rng.choice(DIFFER)); c = list(rng.choice(V, NC, replace=False)); vA, vB = c[SEL_A[s] - C0], c[SEL_B[s] - C0]
            if vA == vB:
                continue
            w = downstream_attn_pattern(cap(s, c), cap(s, c), ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS]
            (am if vA > vB else an).append(w[SEL_A[s]]); (an if vA > vB else am).append(w[SEL_B[s]])
        best = max(best, np.mean(am) - np.mean(an))
    return accs, best

m = GPT2LMHeadModel(cfg); m.load_state_dict(torch.load(R5 + "_model.pt")); m = m.double()
Xtr, Ytr, _, _ = gen(20000, 1); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(0)
ckpts = [0, 300, 600, 1000, 1500, 2500, 4000]
print("=== rung 6 GENESIS (init from rung 5; m3 forming) ===")
print(f"  {'step':>5} | {'m0':>5} {'m1':>5} {'m2':>5} {'m3':>5} | {'reduce value-gap':>16}")
prev = 0
for ck in ckpts:
    for _ in range(ck - prev):
        i = rng.randint(0, Xtr.shape[0], 256)
        loss = nn.functional.cross_entropy(m(Xtr[i]).logits[:, POS, :], Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    prev = ck
    m.eval(); accs, gap = read(m); m.train()
    print(f"  {ck:>5} | {accs[0]:.2f}  {accs[1]:.2f}  {accs[2]:.2f}  {accs[3]:.2f} | {gap:>+16.2f}{'  <- welded reduce' if gap > 0.3 else ''}")
print("\n  read: m3 acc and the reduce value-gap rising TOGETHER => co-form. m3 acc first, gap later => accuracy via the")
print("  distributed/mlp2 path, the welded head sharpens post-convergence.")
