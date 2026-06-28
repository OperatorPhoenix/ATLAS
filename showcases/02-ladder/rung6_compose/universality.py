"""
rung6_universality.py — is rung-6's m3 mechanism universal or this-seed-specific? Train 3 FRESH full-4-task models
from scratch and check the three signatures: (1) the REDUCE is value-weighted attention (some L1 head attends the
larger-value pointer >> the smaller = the welded window+weight softmax); (2) mlp2 dispensable for m3 (ablate->still
high); (3) routing is K-COMPOSITION (read_pos query ~marker-invariant). Bank only the universal grain; name the
instance-variable realizations (which/how-many heads, exact dispensability). CPU inline.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn as nn, numpy as np
from transformers import GPT2Config, GPT2LMHeadModel
from _scaffold import load_rung, npd
from exact_atlas import downstream_attn_pattern
import task

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]

train_cfg = GPT2Config(**{k: spec["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
def tgt(mk, s, c):
    return c[SEL_A[s] - C0] if mk == 0 else c[SEL_B[s] - C0] if mk == 1 else sorted(c)[NC - 2] if mk == 2 else max(c[SEL_A[s] - C0], c[SEL_B[s] - C0])
def gen(n, seed):
    rng = np.random.RandomState(seed); ids = []; Y = []; mk = []; cs = []
    for _ in range(n):
        mm = rng.randint(4); s = rng.randint(8); c = list(rng.choice(V, NC, replace=False))
        ids.append([mm, s] + c + [0]); Y.append(tgt(mm, s, c)); mk.append(mm); cs.append(c)
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long), np.array(mk), cs
def train(seed, steps=14000):
    torch.manual_seed(seed); m = GPT2LMHeadModel(train_cfg).double()
    X, Y, _, _ = gen(20000, seed + 100); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(seed)
    for _ in range(steps):
        i = rng.randint(0, X.shape[0], 256)
        loss = nn.functional.cross_entropy(m(X[i]).logits[:, POS, :], Y[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
def check(m, seed):
    Xe, Ye, mke, cse = gen(2000, seed + 7)
    with torch.no_grad():
        acc = float((m(Xe).logits[:, POS, :].argmax(1) == Ye).double().mean())
    # (1) value-weighted reduce: best L1 head's attn(max-pos)-attn(min-pos)
    ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
    Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias)
    def cap_ln1(s, c):
        d_ = {}; hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: d_.__setitem__("x", npd(a[0][0])))
        with torch.no_grad():
            m(torch.tensor([[3, s] + c + [0]]))
        hk.remove(); return d_["x"]
    rng = np.random.RandomState(1); best_gap = -1.0; best_h = -1
    for h in range(nh):
        sl = slice(h * dh, (h + 1) * dh); WQ, bQ, WK, bK = Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
        am = []; an = []
        for _ in range(150):
            s = int(rng.choice(DIFFER)); c = list(rng.choice(V, NC, replace=False)); vA, vB = c[SEL_A[s] - C0], c[SEL_B[s] - C0]
            if vA == vB:
                continue
            x = cap_ln1(s, c); w = downstream_attn_pattern(x, x, ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS]
            (am if vA > vB else an).append(w[SEL_A[s]]); (an if vA > vB else am).append(w[SEL_B[s]])
        gap = np.mean(am) - np.mean(an)
        if gap > best_gap:
            best_gap, best_h = gap, h
    # (2) mlp2 dispensable for m3
    cap = []
    h = m.transformer.h[2].mlp.register_forward_hook(lambda mod, i, o: cap.append(o.detach()[0, POS].clone()))
    with torch.no_grad():
        for s in DIFFER:
            m(torch.tensor([[3, s] + list(np.random.RandomState(s).choice(V, NC, replace=False)) + [0]]))
    h.remove(); mean2 = torch.stack(cap).mean(0)
    def ab(mod, i, o):
        o = o.clone(); o[0, POS] = mean2; return o
    hh = m.transformer.h[2].mlp.register_forward_hook(ab); m3acc = []
    with torch.no_grad():
        for i in range(len(mke)):
            if mke[i] == 3:
                o = int(m(Xe[i:i + 1]).logits[0, POS].argmax()); m3acc.append(o == max(cse[i][SEL_A[Xe[i,1].item()] - C0], cse[i][SEL_B[Xe[i,1].item()] - C0]))
    hh.remove(); mlp2_abl = float(np.mean(m3acc))
    # (3) K-comp: query marker-invariance (organ head best_h)
    sl = slice(best_h * dh, (best_h + 1) * dh); WQ, bQ = Wc[:, :d][:, sl], bc[:d][sl]
    coss = []
    for s in DIFFER:
        qv = {}
        for mk in (0, 1, 3):
            x = cap_ln1(s, [3] * NC) if mk == 3 else None
            d_ = {}; hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: d_.__setitem__("x", npd(a[0][0])))
            with torch.no_grad():
                m(torch.tensor([[mk, s] + [3] * NC + [0]]))
            hk.remove(); xn = (d_["x"] - d_["x"].mean(1, keepdims=True)) / np.sqrt(d_["x"].var(1, keepdims=True) + 1e-5) * ln1g + ln1b
            qv[mk] = xn[POS] @ WQ + bQ
        coss.append(np.dot(qv[0], qv[3]) / (np.linalg.norm(qv[0]) * np.linalg.norm(qv[3])))
    return acc, best_h, best_gap, mlp2_abl, float(np.mean(coss))

print("=== rung 6 UNIVERSALITY (3 fresh from-scratch seeds) ===")
print(f"  {'seed':>4} | {'4-task acc':>10} | {'value-wtd reduce':>22} | {'mlp2-abl m3':>11} | {'Q marker-inv (cos)':>18}")
for seed in (11, 22, 33):
    m = train(seed); acc, bh, gap, ab2, cosq = check(m, seed)
    print(f"  {seed:>4} | {acc:>10.3f} | h1.{bh} gap {gap:+.2f}{'  <-WELDED' if gap > 0.3 else '':>10} | {ab2:>11.3f} | {cosq:>18.3f}")
print("\n  read: value-weighted reduce (gap>0.3) + Q marker-invariant (cos~1) across seeds = UNIVERSAL (the welded")
print("  windowed-value softmax + K-comp routing is the TASK's solution). mlp2-abl high = dispensable-backup universal;")
print("  which head / exact dispensability = instance-variable realization.")
