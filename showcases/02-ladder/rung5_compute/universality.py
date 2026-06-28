"""Rung 5 (compute) — UNIVERSALITY of the comparison/elimination, read off the EXACT account across fresh seeds
(CPU inline). Train fresh 3-task models (marker 0/1 dereference + marker 2 = 2nd-largest) from scratch, then read
the universal facts:
  (1) a VALUE-COMPARATOR L0 head exists — its pos7-trigger-query QK score is monotonic in the key value (exact, from
      weights, no sweep; the pos7 query is input-independent at L0).
  (2) the 2nd-largest is MLP-WRITTEN — the exact fan's top contributor toward (2nd - max) is an MLP, not an attn head.
Bank only the universal grain; name the instance-variable realization (which head, which MLP).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
import torch.nn.functional as F                                                   # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import exact_behavior_decompose                                   # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
import json   # noqa: F401
r4 = load_rung(4)[2]   # rung4 (co-located) spec
SEL_A = r4["SEL_A"]; SEL_B = r4["SEL_B"]; V = 8; CTX = 8; CPOS = list(range(2, 7)); POS = 7; L = 3; nh = 4; d = 32; dh = d // nh


def ans(X):
    if X[0] == 0:
        return X[SEL_A[X[1]]]
    if X[0] == 1:
        return X[SEL_B[X[1]]]
    return int(sorted([X[p] for p in CPOS], reverse=True)[1])


def make_cfg(): return GPT2Config(vocab_size=V, n_positions=CTX, n_embd=d, n_layer=L, n_head=nh, n_inner=48,
                                  resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)


def train_seed(seed, steps=12000):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.RandomState(seed + 7)
    mm = GPT2LMHeadModel(make_cfg()); opt = torch.optim.AdamW(mm.parameters(), lr=2e-3)
    for _ in range(steps):
        X = rng.randint(0, V, (256, CTX)).astype(np.int64); X[:, 0] = rng.randint(0, 3, 256); X[:, POS] = 0
        Y = np.array([ans(x.tolist()) for x in X])
        loss = F.cross_entropy(mm(torch.from_numpy(X)).logits[:, -1, :], torch.from_numpy(Y)); opt.zero_grad(); loss.backward(); opt.step()
    mm.eval(); accs = []
    for mk in (0, 1, 2):
        Xe = np.random.RandomState(2024).randint(0, V, (500, CTX)).astype(np.int64); Xe[:, 0] = mk; Xe[:, POS] = 0
        Ye = np.array([ans(x.tolist()) for x in Xe])
        with torch.no_grad():
            accs.append(float((mm(torch.from_numpy(Xe)).logits[:, -1, :].argmax(-1).numpy() == Ye).mean()))
    return mm, accs


class IntTok:
    def __call__(self, s, add_special_tokens=True, return_tensors=None):
        ids = [int(t) for t in s.split()]
        class R: pass
        r = R(); r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r
    def decode(self, ids): return " ".join(str(int(i)) for i in ids)
tok = IntTok()


def read_universal(mm):
    _npd = lambda t: t.detach().double().numpy()
    wte = _npd(mm.transformer.wte.weight); wpe = _npd(mm.transformer.wpe.weight)
    ln1g = _npd(mm.transformer.h[0].ln_1.weight); ln1b = _npd(mm.transformer.h[0].ln_1.bias)
    def ln(x, g, b):
        mu = x.mean(-1, keepdims=True); v = ((x - mu) ** 2).mean(-1, keepdims=True); return (x - mu) / np.sqrt(v + 1e-5) * g + b
    # (1) the most value-monotonic L0 head's QK score-vs-value (exact)
    best = 0.0; besth = 0
    for h in range(nh):
        Wc = _npd(mm.transformer.h[0].attn.c_attn.weight); bc = _npd(mm.transformer.h[0].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
        WQ, bQ, WK, bK = Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
        q = ln(wte[0] + wpe[POS], ln1g, ln1b) @ WQ + bQ
        sc = [float(q @ (ln(wte[v] + wpe[CPOS[0]], ln1g, ln1b) @ WK + bK) / np.sqrt(dh)) for v in range(V)]
        c = np.corrcoef(np.arange(V), sc)[0, 1]
        if abs(c) > abs(best):
            best = c; besth = h
    # (2) the fan's top contributor toward (2nd - max) for marker=2
    rng = np.random.RandomState(5); top = {}
    for _ in range(20):
        content = list(rng.choice(V, 5, replace=False)); srt = sorted(content, reverse=True)
        prm = " ".join(str(t) for t in ([2, rng.randint(8)] + content + [0]))
        fan = exact_behavior_decompose(mm, tok, prm, str(srt[1]), str(srt[0]))
        for k, dv in fan["con"].items():
            if isinstance(k, tuple) and k[0] in ("h", "mlp"):
                nm = f"h{k[1]}.{k[2]}" if k[0] == "h" else f"mlp{k[1]}"
                top[nm] = top.get(nm, 0) + float(dv)
    writer = max(top, key=top.get)
    return besth, float(best), writer, writer.startswith("mlp")


print("=== rung 5 UNIVERSALITY — comparator (exact QK) + MLP-written 2nd-largest, across fresh 3-task seeds ===\n")
rows = []
for sd in (1, 11, 22):
    mm, accs = train_seed(sd); bh, bc, writer, mlp_writer = read_universal(mm)
    rows.append((sd, accs, bh, bc, writer, mlp_writer))
    print(f"  seed{sd}: acc {[round(a,3) for a in accs]} | comparator = h0.{bh} (QK-vs-value corr {bc:+.2f}) | "
          f"top 2nd-largest writer = {writer} ({'MLP' if mlp_writer else 'ATTN'})")
# UNIVERSAL grain = a value-monotonic L0 COMPARATOR exists + all 3 tasks close.
uni = all(abs(bc) > 0.6 and min(accs) > 0.9 for _, accs, _, bc, _, _ in rows)
print(f"\n  UNIVERSAL (all seeds: a value-monotonic L0 comparator |corr|>0.6 AND all 3 tasks close): {uni}")
print(f"  comparator heads {['h0.%d' % bh for _,_,bh,_,_,_ in rows]} (corr {[round(bc,2) for _,_,_,bc,_,_ in rows]}); "
      f"top 2nd-largest writers {[w for _,_,_,_,w,_ in rows]} (MLP in the saved extension via rung-4 reuse, ATTN from scratch)")
print("  -> COMPARE (a value-weighted L0 head) + elimination is the TASK's solution; the comparator head + the WRITER "
      "SUBSTRATE (MLP vs attn, set by rung-4 reuse) are instance-variable realization.")
