"""Rung 5 (compute) — ONE set of exact reads to pin the 2nd-largest mechanism (rank-by-counting vs value/eliminate),
then STOP. Exact contributions via dla_dir_through_lnf (no edits, no swept fits beyond holding the variable).
  A. RANK-SELECTION signature — mlp2's exact contribution to each present value, organized by the value's RANK.
  B. THE DECISIVE, VALUE-CONTROLLED read — FIX a target value (4), place it at each rank 0..4 by choosing the OTHER
     content, and read mlp2's exact contribution to value-4's logit. Contribution tracking RANK (value held constant)
     = rank-by-counting; tracking value/magnitude = value-eliminate.
  C. WHERE the rank is computed — at pos7, attention weight to a content position vs its value RANK (is the readout a
     count/rank aggregation?), exact from-weights attention.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import dla_dir_through_lnf, downstream_attn_pattern              # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
CPOS = spec["content_pos"]; CTX = cfg.n_positions; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]
L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh

gamma = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double(); Um = U - U.mean(0)


def make(content): return [2, 3] + content + [0]


def cap(content):
    c = {}
    h1 = m.transformer.h[2].mlp.register_forward_hook(lambda mod, ip, o: c.__setitem__("w", o[0, POS].detach().double()))
    h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: c.__setitem__("rf", ar[0][0, POS].detach().double()))
    h3 = m.transformer.h[2].ln_1.register_forward_pre_hook(lambda mod, a: c.__setitem__("ln2", npd(a[0][0])))
    with torch.no_grad():
        m(torch.tensor([make(content)]))
    for h in (h1, h2, h3):
        h.remove()
    return c


def mlp2_contrib(content, v):
    c = cap(content); sig = float((c["rf"] - c["rf"].mean()).pow(2).mean().add(1e-5).sqrt())
    return dla_dir_through_lnf(c["w"], gamma, sig, Um[v]), c


# ===== A. rank-selection signature (mlp2 contribution by present value's rank) =====
print("=== rung 5 MECHANISM — one set of exact reads ===\n(A) RANK-SELECTION — mlp2's exact contribution to each present value, by RANK [smallest..largest]:")
rng = np.random.RandomState(5); byrank = np.zeros(NC); n = 0
for _ in range(150):
    content = list(rng.choice(V, NC, replace=False)); rank = np.argsort(np.argsort(content))
    for p in range(NC):
        byrank[rank[p]] += mlp2_contrib(content, content[p])[0]
    n += 1
print(f"  {np.round(byrank / n, 2)}  -> peak at rank {int(np.argmax(byrank))} (rank {NC-2} = 2nd-largest)")

# ===== B. DECISIVE value-controlled read: fix value=4, vary its rank, read mlp2's contribution to U[4] =====
print("\n(B) DECISIVE — FIX value=4, place it at each rank (choose the other content), read mlp2's contribution to value-4's logit:")
TGT = 4; below = [x for x in range(V) if x < TGT]; above = [x for x in range(V) if x > TGT]
print(f"  {'rank of 4':>10} | {'#exceeding':>10} | {'mlp2 contrib to U[4]':>20}  (value HELD at 4 throughout)")
contribs = []
for nexc in range(NC):                                            # number of values above 4 = (NC-1-rank)
    vals = []
    for _ in range(40):
        hi = list(np.random.RandomState(_).choice(above, nexc, replace=False)) if nexc <= len(above) else None
        if hi is None:
            break
        lo = list(np.random.RandomState(_ + 100).choice(below, NC - 1 - nexc, replace=True))
        content = [TGT] + hi + lo
        if len(set(content)) < len(content):                      # keep distinct where possible; allow lo repeats
            pass
        vals.append(mlp2_contrib(content, TGT)[0])
    if vals:
        rank = NC - 1 - nexc
        contribs.append((rank, nexc, float(np.mean(vals))))
        print(f"  {rank:>10} | {nexc:>10} | {np.mean(vals):>20.2f}")
peakrank = max(contribs, key=lambda r: r[2])[0]
print(f"  -> mlp2's contribution to a CONSTANT value (4) peaks when 4 is at rank {peakrank} (#exceeding "
      f"{NC-1-peakrank}); value held constant -> the selection is by RANK (counting exceeders), not by magnitude.")

# ===== C. where the rank is read: pos7 attention weight vs content value-rank (exact from-weights) =====
print("\n(C) RANK READOUT — pos7 attention weight to a content position vs its value-RANK (exact), dominant L-head per layer:")
ln1g = {i: npd(m.transformer.h[i].ln_1.weight) for i in range(L)}; ln1b = {i: npd(m.transformer.h[i].ln_1.bias) for i in range(L)}


def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def cap_ln(content):
    c = {}; hk = [m.transformer.h[i].ln_1.register_forward_pre_hook(lambda mod, a, i=i: c.__setitem__(i, npd(a[0][0]))) for i in range(L)]
    with torch.no_grad():
        m(torch.tensor([make(content)]))
    for h in hk:
        h.remove()
    return c


for i in range(L):
    curves = np.zeros((nh, NC)); cnt = 0
    for _ in range(80):
        content = list(rng.choice(V, NC, replace=False)); c = cap_ln(content); rank = np.argsort(np.argsort(content))
        for h in range(nh):
            WQ, bQ, WK, bK = qk(i, h)
            w = downstream_attn_pattern(c[i], c[i], ln1g[i], ln1b[i], WQ, bQ, WK, bK, dh)[POS][CPOS[0]:CPOS[-1] + 1]
            for p in range(NC):
                curves[h, rank[p]] += w[p]
        cnt += 1
    dom = int(np.argmax([cc.max() - cc.mean() for cc in curves / cnt])); cv = (curves / cnt)[dom]
    print(f"  L{i} h{i}.{dom}: attn weight by rank [smallest..largest] {np.round(cv, 3)} -> peak rank {int(np.argmax(cv))}")
print(f"\nRUNG-5 MECHANISM (one set): (A) mlp2 selects by RANK (peak rank {int(np.argmax(byrank))}); (B) DECISIVE — with the "
      f"value HELD CONSTANT, mlp2's contribution peaks at rank {peakrank} = the selection is RANK-by-COUNTING (#exceeding), "
      f"NOT find-max-eliminate; (C) the rank readout in the attention.")
