"""Rung 3 (product_code) — the EXACT READ of the misses: find the deterministic cause of the I/O-regen misses
(the model is 100% accurate + the forward is machine-zero, so the misses are EXACTLY explainable). Reuse the original
from-weights attention (forward_recon's per-head L1 pattern), find every miss, and print the EXACT per-head L1
dereference structure.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import ln_forward, attn_scores_qk, attn_pattern                  # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL1 = spec["SEL1"]; SEL2 = spec["SEL2"]; CTX = cfg.n_positions; POS = CTX - 1
D = cfg.n_embd; NH = cfg.n_head; DH = D // NH; L = cfg.n_layer

wte = npd(m.transformer.wte.weight); wpe = npd(m.transformer.wpe.weight)
ln1w = [npd(m.transformer.h[i].ln_1.weight) for i in range(L)]; ln1b = [npd(m.transformer.h[i].ln_1.bias) for i in range(L)]
ln2w = [npd(m.transformer.h[i].ln_2.weight) for i in range(L)]; ln2b = [npd(m.transformer.h[i].ln_2.bias) for i in range(L)]
caW = [npd(m.transformer.h[i].attn.c_attn.weight) for i in range(L)]; cab = [npd(m.transformer.h[i].attn.c_attn.bias) for i in range(L)]
apW = [npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)]; apb = [npd(m.transformer.h[i].attn.c_proj.bias) for i in range(L)]
fcW = [npd(m.transformer.h[i].mlp.c_fc.weight) for i in range(L)]; fcb = [npd(m.transformer.h[i].mlp.c_fc.bias) for i in range(L)]
pjW = [npd(m.transformer.h[i].mlp.c_proj.weight) for i in range(L)]; pjb = [npd(m.transformer.h[i].mlp.c_proj.bias) for i in range(L)]


def gelu_new(x): return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def l1_perhead(ids):                                                  # EXACT per-head L1 attention row at POS (from weights)
    n = len(ids); x = wte[ids] + wpe[np.arange(n)]
    h = ln_forward(x, ln1w[0], ln1b[0]); qkv = h @ caW[0] + cab[0]; Q, Kk, Vv = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
    z = np.zeros((n, D))
    for hd in range(NH):
        sl = slice(hd * DH, (hd + 1) * DH); z[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH)) @ Vv[:, sl]
    x = x + z @ apW[0] + apb[0]
    x = x + (gelu_new(ln_forward(x, ln2w[0], ln2b[0]) @ fcW[0] + fcb[0]) @ pjW[0] + pjb[0])    # mlp0
    h1 = ln_forward(x, ln1w[1], ln1b[1]); qkv1 = h1 @ caW[1] + cab[1]; Q1, K1 = qkv1[:, :D], qkv1[:, D:2 * D]
    return [attn_pattern(attn_scores_qk(Q1[:, hh * DH:(hh + 1) * DH], K1[:, hh * DH:(hh + 1) * DH], DH))[POS] for hh in range(NH)]


def probe_X(s, C): return [s] + list(C) + [0]


def model_out(ids):
    with torch.no_grad():
        return int(m(torch.tensor([ids])).logits[0, POS].argmax())


# group heads (the certify grouping) for reference
g1 = [2, 3]; g2 = [0, 1]
rs = np.random.RandomState(0); misses = []; n = 0
for _ in range(2000):
    s = rs.randint(8); C = list(rs.randint(0, 8, CTX - 2)); ids = probe_X(s, C)
    pats = l1_perhead(ids)
    p1 = int(np.mean([pats[h][1:6] for h in g1], axis=0).argmax() + 1)
    p2 = int(np.mean([pats[h][1:6] for h in g2], axis=0).argmax() + 1)
    recon = ids[p1] * 8 + ids[p2]; out = model_out(ids); n += 1
    if recon != out:
        misses.append((s, C, p1, p2, ids[p1], ids[p2], out // 8, out % 8))
print(f"=== rung 3 EXACT READ of the misses: {len(misses)}/{n} ({100*len(misses)/n:.0f}%) ; SEL1={SEL1} SEL2={SEL2} ===")
print(f"  per miss: s, content, my(p1,p2)->(c1,c2), model(c1,c2)=(out//8,out%8), and the per-head L1 argmax + the attn weights at SEL1[s]/SEL2[s]\n")
for (s, C, p1, p2, mc1, mc2, oc1, oc2) in misses[:12]:
    ids = probe_X(s, C); pats = l1_perhead(ids)
    am = [int(p[1:6].argmax() + 1) for p in pats]
    w_at = [(round(float(pats[h][SEL1[s]]), 2), round(float(pats[h][SEL2[s]]), 2)) for h in range(NH)]
    print(f"  s={s} C={C} SEL1={SEL1[s]} SEL2={SEL2[s]} | my(p1,p2)=({p1},{p2})->c=({mc1},{mc2}) vs model c=({oc1},{oc2}) | "
          f"head argmax {am} | (attn@SEL1,attn@SEL2) per head {w_at}")
print("\n  -> read the structure: are the heads cleanly grouped per-pointer, do they attend bimodally, or does the argmax")
print("     land off SEL[s] for a deterministic reason (content collision, a head serving both pointers)? Find it EXACTLY.")
