"""
rung6_organ_check.py — value-controlled read: is the copy organ's apparent reduce-contribution (the +DLA on
max-over-min) a GENUINE interaction (value-weighted attention — the organ attends more to the pointer holding the
LARGER value) or an ARTIFACT (value-blind split + asymmetric unembedding geometry)? For each organ head, over DIFFER
inputs, measure attention to the MAX-holding SEL position vs the MIN-holding SEL position. Averaging over balanced
cases CANCELS any fixed position bias (a pure position bias gives attn(max-pos)==attn(min-pos)); a residual
attn(max-pos) > attn(min-pos) is genuine VALUE-weighting. Reuses downstream_attn_pattern. READ-ONLY.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from _scaffold import load_rung, npd
from exact_atlas import downstream_attn_pattern
import task

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
np.set_printoptions(precision=3, suppress=True)

ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
def cap_ln1(content, s):
    c = {}
    hk = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: c.__setitem__("x", npd(a[0][0])))
    with torch.no_grad():
        m(torch.tensor([[3, s] + content + [0]]))
    hk.remove(); return c["x"]

print("=== rung 6 ORGAN CHECK — does the copy organ attend to the LARGER pointed value? (value-weighted locate?) ===\n")
print(f"  {'head':>6} | {'attn(MAX-pos)':>13} | {'attn(MIN-pos)':>13} | {'gap':>7} | {'pos-bias A/B':>14} | verdict")
print("  " + "-" * 78)
rng = np.random.RandomState(11)
for h in range(nh):
    WQ, bQ, WK, bK = qk(1, h)
    am, an, aA, aB = [], [], [], []
    for _ in range(400):
        s = int(rng.choice(DIFFER)); content = list(rng.choice(V, NC, replace=False))
        vA, vB = content[SEL_A[s] - C0], content[SEL_B[s] - C0]
        if vA == vB:
            continue
        x = cap_ln1(content, s); w = downstream_attn_pattern(x, x, ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS]
        wA, wB = w[SEL_A[s]], w[SEL_B[s]]; aA.append(wA); aB.append(wB)
        (am if vA > vB else an).append(wA); (an if vA > vB else am).append(wB)
    mx, mn = np.mean(am), np.mean(an)
    if max(mx, mn) < 0.05:
        verd = "inert (not a locate carrier)"
    elif mx > mn + 0.03:
        verd = "VALUE-WEIGHTED (attends the larger => genuine reduce-in-locate)"
    else:
        verd = "value-blind (position split; the +DLA was the artifact, reduce is downstream)"
    print(f"  h1.{h:>1} | {mx:>13.3f} | {mn:>13.3f} | {mx-mn:>+7.3f} | {np.mean(aA):>6.3f}/{np.mean(aB):<6.3f} | {verd}")
print("\n  read: VALUE-WEIGHTED on the organ => the composition is INTERACTIVE (locate and reduce interleave in the")
print("  shared organ's value-sensitive attention — the engine's interactive-upstream fan, real). value-blind =>")
print("  clean two-stage (organ locates both, mlp2 reduces); the +DLA(max-min) was unembedding-geometry.")
