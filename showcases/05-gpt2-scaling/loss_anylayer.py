"""
loss_anylayer.py — exact loss forecast at ANY layer via the native SUFFIX RE-FORWARD (not the full forward).

Correction to the framing: a weight change at layer k does NOT need the *full* re-forward. Layers 0..k-1 are
UNCHANGED, so the native exact way is a SUFFIX re-forward — re-run only blocks k+1..L-1 (+ ln_f + unembed) from the
(cached, unchanged) residual entering block k+1, perturbed by exactly `act_k @ ΔW`. This is EXACT at any layer (machine-
zero vs the actual), and its cost is the suffix depth (L-1-k blocks), reusing the unchanged prefix. The "last MLP =
ln_f-only" forecast is just the cheapest special case (k=L-1, zero suffix blocks). So the exactness boundary
dissolves: the loss forecast is exact at every layer; only the COST varies. Native (the same atoms as recon_forward);
answer key = the model's actual post-edit loss. gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward, gelu_new                                    # noqa: E402
from exact_atlas import ln_forward, attn_scores_qk, attn_pattern                       # noqa: E402
from _common import load, npd, SIZES, ORDER                                            # noqa: E402

TEXT = "The river wound slowly through the valley, past the old mill while children played near the church."
ETA = 50.0


def block_forward(m, x, i):
    """Run transformer block i on residual x [T, d_model] from the weights (the recon_forward per-block atoms)."""
    D = m.config.n_embd; NH = m.config.n_head; DH = D // NH; n = x.shape[0]
    h_ = m.transformer.h[i]
    caW = npd(h_.attn.c_attn.weight); cab = npd(h_.attn.c_attn.bias)
    apW = npd(h_.attn.c_proj.weight); apb = npd(h_.attn.c_proj.bias)
    hn = ln_forward(x, npd(h_.ln_1.weight), npd(h_.ln_1.bias))
    qkv = hn @ caW + cab
    Q, Kk, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
    z = np.zeros((n, D))
    for hd in range(NH):
        sl = slice(hd * DH, (hd + 1) * DH)
        z[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH)) @ V[:, sl]
    x = x + (z @ apW + apb)
    pre = ln_forward(x, npd(h_.ln_2.weight), npd(h_.ln_2.bias)) @ npd(h_.mlp.c_fc.weight) + npd(h_.mlp.c_fc.bias)
    return x + (gelu_new(pre) @ npd(h_.mlp.c_proj.weight) + npd(h_.mlp.c_proj.bias))


def run(name):
    print(f"\n================  {name}  — exact loss forecast at ANY layer (suffix re-forward)  ================")
    m, tok = load(name)
    L = m.config.n_layer
    ids = tok(TEXT, return_tensors="pt").input_ids; idl = ids[0].tolist()
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)
    targets = ids[0, 1:]

    def ce_np(z):
        zz = z[:-1]; t = targets.numpy(); mx = zz.max(1, keepdims=True)
        return float((mx[:, 0] + np.log(np.exp(zz - mx).sum(1)) - zz[np.arange(len(t)), t]).mean())

    _, resid, _, internals = recon_forward(m, idl)

    def grad_step(k):
        W = m.transformer.h[k].mlp.c_proj.weight; W.requires_grad_(True); W.grad = None
        F.cross_entropy(m(ids).logits[0][:-1], targets).backward()
        dW = -ETA * npd(W.grad); W.requires_grad_(False)
        return dW

    def suffix_forecast(k, dW):
        act_k = internals[k]["act"]                                                   # last-MLP input at layer k
        after_k = (internals[k + 1]["resid_in"] if k + 1 < L else resid) + act_k @ dW # perturbed resid after block k
        x = after_k
        for j in range(k + 1, L):                                                     # re-run ONLY the suffix
            x = block_forward(m, x, j)
        z = np.array([U @ ln_forward(x[t], gf, bf) for t in range(x.shape[0])])
        return ce_np(z), L - 1 - k

    def actual(k, dW):
        W = m.transformer.h[k].mlp.c_proj.weight; W.data += torch.tensor(dW)
        with torch.no_grad():
            al = float(F.cross_entropy(m(ids).logits[0][:-1], targets))
        W.data -= torch.tensor(dW); return al

    print(f"  layer k | suffix blocks re-run | forecast loss | actual loss | |Δ|")
    for k in [0, L // 2, L - 1]:
        dW = grad_step(k)
        fc, nb = suffix_forecast(k, dW); ac = actual(k, dW)
        tag = " (k=L-1: zero suffix = the ln_f-only special case)" if k == L - 1 else ""
        print(f"  mlp{k:<4} | {nb:>3} of {L} blocks         | {fc:>11.5f} | {ac:>10.5f} | {abs(fc-ac):.1e} "
              f"[{'EXACT' if abs(fc-ac) < 1e-9 else 'FAIL'}]{tag}")
    return {"name": name, "L": L}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exact loss forecast at any layer via suffix re-forward.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for nm in (ORDER if a.all else [a.hf_model]):
        run(nm)
