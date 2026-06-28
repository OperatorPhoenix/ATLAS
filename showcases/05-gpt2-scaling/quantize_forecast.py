"""
quantize_forecast.py — forecast the EXACT loss impact of quantizing a layer BEFORE applying (loss-aware quantization).

Quantizing a weight matrix W -> Wq is just a specified weight change ΔW = Wq − W. So the instrument forecasts its
EXACT loss impact before applying: for the LAST MLP via the ln_f-recompute (no full forward); for ANY earlier MLP via
the SUFFIX RE-FORWARD (re-run only the blocks after it, reuse the cached prefix). Validated == the actual post-quant
loss on a held-out batch. You then pick the lowest bit-width whose forecast loss-increase is under a budget — without
ever running the quantized model. Answer key = the actual post-quant loss. Native; gpt2 124M->1.5B; float64.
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
from _common import load, npd, ce_np, SIZES, ORDER                                     # noqa: E402

HELDOUT = ["The river wound slowly through the valley, past the old mill near the church.",
           "She opened the heavy wooden door and stepped into the quiet morning light.",
           "The Eiffel Tower is located in the city of Paris."]
BITS = [8, 6, 4, 3, 2]
BUDGET = 0.10


def quantize(W, bits):                              # symmetric per-tensor round-to-grid -> ΔW = Wq - W
    scale = np.abs(W).max() / (2 ** (bits - 1) - 1)
    return np.round(W / scale) * scale - W


def block_forward(m, x, i):                         # the recon_forward per-block atoms (for the suffix re-forward)
    D = m.config.n_embd; NH = m.config.n_head; DH = D // NH; n = x.shape[0]
    h_ = m.transformer.h[i]
    hn = ln_forward(x, npd(h_.ln_1.weight), npd(h_.ln_1.bias))
    qkv = hn @ npd(h_.attn.c_attn.weight) + npd(h_.attn.c_attn.bias)
    Q, Kk, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
    z = np.zeros((n, D))
    for hd in range(NH):
        sl = slice(hd * DH, (hd + 1) * DH)
        z[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH)) @ V[:, sl]
    x = x + (z @ npd(h_.attn.c_proj.weight) + npd(h_.attn.c_proj.bias))
    pre = ln_forward(x, npd(h_.ln_2.weight), npd(h_.ln_2.bias)) @ npd(h_.mlp.c_fc.weight) + npd(h_.mlp.c_fc.bias)
    return x + (gelu_new(pre) @ npd(h_.mlp.c_proj.weight) + npd(h_.mlp.c_proj.bias))


def run(name):
    print(f"\n================  {name}  — loss-aware quantization forecast  ================")
    m, tok = load(name)
    L = m.config.n_layer
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)

    pre = []
    for text in HELDOUT:
        idl = tok(text, return_tensors="pt").input_ids[0].tolist()
        _, resid, _, internals = recon_forward(m, idl)
        pre.append((idl, resid, internals, np.array(idl[1:])))

    def forecast(layer, dW):                        # exact loss across held-out; suffix re-forward (or ln_f-only for last)
        tot = 0.0
        for idl, resid, internals, tgts in pre:
            if layer == L - 1:
                nr = resid + internals[L - 1]["act"] @ dW
            else:
                after_k = (internals[layer + 1]["resid_in"] if layer + 1 < L else resid) + internals[layer]["act"] @ dW
                x = after_k
                for j in range(layer + 1, L):
                    x = block_forward(m, x, j)
                nr = x
            tot += ce_np(np.array([U @ ln_forward(nr[t], gf, bf) for t in range(len(idl))]), tgts)
        return tot

    def actual(layer, dW):
        W = m.transformer.h[layer].mlp.c_proj.weight; W.data += torch.tensor(dW); tot = 0.0
        for idl, *_ in pre:
            ids = torch.tensor([idl])
            with torch.no_grad():
                tot += float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        W.data -= torch.tensor(dW); return tot

    base = forecast(L - 1, np.zeros_like(npd(m.transformer.h[L - 1].mlp.c_proj.weight)))
    for layer, tag in [(L - 1, f"last MLP mlp{L-1} (ln_f-recompute, 0 suffix blocks)"),
                       (L // 2, f"earlier MLP mlp{L//2} (suffix re-forward, {L-1-L//2} blocks)")]:
        print(f"  {tag}; base held-out loss {base:.5f}:")
        W = npd(m.transformer.h[layer].mlp.c_proj.weight)
        pick = None
        for b in BITS:
            dW = quantize(W, b)
            fc = forecast(layer, dW) - base; ac = actual(layer, dW) - base
            if pick is None and fc < BUDGET:
                pick = b
            print(f"     {b}-bit: forecast Δloss {fc:+.5f}  actual {ac:+.5f}  |Δ| {abs(fc-ac):.1e} "
                  f"[{'EXACT' if abs(fc-ac) < 1e-9 else 'FAIL'}]")
        print(f"     -> lowest bits with forecast Δloss < {BUDGET}: {pick}-bit (chosen WITHOUT running the quantized model)")
    return {"name": name}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Loss-aware quantization forecast.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for nm in (ORDER if a.all else [a.hf_model]):
        run(nm)
