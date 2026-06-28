"""
multilayer_train.py - cheap EXACT training of ANY layer by caching the prefix (extends the exact-loss training beyond the last layer).

The residual ENTERING block k is invariant to block k's weights (it is produced by blocks 0..k-1). So you cache it
ONCE, then train block k at the cost of the SUFFIX only - forward+backward blocks k..L per step, reusing the cached
prefix. The instrument's suffix re-forward is the exact-loss guarantee. This validates:
  (a) the suffix loss (from the cached prefix) == the full-model loss (the prefix reproduces the model),
  (b) the cached-prefix gradient == the FULL autograd gradient (exact - the prefix does not depend on block k),
  (c) training a mid layer cheaply (suffix only) -> the final loss == the actual full-model loss.
Compute saving = (L - k) blocks/step instead of L. Answer key = full autograd / the actual loss. gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)

SIZES = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
ORDER = ["gpt2", "gpt2-medium", "gpt2-xl"]
TEXT = "The river wound slowly through the valley, past the old mill while children played near the church."


def load(name):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    return GPT2LMHeadModel.from_pretrained(name).double().eval(), GPT2TokenizerFast.from_pretrained(name)


def run(name):
    print(f"\n================  {name}  - cheap any-layer training via cached prefix  ================")
    m, tok = load(name)
    L = m.config.n_layer; k = L // 2
    ids = tok(TEXT, return_tensors="pt").input_ids; tgt = ids[0, 1:]
    Wk = m.transformer.h[k].mlp.c_proj.weight

    # cache the prefix = the hidden state ENTERING block k (invariant to block k's weights)
    cap = {}
    hk = m.transformer.h[k].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach()))
    with torch.no_grad():
        full0 = float(F.cross_entropy(m(ids).logits[0][:-1], tgt))
    hk.remove()
    prefix = cap["x"]                                                                 # [1, seq, d], constant

    def suffix_loss():                                                                # forward blocks k..L on the cached prefix
        x = prefix
        for j in range(k, L):
            x = m.transformer.h[j](x)[0]
        return F.cross_entropy(m.lm_head(m.transformer.ln_f(x))[0][:-1], tgt)

    # (a) the suffix loss reproduces the full-model loss
    with torch.no_grad():
        sl = float(suffix_loss())
    print(f"  (a) suffix loss (cached prefix) {sl:.6f} == full-model loss {full0:.6f}  |d| {abs(sl-full0):.1e} "
          f"[{'EXACT' if abs(sl-full0) < 1e-9 else 'FAIL'}]")

    # (b) the cached-prefix gradient == the full autograd gradient
    Wk.requires_grad_(True); Wk.grad = None
    suffix_loss().backward(); g_cheap = Wk.grad.detach().clone()
    Wk.grad = None
    F.cross_entropy(m(ids).logits[0][:-1], tgt).backward(); g_full = Wk.grad.detach().clone()
    Wk.requires_grad_(False)
    gerr = float((g_cheap - g_full).abs().max())
    print(f"  (b) cached-prefix gradient == full autograd gradient: max|d| {gerr:.1e} [{'EXACT' if gerr < 1e-9 else 'FAIL'}] "
          f"(suffix backprop touches {L-k} of {L} blocks)")

    # (c) train block k cheaply (suffix only); the final loss == the actual full-model loss
    Wk.requires_grad_(True)
    opt = torch.optim.SGD([Wk], lr=20.0)
    for _ in range(15):
        opt.zero_grad(); loss = suffix_loss(); loss.backward(); opt.step()
    Wk.requires_grad_(False)
    with torch.no_grad():
        final_suffix = float(suffix_loss()); final_full = float(F.cross_entropy(m(ids).logits[0][:-1], tgt))
    print(f"  (c) cheap mid-layer training (15 steps, suffix only): loss {full0:.5f} -> {final_suffix:.5f}; "
          f"final suffix loss == actual full loss |d| {abs(final_suffix-final_full):.1e} "
          f"[{'EXACT' if abs(final_suffix-final_full) < 1e-9 else 'FAIL'}]  (compute/step: {L-k} vs {L} blocks)")
    return {"name": name, "a": abs(sl - full0), "b": gerr, "c": abs(final_suffix - final_full), "L": L, "k": k}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cheap any-layer training via cached prefix.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== CHEAP ANY-LAYER TRAINING SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  train mlp{r['k']} of {r['L']}: suffix-loss-exact {r['a']:.0e}  grad-exact {r['b']:.0e}  "
                  f"trained-exact {r['c']:.0e}  (compute {r['L']-r['k']}/{r['L']} blocks/step)")
