"""
independent_recompute.py - INDEPENDENT recompute of the keystone. A SECOND, from-scratch implementation of (1) the from-weights certify and (2) the signed-fan
GATE-R closure -- importing ZERO project code (no exact_atlas, no native_compiler). Only torch (read HF weights),
numpy (the math is mine), transformers (load).

Spans the scale range (gpt2 124M -> medium 355M -> xl 1.5B) x two behaviors (factual recall + IOI). Each is
cross-checked against the banked identity-gate numbers in outputs/gpt2_*_fp64.txt -- it reproduces both the exact
logit_diff and the signed-component count from scratch, or it doesn't.

PRE-REGISTERED (per cell): certify max|mine-model| <= 1e-9 AND fan residual <= 1e-9 AND n_components == banked AND
  logit_diff == banked (to the banked 4-digit print). KILL: any cell fails -> a bug in MY impl or a non-reproducible
  banked number (both findings; debug, do not narrate). native; float64.
"""
import argparse
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

SIZES = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
ORDER = ["gpt2", "gpt2-medium", "gpt2-xl"]
BEHAVIORS = {
    "factual": ("The capital of France is", " Paris", " London"),
    "ioi": ("When John and Mary went to the store, John gave a drink to", " Mary", " John"),
    "geo": ("The Eiffel Tower is located in the city of", " Paris", " Rome"),   # native discrimination (banked Update 4: h9.8 #1 writer +0.83)
}
# banked from outputs/gpt2_*_fp64.txt (logit_diff, n_signed_components)
BANKED = {
    ("gpt2", "factual"): (2.7228, 170), ("gpt2-medium", "factual"): (4.2443, 434), ("gpt2-xl", "factual"): (5.2151, 1298),
    ("gpt2", "ioi"): (2.5274, 170), ("gpt2-medium", "ioi"): (4.0212, 434), ("gpt2-xl", "ioi"): (2.7770, 1298),
}


def npd(t):
    return t.detach().double().numpy()


def ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def gelu_new(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def softmax_causal(scores):
    T = scores.shape[0]; s = scores.copy(); s[np.triu(np.ones((T, T)), 1).astype(bool)] = -1e30
    s = s - s.max(-1, keepdims=True); e = np.exp(s); return e / e.sum(-1, keepdims=True)


def recompute(m, tok, prompt, tgt_s, foil_s):
    cfg = m.config; L, NH, D = cfg.n_layer, cfg.n_head, cfg.n_embd; DH = D // NH
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist(); T = len(ids); rp = T - 1
    tgt = tok(tgt_s, add_special_tokens=False).input_ids[0]; foil = tok(foil_s, add_special_tokens=False).input_ids[0]
    wte = npd(m.transformer.wte.weight); wpe = npd(m.transformer.wpe.weight); U = npd(m.lm_head.weight)
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias)

    writes = {}
    x = wte[ids] + wpe[np.arange(T)]; writes["embed"] = x[rp].copy()
    for i in range(L):
        h = m.transformer.h[i]
        g1 = npd(h.ln_1.weight); b1 = npd(h.ln_1.bias); g2 = npd(h.ln_2.weight); b2 = npd(h.ln_2.bias)
        Wa = npd(h.attn.c_attn.weight); ba = npd(h.attn.c_attn.bias)
        Wo = npd(h.attn.c_proj.weight); bo = npd(h.attn.c_proj.bias)
        Wf = npd(h.mlp.c_fc.weight); bfc = npd(h.mlp.c_fc.bias); Wp = npd(h.mlp.c_proj.weight); bp = npd(h.mlp.c_proj.bias)
        qkv = ln(x, g1, b1) @ Wa + ba; Q, K, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        z = np.zeros((T, D))
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            oh = softmax_causal(Q[:, sl] @ K[:, sl].T / np.sqrt(DH)) @ V[:, sl]; z[:, sl] = oh
            writes[("h", i, hd)] = (oh @ Wo[sl, :])[rp]
        writes[("ab", i)] = bo.copy(); x = x + (z @ Wo + bo)
        mlp = gelu_new(ln(x, g2, b2) @ Wf + bfc) @ Wp + bp; writes[("mlp", i)] = mlp[rp]; x = x + mlp
    resid = x
    my_logits = ln(resid, gf, bf) @ U.T
    with torch.no_grad():
        model_logits = npd(m(torch.tensor([ids])).logits[0])
    certify = float(np.abs(my_logits - model_logits).max())

    r = resid[rp]; sigma = np.sqrt(((r - r.mean()) ** 2).mean() + 1e-5); d = U[tgt] - U[foil]
    logit_diff = float(my_logits[rp][tgt] - my_logits[rp][foil])
    contrib = {k: float(((w - w.mean()) * gf / sigma) @ d) for k, w in writes.items()}
    contrib["ln_f_bias"] = float(d @ bf)
    fan_sum = sum(contrib.values()); residual = abs(logit_diff - fan_sum)
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:4]
    return {"certify": certify, "logit_diff": logit_diff, "residual": residual, "ncomp": len(contrib), "top": top}


def run(name):
    m = GPT2LMHeadModel.from_pretrained(name).double().eval(); tok = GPT2TokenizerFast.from_pretrained(name)
    print(f"\n================  {name}  - independent keystone recompute (from scratch, no project imports)  ================")
    cfg = m.config; exp_nc = 1 + cfg.n_layer * (cfg.n_head + 2) + 1
    rows = []
    for bname, (prompt, tgt_s, foil_s) in BEHAVIORS.items():
        R = recompute(m, tok, prompt, tgt_s, foil_s); banked = BANKED.get((name, bname))
        base_ok = R["certify"] < 1e-9 and R["residual"] < 1e-9 and R["ncomp"] == exp_nc
        if banked:
            bld, bnc = banked; ok = base_ok and abs(R["logit_diff"] - bld) < 5e-4
            tag = f"logit_diff {R['logit_diff']:+.4f} (banked +{bld})  n_comp {R['ncomp']} (banked {bnc})"
        else:
            ok = base_ok; tag = f"logit_diff {R['logit_diff']:+.4f}  n_comp {R['ncomp']} (no banked ld; native read)"
        rows.append((bname, R, ok))
        print(f"  [{bname:>7}] certify {R['certify']:.1e}  {tag}  fan residual {R['residual']:.1e}  [{'PASS' if ok else 'FAIL'}]")
        print(f"            top: " + ", ".join(f"{k}:{v:+.2f}" for k, v in R["top"]))
    return name, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Independent keystone recompute across scale x behavior.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    print("\n==== INDEPENDENT KEYSTONE RECOMPUTE SUMMARY (certify + fan closure + banked cross-check) ====")
    allok = True
    for name, rows in res:
        for bname, R, ok in rows:
            allok = allok and ok
            print(f"  {name:>12} {bname:>7}: certify {R['certify']:.0e}  fan-resid {R['residual']:.0e}  "
                  f"ld {R['logit_diff']:+.4f}  ncomp {R['ncomp']}  [{'PASS' if ok else 'FAIL'}]")
    print(f"  ALL: {'PASS - keystone reproduced by independent code across scale x behavior' if allok else 'INVESTIGATE'}")
