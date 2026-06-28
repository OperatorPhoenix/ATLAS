"""fan_closes.py — the method's core claim, on the page: the signed fan SUMS to the logit, residual zero.

Every component of a transformer writes additively into the residual stream, and the logit is a linear readout
of the final residual through the final LayerNorm. So each component has an EXACT signed contribution to any
(target − foil) logit difference, and those contributions SUM to the logit difference BY CONSTRUCTION — the
residual is zero not because a fit converged, but because nothing was left out. That is the difference between a
read and an estimate: a nonzero residual would name a missing component, not a gap.

This is a standalone witness of that claim — a tiny randomly-initialized transformer (no training, nothing to
fit), one input, the (target − foil) logit decomposed into the signed contributions of: the embedding, each
attention layer's write, each MLP's write, and the final-LayerNorm bias. The contributions are computed from the
component writes through the exact LayerNorm linearization:

    contribution(c) = ( (write_c − mean(write_c)) · (gamma / sigma) ) · (U[target] − U[foil])

and the closure check is |logit_diff − Σ_c contribution(c)| → machine zero. Writers push the answer up (+),
suppressors push it down (−); the fan is the complete signed account.

Run:  python fan_closes.py
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64,
                     resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg).double().eval()
    t = m.transformer
    U = m.lm_head.weight.detach().double()                      # (vocab, d) unembedding
    gamma = t.ln_f.weight.detach().double(); beta = t.ln_f.bias.detach().double()

    ids = torch.tensor([[5, 9, 2, 41, 17, 8]])                  # one arbitrary input
    pos = ids.shape[1] - 1                                      # read at the last position

    # capture each component's residual write at the read position (read-only hooks — no intervention)
    writes = {}
    hooks = [t.h[i].attn.register_forward_hook(lambda mod, inp, out, i=i: writes.__setitem__(f"attn{i}", out[0].detach()[0, pos]))
             for i in range(cfg.n_layer)]
    hooks += [t.h[i].mlp.register_forward_hook(lambda mod, inp, out, i=i: writes.__setitem__(f"mlp{i}", out.detach()[0, pos]))
              for i in range(cfg.n_layer)]
    cap = {}
    hooks.append(t.ln_f.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("resid", inp[0].detach()[0, pos])))
    with torch.no_grad():
        logits = m(ids).logits[0, pos].double()
    for h in hooks:
        h.remove()

    # the embedding write (from the weights)
    writes["embed"] = (t.wte.weight.detach().double()[ids[0]] + t.wpe.weight.detach().double()[torch.arange(ids.shape[1])])[pos]

    resid = cap["resid"]
    sigma = float(resid.var(unbiased=False).add(1e-5).sqrt())   # the final-LN denominator (GPT-2 eps = 1e-5)

    # pick a target and a foil to read the (target - foil) logit
    target = int(torch.argmax(logits)); foil = int(torch.argmin(logits))
    d = U[target] - U[foil]                                     # the readout direction
    logit_diff = float(logits[target] - logits[foil])

    # the signed fan: each component's exact contribution to logit_diff through the final LayerNorm
    order = ["embed"] + [f"{k}{i}" for i in range(cfg.n_layer) for k in ("attn", "mlp")]
    fan = {}
    for c in order:
        w = writes[c]
        fan[c] = float((((w - w.mean()) * gamma / sigma) @ d))
    fan["ln_f bias"] = float(beta @ d)                          # the LN bias is a constant contribution

    total = sum(fan.values())
    residual = abs(logit_diff - total)

    print("=" * 78)
    print("THE SIGNED FAN CLOSES — a tiny transformer, the logit decomposed exactly")
    print("=" * 78)
    print(f"  model: {cfg.n_layer}L / {cfg.n_head}H / d{cfg.n_embd}, random init (nothing trained, nothing fit)")
    print(f"  reading logit[{target}] − logit[{foil}] = {logit_diff:+.6f} at position {pos}\n")
    print(f"  {'component':>10} {'signed contribution':>20}  {'role':>10}")
    for c, v in sorted(fan.items(), key=lambda kv: -abs(kv[1])):
        role = "writer +" if v > 0 else "suppressor −"
        print(f"  {c:>10} {v:>20.6f}  {role:>10}")
    print(f"  {'-'*10} {'-'*20}")
    print(f"  {'Σ fan':>10} {total:>20.6f}")
    print(f"\n  |logit_diff − Σ fan| = {residual:.2e}   "
          f"-> {'CLOSES (machine zero — a certificate, not a fit)' if residual < 1e-10 else 'OPEN (a component is missing)'}")
    print("\n  read: the fan sums to the logit BY CONSTRUCTION — the residual is zero because nothing is left out.")


if __name__ == "__main__":
    main()
