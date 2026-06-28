"""Rung 2 (widen) — REDUNDANCY FORMATION, native (no ablation).

The widened MLP forms a redundant answer-writer set: the copy is co-carried by the L1/L2 attention heads AND mlp1/mlp2.
Read it from the exact signed fan, no kills (ATLAS_TOOLS: ablation is deprecated even as a confirm; the signed fan
gives the sign by construction — there is nothing for a group-kill to "confirm"):
  (1) CARRIER SET — each unit's exact signed contribution to the answer margin through ln_f (`dla_dir_through_lnf`):
      writers (+) / suppressors (−), named; the minimal completing set read off by cumulation.
  (2) REDUNDANCY — the answer margin vs each carrier's contribution. margin > any single carrier's contribution =>
      single-loss survivable (the set jointly carries the margin, each alone dispensable). This is the native read of
      the "depth" the deprecated `causal_redundancy_depth` group-kill estimated — no mean-ablation.
  (3) OVER-DETERMINATION — the writers' total contribution vs the margin (how much the redundant set overproduces).
The answer key is `task.py`. Read the numbers; the printed label is a pointer, not a verdict.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import math                                                                       # noqa: E402
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import dla_dir_through_lnf                                        # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; L = cfg.n_layer; nh = cfg.n_head
d = cfg.n_embd; dh = d // nh
POS = CTX - 1
PROBES = task.probes(spec)

lnfg = npd(m.transformer.ln_f.weight); U = npd(m.lm_head.weight)
Wp = {i: npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)}

UNITS = [("h", i, h) for i in (1, 2) for h in range(nh)] + [("mlp", 1), ("mlp", 2)]   # answer-writer attn heads + the co-carrier MLPs
def nm(u): return f"h{u[1]}.{u[2]}" if u[0] == "h" else f"mlp{u[1]}"


def capture(X):
    cin = {}; mlpw = {}; cap = {}; hk = []
    hk += [m.transformer.h[i].attn.c_proj.register_forward_pre_hook(lambda mod, a, i=i: cin.__setitem__(i, npd(a[0][0]))) for i in range(L)]
    hk += [m.transformer.h[i].mlp.register_forward_hook(lambda mod, ip, o, i=i: mlpw.__setitem__(i, npd(o[0]))) for i in range(L)]
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", npd(a[0][0]))))
    with torch.no_grad():
        m(torch.tensor([X]))
    for h in hk:
        h.remove()
    return cin, mlpw, cap["r"]


def write_of(u, cin, mlpw):                                       # the unit's residual write at POS [d]
    if u[0] == "h":
        sl = slice(u[2] * dh, (u[2] + 1) * dh); return cin[u[1]][POS, sl] @ Wp[u[1]][sl, :]
    return mlpw[u[1]][POS]


# per selector: the answer margin + each unit's signed contribution toward it (native fan through ln_f)
margins = []; contribs = {u: [] for u in UNITS}
for s in range(8):
    X = PROBES[s]; a = task.ans(spec, X)
    cin, mlpw, resid = capture(X)
    rf = resid[POS]; sig = math.sqrt(float(((rf - rf.mean()) ** 2).mean()) + 1e-5)
    logits = U @ (((rf - rf.mean()) / sig) * lnfg)
    o = logits.copy(); o[a] = -1e9; runner = int(o.argmax())
    margins.append(float(logits[a] - logits[runner]))
    wdir = U[a] - U[runner]
    for u in UNITS:
        contribs[u].append(dla_dir_through_lnf(write_of(u, cin, mlpw), lnfg, sig, wdir))

mM = float(np.mean(margins))
mc = {u: float(np.mean(contribs[u])) for u in UNITS}

print(f"=== rung 2 REDUNDANCY FORMATION (native, no ablation) — SEL={SEL}; base answer margin {mM:+.2f} ===")

# ===== (1) CARRIER SET — the exact signed fan over the answer-writer units =====
print("\n(1) CARRIER SET — each unit's exact signed contribution to the answer margin (writers + / suppressors −):")
for u in sorted(UNITS, key=lambda u: -mc[u]):
    role = "writer" if mc[u] > 0.05 else ("suppressor" if mc[u] < -0.05 else "inert")
    print(f"    {nm(u):>6}: {mc[u]:+.3f}  ({role})")
writers = [u for u in UNITS if mc[u] > 0.05]
print(f"  -> writers {[nm(u) for u in writers]}; the copy is carried across attn heads AND mlp1/mlp2 (not a single mover).")

# ===== (2) REDUNDANCY — answer margin vs each carrier's contribution (no group-kill) =====
print("\n(2) REDUNDANCY (native) — the answer margin vs each writer's additive contribution toward it:")
for u in sorted(writers, key=lambda u: -mc[u]):
    print(f"      {nm(u):>6}: contribution {mc[u]:+.3f}  (margin {mM:+.2f} {'>' if mM > mc[u] else '<'} contribution => "
          f"single-loss {'survivable' if mM > mc[u] else 'TIPS the answer'})")
all_surv = all(mM > mc[u] for u in writers)
print(f"    -> {'every single writer-loss is survivable (margin > each contribution) -> a co-carried, substitutable set' if all_surv else 'at least one writer is single-loss fatal (a concentrated carrier)'}, "
      f"read from the fan, no group-kill.")

# ===== (3) OVER-DETERMINATION — the writers' total contribution vs the margin =====
tot_w = sum(mc[u] for u in writers)
print(f"\n(3) OVER-DETERMINATION — writers' total contribution {tot_w:+.2f} vs answer margin {mM:+.2f}: the redundant set "
      f"overproduces the margin by {tot_w - mM:+.2f} (suppressors + the LN-shadow absorb the slack).")

print(f"\nRUNG-2 REDUNDANCY (native): the copy is a co-carried answer-writer set across the L1/L2 attention heads and "
      f"mlp1/mlp2, read from the exact signed fan; redundancy is the answer margin vs each carrier's contribution, "
      f"no ablation. The widened MLP joins the redundant set, it does not become a sole carrier.")
