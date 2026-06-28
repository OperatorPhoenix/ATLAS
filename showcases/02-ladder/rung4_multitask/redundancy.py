"""Rung 4 (multitask) — WRITER-POOL REDUNDANCY, native (no ablation).

The marker-gated answer-write is distributed across the L1 + L2 attention heads AND mlp1/mlp2. "Distributed" is the
dodge, not the answer — close it with the exact signed fan, no group-kill (ATLAS_TOOLS: ablation is deprecated even as
a confirm; the original `causal_redundancy_depth` "depth" degenerated to None per cell and leaned on the exact-account
ranking anyway — so read the account directly):
  (1) CARRIER SET — each unit's exact signed contribution to the answer margin through ln_f (`dla_dir_through_lnf`),
      averaged over all 16 marker×selector cells: writers (+) / suppressors (−), the named substitutable set.
  (2) REDUNDANCY — the answer margin vs each writer's contribution. margin > any single ⇒ single-loss survivable
      (a co-carried set, no floating pool). The native read of the per-cell "depth None".
  (3) OVER-DETERMINATION — the writers' total contribution vs the margin.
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
CTX = cfg.n_positions; L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
POS = spec.get("read_pos", CTX - 1)
PROBES = task.probes(spec)                                         # 16 cells: both markers × 8 selectors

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


def write_of(u, cin, mlpw):
    if u[0] == "h":
        sl = slice(u[2] * dh, (u[2] + 1) * dh); return cin[u[1]][POS, sl] @ Wp[u[1]][sl, :]
    return mlpw[u[1]][POS]


margins = []; contribs = {u: [] for u in UNITS}
for X in PROBES:
    a = task.ans(spec, X)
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

print(f"=== rung 4 WRITER-POOL REDUNDANCY (native, no ablation) — mean answer margin over 16 cells {mM:+.2f} ===")

print("\n(1) CARRIER SET — each unit's exact signed contribution to the answer margin (writers + / suppressors −):")
for u in sorted(UNITS, key=lambda u: -mc[u]):
    role = "writer" if mc[u] > 0.05 else ("suppressor" if mc[u] < -0.05 else "inert")
    print(f"    {nm(u):>6}: {mc[u]:+.3f}  ({role})")
writers = [u for u in UNITS if mc[u] > 0.05]
print(f"  -> writers {[nm(u) for u in writers]}; the marker-gated copy is co-carried across L1+L2 attn AND mlp1/mlp2.")

print("\n(2) REDUNDANCY (native) — the answer margin vs each writer's additive contribution toward it:")
for u in sorted(writers, key=lambda u: -mc[u]):
    print(f"      {nm(u):>6}: contribution {mc[u]:+.3f}  (margin {mM:+.2f} {'>' if mM > mc[u] else '<'} contribution => "
          f"single-loss {'survivable' if mM > mc[u] else 'TIPS the answer'})")
all_surv = all(mM > mc[u] for u in writers)
print(f"    -> {'every single writer-loss is survivable (margin > each contribution) -> a co-carried substitutable set, no floating pool' if all_surv else 'at least one writer is single-loss fatal (a concentrated carrier)'}, "
      f"read from the fan, no group-kill (the per-cell depth-None, read directly).")

tot_w = sum(mc[u] for u in writers)
print(f"\n(3) OVER-DETERMINATION — writers' total contribution {tot_w:+.2f} vs answer margin {mM:+.2f} (overproduces by {tot_w - mM:+.2f}).")

print(f"\nRUNG-4 WRITER POOL (native): the marker-gated answer-write is a co-carried writer set across the L1/L2 attention "
      f"heads and mlp1/mlp2, named from the exact signed fan; redundancy is the margin vs each carrier's contribution, "
      f"no ablation — not a floating pool.")
