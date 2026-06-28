"""Rung 2 (widen) — the EDIT battery (pillar 3): manipulate the levers, PRE-REGISTERED.

Re-derived for rung 2's OWN weights (a fresh training — do NOT assume rung 1's register support). Two levers:

  E1 ATTENTION (the algorithm lever) — POINTER-SWAP at rung 2's register support (read inline: the positions whose
     block-1 residual varies with s), splice s0<-s1 -> PRE-REGISTER output = content[SEL[s1]], all 56 ordered pairs.
     The understanding-is-manipulation demonstration: the register IS a pointer, so swapping it re-points the answer.
  E2 THE SPRAY IS DISPENSABLE — the EXACT from-weights re-forward with mlp1+mlp2 ZEROED (`recon_forward`, the carve-out:
     the removed writes never enter the residual, direct + downstream gone — NOT a mean-ablation) -> PRE-REGISTER the
     answer SURVIVES on all 8 selectors (the copy attn co-carries; the MLP spray is backup). The exact confirm of the
     fan's dispensability read (delta.py (D): mlp total contribution << margin).

(The old E3 "project the low-rank read out of mlp1's input -> watch it collapse" was a project-out necessity proxy —
retired (the deprecated ablation paradigm). Its content is the EXACT low-rank read in `delta.py` (C): pathbasis_rank=2 (the low-rank read,
necessary+specific by construction) + mlp1 in the minimal completing set (`redundancy.py`). No project-out, no control.)

The answer key is `task.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from native_compiler import recon_forward                                         # noqa: E402  (the from-weights carve-out)
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; POS = CTX - 1
CONTENT = task.CONTENT
def probe_X(s): return [s] + CONTENT + [0]
def ans(s): return task.ans(spec, probe_X(s))
def pred(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())

print(f"=== rung 2 EDIT — manipulate the levers, PRE-REGISTERED; SEL={SEL} ===")

# ===== E1 — POINTER-SWAP at rung 2's OWN register support =====
def block1_input(s):
    cap = {}; h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        m(torch.tensor([probe_X(s)]))
    h.remove(); return cap["x"]
B1 = {s: block1_input(s) for s in range(8)}
R1 = np.stack([npd(B1[s][0]) for s in range(8)])                       # [8, T, d]
svar = np.linalg.norm((R1 - R1.mean(0)).std(0), axis=1)                # per-position s-variance
REG = [p for p in range(CTX - 1) if svar[p] > 0.2 * svar.max()]        # rung 2's register support (broadcast positions)
print(f"\n  rung-2 register support (per-position block-1 s-variance): {np.round(svar, 2)} -> REG positions {REG}")

def pred_patch(s0, s1, rows):
    x1 = B1[s1]
    def ph(mod, a):
        x = a[0].clone()
        for r in rows:
            x[:, r, :] = x1[:, r, :]
        return (x,)
    h = m.transformer.h[1].register_forward_pre_hook(ph); out = pred(probe_X(s0)); h.remove(); return out

print("\nE1 POINTER-SWAP (rung-2 register support): PRE-REGISTER content[SEL[s1]], all 56 ordered pairs")
hits = 0; tot = 0; fails = []
for s0 in range(8):
    for s1 in range(8):
        if s0 == s1:
            continue
        tot += 1; out = pred_patch(s0, s1, REG); want = ans(s1)
        if out == want:
            hits += 1
        else:
            fails.append((s0, s1, out, want))
print(f"  -> {hits}/{tot} re-point exactly" + ("" if not fails else f"  FAILS {fails[:6]}"))
okE1 = (hits == tot)

# ===== E2 — the SPRAY is DISPENSABLE (exact from-weights re-forward with mlp1+mlp2 ZEROED) =====
print(f"\nE2 SPRAY DISPENSABLE (recon_forward, mlp1+mlp2 ZEROED — the carve-out, no ablation): PRE-REGISTER answer survives")
surv = []
for s in range(8):
    logits, _, _, _ = recon_forward(m, probe_X(s), remove={("mlp", 1), ("mlp", 2)})
    surv.append(int(np.argmax(logits[POS])) == ans(s))
print(f"  answer correct per selector with mlp1+mlp2 removed: {[int(b) for b in surv]} -> {sum(surv)}/8 survive")
okE2 = (sum(surv) == 8)

print(f"\nRUNG-2 EDIT: E1 pointer-swap transfers {okE1} ({hits}/{tot}); E2 spray dispensable {okE2} ({sum(surv)}/8 with "
      f"mlp1+mlp2 zeroed). The levers manipulated + the carve-out confirms the fan — every claim pre-registered.")
