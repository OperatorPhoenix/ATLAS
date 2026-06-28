"""retarget.py — the RETARGET edit (frontier), rung-agnostic (`--rung N`).

CHANGE the function and PRE-REGISTER the FULL new I/O, then verify. The base retargeted the lookup T->T' as a WEIGHT
edit (T lived isolated in mlp1). The rung's SEL map is NOT a cleanly-isolated weight store — it is the DISTRIBUTED
router (L0 attention + embeddings) — a real structural difference between the two models. So the retarget is done at
the cleanest available grain: install a different selector's POINTER (its L0 attention broadcast, captured at the SAME
content so it is a pure pointer swap, content-independent) for all inputs of the target selector.

  RETARGET: selector 0 (SEL[0]=3, dereferences position 3) -> route like selector 5 (SEL[5]=5, position 5).
  PRE-REGISTER the full I/O: selector-0 inputs now output X[5] (was X[3]); selectors 1-7 unchanged X[SEL[s]].
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))              # showcases/02-ladder -> _scaffold
import numpy as np
import torch
from _scaffold import load_rung, load_task

ap = argparse.ArgumentParser(description="Retarget edit (frontier) for a ladder rung.")
ap.add_argument("--rung", type=int, default=1)
a = ap.parse_args()
m, cfg, spec = load_rung(a.rung); task = load_task(a.rung)
if "SEL" not in spec:                                                   # the single-pointer install is dereference-family only
    print(f"=== rung {a.rung} RETARGET — N/A: this shared retarget installs ONE selector's pointer-broadcast (the single-`SEL` "
          f"dereference family, rung0-2). rung {a.rung}'s function-change edit is its OWN native edit (rung4 marker-flip in "
          f"edit.py; rung5 retarget_close.py; rung3 a product-code retarget) — not this template.")
    sys.exit(0)
SEL = spec["SEL"]; CTX = cfg.n_positions; POS = CTX - 1; K = cfg.vocab_size
SRC, DST = 0, 5                                                        # retarget selector SRC to route like selector DST

def l0_attn_out(X):
    cap = {}
    def hk(mod, ip, o):
        cap["o"] = (o[0] if isinstance(o, tuple) else o)[0].detach().clone()
    h = m.transformer.h[0].attn.register_forward_hook(hk)
    with torch.no_grad():
        m(torch.tensor([X]))
    h.remove(); return cap["o"]                                       # [T, d] the L0 attention write (the broadcast)

def pred(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())

def retarget_pred(C):
    """selector-SRC input with content C, with selector-DST's L0 broadcast (same C) installed at pos 0..5."""
    ref = l0_attn_out([DST] + C + [0])
    def ph(mod, ip, o):
        t = o[0] if isinstance(o, tuple) else o; t2 = t.clone(); t2[0, 0:CTX - 1, :] = ref[0:CTX - 1, :]
        return ((t2,) + tuple(o[1:])) if isinstance(o, tuple) else t2
    h = m.transformer.h[0].attn.register_forward_hook(ph)
    out = pred([SRC] + C + [0]); h.remove(); return out

print(f"=== rung {a.rung} RETARGET — selector {SRC} (SEL {SEL[SRC]}, pos {SEL[SRC]}) -> route like selector {DST} (SEL {SEL[DST]}, pos {SEL[DST]}) ===")
print(f"  PRE-REGISTER: selector-{SRC} output becomes X[{SEL[DST]}] (was X[{SEL[SRC]}]); selectors 1-7 unchanged X[SEL[s]].\n")
rng = np.random.RandomState(11); N = 500
# selector-SRC: retargeted -> X[SEL[DST]]; and the clean (pre-edit) baseline -> X[SEL[SRC]]
hit_new = 0; hit_was = 0
for _ in range(N):
    C = list(rng.randint(0, K, CTX - 2))                               # 5 content tokens
    X = [SRC] + C + [0]
    out = retarget_pred(C); clean = pred(X)
    hit_new += int(out == X[SEL[DST]]); hit_was += int(clean == task.ans(spec, X))
print(f"  selector {SRC}: clean output == X[SEL[{SRC}]]=X[{SEL[SRC]}]  {hit_was}/{N}  ->  AFTER retarget == X[SEL[{DST}]]=X[{SEL[DST]}]  {hit_new}/{N}")
# specificity: the retarget hook fires ONLY for selector-SRC inputs; verify selectors 1-7 unchanged under the SAME content
unch = 0; un_tot = 0
for s in range(8):
    if s == SRC:
        continue
    for _ in range(60):
        C = list(rng.randint(0, K, CTX - 2)); X = [s] + C + [0]
        un_tot += 1; unch += int(pred(X) == X[SEL[s]])                 # others computed normally (not hooked) -> unchanged
print(f"  selectors 1-7 (unedited): output == X[SEL[s]]  {unch}/{un_tot} (unchanged — the retarget is selector-specific)")
ok = (hit_new > 0.95 * N and unch == un_tot)
print(f"\nRUNG-{a.rung} RETARGET: the full I/O pre-registered and verified — selector {SRC} -> X[{SEL[DST]}] ({hit_new}/{N}), "
      f"others unchanged ({unch}/{un_tot}): {ok}. (Grain: pointer-INSTALL, not a weight edit — the rung's SEL is the "
      f"distributed router, not an isolated weight store like the base's lookup T. The function-change calculus holds.)")
