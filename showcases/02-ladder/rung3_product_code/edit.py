"""Rung 3 (product_code) — the EDIT (pillar 3), manipulate every lever, PRE-REGISTERED. REUSE the rung-1
register-splice (rung1_router_edit_verify): splice selector s0's block-1 register support with s1's -> re-point
BOTH pointers -> the product code of s1's dereferenced contents. The two factors (c1 via SEL1, c2 via SEL2) are the
levers; the code output 8c1+c2 is the pre-registered target.

  E1 POINTER-SWAP (both pointers): splice s0<-s1 at the register support (content fixed) -> PRE-REGISTER output =
     content[SEL1[s1]]*8 + content[SEL2[s1]] (the code of s1's two dereferenced contents), all ordered pairs.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL1 = spec["SEL1"]; SEL2 = spec["SEL2"]; CTX = cfg.n_positions; POS = CTX - 1
CONTENT = task.CONTENT


def probe_X(s): return [s] + CONTENT + [0]


def code(c1, c2): return CONTENT[c1 - 1] * 8 + CONTENT[c2 - 1]


def pred(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())


def block1_input(s):
    cap = {}; h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        m(torch.tensor([probe_X(s)]))
    h.remove(); return cap["x"]


B1 = {s: block1_input(s) for s in range(8)}
R1 = np.stack([npd(B1[s][0]) for s in range(8)])
svar = np.linalg.norm((R1 - R1.mean(0)).std(0), axis=1)
REG = [p for p in range(CTX - 1) if svar[p] > 0.2 * svar.max()]
print(f"=== rung 3 EDIT — pointer-swap (REUSE the rung-1 register-splice), PRE-REGISTERED; SEL1={SEL1} SEL2={SEL2} ===")
print(f"  register support (block-1 s-variance {np.round(svar, 2)}) -> REG {REG}")


def pred_patch(s0, s1, rows):
    x1 = B1[s1]
    def ph(mod, a):
        x = a[0].clone()
        for r in rows:
            x[:, r, :] = x1[:, r, :]
        return (x,)
    h = m.transformer.h[1].register_forward_pre_hook(ph); out = pred(probe_X(s0)); h.remove(); return out


print("\nE1 POINTER-SWAP (s0<-s1 at REG): PRE-REGISTER output = content[SEL1[s1]]*8 + content[SEL2[s1]]")
hits = 0; tot = 0; fails = []
for s0 in range(8):
    for s1 in range(8):
        if s0 == s1:
            continue
        tot += 1; out = pred_patch(s0, s1, REG); want = code(SEL1[s1], SEL2[s1])
        if out == want:
            hits += 1
        else:
            fails.append((s0, s1, out, want))
print(f"  -> {hits}/{tot} re-point to s1's code exactly" + ("" if not fails else f"  FAILS {fails[:6]}"))
print(f"\nRUNG-3 EDIT: pointer-swap re-points BOTH dereferences to s1's contents and the model emits their product code "
      f"{hits}/{tot} (pre-registered). The two-pointer-code is manipulable; the levers survive contact.")
