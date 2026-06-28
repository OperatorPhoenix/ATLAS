"""Rung 4 (multitask) — the EDIT battery (manipulate EVERY lever, PRE-REGISTERED). CLONE of rung1_router_edit.py +
the rung-4 MARKER-FLIP lever. The READ (rung4_read): a SHARED copy organ (h1.3/h1.0) + a MULTI-DUTY marker-gate
(h0.1) whose marker-read re-points the dereference, K-composition, exactly on the DIFFER set. So:

  E1 MARKER FLIP (the rung-4 lever) — replace cell (m=0,s)'s content-position broadcast entering block 1 with cell
     (m=1,s)'s (content tokens FIXED, so the ONLY difference is the marker-gated pointer). PRE-REGISTER output =
     content[SEL_B[s]] (task B's answer); reverse (1,s)<-(0,s) -> content[SEL_A[s]]. On AGREE this is a NO-OP
     (SEL_A==SEL_B); on DIFFER it FLIPS to the other task's answer -> the marker broadcast IS the multi-duty gate.
  E2 POINTER-SWAP within a marker — swap s0<-s1 at fixed marker (the rung-1 lever): PRE-REGISTER content[SEL_m[s1]].
  E3 CHANNEL ASYMMETRY (K vs Q) — patch the content KEYS (rows 2-6) re-points; patch the pos7 QUERY (row 7) is INERT
     (the pointer rides the content keys, K-composition; Q-comp ~ 0). PRE-REGISTER: key-patch re-points, query inert.

Native interventions only (block-1 input pre-hook).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; AGREE = spec["agree_set"]; DIFFER = spec["differ_set"]
CTX = cfg.n_positions; POS = spec["read_pos"]
CONTENT = task.CONTENT
CONTENT_ROWS = [2, 3, 4, 5, 6]


def probe_X(mk, s): return [mk, s] + CONTENT + [0]


def content_at_pos(p): return CONTENT[p - 2]                        # the content token at position p in {2..6}


def ptr(mk, s): return SEL_A[s] if mk == 0 else SEL_B[s]


def pred(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())


def block1_input(mk, s):
    cap = {}
    h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        m(torch.tensor([probe_X(mk, s)]))
    h.remove()
    return cap["x"]


def pred_patch(cell0, cell1, rows):                                # run cell0 with block-1 input rows replaced by cell1's
    x1 = block1_input(*cell1)
    def ph(mod, a):
        x = a[0].clone()
        for r in rows:
            x[:, r, :] = x1[:, r, :]
        return (x,)
    h = m.transformer.h[1].register_forward_pre_hook(ph)
    out = pred(probe_X(*cell0)); h.remove()
    return out


print(f"=== rung 4 EDIT — manipulate every lever, PRE-REGISTERED; SEL_A={SEL_A} SEL_B={SEL_B} AGREE={AGREE} DIFFER={DIFFER} ===")

# ===== E1 — MARKER FLIP: swap the marker-gated broadcast -> the OTHER task's answer (no-op on AGREE, flip on DIFFER) =====
print("\nE1 MARKER FLIP (patch content-broadcast (0,s)<-(1,s)): PRE-REG output = content[SEL_B[s]] (task B); reverse -> SEL_A")
okE1 = True
for s in range(8):
    out01 = pred_patch((0, s), (1, s), CONTENT_ROWS); pre01 = content_at_pos(SEL_B[s])     # m0 gets m1's pointer -> task B
    out10 = pred_patch((1, s), (0, s), CONTENT_ROWS); pre10 = content_at_pos(SEL_A[s])     # m1 gets m0's pointer -> task A
    clean0 = pred(probe_X(0, s))
    hit = (out01 == pre01 and out10 == pre10); okE1 &= hit
    st = "AGREE(no-op)" if s in AGREE else "DIFFER(flip)"
    print(f"  s={s} {st:>12}: (0,s)<-(1,s) -> {out01} (PRE-REG content[SEL_B={SEL_B[s]}]={pre01}) | "
          f"(1,s)<-(0,s) -> {out10} (PRE-REG content[SEL_A={SEL_A[s]}]={pre10}) | clean(m0)={clean0} : {hit}")
print(f"  -> the MARKER BROADCAST is the multi-duty gate: swapping it flips to the other task's answer EXACTLY on DIFFER: {okE1}")

# ===== E2 — POINTER-SWAP within a marker (the rung-1 lever) =====
print("\nE2 POINTER-SWAP within a marker (patch content keys s0<-s1, fixed m): PRE-REG output = content[SEL_m[s1]]")
okE2 = True
for mk, s0, s1 in [(0, 0, 5), (0, 4, 2), (0, 6, 1), (1, 0, 5), (1, 4, 2), (1, 7, 3)]:
    prereg = content_at_pos(ptr(mk, s1)); actual = pred_patch((mk, s0), (mk, s1), CONTENT_ROWS)
    hit = (actual == prereg); okE2 &= hit
    print(f"  m={mk} s0={s0}(p{ptr(mk,s0)}) <- s1={s1}(p{ptr(mk,s1)}): PRE-REG content[{ptr(mk,s1)}]={prereg}, actual {actual} : {hit}")
print(f"  -> the pointer-swap re-points EXACTLY as the register read predicts, within each task: {okE2}")

# ===== E3 — CHANNEL ASYMMETRY: keys re-point, the pos7 query is inert (K-composition, Q-comp~0) =====
print("\nE3 CHANNEL ASYMMETRY (K vs Q causally): PRE-REG content-KEY patch re-points; pos7-QUERY patch is INERT")
okE3 = True
for mk, s0, s1 in [(0, 4, 2), (1, 4, 2), (0, 5, 6)]:
    key_out = pred_patch((mk, s0), (mk, s1), CONTENT_ROWS)                         # patch content KEYS -> should re-point
    qry_out = pred_patch((mk, s0), (mk, s1), [POS])                                # patch pos7 QUERY only -> should be inert
    clean = pred(probe_X(mk, s0)); key_reg = content_at_pos(ptr(mk, s1))
    ok = (key_out == key_reg and qry_out == clean); okE3 &= ok
    print(f"  m={mk} s0={s0}<-s1={s1}: KEY-patch {key_out} (PRE-REG re-point {key_reg}) | QUERY-patch {qry_out} "
          f"(PRE-REG inert {clean}) : {ok}")
print(f"  -> the pointer rides the content KEYS (K-composition); the pos7 query carries no pointer (Q-comp~0): {okE3}")

print(f"\nRUNG-4 EDIT: marker-flip survives contact {okE1}; pointer-swap within each task {okE2}; K/Q channel asymmetry "
      f"{okE3}. The multi-task circuit is MANIPULABLE with predictions that survive contact at EVERY lever (incl. the "
      f"new marker-flip lever) — the OPERATING-NOTE-6 closure standard.")
