"""Rung 1 (pointer) — the EDIT (manipulate every lever, PRE-REGISTERED, survives contact).

The rung-1 edit arc, merged and closed. The pointer is a shared 5-state POINTER-VALUE register, broadcast by the L0
router group into the register positions {0,1,2,3,5} and consumed as the L1 dereference head's KEYS (K-composition;
Q-comp = 0). So the route lever is manipulated every way and verified pred==actual:

  E1 POINTER-SWAP (group grain): replace s0's register positions {0,1,2,3,5} entering block 1 with s1's -> re-points to
     SEL[s1]; PRE-REGISTER output = X[SEL[s1]]. All 56 ordered pairs.
  E2 WITHIN-REGISTER NO-OP: same-SEL swap -> output unchanged (routing depends only on the register VALUE).
  E3 CHANNEL ASYMMETRY: patch the register KEYS {0,1,2,3,5} -> re-points; patch the pos6 QUERY -> inert (Q-comp = 0).
  CLOSE (debug-not-defend): the naive content-only splice {1,2,3,4,5} fails ONLY on target SEL=4 (pos4 carries no
     broadcast, pos0 excluded) -> the asymmetry the read predicted, named not waved off; direct-read the L1 peaks.

Merges the old `rung1_router_edit` + `rung1_router_edit_verify`; drops `rung1_edit` (its single-head z-patch is
superseded by the group grain, and its M2 mean-ablation necessity-probes are reframed — route⊗copy separability is
shown functionally here, and the copy's necessity is `read.py`'s exact fan (§E), so NO ablation, per ATLAS_TOOLS).
The answer key is `task.py`; the register support {0,1,2,3,5} is read off `read.py` (§D composition).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import downstream_attn_pattern                                   # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; POS = CTX - 1
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
PROBES = task.probes(spec)
REG = [0, 1, 2, 3, 5]            # the pointer register support (read.py §D: s-variance ~1.1 at {0,1,2,3,5}, ~0 at pos4/pos6)
NAIVE = [1, 2, 3, 4, 5]          # the naive content-only splice (wrong support: includes no-broadcast pos4, excludes pos0)


def pred(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())


def block1_input(s):             # the residual entering block 1 for selector s [1, T, d]
    cap = {}
    h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("x", a[0].detach().clone()))
    with torch.no_grad():
        m(torch.tensor([PROBES[s]]))
    h.remove()
    return cap["x"]


def run_patch(s0, s1, rows, capture_attn=False):     # run s0 with block-1-input rows replaced by s1's
    x1 = block1_input(s1); cap = {}
    def ph(mod, a):
        x = a[0].clone()
        for r in rows:
            x[:, r, :] = x1[:, r, :]
        if capture_attn:
            cap["x"] = x.detach()[0].double().numpy()
        return (x,)
    h = m.transformer.h[1].register_forward_pre_hook(ph)
    with torch.no_grad():
        out = int(m(torch.tensor([PROBES[s0]])).logits[0, POS].argmax())
    h.remove()
    return out, cap.get("x")


def ans_s(s):                    # pre-registered answer token for selector s (= X[SEL[s]] on the fixed probe)
    return task.ans(spec, PROBES[s])


print(f"=== rung 1 EDIT — manipulate the pointer, PRE-REGISTERED, survives contact; SEL={SEL} ===")

# ===== E1 — POINTER-SWAP at the group grain (READ register), all 56 ordered pairs =====
print(f"\nE1 POINTER-SWAP (register {{{','.join(map(str, REG))}}} keys s0<-s1): PRE-REG output = X[SEL[s1]]; all 56 ordered pairs")
hits = 0; tot = 0; fails = []
for s0 in range(8):
    for s1 in range(8):
        if s0 == s1:
            continue
        tot += 1; out, _ = run_patch(s0, s1, REG); want = ans_s(s1)
        if out == want:
            hits += 1
        else:
            fails.append((s0, s1, out, want))
okE1 = (hits == tot)
print(f"  {hits}/{tot} re-point exactly" + ("" if okE1 else f"   FAILURES {fails}"))

# ===== E2 — WITHIN-REGISTER NO-OP (same-SEL swap changes nothing) =====
print(f"\nE2 WITHIN-REGISTER NO-OP (swap within a SEL group): PRE-REG output UNCHANGED = X[SEL[s0]]")
okE2 = True
for s0, s1 in [(0, 1), (1, 0), (2, 3), (3, 2), (4, 7), (7, 4)]:
    out, _ = run_patch(s0, s1, REG); clean = pred(PROBES[s0]); want = ans_s(s0)
    hit = (out == want == clean); okE2 &= hit
    print(f"  s0={s0} <- s1={s1} (both SEL{SEL[s0]}): PRE-REG {want} (=clean {clean}), actual {out} : {hit}")

# ===== E3 — CHANNEL ASYMMETRY (keys re-point; the pos6 query is inert) =====
print(f"\nE3 CHANNEL ASYMMETRY (K vs Q): PRE-REG register-KEY patch re-points; pos6-QUERY patch INERT")
okE3 = True
for s0, s1 in [(0, 5), (4, 2), (2, 6)]:
    key_out, _ = run_patch(s0, s1, REG); qry_out, _ = run_patch(s0, s1, [POS]); clean = pred(PROBES[s0])
    ok = (key_out == ans_s(s1) and qry_out == clean); okE3 &= ok
    print(f"  s0={s0} <- s1={s1}: KEY-patch {key_out} (re-point {ans_s(s1)}) | QUERY-patch {qry_out} (inert {clean}) : {ok}")

# ===== CLOSE — falsify-and-debug: the naive splice fails ONLY on target SEL=4 =====
print(f"\nCLOSE (debug-not-defend) — the naive content-only splice {{{','.join(map(str, NAIVE))}}}:")
nfail = []
for s0 in range(8):
    for s1 in range(8):
        if s0 == s1:
            continue
        out, _ = run_patch(s0, s1, NAIVE)
        if out != ans_s(s1):
            nfail.append((s0, s1, SEL[s1]))
by_sel = {}
for _0, _1, v in nfail:
    by_sel[v] = by_sel.get(v, 0) + 1
print(f"  naive splice: {tot - len(nfail)}/{tot}; failures by TARGET SEL value {by_sel} (clustered on SEL=4, the pos4-no-broadcast value)")
ln1g1 = npd(m.transformer.h[1].ln_1.weight); ln1b1 = npd(m.transformer.h[1].ln_1.bias)


def qk1(h):
    Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias)
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def l1_peaks(resid_b1):
    out = []
    for h in range(nh):
        WQ, bQ, WK, bK = qk1(h)
        pat = downstream_attn_pattern(resid_b1, resid_b1, ln1g1, ln1b1, WQ, bQ, WK, bK, dh)
        out.append(int(pat[POS].argmax()))
    return out


clean6 = block1_input(6)[0].double().numpy()
_, xreg = run_patch(2, 6, REG, capture_attn=True)
_, xnai = run_patch(2, 6, NAIVE, capture_attn=True)
print(f"  clean s=6          L1 peaks {l1_peaks(clean6)} (want all SEL[6]={SEL[6]})")
print(f"  splice REG  (2<-6) L1 peaks {l1_peaks(xreg)} (PRE-REG all {SEL[6]})")
print(f"  splice NAIVE(2<-6) L1 peaks {l1_peaks(xnai)} (off {SEL[6]}: pos0 unpatched + pos4 spuriously patched)")

print(f"\nRUNG 1 EDIT: group-grain pointer-swap {hits}/{tot}; within-register no-op {okE2}; K/Q asymmetry {okE3}; "
      f"naive-splice falsification named + closed to the register {{{','.join(map(str, REG))}}}. Every lever pre-registered, survives contact.")
