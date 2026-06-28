"""Rung 4 (multitask) — the READ (the payoff).

READ the SHARING off the EXACT account (NO patching — NOTE 8). CLONE of rung1_router.py + the cross_task_copy_test
PRINCIPLE (the OV-copy organ is task-invariant; the QK routing is task-specific). Reuses `downstream_attn_pattern` +
`qk_composition_shift` (the composition readers, checks 59).

The question: how do circuits SHARE components? The designed answer key (rung4_spec): SEL_A and SEL_B AGREE on
s in {0,1,2,3} (routing marker-invariant) and DIFFER on s in {4,5,6,7} (routing must read the marker).

PRE-REGISTRATION (sign-pinned, before looking):
  CONFIRMS (A) an L0 ROUTER head reads BOTH pos0 (marker) and pos1 (selector);
          (B) ONE SHARED COPY ORGAN: a single L1 head's pos7 attention lands on p(m,s) for ALL 16 (m,s) cells;
          (C) GENUINE MULTI-DUTY: that head's pointer is MARKER-DEPENDENT on DIFFER, MARKER-INVARIANT on AGREE;
          (D) the pointer rides the content KEYS (K-composition >> |Q-comp|).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import downstream_attn_pattern, qk_composition_shift             # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; AGREE = spec["agree_set"]; DIFFER = spec["differ_set"]
CTX = cfg.n_positions; L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh; POS = spec["read_pos"]
CONTENT = task.CONTENT
CELLS = [(mk, s) for mk in (0, 1) for s in range(8)]

ln1g = {i: m.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
ln1b = {i: m.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}
Wp = {i: m.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}


def qk(i, h):
    Wc = m.transformer.h[i].attn.c_attn.weight.detach().double().numpy()
    bc = m.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def probe_X(mk, s): return [mk, s] + CONTENT + [0]


def ptr(mk, s): return SEL_A[s] if mk == 0 else SEL_B[s]


def capture(X):
    ids = torch.tensor([X]); ln1_in = {}; cin = {}; resid_in = {}; hk = []
    for i, blk in enumerate(m.transformer.h):
        hk.append(blk.ln_1.register_forward_pre_hook(lambda mod, a, i=i: ln1_in.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda mod, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.register_forward_pre_hook(lambda mod, a, i=i: resid_in.__setitem__(i, a[0].detach()[0].double().numpy())))
    with torch.no_grad():
        _ = m(ids)
    for h in hk:
        h.remove()
    return dict(ln1_in=ln1_in, cin=cin, resid_in=resid_in)


P = {(mk, s): capture(probe_X(mk, s)) for (mk, s) in CELLS}


def headwrite(mk, s, i, h):                                        # head (i,h)'s OV write at every position [CTX, d]
    sl = slice(h * dh, (h + 1) * dh)
    return P[(mk, s)]["cin"][i][:, sl] @ Wp[i][sl, :]


def l0_pattern(mk, s, h):
    WQ, bQ, WK, bK = qk(0, h)
    return downstream_attn_pattern(P[(mk, s)]["ln1_in"][0], P[(mk, s)]["ln1_in"][0], ln1g[0], ln1b[0], WQ, bQ, WK, bK, dh)


def l1_pattern(mk, s, h):
    WQ, bQ, WK, bK = qk(1, h)
    return downstream_attn_pattern(P[(mk, s)]["ln1_in"][1], P[(mk, s)]["ln1_in"][1], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)


print(f"=== rung 4 READ — SHARING off the exact account; SEL_A={SEL_A} SEL_B={SEL_B}; AGREE={AGREE} DIFFER={DIFFER} ===")

# ============ (A) WHERE the marker (pos0) and selector (pos1) are read — the ROUTER ============
print("\n(A) WHERE pos0(marker)/pos1(selector) are read — per L0 head: mean attn->pos0 & ->pos1 (by query), write m/s-variance")
router_score = {}; marker_var = {}
for h in range(nh):
    att0 = np.mean([l0_pattern(mk, s, h)[:, 0] for (mk, s) in CELLS], axis=0)     # mean attn[:, pos0] (marker)
    att1 = np.mean([l0_pattern(mk, s, h)[:, 1] for (mk, s) in CELLS], axis=0)     # mean attn[:, pos1] (selector)
    W = np.stack([headwrite(mk, s, 0, h) for (mk, s) in CELLS])                   # [16, CTX, d]
    svar = np.linalg.norm(W.std(axis=0), axis=1)                                  # total (m,s)-dependence of the write per pos
    # marker-only dependence: variance across markers, averaged over s (held fixed) -> the MULTI-DUTY gate signal
    mvar = np.mean([np.linalg.norm(np.stack([headwrite(0, s, 0, h)[p], headwrite(1, s, 0, h)[p]]).std(0))
                    for s in range(8) for p in range(2, 7)])
    router_score[h] = float(svar[2:7].sum()); marker_var[h] = float(mvar)
    print(f"  h0.{h}: attn->pos0 {np.round(att0, 2)} | attn->pos1 {np.round(att1, 2)} | write var by pos {np.round(svar, 2)} "
          f"(content-broadcast {router_score[h]:.2f}; marker-var {mvar:.3f})")
sel_router = max(router_score, key=router_score.get)                              # the SELECTOR-reader (dominant s-broadcast)
marker_gate = max(marker_var, key=marker_var.get)                                 # the MARKER-reader (the multi-duty gate)
print(f"  -> the ROUTER is DISTRIBUTED: SELECTOR-router (max s-broadcast) = h0.{sel_router}; "
      f"MARKER-GATE (max marker-var, the multi-duty component) = h0.{marker_gate} (marker-var {marker_var[marker_gate]:.3f} "
      f">> others {sorted(round(v,3) for k,v in marker_var.items() if k!=marker_gate)})")

# ============ (B) THE SHARED COPY ORGAN — which L1 head lands on p(m,s) for ALL 16 cells, both tasks ============
print("\n(B) SHARED COPY ORGAN — per L1 head: does pos7 attention land on p(m,s) for ALL 16 (m,s)? (same head both tasks)")
organ = None
for h1 in range(nh):
    peaks = {(mk, s): int(l1_pattern(mk, s, h1)[POS, :].argmax()) for (mk, s) in CELLS}
    lands = sum(peaks[(mk, s)] == ptr(mk, s) for (mk, s) in CELLS)
    landsA = sum(peaks[(0, s)] == SEL_A[s] for s in range(8)); landsB = sum(peaks[(1, s)] == SEL_B[s] for s in range(8))
    mark = " <- SHARED COPY ORGAN" if lands == 16 else ""
    if lands == 16:
        organ = h1
    print(f"  h1.{h1}: lands on p(m,s) {lands}/16  (task A/m0 {landsA}/8, task B/m1 {landsB}/8){mark}")
print(f"  -> the SHARED dereference organ (one head, BOTH tasks) = h1.{organ}")

# ============ (C) GENUINE MULTI-DUTY — the organ's pointer is marker-gated EXACTLY on the DIFFER set ============
print("\n(C) MULTI-DUTY — the copy organ's pos7 peak per (m,s): marker-DEPENDENT on DIFFER, marker-INVARIANT on AGREE")
if organ is not None:
    pk0 = {s: int(l1_pattern(0, s, organ)[POS, :].argmax()) for s in range(8)}
    pk1 = {s: int(l1_pattern(1, s, organ)[POS, :].argmax()) for s in range(8)}
    print(f"  {'s':>2} | {'set':>6} | peak(m0) peak(m1) | SEL_A SEL_B | marker-dep? (want: DIFFER=yes, AGREE=no)")
    md_ok = True
    for s in range(8):
        st = "AGREE" if s in AGREE else "DIFFER"
        dep = pk0[s] != pk1[s]; want = (s in DIFFER)
        ok = (dep == want) and pk0[s] == SEL_A[s] and pk1[s] == SEL_B[s]; md_ok &= ok
        print(f"  {s:>2} | {st:>6} | {pk0[s]:>7} {pk1[s]:>8} | {SEL_A[s]:>5} {SEL_B[s]:>5} | dep={dep} want={want} : {ok}")
    print(f"  -> the router does GENUINE MULTI-DUTY (same selector -> different pointer by marker, EXACTLY on DIFFER): {md_ok}")

# ============ (D) ROUTING CHANNEL — K-composition (content keys) vs Q-composition (pos7 query) ============
print("\n(D) ROUTING CHANNEL — does the L0 router route the L1 dereference via the content KEYS (K-comp) or pos7 QUERY (Q-comp)?")
for h0 in range(nh):
    kc = []; qc = []
    for h1 in range(nh):
        WQ, bQ, WK, bK = qk(1, h1)
        for (mk, s) in CELLS:
            cs = qk_composition_shift(P[(mk, s)]["resid_in"][1], headwrite(mk, s, 0, h0), ln1g[1], ln1b[1],
                                      WQ, bQ, WK, bK, dh, POS, ptr(mk, s))
            kc.append(cs["kcomp"]); qc.append(cs["qcomp"])
    tag = "K-comp (content KEYS)" if abs(np.mean(kc)) > abs(np.mean(qc)) else "Q-comp (pos7 QUERY)"
    print(f"  h0.{h0} -> L1 block: K-comp {np.mean(kc):+.3f} vs Q-comp {np.mean(qc):+.3f}  -> routes via {tag}")

print(f"\nRUNG-4 READ: the COPY organ (h1.{organ}, shared+distributed) is SHARED across both tasks (lands on p(m,s) for all "
      f"16); the MARKER-GATE (h0.{marker_gate}) does GENUINE MULTI-DUTY (reads the marker -> task-conditional routing on "
      f"the DIFFER set), distinct from the SELECTOR-router (h0.{sel_router}). Read the numbers; the printed label is a pointer, not a verdict.")
