"""Rung 1 (pointer) — the ROUTER (hop A of the 2-hop).

The rung-1 READ closed the COPY (hop B: the distributed L1 attention block dereferences content[SEL[s]] — NOTE 8).
The ROUTER (hop A: compute the pointer SEL[s] from the selector s and route the L1 head onto position SEL[s]) was
NAMED, not traced — and `rung1_read.py` (D) left the wrinkle "h0.3 routes pos6->SEL[s] but reads pos0 in 0/8", i.e.
the L0 router at pos6 does NOT attend the selector. That is a NOTE-5 frame signal, not a content gap: the selector is
almost certainly broadcast at the CONTENT positions (queries 1-5 attend pos0) and the L1 dereference routes via its
content-position KEYS (K-composition), never checked. We trace it the base-model way — the EXACT composition readers,
NOT ablation (NOTE 8) — reusing `qk_composition_shift` (the K/Q split, check 59) + `downstream_attn_pattern` (native
attention; the from-config model has no output_attentions). NO new instrument capability (the composition reader EXISTS).

GROUND-TRUTH LEVER (this rung has one tiny_lab2 did not): SEL=[3,3,2,2,1,5,4,1] has COLLISIONS — {0,1}->3, {2,3}->2,
{4,7}->1, {5}->5, {6}->4. If the router computes a SHARED 5-state POINTER-VALUE register (s -> SEL[s] lookup, then
route by the VALUE), then selectors that share a SEL value MUST produce IDENTICAL routing; if it is 8 independent
memorized routes, same-SEL pairs need not match. The capacity argument (8^5 >> params) forces the CONTENT copy to be
composition but is SILENT on the 8-entry selector map — so one-register-vs-eight-routes is a GENUINE open fork the
collisions resolve.

PRE-REGISTRATION (sign-pinned, before looking):
  CONFIRMS  (A) some L0 head attends pos0 from the CONTENT positions (queries 1-5), s-dependently -> the selector is
                READ and broadcast there;
            (B) that head's routing into the L1 block is K-composition (content KEYS): K-comp >> |Q-comp|;
            (C) same-SEL selectors produce IDENTICAL L1 routing (within-SEL cos ~1 >> across-SEL) AND an identical
                s-dependent content-position residual -> a shared 5-state POINTER-VALUE register.
  NULL/ALT  (B) Q-comp dominates -> the selector reaches pos6's QUERY (the dereference reads s at the read position).
  KILLS the shared-register read: within-SEL cos ~ across-SEL (no collapse onto SEL value) -> 8 independent routes.

"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import downstream_attn_pattern, qk_composition_shift             # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; L = cfg.n_layer; nh = cfg.n_head
d = cfg.n_embd; dh = d // nh
POS = CTX - 1                                                       # pos6, the read position
CONTENT = task.CONTENT                                               # fixed content -> all s-dependence comes from pos0
PROBES = task.probes(spec)

ln1g = {i: npd(m.transformer.h[i].ln_1.weight) for i in range(L)}
ln1b = {i: npd(m.transformer.h[i].ln_1.bias) for i in range(L)}
Wp = {i: npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)}


def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight)
    bc = npd(m.transformer.h[i].attn.c_attn.bias)
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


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


P = {s: capture(PROBES[s]) for s in range(8)}


def headwrite(s, i, h):                                            # head (i,h)'s OV write at every position [CTX, d]
    sl = slice(h * dh, (h + 1) * dh)
    return P[s]["cin"][i][:, sl] @ Wp[i][sl, :]


def l0_pattern(s, h):                                             # native full [CTX,CTX] attention pattern, L0 head h
    WQ, bQ, WK, bK = qk(0, h)
    return downstream_attn_pattern(P[s]["ln1_in"][0], P[s]["ln1_in"][0], ln1g[0], ln1b[0], WQ, bQ, WK, bK, dh)


def l1_pattern(s, h):
    WQ, bQ, WK, bK = qk(1, h)
    return downstream_attn_pattern(P[s]["ln1_in"][1], P[s]["ln1_in"][1], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)


print(f"=== rung 1 ROUTER trace (hop A) — SEL={SEL}; content={CONTENT}; the read lands at pos{POS} ===")

# ================= (A) WHERE the selector is read =================
print("\n(A) WHERE pos0 is read — per L0 head: mean attention->pos0 by QUERY position, and the s-variance of its write")
router_score = {}
for h in range(nh):
    att0 = np.mean([l0_pattern(s, h)[:, 0] for s in range(8)], axis=0)          # mean over s of attn[:, pos0]
    W = np.stack([headwrite(s, 0, h) for s in range(8)])                        # [8, CTX, d]
    svar = np.linalg.norm(W.std(axis=0), axis=1)                               # [CTX] s-dependence of the write per position
    router_score[h] = float(svar[1:6].sum())                                   # s-broadcast into the content positions
    print(f"  h0.{h}: attn->pos0 by query {np.round(att0, 2)} ; write s-variance by pos {np.round(svar, 2)} "
          f"(content-pos s-broadcast {router_score[h]:.2f})")
router = max(router_score, key=router_score.get)
print(f"  -> the L0 ROUTER (most s-broadcast into the content positions) = h0.{router}")

# ================= (B) the ROUTING CHANNEL — K-composition (content keys) vs Q-composition (pos6 query) =================
print("\n(B) ROUTING CHANNEL — does each L0 head route the L1 dereference via the content KEYS (K-comp) or the pos6 QUERY (Q-comp)?")
for h0 in range(nh):
    kc = []; qc = []
    for h1 in range(nh):
        WQ, bQ, WK, bK = qk(1, h1)
        for s in range(8):
            cs = qk_composition_shift(P[s]["resid_in"][1], headwrite(s, 0, h0), ln1g[1], ln1b[1],
                                      WQ, bQ, WK, bK, dh, POS, SEL[s])
            kc.append(cs["kcomp"]); qc.append(cs["qcomp"])
    tag = "K-comp (content KEYS)" if abs(np.mean(kc)) > abs(np.mean(qc)) else "Q-comp (pos6 QUERY)"
    print(f"  h0.{h0} -> L1 block: K-comp {np.mean(kc):+.3f} vs Q-comp {np.mean(qc):+.3f}  -> routes via {tag}")

# ================= (C1) POINTER REGISTER — same-SEL must route IDENTICALLY (L1 attention) =================
print("\n(C1) POINTER REGISTER (L1 dereference attention) — same-SEL selectors route IDENTICALLY iff a shared 5-state register")
groups = {}
for s in range(8):
    groups.setdefault(SEL[s], []).append(s)
for h1 in range(nh):
    pats = {s: l1_pattern(s, h1)[POS, :] for s in range(8)}                     # pos6 attention distribution over positions
    peaks = {s: int(pats[s].argmax()) for s in range(8)}
    within = []; across = []
    for s in range(8):
        for t in range(s + 1, 8):
            c = float(pats[s] @ pats[t] / (np.linalg.norm(pats[s]) * np.linalg.norm(pats[t]) + 1e-12))
            (within if SEL[s] == SEL[t] else across).append(c)
    lands = all(peaks[s] == SEL[s] for s in range(8))
    print(f"  h1.{h1}: pos6 peak per s {[peaks[s] for s in range(8)]} (want SEL {SEL}; lands={lands}); "
          f"within-SEL cos {np.mean(within):.4f} >> across-SEL {np.mean(across):.4f}")

# ================= (C2) POINTER REGISTER at the residual grain — the broadcast pointer =================
print("\n(C2) THE BROADCAST POINTER (content-position residual entering block 1, s-dependent part) — same-SEL identical?")
R = np.stack([P[s]["resid_in"][1] for s in range(8)])                          # [8, CTX, d]
Rc = R - R.mean(axis=0, keepdims=True)                                         # the s-dependent component
for p in range(1, 6):
    vecs = {s: Rc[s, p] for s in range(8)}
    within = []; across = []
    for s in range(8):
        for t in range(s + 1, 8):
            ns, nt = np.linalg.norm(vecs[s]), np.linalg.norm(vecs[t])
            if ns < 1e-9 or nt < 1e-9:
                continue
            c = float(vecs[s] @ vecs[t] / (ns * nt))
            (within if SEL[s] == SEL[t] else across).append(c)
    wm = np.mean(within) if within else float("nan"); am = np.mean(across) if across else float("nan")
    print(f"  content pos{p}: s-dep residual within-SEL cos {wm:+.3f} vs across-SEL {am:+.3f}")

print(f"\nRUNG-1 ROUTER: read the selector at pos0 (A), the routing channel (B), and the pointer-register / one-vs-eight "
      f"collapse via the SEL collisions (C). Read the numbers; the printed label is a pointer, not a verdict.")
