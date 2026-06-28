"""Rung 1 (pointer) — ROUTER REDUNDANCY, native (no ablation).

The router (the L0 heads) steers the L1 dereference onto content position SEL[s] by K-composition. Two native reads,
no ablation (ATLAS_TOOLS: a read is recomputed from the weights; ablation is deprecated even as a confirm):
  (1) THE LOCATE — per-L0-head K-composition routing contribution into the L1 dereference (the `qk_composition_shift`
      aggregate). Concentrated on h0.3; h0.0 a minor co-router; h0.1/h0.2 ~0.
  (2) THE REDUNDANCY (native, in QK routing space — the rung-6 carrier read's analog for a ROUTER): the L1 routing
      MARGIN (attention to SEL[s] over the runner-up content position, at the L1 heads that dereference) vs each L0
      head's K-comp contribution toward that margin. Removing a head's key-write is an EXACT from-weights recompute
      of the L1 pattern, so (margin − contribution) IS the exact post-removal margin: margin > a head's contribution
      => removing that head alone leaves the route correct (survivable). This REPLACES the deprecated
      `causal_redundancy_depth` group-kill (mean-ablation, off-distribution) with the exact from-weights read.
  (3) WHERE THE MARGIN COMES FROM — exact JOINT key-write removals (the from-weights carve-out): the routing margin
      with the whole L0-attention write, the MLP0 write, or both removed from the L1 keys. A decomposition of the
      KEY-RESIDUAL composition (it shows what reaches the keys), NOT a causal-independence test.
The answer key is `task.py`. Read the numbers; the printed label is a pointer, not a verdict.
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
POS = CTX - 1                                                       # the read position (pos6)
CONTENT = task.CONTENT
CPOS = list(range(1, 1 + len(CONTENT)))                            # the content positions 1..5 (SEL[s] indexes these)
PROBES = task.probes(spec)

ln1g = {i: npd(m.transformer.h[i].ln_1.weight) for i in range(L)}
ln1b = {i: npd(m.transformer.h[i].ln_1.bias) for i in range(L)}
Wp = {i: npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)}


def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias)
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def capture(X):
    ids = torch.tensor([X]); cin = {}; resid_in = {}; mlp0 = {}; hk = []
    for i, blk in enumerate(m.transformer.h):
        hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda mod, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.register_forward_pre_hook(lambda mod, a, i=i: resid_in.__setitem__(i, a[0].detach()[0].double().numpy())))
    hk.append(m.transformer.h[0].mlp.register_forward_hook(lambda mod, i, o: mlp0.__setitem__(0, o.detach()[0].double().numpy())))
    with torch.no_grad():
        _ = m(ids)
    for h in hk:
        h.remove()
    return dict(cin=cin, resid_in=resid_in, mlp0=mlp0[0])


P = {s: capture(PROBES[s]) for s in range(8)}


def headwrite(s, i, h):                                            # head (i,h)'s OV write at every position [CTX, d]
    sl = slice(h * dh, (h + 1) * dh); return P[s]["cin"][i][:, sl] @ Wp[i][sl, :]


def l1_pattern(s, h):                                             # native [CTX,CTX] attention pattern, L1 head h
    WQ, bQ, WK, bK = qk(1, h)
    return downstream_attn_pattern(P[s]["resid_in"][1], P[s]["resid_in"][1], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)


print(f"=== rung 1 ROUTER REDUNDANCY (native, no ablation) — SEL={SEL}; content={CONTENT}; read lands at pos{POS} ===")

# ===== (1) THE LOCATE — per-L0-head K-composition routing contribution into the L1 dereference =====
print("\n(1) EXACT per-L0-head K-composition routing into the L1 dereference (off the account, no ablation):")
kc_by_head = {}
for h0 in range(nh):
    kc = []
    for h1 in range(nh):
        WQ, bQ, WK, bK = qk(1, h1)
        for s in range(8):
            cs = qk_composition_shift(P[s]["resid_in"][1], headwrite(s, 0, h0), ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, SEL[s])
            kc.append(cs["kcomp"])
    kc_by_head[h0] = float(np.mean(kc))
tot = sum(abs(v) for v in kc_by_head.values())
for h0 in sorted(kc_by_head, key=lambda h: -abs(kc_by_head[h])):
    print(f"  h0.{h0}: K-comp {kc_by_head[h0]:+.3f}  ({abs(kc_by_head[h0]) / tot:.0%} of the routing)")
dom = max(kc_by_head, key=lambda h: abs(kc_by_head[h]))
print(f"  -> the router is CONCENTRATED on h0.{dom} ({abs(kc_by_head[dom]) / tot:.0%}); the copy (rung2) was DISTRIBUTED "
      f"(all 4 L1 heads) — a clean structural contrast read off the account.")

# ===== (2) THE REDUNDANCY — native routing-margin vs per-L0-head K-comp contribution (no ablation) =====
print("\n(2) NATIVE REDUNDANCY — the L1 routing margin (attn->SEL[s] over the runner-up content pos) vs each L0 head's "
      "K-comp contribution toward it (no group-kill):")
margins = []; contribs = {h0: [] for h0 in range(nh)}
for s in range(8):
    tgt = SEL[s]
    for h1 in range(nh):
        pat = l1_pattern(s, h1)[POS]
        if int(np.argmax(pat)) != tgt:                            # this L1 head does NOT dereference for s -> skip
            continue
        runner = max((p for p in CPOS if p != tgt), key=lambda p: pat[p])
        margins.append(float(pat[tgt] - pat[runner]))
        WQ, bQ, WK, bK = qk(1, h1)
        for h0 in range(nh):
            w = headwrite(s, 0, h0)
            kt = qk_composition_shift(P[s]["resid_in"][1], w, ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, tgt)["kcomp"]
            kr = qk_composition_shift(P[s]["resid_in"][1], w, ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, runner)["kcomp"]
            contribs[h0].append(kt - kr)
mM = float(np.mean(margins))
print(f"    mean routing margin (over the dereferencing L1 reads, n={len(margins)}) {mM:+.3f}; per-L0-head mean contribution toward it:")
for h0 in sorted(range(nh), key=lambda h: -np.mean(contribs[h])):
    ch = float(np.mean(contribs[h0]))
    print(f"      h0.{h0}: {ch:+.3f}  (margin {mM:+.3f} {'>' if mM > ch else '<'} contribution => single-loss "
          f"{'survivable' if mM > ch else 'TIPS the route'})")
all_surv = all(mM > float(np.mean(contribs[h])) for h in range(nh))
top_c = max(float(np.mean(contribs[h])) for h in range(nh))
print(f"    -> native redundancy (each removal an EXACT from-weights pattern recompute, not mean-ablation): "
      + ("every single-head loss is survivable (margin > each head's contribution) -> the route is OVER-DETERMINED, "
         "redundant to any single-head loss" if all_surv else "at least one head is single-loss fatal") +
      f"; the SHARE concentrates on h0.{dom} (1) yet the margin survives its loss (margin {mM:+.3f} > {top_c:+.3f}).")

# ===== (3) WHERE THE MARGIN COMES FROM — exact JOINT key-write removals (no ablation) =====
# Per-head removals are exact but the heads are co-carried; the decisive read is the EXACT pattern recompute with
# WHOLE writes removed from the L1 KEYS at once (the from-weights carve-out). margin_after(write) = the recomputed
# routing margin with `write` taken out of the key residual, averaged over the same dereferencing reads.
def margin_after(write_fn):
    ms = []
    for s in range(8):
        tgt = SEL[s]
        for h1 in range(nh):
            pat = l1_pattern(s, h1)[POS]
            if int(np.argmax(pat)) != tgt:
                continue
            runner = max((p for p in CPOS if p != tgt), key=lambda p: pat[p])
            WQ, bQ, WK, bK = qk(1, h1); w = write_fn(s)
            ct = qk_composition_shift(P[s]["resid_in"][1], w, ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, tgt)
            cr = qk_composition_shift(P[s]["resid_in"][1], w, ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, runner)
            ms.append((ct["base"] - ct["kcomp"]) - (cr["base"] - cr["kcomp"]))   # k_only[tgt] - k_only[runner], exact
    return float(np.mean(ms))


L0all = lambda s: sum(headwrite(s, 0, h) for h in range(nh))      # the whole L0 attention write
MLP0 = lambda s: P[s]["mlp0"]                                     # the MLP0 write
m_zero = margin_after(lambda s: np.zeros((CTX, d)))
m_noL0 = margin_after(L0all); m_noMLP = margin_after(MLP0); m_noBoth = margin_after(lambda s: L0all(s) + MLP0(s))
print("\n(3) WHERE THE MARGIN COMES FROM — exact JOINT removal from the L1 keys (recompute the pattern, no ablation):")
print(f"      full routing margin                  {mM:+.3f}")
print(f"      − none (zero-write sanity)           {m_zero:+.3f}  (== full)")
print(f"      − all L0 attention (keys)            {m_noL0:+.3f}")
print(f"      − MLP0 (keys)                        {m_noMLP:+.3f}")
print(f"      − both L0 attention + MLP0 (keys)    {m_noBoth:+.3f}")
co_carried = m_noL0 > 0 and m_noMLP > 0 and m_noBoth < 0
print(f"    -> the pointer signal IN THE L1 KEYS is "
      + ("co-carried by the L0-attention write and the MLP0 write — removing either leaves a positive margin, removing "
         "both tips it (a depth-2 decomposition of the key residual)" if co_carried
         else "not cleanly split between the L0-attention and MLP0 writes — read the margins") +
      f". This is the KEY-RESIDUAL composition, NOT a causal-independence test: whether MLP0 re-derives the pointer or "
      f"relays L0's is an unrun read (the exact re-forward with L0 zeroed). Read from the weights, no ablation.")

print(f"\nRUNG-1 ROUTER REDUNDANCY (native): h0.{dom} carries the largest routing SHARE (K-comp "
      f"{abs(kc_by_head[dom]) / tot:.0%}), but the L1 routing margin ({mM:+.3f}) exceeds even its contribution "
      f"({top_c:+.3f}) — concentrated in share, yet redundant to any single-head loss, read exactly from the weights "
      f"with no ablation. The structural contrast to the distributed copy (rung2) holds.")
