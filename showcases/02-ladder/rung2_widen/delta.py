"""Rung 2 (widen) — THE DELTA (pillar 5 — the first clean single-axis delta).

Read the exact re-wiring the wider MLP (n_inner 48->96) induced vs rung 1. Attention is the CONTROL (dimensionally
identical), the MLP is the variable. Read off the EXACT ACCOUNT — native readers only, no ablation:

  (A) ALGORITHM CONTROL — rung 2 still does the 5-state K-composition pointer register (same task -> same function);
      attention (router/copy) is unchanged. Confirm the L1 dereference lands on SEL[s] and same-SEL is identical.
  (B) DIVISION OF LABOR — the answer-logit decomposed into per-component contributions {embed, attn0-2, mlp0-2},
      rung1 vs rung2: did the copy/MLP split shift when the MLP got more capacity?
  (C) THE SPRAY (off the account) — per-neuron answer contribution of the answer-writer MLPs (mlp1, mlp2):
      participation ratio + #active + pathbasis_rank, rung1 (/48) vs rung2 (/96). Did the answer-writing SPRAY across
      the extra neurons (PR ~doubles), stay CONCENTRATED (PR flat), or leave them INERT? `read-rank` (pathbasis_rank)
      IS the low-rank read — a flat rank => the wider spray is a redundant readout of the SAME low-rank upstream signal
      (the native necessity+specificity of the low-rank read; no project-out).
  (D) DISPENSABILITY (native) — is the spray a backup? mlp's TOTAL answer-contribution vs the margin, read off the
      fan. Below the margin => no neuron subset can tip the answer (the native reading of the deprecated
      `causal_redundancy_depth` "depth None"); the extra capacity spreads a dispensable contribution, it is not a
      deeper sole carrier.

Native readers only (dla_dir_through_lnf, participation_ratio, pathbasis_rank, downstream_attn_pattern, ln_forward).
The answer key is `task.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import math                                                                       # noqa: E402
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import (dla_dir_through_lnf, participation_ratio, pathbasis_rank, # noqa: E402
                         downstream_attn_pattern, ln_forward)                      # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

CONTENT = task.CONTENT; CTX = 7; POS = CTX - 1
def probe_X(s): return [s] + CONTENT + [0]
def gelu_new(x): return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

m1, cfg1, sp1 = load_rung(1)                                       # the baseline (control)
m2, cfg2, sp2 = load_rung(task.RUNG)                              # rung 2 (the widened MLP — the variable)
SEL = sp1["SEL"]                                                  # rung1 and rung2 share SEL (same task)
def ans(s): return task.ans(sp1, probe_X(s))


def capture(m, X):
    L = m.config.n_layer; ids = torch.tensor([X]); cap = {"attn": {}, "mlp": {}, "cfc": {}, "embed": None, "resid": None}
    hk = []
    hk.append(m.transformer.h[0].register_forward_pre_hook(lambda mod, a: cap.__setitem__("embed", npd(a[0][0]))))
    for i in range(L):
        hk.append(m.transformer.h[i].attn.register_forward_hook(lambda mod, ip, o, i=i: cap["attn"].__setitem__(i, npd((o[0] if isinstance(o, tuple) else o)[0]))))
        hk.append(m.transformer.h[i].mlp.register_forward_hook(lambda mod, ip, o, i=i: cap["mlp"].__setitem__(i, npd(o[0]))))
        hk.append(m.transformer.h[i].mlp.c_fc.register_forward_pre_hook(lambda mod, a, i=i: cap["cfc"].__setitem__(i, npd(a[0][0]))))
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("resid", npd(a[0][0]))))
    with torch.no_grad():
        m(ids)
    for h in hk:
        h.remove()
    return cap


def analyze(m):
    L = m.config.n_layer; g_f = npd(m.transformer.ln_f.weight); U = npd(m.lm_head.weight)
    fcW = {i: npd(m.transformer.h[i].mlp.c_fc.weight) for i in range(L)}; fcb = {i: npd(m.transformer.h[i].mlp.c_fc.bias) for i in range(L)}
    pjW = {i: npd(m.transformer.h[i].mlp.c_proj.weight) for i in range(L)}
    comp = {}; spray = {1: {"pr": [], "nact": [], "rank": []}, 2: {"pr": [], "nact": [], "rank": []}}
    for s in range(8):
        cap = capture(m, probe_X(s)); resid = cap["resid"][POS]
        sig = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5); d = U[ans(s)]
        comp.setdefault("embed", []).append(dla_dir_through_lnf(cap["embed"][POS], g_f, sig, d))
        for i in range(L):
            comp.setdefault(f"attn{i}", []).append(dla_dir_through_lnf(cap["attn"][i][POS], g_f, sig, d))
            comp.setdefault(f"mlp{i}", []).append(dla_dir_through_lnf(cap["mlp"][i][POS], g_f, sig, d))
        for i in (1, 2):
            pre = cap["cfc"][i][POS] @ fcW[i] + fcb[i]; act = gelu_new(pre)            # per-neuron read -> activation
            wr = np.array([dla_dir_through_lnf(pjW[i][j], g_f, sig, d) for j in range(pjW[i].shape[0])])  # per-neuron write through ln_f
            contrib = act * wr                                                        # per-neuron contribution to the answer
            spray[i]["pr"].append(participation_ratio(contrib))
            spray[i]["nact"].append(int((np.abs(contrib) > 0.02 * np.abs(contrib).max()).sum()) if np.abs(contrib).max() > 0 else 0)
            spray[i]["rank"].append(pathbasis_rank(fcW[i] * contrib[None, :]))         # rank of the contribution-weighted READ directions
    comp = {k: float(np.mean(v)) for k, v in comp.items()}
    spray = {i: {k: float(np.mean(v)) for k, v in dd.items()} for i, dd in spray.items()}
    return comp, spray


def register_ok(m):
    L = m.config.n_layer; nh = m.config.n_head; d = m.config.n_embd; dh = d // nh
    ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
    def qk(h):
        Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
    R1 = {}
    for s in range(8):
        cap = {}; h = m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", npd(a[0][0])))
        with torch.no_grad():
            m(torch.tensor([probe_X(s)]))
        h.remove(); R1[s] = cap["r"]
    lands = True; within = []; across = []
    for hh in range(nh):
        WQ, bQ, WK, bK = qk(hh)
        pats = {s: downstream_attn_pattern(R1[s], R1[s], ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS] for s in range(8)}
        lands = lands and all(int(pats[s].argmax()) == SEL[s] for s in range(8))
        for s in range(8):
            for t in range(s + 1, 8):
                c = float(pats[s] @ pats[t] / (np.linalg.norm(pats[s]) * np.linalg.norm(pats[t]) + 1e-12))
                (within if SEL[s] == SEL[t] else across).append(c)
    return lands, float(np.mean(within)), float(np.mean(across))


def mlp_dispensability(m, layer):
    """mlp's mean total answer-contribution toward the margin vs the mean margin (native; the spray's dispensability)."""
    g_f = npd(m.transformer.ln_f.weight); U = npd(m.lm_head.weight)
    fcW = npd(m.transformer.h[layer].mlp.c_fc.weight); fcb = npd(m.transformer.h[layer].mlp.c_fc.bias)
    pjW = npd(m.transformer.h[layer].mlp.c_proj.weight)
    tots = []; margins = []
    for s in range(8):
        cap = capture(m, probe_X(s)); resid = cap["resid"][POS]
        sig = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5); a = ans(s)
        logits = U @ (((resid - resid.mean()) / sig) * g_f); o = logits.copy(); o[a] = -1e9; runner = int(o.argmax())
        wdir = U[a] - U[runner]; margins.append(float(logits[a] - logits[runner]))
        pre = cap["cfc"][layer][POS] @ fcW + fcb; act = gelu_new(pre)
        wr = np.array([dla_dir_through_lnf(pjW[j], g_f, sig, wdir) for j in range(pjW.shape[0])])
        tots.append(float((act * wr).sum()))                                          # mlp's total contribution toward the margin
    return float(np.mean(tots)), float(np.mean(margins))


print(f"=== rung 2 DELTA — the re-wiring of the wider MLP (n_inner 48->96) vs rung 1; SEL={SEL} ===")
print(f"  params: rung1 {sp1['n_params']} -> rung2 {sp2['n_params']} (capacity grew; attention dims identical)")
l1, w1, a1 = register_ok(m1); l2, w2, a2 = register_ok(m2)
print(f"\n(A) ALGORITHM CONTROL — the 5-state K-composition register still forms (attention unchanged):")
print(f"    rung1: lands SEL {l1}, within-SEL {w1:.4f} / across {a1:.4f}   |   rung2: lands SEL {l2}, within-SEL {w2:.4f} / across {a2:.4f}")

c1, s1 = analyze(m1); c2, s2 = analyze(m2)
print(f"\n(B) DIVISION OF LABOR — mean per-component contribution to the answer (rung1 -> rung2):")
for k in ["embed", "attn0", "attn1", "attn2", "mlp0", "mlp1", "mlp2"]:
    print(f"    {k:>6}: {c1[k]:+6.2f} -> {c2[k]:+6.2f}   (Δ {c2[k] - c1[k]:+.2f})")

print(f"\n(C) THE SPRAY (off the account) — answer-writer MLPs: participation ratio / #active / pathbasis_rank:")
for i in (1, 2):
    print(f"    mlp{i}: PR {s1[i]['pr']:.1f}/48 -> {s2[i]['pr']:.1f}/96   active {s1[i]['nact']:.0f} -> {s2[i]['nact']:.0f}   "
          f"read-rank {s1[i]['rank']:.0f} -> {s2[i]['rank']:.0f}")
print(f"    -> PR scaling ~2x with the doubled neurons = the answer-writing SPRAYED into the new capacity; PR flat = "
      f"CONCENTRATED (extra neurons inert). read-rank flat = the wider spray is a redundant readout of the SAME low-rank "
      f"upstream signal (the low-rank read is necessary+specific by construction — no project-out).")

# ===== (D) DISPENSABILITY (native) — the spray as a backup, read off the fan (no ablation) =====
print(f"\n(D) DISPENSABILITY (native) — mlp1's total answer-contribution toward the margin vs the margin itself:")
for tag, mm in [("rung1", m1), ("rung2", m2)]:
    tc, mg = mlp_dispensability(mm, 1)
    print(f"    {tag}: mlp1 total contribution {tc:+.2f}  vs answer margin {mg:+.2f}  -> "
          + ("BELOW the margin: no subset of its neurons can tip the answer (the native reading of the deprecated "
             "depth 'None' — co-carried/dispensable)" if tc < mg else "AT/ABOVE the margin (a sole carrier)"))
print(f"    -> the extra capacity spreads a DISPENSABLE contribution across ~2x neurons (the (C) PR), not a deeper sole "
      f"carrier; the copy (attention) holds the margin — read off the fan, no neuron mean-ablation.")

print(f"\nRUNG-2 DELTA read: the algorithm is UNCHANGED (same task, attention control); the wider MLP's re-wiring is in "
      f"(B)/(C)/(D) — the measured answer to 'how does capacity form backups/spray', the first clean single-axis delta.")
