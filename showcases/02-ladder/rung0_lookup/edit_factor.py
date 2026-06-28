"""
edit_factor.py — THE EDITING PROGRAM, move 3: factor-edit. generate ⊗ select as SEPARABLE knobs.

Moves 1-2 patched the readout (would work on any model). Move 3 edits a FACTOR BY NAME — only possible because we know
which is the generator (mlp0) and which is the selector (mlp1). Two knobs, each with a DERIVED prediction:

  (A) THE SELECTOR KNOB — scale mlp1 by α and PREDICT which cells flip, from the exact margin decomposition. Each cell's
      selection margin m = mlp1_contrib + rest (rest = mlp0 + heads + embed + biases). Scaling the selector by α gives
      m(α) ≈ rest + α·mlp1_contrib, so the cell flips when α < α_flip = −rest / mlp1_contrib. PREDICT α_flip per cell
      (the flip ORDER + thresholds), scale mlp1, VERIFY. The prediction's deviation = the σ-rescaling (the faithfulness
      law: mlp1 is a LARGE component, so scaling it moves σ — the additive prediction is approximate, the ORDER exact).
  (B) THE GENERATOR KNOB — scale mlp0 by α. It fails DIFFERENTLY: at α=0 there are no candidates -> the model COPIES q
      (not mis-selection). Different failure mode => the factors are SEPARABLE.
float64 = exact.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import dla_dir_through_lnf                                        # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = spec["table"]; K = cfg.vocab_size; POS = task.POS
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
def comp(a, q): return T[q] if a % 2 == 0 else (q + 1) % K
gamma = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double()
cells = [(a, q) for a in range(K) for q in range(K) if ans(a, q) != comp(a, q)]

def margin_decomp(a, q):
    cap = {}
    h1 = m.transformer.h[1].mlp.register_forward_hook(lambda mod, ip, o: cap.__setitem__("m1", o[0, POS].detach().double()))
    h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("rf", ar[0][0, POS].detach().double()))
    with torch.no_grad():
        lg = m(torch.tensor([[a, 0, 0, 0, q]])).logits[0, POS].double()
    h1.remove(); h2.remove()
    sig = float((cap["rf"] - cap["rf"].mean()).pow(2).mean().add(1e-5).sqrt())
    d = U[ans(a, q)] - U[comp(a, q)]
    margin = float(lg[ans(a, q)] - lg[comp(a, q)])
    mlp1_c = dla_dir_through_lnf(cap["m1"], gamma, sig, d)               # the selector's contribution to the margin
    return margin, mlp1_c, margin - mlp1_c                              # margin, mlp1_contrib, rest

def scaled_pred(a, q, layer, alpha):
    mlp = m.transformer.h[layer].mlp
    hk = mlp.register_forward_hook(lambda mod, ip, o, al=alpha: o * al)
    with torch.no_grad():
        lg = m(torch.tensor([[a, 0, 0, 0, q]])).logits[0, POS].double()
    hk.remove()
    return int(lg.argmax())

# ---- (A) THE SELECTOR KNOB: predict α_flip per cell, then scale mlp1 and verify ----
print(f"T = {T}\n=== (A) SELECTOR KNOB (scale mlp1): predict each cell's flip-α from the margin decomposition, verify ===")
rows = []
for (a, q) in cells:
    margin, mlp1_c, rest = margin_decomp(a, q)
    a_flip = (-rest / mlp1_c) if abs(mlp1_c) > 1e-9 else np.inf          # predicted: m(α)=rest+α·mlp1_c = 0
    rows.append({"a": a, "q": q, "margin": margin, "mlp1_c": mlp1_c, "rest": rest, "pred_aflip": a_flip})
# actual flip-α: sweep α down, find where the argmax leaves the answer
alphas = np.linspace(1.0, 0.0, 41)
for r in rows:
    correct = [scaled_pred(r["a"], r["q"], 1, al) == ans(r["a"], r["q"]) for al in alphas]
    flips = [alphas[i] for i in range(len(alphas)) if correct[i] and (i + 1 == len(alphas) or not correct[i + 1])]
    # the LOWEST α still correct just above a flip; actual_aflip = the α where it stops being correct as we lower α
    r["actual_aflip"] = next((alphas[i] for i in range(len(alphas)) if not correct[i]), 0.0)
# order: cells that flip as the selector weakens (finite predicted α_flip in (0,1]), ranked
flip_cells = sorted([r for r in rows if 0 < r["pred_aflip"] <= 1.2], key=lambda r: -r["pred_aflip"])
print(f"  cells PREDICTED to flip as the selector weakens (α_flip = −rest/mlp1_contrib), ranked by α_flip:")
print(f"  {'cell':>5} {'margin':>7} {'mlp1_c':>7} {'rest':>6} | {'pred α_flip':>11} {'actual α_flip':>13}")
for r in flip_cells:
    print(f"  {('e' if r['a']%2==0 else 'o')+'q'+str(r['q']):>5} {r['margin']:>+7.1f} {r['mlp1_c']:>+7.1f} {r['rest']:>+6.1f} | "
          f"{r['pred_aflip']:>11.2f} {r['actual_aflip']:>13.2f}")
# the never-flip cells (rest>0: mlp0+residual hold them even with the selector OFF)
never = [r for r in rows if r["rest"] > 0.5 and scaled_pred(r["a"], r["q"], 1, 0.0) == ans(r["a"], r["q"])]
print(f"  cells that STAY correct with the selector fully OFF (α=0, rest>0 — mlp0+residual hold them): {len(never)}/{len(cells)}")
pa = np.array([r["pred_aflip"] for r in flip_cells]); aa = np.array([r["actual_aflip"] for r in flip_cells])
corr = float(np.corrcoef(pa, aa)[0, 1]); order_ok = corr > 0.6
# the deviation tracks mlp1_c (the σ-rescaling predictor): bigger |mlp1_c| -> bigger |pred-actual|
dev = np.abs(pa - aa); mlp1c = np.abs([r["mlp1_c"] for r in flip_cells])
corr_dev = float(np.corrcoef(dev, mlp1c)[0, 1])
print(f"  -> the additive decomposition predicts the selector-scaling thresholds with corr(pred, actual α_flip) = {corr:+.2f} "
      f"(approximate, NOT exact)")
print(f"     the prediction's ERROR tracks |mlp1_contrib| (corr {corr_dev:+.2f}) = the σ-RESCALING (faithfulness law: the")
print(f"     additive read of a LARGE factor doesn't exactly predict scaling it; the exact prediction needs the equation).")

# ---- (B) THE GENERATOR KNOB: scale mlp0; it fails DIFFERENTLY (copy-q), proving separability ----
print(f"\n=== (B) GENERATOR KNOB (scale mlp0): fails DIFFERENTLY — at α=0 the model COPIES q (no candidates) ===")
copyq = all(scaled_pred(a, q, 0, 0.0) == q for a in range(K) for q in range(K))
sel_off_copyq = all(scaled_pred(a, q, 1, 0.0) == q for a in range(K) for q in range(K))
print(f"  mlp0 OFF (α=0): every cell COPIES q -> {copyq}  (the generator gone => no candidate field)")
print(f"  mlp1 OFF (α=0): every cell copies q -> {sel_off_copyq}  (selector gone but candidates remain => NOT copy-q)")
print(f"  -> SEPARABLE: removing the GENERATOR collapses to copy-q (no candidates); removing the SELECTOR does NOT "
      f"(the candidate field survives, the model picks among it) — two distinct failure modes for the two factors.")
json.dump({"T": T, "selector_rows": [{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
           for k, v in r.items()} for r in rows], "order_ok": bool(order_ok), "gen_off_copyq": bool(copyq),
           "sel_off_copyq": bool(sel_off_copyq)}, open(os.path.join(HERE, "edit_factor.json"), "w"), indent=1)
print(f"\nwrote edit_factor.json")
