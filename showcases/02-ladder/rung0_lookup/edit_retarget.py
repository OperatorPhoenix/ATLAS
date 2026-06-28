"""
edit_retarget.py — THE EDITING PROGRAM, move 2: RETARGET the function. Edit the lookup permutation
T -> T' and PRE-REGISTER the full new 64-cell I/O table before running.

T' = swap T[2] <-> T[7] (1 <-> 5) — a genuine permutation change. The odd branch is T[q] (the even branch is succ,
untouched), so exactly the ODD cells with q in {2,7} change: odd-q2 1->5, odd-q7 5->1 (8 cells; the other 56 unchanged).
The edit, DERIVED (not searched): per changed q, a minimal-ripple blade keyed to its 4 odd cells + a value solved to
make the NEW answer the argmax over the old (readout-grain retarget on mlp1.c_proj). Two rank-one edits (one per q).
PRE-REGISTER: predict_edit_collateral forecasts the exact new logits (sum of the two edits) -> the predicted argmax for
ALL 64 cells == the T'-rule; then verify the model's actual I/O == T'-rule. Native tools: minimal_ripple_blade (check
62), solve_argmax_scale, predict_edit_collateral, rank_one_edit. float64 = exact.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import minimal_ripple_blade, solve_argmax_scale, predict_edit_collateral, rank_one_edit   # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = list(spec["table"]); K = cfg.vocab_size; POS = task.POS
Tn = list(T); Tn[2], Tn[7] = T[7], T[2]                                # T' = swap T[2] <-> T[7]
def rule_new(a, q): return (q + 1) % K if a % 2 == 0 else Tn[q]
cproj = m.transformer.h[1].mlp.c_proj
gf = m.transformer.ln_f.weight.detach().double().numpy(); bf = m.transformer.ln_f.bias.detach().double().numpy()
U = m.lm_head.weight.detach().double().numpy()
cells = [(a, q) for a in range(K) for q in range(K)]

def capture(a, q):
    cap = {}
    h1 = cproj.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("key", ar[0][0, POS].detach().double().numpy()))
    h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("resid", ar[0][0, POS].detach().double().numpy()))
    with torch.no_grad():
        lg = m(torch.tensor([[a, 0, 0, 0, q]])).logits[0, POS].double().numpy()
    h1.remove(); h2.remove()
    return cap["key"], cap["resid"], lg
KEY = {}; RES = {}; LG = {}
for c in cells:
    KEY[c], RES[c], LG[c] = capture(*c)

print(f"T  = {T}\nT' = {Tn}  (swap T[2]<->T[7]: 1<->5)")
print(f"=== DERIVE the retarget edits (one minimal-ripple rank-one per changed q) ===")
edits = []                                                            # list of (blade, value)
for q, old, new in [(2, T[2], Tn[2]), (7, T[7], Tn[7])]:
    tgt = [(a, q) for a in range(K) if a % 2 == 1]                    # the 4 odd cells at this q
    others = [KEY[c] for c in cells if c not in tgt]
    blade = minimal_ripple_blade([KEY[c] for c in tgt], others); bb = float(blade @ blade)
    cp = {c: float(KEY[c] @ blade / bb) for c in tgt}
    direction = U[new] - U[old]
    s = max(solve_argmax_scale(RES[c], gf, bf, U, direction, new) for c in tgt)   # the scale that fixes the worst of the 4
    value = (s / cp[tgt[0]]) * direction                             # cp equal across tgt by constraint
    edits.append((blade, value))
    print(f"  q={q}: odd cells {old}->{new}; minimal-ripple blade on {len(tgt)} cells, s={s}, RMS c_p on others "
          f"{np.sqrt(np.mean([(KEY[c] @ blade / bb)**2 for c in cells if c not in tgt])):.4f}")

# ---- PRE-REGISTER the full new I/O table (sum the two edits' exact collateral forecasts) ----
print(f"\n=== PRE-REGISTER the full 64-cell I/O table (predict_edit_collateral, exact, BEFORE applying) ===")
pred_io = {}
for c in cells:
    dlog = np.zeros(K)
    for blade, value in edits:
        for tok in range(K):
            _, d = predict_edit_collateral(RES[c], KEY[c], blade, value, gf, bf, U, tok); dlog[tok] += d
    pred_io[c] = int(np.argmax(LG[c] + dlog))
pred_matches_rule = sum(1 for c in cells if pred_io[c] == rule_new(*c))
changed_pred = [(c, int(np.argmax(LG[c])), pred_io[c]) for c in cells if pred_io[c] != int(np.argmax(LG[c]))]
print(f"  PREDICTED I/O matches the T'-rule on {pred_matches_rule}/64 cells; predicted CHANGES (cell, old->new): "
      f"{[(c, o, n) for c, o, n in changed_pred]}")

# ---- APPLY both rank-one edits and VERIFY the model computes T' ----
dWs = [torch.tensor(rank_one_edit(b, v)) for b, v in edits]
for dW in dWs:
    cproj.weight.data += dW
actual_io = {}
for c in cells:
    _, _, lg = capture(*c); actual_io[c] = int(np.argmax(lg))
for dW in dWs:
    cproj.weight.data -= dW                                          # restore (nothing committed)
pred_eq_act = sum(1 for c in cells if actual_io[c] == pred_io[c])
changed_act = {c: (int(np.argmax(LG[c])), actual_io[c]) for c in cells if actual_io[c] != int(np.argmax(LG[c]))}
intended = {(a, q): (T[q], Tn[q]) for q in (2, 7) for a in range(K) if a % 2 == 1}   # cell -> (old, new)
retarget_exact = (changed_act == intended)
# deviations from T'-rule that are NOT the retarget = the model's PRE-EXISTING defects (carried over untouched)
preexisting = [c for c in cells if actual_io[c] != rule_new(*c)]
print(f"\n=== VERIFY ===")
print(f"  the edit changed EXACTLY the 8 intended cells (T->T' swap), correct old->new: {retarget_exact}")
print(f"  PRE-REGISTER == ACTUAL on {pred_eq_act}/64 cells  (the full new I/O table was forecast EXACTLY)")
print(f"  deviations from the T'-rule: {preexisting}  (the pre-existing even-branch defect (4,2), UNTOUCHED — not the retarget)")
ok2 = (retarget_exact and pred_eq_act == 64 and preexisting == [(4, 2)])
print("  -> retarget " + ("SUCCEEDED: the model now computes the new permutation T' on the odd branch (exactly the 8 "
      "intended cells), the other 56 untouched, the full new I/O table pre-registered EXACTLY; the only T'-rule "
      "deviation is the pre-existing (4,2) defect, correctly left alone." if ok2 else "INCOMPLETE — interrogate."))
json.dump({"T": T, "Tnew": Tn, "pred_matches_rule": pred_matches_rule, "retarget_exact": bool(retarget_exact),
           "pred_eq_act": pred_eq_act, "preexisting_defects": [list(c) for c in preexisting],
           "changed": [list(c) + [o, n] for c, (o, n) in changed_act.items()]},
          open(os.path.join(HERE, "edit_retarget.json"), "w"), indent=1)
print(f"wrote edit_retarget.json")
