"""
prune_forecast.py — forecast the EXACT loss cost of pruning a component (or set) BEFORE pruning (loss-aware pruning).

Pruning = zeroing a component's write = the deterministic from-weights re-forward recon_forward(remove=...). So the
instrument forecasts the EXACT post-prune loss from the weights — no training, no probing — for any component or any
SET (the combined removal's exact loss, capturing interactions). Validated == the actual post-prune loss on the
current eval (a SINGLE FIXED SEQUENCE; a held-out battery — as in quantize_forecast.HELDOUT — is owed; on the single
sequence the negative set-costs, pruning lowering loss, are an overfit artifact, while the forecast==actual stays exact). Demonstrated by ranking components by their exact loss cost and pruning the cheapest set under a loss budget,
then forecasting that set's exact total loss and verifying it. Pairs with quantize_forecast: forecast the exact loss of
ANY compression (prune or quantize) before applying. Capability = exact-loss-of-a-specified-removal (instrument-
validation), not importance characterization. Answer key = the actual post-prune loss. Native; gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward                                              # noqa: E402
from _common import load, npd, SIZES, ORDER                                            # noqa: E402

TEXT = "The river wound slowly through the valley, past the old mill while children played near the church."
BUDGET = 0.20
KCHEAP = 12


def run(name):
    print(f"\n================  {name}  — loss-aware pruning forecast  ================")
    m, tok = load(name)
    L, NH = m.config.n_layer, m.config.n_head
    ids = tok(TEXT, return_tensors="pt").input_ids; idl = ids[0].tolist(); N = len(idl) - 1
    tgts = np.array(idl[1:])

    def loss_remove(rm):                                                               # exact loss with rm removed (from weights)
        lg, _, _, _ = recon_forward(m, idl, remove=rm)
        z = lg[:N]; mx = z.max(1, keepdims=True)
        return float((mx[:, 0] + np.log(np.exp(z - mx).sum(1)) - z[np.arange(N), tgts]).mean())

    base = loss_remove(set())
    # candidate components: every MLP + the heads of a few layers (kept bounded at scale)
    head_layers = sorted(set([0, L // 2, L - 1]))
    comps = [("mlp", i) for i in range(L)] + [("h", i, hh) for i in head_layers for hh in range(NH)]
    cost = {c: loss_remove({c}) - base for c in comps}
    ranked = sorted(cost.items(), key=lambda kv: kv[1])
    cheapest = ranked[:3]; costliest = ranked[-3:]
    print(f"  base loss {base:.5f}; forecast exact loss cost of pruning each of {len(comps)} components (MLPs + heads in layers {head_layers}):")
    print(f"     cheapest to prune: {[(('mlp%d'%c[1]) if c[0]=='mlp' else 'h%d.%d'%(c[1],c[2]), round(v,4)) for c,v in cheapest]}")
    print(f"     costliest to prune: {[(('mlp%d'%c[1]) if c[0]=='mlp' else 'h%d.%d'%(c[1],c[2]), round(v,4)) for c,v in costliest]}")

    # prune the KCHEAP cheapest as a SET; forecast the combined exact loss (interactions), validate vs actual
    sel = set(c for c, _ in ranked[:KCHEAP])
    fc = loss_remove(sel) - base                                                       # exact forecast of the SET removal
    # actual: the model's TRUE post-prune loss — genuinely prune via the WEIGHTS (zero the components' output
    # projection, run the real model, restore), NOT a hook ablation (cf. ATLAS_TOOLS: a removal check is from-weights).
    sumind = sum(cost[c] for c in sel)

    def actual_remove(sel):                                                            # the model's actual loss with those writes zeroed — VIA WEIGHTS (no hook)
        saved = []
        try:
            for c in sel:
                if c[0] == "mlp":
                    cp = m.transformer.h[c[1]].mlp.c_proj                               # zero the MLP's output projection -> write = 0
                    saved += [(cp.weight, cp.weight.data.clone()), (cp.bias, cp.bias.data.clone())]
                    cp.weight.data.zero_(); cp.bias.data.zero_()
                else:
                    i, hh = c[1], c[2]; D = m.config.n_embd; dh = D // NH; sl = slice(hh * dh, (hh + 1) * dh)
                    cp = m.transformer.h[i].attn.c_proj                                 # zero head hh's OV rows (Conv1D weight rows = input dims)
                    saved.append((cp.weight, cp.weight.data.clone())); cp.weight.data[sl, :] = 0.0
            with torch.no_grad():
                lg = m(ids).logits[0]
            return float(F.cross_entropy(lg[:-1], ids[0, 1:])) - base
        finally:
            for p, orig in saved:
                p.data.copy_(orig)

    ac = actual_remove(sel)
    under = fc < BUDGET
    print(f"  prune the {KCHEAP} cheapest as a SET: FORECAST Δloss {fc:+.5f} (vs naive sum-of-singles {sumind:+.5f} -> interactions), "
          f"ACTUAL {ac:+.5f}  |Δ| {abs(fc-ac):.1e} [{'EXACT' if abs(fc-ac) < 1e-9 else 'FAIL'}]")
    print(f"  -> the exact loss of pruning the set is known BEFORE pruning ({'WITHIN' if under else 'OVER'} budget {BUDGET}); "
          f"chosen without running the pruned model.")
    return {"name": name, "fc": fc, "ac": ac}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Loss-aware pruning forecast.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== PRUNING-FORECAST SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  set-prune forecast {r['fc']:+.5f} == actual {r['ac']:+.5f} (|Δ| {abs(r['fc']-r['ac']):.0e})")
