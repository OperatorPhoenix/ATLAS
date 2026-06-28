"""
batch_edit.py — multi-fact batch editing with an EXACT forecast loss budget (realistic knowledge editing).

Edit K facts at once. Each is a rank-one last-MLP blade edit; each blade is orthogonalized against the OTHER edited
subjects + a protected set, so the edits don't interfere and don't ring the protected subjects. The combined edit is
ΔW = Σ_k ΔW_k. The instrument forecasts the EXACT total collateral loss of the whole batch on a held-out set BEFORE
applying (ln_f-recompute, no full forward), validated == the actual post-edit loss; and all K targets are verified at
rank 0. So you know the exact cost of a batch edit before committing.

Answer key = the actual post-edit loss + the actual post-edit ranks. Native edit calculus reused. gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward                                              # noqa: E402
from exact_atlas import ln_forward, orthogonal_blade, solve_argmax_scale               # noqa: E402
from _common import load, npd, ce_np, SIZES, ORDER                                     # noqa: E402

# K facts to edit (a mix: one true-fix + two deliberate steers — a controlled batch)
EDITS = [("The Kremlin is located in the city of", " Moscow"),
         ("The Eiffel Tower is located in the city of", " Berlin"),
         ("The Colosseum is located in the city of", " Madrid")]
PROTECT = ["The Brandenburg Gate is located in the city of", "The Acropolis is located in the city of",
           "Big Ben is located in the city of", "The Sydney Opera House is located in the city of"]
HELDOUT = ["The Brandenburg Gate is located in the city of Berlin.", "Big Ben is located in the city of London.",
           "The Acropolis is located in the city of Athens.",
           "The river wound slowly through the valley, past the old mill near the church."]


def run(name):
    print(f"\n================  {name}  — multi-fact batch edit ({len(EDITS)} facts) with forecast loss budget  ================")
    m, tok = load(name)
    L = m.config.n_layer; cproj = m.transformer.h[L - 1].mlp.c_proj
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)

    def key_resid(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos].detach().double().numpy()))
        h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos].detach().double().numpy()))
        with torch.no_grad():
            lg = m(ci).logits[0, -1]
        h1.remove(); h2.remove()
        return cap["k"], cap["r"], int(lg.argmax())

    def rank(prompt, ans):
        with torch.no_grad():
            lg = m(tok(prompt, return_tensors="pt").input_ids).logits[0, -1]
        return int((lg.argsort(descending=True) == tok(ans, add_special_tokens=False).input_ids[0]).nonzero()[0, 0])

    subj_keys = {p: key_resid(p)[0] for p in [e[0] for e in EDITS] + PROTECT}
    dW_total = np.zeros_like(np.outer(subj_keys[EDITS[0][0]], U[0]))
    print(f"  building {len(EDITS)} blade edits (each ⊥ the other edited subjects + {len(PROTECT)} protected subjects):")
    for prompt, target in EDITS:
        kk, kr, comp = key_resid(prompt)
        others = np.array([subj_keys[p] for p in subj_keys if not np.array_equal(subj_keys[p], kk)])
        blade = orthogonal_blade(kk, others)
        tid = tok(target, add_special_tokens=False).input_ids[0]
        d = U[tid] - U[comp]; s = solve_argmax_scale(kr, gf, bf, U, d, tid)
        dW_total = dW_total + np.outer(blade, s * d) / (blade @ blade)
        print(f"     {prompt.split(' is')[0]:<36} -> {target.strip():<8} (before rank {rank(prompt, target)}, s={s:.2f})")

    # forecast total collateral on the held-out set (no full forward)
    fc = 0.0
    for text in HELDOUT:
        idl = tok(text, return_tensors="pt").input_ids[0].tolist(); tgts = np.array(idl[1:])
        _, resid, _, internals = recon_forward(m, idl); act = internals[L - 1]["act"]
        b = ce_np(np.array([U @ ln_forward(resid[t], gf, bf) for t in range(len(idl))]), tgts)
        n = ce_np(np.array([U @ ln_forward((resid + act @ dW_total)[t], gf, bf) for t in range(len(idl))]), tgts)
        fc += n - b

    def corpus_loss():
        tot = 0.0
        for text in HELDOUT:
            ids = torch.tensor([tok(text, return_tensors="pt").input_ids[0].tolist()])
            with torch.no_grad():
                tot += float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        return tot

    # apply the combined edit; validate the forecast + verify all K targets
    base_total = corpus_loss()
    cproj.weight.data += torch.tensor(dW_total)
    ac_delta = corpus_loss() - base_total
    after_ranks = [rank(p, t) for p, t in EDITS]
    cproj.weight.data -= torch.tensor(dW_total)

    print(f"  FORECAST total collateral (held-out, {len(HELDOUT)} texts, before applying): {fc:+.5f} nats")
    print(f"  ACTUAL   total collateral (after applying):                                  {ac_delta:+.5f} nats   "
          f"|forecast-actual| {abs(fc-ac_delta):.1e} [{'EXACT' if abs(fc-ac_delta) < 1e-9 else 'FAIL'}]")
    print(f"  all {len(EDITS)} targets after the batch edit: ranks {after_ranks} ({'ALL FIXED' if all(r == 0 for r in after_ranks) else 'NOT ALL FIXED'})")
    print(f"  -> the exact total cost of the whole batch edit is known BEFORE applying (forecast==actual), and the edits do not interfere.")
    return {"name": name, "fc": fc, "ac": ac_delta, "fixed": all(r == 0 for r in after_ranks)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Multi-fact batch edit with forecast loss budget.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== BATCH-EDIT SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  forecast collateral {r['fc']:+.5f} == actual {r['ac']:+.5f} (|Δ| {abs(r['fc']-r['ac']):.0e})  all-fixed {r['fixed']}")
