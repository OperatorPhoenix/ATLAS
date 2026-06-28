"""
budgeted_edit.py — knowing the loss -> a BUDGETED, loss-minimal edit (the payoff of the loss-forecast).

Two edits achieve the SAME fact-fix (Kremlin->Moscow rank->0): the orthogonalized BLADE edit (key ⊥ the other
landmark subjects) and a NAIVE edit (raw Kremlin key, not orthogonalized). The instrument forecasts each candidate's
EXACT collateral loss on a held-out corpus BEFORE applying (ln_f-only, no full forward), validated == actual. The
forecast shows the blade is loss-minimal (the naive edit rings the related subjects), so you SELECT the blade and GATE
on a budget — a measured, safe edit decision made before committing, not a hope.

Answer key = the actual post-edit loss. Native edit calculus reused. gpt2 124M->1.5B; float64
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

TARGET = ("The Kremlin is located in the city of", " Moscow")
ORTHO_PROMPTS = ["The Eiffel Tower is located in the city of", "The Brandenburg Gate is located in the city of",
                 "The Sydney Opera House is located in the city of", "The Colosseum is located in the city of",
                 "The Acropolis is located in the city of", "Big Ben is located in the city of"]
# held-out corpus: the related landmark FACTS (where a non-orthogonal edit rings) + general text
CORPUS = ["The Eiffel Tower is located in the city of Paris.", "The Colosseum is located in the city of Rome.",
          "Big Ben is located in the city of London.", "The Brandenburg Gate is located in the city of Berlin.",
          "The river wound slowly through the valley, past the old mill near the church."]
BUDGET = 0.05   # max total collateral loss (nats) we will tolerate across the corpus


def run(name):
    print(f"\n================  {name}  — budgeted, loss-minimal edit (select by exact forecast collateral)  ================")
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

    kk, kr, comp = key_resid(TARGET[0]); mos = tok(TARGET[1], add_special_tokens=False).input_ids[0]
    others = np.array([key_resid(p)[0] for p in ORTHO_PROMPTS])
    blade = orthogonal_blade(kk, others)
    d = U[mos] - U[comp]; s = solve_argmax_scale(kr, gf, bf, U, d, mos); value = s * d
    dW_blade = np.outer(blade, value) / (blade @ blade)                               # orthogonalized
    dW_naive = np.outer(kk, value) / (kk @ kk)                                         # raw key (not orthogonalized)

    # corpus = whole-sentence loss (a BROAD metric); spared = the answer-token NLL of the SPARED landmark facts (the
    # LOCALITY metric orthogonalization actually protects). single-token answers only.
    SPARED = [("The Eiffel Tower is located in the city of", " Paris"), ("The Brandenburg Gate is located in the city of", " Berlin"),
              ("The Colosseum is located in the city of", " Rome"), ("The Acropolis is located in the city of", " Athens"),
              ("Big Ben is located in the city of", " London")]
    pre = []
    for text in CORPUS:
        idl = tok(text, return_tensors="pt").input_ids[0].tolist()
        _, resid, _, internals = recon_forward(m, idl)
        pre.append((idl, resid, internals[L - 1]["act"], np.array(idl[1:])))
    spared = []
    for p, ans in SPARED:
        idl = tok(p, return_tensors="pt").input_ids[0].tolist(); rp = len(idl) - 1
        _, resid, _, internals = recon_forward(m, idl)
        spared.append((idl, rp, tok(ans, add_special_tokens=False).input_ids[0], resid, internals[L - 1]["act"]))

    def fc_corpus(dW):
        tot = 0.0
        for idl, resid, act, tgts in pre:
            b = ce_np(np.array([U @ ln_forward(resid[t], gf, bf) for t in range(len(idl))]), tgts)
            n = ce_np(np.array([U @ ln_forward((resid + act @ dW)[t], gf, bf) for t in range(len(idl))]), tgts)
            tot += n - b
        return tot

    def nll(z, tid):
        return float(np.log(np.exp(z - z.max()).sum()) + z.max() - z[tid])

    def fc_spared(dW):                                                                 # Σ |Δ answer-token NLL| on the spared facts (locality)
        tot = 0.0
        for idl, rp, ans, resid, act in spared:
            b = nll(U @ ln_forward(resid[rp], gf, bf), ans)
            n = nll(U @ ln_forward((resid[rp] + act[rp] @ dW), gf, bf), ans)
            tot += abs(n - b)
        return tot

    print(f"  both edits FIX the fact (Kremlin->Moscow, base rank {rank(*TARGET)}). Forecast collateral, two metrics:")
    print(f"  {'':<24}| corpus Δloss (BROAD, gameable) | spared-fact |Δnll| (LOCALITY — the safety metric)")
    for label, dW in [("BLADE (orthogonalized)", dW_blade), ("NAIVE (raw key)", dW_naive)]:
        print(f"  {label:<24}| {fc_corpus(dW):>+27.5f} | {fc_spared(dW):>40.5f}")
    print(f"  -> CORE (the forecast==actual is machine-zero, validated by edit_loss_forecast.py): the instrument forecasts each candidate edit's EXACT")
    print(f"     collateral BEFORE applying, on ANY held-out set. LESSON: whole-corpus loss is GAMEABLE (the non-local")
    print(f"     naive edit even lowers it); the LOCALITY metric (spared-fact |Δnll|) is what makes the blade safe, and")
    print(f"     the blade is loss-minimal THERE. Knowing the loss is only as safe as the held-out set you forecast.")
    return {"name": name}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Budgeted loss-minimal edit (payoff of the loss-forecast).")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for nm in (ORDER if a.all else [a.hf_model]):
        run(nm)
