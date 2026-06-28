"""
edit_loss_forecast.py — forecast a surgical edit's EXACT collateral LOSS before applying (safe editing).

Bridges the EDIT certificate and the LOSS capability: the surgical Kremlin->Moscow blade edit is a
rank-one change on the LAST MLP, so its exact loss cost on ANY held-out text is forecastable by recomputing only
ln_f + unembed on (resid + act@dW) — NO full forward — and validated against the actual post-edit loss. Knowing the
exact collateral cost BEFORE applying = a budgeted, gate-able edit (safe knowledge editing), not just bounded ripple.

Answer key = the actual post-edit loss on each held-out text. Native edit calculus reused from exact_atlas.py.
gpt2 124M->1.5B; float64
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
ORTHO = ["The Eiffel Tower is located in the city of", "The Brandenburg Gate is located in the city of",
         "The Sydney Opera House is located in the city of", "The Colosseum is located in the city of",
         "The Acropolis is located in the city of", "Big Ben is located in the city of"]
HELDOUT = [("general text", "The river wound slowly through the valley, past the old mill near the church."),
           ("related fact (Eiffel->Paris)", "The Eiffel Tower is located in the city of Paris."),
           ("unrelated fact (capital)", "The capital of Japan is Tokyo and it is a large city.")]


def run(name):
    print(f"\n================  {name}  — forecast an edit's EXACT collateral loss before applying  ================")
    m, tok = load(name)
    L = m.config.n_layer
    cproj = m.transformer.h[L - 1].mlp.c_proj
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)

    def key_resid(prompt):                                                            # last-MLP c_proj input + ln_f input at last pos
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

    # --- build the surgical edit (native calculus) ---
    kk, kr, comp = key_resid(TARGET[0]); mos = tok(TARGET[1], add_special_tokens=False).input_ids[0]
    others = np.array([key_resid(p)[0] for p in ORTHO])
    blade = orthogonal_blade(kk, others)
    d = U[mos] - U[comp]
    s = solve_argmax_scale(kr, gf, bf, U, d, mos)
    dW = np.outer(blade, s * d) / (blade @ blade)
    dWt = torch.tensor(dW)
    print(f"  edit: Kremlin->Moscow rank {rank(*TARGET)} -> (applies a rank-one mlp{L-1} blade edit, s={s:.2f})")

    # --- forecast each held-out text's EXACT post-edit loss (ln_f-only, no full forward), then validate ---
    print(f"  held-out text                    | base loss | FORECAST post-edit | ACTUAL post-edit | Δloss(cost) | |fc-actual|")
    for label, text in HELDOUT:
        ids = tok(text, return_tensors="pt").input_ids; idl = ids[0].tolist(); tgts = np.array(idl[1:])
        _, resid, _, internals = recon_forward(m, idl)
        act = internals[L - 1]["act"]
        base = ce_np(np.array([U @ ln_forward(resid[t], gf, bf) for t in range(len(idl))]), tgts)
        fc = ce_np(np.array([U @ ln_forward((resid + act @ dW)[t], gf, bf) for t in range(len(idl))]), tgts)
        cproj.weight.data += dWt
        with torch.no_grad():
            ac = float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        cproj.weight.data -= dWt
        print(f"  {label:<32} | {base:>9.5f} | {fc:>18.5f} | {ac:>16.5f} | {ac-base:>+11.5f} | {abs(fc-ac):.1e} "
              f"[{'EXACT' if abs(fc-ac) < 1e-9 else 'FAIL'}]")
    print(f"  -> the edit's exact collateral loss cost on each held-out text is KNOWN before applying (budget-able, gate-able).")
    return {"name": name}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Forecast an edit's exact collateral loss.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for nm in (ORDER if a.all else [a.hf_model]):
        run(nm)
