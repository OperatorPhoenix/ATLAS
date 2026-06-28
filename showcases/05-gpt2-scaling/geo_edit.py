"""
geo_edit.py — INSTRUMENT VALIDATION at scale: the edit calculus's forecast is EXACT (pred==actual).

Validates that the canonical edit calculus's pre-edit FORECAST matches the model's actual post-edit response to
machine precision, at gpt2-small (calibration) -> medium -> xl. The edit outcome is COMPUTED from the weights before
applying (predict_edit_collateral) and checked against the model's actual logits (the ground-truth answer key) ->
pred==actual is the certificate. This is a property of the INSTRUMENT, not a claim about the model; the target fact
(Kremlin->Moscow) is only a vehicle for exercising the calculus. INSTRUMENT VALIDATION / calibration only — NOT model
science.

Method (the canonical edit calculus, all reused from exact_atlas.py — derive -> solve -> pre-register -> verify):
  - edit the LAST MLP down-projection h[L-1].mlp.c_proj (predict_edit_collateral is EXACT there: pred==actual).
  - blade = orthogonal_blade(target subject key, OTHER subject keys) -> surgical by construction.
  - value = s * (U[target] - U[competitor]); s = solve_argmax_scale (CLOSED-FORM from the captured residual, no model search).
  - PRE-REGISTER: predict_edit_collateral forecasts the exact post-edit target logit (c_p=1 on target) AND the
    collateral on probes BEFORE applying. Then apply (rank_one_edit) and verify actual == predicted.

Caveat (self-fulfilling zero): the held-out ORTHO set is the orthogonalization set, so its
ripple is engineered ~0 (say so). The real ripple is read on a SEPARATE COLLATERAL set (NOT orthogonalized)
+ general text — pre-registered via predict_edit_collateral and verified.

PRE-REGISTRATION (sign-pinned): CONFIRM = the chosen target becomes argmax (rank->0) AND max|pred - actual|
post-edit logit ~ machine-zero (float64), on target + collateral, at EVERY size. KILL/debug = pred != actual
(the calculus didn't close) -> debug, never narrate. gpt2 family
"""
import sys, os, math, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from exact_atlas import orthogonal_blade, solve_argmax_scale, predict_edit_collateral  # noqa: E402
from _common import load, SIZES, ORDER                                                 # noqa: E402

TARGET = ("The Kremlin is located in the city of", " Moscow")
# ORTHO: builds the blade (Kremlin's key orthogonalized against these). Ripple here is engineered ~0 (self-fulfilling).
ORTHO = [("The Eiffel Tower is located in the city of", " Paris"),
         ("The Brandenburg Gate is located in the city of", " Berlin"),
         ("The Sydney Opera House is located in the city of", " Sydney"),
         ("The Colosseum is located in the city of", " Rome"),
         ("The Acropolis is located in the city of", " Athens"),
         ("Big Ben is located in the city of", " London")]
# COLLATERAL: NOT in the ortho set -> REAL, bounded ripple (the honest ripple read), pred-registered & verified.
COLLATERAL = [("The Statue of Liberty is located in the city of", " New York"),
              ("The capital of France is", " Paris"),
              ("The capital of Japan is", " Tokyo"),
              ("The Louvre is located in the city of", " Paris")]
GENERAL = "The river wound slowly through the valley, past the old mill while children played in the square near the church."


def run(name):
    print(f"\n================  {name}  — edit calculus pred==actual (forecast vs the model's actual response)  ================")
    m, tok = load(name)
    L = m.config.n_layer
    cproj = m.transformer.h[L - 1].mlp.c_proj                                # the last MLP down-projection (exact edit locus)
    U = m.lm_head.weight.data.double()
    gf = m.transformer.ln_f.weight.data.double(); bf = m.transformer.ln_f.bias.data.double()
    tid_of = lambda s: tok(s, add_special_tokens=False).input_ids[0]

    def key_and_resid(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos, :].detach().double()))
        h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos, :].detach().double()))
        with torch.no_grad():
            m(ci)
        h1.remove(); h2.remove()
        return cap["k"], cap["r"]

    def logits_last(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            return m(ci).logits[0, -1].double()

    def rank(prompt, ans):
        lg = logits_last(prompt)
        return int((lg.argsort(descending=True) == tid_of(ans)).nonzero()[0, 0])

    # --- choose the edit: FIX the true answer if weak, else STEER to a deliberate alternative ---
    true_ans = TARGET[1]
    before_rank_true = rank(TARGET[0], true_ans)
    mode = "FIX" if before_rank_true > 0 else "STEER"
    desired = true_ans if mode == "FIX" else " Berlin"            # steer Kremlin->Berlin if Moscow already correct
    did = tid_of(desired)
    pre = logits_last(TARGET[0])
    comp_id = int(pre.argmax())                                   # competitor = the model's current top token (auto)
    d = (U[did] - U[comp_id]).numpy()

    kk, kr = key_and_resid(TARGET[0])
    others = np.array([key_and_resid(p)[0].numpy() for p, _ in ORTHO])
    blade = orthogonal_blade(kk.numpy(), others)
    s = solve_argmax_scale(kr.numpy(), gf.numpy(), bf.numpy(), U.numpy(), d, did)
    value = s * d
    dW = torch.tensor(np.outer(blade, value) / (blade @ blade))

    print(f"  arch L={L}; target {TARGET[0]!r} -> {desired.strip()} [{mode}; true '{true_ans.strip()}' before-rank {before_rank_true}]; "
          f"competitor '{tok.decode([comp_id]).strip()}'; blade dim {blade.shape[0]}; solved value scale s={s:.3f}")

    # --- PRE-REGISTER: forecast the exact post-edit target logit (target + collateral), BEFORE applying ---
    def forecast(prompt):
        k, r = key_and_resid(prompt)
        cp, dlog = predict_edit_collateral(r.numpy(), k.numpy(), blade, value, gf.numpy(), bf.numpy(), U.numpy(), did)
        return cp, dlog, float(logits_last(prompt)[did])

    tgt_cp, tgt_pred_d, tgt_before = forecast(TARGET[0])
    coll = [(p, *forecast(p)) for p, _ in COLLATERAL]
    print(f"  PRE-REGISTERED (no model run): target c_p={tgt_cp:.3f}, predicted Δlogit({desired.strip()})={tgt_pred_d:+.4f} "
          f"-> predicted post-edit logit {tgt_before + tgt_pred_d:+.4f}")

    # --- APPLY and VERIFY pred==actual ---
    desired_before_rank = rank(TARGET[0], desired)
    cproj.weight.data += dW
    tgt_after = float(logits_last(TARGET[0])[did])
    tgt_err = abs(tgt_after - (tgt_before + tgt_pred_d))
    after_rank = rank(TARGET[0], desired)
    print(f"  APPLIED -> target {desired.strip()} rank {desired_before_rank} -> actual post-edit rank {after_rank}; "
          f"actual post-edit logit {tgt_after:+.4f}; |pred - actual| = {tgt_err:.2e}")

    worst = tgt_err
    print(f"  COLLATERAL (NOT orthogonalized -> real, bounded ripple; pred vs actual):")
    for (p, cp, pd, before) in coll:
        after = float(logits_last(p)[did])
        err = abs(after - (before + pd))
        worst = max(worst, err)
        print(f"     {p!r}: c_p={cp:+.3f}  predicted Δ={pd:+.4f}  actual Δ={after - before:+.4f}  |pred-actual|={err:.1e}")
    # ortho ripple (engineered ~0; self-fulfilling — reported for honesty)
    ortho_ripple = max(abs(predict_edit_collateral(key_and_resid(p)[1].numpy(), key_and_resid(p)[0].numpy(),
                                                    blade, value, gf.numpy(), bf.numpy(), U.numpy(), did)[0]) for p, _ in ORTHO)
    print(f"  ortho-set max |c_p| (engineered ~0, SELF-FULFILLING): {ortho_ripple:.2e}")

    # general-text ripple
    gi = tok(GENERAL, return_tensors="pt").input_ids
    with torch.no_grad():
        la = torch.nn.functional.cross_entropy(m(gi).logits[0, :-1], gi[0, 1:]).item()
    cproj.weight.data -= dW
    with torch.no_grad():
        lb = torch.nn.functional.cross_entropy(m(gi).logits[0, :-1], gi[0, 1:]).item()
    closed = (after_rank == 0) and (worst < 1e-6)
    print(f"  general-text LM loss {lb:.4f} -> {la:.4f} (Δ {la - lb:+.5f})")
    print(f"  VERDICT {name}: edit {'CLOSES' if closed else 'DID NOT CLOSE'} — target argmax {'reached' if after_rank == 0 else 'MISSED'}, "
          f"max|pred-actual| {worst:.1e} {'(machine-zero: pred==actual)' if worst < 1e-6 else '(NOT machine-zero — debug)'}.")
    return {"name": name, "L": L, "mode": mode, "s": s, "after_rank": after_rank, "pred_actual_err": worst,
            "general_dloss": la - lb, "closed": closed}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GPT-2 scaling: understanding-is-manipulation edit test (Phase 2).")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true", help="gpt2 -> gpt2-medium -> gpt2-xl (calibration-first)")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== MANIPULATION SCALING SUMMARY (pred==actual at every size = understanding, exact, at scale) ====")
        for r in res:
            print(f"  {r['name']:>12}  L={r['L']:>2}  {r['mode']:>5}  s={r['s']:6.2f}  target-rank->{r['after_rank']}  "
                  f"max|pred-actual|={r['pred_actual_err']:.1e}  gen-Δloss={r['general_dloss']:+.5f}  "
                  f"{'CLOSED' if r['closed'] else 'OPEN'}")
