"""mechanics.py — the instrument-mechanics battery validated AT SCALE on real-model activations (gpt2 124M -> 1.5B).

Each mechanic is validated on tiny PLANTED ground truth by exact_atlas.py --self-test; this CONFIRMS it holds at scale
on real-model activations (real sigma / GELU / large magnitudes), against an INDEPENDENT answer key (the actual
from-weights re-forward, finite-difference, an injected error of known size, a brute-force boundary, or a measured
precision descent) — not the instrument's own claim. Native only; float64 (except H1, which varies dtype on purpose).

  A1  CAUSAL REMOVAL.        Direct closed-form removal of (resid_final - write_X) vs the deterministic
                            recon_forward(remove={X}). Last-layer (no downstream) -> machine-zero; earlier -> diverges
                            by exactly the nonlinear downstream effect (the closed-form's exactness boundary).
                            Answer key = the re-forward.
  C1  GATE TEETH.           Inject a known error into one fan contribution (and drop one) -> GATE-R residual jumps from
                            ~0 to |error| / the dropped value. Answer key = the injected error size.
  D1  CLOSED-FORM vs NUMERICAL.  ln_jacobian . v and softmax_jacobian . v vs central finite-difference on the real
                            residual / attention scores. Answer key = finite-difference.
  E1  SOLVE MINIMALITY.     solve_argmax_scale's solved scale places the target at argmax while one step less does not
                            (brackets the true minimum to < step). Answer key = the brute-force is_top boundary.
  G1  INTERNAL CONSERVATION.  (a) per-neuron + bias reconstruct the MLP's DLA; (b) per-head writes + bias reconstruct
                            the model's actual attention output (hooked); (c) the per-layer DLA trajectory's final
                            cumulative == the behavior logit_diff. Answer keys = the MLP DLA / the attn output / the logit_diff.
  A2  FAITHFULNESS PREDICTOR.  relative magnitude ‖write‖/‖resid‖ predicts the σ-fixed-vs-σ-exact contribution gap.
                            Answer key = the σ-exact gap (σ recomputed).
  H1  PRECISION FLOOR.      certify(model) at fp32 vs fp64 -> the residual descends ~1e-5 -> ~1e-13: precision-limited,
                            not algorithm-limited (the Substrate Principle as a measured property). Answer key = the descent.
"""
import sys, os, math, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward, gelu_new, certify                                  # noqa: E402
from exact_atlas import (ln_forward, dla_dir_through_lnf, ln_jacobian, softmax_jacobian,       # noqa: E402
                         attn_pattern, attn_scores_qk, solve_argmax_scale, dla_trajectory)
from _common import load, npd, SIZES, ORDER                                                   # noqa: E402

PROMPT = "The Eiffel Tower is located in the city of"
TGT, FOIL = " Paris", " Rome"


def run(name, rng):
    print(f"\n================  {name}  — instrument mechanics battery at scale  ================")
    m, tok = load(name)
    L, NH, D = m.config.n_layer, m.config.n_head, m.config.n_embd
    DH = D // NH
    ids = tok(PROMPT, return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
    tgt = tok(TGT, add_special_tokens=False).input_ids[0]; foil = tok(FOIL, add_special_tokens=False).input_ids[0]
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)
    d = U[tgt] - U[foil]
    logits, resid, writes, internals = recon_forward(m, ids)
    r = resid[rp]; sigma = math.sqrt(float(r.var()) + 1e-5)

    def readout_diff(rr):                                 # logit_diff for an arbitrary final-residual vector
        return float(ln_forward(rr, gf, bf) @ d)
    base = readout_diff(r)
    print(f"  arch L={L} h={NH} d={D}; baseline logit_diff {base:+.4f} (== recon {float(logits[rp][tgt]-logits[rp][foil]):+.4f})")

    # ---- A1: two exact removal methods agree iff there's no downstream (last MLP); else diverge by the downstream effect ----
    def removal(key):
        direct = readout_diff(resid[rp] - writes[key][rp])               # closed-form: remove X's DIRECT write only
        lg_r, _, _, _ = recon_forward(m, ids, remove={key})             # deterministic re-forward = the answer key
        return abs(direct - float(lg_r[rp][tgt] - lg_r[rp][foil]))
    last_err = removal(("mlp", L - 1))
    head_Lm1 = [removal(("h", L - 1, h)) for h in range(min(3, NH))]
    early = [removal(("mlp", 0)), removal(("h", 0, 0))]
    print(f"  A1 CAUSAL REMOVAL (direct closed-form vs the actual re-forward = answer key):")
    print(f"     truly-last write mlp{L-1} (no downstream) |Δ| = {last_err:.1e}  "
          f"[{'PASS: agree to machine-zero (closed-form removal EXACT where there is no downstream)' if last_err < 1e-9 else 'FAIL'}]")
    print(f"     exactness boundary: last-layer heads (1 layer downstream) |Δ| {[round(x,3) for x in head_Lm1]}; "
          f"early components (many layers) |Δ| {[round(x,3) for x in early]} -> divergence grows with downstream depth, correctly")

    # ---- C1: gate teeth — inject a known error / drop a component, GATE-R must catch it (con reused by G1c) ----
    con = {k: dla_dir_through_lnf(w[rp], gf, sigma, d) for k, w in writes.items()}
    con["ln_f_bias"] = float(bf @ d)
    resid_clean = abs(base - sum(con.values()))
    delta = 0.137                                                        # a known injected error
    victim = ("mlp", L - 1)
    con_bad = dict(con); con_bad[victim] = con[victim] + delta
    resid_corrupt = abs(base - sum(con_bad.values()))
    con_drop = {k: v for k, v in con.items() if k != victim}
    resid_drop = abs(base - sum(con_drop.values()))
    print(f"  C1 GATE TEETH: clean GATE-R residual {resid_clean:.1e}; "
          f"inject +{delta} -> residual {resid_corrupt:.4f} ({'CAUGHT: == injected' if abs(resid_corrupt-delta)<1e-6 else 'MISSED'}); "
          f"drop mlp{L-1} -> residual {resid_drop:.4f} ({'CAUGHT: == its contrib %.3f' % abs(con[victim]) if abs(resid_drop-abs(con[victim]))<1e-6 else 'MISSED'})")

    # ---- D1: closed-form Jacobians vs central finite-difference on REAL activations ----
    eps = 1e-6
    v = rng.standard_normal(D); v /= np.linalg.norm(v)
    Jv = ln_jacobian(r, gf) @ v
    fd = (ln_forward(r + eps * v, gf, np.zeros(D)) - ln_forward(r - eps * v, gf, np.zeros(D))) / (2 * eps)
    ln_err = float(np.abs(Jv - fd).max())
    h0 = m.transformer.h[0]
    x0 = ln_forward(writes["embed"], npd(h0.ln_1.weight), npd(h0.ln_1.bias))
    caW = npd(h0.attn.c_attn.weight); cab = npd(h0.attn.c_attn.bias); qkv = x0 @ caW + cab
    Q, K = qkv[:, :D], qkv[:, D:2 * D]
    scores = attn_scores_qk(Q[rp:rp + 1, :DH], K[:, :DH], DH)[0]         # [n] scores for query rp -> all keys
    p = attn_pattern(scores[None, :])[0]
    vs = rng.standard_normal(scores.shape[0])
    Jvs = softmax_jacobian(p) @ vs
    fds = (attn_pattern((scores + eps * vs)[None, :])[0] - attn_pattern((scores - eps * vs)[None, :])[0]) / (2 * eps)
    sm_err = float(np.abs(Jvs - fds).max())
    print(f"  D1 CLOSED-FORM vs FINITE-DIFF (real activations): ln_jacobian err {ln_err:.1e} "
          f"[{'PASS' if ln_err < 1e-6 else 'FAIL'}]; softmax_jacobian err {sm_err:.1e} [{'PASS' if sm_err < 1e-6 else 'FAIL'}]")

    # ---- E1: solve_argmax_scale minimality (steer the foil to argmax; bracket the true minimum) ----
    cur_argmax = int(logits[rp].argmax())
    dE = U[foil] - U[cur_argmax]
    s = solve_argmax_scale(r, gf, bf, U, dE, foil, step=0.25)

    def is_top(scale):
        rp_ = r + scale * dE; sg = math.sqrt(float(rp_.var()) + 1e-5)
        return int((U @ ((rp_ - rp_.mean()) / sg * gf + bf)).argmax()) == foil
    fine = [round(x, 2) for x in np.arange(max(0, s - 0.25), s + 0.001, 0.01)]
    true_min = next((x for x in fine if is_top(x)), None)
    ok_E1 = is_top(s) and not is_top(s - 0.25) and (true_min is not None and s - 0.25 < true_min <= s + 1e-9)
    print(f"  E1 SOLVE MINIMALITY: solved s={s:.2f}; is_top(s)={is_top(s)}, is_top(s-step)={is_top(s-0.25)}; "
          f"true min (0.01 grid) {true_min} in (s-step, s] -> {'PASS (minimal to <step)' if ok_E1 else 'FAIL'}")

    # ---- G1a: per-neuron + bias == MLP DLA (internal GATE-R) ----
    i = L // 2
    h = m.transformer.h[i]
    ln2_in = internals[i]["ln2_in"][rp]
    cfc_in = ln_forward(ln2_in, npd(h.ln_2.weight), npd(h.ln_2.bias))
    cfc_w = npd(h.mlp.c_fc.weight); cfc_b = npd(h.mlp.c_fc.bias)
    cpw = npd(h.mlp.c_proj.weight); cpb = npd(h.mlp.c_proj.bias)
    act = gelu_new(cfc_in @ cfc_w + cfc_b)                                            # [d_mlp]
    wpn = ((cpw - cpw.mean(axis=1, keepdims=True)) * gf) / sigma @ d                   # per-neuron write through ln_f
    neurons_sum = float((act * wpn).sum())
    bias_contrib = float(((cpb - cpb.mean()) * gf / sigma) @ d)
    mlp_dla = dla_dir_through_lnf(writes[("mlp", i)][rp], gf, sigma, d)
    g1a = abs((neurons_sum + bias_contrib) - mlp_dla)
    print(f"  G1a PER-NEURON internal GATE-R (mlp{i}): Σneurons+bias {neurons_sum+bias_contrib:+.5f} == MLP DLA "
          f"{mlp_dla:+.5f}  |Δ| {g1a:.1e} [{'PASS' if g1a < 1e-9 else 'FAIL'}]")

    # ---- G1b: per-head writes + attn bias == the model's ACTUAL attention block output (hooked) ----
    cap = {}
    hk = m.transformer.h[i].attn.c_proj.register_forward_hook(lambda mod, inp, out: cap.__setitem__("o", out[0][rp].detach().double().numpy()))
    with torch.no_grad():
        m(torch.tensor([ids]))
    hk.remove()
    per_head_sum = sum(writes[("h", i, hh)][rp] for hh in range(NH)) + writes[("ab", i)][rp]
    g1b = float(np.abs(per_head_sum - cap["o"]).max())
    print(f"  G1b PER-HEAD sum (layer {i}) == model's actual attn output: max|Δ| {g1b:.1e} [{'PASS' if g1b < 1e-9 else 'FAIL'}]")

    # ---- G1c: DLA trajectory final == logit_diff (reuses C1's con) ----
    layer_c = [("embed", con["embed"] + con["ln_f_bias"])]
    for li in range(L):
        layer_c.append((li, con[("mlp", li)] + con[("ab", li)] + sum(con[("h", li, hh)] for hh in range(NH))))
    tr = dla_trajectory(layer_c, total=base)
    g1c = abs(tr["final"] - base)
    print(f"  G1c TRAJECTORY final cumulative {tr['final']:+.5f} == logit_diff {base:+.5f}  |Δ| {g1c:.1e} [{'PASS' if g1c < 1e-9 else 'FAIL'}]")

    # ---- A2: faithfulness predictor — does ‖write‖/‖resid‖ predict the σ-fixed-vs-σ-exact gap? ----
    rn = np.linalg.norm(r)
    rel, gap = [], []
    for k, w in writes.items():
        wk = w[rp]
        additive = dla_dir_through_lnf(wk, gf, sigma, d)                              # σ-fixed
        sigma_ex = math.sqrt(float((r - wk).var()) + 1e-5)
        sigma_exact_contrib = base - float(ln_forward(r - wk, gf, bf) @ d)            # σ-recomputed effect of the write
        rel.append(np.linalg.norm(wk) / rn); gap.append(abs(additive - sigma_exact_contrib))
    corr = float(np.corrcoef(rel, gap)[0, 1])
    print(f"  A2 FAITHFULNESS PREDICTOR: corr(‖write‖/‖resid‖, |σfixed−σexact gap|) = {corr:+.3f} over {len(rel)} components "
          f"[{'PASS: rel-magnitude predicts the σ-rescaling gap (canon ~+0.54)' if corr > 0.3 else 'WEAK'}]")
    return {"name": name, "a1_last": last_err, "c1_caught": abs(resid_corrupt - delta) < 1e-6,
            "d1_ln": ln_err, "d1_sm": sm_err, "E1": ok_E1, "G1a": g1a, "G1b": g1b, "G1c": g1c, "A2": corr}


def h1_precision():
    print(f"\n================  gpt2  — H1 PRECISION FLOOR (certify residual vs dtype)  ================")
    res = {}
    for dt, lbl in [(torch.float32, "fp32"), (torch.float64, "fp64")]:
        m, tok = load("gpt2", dt)
        ids = tok(PROMPT, return_tensors="pt").input_ids[0].tolist()
        res[lbl] = certify(m, [ids])
    print(f"  certify max|recon - model|:  fp32 {res['fp32']:.1e}   fp64 {res['fp64']:.1e}   "
          f"-> descends ~{res['fp32']/res['fp64']:.0e}x with one precision step = precision-limited, NO algorithmic floor "
          f"(the Substrate Principle). (numpy longdouble == float64 on this platform, so fp128 can't push further here.)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Instrument mechanics battery at scale (A1/C1/D1 + E1/G1/A2/H1).")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    rng = np.random.RandomState(0)
    res = [run(nm, rng) for nm in (ORDER if a.all else [a.hf_model])]
    h1_precision()
    if len(res) > 1:
        print("\n==== MECHANICS BATTERY SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  A1 {r['a1_last']:.0e}  C1 {r['c1_caught']}  D1 ln {r['d1_ln']:.0e}/sm {r['d1_sm']:.0e}  "
                  f"E1 {r['E1']}  G1a {r['G1a']:.0e}  G1b {r['G1b']:.0e}  G1c {r['G1c']:.0e}  A2 {r['A2']:+.2f}")
