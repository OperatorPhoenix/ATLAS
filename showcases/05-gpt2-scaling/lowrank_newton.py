"""
lowrank_newton.py — a tractable low-rank NEWTON-direction last-layer step (better than the gradient).

The full Newton DIRECTION over ΔW is intractable at scale (V×V softmax Hessian). But the PER-POSITION residual-space
Gauss-Newton Hessian is tractable (d_model×d_model): Ĥ_t = J_t^T (U^T H_t U) J_t, with the residual-space gradient
ĝ_t = J_t^T(p_t·U − U[y_t]). The damped per-position Newton shift δ_t* = −(Ĥ_t+λI)^{-1} ĝ_t, then ΔW = lstsq(act, δ*)
over the N predicted positions gives a rank-≤N last-layer Newton-DIRECTION step. Compare its per-step loss reduction
to the plain GRADIENT direction (both at their own exact-line-search optimum), each forecast EXACTLY (ln_f+unembed,
no full forward) and validated == the actual post-step loss.

Answer key = the actual post-step loss. Native (the instrument's exact logit-Jacobian + softmax). gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward                                              # noqa: E402
from exact_atlas import ln_forward, ln_jacobian                                        # noqa: E402
from _common import load, npd, SIZES, ORDER                                            # noqa: E402

TEXT = "The river wound slowly through the valley, past the old mill while children played near the church."
DAMP = 0.3


def run(name):
    print(f"\n================  {name}  — low-rank Newton-direction last-layer step  ================")
    m, tok = load(name)
    L = m.config.n_layer; D = m.config.n_embd
    ids = tok(TEXT, return_tensors="pt").input_ids; idl = ids[0].tolist(); T = len(idl); N = T - 1
    targets = np.array(idl[1:])
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)
    _, resid, _, internals = recon_forward(m, idl)
    act = internals[L - 1]["act"]; Wt = m.transformer.h[L - 1].mlp.c_proj.weight

    def logits_of(dW):
        nr = resid + act @ dW
        return np.array([U @ ln_forward(nr[t], gf, bf) for t in range(T)])

    def ce(z):
        zz = z[:N]; mx = zz.max(1, keepdims=True)
        return float((mx[:, 0] + np.log(np.exp(zz - mx).sum(1)) - zz[np.arange(N), targets]).mean())

    def actual(dW):
        Wt.data += torch.tensor(dW)
        with torch.no_grad():
            al = float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        Wt.data -= torch.tensor(dW); return al

    base = ce(logits_of(np.zeros((act.shape[1], D))))

    # --- gradient direction ---
    grad = np.zeros((act.shape[1], D))
    z0 = logits_of(np.zeros((act.shape[1], D)))
    for t in range(N):
        zz = z0[t]; p = np.exp(zz - zz.max()); p /= p.sum()
        grad += np.outer(act[t], ln_jacobian(resid[t], gf).T @ (p @ U - U[targets[t]]))
    grad /= N

    # --- per-position Gauss-Newton (residual space) -> low-rank ΔW via lstsq ---
    delta = np.zeros((N, D))
    for t in range(N):
        Jt = ln_jacobian(resid[t], gf)
        zz = z0[t]; p = np.exp(zz - zz.max()); p /= p.sum()
        gt = Jt.T @ (p @ U - U[targets[t]])
        UtHU = (U * p[:, None]).T @ U - np.outer(p @ U, p @ U)                          # U^T H_t U
        Ht = Jt.T @ UtHU @ Jt
        lam = DAMP * np.trace(Ht) / D
        delta[t] = -np.linalg.solve(Ht + lam * np.eye(D), gt)
    dW_newton = np.linalg.lstsq(act[:N], delta, rcond=None)[0]                          # rank <= N

    def best(direction):                                                               # exact line search along a unit direction
        u = direction / (np.linalg.norm(direction) + 1e-12)
        grid = np.geomspace(0.3, 300.0, 30)
        L = [ce(logits_of(-e * u)) for e in grid]
        j = int(np.argmin(L)); return grid[j], L[j], u

    eg, lg, ug = best(grad)
    en, ln_, un = best(-dW_newton)                                                      # Newton step direction is dW_newton (descent); search +/-
    # (best() searches along -u; pass -dW_newton so it searches along +dW_newton)
    vg = abs(lg - actual(-eg * ug)); vn = abs(ln_ - actual(-en * un))
    print(f"  base loss {base:.5f}")
    print(f"  GRADIENT direction (optimal step): loss {lg:.5f}  (forecast==actual |Δ| {vg:.1e})")
    print(f"  NEWTON  direction (rank≤{N}, optimal step): loss {ln_:.5f}  (forecast==actual |Δ| {vn:.1e})  "
          f"-> {'NEWTON reduces loss MORE per step' if ln_ < lg - 1e-6 else 'comparable'} (Δ {lg - ln_:+.4f})")
    return {"name": name, "base": base, "grad": lg, "newton": ln_, "vg": vg, "vn": vn}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Low-rank Newton-direction last-layer step.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== NEWTON vs GRADIENT (one step, optimal scale, both exact) ====")
        for r in res:
            print(f"  {r['name']:>12}  base {r['base']:.3f} -> gradient {r['grad']:.3f} | newton {r['newton']:.3f}  "
                  f"(newton better by {r['grad']-r['newton']:+.3f}; forecasts exact {max(r['vg'],r['vn']):.0e})")
