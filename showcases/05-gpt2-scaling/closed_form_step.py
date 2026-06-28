"""
closed_form_step.py — the instrument as a closed-form LAST-LAYER trainer (loss-side analogue of solve_argmax_scale).

The LM loss is L(ΔW) = CE(ln_f(r + act·ΔW)·U). The instrument computes BOTH the exact loss AND the exact gradient
w.r.t. the last-MLP weight from the forward read alone — ln_f + unembed, NO full forward, NO backprop:
    ∇_W L = (1/N) Σ_t outer(act_t, J_t^T (p_t·U − U[y_t])),   J_t = ln_jacobian(r_t)   [exact]
So the last-layer loss is a closed-form object the instrument can minimize cheaply. This demonstrates, each vs an
INDEPENDENT answer key:
  T1  EXACT GRADIENT, NO BACKPROP   (answer key = autograd) : ∇_W from the read == torch autograd grad to machine-zero.
  T2  EXACT LOSS, NO FULL FORWARD   (answer key = the model) : L_instr(ΔW) == the actual loss after applying ΔW.
  T3  CLOSED-FORM OPTIMAL STEP SIZE (answer key = the actual): exact line search picks η* minimizing the exact loss
      along −∇; L(η*) is forecast exactly and beats a fixed-η step.
  T4  CHEAP EXACT LAST-LAYER OPTIMIZATION (answer key = the actual): K instrument-only steps (no full forward, no
      backprop) drive the loss down; the final loss == the actual loss after applying the accumulated ΔW.
HONEST: this is the loss from a SPECIFIED weight change (validatable). The full Newton DIRECTION is intractable at scale
(V×V softmax Hessian), so we use the gradient direction + the closed-form optimal step size. NOT training dynamics.
gpt2 124M->1.5B; float64; native.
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


def run(name):
    print(f"\n================  {name}  — the instrument as a closed-form last-layer trainer  ================")
    m, tok = load(name)
    L = m.config.n_layer
    ids = tok(TEXT, return_tensors="pt").input_ids
    idl = ids[0].tolist(); T = len(idl); N = T - 1
    targets = np.array(idl[1:])
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)
    _, resid, _, internals = recon_forward(m, idl)
    act = internals[L - 1]["act"]                                          # [T, d_mlp] = last-MLP c_proj input
    Wt = m.transformer.h[L - 1].mlp.c_proj.weight                          # the trainable last-MLP weight

    def logits_of(dW):                                                     # [T, V] from ln_f+unembed only (no forward)
        nr = resid + act @ dW
        return np.array([U @ ln_forward(nr[t], gf, bf) for t in range(T)])

    def ce(z):
        zz = z[:N]; mx = zz.max(1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(zz - mx).sum(1))
        return float((lse - zz[np.arange(N), targets]).mean())

    def loss_and_grad(dW):
        nr = resid + act @ dW
        z = np.array([U @ ln_forward(nr[t], gf, bf) for t in range(T)])
        zz = z[:N]; mx = zz.max(1, keepdims=True); ez = np.exp(zz - mx); p = ez / ez.sum(1, keepdims=True)
        loss = float((mx[:, 0] + np.log(ez.sum(1)) - zz[np.arange(N), targets]).mean())
        G = np.zeros_like(dW)
        for t in range(N):
            dpos = (p[t] @ U) - U[targets[t]]                             # U^T(p - e_y)  [d_model]
            G += np.outer(act[t], ln_jacobian(nr[t], gf).T @ dpos)
        return loss, G / N

    def actual_loss(dW):
        Wt.data += torch.tensor(dW)
        with torch.no_grad():
            al = float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        Wt.data -= torch.tensor(dW)
        return al

    Z = np.zeros((act.shape[1], U.shape[1]))                              # dW shape [d_mlp, d_model]
    base, G0 = loss_and_grad(Z)

    # T1 — exact gradient, no backprop (vs autograd)
    Wt.requires_grad_(True); Wt.grad = None
    F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]).backward()
    auto = npd(Wt.grad); Wt.requires_grad_(False)
    t1 = float(np.abs(G0 - auto).max())
    print(f"  T1 EXACT GRADIENT (no backprop): max|instr_grad - autograd| = {t1:.1e} [{'PASS' if t1 < 1e-9 else 'FAIL'}]  (base loss {base:.4f})")

    # T2 — exact loss, no full forward (a test step)
    testdW = -1.0 * G0
    t2 = abs(ce(logits_of(testdW)) - actual_loss(testdW))
    print(f"  T2 EXACT LOSS (no full forward): |L_instr(ΔW) - actual| = {t2:.1e} [{'PASS' if t2 < 1e-9 else 'FAIL'}]")

    # T3 — closed-form optimal step size: exact line search along -G0 (coarse grid -> local refine)
    gn = G0 / (np.linalg.norm(G0) + 1e-12)
    coarse = np.geomspace(0.5, 200.0, 24); cl = [ce(logits_of(-e * gn)) for e in coarse]
    jc = int(np.argmin(cl))
    fine = np.linspace(coarse[max(0, jc - 1)], coarse[min(len(coarse) - 1, jc + 1)], 21)
    fl = [ce(logits_of(-e * gn)) for e in fine]
    jf = int(np.argmin(fl)); eta_star = fine[jf]; loss_star = fl[jf]
    fixed = ce(logits_of(-10.0 * gn))
    t3 = abs(loss_star - actual_loss(-eta_star * gn))
    print(f"  T3 EXACT LINE SEARCH: loss along −∇ forecast==actual |Δ| {t3:.1e} [{'PASS' if t3 < 1e-9 else 'FAIL'}] "
          f"-> enables exact optimal-step: η*={eta_star:.1f} loss {loss_star:.4f} vs naive η=10 loss {fixed:.4f} (base {base:.4f})")

    # T4 — cheap exact last-layer optimization (instrument-only: no full forward, no backprop)
    dW = Z.copy(); K = 12
    for _ in range(K):
        _, g = loss_and_grad(dW)
        gn = g / (np.linalg.norm(g) + 1e-12)
        cand = np.geomspace(0.3, 80.0, 12)
        ls = [ce(logits_of(dW - e * gn)) for e in cand]
        dW = dW - cand[int(np.argmin(ls))] * gn
    instr_final = ce(logits_of(dW)); actual_final = actual_loss(dW)
    t4 = abs(instr_final - actual_final)
    print(f"  T4 CHEAP EXACT LAST-LAYER OPT ({K} instrument-only steps, no forward/backprop): "
          f"loss {base:.4f} -> {instr_final:.4f}; final forecast==actual |Δ| {t4:.1e} [{'PASS' if t4 < 1e-9 else 'FAIL'}]")
    return {"name": name, "T1": t1, "T2": t2, "T3": t3, "T4": t4, "base": base, "opt": instr_final}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The instrument as a closed-form last-layer trainer.")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== CLOSED-FORM LAST-LAYER TRAINER SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  T1 grad {r['T1']:.0e}  T2 loss {r['T2']:.0e}  T3 {r['T3']:.0e}  T4 {r['T4']:.0e}  "
                  f"| loss {r['base']:.3f}->{r['opt']:.3f}")
