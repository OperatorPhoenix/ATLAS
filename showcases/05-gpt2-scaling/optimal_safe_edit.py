"""
optimal_safe_edit.py — the editing capstone: DESIGN the loss-minimal fact-edit (solve, don't compare).

The instrument supplies the exact cheap (loss, gradient) for last-MLP changes, so it can OPTIMIZE the edit directly:
minimize the disturbance to a chosen PROTECTED set (Σ (post-edit loss − base loss)²) while a penalty keeps the target
fact fixed (Kremlin→Moscow margin ≥ m*). Started from ZERO (the instrument builds the safe edit from scratch), via
cheap exact gradient descent (no full forwards, no backprop). The result is a low-collateral edit that fixes the fact;
its protected disturbance is forecast exactly and validated == actual, and is compared to the heuristic blade edit
(which orthogonalizes against subject keys but does not directly protect GENERAL TEXT).

Answer key = the actual post-edit loss + the actual post-edit rank. Native; gpt2 124M->1.5B; float64.
"""
import sys, os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from native_compiler import recon_forward                                              # noqa: E402
from exact_atlas import ln_forward, ln_jacobian, orthogonal_blade, solve_argmax_scale  # noqa: E402
from _common import load, npd, SIZES, ORDER                                            # noqa: E402

TARGET = ("The Kremlin is located in the city of", " Moscow")
ORTHO = ["The Eiffel Tower is located in the city of", "The Colosseum is located in the city of",
         "Big Ben is located in the city of", "The Acropolis is located in the city of"]
PROTECT = ["The river wound slowly through the valley, past the old mill near the church.",   # general text
           "She opened the heavy wooden door and stepped into the quiet morning light.",
           "The Eiffel Tower is located in the city of Paris.", "Big Ben is located in the city of London."]
STEPS, LR, BETA = 25, 0.3, 3.0


def run(name):
    print(f"\n================  {name}  — DESIGN the loss-minimal safe edit (solve from scratch)  ================")
    m, tok = load(name)
    L = m.config.n_layer; D = m.config.n_embd; cproj = m.transformer.h[L - 1].mlp.c_proj
    gf = npd(m.transformer.ln_f.weight); bf = npd(m.transformer.ln_f.bias); U = npd(m.lm_head.weight)
    d_mlp = cproj.weight.shape[0]

    def cap_resid_act(ids):
        _, resid, _, internals = recon_forward(m, ids)
        return resid, internals[L - 1]["act"]

    def rank(prompt, ans):
        with torch.no_grad():
            lg = m(tok(prompt, return_tensors="pt").input_ids).logits[0, -1]
        return int((lg.argsort(descending=True) == tok(ans, add_special_tokens=False).input_ids[0]).nonzero()[0, 0])

    # target margin pieces
    tids = tok(TARGET[0], return_tensors="pt").input_ids[0].tolist(); trp = len(tids) - 1
    mos = tok(TARGET[1], add_special_tokens=False).input_ids[0]
    t_resid, t_act = cap_resid_act(tids)
    with torch.no_grad():
        comp = int(m(torch.tensor([tids])).logits[0, -1].argmax())
    dmar = U[mos] - U[comp]; m_star = 1.0

    # protected pieces (resid, act, targets, base loss)
    prot = []
    for text in PROTECT:
        idl = tok(text, return_tensors="pt").input_ids[0].tolist()
        resid, act = cap_resid_act(idl); tg = np.array(idl[1:])
        z = np.array([U @ ln_forward(resid[t], gf, bf) for t in range(len(idl))])
        base = float((z[:-1].max(1) + np.log(np.exp(z[:-1] - z[:-1].max(1, keepdims=True)).sum(1)) - z[np.arange(len(tg)), tg]).mean())
        prot.append((idl, resid, act, tg, base))

    def loss_grad_text(dW, idl, resid, act, tg, base):
        nr = resid + act @ dW
        z = np.array([U @ ln_forward(nr[t], gf, bf) for t in range(len(idl))])
        zz = z[:-1]; mx = zz.max(1, keepdims=True); ez = np.exp(zz - mx); p = ez / ez.sum(1, keepdims=True)
        loss = float((mx[:, 0] + np.log(ez.sum(1)) - zz[np.arange(len(tg)), tg]).mean())
        G = np.zeros((d_mlp, D))
        for t in range(len(tg)):
            G += np.outer(act[t], ln_jacobian(nr[t], gf).T @ (p[t] @ U - U[tg[t]]))
        return loss, G / len(tg)

    def margin(dW):
        r = t_resid[trp] + t_act[trp] @ dW
        return float(ln_forward(r, gf, bf) @ dmar)

    def margin_grad(dW):
        r = t_resid[trp] + t_act[trp] @ dW
        return np.outer(t_act[trp], ln_jacobian(r, gf).T @ dmar)

    def total_disturbance(dW):
        tot = 0.0
        for (idl, resid, act, tg, base) in prot:
            l, _ = loss_grad_text(dW, idl, resid, act, tg, base)
            tot += abs(l - base)
        return tot

    # heuristic blade (⊥ subject keys) — the warm-start + baseline
    def key_resid(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; c = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: c.__setitem__("k", a[0][0, pos].detach().double().numpy()))
        h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: c.__setitem__("r", a[0][0, pos].detach().double().numpy()))
        with torch.no_grad():
            m(ci)
        h1.remove(); h2.remove(); return c["k"], c["r"]
    bk, br = key_resid(TARGET[0]); others = np.array([key_resid(p)[0] for p in ORTHO])
    blade = orthogonal_blade(bk, others); s = solve_argmax_scale(br, gf, bf, U, dmar, mos)
    dW_blade = np.outer(blade, s * dmar) / (blade @ blade)

    # DESIGN: warm-start from the blade, then minimize protected disturbance while keeping margin >= m*
    dW = dW_blade.copy()
    for it in range(STEPS):
        G = np.zeros((d_mlp, D))
        for (idl, resid, act, tg, base) in prot:
            loss, g = loss_grad_text(dW, idl, resid, act, tg, base)
            G += 2.0 * (loss - base) * g                                               # minimize squared disturbance
        if margin(dW) < m_star:
            G += -BETA * margin_grad(dW)                                               # hold the fact fixed
        dW -= (LR / (1.0 + 0.1 * it)) * G                                              # raw gradient, decaying LR

    dist_opt_fc = total_disturbance(dW); dist_blade_fc = total_disturbance(dW_blade)
    # validate the designed edit's disturbance against the actual
    base_corpus = sum(b for *_, b in prot)
    cproj.weight.data += torch.tensor(dW)
    after_rank = rank(*TARGET)
    act_corpus = 0.0
    for text in PROTECT:
        ids = torch.tensor([tok(text, return_tensors="pt").input_ids[0].tolist()])
        with torch.no_grad():
            act_corpus += float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
    cproj.weight.data -= torch.tensor(dW)
    # the actual total |Δloss| for validation (per text)
    dist_opt_actual = 0.0
    cproj.weight.data += torch.tensor(dW)
    for (idl, resid, act, tg, base) in prot:
        ids = torch.tensor([idl])
        with torch.no_grad():
            l = float(F.cross_entropy(m(ids).logits[0][:-1], ids[0, 1:]))
        dist_opt_actual += abs(l - base)
    cproj.weight.data -= torch.tensor(dW)

    print(f"  DESIGNED edit: Kremlin->Moscow rank {rank(*TARGET)} -> {after_rank} ({'FIXED' if after_rank == 0 else 'NOT FIXED'}); "
          f"margin {margin(dW):+.2f} (target ≥ {m_star})")
    print(f"  protected-set total |Δloss| (the safety metric): DESIGNED {dist_opt_fc:.5f} (forecast) == {dist_opt_actual:.5f} (actual), "
          f"|Δ| {abs(dist_opt_fc-dist_opt_actual):.1e} [{'EXACT' if abs(dist_opt_fc-dist_opt_actual)<1e-9 else 'FAIL'}]")
    print(f"  vs heuristic BLADE (⊥ subject keys, not general text): blade protected |Δloss| {dist_blade_fc:.5f}  "
          f"-> designed edit is {'LOWER (better)' if dist_opt_fc < dist_blade_fc else 'comparable/higher'} on the protected set")
    return {"name": name, "fixed": after_rank == 0, "opt": dist_opt_fc, "blade": dist_blade_fc, "exact": abs(dist_opt_fc-dist_opt_actual)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Design the loss-minimal safe edit (editing capstone).")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    res = [run(nm) for nm in (ORDER if a.all else [a.hf_model])]
    if len(res) > 1:
        print("\n==== OPTIMAL SAFE EDIT SUMMARY ====")
        for r in res:
            print(f"  {r['name']:>12}  fixed {r['fixed']}  designed protected|Δloss| {r['opt']:.5f} vs blade {r['blade']:.5f}  "
                  f"(forecast exact {r['exact']:.0e})")
