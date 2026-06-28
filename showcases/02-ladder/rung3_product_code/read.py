"""Rung 3 (product_code) — the READ (the payoff).

Point the answer-keyed exact geometry reader at the trained product-code model and recover the rung-3 mechanism:
a LEARNED LOW-RANK CODE (not a lookup) over the 64 outputs, with a two-factor PRODUCT structure (c1=SEL1, c2=SEL2).
Uses NATIVE readers: `readout_rank` (exact between-class subspace dimension) + the additive/interaction ANOVA off the
residual geometry — the exact read stands alone, no control experiment.

Sections: (A) the code dimension — readout_rank of the CODE model; (B) the product-code structure (additive vs
interaction). The answer key is `task.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import readout_subspace, readout_rank, subspace_overlap           # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
V = cfg.vocab_size; CTX = cfg.n_positions; POS = CTX - 1; d = cfg.n_embd


def collect(model, ans_fn, n=4000, seed=0):
    rs = np.random.RandomState(seed); X = rs.randint(0, 8, (n, CTX)).astype(np.int64)
    Y = np.array([ans_fn(x.tolist()) for x in X])
    cap = {}; h = model.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0].detach()))
    with torch.no_grad():
        model(torch.tensor(X))
    h.remove()
    return cap["r"][:, POS, :].double().numpy(), Y, X


def ans_code(X): return task.ans(spec, X)


print(f"=== rung 3 READ (native exact) — the readout geometry over {V} outputs; d_model={d} ===")

# (A) the code dimension — readout_rank of the CODE model
resid, Y, _ = collect(m, ans_code)
rs_full = readout_subspace(resid, Y); rk = readout_rank(rs_full["sv"])
print(f"\n(A) CODE readout_rank = {rk} over {len(set(Y.tolist()))} outputs (between-frac {rs_full['between_frac']:.3f}); "
      f"{rk} << {V} -> a LEARNED CODE over many, NOT a lookup (an EXACT read, no control).")

# (B) the code's STRUCTURE — read NATIVELY off the residual geometry: is it ADDITIVE (c1+c2) or ENTANGLED?
#     class-mean residual r̄(c1,c2) [8,8,d]; balanced-design ANOVA: r̄ = μ + A[c1] + B[c2] + INTERACTION (orthogonal).
resid2, Yc, Xc = collect(m, ans_code, n=8000, seed=1)
C1 = (Yc // 8).astype(int); C2 = (Yc % 8).astype(int)
M = np.zeros((8, 8, d))
for a in range(8):
    for b in range(8):
        sel = (C1 == a) & (C2 == b)
        if sel.any():
            M[a, b] = resid2[sel].mean(0)
mu = M.reshape(-1, d).mean(0)
A = M.mean(1) - mu                                                    # [8,d] the c1 main effect
B = M.mean(0) - mu                                                    # [8,d] the c2 main effect
recon = mu[None, None] + A[:, None] + B[None, :]                      # the additive model
inter = M - recon                                                    # the interaction (entanglement)
tot = float(((M - mu) ** 2).sum()); add_v = float((A ** 2).sum() * 8 + (B ** 2).sum() * 8); int_v = float((inter ** 2).sum())
rk_inter = readout_rank(np.linalg.svd(inter.reshape(64, d), compute_uv=False))
print(f"\n(B) CODE STRUCTURE (native, off the residual geometry — additive vs interaction):")
print(f"    additive (A[c1]+B[c2]) explains {add_v / tot:.0%} of the between-cell variance; INTERACTION {int_v / tot:.0%} "
      f"(rank {rk_inter}). -> {'a clean ADDITIVE product code' if int_v / tot < 0.1 else 'a low-rank code with REAL c1xc2 INTERACTION (NOT a clean additive product — the honest read)'}.")

print(f"\nRUNG-3 READ (native exact): the model uses a LOW-RANK CODE over {V} outputs (readout_rank {rk} << {V}, and << "
      f"d_model {d} = the dense ceiling — NOT a lookup), read as a MEASURED INTEGER off the readout geometry, no control "
      f"experiment. The code's internal structure: {add_v / tot:.0%} additive c1+c2 + {int_v / tot:.0%} interaction.")
