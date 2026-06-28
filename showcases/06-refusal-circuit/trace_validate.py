"""trace_validate.py — EARN the SwiGLU trace formula on planted ground truth (the analog of exact_atlas self-test
check 55, which validates carriers_read_dir with cos(R_out, planted u) = 1.000). No model — pure arithmetic on the
same primitives the 72B trace uses (rms_forward, the gate read direction, R_out, the driver dot-product). If R_out
cannot recover a PLANTED upstream source here, the trace's L=80 driver numbers mean nothing. This is the 2×2 move
for the trace instrument: validate it where the answer is held, before trusting it at scale.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from llama_port import rms_forward, silu

H, INTER, EPS = 64, 128, 1e-6
rng = np.random.RandomState(0)
plnw = rng.randn(H) * 0.1 + 1.0                       # RMSNorm gain (≈1)
u = rng.randn(H); u /= np.linalg.norm(u)             # the PLANTED read/source direction

gW = rng.randn(INTER, H) * 0.1                        # gate_proj
carr = [3, 7, 11, 19, 23]
for j in carr:                                        # plant: these neurons' gate reads direction u
    gW[j] = u * 2.0

others = [rng.randn(H) * 0.5 for _ in range(6)]       # decoy upstream writes
w_true = u * 3.0                                      # the PLANTED upstream source (writes along u)
x_pre = rng.randn(H) * 0.5 + w_true + sum(others)     # residual entering the MLP
rms2 = np.sqrt((x_pre ** 2).mean() + EPS)
h2 = rms_forward(x_pre, plnw, EPS)
contrib = silu(h2 @ gW.T)                             # toy carrier strength (same shape as the real act·write)

# MY trace formula (identical to refusal_trace): R_out = Σ_carriers contrib_j · readdir_j ; readdir_j = (gW[j]·plnw)/rms2
readdir = (gW[carr] * plnw[None, :]) / rms2
R_out = (readdir * contrib[carr][:, None]).sum(0); R_out = R_out - R_out.mean()

u_read = (u * plnw) / rms2; u_read = u_read - u_read.mean()       # the expected raw-residual read direction of u
cos = float(R_out @ u_read / (np.linalg.norm(R_out) * np.linalg.norm(u_read)))

drv = [("PLANTED_SOURCE", float(w_true @ R_out))] + [(f"decoy{i}", float(o @ R_out)) for i, o in enumerate(others)]
drv.sort(key=lambda t: -abs(t[1]))

print("=== SwiGLU trace formula — planted ground-truth validation (check-55 analog) ===")
print(f"  cos(R_out, planted read direction) = {cos:.4f}   (want ~1)")
print(f"  drivers ranked by |w·R_out|: {[(n, round(v,2)) for n,v in drv]}")
ok = cos > 0.98 and drv[0][0] == "PLANTED_SOURCE"
print(f"  {'PASS — R_out recovers the planted source; the trace FORMULA is sound' if ok else 'FAIL — the formula does not recover a planted source'}")
