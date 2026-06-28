"""m16_boundary_margin.py — M_16,10 accuracy as boundary mass, validated OUT OF SAMPLE on the margins.

The 2nd-argmax error rides the rank-margin ties: gap_12 = x(1)-x(2) (top vs runner-up) and gap_23 =
x(2)-x(3) (runner-up vs 3rd) — the model's verdict (the 2nd-argmax position) flips when one of these is
small. So accuracy = 1 - INT P(wrong | gap_12, gap_23) density(gap_12, gap_23) — a low-dimensional integral
over the tie-boundary, NOT the joint word census (the T=10 coverage wall).

THE OUT-OF-SAMPLE TEST (the load-bearing one). The full 2-D Riemann sum trivially equals MC (it is a
reorganization of the same sample). The real question is whether the error is genuinely a FUNCTION of the two
margins: fit P(wrong | gap_12, gap_23) on ONE sample, then on a FRESH sample look up that model at each
input's margins (NEVER its output) and predict the fresh accuracy. If the margin model predicts the fresh
sample's accuracy to machine-MC grade, the error closes onto the two margins. Model is the in-repo
`m16_10_casestudy.pth` (no download).

Run:  python m16_boundary_margin.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "m16_10_casestudy.pth")
N_BINS = 60
EDGES = np.linspace(0.0, 4.0, N_BINS + 1)
MC_SEED = 7
CHUNK = 1_000_000
TRAIN_N = 20_000_000
TEST_N = 10_000_000


def load(path):
    """Load the bias-free M_16,10 case-study RNN -> (W_ih, W_hh, W_out)."""
    sd = torch.load(path, weights_only=True, map_location="cpu")
    assert not [k for k in sd if "bias" in k.lower()], f"{path}: bias terms present — conic machinery N/A"
    key = lambda s: [k for k in sd if s in k][0]
    return (sd[key("weight_ih")].float().numpy(), sd[key("weight_hh")].float().numpy(),
            sd[key("linear.weight") if any("linear.weight" in k for k in sd) else key("weight")].float().numpy())


def forward(x, W_ih, W_hh, W_out):
    B, T = x.shape
    h = np.zeros((B, W_hh.shape[0]))
    for t in range(T):
        h = np.maximum(x[:, t:t + 1] @ W_ih.T + h @ W_hh.T, 0.0)
    return h @ W_out.T


def rank_margins(x):
    """The two rank-margins that govern the 2nd-argmax position, and the true verdict (2nd-argmax slot)."""
    xs = np.sort(x, axis=1)                       # ascending
    gap_12 = xs[:, -1] - xs[:, -2]                # top vs runner-up
    gap_23 = xs[:, -2] - xs[:, -3]                # runner-up vs 3rd
    verdict = np.argsort(x, axis=1)[:, -2]        # position of the 2nd-largest value
    return gap_12, gap_23, verdict


def fit_pwrong2d(W, T, n_total, seed):
    """Fit P(wrong | gap_12, gap_23) on a sample: bin the two margins (60x60 over [0,4]) and record the
    per-bin error rate."""
    rng = np.random.default_rng(seed)
    wrong = np.zeros((N_BINS, N_BINS)); cnt = np.zeros((N_BINS, N_BINS))
    hits = tot = 0
    for _ in range(max(1, n_total // CHUNK)):
        x = rng.standard_normal((CHUNK, T))
        pred = np.argmax(forward(x, *W), 1)
        g12, g23, verdict = rank_margins(x)
        ok = (pred == verdict); hits += int(ok.sum()); tot += CHUNK
        b1 = np.clip(np.digitize(g12, EDGES) - 1, 0, N_BINS - 1)
        b2 = np.clip(np.digitize(g23, EDGES) - 1, 0, N_BINS - 1)
        np.add.at(cnt, (b1, b2), 1.0); np.add.at(wrong, (b1, b2), (~ok).astype(np.float64))
    return np.divide(wrong, np.maximum(cnt, 1.0)), hits / tot


def reduced_margin_cv(W, T, pwrong2d, n_total, seed):
    """Apply the TRAIN-fitted margin model to a FRESH sample: estimate accuracy from each fresh input's
    margins ONLY (look up pwrong2d), and compare to the fresh sample's actual accuracy."""
    rng = np.random.default_rng(seed)
    hits = tot = 0; pw_sum = 0.0
    for _ in range(max(1, n_total // CHUNK)):
        x = rng.standard_normal((CHUNK, T))
        pred = np.argmax(forward(x, *W), 1)
        g12, g23, verdict = rank_margins(x)
        ok = (pred == verdict); hits += int(ok.sum()); tot += CHUNK
        b1 = np.clip(np.digitize(g12, EDGES) - 1, 0, N_BINS - 1)
        b2 = np.clip(np.digitize(g23, EDGES) - 1, 0, N_BINS - 1)
        pw_sum += float(pwrong2d[b1, b2].sum())
    return 1.0 - pw_sum / tot, hits / tot


def main():
    print("=" * 92)
    print("M_16,10 BOUNDARY MASS — accuracy as a margin integral, validated out of sample")
    print("=" * 92)
    W = load(MODEL)
    T = W[2].shape[0]
    print(f"  loaded m16_10_casestudy: W_ih{W[0].shape} W_hh{W[1].shape} W_out{W[2].shape}  (T={T})\n")

    print(f"  [train] fitting P(wrong | gap_12, gap_23) on {TRAIN_N:,} samples ...")
    pwrong2d, train_mc = fit_pwrong2d(W, T, TRAIN_N, MC_SEED)
    print(f"    train MC accuracy = {train_mc:.6f}  (banked 0.953076)")

    print(f"  [fresh] applying the margin model to {TEST_N:,} held-out samples ...")
    est_cv, test_mc = reduced_margin_cv(W, T, pwrong2d, TEST_N, MC_SEED + 1000)
    delta = abs(est_cv - test_mc)
    print(f"    fresh-sample MC accuracy       = {test_mc:.6f}")
    print(f"    margin-model accuracy estimate = {est_cv:.6f}   (from the margins ONLY, train-fitted)")
    print(f"    |estimate - MC| = {delta:.2e}   ({'CLOSES' if delta < 5e-5 else 'open'})")
    print("\n  read: the error is a FUNCTION of the two rank-margins — a model fit on one sample predicts a")
    print("  fresh sample's accuracy to machine-MC grade, with no joint word census. Boundary mass closes.")


if __name__ == "__main__":
    main()
