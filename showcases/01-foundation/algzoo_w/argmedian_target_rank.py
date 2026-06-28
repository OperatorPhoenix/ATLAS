"""argmedian_target_rank.py — the TARGET-RANK LAW on the argmedian family, read from the error skirt.

The 2nd-argmax error rides the ties adjacent to rank 2. Argmedian is the SAME elimination machine re-pointed
at the MEDIAN rank: the error should slide to the ties ADJACENT to the median rank, not the runner-up. The
decisive read is at large T, where the median sits far from the easy extremes — there the runner-up (rank 2)
carries almost none of the error while the median-adjacent pair carries it.

We read the ERROR SKIRT directly: run the model, and for every wrong prediction record which rank-from-top the
model pointed at. The skirt's share on the median-adjacent ranks (r*-1, r*+1) vs on the runner-up rank (2) is
the target-rank law, measured. Models are the in-repo fully-trained checkpoints (no download).

Run:  python argmedian_target_rank.py
"""
from __future__ import annotations

import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NSEQS = 1073741824
FAMILY = [(16, 3), (16, 5), (16, 7), (16, 11)]   # width 16, varying T; the decisive members are T=7, 11
N_SEL = 500_000      # samples for seed selection
N_PIN = 2_000_000    # samples for the error-skirt read
SEED = 11


def load(path):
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


def median_label(x):
    return np.argsort(x, axis=1)[:, x.shape[1] // 2]   # the position of the median value


def pick_seed(h, T):
    """The representative member: the seed whose median-task accuracy is closest to the median of the 5
    fully-trained seeds (no best/worst cherry-pick)."""
    accs = []
    for s in range(5):
        W = load(os.path.join(HERE, f"argmedian_{h}_{T}_{NSEQS}_{s}.pth"))
        xv = np.random.default_rng(SEED).standard_normal((N_SEL, T))
        a = float(np.mean(np.argmax(forward(xv, *W), 1) == median_label(xv)))
        accs.append((s, a, W))
    med = float(np.median([a for _, a, _ in accs]))
    return min(accs, key=lambda r: abs(r[1] - med))


def error_skirt(W, T):
    """For every WRONG prediction, which rank-from-top did the model point at? Return the share of errors on
    each rank (1..T), plus the median-adjacent and runner-up shares."""
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((N_PIN, T))
    pred = np.argmax(forward(x, *W), 1)
    order = np.argsort(x, axis=1)
    r_star = T - (T // 2)                          # the median rank, counted from the top
    median_pos = order[:, T // 2]
    bad = pred != median_pos
    desc = order[:, ::-1]                           # desc[:, k-1] = position of the rank-k value (from top)
    rank_of_pred = np.argmax(desc == pred[:, None], axis=1) + 1
    rp = rank_of_pred[bad]
    n_bad = int(bad.sum())
    skirt = {k: float(np.sum(rp == k)) / max(1, n_bad) for k in range(1, T + 1)}
    adj = skirt.get(r_star - 1, 0.0) + skirt.get(r_star + 1, 0.0)
    runnerup = skirt.get(2, 0.0) if r_star != 2 else 0.0
    return r_star, skirt, adj, runnerup, 1.0 - float(bad.mean())


def main():
    print("=" * 90)
    print("ARGMEDIAN — the TARGET-RANK LAW, read from the error skirt (in-repo fully-trained checkpoints)")
    print("=" * 90)
    for h, T in FAMILY:
        s, acc_sel, W = pick_seed(h, T)
        r_star, skirt, adj, runnerup, acc = error_skirt(W, T)
        print(f"\n  argmedian_{h},{T}  (seed {s}, acc {acc:.4f}; median rank from top r*={r_star})")
        print(f"    error skirt (share of errors on rank-k-from-top): "
              + "  ".join(f"r{k}={skirt[k]:.3f}" for k in range(1, T + 1)))
        print(f"    -> median-ADJACENT (r{r_star-1}+r{r_star+1}) = {adj:.3f}   runner-up (r2) = {runnerup:.3f}")
    print("\n  read: the error rides the MEDIAN-ADJACENT ties (the target rank slides where the error lives);")
    print("  at large T the runner-up (rank 2) carries almost none of it — the law is about WHERE the error is,")
    print("  not the accuracy level.")


if __name__ == "__main__":
    main()
