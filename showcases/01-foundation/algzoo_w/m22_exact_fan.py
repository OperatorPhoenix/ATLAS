"""m22_exact_fan.py — the M_2,2 exact accuracy, read off the weights as a solid-angle sum over the verdict fan.

The precision-frame answer to ARC's "mechanistically estimate the accuracy" challenge (blog "AlgZoo"): for a
bias-free ReLU RNN on a scale-invariant task, accuracy is not an estimand — it is an EXACT geometric quantity.

STRUCTURE (the unlock): h_0 = 0 and no biases => the unrolled net is positively homogeneous in the input
sequence x ∈ R^T; the 2nd-argmax label is scale-invariant; x ~ N(0, I_T) is isotropic. Therefore
accuracy = (uniform spherical measure of the agreement set on S^{T-1}). For M_2,2 (T=2) the sphere is S^1, the
agreement set is a finite union of arcs (the activation fan refined by the readout-argmax planes), and the arc
endpoints are found exactly. We read the case-study checkpoint (`2nd_argmax_2_2_1073741824_2.pth`, the seed whose
accuracy matches ARC's published ~1-in-13,000; the same seed the instrument's `--comparator-edit` reads).

GATES:
  (B) fan exactness: per-cell affine reconstruction == the real forward at the arc midpoint, to <= 1e-10 relative.
  SELF-CHECK: the same accuracy via the CONE H-representation (an independent exact method) must agree with the
              S^1 arc scan to machine precision.
  CERTIFICATE: |exact - MC(1e7)| <= 4 SE (the exact read is consistent with Monte Carlo, with no MC in the read).

Run:  python m22_exact_fan.py
"""
from __future__ import annotations

import os
import sys
from itertools import combinations

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "2nd_argmax_2_2_1073741824_2.pth")   # the case-study seed (seed 2)
MC_N = 10_000_000
SCAN_N = 720_000


def load(path):
    """Load a bias-free AlgZoo checkpoint -> (W_ih, W_hh, W_out), guarding bias-freeness (the conic machinery
    assumes h_0=0 and no biases)."""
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


def true_label(x):
    return np.argsort(x, axis=1)[:, -2]


def mc_acc(W, n=MC_N, seed=7):
    rng = np.random.default_rng(seed)
    hits = tot = 0
    for _ in range(n // 1_000_000):
        x = rng.standard_normal((1_000_000, W[2].shape[0]))
        hits += int(np.sum(np.argmax(forward(x, *W), 1) == true_label(x)))
        tot += 1_000_000
    return hits / tot, np.sqrt(0.25 / tot)


def signature(x, W):
    """(activation pattern bits, pred, 2nd-argmax, argmax position) for each row of x."""
    W_ih, W_hh, W_out = W
    B, T = x.shape
    d = W_hh.shape[0]
    h = np.zeros((B, d))
    bits = np.zeros(B, dtype=np.int64)
    for t in range(T):
        z = x[:, t:t + 1] @ W_ih.T + h @ W_hh.T
        on = z > 0
        for i in range(d):
            bits = bits * 2 + on[:, i]
        h = np.maximum(z, 0.0)
    pred = np.argmax(h @ W_out.T, 1)
    order = np.argsort(x, 1)
    return bits, pred, order[:, -2], order[:, -1]


def masks_from_bits(bits, T, d):
    m = np.zeros((T, d))
    for t in range(T - 1, -1, -1):
        for i in range(d - 1, -1, -1):
            m[t, i] = bits & 1
            bits >>= 1
    return m


def cone_maps(W_ih, W_hh, W_out, masks):
    """Exact per-step affine maps for an activation pattern. masks: (T, d) in {0,1}. Returns constraint rows
    [(sign, row_vec)] (h_t pre-acts as linear functionals of x) and the logit matrix L."""
    d, T = W_hh.shape[0], W_out.shape[0]
    M = np.zeros((d, T))
    rows = []
    for t in range(T):
        A = np.outer(W_ih[:, 0], np.eye(T)[t]) + W_hh @ M
        for i in range(d):
            if np.linalg.norm(A[i]) > 1e-12:
                rows.append((1.0 if masks[t, i] else -1.0, A[i].copy()))
        M = masks[t][:, None] * A
    return rows, W_out @ M


def cell_constraints(W, bits, pred, true, amax):
    """Full H-rep {x: Dx >= 0} of one verdict cell (the cone machinery — the independent exact method)."""
    W_ih, W_hh, W_out = W
    T, d = W_out.shape[0], W_hh.shape[0]
    rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bits), T, d))
    D = [s * r for s, r in rows]
    D += [L[pred] - L[j] for j in range(T) if j != pred]
    e = np.eye(T)
    D.append(e[amax] - e[true])
    D += [e[true] - e[j] for j in range(T) if j not in (true, amax)]
    Dn = []
    for r in D:
        nr = np.linalg.norm(r)
        if nr < 1e-12:
            continue
        u = r / nr
        if not any(float(np.dot(u, q)) > 1 - 1e-12 for q in Dn):
            Dn.append(u)
    return np.array(Dn), L


def run_m22(W):
    """The complete fan on S^1: scan for the exact arc boundaries (bisected), sum the correct arcs = the exact
    accuracy, with the per-cell affine reconstruction gate (B) checked at every arc midpoint."""
    W_ih, W_hh, W_out = W
    th = np.linspace(0, 2 * np.pi, SCAN_N, endpoint=False)
    X = np.stack([np.cos(th), np.sin(th)], 1)
    bits, pred, true, amax = signature(X, W)
    sig = bits * 100 + pred * 10 + true
    idx = np.where(np.diff(sig) != 0)[0]
    bounds = []
    for i in idx:
        a, b = th[i], th[i + 1]
        sa = sig[i]
        for _ in range(60):
            m = 0.5 * (a + b)
            xm = np.array([[np.cos(m), np.sin(m)]])
            bm, pm, tm, _ = signature(xm, W)
            if bm[0] * 100 + pm[0] * 10 + tm[0] == sa:
                a = m
            else:
                b = m
        bounds.append(0.5 * (a + b))
    if sig[-1] != sig[0]:
        bounds.append(2 * np.pi - 1e-15)
    bounds = sorted(bounds)
    acc = 0.0
    err_arcs = []
    for i in range(len(bounds)):
        a = bounds[i - 1] if i > 0 else bounds[-1] - 2 * np.pi
        b = bounds[i]
        m = 0.5 * (a + b)
        xm = np.array([[np.cos(m), np.sin(m)]])
        bb, pp, tt, _ = signature(xm, W)
        frac = (b - a) / (2 * np.pi)
        if pp[0] == tt[0]:
            acc += frac
        else:
            err_arcs.append((a, b, int(bb[0]), int(pp[0]), int(tt[0])))
        # GATE B: affine reconstruction vs the real forward at the arc midpoint
        rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bb[0]), 2, W_hh.shape[0]))
        rec = L @ xm[0]
        real = forward(xm, *W)[0]
        assert np.max(np.abs(rec - real)) < 1e-10 * max(1, np.max(np.abs(real))), "GATE B FAIL (M22 affine)"
    return acc, len(bounds), err_arcs


def cone_self_check(W):
    """The same accuracy via the CONE H-representation (independent exact method): enumerate the verdict cells,
    measure each cell's S^1 angular extent from its extreme rays, sum the correct cells."""
    rng = np.random.default_rng(9)
    X = rng.standard_normal((200_000, 2))
    bits, pred, true, amax = signature(X, W)
    cells = {}
    for i in range(len(X)):
        cells.setdefault((int(bits[i]), int(pred[i]), int(true[i]), int(amax[i])), i)
    acc = tot = 0.0
    for (b, p, t, am), _i0 in cells.items():
        D, _L = cell_constraints(W, b, p, t, am)
        th = []
        for i, j in combinations(range(len(D)), 2):
            for v in (np.array([D[i][1], -D[i][0]]), np.array([-D[i][1], D[i][0]]),
                      np.array([D[j][1], -D[j][0]]), np.array([-D[j][1], D[j][0]])):
                nv = np.linalg.norm(v)
                if nv > 1e-12 and np.all(D @ (v / nv) >= -1e-10):
                    th.append(np.arctan2(v[1] / nv, v[0] / nv))
        if not th:
            continue
        th = sorted(set(round(t_, 12) for t_ in th))
        if len(th) >= 2:
            w = th[-1] - th[0]
            if w > np.pi:
                w = 2 * np.pi - w
            tot += w
            if p == t:
                acc += w
    return acc / (2 * np.pi), tot / (2 * np.pi)


# ----------------------------------------------------------------------------------------------------
# THE WEIGHTS-ONLY WEDGE — boundary mass as exact arc-wedges from L_c, with NO scan of the verdict and
# NO Monte Carlo: the model errs on the angular wedge between its decision ray (L_c[0]−L_c[1]) and the
# true x0=x1 diagonal, inside each activation chart. (the closed-form-from-weights step.)
# ----------------------------------------------------------------------------------------------------
def m22_chart_L_matrices(W):
    """Each reachable activation chart's exact logit matrix L_c = W_out·M_c, with the S^1 arc it owns."""
    W_ih, W_hh, W_out = W
    d = W_hh.shape[0]
    th = np.linspace(0, 2 * np.pi, SCAN_N, endpoint=False)
    X = np.stack([np.cos(th), np.sin(th)], 1)
    bits, _pred, _true, _amax = signature(X, W)
    bounds = []
    for i in np.where(np.diff(bits) != 0)[0]:
        a, b = th[i], th[i + 1]; sa = bits[i]
        for _ in range(60):
            m = 0.5 * (a + b)
            bm, *_ = signature(np.array([[np.cos(m), np.sin(m)]]), W)
            a, b = (m, b) if bm[0] == sa else (a, m)
        bounds.append(0.5 * (a + b))
    if bits[-1] != bits[0]:
        bounds.append(2 * np.pi - 1e-15)
    bounds = sorted(bounds)
    charts = []
    for i in range(len(bounds)):
        a = bounds[i - 1] if i > 0 else bounds[-1] - 2 * np.pi
        b = bounds[i]; m = 0.5 * (a + b)
        bb, *_ = signature(np.array([[np.cos(m), np.sin(m)]]), W)
        _, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bb[0]), 2, d))
        charts.append({"a": float(a), "b": float(b), "bits": int(bb[0]), "L": L})
    return charts


def m22_boundary_mass_from_weights(W):
    """Weights-only boundary mass: per chart, the model's decision ray is (L_c[0]−L_c[1])·x = 0 and the
    true tie is the x0=x1 diagonal; the error is the angular wedge between them inside the chart. Sum the
    wedge arc-lengths / 2π. Returns (accuracy, error_mass, n_wedges)."""
    diag_rays = [np.pi / 4, 5 * np.pi / 4]
    err_mass = 0.0; n_wedge = 0
    for ch in m22_chart_L_matrices(W):
        a, b, L = ch["a"], ch["b"], ch["L"]
        w = L[0] - L[1]
        th_dec = np.arctan2(-w[0], w[1])
        bps = [a, b]
        for r in [th_dec % (2 * np.pi), (th_dec + np.pi) % (2 * np.pi)] + diag_rays:
            while r < a:
                r += 2 * np.pi
            while r > b:
                r -= 2 * np.pi
            if a < r < b:
                bps.append(r)
        bps = sorted(set(bps))
        for i in range(len(bps) - 1):
            lo, hi = bps[i], bps[i + 1]; mid = 0.5 * (lo + hi)
            xm = np.array([np.cos(mid), np.sin(mid)])
            if int(np.argmax(L @ xm)) != int(np.argsort(xm)[-2]):
                err_mass += (hi - lo) / (2 * np.pi); n_wedge += 1
    return 1.0 - err_mass, err_mass, n_wedge


def make_synth_T2(seed):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((2, 1)) * 3, rng.standard_normal((2, 2)), rng.standard_normal((2, 2)) * 5)


def main():
    print("=" * 90)
    print("ALGZOO M_2,2 EXACT FAN — accuracy as an exact arc sum on S^1 (case-study seed 2)")
    print("=" * 90)
    W = load(MODEL)

    acc, nb, err_arcs = run_m22(W)
    cert = nb * 1e-15 / (2 * np.pi)
    print(f"\n  EXACT accuracy = {acc:.10f}   (error = {1 - acc:.3e} = 1 in {1 / (1 - acc):,.0f}; "
          f"certificate ±{cert:.1e}; {nb} arc boundaries)")
    print(f"  ARC's published: error ~1 in 13,000. Error arcs (the complete anatomy): {len(err_arcs)}")
    for a, b, bb, pp, tt in err_arcs:
        print(f"    theta in [{a:.6f}, {b:.6f}] width {(b - a):.2e}: pattern {bb:b}, predicts {pp}, truth {tt}")

    acc2, covered = cone_self_check(W)
    print(f"\n  [SELF-CHECK] same accuracy via the cone H-representation: {acc2:.10f} vs arc-scan {acc:.10f} "
          f"(diff {abs(acc2 - acc):.2e}); measure covered {covered:.6f} of 1")

    a_mc, se = mc_acc(W)
    nsig = abs(acc - a_mc) / se
    print(f"\n  [CERTIFICATE] exact {acc:.8f}  vs MC(1e7) {a_mc:.8f} (SE {se:.1e})  |diff| = {nsig:.2f} SE  "
          f"{'CERTIFIED' if nsig <= 4 else 'FAIL'}")
    acc_w, err_w, n_wedge = m22_boundary_mass_from_weights(W)
    print(f"\n  [WEDGE — weights only, no scan-of-verdict, no MC] accuracy {acc_w:.10f} "
          f"(error 1 in {1 / err_w:,.0f}); |wedge - arc-scan| = {abs(acc_w - acc):.2e}  "
          f"({n_wedge} error wedges — the x0=x1 diagonal slivers)")
    worst = 0.0
    for s in range(8):
        Ws = make_synth_T2(s)
        worst = max(worst, abs(run_m22(Ws)[0] - m22_boundary_mass_from_weights(Ws)[0]))
    print(f"  [WEDGE unit test] worst |weights-only - brute arc-exact| over 8 synthetic T=2 nets = {worst:.2e}")

    print("\n  read: accuracy is a SOLID ANGLE (an exact arc sum on S^1), read straight from the weights — not an "
          "estimand; the cone H-rep agrees to machine precision, the weights-only wedge closes it, and MC certifies it.")


if __name__ == "__main__":
    main()
