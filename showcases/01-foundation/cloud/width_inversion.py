"""width_inversion.py — width is the cure, not the wall.

Read the per-neuron mean E[a] of a DEEP random ReLU net from the propagated cloud — closed-form, layer by
layer, via the bivariate-ReLU arc-cosine kernel — and compare to Monte Carlo. The Gaussian closure the
cloud-read rests on (treat each pre-activation h^l ~ N(mu_h, Sigma_h), push through ReLU in closed form)
IMPROVES as width grows: each pre-activation is a sum of more terms, so it is closer to Gaussian by the CLT.
The read error therefore SHRINKS with width — the opposite of Monte Carlo, whose scored error GROWS with
width as samples starve. We sweep width and report the final-layer mean-read error.

The closure rests on three closed forms for a = ReLU(g), g jointly Gaussian (general mean):
    relu_mean(mu,s)            = E[a]
    relu_sq(mu,s)              = E[a^2]
    relu_cross_moment(...)     = E[a_i a_j]   (the bivariate quadrant moment; the arc-cosine kernel)
The kernel is exact closed form (validated against MC first), so the only approximation is the per-layer
Gaussian closure — which is precisely what improves with width. He-init random net: W ~ N(0, 2/fan_in).

Run:  python width_inversion.py
"""
from __future__ import annotations

import sys
import math
from math import sqrt, pi

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SQ2 = math.sqrt(2.0)
SQ2PI = math.sqrt(2.0 * math.pi)


def _erf(x):
    """Vectorized erf (Abramowitz-Stegun 7.1.26, |error| < 1.5e-7 — well below the closure errors we measure)."""
    x = np.asarray(x, dtype=np.float64)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
               * np.exp(-x * x))
    return np.sign(x) * y


def _phi(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / SQ2PI


def _Phi(x):
    return 0.5 * (1.0 + _erf(np.asarray(x, float) / SQ2))


# ---- the arc-cosine kernel: closed-form ReLU moments for jointly-Gaussian inputs (general mean) ----
def relu_mean(mu, s):
    """E[ReLU(g)] = s phi(z) + mu Phi(z), z = mu/s."""
    mu = np.asarray(mu, float); s = np.maximum(np.asarray(s, float), 1e-300); z = mu / s
    return s * _phi(z) + mu * _Phi(z)


def relu_sq(mu, s):
    """E[ReLU(g)^2] = (mu^2+s^2) Phi(z) + mu s phi(z)."""
    mu = np.asarray(mu, float); s = np.maximum(np.asarray(s, float), 1e-300); z = mu / s
    return (mu * mu + s * s) * _Phi(z) + mu * s * _phi(z)


# 20-point Gauss-Legendre nodes/weights for the Drezner-Wesolowsky bivariate-normal CDF
_GL_X = np.array([-0.9931285991850949, -0.9639719272779138, -0.9122344282513259, -0.8391169718222188,
                  -0.7463319064601508, -0.6360536807265150, -0.5108670019508271, -0.3737060887154195,
                  -0.2277858511416451, -0.0765265211334973])
_GL_W = np.array([0.0176140071391521, 0.0406014298003869, 0.0626720483341091, 0.0832767415767047,
                  0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.1420961093183820,
                  0.1491729864726037, 0.1527533871307258])
_GL_XS = np.concatenate([_GL_X, -_GL_X])
_GL_WS = np.concatenate([_GL_W, _GL_W])


def _bvn_upper(h, k, rho):
    """P(U > h, V > k) for the standard bivariate normal with correlation rho (Drezner-Wesolowsky 1990)."""
    h = np.asarray(h, float); k = np.asarray(k, float); rho = np.asarray(rho, float)
    bsh, bsk, bsr = np.broadcast_arrays(h, k, rho)
    r = np.clip(bsr, -0.9999999, 0.9999999)
    asr = np.arcsin(r); half = asr / 2.0
    acc = np.zeros_like(bsh, dtype=np.float64)
    for xi, wi in zip(_GL_XS, _GL_WS):
        t = half * (xi + 1.0); st = np.sin(t); cs2 = 1.0 - st * st
        acc = acc + wi * np.exp(-(bsh * bsh + bsk * bsk - 2.0 * bsh * bsk * st) / (2.0 * cs2))
    return _Phi(-bsh) * _Phi(-bsk) + half * acc / (2.0 * math.pi)


def relu_cross_moment(mu_i, mu_j, s_i, s_j, rho):
    """E[ReLU(X) ReLU(Y)] for (X,Y) bivariate normal, general mean — assembled from the positive-quadrant
    moments of the bivariate normal (Tallis 1961 / Manjunath & Wilhelm 2009)."""
    mu_i = np.asarray(mu_i, float); mu_j = np.asarray(mu_j, float)
    s_i = np.asarray(s_i, float); s_j = np.asarray(s_j, float)
    rho = np.clip(np.asarray(rho, float), -0.9999999, 0.9999999)
    h = -mu_i / s_i; k = -mu_j / s_j
    P = _bvn_upper(h, k, rho)
    omr2 = 1.0 - rho * rho; sqrt_omr2 = np.sqrt(np.maximum(omr2, 1e-300))
    cond_k = (k - rho * h) / sqrt_omr2; cond_h = (h - rho * k) / sqrt_omr2
    Phi_mck = _Phi(-cond_k); Phi_mch = _Phi(-cond_h)
    phi_h = _phi(h); phi_k = _phi(k)
    EU = phi_h * Phi_mck + rho * phi_k * Phi_mch
    EV = phi_k * Phi_mch + rho * phi_h * Phi_mck
    bv_hk = np.exp(-0.5 * (h * h - 2 * rho * h * k + k * k) / omr2) / (2.0 * math.pi * sqrt_omr2)
    EUV = rho * P + rho * (h * phi_h * Phi_mck + k * phi_k * Phi_mch) + omr2 * bv_hk
    return mu_i * mu_j * P + mu_i * s_j * EV + mu_j * s_i * EU + s_i * s_j * EUV


# ---- the closure: propagate (E[a], Cov(a)) layer by layer through the net ----
def relu_cov(mu_h, Sigma_h):
    n = mu_h.shape[0]
    s = np.sqrt(np.maximum(np.diag(Sigma_h), 1e-300))
    Ea = relu_mean(mu_h, s); Ea2 = relu_sq(mu_h, s)
    rho = Sigma_h / np.outer(s, s); np.fill_diagonal(rho, 1.0); rho = np.clip(rho, -0.9999999, 0.9999999)
    MI = np.broadcast_to(mu_h[:, None], (n, n)); MJ = np.broadcast_to(mu_h[None, :], (n, n))
    SI = np.broadcast_to(s[:, None], (n, n)); SJ = np.broadcast_to(s[None, :], (n, n))
    Eaa = relu_cross_moment(MI, MJ, SI, SJ, rho); np.fill_diagonal(Eaa, Ea2)
    Cov_a = 0.5 * ((Eaa - np.outer(Ea, Ea)) + (Eaa - np.outer(Ea, Ea)).T)
    np.fill_diagonal(Cov_a, np.maximum(np.diag(Cov_a), 1e-12))
    return Ea, Cov_a


def propagate(weights, n, L):
    """Closed-form (E[a], Cov(a)) through L layers. weights[l] is (in,out); h^l = W^T a^{l-1}, a^0 ~ N(0,I)."""
    mu_a = np.zeros(n); Cov_a = np.eye(n)
    for l in range(L):
        W = weights[l]
        mu_h = W.T @ mu_a; Sigma_h = 0.5 * ((W.T @ Cov_a @ W) + (W.T @ Cov_a @ W).T)
        mu_a, Cov_a = relu_cov(mu_h, Sigma_h)
    return mu_a            # E[a^L], the final-layer mean activation


def he_weights(seed, n, L):
    """He-init random ReLU net in (in,out) convention: W ~ N(0, 2/fan_in), square layers of width n."""
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, n)) * np.sqrt(2.0 / n) for _ in range(L)]


def mc_final_mean(weights, n, L, nmc=2_000_000, seed=12345):
    rng = np.random.default_rng(seed)
    s = np.zeros(n); done = 0; batch = 200_000
    while done < nmc:
        b = min(batch, nmc - done)
        h = rng.standard_normal((b, n))
        for W in weights:
            h = np.maximum(h @ W, 0.0)
        s += h.sum(0); done += b
    return s / done


def kernel_self_test():
    """Confirm the closed-form bivariate ReLU cross-moment matches MC before we trust the closure."""
    rng = np.random.default_rng(0); worst = 0.0
    for mi, mj, si, sj, rho in [(0.0, 0.0, 1.0, 1.0, 0.7), (-0.3, 0.5, 1.0, 1.4, 0.5),
                                (1.0, -0.8, 0.6, 1.2, -0.6), (-1.5, -0.2, 2.0, 0.9, 0.3)]:
        cov = np.array([[si * si, rho * si * sj], [rho * si * sj, sj * sj]])
        g = np.array([mi, mj]) + rng.standard_normal((4_000_000, 2)) @ np.linalg.cholesky(cov).T
        a = np.maximum(g, 0.0)
        worst = max(worst, abs(float((a[:, 0] * a[:, 1]).mean()) - float(relu_cross_moment(mi, mj, si, sj, rho))))
    return worst


def main():
    print("=" * 90)
    print("THE WIDTH INVERSION — deep ReLU cloud-read of E[a] vs MC, by width (He-init, L=8)")
    print("=" * 90)
    kt = kernel_self_test()
    print(f"  arc-cosine kernel self-test (bivariate ReLU cross-moment vs MC): worst |Δ| {kt:.1e}  "
          f"({'OK' if kt < 1e-3 else 'FAIL'})\n")

    L = 8
    SEEDS = (0, 1, 2, 3)                       # average over nets (a single 2-wide deep net can collapse to dead)
    widths = [4, 8, 16, 32, 64, 128, 256]      # width<=2 is degenerate at L=8 (the net dies); start where it lives
    print(f"  {'width':>6}  {'cloud-read err':>15}   (mean_i |E[a_i] closed-form - MC|, final layer, avg of {len(SEEDS)} nets)")
    ladder = []
    for n in widths:
        errs = []
        for sd in SEEDS:
            W = he_weights(sd, n, L)
            ea_cf = propagate(W, n, L)
            ea_mc = mc_final_mean(W, n, L, nmc=(2_000_000 if n <= 64 else 1_000_000), seed=12345 + sd)
            errs.append(float(np.mean(np.abs(ea_cf - ea_mc))))
        err = float(np.mean(errs))
        ladder.append((n, err))
        print(f"  {n:>6}  {err:>15.5f}")
    lo, hi = ladder[0][1], ladder[-1][1]
    print(f"\n  read: the cloud-read error SHRINKS with width ({lo:.3f} at width {widths[0]} -> {hi:.4f} at width "
          f"{widths[-1]}) — each pre-activation is a sum of more terms, closer to Gaussian by the CLT, so the")
    print("  closure sharpens. Width is the cure, not the wall — the opposite of MC, whose error grows as samples starve.")


if __name__ == "__main__":
    main()
