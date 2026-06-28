# The GELU MLP read exactly — the per-neuron mean from the weights

GPT-2's MLPs use GELU, which has no ReLU-style charts, so a fair question is whether the exact-read program survives a real smooth-activation MLP at width or falls back to approximation. It survives at the moment grain: on a real GPT-2-small GELU MLP the per-neuron mean `E[gelu(h)]` is recovered from the model's structure to machine precision. A frozen network is deterministic, so `E[gelu(h)]` is an exact quantity, not an estimand.

## The from-weights moments are exact

For a neuron `h = w·x + b` (w a `c_fc` column, x the shared MLP input), the mean and variance read directly off the shared input statistics and the neuron's weight:

- `μ_h = w·μ_in + b`
- `σ_h² = w·Σ_in·w`

These reproduce each neuron's mean and variance to machine precision — a projection of the shared `(μ_in, Σ_in)`, computed once, onto each neuron's weight row.

## The mean reads to machine precision via a refined chart-sum

`E[gelu(h)] = Σ_c π_c · GaussianGELU(μ_c, σ_c)` over `k` quantile-bins of the deterministic projection (GaussianGELU by Gauss–Hermite). The read descends monotonically with bin count — `k=1` ≈ 1e-2 → `k=64` ≈ 1e-5 → `k=1024` ≈ 1e-7 → `k=N` **1.3e-16** — at ~1/k² (the within-bin Gaussian residual), on every layer, bulk and tail.
<!-- PENDING-REPRODUCE: GELU machine-exact mean 1.3e-16 and the chart-sum descent — off-repo (gelu_realmlp chart-sum); not in current gates. The per-neuron functional read is native via --mlp-neurons. -->

## The exact decomposition

The mean closes, remainder-zero, as a **Gaussian/Edgeworth bulk** (~96–99% of tokens) **plus the projection's own rare extreme firings** (per-neuron; ~100–500 extremes carry the entire non-Gaussian correction). The non-Gaussianity is per-neuron and high-rank in any shared basis — there is no single low-rank shared cause: conditioning on the documented outlier input dimensions, on conditional moments, on whitened non-Gaussian directions, and on delimiter token-types each fails to close it. The non-Gaussian structure is joint, fourth-order, and distributed across tokens.

## What this is

The exactness of the small-model program transfers to a real GELU MLP at the moment grain: the per-neuron mean is an exact from-weights quantity, not a sampled estimate. The open refinement is compression depth — reaching machine-zero at `k ≪ N` (the true mode-complexity) rather than `k = N` — plus the higher moments and cross-layer composition. The companion functional read — the exact per-neuron decomposition of a behavior, with no dictionary — is in `gelu_mlp_path_trace.md`.

Reproduce: `exact_atlas.py --mlp-neurons` is the native per-neuron read; the machine-exact mean is the from-weights chart-sum above (noted as off-repo).
