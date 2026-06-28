# The method-validity foundation

The exact read is only worth trusting on GPT-2 — where there is no answer key — if it is provably exact where there *is* one. That is what the small networks are for. They are the same architecture as the target (a tiny GPT-2 config; small ReLU nets), so every native reader applies **unchanged**; they are small enough that the correct output is known by construction; and on them the method's three load-bearing claims close to machine precision. Establish exactness where the answer is checkable, then deploy it unchanged where it isn't.

Every number below reproduces from `python exact_atlas.py --self-test` and `--validate-real` (the AlgZoo checkpoints in `showcases/01-foundation/algzoo_w/`, no download); the machine-readable record is `atlas_audit.json`.

## 1. The fan closes on a known answer — residual → 0 by construction

`--self-test` runs every native primitive against **planted ground truth** — networks built so the answer is known exactly — and the signed fan reproduces it: **53 checks pass**, each with the reconstruction residual closing to zero (GATE-R ≤ 1e-10). The fan is an identity, not a fit. A worked instance: a behavior's signed component contributions sum to its logit with residual `0e+00` by construction; the per-neuron MLP decomposition closes the same way, with no learned dictionary.

## 2. The accuracy is computed, not sampled

`--validate-real` reconstructs each trained AlgZoo network from its weights and recovers its **measured** accuracy to machine precision — the from-weights read equals the empirical number, not approximately:

- **M_4,3** — exact-fan accuracy **0.9845503814**, matching the banked value to **|Δ| 4.4e-13**.
- **The chart (cone) substrate** — accuracy is an exact sum over the network's linear regions (the chart geometry), so it needs no Monte Carlo: the regions' solid angles close to the full sphere, **|Σ − 4π| = 1.6e-14**.
- **median nets** — the chart-sum MSE equals the directly-computed MSE to **|Δ| 6.4e-21** (machine zero).

The accuracy is not estimated by sampling inputs; it is integrated exactly over the geometry the weights define.

## 3. A standing public challenge, met

**M_16,10** is a 432-parameter ReLU network published as an "uninterpreted" interpretability-challenge model — the one the challenge marked only *partially* understood, with a standing ask: mechanistically estimate its accuracy to match Monte Carlo. Read from the weights it is a running-2nd-argmax by elimination, and its accuracy is an exact sum over the **rank-tie boundaries** — the model only errs where two consecutive ranked inputs are too close to separate. The certificate closes:

- rank-tie certificate accuracy **0.953019 == MC 0.953019**; the all-ties-open residual is **0e+00**, and the error depletes ~21× per rank over all 9 ties — the partition is exhaustive, so the rank-tie hierarchy *is* the complete error structure.
- The same law — accuracy = 1 − Σ boundary-mass at the ties adjacent to the *target rank* — holds across the family (`2nd_argmax_16_{4,5}` reproduce to ~1e-5) and transfers to **argmedian** (the target-rank adjacent-share reads **1.0000**, off-adjacent **0e+00**): one elimination machine, the error sliding to wherever the selected rank sits.

The challenge's feature-level reading could not turn its account into the estimate; the exact read does.

## 4. Why this is the foundation

Nothing in the method changes between these networks and GPT-2 — the same signed fan, the same from-weights recompute, the same residual-→-0 certificate. The exactness is established here, where the output is independently checkable, and carried unchanged to the models where it is not. The GPT-2 deployments build directly on it: see `showcases/04-gpt2-reads/GPT2_READS.md` (the real-model reads) and the scale certificates (`showcases/05-gpt2-scaling/`).

Run it: `python exact_atlas.py --self-test` · `--validate-real`. The full claim-by-claim table is in `docs/CLAIMS.md`; the reproduction harness in `docs/REPRODUCIBILITY.md`; the full method and model catalogue in `theory/THE_EXACT_READ.md`.
