# Tools

The instruments of the method, and the one rule that decides what counts as a read.

Every tool below produces an *exact* quantity — a signed contribution, a from-weights re-derivation, a closed-form measure — by recomputing from the model's weights. None of them estimates an effect by perturbing a live forward pass.

## The line

A **read** is a quantity recomputed from the weights. Anything that **mutates a live forward pass with a hook** — zero or mean ablation, activation patching, resampling, clamping — is an *intervention*, not a read. The two are not interchangeable: an intervention estimates an effect by damaging the computation and watching the output change; a read computes the effect exactly from the structure that produces it.

There is one carve-out, and it is precise. Re-deriving the *whole* forward pass from the weights with one component's write set to zero is a read — it is exact, deterministic, and captures downstream effects, with no hook and no off-distribution artifact. It runs as a paired check alongside the fan, with a same-size control, never as the primary way to find structure — because the signed fan already gives necessity and specificity directly. So the test has two parts: recompute-from-weights, not hook-the-live-forward; and removal is never the *primary* locate, even when it's done from the weights.

## The native reads

- **The signed fan** — each component's exact, signed contribution to an output logit through the final LayerNorm; the contributions sum to the logit by construction. This is **direct logit attribution** (`docs/PRIOR_ART.md`), used as the locate primitive: writers and suppressors separated by sign, the minimal completing set read off by cumulation.
- **From-weights re-derivation** — the entire forward pass recomputed from the raw weights to machine precision, so nothing the model reports at runtime is trusted. The deterministic removal above is a special case.
- **The per-neuron decomposition** — an MLP's contribution split exactly across its neurons, residual → 0, with no learned dictionary.
- **The from-weights measures** — for small piecewise-linear models, accuracy and per-neuron statistics as exact sums over the chart geometry (solid angles, chart-sums), with no Monte Carlo.
- **The edit calculus** — derive an edit in closed form, solve its value, predict the exact outcome before applying it, then verify prediction against result. No search.

## Their tool → our tool

This concerns the perturbation-based and learned-basis tools — not direct logit attribution, which is itself a read in the sense above (computed from the weights, signed, exact) and is the prior art the signed fan builds on (`docs/PRIOR_ART.md`).

| The field reaches for… | Why it isn't a read | The native read |
|---|---|---|
| ablation / patching to *locate* | a removal proxy — a selector reads "redundant," a co-carried writer reads "not the carrier" | the signed fan |
| zero / mean ablation | off-distribution surgery; the mean still carries the signal it was meant to remove | the deterministic from-weights re-derivation |
| SAE / dictionary learning | a learned, lossy basis, inconsistent from one run to the next | the exact per-neuron decomposition |
| unsigned saliency / attribution-magnitude maps | can't tell a writer from a suppressor | the *signed* fan (signed DLA) |
| linear-probe decode accuracy as a ceiling | measures a linear readout, not what the nonlinear computation does | the output fan |
| optimize an edit until the behavior flips | changes the output without understanding it | the edit calculus — derive, don't search |

The field's interventions are how you read a system you *can't* read exactly. Once you can, they are deprecated outright — not a read, and not an acceptable confirm. A removal check, when you want one, is the from-weights re-derivation above (exact, deterministic, no hook); a live forward mutated by ablation, patching, or resampling is never the answer, even as confirmation. The fan already closes — there is nothing left for an intervention to add.
