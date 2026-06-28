# Method

## Summary

**What it is:** How the exact read works, in one page. The full treatment is in `theory/THE_EXACT_READ.md`.

**The core idea:** A ReLU network is piecewise-linear: input space is carved into regions — charts — and inside each one the whole network collapses to a single linear map. Read the model one chart at a time and a function that is intractable globally is, locally, exactly linear and trivially readable. Smooth activations like GELU are the same object with more pieces, still exactly integrable — more arithmetic, not a different kind of thing.

**Why it's exact:** Every component — each attention head, each MLP — writes additively into the residual stream, and the output is a linear readout of that stream. So each component has an exact, signed contribution to a given logit, and those contributions sum to the logit by construction. That signed decomposition is the fan: a positive contributor is a writer, a negative one a suppressor.

**How completeness is proven:** Because the fan is an identity and not a fit, the leftover after summing the named contributions is zero — not small, zero. That closing is the verification. A non-zero residual is never a dead end; it is a component you have not named yet.

**What "understanding" means here:** The bar is manipulation, not description. An account is closed only when you can derive an edit from it in closed form, predict the exact post-edit behavior before touching a weight, apply it, and see prediction match outcome — with no search.

**One caveat:** "Exact" always names a grain. A read can be exact at the component grain — which heads and MLPs carry a behavior — while a finer grain (which neurons, which attention pattern) is still owed. Closing the coarse grain does not discharge the fine one; what remains is named as the next read, not left as unexplained.

## Read at the chart grain

A ReLU network is piecewise-affine: input space is carved into regions — *charts* (linear regions) — and inside each one the entire network collapses to a single affine map. The global nonlinearity is not approximated away; it is relocated to the boundaries between charts, where it belongs. Read the model per chart and a function that is intractable read globally is, locally, exactly linear and trivially readable — the grain at which the computation, and its causal structure, actually lives.

Smooth activations like GELU don't break this. They are the same object with more pieces — curved, but still exactly integrable. More complex arithmetic, not a different kind of thing.

## The signed fan

Every component — each attention head, each MLP — writes additively into a shared residual stream, and the output is a linear readout of that stream through the final LayerNorm. So each component's write has an exact, *signed* contribution to a given output logit, and those contributions **sum to the logit by construction**. This signed decomposition is the *fan*. Read toward an output logit, it is direct logit attribution — the residual-stream decomposition (Elhage et al., 2021) through the final LayerNorm; `docs/PRIOR_ART.md` situates it in the existing work, names what this project adds, and notes where "fan" denotes objects (the verdict geometry) that are not attribution.

The sign is the point. A positive contributor is a **writer** — it pushes the answer up; a negative one is a **suppressor** — it pushes it down. Locating structure means reading the fan: the minimal set of writers whose contributions reach the total gives necessity, each signed contribution gives specificity, and nothing has to be removed to find what does the work.

## Residual → 0 is the verification

Because the fan is an identity, not a fit, the leftover after summing the named contributions is zero — not small, zero. That closing *is* the verification: completeness is a certificate, not a search. A non-zero residual is never a terminal gap; it is a missing component, to be named and accounted.

## "Exact" names a grain

Exactness is always at a grain, and the discipline is naming which one. A decomposition can be exact at the component grain — which heads and MLPs carry a behavior — while a finer grain is still owed: which neurons read and write what, which attention pattern routes the signal. Closing the coarse grain does not discharge the fine one. What remains is named as the next read, not left as "unexplained."

## Understanding is manipulation

The bar is not description but control. An account is closed only when you can derive an edit from it in closed form, predict the exact post-edit behavior *before* touching a weight, apply it, and see prediction match outcome — with no search. If you cannot forecast what an intervention will do, you have a story about the mechanism, not a model of it.

The full treatment — the chart-sum, the certificate law and its closed-form-from-weights wedge, the model catalogue, and the reading disciplines — is in `theory/THE_EXACT_READ.md`.
