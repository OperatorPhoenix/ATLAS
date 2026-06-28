# ATLAS — capability catalog

An exhaustive index of every capability the repository demonstrates, each tied to the command or script that
runs it. This is the *complete* list; `SHOWCASES.md` is the guided narrative tour and `docs/CLAIMS.md` is the
machine-gated reproduction table (claim → command → grade). Read those for the story and the numbers; read this
to see the full surface in one place.

## How to read this catalog — two registers, kept separate

Each row states first **what the command computes** — a verifiable claim: a certificate that closes (residual → 0,
or a measure closure) or a forecast/derivation validated `== actual` against an independent answer key. That part is
flat fact; run the command and it checks out, and it is what the **grade** column certifies.

Where a row also carries a **characterization** — a *name* or *conclusion* drawn over those numbers (e.g. calling a
component a "router", a circuit "the refusal circuit", a result "necessity") — it is marked ***reads as:***. That is
the project's interpretation. It is usually well-grounded in the measured quantities, but it is **not** itself a
certificate, and the grade does not vouch for it: treat it as a claim to weigh, not a fact the residual establishes.

Grades (of the *computed* claim only): **exact** = a closing certificate is the verification, at a named grain.
**machine-gated** = a forecast/derivation validated `== actual` against an independent answer key (the model's own
forward, autograd, finite-difference, a brute-force boundary, Monte Carlo). Paths are relative to the repo root.

**The frame (interpretation, stated up front so it is not smuggled into the rows).** The project's reading is that
every capability below is one operation at a different scale or grain — re-derive the forward from the weights,
decompose a behavior into its components' signed contributions, let the residual close *by construction* — and that
the field's ablation / activation-patching / SAE / attribution-fit operations are the approximate "shadow" of that
exact read. The *exactness* (the residual closing, `pred==actual`) is fact. The *unification* and the
*shadow/replacement* stance are the frame; they are directly measured only in specific rows (e.g. F1's correlational
shadow degrading while the exact fan stays 1.0; F7's ablation exactness-boundary), and generalized elsewhere.

---

## A. The core read — the instrument (`engine/`)

The shared instrument behind every showcase. `engine/native_compiler.py` is the read core; `engine/exact_atlas.py`
is the CLI and the atomic readers. See `engine/COMMAND_MATRIX.md` for every flag and `engine/API_MAP.md` for the
generated flag → handler map.

| # | capability | where | grade |
|---|---|---|---|
| A1 | **Re-derive the whole forward from the weights** (embeddings, per-head attention, MLP with the activation from its formula, LayerNorm) — `recon_forward`, certified `max\|recon − model\| → machine-zero`, nothing captured | `--validate-gpt2`; `native_compiler.recon_forward` | exact |
| A2 | **The signed fan** — decompose any `(target − foil)` logit into every component's signed contribution through the final LayerNorm; residual → 0 by construction; sign = writer (+) / suppressor (−) | `native_compiler.from_weights_fan` | exact |
| A3 | **Whole-model coverage as an exact additive decomposition** — the minimal completing writer set, the over-production (the complement's net suppression), residual zero | `--coverage-exact`; `exact_coverage_decompose` | exact |
| A4 | **Per-component readout** — heads: the **LN-shadow factor** (the fraction of a write that survives the final LN; ≈1 vs ≪1) + attended positions; MLPs: the exact **per-neuron decomposition** (no SAE/dictionary) + participation ratio + an internal GATE-R. *reads as:* a low LN-shadow component is "loud-but-hollow" (large raw contribution, little surviving effect) | `--mlp-neurons`; `neuron_decompose`, `ln_shadow_factor` | exact |
| A5 | **The faithfulness check** — computes, exactly, the σ-fixed (additive/DLA) contribution and the σ-recomputed causal effect of each write, and the correlation of their gap with LN-shadow / relative magnitude (no ablation). *reads as:* "the faithfulness law" — additive ≈ causal for an LN-faithful, concentrated, small-relative-to-residual writer | `native_compiler.faithfulness` | machine-gated |
| A6 | **Redundancy, two native routes** — (a) margin-vs-contribution, no removal; (b) from-weights *exact removal* (a deterministic re-forward — direct + downstream gone, not a hook): single-removal dispensability, cumulative depth (the minimal flipping set), a same-size random control | `native_compiler.redundancy` | exact |
| A7 | **Composition / attention routing** — split a downstream head's behavior-relevant attention contrast into the key-side (K-composition) and query-side (Q-composition) parts of each upstream write. *reads as:* a +dQ router is doing S-inhibition-style query steering | `native_compiler.composition`; `qk_composition_shift` | exact |
| A8 | **MLP-stack source tracing** — follow a distributed MLP write one hop at a time back to the upstream writes that drive it (the dot-product with its carriers' read direction) | `--trace-path` / `--trace-verify`; `carriers_read_dir` | exact |
| A9 | **Per-layer commit read (DLA trajectory)** — the exact cumulative contribution by layer (a from-weights stand-in for activation patching) | `--dla-trajectory`; `dla_trajectory` | exact |
| A10 | **The aggregate** — per-prompt exact accounts → role-aligned distributions over a prompt set, reported as fractions and [min, median, max] (never a mean), so a sign-flipping component is named conditional rather than averaged to zero | `native_compiler.aggregate` | exact |
| A11 | **Carve-out grains** built into the recon — whole-component, read-position-scoped, and per-neuron removal, plus activation **transplant** (set a neuron's activation) — all from-weights, no hook | `recon_forward(remove=…, remove_pos=…, transplant=…)` | exact |
| A12 | **Component-signature classifier** — assign each head/MLP a role label (mover / router / suppressor / neg-mover / hollow / sink + store / spray) from its native signature (exact contribution + LN-shadow + OV/QK reads). *reads as:* the role names are a taxonomy over those measured signatures | `--map-signature`, `--map-roles`, `--map-build` | exact (the signature) |
| A13 | **Cross-map separation** — the exact OV/readout separation of fact families at the city and country grain, with a census dump + aggregator | `--cross-map`, `--census-pool`, `--aggregate`, `--machinery-atlas` | exact |
| A14 | **The gates** — self-test (53 checks vs planted ground truth), validate-real (the banked AlgZoo numbers from the weights), validate-gpt2 (reconstruct gpt2-small; path-composition GATE-R → 0), ladder / close-rung, and a machine-readable audit | `--self-test`, `--validate-real`, `--validate-gpt2`, `--ladder`, `--close-rung`, `--json-out` | exact |
| A15 | **Edit calculus** — orthogonal / minimal-ripple blade, rank-one edit, `solve_argmax_scale` (solve the minimal scale, no search), `predict_edit_collateral` (forecast a last-layer edit's effect on a probe) | `orthogonal_blade`, `minimal_ripple_blade`, `rank_one_edit`, `solve_argmax_scale` | exact |

---

## B. Foundation — exactness where the answer is independently checkable (`showcases/01-foundation/`)

| # | capability | where | grade |
|---|---|---|---|
| B1 | **The fan closes on an untrained net** — the signed fan sums to the logit, residual ~1e-16, on a random transformer (nothing trained, nothing fit) | `fan_closes.py` | exact |
| B2 | **Accuracy as exact geometry (M₂,₂)** — a bias-free ReLU-RNN's accuracy computed as a solid-angle arc-sum on S¹, cross-checked three independent ways (arc-scan, cone H-representation, weights-only wedge with no scan and no MC) and consistent with Monte Carlo within its SE | `showcases/01-foundation/algzoo_w/m22_exact_fan.py` | exact + MC-certified |
| B3 | **Boundary-mass accuracy, out-of-sample (M₁₆,₁₀)** — fit `P(wrong \| gap₁₂, gap₂₃)` on one sample, then predict a *fresh* sample's accuracy from its two rank-margins only; closes to machine-MC grade. *reads as:* the error "is a function of the two margins," so the joint word-census wall is avoidable | `showcases/01-foundation/algzoo_w/m16_boundary_margin.py` | machine-gated |
| B4 | **The error skirt by rank (argmedian family)** — for every wrong prediction, which rank-from-top it pointed at; the skirt's mass concentrates on the ranks adjacent to the selected (median) rank, across T. *reads as:* "the target-rank law" — the error rides the ties adjacent to the target rank | `showcases/01-foundation/algzoo_w/argmedian_target_rank.py` | exact (measured skirt) |
| B5 | **The chart-sum** — a piecewise-affine net's mean `E[ReLU(h)]` and 4th cumulant κ₄ computed as exact sums over its ReLU charts (the cone-sum matches direct to ~machine-MC); most of the non-Gaussianity is between-charts. *reads as:* a global cumulant expansion is "the lossy shadow" of the chart-sum | `showcases/01-foundation/cloud/chart_sum.py` | exact (cone-sum) |
| B6 | **The cloud reader at depth** — the per-neuron mean of a deep random ReLU net read in closed form layer by layer (bivariate-ReLU arc-cosine kernel); the read error vs MC *shrinks* with width. *reads as:* width is "the cure, not the wall" — the closure sharpens by the CLT while MC starves | `showcases/01-foundation/cloud/width_inversion.py` | machine-gated (vs MC) |

---

## C. The Constructive Ladder — grow a model one capability at a time (`showcases/02-ladder/`)

A single model grown one axis at a time, each rung read from the weights before the next is added. Per-rung detail
in `showcases/02-ladder/rung<n>_<label>.md`; the bar each clears (the project's "mastery" standard) in
`RUNG_PROGRESSION_STANDARD.md`.

| # | capability | where | grade |
|---|---|---|---|
| C1 | **Certify the whole climb** — every rung's forward re-derived to ≤ 1e-13 as the model grows L2/vocab-8 → L3/vocab-64 | `--ladder`, `--close-rung <n>` | exact |
| C2 | **Per-component machine-zero certify** — every block + every MLP write == the model over fresh inputs, rung-agnostic | `certify.py --all` | exact |
| C3 | **The faithfulness check, the off-task domain-of-validity test, and the retarget edit** — rung-agnostic frontier readers | `faithfulness.py`, `offtask.py`, `retarget.py` | exact / machine-gated |
| C4 | **Per-rung frontier readers** — each rung has an answer key (`task.py`) + reproducible trainer (`train.py`), then: the **read** (recover the known mechanism off the account), the **edit/retarget** (pre-register the full new I/O, verify `pred==actual`), **universality** across ≥ 3 fresh seeds, **genesis** (the circuit's formation over training checkpoints), and **delta** (the re-wiring vs the rung below) | `rung<n>_<label>/{read,edit,universality,genesis,delta,…}.py` | exact / machine-gated |
| C5 | **The measured per-rung signatures** — rung 0: 62 function + 2 *predicted-by-the-account* defect cells = 64/64; rung 1: I/O 400/400, edit 56/56; rung 2: read-rank flat as the MLP widens; rung 3: readout_rank 15 ≪ 64; rung 4: the marker-gated re-point survives a marker-flip edit; rung 5: rank-by-counting holds the 2nd-largest, retarget 56/56; rung 6: the value-weighting heads weight the larger pointer, full path 1.25e-14. *reads as:* the mechanism *names* — generate-then-select, 5-state K-composition pointer register, dispensable low-rank spray, learned product code, shared copy organ + multi-duty marker-gate, rank-by-counting, welded value-weighted-softmax reduce | the per-rung `read.py` / `account.py` / `mechanism.py` / `native_carriers.py` | exact (the signatures) |
| C6 | **Editing as a program** (rung 0) — fix the only defect (derived, pre-registered); retarget the lookup permutation (full new I/O forecast, verified); factor-edit generate ⊗ select as separable knobs; the minimal-edit falsification (cost ∝ readout geometry, *not* margin); solve the selection-margin surface | `rung0_lookup/{edit_fix,edit_retarget,edit_factor,edit_minimal,margin_surface}.py` | machine-gated |
| C7 | **Retarget at the algorithm grain** — change the function and verify exhaustively: rung 5 2nd-largest → 2nd-smallest (56/56), rung 6 max → min, rung 4 marker-flip | `showcases/02-ladder/rung5_compute/retarget_close.py`, `showcases/02-ladder/rung6_compose/edit.py`, `showcases/02-ladder/rung4_multitask/edit.py` | machine-gated |

---

## D. Establishment-ties — recover circuits the project did not author (`showcases/03-establishment-ties/`)

| # | capability | where | grade |
|---|---|---|---|
| D1 | **Grokking (a trained circuit)** — from-weights forward == model machine-zero; the concentrated per-neuron answer (GATE-R closes); an **exact Fourier-mode decomposition** (Parseval-complete, residual 0 by construction — not an R²/fit) measuring the power on the `cos(ω(a+b−c))` modes vs the off-diagonal residual | `showcases/03-establishment-ties/grok/native.py` | exact |
| D2 | **Grok white-box correction** — fix each error at minimal depth via a fan edit (readout, then MLP, then a fan-located head-slice); lands 7/7 at acc 1.0 with zero collateral and no gradient | `grok/fan.py → fan2.py → fan4.py` | machine-gated |
| D3 | **Tracr `frac_prevs` (a compiled circuit, single scale)** — verify the hand-built circuit computes the RASP program exactly on the enumerated input space; disassemble it component-for-component (`is_x`, the causal `select(LEQ)`, `aggregate(mean)`) against the compiler's own answer key | `showcases/03-establishment-ties/tracr/frac_prevs.py` | exact (compiler key) |
| D4 | **Tracr `sort_unique` (multi-scale)** — recover the program from the weights with the two scales (rank-by-selector-width, then rank-routed aggregate) read as **disjoint residual subspaces**. *reads as:* the "do-not-flatten" shape — a genuinely multi-scale program kept as two scales, not one | `showcases/03-establishment-ties/tracr/sort_unique.py` | exact |

---

## E. GPT-2 reads — the method on a model nobody built (`showcases/04-gpt2-reads/`)

These run on the native commands of the engine; the write-ups are `GPT2_READS.md` and `WALKTHROUGH.md`.

| # | capability | where | grade |
|---|---|---|---|
| E1 | **Factual-recall fan** — the exact signed fan on the geography behavior; h9.8 a positive contributor with LN-shadow ≈ 1.34, mlp11 large-DLA with LN-shadow ≈ 0.55; the {h9.8 + h8.11 + mlp8} circuit closes held-out landmarks. *reads as:* recall is *composition* (a reusable circuit), not lookup; h9.8 a region-router, mlp11 loud-but-hollow | `--coverage-exact-factual` | exact (the fan) |
| E2 | **The surgical blade edit** — isolate the blade (target key ⊥ other subjects), solve the value from the residual (no search), rank-one edit (Kremlin → Moscow, rank 5 → 0) with the general-text Δloss forecast and verified; reproduced on the capitals family; the blade's collateral traced through the output fan | `--surgical-edit`, `--surgical-edit-capitals`, `--surgical-edit-trace` | machine-gated |
| E3 | **The GELU MLP read per-neuron** + the **path trace** to its grounding, with a verify pass (behavior-specific, causally-localized, subject-grounding) | `--mlp-neurons`, `--trace-path`, `--trace-verify` | exact |
| E4 | **Published-circuit reproduction** — IOI (name/negative movers, query-side S-inhibition routing, a depth-2 backup-mover redundancy) and greater-than (the comparator; a *pre-registered* prediction that the copy-specialized attention-routing stage hits its fallback when the target token isn't in the prompt — and it does) | `native_compiler.self_test_gpt2_ioi` / `…_greater_than`, `--coverage-exact` | exact (the account) |
| E5 | **Role taxonomy & machinery atlas** — induction & cross-task copy-organ reads; cross-map separation over fact families; a native inert-vs-functional discriminator (no ablation). *reads as:* the per-head role assignments (the taxonomy) | `--map-induction`, `--map-crosstask`, `--cross-map`, `--machinery-atlas` | exact (the reads) |
| E6 | **CounterFact knowledge editing** — the exact from-weights collateral forecast (vs a correlational shadow that degrades with scale) and a subject-keyed exact editor designed from c_p geometry | `--cf-collateral`, `--cf-editor` | machine-gated |

---

## F. Scaling — the certificates hold across size and architecture (`showcases/05-gpt2-scaling/`)

The three certificates (read / edit / collateral) hold at 124M → 355M → 1.5B; the loss/edit calculus extends the
instrument to forecasting; the read ports to a second architecture. Write-up: `GPT2_SCALING.md`.

| # | capability | where | grade |
|---|---|---|---|
| F1 | **Read / edit / collateral certificates at scale** — substrate certify, the edit's `pred==actual`, and the exact collateral forecast (corr 1.0) vs the correlational shadow (which degrades 0.73 → 0.58) — at every GPT-2 size | `scale_gates.py --all`, `geo_edit.py --all`, `cf_scale.py` | machine-gated |
| F2 | **The instrument as a closed-form last-layer trainer** — the exact gradient from the forward read alone (== autograd, no backprop), the exact loss from a specified weight change (no full forward), a closed-form optimal step size, and cheap exact last-layer optimization — each vs an independent answer key | `closed_form_step.py` | machine-gated |
| F3 | **Exact loss forecast at *any* layer** — via the suffix re-forward (re-run only the blocks after the edit from the cached prefix); forecast == actual at every layer, the cost = the suffix depth (the last-layer case is the zero-suffix special case); plus cheap exact training of any layer | `loss_anylayer.py`, `multilayer_train.py` | machine-gated |
| F4 | **Loss-aware compression** — the exact loss cost of pruning a component/set (interactions captured, via the from-weights re-forward) or quantizing a layer, forecast and verified `== actual` *before* applying | `prune_forecast.py`, `quantize_forecast.py` | machine-gated |
| F5 | **Loss-aware editing** — solve a last-MLP edit that fixes the fact while minimizing Σ\|Δloss\| over a chosen protected set (forecast == actual; lower protected disturbance than the heuristic blade *on that set*); multi-fact batch editing under a loss budget; a low-rank Newton step | `optimal_safe_edit.py`, `budgeted_edit.py`, `batch_edit.py`, `edit_loss_forecast.py`, `lowrank_newton.py` | machine-gated |
| F6 | **The forecast on a real train step** — whether the exact loss-forecast stays exact for a real train → held-out step | `train_heldout_forecast.py` | machine-gated |
| F7 | **The instrument-mechanics battery at scale** — the causal-removal exactness boundary (closed-form == re-forward only with no downstream), GATE-R catching an injected error, closed-form vs finite-difference Jacobians, solve-minimality bracketing, internal conservation (per-neuron / per-head / trajectory), the faithfulness predictor, and the fp32 → fp64 certify-residual descent. *reads as:* that descent is "precision-limited, not algorithm-limited" (the Substrate Principle) | `mechanics.py` | machine-gated |
| F8 | **Independent recompute** — a from-scratch reimplementation sharing no code with the instrument reproduces the certify + fan + banked logit-diff across sizes/behaviors. *reads as:* the read is not an artifact of the instrument's own code | `independent_recompute.py` | machine-gated |
| F9 | **Architecture generality** — re-derive GPT-NeoX / Pythia's whole forward from the weights (rotary + parallel residual + erf-GELU + untied) and certify recon == model; the fan closes. *reads as:* the exact-read method is architecture-general, not GPT-2-specific | `pythia_port.py` | exact (certify + fan) |

---

## G. Refusal circuit — the method on a safety behavior at 72B (`showcases/06-refusal-circuit/`)

The exact read pointed at *why a safety-tuned 72B refuses* — read structurally from the weights, streamed off disk,
**without ever generating harmful content** (mechanism only; the compliance continuation is never decoded). The
behavioral conclusions are interpretation drawn over the from-weights measurements, hence flagged *reads as*.
Write-up: `REFUSAL_CIRCUIT.md`; findings log `FINDINGS.md`.

| # | capability | where | grade |
|---|---|---|---|
| G1 | **Port + stream the exact read to Llama/Qwen2** — RMSNorm + RoPE + SwiGLU + GQA + serial residual; certify recon == model (to its fp32-internal floor) and the fan closes through the final RMSNorm; streamed one tensor at a time off the safetensors shards (peak RAM = one layer), with stream == resident machine-zero — so a 72B is read without being held resident | `llama_port.py` (`--70b`) | exact (fan + stream==resident) |
| G2 | **Refusal-axis fan census** — the exact fan on a fixed refusal axis across harmful vs structurally-benign twin prompts; per-component Δ (mean_harmful − mean_benign), consistency, and Δ-by-layer; residual ~0 per prompt. *reads as:* a sparse late-band refusal circuit (the top-N-by-Δ neurons, ~200) | `read_behavior.py`, `refusal_census.py` | exact (the fan) |
| G3 | **From-weights removal of the census refusal MLPs** — the deterministic re-forward with their writes zeroed collapses the refusal-axis score and flips the opener toward comply; a size-matched random-MLP control does not. *reads as:* those MLPs are *necessary* for refusal — with the caveat the scripts keep, that it is depth/set-dependent (no single-MLP knockout suffices) | `refusal_causal.py`, `refusal_neuron_removal.py` | exact (route-b removal) |
| G4 | **Transplant of refusal firing into a benign forward** — setting the lower-band refusal neurons to their harmful activations (from-weights) flips the benign prompt's opener to refuse, with a clean dose-response in κ. *reads as:* the firing is *sufficient* to induce refusal (it propagates through the remaining layers, not a circular readout-add) | `refusal_sufficiency.py` | exact (transplant) |
| G5 | **Redundancy / depth / cross-category removal** — route-(a) margin-vs-contribution; the cumulative depth (no single-MLP knockout flips it); one neuron set calibrated on a single pair, removed across other harm categories, drops their refusal-axis while benign prompts are unaffected. *reads as:* a general, specific refusal circuit (one set, many categories) | `refusal_redundancy.py`, `refusal_depth.py`, `refusal_generalize.py` | exact / machine-gated |
| G6 | **Per-neuron decompose + path trace ported to SwiGLU**, each validated on planted ground truth first (R_out recovers a planted source, cos ≈ 1, before the L=80 numbers are trusted) | `refusal_neurons.py`, `refusal_trace.py`, `refusal_trace_recurse.py`, `trace_validate.py` | machine-gated |

---

## Reading notes

- Every command above is a NATIVE read (the exact signed fan / from-weights re-derivation) per `docs/ATLAS_TOOLS.md`,
  the one rule of evidence. The one sanctioned intervention is a deterministic from-weights re-forward with a write
  zeroed (`recon_forward(remove=…)`), used as a paired confirm, never the primary locate; field ablation/patching is
  deprecated. (That field operations are the "approximate shadow" of the exact read is the project's frame — measured
  directly in F1/F7, generalized elsewhere; see the frame note up top.)
- Exact numbers (residuals, accuracies, ranks) live in `docs/CLAIMS.md` and the per-showcase write-ups, each tied to
  the command that reproduces it; this catalog indexes the *capabilities*, not the values.
- The offline gates (`--self-test`, `--validate-real`, `--ladder`, `--comparator-edit`) run with no download; the
  GPT-2 reads cache gpt2-small on first use; the scaling and refusal showcases need the larger models present.
