# The exact read — the method in full

A trained network is a deterministic function of its weights, so its behavior can be read *exactly* from them rather than estimated. This is the full method behind the one-page `docs/METHOD.md`. Where standard interpretability approximates — ablating, patching, probing, fitting dictionaries — this computes; the limit is cost, not possibility, and the procedure does not change with scale.

The relationship to existing work is set out in `../docs/PRIOR_ART.md`: the per-component readout decomposition (§3, on real models) is direct logit attribution; the geometric frame below (§1) is the piecewise-linear / verification lineage situated in §1.2.

---

## 1. The frame: the atlas

### 1.1 The objects

A ReLU network is piecewise-affine. Input space partitions into **charts** — linear regions on which every unit's on/off pattern is fixed, so the entire network collapses to one affine map (one matrix, one offset). For a bias-free network the map is positively homogeneous (`f(λx) = λf(x)`), so each chart is a **cone** from the origin: its behavior is a property of *direction*, not scale, and on the sphere `S^{n-1}` a cone is a spherical region. The complete arrangement of cones with their incidence structure — which meet along which faces — is the **fan**. The fan, plus each chart's affine data and the transitions between charts, is the **atlas**: a complete, finite, exact description of everything the network can compute. Charts are its equivalence classes; the output on any input is the affine section of whichever chart the input lands in. Smooth activations (GELU) are the same object with curved boundaries — more arithmetic, not a different kind of thing.

### 1.2 What this frame is not

The linear-regions literature studies the *arrangement* — how many regions, how they scale. This takes the arrangement as given and computes behavioral quantities *on* it: exact accuracies, complete error anatomies, the fingerprint of a specific checkpoint. The nearer neighbor is formal verification (Reluplex/Marabou, polyhedral reachability), which shares the enumeration machinery; the difference is what is done on the decomposition. Verification asks reachability (can a region be reached, a property violated) and is complete *by construction* (trust the exhaustive search). This integrates a measure over the cells and is complete by **closure** — an a-posteriori conservation check: the total enumerated measure must equal the whole sphere. The closure gate is decisive because a buggy enumeration shows up as a mass deficit whether or not the walk was trusted; a missed region changes a measure sum, not a SAT answer that was never asked.

### 1.3 The native syntax

For recurrent models the fan acquires time structure. The per-step activation pattern is a **letter**; the `T`-step sequence is a **word**; the letter-to-letter incidence is the **grammar**. These are the fan's combinatorics under time — measured objects, not metaphors. Their first fact is **grain-relativity**: "how complex is this model" has no scale-free answer. The per-step alphabet closes hard (finite, small); the joint word census never closes (a heavy tail). "Intractable" is frequently an artifact of the wrong grain, and the fan tells you which grain a question lives at.

### 1.4 Accuracy as an exact solid-angle sum

For a bias-free network on a scale-invariant task with isotropic inputs, accuracy is not an estimand. By positive homogeneity only direction matters and the isotropic Gaussian is uniform on the sphere, so accuracy is the spherical measure of the **verdict fan** — the activation fan intersected with the readout-argmax planes and the input-order fan — whose cells read correct: `Σ_cells (solid angle) × (1 if the affine readout is correct)`. It is closed-form on S¹ (arcs) and S² (Gauss–Bonnet angle excess) at `T ≤ 3`, and certified-numeric above.

On the smallest hand-checkable checkpoint `M_2,2` (`T = 2`) the verdict fan is **10 arcs on S¹**, and the accuracy is exact in closed form: **0.9999225685**, an error of **1 in 12,915** — the published "≈1 in 13,000" rendered as a closed-form number. The entire error is two arcs hugging the `x₀ = x₁` diagonal, both one-sided and same-signed, and two independent exact methods (an S¹ scan and the cone H-representation) agree to **7.4e-14** (reproduce: `../showcases/01-foundation/algzoo_w/m22_exact_fan.py`).

On the trained checkpoint `M_4,3` (`T = 3`) the verdict fan enumerates to **200 cells** whose measures close to the full sphere within **|Σ − 4π| = 1.6e-14**, and the exact accuracy is **0.984550381359** — recomputed from the weights to **|Δ| = 4.4e-13** against the independently-measured value, with the per-cell affine reconstruction matching the real forward pass to `1e-10` on every cell. The explanation *is* the fan: 200 cells with exact per-cell logit matrices, the residual behavioral surprise zero.

### 1.5 The chart-sum — the structure underneath

The accuracy read rests on a general fact about how a piecewise-affine network's statistics decompose:

> **The chart-sum.** A per-neuron expectation is an exact sum over charts: `E[ReLU(h)] = Σ_charts (chart occupancy) × (exact within-chart Gaussian-orthant integral)`, with no cumulant approximation.

The reading ladder that establishes it, against a Monte-Carlo floor: the unconditional global-Gaussian read is poor (error ≈0.10); adding the chart syntax (a per-chart Gaussian) improves it about tenfold (≈0.010) — **the non-Gaussianity is *between* charts, not within**; adding within-chart skew gains another fivefold (≈0.002); the exact within-chart integral closes to the floor. A global cumulant expansion is the *lossy shadow* of this — it crawls on the chart mixture (≈ten terms, the "κ₄ wall") and converges in one term per chart, where within a chart the law is near-Gaussian. The cumulant method was never wrong; it was applied at the wrong scale.

The randomness isolates cleanly: `E[ReLU(h)] = ∫ Edgeworth-ReLU(μ, σ, γ₃, …) dP(μ,σ,γ₃)` — a **universal integrand** (a fixed closed-form function of a chart's conditional moments, the same for every chart and neuron) integrated over the neuron's **cloud** (the distribution of those moments). At width the cloud is read off the weight statistics — the on-set power-sums (`S₁ = Σ_on w`, `S₂ = Σ_on w²`) at leading order, the full second-moment closure through the arc-cosine kernel — and the read *sharpens* with width: the deep cloud-read of the mean activation falls from ≈0.10 error at width 4 to ≈0.005 at width 256, an inversion of the naive expectation that width is the wall. And `κ₄` is an exact **between-cone sum** from chart-conditional raw moments, atom-driven and 83–91% between-chart (the dead cone is a ~46%-mass point mass at the origin; a point mass amid spread is leptokurtic). Every cumulant is such a sum, so the atlas generates the full distribution, not only the mean. (The mean ladder and the κ₄ decomposition reproduce in `../showcases/01-foundation/cloud/chart_sum.py`; the width-inversion in `../showcases/01-foundation/cloud/width_inversion.py`.)

### 1.6 The feasibility frontier

The program's reach is measurable in advance by cheap censuses, by cross-section dimension `n = T − 1`:

| Regime | What closes | Status |
|---|---|---|
| `T ≤ 3` (S¹, S²) | accuracy as a closed-form solid-angle sum | **exact / closed-form** |
| `T = 4` (S³) | accuracy as one 1-D Schläfli integral per cell; enumeration by BFS walk | value-certified, MC-validated |
| `T = 5` (S⁴) | the same one-integral measure class (heavier face lattice) | walk borderline-feasible |
| `T ≥ 6` | — | out of reach: ray enumeration (10⁷–10¹⁴ rays/cell) and an uncoverable measure tail |

The `T ≥ 6` wall is **coverage, not comprehension**: the per-step structure stays compressible — the alphabet closes, the grammar is sparse — but the joint word census smears the behavior across millions of individually-trivial cells.
The governing distinction is the closure gate generalized: exact accounting closes where the measure can be enumerated and the angles computed under budget. The feasibility frontier is **monotone** in `n` (`n ≤ 2` elementary, `n ≥ 3` transcendental), not parity-striped — the even/odd heuristic that briefly suggested `T = 5` was easier than `T = 4` is refuted by the project's own orthant primitive. The certificate law of §3 routes around the `T ≥ 6` wall by integrating the low-dimensional deciding margins instead of the joint census.

---

## 2. Reading the model

Three methods turn the frame into a procedure, applied in order of grain and gated at each step.

### 2.1 Disassembly

Decode a model's discrete branch decisions into named operations by matching them, by mutual information, against ground-truth events about the input. The 1-layer ReLU RNN trained on the AlgZoo "uninterpreted" 2nd-argmax task disassembles into an **online running-2nd-argmax by elimination**: state = (running-max position, running-runner-up position); each step branches on the rank of the new input (new-max / new-runner-up / neither) and **eliminates** every position shown to be neither; the answer is what survives, find-the-max-first then resolve-the-runner-up. The decoder is calibrated to the digit on a hand-checkable 2-input model — recovering its known `sign(x₀ − x₁)` operation and the diagonal error cone — before it is trusted on the unknown one.

### 2.2 Native-syntax reading

Read the recurrent atlas as a language: the per-step **alphabet** (letter set), the **grammar** (letter→letter incidence), the **route** (the realized word). The alphabet closes hard on every model (far below the `2^width` ceiling); the grammar is sparse and tightens with scale (a small fraction of possible transitions used); fresh-crossing is 100% on every model and is therefore *not* the discriminator (for full-rank recurrent nets it is linear-algebraic, necessary terrain). The discriminator is **book vs landscape**: a trained network's letter/word vocabulary *collapses* below a same-architecture random network's (the trained net is a compressible "book"; the random net an incompressible "landscape"). The instrument fires only where capacity exceeds content — a tight, capacity-matched program reads as landscape without being any less a program.

### 2.3 The trajectory read

The recurrent computation is a process; a static snapshot is structurally blind to it. Conditioned on the **realized route prefix**, the surviving-candidate set contracts **monotonically** — multiplicative contraction, no candidate revived once removed (no construction, no re-entry) — and the answer is the survivor. The path read also recovers the order of operations: the locate-the-max signal leads the resolve-the-answer signal at every step. The decisive control is trained-vs-random: the trained net's order signal rises monotonically while a same-architecture random net accumulates then loses it — that contrast *is* the learned program.

### 2.4 The two laws

Three methods, two laws, each guarding a way the instrument lies:

- **Native syntax over the statistical shadow.** A moment-like statistic over a chart mixture walls for the same reason cumulants do — it averages away the between-chart structure that carries the signal. Six aggregate coarse-graining measurements went flat where the fan reads the identical object in closed form. When a measurement walls — flattens, refuses to close, stops improving with effort — suspect the shadow before concluding absence.
- **The realized route prefix over the population mixture.** Elimination is a per-path claim. The population-mixture surviving set is trivially flat — globally every answer is reachable from somewhere, so nothing ever dies — and manufactures a vacuous confirmation. The contraction is real only on the route actually walked.

### 2.5 The reading procedure

Drop to the smallest fully-understood model and characterize the mechanism there; calibrate the decoder to the digit on it; read in the native syntax (Law 1); read on the realized prefix (Law 2); apply the trained-vs-random control; and gate every number — closure, affine reconstruction to `1e-10`, independent-method agreement, Monte Carlo as cross-examiner not witness.

---

## 3. The certificate law

A white-boxed model's entire accuracy is one minus the exhaustive sum of error at the tie-surfaces of its own decisions:

> **accuracy = 1 − Σ over the model's computational-hierarchy scales of (boundary mass at that scale's deciding ties)**

### 3.1 The three terms

A **computational-hierarchy scale** is one level of the disassembled algorithm at which a distinct decision is taken; the count is read off the disassembly, not assumed. The 2nd-argmax family is single-scale (rank selection); `longest_cycle` is two-scale (orbit-selection *and* length-readout). The **deciding tie** of a scale is the surface where its deciding comparison is even, so the decision can flip — for rank selection the consecutive-rank gaps `gap_{k,k+1} = x_(k) − x_(k+1)`; the scale errs at and only near it. The **boundary mass** is the input measure landing close enough to the tie to be wrong: `∫ P(wrong | margin) · density(margin) d(margin)` — a *low-dimensional* integral over the one or two scalar margins of the tie, never the joint input or word census. This is the law's practical payoff: it does not need the joint census that walls the exact-fan read at `T = 10`.

### 3.2 The completeness criterion

The law carries its own falsifiable test:

> A certificate is **complete** iff its scales' deciding ties partition the input exhaustively (no input in an "all-ties-open" bucket carrying error) and the summed boundary mass closes the accuracy; **incomplete** iff a non-empty all-ties-open bucket carries error or the residual fails to close — and an incomplete certificate *names the missing scale* by where the leftover error lands.

It is falsifiable in both directions and was used both ways. On the 10-input model a 2-margin estimate left a small off-margin residual — error with *both* shallow gaps large — which the criterion flagged as an incomplete partition and which then decomposed *to the integer* onto the deeper rank ties (1,847 + 64 + 6 = 1,917). And once the full ladder is enumerated the all-gaps-large bucket is *structurally empty* (ten Gaussian draws cannot keep every consecutive gap above threshold), so every error is captured by some tie: complete, not approximate. A failure to close is therefore a lens statement — it names a scale you have not yet read.

### 3.3 The convergent hierarchy

When the deciding ties form a ladder (consecutive ranks), the per-scale boundary mass **depletes super-geometrically** down it (≈20× per active rank on the 10-input model), so a short prefix certifies the whole: three rank ties reach a sub-1e-5 mechanistic certificate and five exhaust the error to machine zero. The depletion magnitude is a scale-law, not a constant — small-`T` members reach sub-1e-5 in ≤2 ties because the deeper ties are structurally empty. The reproduced rank-tie accuracy on the 10-input model is **0.953019**, matching the measured value, all-ties-open residual **0**.

### 3.4 The two measure routes

The boundary mass is one object; the route depends on the input space.

- **Enumeration — exact (finite/discrete inputs).** Where the input is enumerable (e.g. permutations), the boundary mass is summed by direct enumeration: `|closed − enumerated| = 0.0`, no Monte Carlo, no coverage wall.
- **Order statistics — machine-precision (continuous inputs).** Where the input is continuous (Gaussian scalars), the mass still lives on the one or two scalar margins, so it is measured from the order statistics of the deciding margins. The result is machine-precision, validated out of sample — on M_16,10 a margin model fit on one sample matches Monte Carlo on a fresh sample to **|Δ| 5.0e-6** (reproduce: `../showcases/01-foundation/algzoo_w/m16_boundary_margin.py`).

### 3.5 The boundary mass is closed-form from the weights

The order-statistics route's one impurity — an empirically-measured per-scale mass — closes for the computable dishes. The bias-free homogeneous net partitions `R^T` into cones `{x : D_c x ≥ 0}` (rows from `W_ih, W_hh`) within which `logits(x) = L_c·x`, `L_c = W_out·M_c`. The model errs exactly in the **Gaussian wedge** between two origin hyperplanes:

- its own decision hyperplane `(L_c[p] − L_c[q])·x = 0` — normal a difference of rows of `L_c = W_out·M_c`, **a pure function of the weights**; and
- the true tie-hyperplane `x_p = x_q` — normal a difference of basis vectors, **a property of the task**.

So `boundary-mass(gap_k) = (1/|S^{T−1}|) Σ_charts Σ_(p,q) Ω(wedge ∩ chart cone)`, every facet a chart row, a decision row, or a truth row, every measure an exact solid angle — no Monte Carlo, no fitted `P(wrong|margin)`. On `M_4,3` the error partitions across the two rank ties — **gap₁₂ 7.95e-3 + gap₂₃ 7.50e-3 = `1 − accuracy` exactly** — with sphere closure 1.6e-14. The same wedge computation closes from the weights at `M_2,2` — the 1/12,915 diagonal slivers reproduced exactly (the weights-only mass and the arc census agree to machine zero) — and on synthetic `T = 2` nets the wedge identity matches the brute arc-exact accuracy to **1.1e-16** (reproduce: `../showcases/01-foundation/algzoo_w/m22_exact_fan.py`). The empirical `P(wrong|margin)` is recognized as the wedge's conditional angular profile, which is why the order-statistics estimate matched the closed form. Three falsifiers — affine-exactness, sphere closure, rank-tie exhaustion — held on every dish.

### 3.6 The regression generalization

For scalar regression there is no verdict-flip boundary, but the certificate *structure* crosses intact. Disassemble into the cells of the common refinement of the model's chart boundaries and the true-function kinks, account the error cell-by-cell from the weights, and sum:

> **MSE = Σ_cells ∫_{R_k} ((a_k − g_k)·x)² dμ = Σ_k Δ_kᵀ Σ_k Δ_k**

with `a_k = W_out·M_c` the model's per-cell slope (from the weights), `g_k` the true slope (from the task), and `Σ_k = ∫_{R_k} x xᵀ dμ` the cone's Gaussian second moment — the classification solid angle `∫1 dσ` lifted one tensor order to `∫ u uᵀ dσ`. **Classification boundary mass is the special case** where the integrand collapses to a 0/1 indicator and the second moment collapses to the measure. It recovers a trained median network's MSE to **6.4e-21**. Three edges do *not* cross: there is no convergent super-geometric ladder (per-cell error is unbounded variance, not a depleting probability); the anchor is the model's own MSE floor, not `1 − accuracy`; and `T = 2` is certificate-trivial (no kink), `T = 3` minimal.

---

## 4. The model catalogue

The certificate structure is portable, and the catalogue is where that is established — independently trained models, not built for this method, so the validation is un-confounded.

- **The 2nd-argmax family** (1-layer ReLU RNN). One disassembly + certificate closes every size; the elimination chain lengthens with `n` (one comparison → one step → a nine-step chain) and the rank-tie count is `T − 1`. The error rides `gap₂₃`. Reproduced across the family — `M_16,4` **0.997862** (banked 0.997820), `M_16,5` **0.990178** (banked 0.990130).
- **Argmedian — the target-rank law.** The same machine re-pointed at the median: the error slides to the **median-adjacent ties**, symmetric about the median (the reproduced adjacent-share is 1.0000 with off-adjacent 0). Hence `accuracy = 1 − Σ boundary-mass(ties adjacent to the target rank)` — one elimination machine, the target rank sliding where the error lives. The decisive read is at `T = 7/11`, where the runner-up rank sits far from the median: the runner-up carries only **4.5% / 0.2%** of the error while the median-adjacent pair carries **90.1% / 81.2%** — the error tracks the *target* rank, not rank 2 (reproduce: `../showcases/01-foundation/algzoo_w/argmedian_target_rank.py`).
Argmedian is genuinely harder at large `T` (the median sits far from the easy extremes); the certificate closes regardless of the accuracy *level*, because closure is about *where* the error lives, not how much.
- **The exact transformer — architecture-generality.** Holding the task and chain-type fixed and changing only the architecture (RNN → a 2-head, 2-layer causal hard-attention transformer trained onto the hard manifold), the surviving-candidate set contracts on the same graded curve as the RNN (graded-ness ≈ matched), accuracy matching the RNN's. The elimination chain is architecture-general, not RNN-specific. A single head / single layer cannot express it — running-2nd-argmax must track two positions; two heads and two layers is the minimal form.
- **`longest_cycle` — the multi-scale certificate.** A 2-layer attention transformer doing pointer-hop → orbit-aggregation → length-as-a-residual-direction. Its **single-channel** certificate (all error at the orbit scale) fails (0.975 vs the enumerated 0.950); the **two-channel** certificate — one term per scale — closes exactly, `1 − 3/120 − 3/120 = 0.9500`, `|closed − enumerated| = 0.0`. Flattening the hierarchy cannot recover it; honoring it closes it. The soft blend is load-bearing — hardening every softmax to argmax breaks the model — so the read object is the soft (torch-exact) forward.

---

## 5. The disciplines

The method produced as many nulls as positives, and almost every null was the instrument lying — a wrong representation, a wrong grain, a flattened scale. The rule under all of them: **a null is a statement about the lens, not the object** — every negative names the wrong representation, grain, or flattened scale and converts into the next measurement, never banked as an absence. Each discipline below is a rule paired with the failure it prevents and the case that bought it.

- **Native syntax over the shadow.** Chasing finer summary statistics of a piecewise-affine computation that has an exact closed form in its own coordinates. *Bought by* the κ₄ wall (a day spent on cumulant handles that flattened at width; the charts were the program) and the six coarse-graining nulls.
- **The route prefix over the population.** Manufacturing a vacuous null. *Bought by* the elimination run that read flat at its maximum on the population grain and contracted monotonically the moment it was read per-path.
- **Don't flatten the hierarchy.** A single-channel certificate on a multi-scale model is not a small approximation; it is structurally incomplete, and its near-miss residual is a whole scale. *Bought by* `longest_cycle` (single-channel 0.975, two-channel 0.9500).
- **The blend is the program.** A hardened (argmax) chart can be a different, lower-accuracy function than the trained net. Gate the hardening before reading the chart as the object. *Bought by* `longest_cycle` (hardening broke it) and the exact transformer (the soft anneal capped at 0.31 hard-accuracy until a straight-through finetune put the program on the hard manifold).
- **Smallest scale first.** "High-rank / high-dimensional" is a coordinate complaint, not an answer; drop to the hand-checkable model and re-coordinate. *Bought by* the chart integral that looked high-rank in dominant-unit coordinates and proved exactly 2-D in `(μ,σ)`.
- **The operationalization is part of the claim.** An apparent completeness gap can be an artifact of which components you call "the circuit" and which ablation convention you use; vary both before banking it. *Bought by* the IOI thread, where an apparent incompleteness decomposed entirely into a subset-drop (testing a subset of the published circuit) and a mean-ablation suppressor-strip, with no real residual — the published circuit was complete under the robust convention.
- **Weight mass is not function, and state is not motion.** A training trajectory read by raw weight-movement mistakes the geometry twice: the developmental event is weight-light while late drift is weight-heavy, and the *state* an instrument reads (which structures exist) dissociates from the *motion* that builds it. Split a weight-delta against the calibration Hessian — the loss-resisted (functional) part, the null(H) re-settlement (gauge) part, and the rotation the calibration space cannot see — and read state curves and motion curves as separate objects. *Bought by* the pythia trajectory: the read-objects form in the first ~3% of training and freeze, yet the motion in exactly that window is isotropic at the write-gain grain (the structure arrives through the rotation channel), while the stationary late phase moves 100× more gain-aligned mass — dominantly the optimizer's decay flow sliding down the architecture's LN scale-quotient (function-preserving by construction), with a small loss-resisted residue. A frozen "late training is function-light noise" prediction died on every arm to buy this.

Every positive in this method survived the loop; every retraction in its record was the loop catching its own over-read.

---

## 6. Validation and deployment

The method is gated end to end. `engine/exact_atlas.py --self-test` runs every native primitive against planted ground truth (53 checks). `--validate-real` reproduces the banked results on the trained AlgZoo checkpoints from the weights — the cone substrate and the closed-form wedge, the rank-tie certificate, the regression chart-sum, the target-rank law, the family. `--validate-gpt2` reconstructs real gpt2-small from its weights, the path-composition residual closing to **0** over every component write.

Training time is a read axis. The contract holds on mid-training public checkpoints (pythia-160m: 2.2e-13 at step 16k of 143k), so any banked result can be given a *formation curve* for the cost of a checkpoint download — the first real-model training-trajectory reads bank both the state curve (the regulation corps is nearly-first structure: present at 0.04% of training, saturated by ~3%, stationary for the remaining ~97%) and the motion curve (the functional/gauge/rotation decomposition above), and their dissociation is the "state is not motion" discipline of §5.

The method is deployed across the repository's demonstrations: the method-validity foundation on the AlgZoo family (`../showcases/01-foundation/FOUNDATION.md`), the real-model reads on GPT-2 (`../showcases/04-gpt2-reads/GPT2_READS.md`), and the exact read/edit/collateral certificates holding from 124M to 1.5B parameters (`../showcases/05-gpt2-scaling/`), and — at 72-billion-parameter scale — the exact read pointed at a *safety* behavior: refusal in Qwen2.5-72B, located as a sparse (~200-neuron) circuit and shown **necessary** (a from-weights removal flips refuse→comply), **sufficient** (a from-weights transplant induces refusal on a benign prompt), and **general** across harm categories — characterized, removed, *and* installed entirely from the weights, without ever generating harmful content (`../showcases/06-refusal-circuit/`). It is a precise mechanistic instance of RL safety-tuning as a *modular gate* — removable and installable — rather than a global change to capability: the dam, not the bedrock, shown in both directions, with the validated/suggestive line drawn explicitly and the scope (one model, first-token evidence) named. Its outward discipline is the **establishment-tie**: before deploying the instrument on a mechanism no one has mapped, run it on one the field has already published and show it recovers the known answer — so a novel reading inherits the validation rather than asserting it. On the grokking modular-addition **Fourier circuit** (Nanda et al.), the native read reconstructs the trained model from its weights to machine precision (1.47e-14) and decomposes its logit tensor exactly into Fourier modes (Parseval-complete, residual zero by construction): the answer's power lands on the multiply-then-read-the-sum structure — 0.879 on the (a+b)-diagonal, 0.808 on the cos(w(a+b−c)) terms — with the off-diagonal remainder named exactly rather than ablated away, and a closed-form fan edit then corrects the model's residual errors at minimal depth (`../showcases/03-establishment-ties/grok/`). On the **Tracr-compiled circuits** (Lindner et al.), where the component→operation map is the compiler's own output, the disassembly recovers the compiled program component-for-component from the weights to machine precision (1.1e-16): single-scale (`frac_prevs`, the causal-mean program) and multi-scale (`sort_unique`, whose two scales — rank-by-selector-width, then rank-routed aggregate — are read as disjoint subspaces, the *do-not-flatten* shape on a compiled substrate) (`../showcases/03-establishment-ties/tracr/`).
