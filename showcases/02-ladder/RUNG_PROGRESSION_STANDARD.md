# The Rung Progression Standard — the exact gate each rung must clear

*The checkable contract for the Constructive Ladder. A rung is **CLOSED** — and the next rung may begin — only when
all FIVE pillars pass AND the meta-disciplines held. The bar is **constant**: every rung is closed to the tiny_lab2
(rung-0) grade; the rung does not get to be "mostly closed."*

> **Why a constant bar.** The ladder's whole value is that understanding PRECEDES scale — there is never a mystery
> to decompile because we never let one form. A rung closed to 90% leaves a 10% mystery that compounds upward. So
> the gate is binary per rung: closed to the full standard, or not closed. "Mostly" is not closed.

## ⚑ MASTERY IS THE BAR — the pillars are the means, mastery is the end
The base (tiny_lab2) was mapped **up, down, and sideways**: every component's function traced FROM THE WEIGHTS, why it
does it, and the predicted outcome of editing ANY value. **The bar at every rung is that same MASTERY** — the five
pillars + four frontier items below are how you ACHIEVE it, not a checklist that substitutes for it. Two
premature-closure failure modes the standard guards against: **(1) headline-not-inventory** — naming the mechanism
(router + copy + gate) is not naming EVERY component; the complete account (every head + every MLP roled, decomposition
closing residual→0, any distributed pool named to a set+depth via `causal_redundancy_depth`) is the FLOOR. **(2)
roled-but-not-mastered** — "classified + closes" is still not mastery; mastery = each component's FUNCTION traced from
the weights (what it reads/writes, the QK×OV / per-neuron computation, the new piece's mechanism) AND the predicted
outcome of editing it (every new component). **The mastery test, before any gate ask:** regenerate the full I/O from
the account, name every component's function from the weights, and predict the EXACT result of editing ANY value
(pre-registered). If any is "not yet," the rung is not closed. *(rung-4: `rung4_multitask/account.py` + `rung4_multitask/redundancy.py` =
the complete inventory; `rung4_multitask/mastery.py` = the from-weights function trace — h0.1 reads the marker and re-points the
dereference on the disagree set (the gate named in the answer's minimal completing set), with mlp1 read as outside that set.)*

---

## The FIVE pillars (each: the exact pass criterion · the reader that satisfies it · the failure it guards against)

### 1. READ — the exact account, OFF THE WEIGHTS (not discovered by intervention)
**PASS:** every component named with its role, and the role **read off the exact signed decomposition** — what each
component WRITES — not by ablation/patching-to-discover. The native LOCATE primitive is the exact decomposition; the
SIGN (writer vs suppressor) comes from the signed contribution + `ln_shadow_factor` directly — never from removal.
(Ablation/patching is deprecated even as a confirm — docs/ATLAS_TOOLS.md, the line.)
Both halves of any composition traced (not just the easy one).
- **Readers (all exist — do not rebuild):** `residual_logit_decompose` / `dla_dir_through_lnf` / `neuron_decompose`
  (per-component, per-neuron writes); the from-weights attention `downstream_attn_pattern` / `attn_scores_qk` /
  `attn_pattern`; the composition split `qk_composition_shift` (K vs Q); `carriers_read_dir` / `trace_path` (the hop
  trace); `ln_shadow_factor` (writer-vs-hollow).
- **The failure this guards against:** *discovering* structure (a router's key competition, an elimination-routed
  position) by **patching** — an intervention — when it was sitting in the from-weights attention the certify already
  computes. **Tell:** the moment you reach for "ablate/patch it and see what breaks" in order to UNDERSTAND, you have
  switched to the field's shadow — stop and read the exact contributions.

### 2. ALGORITHM — the function NAMED, and UNIVERSAL across seeds
**PASS:** the model's *function* named (the mechanism — e.g. "generate-then-select", "5-state K-composition pointer
register" — not a component list), and shown **universal across ≥3 fresh seeds** (each its own ground-truth draw,
its own designed answer key). **Bank a structure only at the grain it is universal**; instance-variable realizations
(specific substitutable sets, redundancy depths, raise-vs-eliminate routing) are named as *realization*, never as
law.
- **Readers:** train fresh seeds **INLINE** (the `train_seed` pattern in `rung0_lookup/mechanism_closure.py` /
  `rung1_pointer/universality.py`) and re-run the READ per seed. **CPU — this scale trains in seconds; NO GPU/WSL.**
- **The failure this guards against:** treating a one-seed structure as the task's solution. A pointer-register can
  read like a property of seed 1 until ≥3 fresh seeds (each a different draw) confirm it. Train them inline on CPU —
  this scale needs no GPU.

### 3. EDIT — manipulate EVERY lever, PRE-REGISTERED, survives contact
**PASS:** for each part, the exact outcome **pre-registered (sign-pinned, in code) before running**; pred == actual.
**EVERY lever, not one path** — a circuit you can steer down one path is not understood (premature closure wears the
disguise of one successful edit). The edit is DERIVED from the account (the edit calculus: diagnose → derive
closed-form → solve the value, no search → pre-register the exact outcome → verify), or a pre-registered native
intervention where a weight edit is not expressible (e.g. a per-input routing — splice the exact register support).
- **Readers:** `orthogonal_blade` / `minimal_ripple_blade` / `rank_one_edit` / `solve_argmax_scale` /
  `predict_edit_collateral` (the from-weights edit calculus); native pre-registered interventions for mechanism tests.
- **The failure this guards against:** a pre-registered prediction that **FALSIFIES = the rung is NOT closed.** Debug,
  don't defend; do not rationalize the falsification as a finding and roll on. (Worked example: a naive register-splice
  miss traced to an unpatched key — the edit closed only after aligning the splice with the READ's register support.)

### 4. CERTIFY — per-component machine-zero + completeness + I/O regenerated
**PASS — three sub-gates, all required:**
- **(a) Nothing trusted.** The WHOLE forward re-derived FROM THE WEIGHTS == the model to machine-zero, **AND each
  COMPONENT's output (every attn write + every mlp write) verified to machine-zero** — not just the end-to-end logit
  (the `rung0_lookup/exact_trace.py` / `certify.py` pattern; gelu_new from the formula, model in float64).
- **(b) Completeness.** The behavior decomposes EXACTLY into named contributions, **residual → 0 by construction**
  (GATE-R; `exact_coverage_decompose` / `residual_logit_decompose`). The decomposition closing proves EXACT — not
  understood; (a)+(c) carry the understanding.
- **(c) I/O regeneration.** The model's output regenerated **from the ACCOUNT alone, via the mechanism** (e.g. read
  the pointer as the dereference attention peak → copy), matching the model: **function + predicted errors = 100% of
  the I/O** (tiny_lab2: 62 function + 2 predicted errors; rung 1: 400/400 fresh-content).
- **The failure this guards against:** certifying only the end-to-end logit — weaker than the base, which certifies
  each component. The closure certificate ≠ understanding (understanding = the reconstruction + the manipulation
  levers + the error-prediction).

### 5. DELTA — the exact re-wiring vs the rung below (requires SINGLE-AXIS growth)
**PASS:** read the exact difference the new piece induced on the rung-below account — which existing components
changed role, what the new piece added — as a **measured** object (the decomposition closes, so the delta is
readable, not narrated).
- **Reader:** a two-account census diff — clean vs changed (the delta reader).
- **The condition:** the single-axis delta is legible ONLY if **ONE axis changed** (the controlled-experiment design —
  the architectural increment is the independent variable). Where a rung changes two axes at once (e.g. rung 1: depth
  AND function class vs rung 0), the delta-from-below is confounded → it is declared a **fresh ground-truth baseline**,
  the delta-from-below requirement dropped *explicitly*. The DELTA pillar **binds from the first single-axis
  increment** (rung 2: widen on the identical task). Do not fake a clean delta across two changed axes.

---

## The FRONTIER closure (the base did these — required for "as exact as the base")
*The five pillars alone under-specify the bar: the base (tiny_lab2) resolved FOUR further items beyond the static
account, and a rung is not closed to the base bar without their analogs. These are not optional depth — they are what
"exactly as the base" means.*

6. **GENESIS — the formation.** Train with checkpoints and read the mechanism's FORMATION (does the circuit co-form at
   convergence? does the universal grain form first? what accretes post-convergence?). Reader: the read battery over
   checkpoints (`rung<n>_<label>/genesis.py`), CPU-inline. *(Rung-2: the low-rank readout
   forms early/pre-saturation; the spray accretes post-convergence; no late birthday.)*
7. **FAITHFULNESS LAW — when the additive read is causal.** Compare the σ-fixed additive read (DLA) to the exact
   σ-recomputed effect (closed-form, from the weights — no removal) across ALL components, and confirm the gap is
   predicted by σ-rescaling (magnitude/‖resid‖), LN-shadow, and the neuron-grain participation ratio. Reader: `faithfulness.py` / base `rung0_lookup/faithfulness.py`. *(Both rung
   reads: predictors ~+0.80; the copy heads are the additive-overstaters — the NOTE-8 trap, named.)*
8. **OFF-TASK — domain of validity.** Is the account the model's GENERAL function or fit to the probe regime? Full
   domain map (random inputs) + degenerate inputs + the mechanism off-manifold. Reader: `offtask.py` / base
   `rung0_lookup/offtask.py`. *(Both rungs: pointer-dereference is general — holds off-manifold, trigger not load-bearing.)*
9. **THE FULL EDIT CALCULUS — the RETARGET with the full I/O pre-registered.** Beyond manipulating the levers (pillar
   3), CHANGE the function and pre-register the ENTIRE new I/O table, then verify (the base's strongest edit). Reader:
   `retarget.py` / base `rung0_lookup/edit_retarget.py`. Name the grain honestly (weight edit vs activation-install if
   the function-store is distributed). *(Rung-2: selector retargeted, full I/O 500/500, others unchanged — a pointer-
   install because the rung's SEL is the distributed router, not an isolated weight store.)*

## The META-disciplines (catching the frame, not just the facts)
Gates catch facts; only these catch the frame errors a numeric gate can't see.
1. **Read off the exact account FIRST; intervention is the confirm, not the discovery.**
2. **A falsified pre-registration = NOT closed** — debug-don't-defend; never rationalize it as a finding.
3. **Do NOT bank the auto-verdict** — the script's printed label is a pointer. (The
   degenerate `causal_redundancy_depth` "depth-4 group" at n_units=4 — not banked; the exact-account concentration
   was the read.)
4. **Universality is inline on CPU** — no GPU/WSL complexity at this scale.
5. **Bank only the universal grain** — name instance-variable realizations (sets, depths, routing modes) as such.
6. **No floating pools** — every distributed part named to its specific substitutable set + depth (random-of-same-
   size must NOT break it), OR, where the depth reader degenerates, the exact-account concentration read. "Redundant
   / distributed / I-don't-know" is the dodge, not a terminal answer.
7. **Present every ending as a FORK**

---

## The per-rung CHECKLIST (run before declaring a rung closed)
- [ ] READ off the exact account (not patching); every component named + role; both composition halves traced
- [ ] from-weights forward == model machine-zero, **and EACH component** (every attn + mlp) machine-zero
- [ ] behavior decomposes GATE-R, residual → 0 by construction
- [ ] ALGORITHM named (the mechanism) + universal across ≥3 fresh seeds (CPU inline)
- [ ] EVERY lever edited, pre-registered, pred == actual (any falsification DEBUGGED, not rationalized)
- [ ] I/O regenerated from the account via the mechanism (function + predicted errors = 100%)
- [ ] every distributed part named to its substitutable set + depth (or exact-account concentration); no floating pools
- [ ] DELTA vs the rung below read exactly **if single-axis** — else declared a fresh baseline, explicitly
- [ ] GENESIS read (formation over checkpoints — what forms first, what accretes post-convergence)
- [ ] FAITHFULNESS law run (additive-vs-causal across components; σ-rescaling + LN-shadow + PR predictors)
- [ ] OFF-TASK / domain of validity (general function vs probe-fit; off-manifold + degenerate)
- [ ] RETARGET edit (change the function, full I/O pre-registered, verified; name the grain)
- [ ] auto-verdicts NOT banked; instance-variable realizations named as realization
- [ ] the anti-reinvent guard consulted (the readers EXIST; new code = the model + at most one self-test)

## The GRADES (what each "machine-zero / closed" means, numerically)
| object | bar |
|---|---|
| from-weights forward == model | ≤ ~1e-13 |
| each component output == model | ≤ ~1e-14 |
| behavior GATE-R residual | ≤ ~1e-9 (→ 0 by construction) |
| edit prediction | pred == actual exactly; **every** lever |
| I/O regeneration | 100% (function + predicted errors) |
| universality | ≥ 3 fresh seeds, same mechanism |

---

## What is NEW per rung vs REUSED (the anti-reinvent contract, restated)
Across the WHOLE ladder the only genuinely-new *instrument* code is the rung-1 planted-2-hop composition answer-key
(check 63, folded) and possibly the rung-5 STE honest-parity fold. **Everything in this standard is satisfied by
EXISTING readers** (listed per pillar above). The NEW work at each rung is: the **designed ground-truth model** (you
hold the answer key) + at most ONE self-test check + reuse. If you reach for a from-scratch reader, an SAE
dictionary, ablation-to-LOCATE, or (rung 5) a cone-complex for a GELU net → STOP, that is the pull (the field-technique tripwire). The harness + the delta reader are built ONCE (rung 1) and reused unchanged.

*Pointers: the reading disciplines `docs/agents/DISCIPLINE.md`; the per-rung closures `rung<n>_<label>.md`; the rung scripts in `rung<n>_<label>/`.*
