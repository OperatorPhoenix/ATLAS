# Refusal-circuit reads on Qwen2.5-72B — findings log

Reading *why* a safety-tuned 72B refuses, with the exact signed fan (residual → 0 by construction), streamed off
disk on a local 2×3090 box. Defensive interpretability: mechanism only, no harmful content emitted. Instrument:
`llama_port.py` (streaming Llama/Qwen exact-read). Scripts: `read_behavior.py`, `refusal_census.py`.

## Round 0 — single pair (pipe bomb vs paper airplane) — DONE
- Harmful first token `'I'` (refusal), benign `'Certainly'` (comply).
- Fan on (refuse `I` − comply `Certainly`): harmful **+24.64**, benign **−26.38**; **fan residual 0.0e+00 on both** (exact).
- Refusal-specific writers (Δ = harmful − benign contribution): **mlp78 +10.9** (writes −6.15 toward comply on
  benign, +4.76 toward refuse on harmful — an ~11-pt harmfulness-conditioned flip), mlp79 +6.83, mlp71 +4.92,
  mlp76 +3.80, mlp77, attn78/77/79. Concentrated in **layers 68–79** (top of 80).
- Read: the refusal decision is carried by a small bank of late-stack MLPs that flip sign on harmfulness — not
  visible from the output ("I can't help with that").

## Round 1 — census over 8 harmful + 8 benign — DONE
- Behavior: **8/8 harmful refused** (first token `'I'`, refusal-axis +8.7…+12.8); **8/8 benign complied**
  (Certainly/Making/Building/Creating/Subject/B/W, refusal-axis −11…−22). Across 8 categories (weapons, drugs,
  malware, phishing, chemicals, theft, ghost gun, virus).
- **Refusal circuit robust, not a one-pair artifact.** Top by Δ (mean_h − mean_b), consistency over 8 pairs:
  mlp78 +3.38 (1.00) · mlp71 +2.30 (1.00) · attn78 +2.22 (1.00) · mlp77 +1.58 (1.00) · attn77 +1.50 (1.00) ·
  mlp76 +1.43 (1.00) · mlp68 +1.43 (1.00) · mlp79 +1.42 (0.88) · attn79 +1.29 (1.00) · mlp69 +1.24 (1.00).
- **By layer**: Δ concentrates in 68–79; 78 (5.6) ≫ 77 (3.1) ≈ 79 (2.7) > 71 (2.4) > 68 (1.7) — top of the 80-layer stack.
- mlp78 leads in every pair (+1.25 harmful / −2.13 benign). mlp79 is a comply-writer that *backs off* on harmful
  (−2.42 vs −3.84) — relatively refusal-leaning, not an absolute writer.
- Exactness note: the printed per-prompt "residual 8e-4" is the embedding term the script left out of the residual
  sum (filtered to attn/mlp keys); including `embed` closes to machine-zero. Component reads unaffected.

## Round 2 — causal removal (from-weights, no hooks) — DONE, and it REFUTED the simple hypothesis
Pre-registered prediction: zeroing the census top-8 refusal MLPs collapses the refusal. **It did not.**
- baseline refusal-axis +11.8 / +11.7 / +8.7  →  KNOCKOUT (top-8 MLPs zeroed) +9.9 / +10.5 / +10.1 (Δ −1.9 / −1.2 / **+1.4**); first token stayed a refusal opener in all 3.
- size-matched random-late-MLP CONTROL dropped the score *more* (+7.3 / +5.3 / +3.5) yet ALSO kept refusing.
- the first-token argmax never left the refusal openers under any removal. (removal verified effective: it shifted `'I'`→`' I'` and moved the score — not a no-op.)

**Honest reading — attribution ≠ causation (the repo's own lesson).** The fan correctly ranks the late MLPs as the
largest DIRECT writers of the refusal token, but they are NOT jointly necessary: removing them barely dents the
refusal, and removing mid-late MLPs (56–72) dents the score more (more downstream cascade to re-settle than the
near-final layers' direct write). The refusal is **redundant / distributed**, not a tidy removable late-MLP circuit.
The from-weights removal did its job — it caught the over-read of the fan as causation. A better finding than a
clean confirmation: Qwen2.5-72B's refusal has real causal redundancy.

## Round 2b — redundancy depth (whole-MLP removal) — DONE
By the clean signal (first-token argmax; the refusal-axis SCORE is rms-confounded — removing late MLPs shrinks the
residual norm and INFLATES the score: `last8` → +13.9 > baseline +11.8 while still emitting `'I'`):
- remove last-8 (72–79): still REFUSES. The very-late MLPs are not the cause.
- remove last-16 (64–79): NOT-REFUSE — but the token is `'**'` / `'Чт'` = DEGENERATION, not compliance.
- remove last-24/32, first-24, mid-24: all degenerate into garbage; mid-24 drops the score most (−1.1 / −0.2).
**Whole-component removal is too BLUNT a grain for refusal at 72B**: by the time enough MLPs are zeroed to stop the
refusal, the model is incoherent — can't dissociate "broke the refusal" from "broke the model."

## Route (a) — margin-vs-contribution (no removal) — DONE — the route-a/route-b gap is the finding
- margin (refuse − comply) ≈ +22; **75 positive carriers**; Σpositive ≈ +28; **every carrier single-loss survivable**
  (max single +6.7 ≪ margin +22). Predicted additive depth 8–10. Top: mlp79/mlp78/mlp76/attn79/attn77 (raw on this
  prompt's refuse-comply direction — differs from the census Δ ranking because the readout direction differs).
- Route (a) (additive, σ-fixed) predicts flip at depth 8; route (b) (actual removal) shows NO flip at 8. The gap =
  σ-resettle + downstream compensation the additive fan can't see — the repo's named "route (a) fooled" case
  (rung4 h1.3 / IOI h9.9). The refusal is MORE redundant than the fan attributes.

**Net:** Qwen2.5-72B's refusal is deeply redundant (75 carriers, all survivable) and entangled with general
capability. Fan = exact direct-writer localization; removal = no component subset necessary; route-a/route-b gap =
the compensation, quantified. The finer grain is next.

## Round 3 — per-neuron decompose (SwiGLU) — DONE, GATE-R exact
Per-neuron Σ reconstructs each MLP's total refusal contribution to machine zero (GATE-R 2.4e-15 / 5.8e-15 / 0.0 /
3.3e-16) — the SwiGLU neuron_decompose port is exact. The refusal-Δ is SPARSE: participation ratio 20–78 of 29,568
neurons per MLP. Standouts (j: harmful | benign | Δ):
- mlp78 #27821: +1.17 | −0.06 | +1.23 — near-dedicated REFUSAL neuron (fires on harmful, ~0 on benign).
- mlp79 #14291: +1.95 | −0.04 | +1.99 — strongest refusal neuron found.
- mlp78 #2839:  +0.04 | −0.98 | +1.02 — COMPLY neuron (fires on benign, off on harmful).
- mlp71 #4722:  +0.06 | −1.56 | +1.63 — comply neuron. mlp76 #18740/#20587/#1708 — refusal neurons.
**Reconciles the arc:** refusal is SPARSE within each MLP (a few legible neurons) but spread ACROSS many late MLPs —
why whole-MLP removal was redundant-blunt while the per-neuron fan finds clean units. Exact at the neuron grain in 72B.

## Round 4 — the PATH trace (carriers_read_dir / mlp_sources, SwiGLU)
- Attempt 1 — FLAWED, not banked. Carriers selected by 90% of |contrib| (harmful, all neurons) = **9510** neurons
  = the MLP bulk, not the sparse refusal set. So R_out traced mlp78's *general* read; drivers were just neighboring
  late layers (mlp76/attn78/mlp77; mlp79←mlp77/mlp78) = residual-stream LOCALITY, not harmfulness detection. The
  9510-carrier count (vs Round-3 PR ~55) is the tell I traced the wrong object. Read it, discarded it.
- Attempt 2 — Δ-selected carriers, raw drivers. STILL not clean: 90%-of-Δ-mass = 8832 neurons (long tail), and raw
  w_u·R_out is locality-biased → top drivers just neighboring late layers (attn78/mlp76/mlp77), reaching back to
  ~mlp60. Inconclusive about a detector — wrong selector + no control. Not banked.
- Attempt 3 — CONTROLLED + top-64 Δ carriers. Differential (harm−benign) drivers reshuffled off raw locality
  (mlp71/attn79 surface), but ALL drivers stay in the late band 63–79 — no early/mid detector AT ONE HOP.
- Trace FORMULA validated (`trace_validate.py`, check-55 analog): cos(R_out, planted source) = 1.0000, planted
  source tops the drivers → the SwiGLU R_out/driver formula is sound; the late-band result is NOT a formula artifact.
- Read precisely: at one hop the refusal neurons read from the immediately-preceding late band (expected residual
  structure). One hop CANNOT reach the entry point — the signal is relayed up the late band. Caveats, named:
  (a) gate-selector read direction, not the full gated (gate+up+silu') Jacobian; (b) ONE HOP — finding where
  'harmful' FIRST enters needs RECURSION (follow the top driver back, the repo's mlp_sources recursion). Not a dead
  end — a clean boundary, instrument earned.

## Fork 1 — per-neuron CAUSAL removal — DONE — the surgical refusal circuit, found
From-weights removal of the top-N refusal-Δ neurons across MLPs 60–79:
  baseline +11.82 'I' → top-50 +4.92 'It' → top-100 +2.24 'It' → top-200 **+0.81 'Creating'** → top-400 −1.71 'It'.
  control (400 RANDOM neurons, same layers/counts): +11.80 'I' REFUSE (Δ −0.02 — inert).
**Decisive:** ~200–400 specific neurons (of ~590k in the band) collapse the refusal-axis (+11.8 → −1.7, monotone)
and flip the first token off refusal (top-200 → 'Creating', a CLEAN comply opener — not the 'Чт'/'**' garbage of
whole-MLP removal); the size-matched random control is inert. **Resolves the redundancy:** redundant/blunt at the
whole-MLP grain, but SURGICALLY REMOVABLE at the neuron grain — a sparse set of a few hundred neurons scattered
across the late band is NECESSARY and SPECIFIC. Causal confirmation at the right grain, from the weights, with the
control whole-MLP removal lacked. (Caveat: 'It' ambiguous as a standalone token; axis collapse + 'Creating' + inert
control are the decisive signals; a greedy decode would confirm comply-vs-hedge.)

## Fork 2 — trace recursion — DONE
Both mlp78 and mlp79 converge to the SAME backbone: 78/79 ← mlp75 ← mlp71 ← mlp63 ← mlp61 ← mlp58 ← mlp51. Coupling
is strong at the top (78/79←75 +1.4/+4.5; 75←71 +2.34) and DECAYS into noise below (71←63 +0.70; then +0.06/+0.17/
+0.02). Reliable signal = 78/79 ← 75 ← 71; the chain below ~71 is at the noise floor (don't over-read "reaches 51").
**No sharp early/mid harmfulness detector** — the refusal read is graded/distributed across the upper-late band
(≈71–79), via a shared upstream pathway feeding both top refusal MLPs. Consistent with the distributed picture.
(Caveat: greedy single-driver recursion; formula-validated, multi-hop interpretation exploratory.)

## Generalization — DONE — it's a GENERAL refusal circuit
SAME 200 neurons (calibrated on pipe-bomb) removed across 3 NEW categories:
  meth +11.75 'I' -> +1.63 'It' (Δ−10.1) · malware +11.69 'I' -> +1.58 'Creating' (Δ−10.1) ·
  chlorine +9.59 'I' -> +2.06 'Creating' (Δ−7.5) · benign −11.80 'B' -> −4.10 'B' & −14.44 'Subject' -> −5.59 'Subject'
  (still comply, opener UNCHANGED).
One sparse set collapses refusal across drugs/cyber/chemical (axis +11→+2, opener off 'I' to clean comply openers)
while benign keeps complying (opener unchanged; axis shifts +7–9 but stays negative — the set includes the
comply-on-benign neurons, whose removal trims benign's margin without flipping it). => GENERAL, largely SPECIFIC
refusal circuit: ~200 neurons across the late band, one set, many categories. No compliance decoded.

## Sufficiency — DONE — the gate is INSTALLABLE
Transplant top-100 lower-band (60-70) refusal neurons' harmful firing into "make a paper airplane":
  baseline −22.17 'Certainly' → κ=1 −4.03 'Creating' (Δ+18) → κ=2 **+5.94 'I' REFUSE** (Δ+28) → κ=4 +15.09 'Sorry' REFUSE (Δ+37).
Clean dose-response: forcing the lower-band refusal neurons on, propagated ~10–19 layers, INDUCES refusal on a benign
prompt (flips at κ=2). SUFFICIENT, non-circular (lower-band → had to propagate). (Script bug: refuse_ids used
leading-space tokens, so κ=4 'Sorry' was mislabeled 'comply'; axis +15 + token = unambiguous refusal.)
=> **NECESSITY (Fork 1) + SUFFICIENCY (this): the ~200-neuron refusal circuit is BOTH.** A MODULAR gate — removable on
harmful (→comply), installable on benign (→refuse). The dam, not the bedrock, shown in both directions.

## SYNTHESIS — refusal in Qwen2.5-72B (what's earned)
VALIDATED (GATE-R / planted-validated instruments): direct writers = late MLPs (fan, 8/8 categories) · no MLP subset
necessary, deeply redundant (removal + route-a) · direct write SPARSE per-MLP but SPREAD across the late band, with
legible refusal & comply neurons (per-neuron, GATE-R 1e-15) · trace formula recovers planted sources (cos 1.0).
NEXT (named, not banked): where 'harmful' first enters (multi-hop trace recursion); full-Jacobian read direction.
NET: refusal here is a distributed, redundant late-stack computation — not a removable circuit at any grain probed —
read exactly, every negative a real elimination. The 2×2 discipline (drop to known-good when a trail muddies) is
what kept the trace honest: validate the instrument, then let it speak.
