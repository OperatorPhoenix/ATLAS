# Showcases

## Summary

**What it is:** The six demonstrations this repository is built to show — each a self-contained exact read of a real model, from a hand-checkable net up to a 72B safety circuit.

**How it's ordered:** As a ladder of trust. It starts where the answer is known by construction and the read can be checked against it, then carries the identical method to models where the answer isn't known. Each showcase earns the next: the foundation establishes exactness where it's verifiable, the establishment-ties recover circuits the field already published, and only then does the method point at mechanisms no one has mapped.

**How to use it:** One command reproduces each showcase's headline result; the six-command tour below is the fastest path through the repo. For the complete index of every capability (not just the six headline showcases), see `docs/CAPABILITIES.md`.

## The six-command tour

The fastest evidence-grounded path through the repository — one command per showcase, each linked to the narrative it reproduces. The engine (`engine/exact_atlas.py`) is the instrument these run on; the showcases are the exhibit.

| # | showcase | one command | reads |
|---|---|---|---|
| 1 | foundation | `python engine/exact_atlas.py --validate-real` | `showcases/01-foundation/FOUNDATION.md` |
| 2 | ladder | `python engine/exact_atlas.py --ladder` | `showcases/02-ladder/README.md` · raw `showcases/02-ladder/originals/` |
| 3 | establishment-ties | `python showcases/03-establishment-ties/grok/native.py` | `showcases/03-establishment-ties/grok_whitebox.md` |
| 4 | gpt-2 reads | `python engine/exact_atlas.py --coverage-exact-factual` | `showcases/04-gpt2-reads/GPT2_READS.md` |
| 5 | scaling | `python showcases/05-gpt2-scaling/scale_gates.py --all` | `showcases/05-gpt2-scaling/GPT2_SCALING.md` · raw `showcases/05-gpt2-scaling/outputs/` |
| 6 | refusal-circuit | `python showcases/06-refusal-circuit/refusal_neuron_removal.py` (needs Qwen2.5-72B) | `showcases/06-refusal-circuit/REFUSAL_CIRCUIT.md` · raw `showcases/06-refusal-circuit/outputs/` |

The full detail on each is below.

## 1. Method-validity foundation
The method is exact, not approximate: the signed fan sums to the logit and the residual closes to zero on small, hand-enumerable networks whose answer is independently checkable (the AlgZoo family + the cone substrate).

- Doc: `showcases/01-foundation/FOUNDATION.md` (the validity argument, authored from the reproduced gate output).
- Runs: `engine/exact_atlas.py --self-test`, `--validate-real` (on `showcases/01-foundation/algzoo_w/`).
- Standalone witness: `showcases/01-foundation/fan_closes.py` — the signed fan summing to the logit (residual → 0 by construction, machine zero) on a tiny transformer; self-contained, no monolith.

## 2. The Constructive Ladder (rung 0–6)
The method grown one capability at a time, each step read exactly — from a parity-gated lookup (rung 0) up to the first true composition (rung 6, max of two pointed values).
- Docs: `showcases/02-ladder/` (`README.md`, `rung0_lookup.md`–`rung6_compose.md`, `RUNG_PROGRESSION_STANDARD.md`).
- Code: `showcases/02-ladder/rung<n>_<label>/` (per-rung phase scripts + co-located model) + the shared `certify.py`, `faithfulness.py`, `offtask.py`, `retarget.py`, and `_scaffold.py`.

## 3. Establishment-ties: recovering published circuits
The outward-validity discipline — before reading a mechanism no one has mapped, run the instrument on one the field has already published and show it recovers the known answer, so a novel reading inherits the validation rather than asserting it. Two construction types: a trained circuit and a compiled one.

**Grokking modular addition (Nanda et al.) — trained, off-ladder, rung-6 grade** (a distinct model and task from ladder rung 6). A real trained circuit read native-exact, then corrected by a white-box fan edit that fixes each error at minimal depth, with no collateral and no gradient.
- Model: `showcases/03-establishment-ties/grok/grok_model.pt` + `grok_spec.json`.
- Code: `showcases/03-establishment-ties/grok/` — `train.py` (the model's provenance), `native.py` (the characterization: from-weights forward == model 1.47e-14, the concentrated per-neuron answer, the exact Fourier-mode power), `fan.py` → `fan2.py` → `fan4.py` (the fan-correction edit, traced minimal-depth, landing 7/7 at acc 1.000000 with zero collateral). The component-level account also runs via `engine/native_compiler.py grok`.
- Note: `showcases/03-establishment-ties/grok_whitebox.md`.
- Note: This showcase refers to the verb grok, no relation to the "Grok" model; this is a *grokking* model, not Grok.

**Tracr-compiled circuits (Lindner et al.) — compiled-by-construction.** The component→operation map is the compiler's own output, so the answer key is exact: the disassembly recovers the compiled RASP program component-for-component from the weights, with nothing to fit.
- Code: `showcases/03-establishment-ties/tracr/` — `frac_prevs.py` (single-scale: the hand-built circuit computes frac_prevs exactly to 1.1e-16 over the enumerated input space, and the disassembly recovers `is_x = Map(tokens=='x')`, the causal `select(LEQ)`, and `aggregate(mean)` component-for-component), `sort_unique.py` (multi-scale: the two scales — rank-by-selector-width, then rank-routed aggregate — read as disjoint subspaces, the *do-not-flatten* shape on a compiled substrate).

## 4. GPT-2 real-model reads
The method on a model nobody built: GPT-2 factual recall is composition, not lookup; the surgical blade edit; editing's collateral forecast exactly; the GELU MLP read per-neuron (no dictionary).
- Doc: `showcases/04-gpt2-reads/GPT2_READS.md` (the four reads, authored from the reproduced numbers); `showcases/04-gpt2-reads/WALKTHROUGH.md` (the factual-recall deep dive).
- Runs (native rows of `engine/COMMAND_MATRIX.md`): `engine/exact_atlas.py --coverage-exact-factual`, `--surgical-edit`, `--cf-collateral`, `--mlp-neurons`, `--trace-path`.

## 5. GPT-2 scale certificates (124M → 1.5B)
The read, edit, and collateral certificates hold at every size of the real GPT-2 family; the approximate proxy degrades with scale while the exact read does not. Two further checks harden the claim: an independent, from-scratch recompute that shares no code with the instrument reproduces the same certificate across sizes and behaviors, and the exact read ports to a different architecture — GPT-NeoX/Pythia (rotary + parallel residual + erf-GELU), whose whole forward re-derives from the weights (substrate certify ~1e-11) with the signed fan closing — so the result is neither an artifact of the instrument's own code nor specific to GPT-2.
- Doc: `showcases/05-gpt2-scaling/GPT2_SCALING.md` (the three certificates, authored from the reproduced numbers).
- Code: `showcases/05-gpt2-scaling/` — the three scaling certificates (`scale_gates.py` read, `geo_edit.py` edit, `cf_scale.py` collateral), an independent from-scratch verifier with zero project imports (`independent_recompute.py`), and an architecture-generality port to GPT-NeoX/Pythia (`pythia_port.py`). The directory also carries the loss-/edit-forecast and instrument-mechanics families that the certificates build on.

## 6. Refusal, read exactly — a safety circuit located, removed, and installed (Qwen2.5-72B)
The exact read pointed at a safety question: *why does a safety-tuned 72B refuse* — answered structurally, from the weights, without ever generating the harmful content. Streamed off disk (the 72B never held resident) on a local 2×3090 box. The refusal is a **sparse** (~200-neuron, late-band) circuit shown **necessary** (from-weights removal flips refuse→comply; size-matched random control inert), **sufficient** (transplanting its firing into a benign prompt induces refusal, clean dose-response in κ), **general** (one set collapses drugs/cyber/chemical; benign opener preserved), and **specific** — a *modular gate*, removable and installable by hand. Redundant by component (no single-MLP knockout works; the native route-(a) margin check predicts it) yet findable at the neuron grain. The validated/suggestive seam is drawn explicitly; no harmful content is generated at any step.
- Doc: `showcases/06-refusal-circuit/REFUSAL_CIRCUIT.md` (authored from the banked raw outputs; findings log `showcases/06-refusal-circuit/FINDINGS.md`).
- Instrument: the streaming Llama/Qwen2 exact-read core `showcases/06-refusal-circuit/llama_port.py` (RMSNorm + RoPE + SwiGLU + GQA; from-weights component/neuron removal + activation transplant), validated recon==model and stream==resident on Qwen2.5-3B before deploy.
- Code: the refusal suite in `showcases/06-refusal-circuit/` — `read_behavior.py`, `refusal_census.py`, `refusal_redundancy.py` (route-a), `refusal_neurons.py` (per-neuron, GATE-R exact), `refusal_neuron_removal.py` (necessity), `refusal_generalize.py` (generality), `refusal_sufficiency.py` (sufficiency), and `refusal_trace*.py` + `trace_validate.py` (the read-source trace, formula validated cos 1.0).
