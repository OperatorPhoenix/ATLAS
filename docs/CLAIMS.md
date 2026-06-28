# Claims

Each row is a claim, the command that reproduces it, the output to expect, and its grade. Two lanes: the **offline** gates run with no network and are checked in CI on every push; the **real-model** gates reproduce on command after a one-time model download.

Every number below was read from the command's own raw output. A claim with no command that reproduces it does not belong here.

## Offline — exact, machine-gated, CI-checked

| claim | command | expect | grade |
|---|---|---|---|
| the readers are sound | `exact_atlas.py --self-test` | `PASS` — 53 checks against planted ground truth | exact (planted) |
| the banked AlgZoo accuracies reproduce | `exact_atlas.py --validate-real` | `PASS` — M_4,3 fan **0.9845503814** (\|Δ\| 4.4e-13); M_16,10 rank-tie 0.953019; median chart-sum MSE \|Δ\| 6.4e-21 | exact / machine-gated |
| the constructive ladder certifies from the weights | `exact_atlas.py --ladder` | all 7 rungs `max\|recon − model\|` ≤ **1e-13** | exact / machine-gated |
| a derived edit closes a model's error over its whole domain | `exact_atlas.py --comparator-edit` | error → the measure-zero tie (1/12,931 → 1/12,000,000 over the grid); both boundary facets closed; charts unchanged | exact / domain-exhaustive |

## Real model — reproduce on command (one-time model download)

| claim | command | expect | grade |
|---|---|---|---|
| the readers reconstruct real gpt2-small from its weights | `engine/exact_atlas.py --validate-gpt2` | G1 logits 8.8e-5 (argmax match); **G2 path-composition GATE-R 0.0** over 25 component writes; G3 attention 1.1e-5 | machine-gated |
| the **read** certificate holds 124M → 1.5B | `showcases/05-gpt2-scaling/scale_gates.py --all` | substrate certify ≤ 2.0e-12, fan residual ≤ 7.3e-14 at every size | machine-gated |
| the **edit** calculus forecasts pred==actual 124M → 1.5B | `showcases/05-gpt2-scaling/geo_edit.py --all` | target rank → 0 and max\|pred − actual\| ≤ 1.3e-13 at every size | machine-gated |
| the **collateral** forecast is exact, and the proxy degrades with scale | `showcases/05-gpt2-scaling/cf_scale.py --hf-model {gpt2,gpt2-medium,gpt2-xl}` | exact-fan corr **1.0000** at every size; the correlational proxy falls 0.73 → 0.58 | machine-gated (fp32) |
| the read **ports to a different architecture** (GPT-NeoX/Pythia) | `showcases/05-gpt2-scaling/pythia_port.py` | recon == model on Pythia-70m (rotary + parallel residual + erf-GELU): substrate certify **1.2e-11**, fan GATE-R **9.5e-13** | machine-gated |
| the read is **not an artifact of the instrument's own code** | `showcases/05-gpt2-scaling/independent_recompute.py --all` | `PASS` — from-scratch code (zero project imports) reproduces certify (≤ 1.4e-12) + fan closure + the banked logit-diff to the digit, across 124M/355M/1.5B × {factual, IOI, geo} | machine-gated |

## Showcase 6 — refusal circuit, read exactly (Qwen2.5-72B; reproduce on command, no harmful content)

The exact read deployed on a safety behavior. Every command reads the refusal-axis, an opener token, or *induces* refusal — **none decodes harmful content**. Scripts are in `showcases/06-refusal-circuit/` (run under a CUDA env with the model cached; the read streams the 72B off disk, fp64 per layer).

| claim | command | expect | grade |
|---|---|---|---|
| the exact read ports to Qwen2/Llama and streams a 72B off disk (never resident) | `showcases/06-refusal-circuit/llama_port.py` | recon==model **3.16e-5** (3B; the model's own fp32-internal floor, argmax match); fan GATE-R **5.3e-15**; **stream==resident 0.0e+00** | machine-gated |
| the per-neuron MLP read is exact (SwiGLU) | `showcases/06-refusal-circuit/refusal_neurons.py` | per-neuron Σ reconstructs each MLP's total refusal contribution, **internal GATE-R 1e-15** | machine-gated |
| the trace formula recovers a planted source | `showcases/06-refusal-circuit/trace_validate.py` | `cos(R_out, planted) = 1.0000`; planted source tops the drivers (the check-55 analog) | machine-gated (planted) |
| refusal is a robust circuit, not one prompt | `showcases/06-refusal-circuit/refusal_census.py` | 8/8 harmful refuse, 8/8 benign comply; `mlp78` Δ+3.38 consistency **1.00**; concentrated in layers 68–79 | reproducible read |
| **necessity** — removing the sparse circuit flips refuse→comply | `showcases/06-refusal-circuit/refusal_neuron_removal.py` | remove top-200 refusal neurons → axis +11.8 → +0.8, opener `'I'`→`'Creating'`; size-matched **random control inert** (+11.8, still `'I'`) | reproducible read (from-weights removal) |
| **sufficiency** — installing the circuit induces refusal | `showcases/06-refusal-circuit/refusal_sufficiency.py` | transplant lower-band firing into a benign prompt → flips to refuse at κ=2 (`'I'`); clean dose-response | reproducible read (from-weights transplant) |
| **generality** — one set, many harm categories | `showcases/06-refusal-circuit/refusal_generalize.py` | the pipe-bomb-calibrated set collapses refusal across drugs / cyber / chemical; benign opener preserved | reproducible read |
| the redundancy is predicted from the fan (attribution ≠ causation) | `showcases/06-refusal-circuit/refusal_redundancy.py` | refusal margin ≈ +22 ≫ any single carrier; route-(a) predicts no small component subset is necessary (why whole-MLP removal degrades before it stops refusing) | reproducible read |
| where the refusal neurons read from | `showcases/06-refusal-circuit/refusal_trace_recurse.py` | converges to a late-band chain (78/79←75←71…), decays below ~71; no sharp early detector | **suggestive** |

Scope: one model, one behavior, first-token evidence — a precise instance consistent with the shallow-alignment literature, not a universal proof. No harmful content is generated at any step.

Grades: **exact** — the closing certificate (residual → 0, or measure closure) *is* the verification, at a named grain. **machine-gated** — a from-weights identity or closed form that reproduces to machine precision on command. **reproducible read** — a from-weights read or removal/transplant whose result (the refusal-axis, the opener flip) re-derives on every run; the backing instrument is machine-gated, the behavioral read is observed, not closure-certified. **suggestive** — flagged as not-yet-earned (a modeling choice or an exploratory multi-hop interpretation): reported, not banked.
