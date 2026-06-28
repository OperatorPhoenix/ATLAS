# 05-gpt2-scaling/ — instrument validation at scale

This directory certifies that the program's exact reads, edits, and forecasts stay exact as the model grows — across the real GPT-2 family on disk: **gpt2 (124M) → gpt2-medium (355M) → gpt2-xl (1.5B)** (gpt2-large 774M is not cached). The showcase write-up is `GPT2_SCALING.md` in this folder; this README is the directory's reference.

## What this is — and is not

Every test here has a **ground-truth answer key** — the model's own forward pass, or its empirical edit response — and a pass/fail: does the read / edit / forecast match? That is **instrument calibration**, not model science. It asks nothing about what GPT-2 internally does (mechanism, redundancy, representations); those are open questions with no answer key and do not belong here. A test belongs in this directory only if it has a ground-truth key.

## How it relates to the canonical instrument

The harnesses **import** the model-agnostic primitives from `exact_atlas.py` / `native_compiler.py` unchanged and add only a size-parameterized loader (`_common.py`) plus the validation logic — they do not edit the canonical instrument. Folding the `--hf-model` knob into the canonical deploys (which today load `gpt2` directly) is a later step.

## Discipline

- **No field tools.** From-weights recompute and the exact signed fan only — no ablation-as-read, no SAE, no probe-as-ceiling.
- **Ground-truth answer key.** Each certificate closes against the model's own response (certify / GATE-R / pred==actual / the empirical edit), not a self-defined target.
- **Calibration-first.** Run `gpt2` (known-good) before any larger size.
- **Every number from raw output.** Captured stdout lands in `outputs/`; no number is authored without diffing it.

## Run

```
pip install -e .                            # once, from the repo root — makes the engine importable
cd showcases/05-gpt2-scaling
python scale_gates.py --all                 # READ: substrate certify + fan GATE-R, machine-zero at every scale
python geo_edit.py    --all                 # EDIT: the edit calculus forecast pred==actual at every scale
python cf_scale.py --hf-model gpt2-medium   # COLLATERAL: exact FAN forecast vs the correlational shadow on CounterFact
```

Each harness takes `--hf-model {gpt2,gpt2-medium,gpt2-xl}` (and `--all` for the calibration-first sweep).

## The scripts

**Shared**
- `_common.py` — the size-parameterized loader and shared helpers every harness imports.

**The three certificates** (the showcase)
- `scale_gates.py` — the **READ** certificate: the whole forward re-derived from the weights (`certify`) plus the signed-fan GATE-R, both closing to machine-zero at every size.
- `geo_edit.py` — the **EDIT** certificate: the edit calculus forecasts the post-edit logit before applying, validated pred==actual (the edited fact is a vehicle).
- `cf_scale.py` — the **COLLATERAL** certificate: the exact from-weights collateral forecast vs the correlational proxy on CounterFact (reuses the canonical `cf_collateral_forecast`).

**Hardening**
- `independent_recompute.py` — a from-scratch re-implementation sharing no code with the instrument; it reproduces the keystone read (certify + fan closure + the banked logit-difference) across all three sizes × factual/IOI/geography. The certificate is not an artifact of the instrument's own code.
- `pythia_port.py` — the exact read ported to a different architecture (GPT-NeoX/Pythia: rotary + parallel residual + erf-GELU). The whole forward re-derives from the weights (substrate certify ~1e-11) and the signed fan closes (GATE-R ~1e-13) — the method is not GPT-2-specific. (The rotary table is taken from the model's own deterministic rotary sub-module, since the model computes it at fp32 precision; a hand recompute would mis-match by ~5e-8.)

**Instrument mechanics at scale** (each against an independent answer key)
- `mechanics.py` — confirms on real-model activations the mechanics the self-test validates on planted ground truth: exact removal + the closed-form/re-forward boundary, the gate detecting an injected error at its exact size, the LayerNorm/softmax Jacobians vs finite-difference, solve-minimality, internal conservation, the faithfulness predictor, and the precision floor (no algorithmic floor).

**Loss forecasting** (the LM loss is `CE(ln_f(residual)·U)`, so a specified weight change has an exactly forecastable loss)
- `loss_anylayer.py` — exact loss-change forecast at **any** layer via a suffix re-forward (re-run only the blocks after the change, reuse the unchanged prefix); exact everywhere, only the cost varies.
- `closed_form_step.py` — the instrument as a closed-form last-layer loss-optimizer: exact gradient (no backprop, == autograd) and exact loss (no full forward), enabling an exact line search and optimal step.
- `lowrank_newton.py` — a tractable low-rank Newton-direction last-layer step (per-position Gauss-Newton → lstsq) that reduces the loss more per step than the gradient; both forecast exactly.
- `multilayer_train.py` — cheap exact gradient/loss at any mid layer by caching the block-k-independent prefix; the cached-prefix gradient is bit-identical to full autograd.
- `train_heldout_forecast.py` — the train→held-out bridge: forecast a train-computed last-MLP step's exact loss on **held-out** text (no held-out forward), validated == actual — which also shows the single-sequence loss crashes were memorization (the held-out delta is small).

**Safe editing** (a surgical edit is a last-MLP rank-one change, so its collateral loss is forecastable before applying)
- `edit_loss_forecast.py` — forecast a surgical edit's exact collateral loss on held-out text before applying.
- `budgeted_edit.py` — budgeted / loss-minimal edit selection, with the lesson that whole-corpus loss is gameable and the locality (spared-fact) metric is the safety criterion.
- `batch_edit.py` — multi-fact batch editing (non-interfering blades) with the exact total collateral forecast before applying.
- `optimal_safe_edit.py` — design the loss-minimal safe edit (minimize protected-set disturbance + hold the fact fixed via the cheap exact gradient); beats the heuristic blade on the protected set.

**Compression** (quantize / prune are specified weight changes, so their loss impact is forecastable before applying)
- `quantize_forecast.py` — forecast the exact loss of quantizing any layer to any bit-width before applying; per-layer bit-allocation under a loss budget.
- `prune_forecast.py` — forecast the exact loss of pruning any component or set (the set forecast captures interactions, not the sum-of-singles).

**Evidence**
- `outputs/` — captured raw stdout, one file per run.
