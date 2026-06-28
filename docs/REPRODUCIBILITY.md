# Reproducibility

Install, reproduce the offline gates, get a machine-readable audit artifact, run one read and one edit, and falsify a claim.

## Install

Python 3.12 is the validated baseline. Three runtime dependencies; everything else is the standard library. CPU is fine — no GPU.

```
pip install -r requirements.txt
pip install -e .                  # the engine as an importable package (needed to run the showcase scripts)
```

## The offline trust funnel (no network)

Two gates, no download:

```
python engine/exact_atlas.py --self-test       # planted ground truth → PASS
python engine/exact_atlas.py --validate-real   # the banked AlgZoo numbers, cached checkpoints → PASS
```

`--self-test` runs every native reader against models with known answers. `--validate-real` re-derives the banked accuracies from the trained AlgZoo nets (M_4,3 0.9845503814 to |Δ| 4.4e-13; the rank-tie, regression, and target-rank certificates). Both run in seconds to a minute.

One command runs both and writes the audit artifact:

```
python engine/exact_atlas.py --json-out atlas_audit.json
```

## The audit artifact

`atlas_audit.json` records the commit, the environment (python / numpy / torch / transformers), the sha256 of `exact_atlas.py` and of every vendored checkpoint, the gate thresholds, and each gate's pass and check count. To compare two runs, diff `env`, `instrument.sha256`, and `checkpoints_sha256`: if the checkpoint hashes match and a gate flips, the cause is the code or the environment, isolated for you. CI runs the offline gates on every push and uploads this artifact.

## The real-model gate (one download)

```
python engine/exact_atlas.py --validate-gpt2
```

First run downloads gpt2-small (~500 MB) and caches it; afterward it runs offline. The component readers reconstruct the real logits (G1, max|Δ| 8.8e-5, argmax match), the path composition closes exactly (G2, GATE-R 0.0 over 25 component writes), and an attention block reconstructs (G3, 1.1e-5). A long pause on the first run is the download, not a hang.

## The 72B safety read (showcase 6, heavier)

`showcases/06-refusal-circuit/` deploys the exact read on a *safety* behavior in Qwen2.5-72B-Instruct. It is heavier than the GPT-2 gates: a one-time ~145 GB download, and the read **streams the model off disk one layer at a time** (`llama_port.py`) so it never has to fit in memory — the per-layer arithmetic is fp64, so CPU suffices; a CUDA env only speeds the optional bf16 cross-check. The instrument self-validates *before* any deploy — recon==model and **stream==resident 0.0** on the cached Qwen2.5-3B — and the trace formula is checked against a planted source with no model at all (`python showcases/06-refusal-circuit/trace_validate.py`, seconds, `cos = 1.0000`). **No harmful content is generated at any step**: every read is the refusal-axis, an opener token, or an *induced* refusal. The full study, with the validated/suggestive line drawn explicitly, is `showcases/06-refusal-circuit/REFUSAL_CIRCUIT.md`; the claims and grades are in `docs/CLAIMS.md`.

## Run one read · run one edit

```
python engine/exact_atlas.py --coverage-exact-factual   # factual recall, read as the exact signed fan (see showcases/04-gpt2-reads/WALKTHROUGH.md)
python engine/exact_atlas.py --comparator-edit           # read → derive → verify; error → the measure-zero tie, over the whole domain (offline)
```

## A second machine

The reproduction path is the only thing that can break on someone else's box, so it's the thing to harden: pinned dependencies, a single OS-agnostic entry point (`python engine/exact_atlas.py --<flag>` — no shell script), and the two offline gates first, since they need no network and prove the instrument before anything downloads. The `--json-out` artifact pins the environment, so a disagreement localizes to code versus setup rather than guesswork.

## Falsify it

Two natural pressure points. **An independent recompute** of one reader — the signed fan, or the cone solid-angle — against the same checkpoint: a different number is a real discrepancy. **The residual itself**: a behavior whose minimal completing set fails to reconstruct the logit would break the completeness claim. The gates are built to trip — residual → 0, with teeth — when a reader computes the wrong thing.
