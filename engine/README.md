# `engine/` — the shared instrument of the EXACT-ATLAS white-box program

> **This is the canonical instrument, not the narrative entry point.** To see what the repository *demonstrates*,
> start with **`../SHOWCASES.md`** — the showcases are the exhibit; this directory is the tool they run on.

This directory is the runnable core of the EXACT-ATLAS white-box method. The prose docs (`docs/METHOD.md`,
`../theory/THE_EXACT_READ.md`) say *what* the method is; **`exact_atlas.py` is the instrument that runs it** — the
disciplines baked in as code-level law and validated on planted ground truth (`--self-test`) before any model is touched.

> **⚑ Which instruments are NATIVE (permissible) vs deprecated field tools** is defined in
> **`docs/ATLAS_TOOLS.md`** — the authoritative tool definition.
> The line: recompute-from-weights = NATIVE; hook-the-live-forward (ablate/patch/clamp/resample) = DEPRECATED.

It is **one self-testing instrument**, not a pile of single-use scripts: the disciplines (no ablation-as-read,
no SAE-as-ground-truth, no premature closure) are baked in as code-level law and gated by `--self-test`, so the
same mistakes can't re-creep with each fresh analysis.

## THE POLICY (load-bearing — this is the rule)

1. **New engine capabilities are added HERE and fold into `exact_atlas.py` — never a sibling engine script.**
   The shared instrument grows by absorption, not by spawning per-capability files. (Per-showcase scripts are a
   separate matter — they *use* the engine and live in their own `showcases/NN-*/` folder.)
2. **A capability is not a result until its `--self-test` passes** on PLANTED ground truth. Write the
   function *and* its planted-GT check; validate it; only then is it real.
3. **As soon as a capability is validated, it is incorporated DIRECTLY into the main sketch** —
   `exact_atlas.py` — and its self-test is added to `self_test()`. The sketch grows by absorbing validated
   capabilities; it does not spawn siblings. A scratch file here is a transient on its way into the sketch,
   not a permanent fixture.
4. **`python engine/exact_atlas.py --self-test` must stay green.** It is the gate. Run it before folding
   anything in and after.

## The two files

- **`exact_atlas.py`** — the instrument: every native reader + the CLI, with the disciplines as code-level law
  in the header and a `--self-test` that covers them all.
- **`native_compiler.py`** — the from-weights read core (substrate-certify + the signed fan) the deploys build on.

## Environment

- **Python 3.12** (validated 2026-06-19 on 3.12.12). Install deps: `pip install -r requirements.txt` (from the
  repo root) — only `numpy`, `torch`, and `transformers`; everything else is the standard library. CPU torch is
  fine; you do not need CUDA.
- **Confirm the install** with the gates (no model download needed for the first two):
  `python engine/exact_atlas.py --self-test`, then `--validate-real` (cached AlgZoo, in-repo).
- The gpt2 deploys (`--validate-gpt2` and the NATIVE deploy/edit rows in `COMMAND_MATRIX.md`) **download gpt2-small
  from HuggingFace on first run** and cache it; `--cf-collateral`/`--cf-editor` default to gpt2-medium.
- See **`COMMAND_MATRIX.md`** for which commands are NATIVE (run only these) vs deprecated/shadow-retired, and which
  need data files not shipped in this checkout.
