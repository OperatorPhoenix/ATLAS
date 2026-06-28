# ATLAS

## Summary

**What it is:** 
An instrument that reads a neural network exactly from its weights. Essentially, it's a white-box microscope for neural nets.

**How it works:** 
ATLAS re-derives the computation from the parameters and decomposes a logit into the signed contributions of its components, residual zero by construction. That readout decomposition is **direct logit attribution** — a standard technique (see `docs/PRIOR_ART.md`); what ATLAS adds around it is exactness: the LayerNorm handled exactly per input, the decomposition extended inward as far as the structure stays linear, and an exact from-weights causal account where it doesn't — where ablation, activation patching, and approximate attribution estimate.

**How it relates to the perturbation-based tools:** 
Ablation, activation patching, and SAEs estimate an effect by perturbing the model and inferring backward from the change. ATLAS doesn't perturb: a trained network's forward pass is a deterministic function of its weights, so the contribution of each head and MLP to a given logit is computable in closed form — signed, summing to the logit exactly, with nothing ablated, nothing fitted, and nothing left over.

**What it does:** 
ATLAS grants the ability to perform exact reads of the net's internal mechanics. Locating a circuit is done by reading the signed contributions rather than deleting components and measuring the change in output. Completeness becomes evident because the named contributions either reproduce the logit or leave a residual that points to what's missing. Edits become derived rather than searched. You can predict the post-edit logit in closed form, apply the weight change, then verify the result matches expectations.

**Terminology:** 
ATLAS uses a few terms of its own for artifacts the standard vocabulary doesn't name (fan, chart, shadow, residual-as-certificate). Definitions are in `docs/GLOSSARY.md`; where these map onto established terms (e.g. the logit fan is direct logit attribution), see `docs/PRIOR_ART.md`.

**Scaling:** 
ATLAS was developed starting with a 2x2 MLP and has been tested on existing models spanning from GPT-2-small to Qwen2.5-72B-Instruct (seen in Showcase 6).

## Relation to prior work

The signed fan is **direct logit attribution** — a logit decomposed into each component's contribution through the final LayerNorm. That decomposition is not new: it traces to the residual-stream framework of Elhage et al. (2021) and the logit lens (nostalgebraist, 2020), and is routine in tools like TransformerLens. ATLAS does not claim it. What ATLAS adds is **exactness and what it enables**: the LayerNorm handled exactly, the decomposition extended inward as far as the structure stays linear, an exact from-weights account *past* the nonlinear gates (where the field's locating tools — ablation, activation patching, SAEs — approximate), the piecewise-linear geometry reads, the closed-form edit and loss forecasts, and the constructive-ladder methodology. The contribution is the rigor and the reach, not a new way to decompose logits.

The full relationship to the literature — what is borrowed, what is extended, and the references — is in **`docs/PRIOR_ART.md`**.

## The climb — the Constructive Ladder

The showpiece is a single model grown one capability at a time, each rung read **exactly from the weights** before the next is added. Understanding precedes scale: there is never a mystery to decompile, because we never let one form.

```
rung 0   parity-gated lookup
rung 1   pointer dereference
rung 2   widened MLP (same task)
rung 3   two-pointer product code
rung 4   multitask sharing
rung 5   rank-by-counting — a genuine algorithm
rung 6   composition — max of two pointed values
```

One command certifies the whole climb from the weights:

```
python engine/exact_atlas.py --ladder      # all 7 rungs: max|recon − model| ≤ 1e-13
```

**Why it matters.** Each rung is closed to machine precision *before* the next is built — its mechanism read off the signed fan, not probed by ablation. And the writeups keep the failures and the corrections (rung 0's predicted defect cells, rung 3's not-purely-additive fix, rung 5's corrected retarget), so the method is shown *earning* each step rather than asserting it. Start at **`showcases/02-ladder/`**.

## The rest of the exhibit

- **01 foundation** — the instrument is exact where the answer is independently checkable; the calibration that earns the ladder's premise.
- **03 establishment-ties** — it recovers circuits the project did not author: grokking (a trained circuit) and Tracr (a compiled one).
- **04 gpt-2 reads** — the method on a public model: factual recall as composition, the surgical blade edit, the GELU MLP read per-neuron.
- **05 scaling** — the read, edit, and collateral certificates hold from 124M to 1.5B, and the read ports to a different architecture (Pythia).
- **06 refusal-circuit** — the method on a *safety* behavior at 72B: it locates refusal as a sparse neuron circuit, shows it necessary *and* sufficient, and removes *and* installs it — exactly, from the weights, without generating a word of harmful content.

**`SHOWCASES.md`** is the full guided tour.

## Verify it yourself

Offline, no download:

```
pip install -e .                             # editable-install the engine (importable by the showcases)
python engine/exact_atlas.py --self-test     # PASS — checks against models with known answers
python engine/exact_atlas.py --validate-real # PASS — the banked AlgZoo accuracies, from the weights
```

Then on a real model (downloads GPT-2 small once, ~500 MB, then caches):

```
python engine/exact_atlas.py --validate-gpt2   # PASS — reconstructs gpt2-small; path-composition GATE-R 0.0
```

## The instrument & the method

The engine (`engine/exact_atlas.py`) is the shared instrument the showcases run on — the tool behind the glass, not the exhibit.

- **`docs/METHOD.md`** — how it works: chart grain → the signed fan → residual → 0.
- **`docs/PRIOR_ART.md`** — how the method relates to existing work (direct logit attribution) and what it extends.
- **`docs/ATLAS_TOOLS.md`** — the toolkit, and the one rule for what counts as a read.
- **`docs/CLAIMS.md`** — each claim, the command that reproduces it, and its grade.
- **`docs/CAPABILITIES.md`** — the full index of every capability, tied to the command or script that runs it.
- **`docs/LIMITATIONS.md`** — what the method does *not* do, in one place: the grain, the nonlinear boundary, the cost.
- **`docs/REPRODUCIBILITY.md`** — install, the offline gates, and how to falsify.
- **`docs/GLOSSARY.md`** — the program's terms in plain English; start here if the jargon is new.
- **`theory/THE_EXACT_READ.md`** — the deep method canon.

AI assistants: start at **`AGENTS.md`**.

## Layout

```
README.md  SHOWCASES.md  AGENTS.md  CONTRIBUTING.md
docs/          the method reference — METHOD, PRIOR_ART, ATLAS_TOOLS, CLAIMS, CAPABILITIES, LIMITATIONS, REPRODUCIBILITY, GLOSSARY
docs/agents/   operating instructions for AI assistants
engine/        the shared instrument (exact_atlas.py + native_compiler.py) + its fixtures
showcases/     the six showcases, one self-contained folder each (01-foundation … 06-refusal-circuit)
theory/        the deep method canon
```

## License

Copyright © 2026 OperatorPhoenix.

Code is licensed under **AGPL-3.0** (see `LICENSE`); prose and documentation under **CC-BY-SA-4.0** (see `LICENSE-docs.txt`). Both are copyleft / share-alike by design — derivatives stay open, so the method can't be enclosed.
