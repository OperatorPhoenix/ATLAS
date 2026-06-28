# THE CONSTRUCTIVE LADDER — understanding precedes scale


**The showpiece of the exact-atlas program: the instrument building on itself.** Most interpretability points a
microscope at a finished model and tries to decompile a mystery. The ladder does the opposite — it grows a
purpose-built, ground-truth model **one axis at a time** and closes each step to total mastery with the *same
instrument*, so a mystery is never allowed to form. The bar is held **constant** as the model grows; the proof that
the method scales is that the bar keeps being met.

> "Understanding precedes scale — there is never a mystery to decompile because we never let one form."

**Every number on this page reproduces from the rung scripts run on the byte-identical models** — raw outputs in `showcases/02-ladder/originals/rung<n>/`, re-runnable line by line.

## Run it

```
pip install -e .                                  # makes the engine importable by the rung scripts (once, from the repo root)
python engine/exact_atlas.py --ladder             # certify the whole ladder from the weights (every rung, no download)
python showcases/02-ladder/rung1_pointer/read.py  # any rung's phase scripts (showcases/02-ladder/rung<n>_<label>/*.py) reproduce its numbers
```

`--ladder` reconstructs every rung's forward pass **exactly from its weights** (float64, ≤1e-13) as the model grows
from L2/vocab-8 to L3/vocab-64. The full per-rung mastery (read · algorithm · edit · certify · delta · the four
frontier items) is in `showcases/02-ladder/rung<n>_<label>.md`; the bar each clears is `showcases/02-ladder/RUNG_PROGRESSION_STANDARD.md`.

## The climb (every number from an original-script raw output)

| rung | growth axis | the mechanism, read from the weights | the closure (key gates) |
|---|---|---|---|
| **0** base | — (calibration bar) | parity-gated **generate-then-select** (mlp0 writes both candidates; the parity bit, a linear feature, selects via mlp1) | certify **1.1e-14**; I/O **62 function + 2 predicted-error cells = 64/64** (the base is honestly imperfect, and its account predicts its own 2 defects) |
| **1** +depth | pointer-dereference `X[SEL[X[0]]]` — a **5-state K-composition pointer register** | certify **4.7e-15**, per-component ~1e-15; I/O **400/400**; edit **56/56** (naive splice fails *only* SEL=4); universality 4 seeds within-SEL **0.9965–1.0000** |
| **2** +width | widen MLP, identical task → a **dispensable low-rank readout** (no new computation) | read-rank **2 / 1** flat across width; copy strengthens **+6.13→+7.15**; the spray sits *outside* the minimal completing set (read-rank doesn't grow) |
| **3** +vocabulary | two-pointer product code → a **learned low-rank code** (not a lookup) | **readout_rank 15 ≪ 64** (60% additive / 40% interaction); I/O **600/600** via `forward_recon`; retarget **500/500** |
| **4** +task-count | multi-task: a **shared copy organ {h1.0,h1.3}** + a **multi-duty marker-gate h0.1** | account closes **4e-15**; h0.1 reads the marker & re-points SEL_A→SEL_B on the disagree set (from weights); I/O **400/400**; marker-flip edit survives |
| **5** +function-class | a genuine algorithm: 2nd-largest by **rank-by-counting** (mlp2 selects #exceeders==1) | certify **9e-15**; I/O 300/300×3 tasks; **retarget 2nd-largest → 2nd-smallest, exhaustive 56/56, deref held 1.0000** |
| **6** +composition | first composition: max-of-two-derefs — the locate **is** the reduce (a **welded value-weighted softmax**, mlp2 a ghost) | full forward **1.25e-14**, fan **7.1e-15**; the value-weighting attention *is* the reduce (organ {h1.0,h1.2,h1.3} weight the larger pointer; mlp2 a +5.40 LN-shadow ghost, outside the completing set); retarget max→MIN **1.000** |

Each rung clears the same numeric gates: from-weights forward == model **≤1e-13**, each component **≤1e-14**, behavior
residual **→0**, every edit prediction **pred==actual**, I/O regenerated **100%** (function + predicted errors),
mechanism **universal across ≥3 fresh seeds**. The closing certificate *is* the verification.

## What this is
These are **purpose-built ground-truth models** (the answer key is held), so "closed" is literally exact and machine-gated; the verification is deterministic — re-run any script. The base (rung 0) honestly carries two defect cells, predicted by its own account. The transfer of these capabilities to a public model (GPT-2) is the program's outward arc (`showcases/04-gpt2-reads/GPT2_READS.md`, `docs/METHOD.md`), per-capability, the moment transfer is lossless.

## Read deeper
- `RUNG_PROGRESSION_STANDARD.md` — the 9-pillar bar each rung clears.
- `rung<n>_<label>.md` — the full per-rung closure (every number cited to its original-script raw output).
- `originals/rung<n>/` — the captured raw outputs (re-run via the phase scripts in `rung<n>_<label>/`).
