# RUNG 5 — a genuine algorithm (rank-by-counting)

*Every number reproduces from the rung-5 scripts in `showcases/02-ladder/rung5_compute/`; raw outputs in `showcases/02-ladder/originals/rung5/`. The first true algorithm: not a gated lookup.*

**Axis:** a genuine algorithm — extends rung 4 with marker `m=2` = **2nd-largest** of the content. **Mechanism:**
**rank-by-counting** — value-weighted attention counts how many values exceed each candidate, and **`mlp2` selects
`#exceeders == 1`** (i.e. rank-2-from-top), value-controlled — *not* find-max-then-eliminate.

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung5/`) |
|---|---|---|---|
| 1 READ / mechanism | rank-by-counting, off the fan | with value held constant, mlp2 peaks at **rank 3 = #exceeders 1**; rank readout in attn (L2 h2.0 peak rank 3) | `rung5_mechanism.out`, `rung5_account.out` |
| 2 ALGORITHM | value-monotonic comparator, universal | comparator heads h0.1/h0.2/h0.0 (corr **0.82/0.72/0.63**); all 3 tasks close, **universal True** | `rung5_universality.out` |
| 3 EDIT / RETARGET | the hard pillar, done right | m2 **2nd-largest → 2nd-SMALLEST**, exhaustive **56/56**, dereference held **1.0000** — in-place fan reshape of mlp2 (3152 params), pre-registered | `rung5_retarget_close.out` |
| 4 CERTIFY | per-component + I/O | per-component machine-zero worst **9e-15**; I/O **300/300** on each of the 3 tasks | `rung5_certify.out` |
| 5 DELTA | true extension of rung 4 | m2 reuses the value channel ∘ m0/m1 routing | `rung5_delta.out` |
| 6 GENESIS | the increment co-forms | init-from-rung4, m=2 added: **mlp2 becomes the dominant (2nd−max) writer at the step accuracy is reached** — co-form, not a late birthday | `rung5_genesis.out` |
| 7–9 FRONTIER | faithful / offtask | 2nd-largest is the general function; faithfulness law closed at rung 0 | `rung5_faithfulness.out`, `rung5_offtask.out` |

## The reads, in brief (the real numbers)

- **MECHANISM (`rung5_compute/mechanism.py`):** holding the candidate value **constant**, mlp2's contribution peaks when that value sits at **rank 3 (one value exceeds it)** — so the selection is **rank-by-counting**, not magnitude. The attention carries the rank readout (L2 h2.0 attn-by-rank peaks at rank 3).
- **RETARGET — the corrected close (`rung5_compute/retarget_close.py`):** changing the function 2nd-largest → 2nd-smallest by an **in-place fan reshape of the answer-writer mlp2**, pre-registered from the account, verifies **m2 == 2nd-smallest 56/56 exhaustive (exact)** with the dereference tasks held at **1.0000**. (An earlier c_proj-targeted edit closed only 134/150, a linear-target artifact corrected here — that's why the close uses the fan reshape.) Three banked findings travel from here: the answer is the nonlinear **fan**, so a linear-separation number (0.6) is **not** a ceiling; a retarget *reshapes the algorithm's fan* (vs a lookup remapping a stored binding); and the reshape is **joint** because mlp2's contribution sits outside the dereference's minimal completing set (non-decisive there) yet is coupled (an m2-only reshape would drop deref to ~0.83).
- **CERTIFY (`certify.py`):** per-component machine-zero (worst 9e-15); the whole model reconstructs from the weights and regenerates all 3 tasks' I/O (300/300 each).
- **mlp2 IS A DISPENSABLE AMPLIFIER (`faithfulness.py`):** mlp2 carries a huge additive DLA (**+6.18**) but reads as an **LN-shadow** (the σ-rescaling overstate; mlp2 PR 10.7) — a loud amplifier *outside* the minimal completing set, not the selector. The rank-by-counting attention is the selector; mlp2 only sharpens it. (The faithfulness law — when the σ-fixed additive read matches the exact effect — is the rung-0 result, read off the fan with nothing removed.)
- **GENESIS / FORMATION (`rung5_compute/genesis.py`) — the extension-rung genesis:** rung 5's model is the rung-4 *extension* (`extends: rung4_model.pt`), so formation is read by **initialising from rung 4 and adding `m=2`** — the exact analog of rung 6's init-from-rung-5 genesis (a from-scratch genesis would read a non-canonical model). The signal is the **native exact fan** (`exact_behavior_decompose` toward the (2nd−max) margin, residual→0 by construction — no proxy, no ablation): the deref base `m0/m1` is **inherited at step 0**, and as `m=2` reaches accuracy (~step 500) the answer-writer **mlp2 becomes the dominant (2nd−max) writer at the very step accuracy is reached**, the exact margin co-forming with accuracy. **Co-form, NOT a late birthday** — there is no high-accuracy phase where a different component carries the margin. (The marker-routing that gates `m=2` onto the compute path is the rung-4 marker-gate, inherited — see DELTA.)

## What this is
Purpose-built ground-truth model; "closed" is exact and machine-gated.
