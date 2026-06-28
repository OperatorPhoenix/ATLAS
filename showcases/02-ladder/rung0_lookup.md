# RUNG 0 — tiny_lab2, the calibration base

*Every number reproduces from the rung-0 scripts in `showcases/02-ladder/rung0_lookup/`; raw outputs in `showcases/02-ladder/originals/rung0/`. This is the bar every higher rung is held to — the model mapped "up, down, and sideways" (every component's function read from the weights, every edit predicted), where the faithfulness law and the edit calculus were earned.*

**Function:** `ans(a,q) = succ(q) if even(a) else T[q]`, `T=[7,2,1,6,0,4,3,5]`, vocab 8, 2 layers (an implicit parity gate).
**Mechanism:** **parity-gated generate-then-select** — `mlp0` generates *both* candidates `{succ(q), T[q]}` (parity-blind);
the parity bit, a **linear feature** extracted by the L0 attention as a **QK×OV product**, drives `mlp1` to *select* one.

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung0/`) |
|---|---|---|---|
| 1 READ | every component roled; gate = linear parity feature | per-neuron **GATE-R closes all 16 cells** | `tiny_lab2_algorithm.out`, `tiny_lab2_exact_trace.out` |
| 2 ALGORITHM | generate-then-select, universal | 4 seeds; mlp0 generates both candidates, mlp1 selects by parity | `tiny_lab2_mechanism_closure.out` |
| 3 EDIT | derive → pre-register → verify | fix both defects + **62/62** unchanged; retarget **64/64**; minimal-edit cost ∝ **geometry not margin** (corr +0.32) | `tiny_lab2_edit_fix/retarget/minimal.out` |
| 4 CERTIFY | from-weights + I/O regen | end-to-end **1.1e-14** (mlp0 3e-16, mlp1 4e-16); I/O = **62 function + 2 predicted errors = 64/64** | `tiny_lab2_exact_trace.out` |
| 5 DELTA | N/A | rung 0 is the base — no rung below | — |
| 6 GENESIS | formation over checkpoints | gate+answer co-form; redundancy depth forms late (step ~6000: 13→7) | `tiny_lab2_redundancy_trace.out` |
| 7 FAITHFULNESS | additive vs causal | mlp0 generator PR 21.4 corr **+0.37** (spread→misleading); mlp1 selector PR 9.3 corr **+0.88** (concentrated→faithful) | `tiny_lab2_faithfulness.out` |
| 8 OFF-TASK | general function | off-manifold mlp0 surfaces ~1.25/2 candidates, output==rule **98%** | `tiny_lab2_offtask.out` |

## The reads, in brief (the real numbers)

- **CERTIFY (`rung0_lookup/exact_trace.py`):** the whole forward re-derived from the weights == the model to **1.1e-14** over all 16 cells, both MLPs to ~1e-16 — nothing trusted.
- **The base is honestly imperfect, and its account knows it.** Two cells are defects — `(0,2)` and `(4,2)` (`tiny_lab2_redundancy_trace.out`: endpoint even-acc 0.9404, acc(0,2)=0.0938, acc(4,2)=0.0). The I/O regenerates as **62 function-correct + 2 predicted errors = 64/64**: the account predicts its own two failures. That's the standard's "function + predicted errors = 100%."
- **EDIT (`rung0_lookup/edit_fix.py`):** the two defects are fixed by a **derived, pre-registered** minimal-ripple blade edit (value solved, no search) with **no argmax flip on the other 62** — zero-ripple was impossible (62 cells span the 48-dim space), so the minimal-ripple calculus is the right tool. RETARGET (`rung0_lookup/edit_retarget.py`): the full new I/O table forecast **exactly, 64/64**. The minimal-edit study (`rung0_lookup/edit_minimal.py`) **falsified** "cost ∝ margin" — cost is readout *geometry* (corr +0.32), the geometry-not-behavior law.
- **FAITHFULNESS (`rung0_lookup/faithfulness.py`):** the generator MLP (mlp0) is **spread** (PR 21.4) so its additive read is misleading at the neuron grain (corr +0.37); the selector MLP (mlp1) is **concentrated** (PR 9.3, faithful, corr +0.88) — the additive-vs-causal law, with LN-shadow named (e.g. L1h1 additive +3.5 → causal +0.5, LN-shadow 0.80).

## What this is
Purpose-built ground-truth base, mapped end-to-end; "closed" is literally exact and machine-gated. The two defect cells are a *property of the base*, fully accounted (predicted, not hidden).
