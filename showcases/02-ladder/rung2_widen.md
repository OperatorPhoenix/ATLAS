# RUNG 2 — widen the MLP (the first single-axis delta)

*Every number reproduces from the rung-2 scripts in `showcases/02-ladder/rung2_widen/`; raw outputs in `showcases/02-ladder/originals/rung2/`.*

**Axis:** widen the MLP `n_inner 48→96` on the **identical** rung-1 task (attention held dimensionally fixed as the
control; ~23k→32k params). **Mechanism:** unchanged — the same 5-state K-composition pointer register, now with a
**redundant low-rank MLP readout** co-carrying the answer. The rung answers "how does capacity form backups/spray."

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung2/`) |
|---|---|---|---|
| 1 READ / 2 ALGORITHM | same algorithm; answer-writer is a low-rank readout | read-rank **2 / 1** (≪ 32), flat across width | `rung2_delta.out`, `rung2_spray_universality.out` |
| 3 EDIT | pre-registered lever + fan dispensability | E1 pointer-swap **56/56**; the spray is *outside* the minimal completing set (read-rank stays flat — attribution≠causal) | `rung2_edit.out`, `rung2_delta.out` |
| 4 CERTIFY | per-component + I/O regen | per-component machine-zero worst **1e-14**; I/O **400/400**, peak==SEL[s] 400/400 | `rung2_certify.out` |
| 5 DELTA *(first single-axis)* | the exact re-wiring | copy attn1 **+6.13→+7.15**; MLP spray PR ~2× but read-rank flat | `rung2_delta.out` |
| 6–9 FRONTIER | genesis / faithful / offtask / retarget | general; selector retargeted, full I/O verified; faithfulness law closed at rung 0 | `rung_{genesis,faithfulness,offtask,retarget}.out` (TAG=2) |

## The reads, in brief (the real numbers)

- **DELTA — the headline (`rung2_widen/delta.py`):** +MLP capacity buys **no new computation**. The copy (attn1) *strengthens* **+6.13 → +7.15** (Δ +1.02); the answer-writer MLPs **spray** into the new neurons (mlp1 PR 8.2→14.6, mlp2 PR 3.6→9.7) but the **read-rank stays flat** (mlp1 2→2, mlp2 1→2) — the wider spray is a *redundant low-rank readout of the same upstream signal*, not new structure.
- **EDIT + DISPENSABILITY (`rung2_widen/edit.py`, `rung2_widen/delta.py`):** E1 pointer-swap re-points **56/56** (at rung 2's own register support {0,1,2,3,4}). The spray's dispensability is read off the fan, not by removal: the **read-rank stays flat (2→2)** as the MLP widens (48→96), so the wider neurons add no new read direction — a redundant low-rank readout of the same upstream signal, sitting *outside* the answer's minimal completing set. Attribution-grain, **not causal necessity** (attribution ≠ causal through GELU) — the case the field's ablate-to-locate gets backwards, settled here against a known answer.
- **CERTIFY (`certify.py`):** per-component machine-zero (worst 1e-14); I/O regenerated **400/400** via the dereference peak.
- **UNIVERSALITY discipline (`rung2_widen/universality.py`):** the script's strict auto-verdict prints **"UNIVERSAL: False"** (PR-scaling > 1.4× isn't met by every seed) — **not banked**. The *universal grain* is "a redundant **low-rank** spray (read-rank stays low) is the task's solution"; the spray-*width* is instance-variable realization (one seed didn't spray). Banking only the universal grain, per the standard's meta-discipline.

## What this is
Purpose-built ground-truth model; "closed" is exact and machine-gated. The auto-verdict/read divergence on universality is the intended "don't bank the auto-verdict" discipline, surfaced not hidden.
