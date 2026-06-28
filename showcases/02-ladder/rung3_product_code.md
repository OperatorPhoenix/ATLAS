# RUNG 3 — vocabulary / large output (the learned low-rank code)

*Every number reproduces from the rung-3 scripts in `showcases/02-ladder/rung3_product_code/`; raw outputs in `showcases/02-ladder/originals/rung3/`.*

**Axis:** grow the output space — two pointers + a **product code** `ans = X[SEL1[s]]*8 + X[SEL2[s]]`, vocab 64 (a
declared fresh baseline: vocab and function both changed vs rung 2). **Mechanism:** a **learned low-rank code over
many** (not a lookup over few), carried over the two dereferenced contents; the two-pointer dereference is asymmetric.

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung3/`) |
|---|---|---|---|
| 1 READ | low-rank code, not lookup | **readout_rank 15 ≪ 64** (≪ d_model 32); 60% additive / 40% interaction (rank 12) | `rung3_read.out` |
| 2 ALGORITHM | low-rank code universal | readout_rank **15 / 17 / 12** across 3 seeds (all ≪ 64); additive/interaction split is realization | `rung3_universality.out` |
| 3 EDIT | every lever, pre-registered | pointer-swap **56/56** (re-points *both* pointers to s1's code) | `rung3_edit.out` |
| 4 CERTIFY | per-component + I/O regen | per-component worst **5e-14**, end-to-end **4.5e-14**; I/O **600/600** via `forward_recon` | `rung3_certify.out` |
| 5 DELTA | declared FRESH baseline | vocab + function changed vs rung 2 | — |
| 6–9 FRONTIER | genesis / faithful / offtask / retarget | general; selector→DST code **500/500**, others **420/420**; faithfulness law closed at rung 0 | `rung3_{genesis,faithfulness,offtask,retarget}.out` |

## The reads, in brief (the real numbers)

- **READ (`rung3_product_code/read.py`):** the answer is a **learned low-rank code** — `readout_rank = 15` over 64 outputs (between-frac 0.989), 15 ≪ 64 and ≪ the d_model-32 dense ceiling, so **not a lookup**, read as an exact integer off the readout geometry (no control experiment). Internal structure: **60% additive (c1+c2) / 40% interaction** (rank 12) — a real `c1×c2` interaction, *not* a clean additive product (the honest read; the over-clean pre-registration was falsified and corrected).
- **CERTIFY (`certify.py`):** per-component machine-zero (worst 5e-14); I/O **600/600** by **reusing `forward_recon`** (the exact forward) — the lesson banked at rung 3 (reuse the exact forward; don't tune an aggregate read).
- **ALGORITHM (`rung3_product_code/universality.py`):** low-rank code is the *task's* solution — readout_rank 15/17/12 across 3 seeds, all ≪ 64 (`UNIVERSAL: True`). The additive/interaction split (60/40, 50/50, 80/20) is instance-variable realization, named as such.
- **OFF-TASK (`offtask.py`):** the product code is general in the factor regime (content {0..7}) — degenerate 8/8, domain 1.00; honest note that fully off-manifold content {0..63} exceeds the trained output range.

## What this is
Purpose-built ground-truth model; "closed" is exact and machine-gated.
