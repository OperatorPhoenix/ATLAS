# RUNG 4 — multi-task sharing (the marker-gate)

*Every number reproduces from the rung-4 scripts in `showcases/02-ladder/rung4_multitask/`; raw outputs in `showcases/02-ladder/originals/rung4/`. The headline rung — where a head does genuine multi-duty, and mastery means tracing the marker-gate's mechanism from the weights and predicting any edit to it.*

**Axis:** two marker-gated tasks in one model — `ans(X) = X[ SEL_A[s] if m==0 else SEL_B[s] ]`, marker `m∈{0,1}` at
pos0, selector `s` at pos1, vocab 8 (SEL_A/SEL_B agree on s∈{0,1,2,3}, differ on {4,5,6,7}). **Mechanism:** a **shared
copy organ** `{h1.0, h1.3}` (task-invariant — copies whatever the residual points to) + a **multi-duty marker-gate**
`h0.1` (reads the marker, re-points the dereference SEL_A→SEL_B only on the cells where the tasks disagree).

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung4/`) |
|---|---|---|---|
| 1 READ | shared organ + multi-duty marker-gate | organ {h1.0,h1.3} lands p(m,s) all 16; marker-gate h0.1 K-comp **+0.189** ≫ Q | `rung4_read.out` |
| — ACCOUNT | every component named, closes | exact decomposition **residual 4e-15 → 0**; writers {h0.0,h0.3,h1.0,h1.2,h1.3,h2.1,h2.2,mlp1,mlp2} | `rung4_account.out` |
| — MASTERY | marker-gate traced from the weights | h0.1 reads the marker (pos0) and re-points SEL_A→SEL_B **only on DIFFER** — a marker×selector routing read (the shift = h0.1's OV write, from the weights) | `rung4_mastery.out` |
| 2 ALGORITHM | shared-organ + multi-duty universal | universal across seeds — the copy organ lands at the **block** grain (16/16; a single head landing 16/16 is one realization), multi-duty read **functionally**; organ-head count + gate concentration are realization | `rung4_universality.out` |
| 3 EDIT | every lever, pre-registered | marker-flip survives contact; pointer-swap within marker; K/Q channel asymmetry — all True | `rung4_edit.out` |
| 4 CERTIFY | per-component + I/O regen | per-component machine-zero **1e-14**; I/O **400/400** via `forward_recon`; organ-peak mechanism **399/400** (1 miss predicted) | `rung4_certify.out` |
| 5 DELTA | declared FRESH baseline | two axes vs rung 1 (task-count + marker token) | — |
| 6–9 FRONTIER | genesis / faithful / offtask / retarget | general; cell (m0,s4)→DST pointer **500/500**, other 15 cells **300/300**; faithfulness law closed at rung 0 | `rung4_{genesis,faithfulness,offtask,retarget}.out` |

## The reads, in brief (the real numbers)

- **THE MARKER-GATE, from the weights (`rung4_multitask/mastery.py`):** `h0.1` attends pos0 (the marker) and its OV writes a re-pointing **shift** (carried by h0.1 ≫ h0.3's constant) that moves the dereference SEL_A→SEL_B **only on DIFFER** — a marker×selector product, read directly from the weights (the shift *is* h0.1's OV write). That routing read names exactly which inputs the gate re-points and to where, placing it in the answer's minimal completing set on the disagree cells — no removal needed to establish it. The model is mastered: every component's function traced from the weights, the marker-flip and pointer-swap levers verified.
- **COMPLETE ACCOUNT (`rung4_multitask/account.py`):** the exact decomposition **closes (residual 4e-15)** with *every* component named — the answer-write is distributed across three layers (L1 organ h1.0/h1.3, L2 h2.2 +1.525 MOVER, mlp1/mlp2 +0.62/+0.58 STORE writers), routers read as composition-not-write. No floating pool (the writer set is named, the headline "headline-not-inventory" trap avoided).
- **EDIT (`rung4_multitask/edit.py`):** the marker-flip (the rung-4 lever) survives contact, pointer-swap within each marker survives, K/Q channel asymmetry holds — every lever pre-registered, pred==actual.
- **CERTIFY (`certify.py`):** per-component machine-zero (worst 1e-14); **one shared-organ account regenerates BOTH tasks' I/O** — exact 400/400 via `forward_recon`, the organ-peak mechanism 399/400 (the 1 miss predicted: degenerate duplicate content where attention-argmax is a lossy proxy).

## What this is
Purpose-built ground-truth model; "closed" is exact and machine-gated.
