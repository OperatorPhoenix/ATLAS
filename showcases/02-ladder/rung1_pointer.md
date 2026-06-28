# RUNG 1 — the pointer-dereference

*Every number reproduces from the rung-1 scripts in `showcases/02-ladder/rung1_pointer/`; raw outputs in `showcases/02-ladder/originals/rung1/`.*

**Function:** `ans(X) = X[ SEL[X[0]] ]`, `SEL=[3,3,2,2,1,5,4,1]`, vocab 8, 3 layers (8⁵ ≫ 23k params ⇒ composition forced).
**Mechanism:** a **5-state K-composition pointer register** — an L0 router reads the selector at pos0 and broadcasts an
`s`-dependent pointer (keyed by `SEL[s]`, a 5-valued register, *not* 8 memorized routes) into the content-position
residuals; the L1 attention block dereferences/copies the content token at the pointed position.

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung1/`) |
|---|---|---|---|
| 1 READ | mechanism off the exact account | GATE-R **1.8e-15**; top writers attn1 +5.07, mlp1 +2.49, mlp2 +1.28, attn2 +0.54 | `rung1_read.out`, `rung1_router.out` |
| 2 ALGORITHM | 5-state K-comp register, universal | 4 seeds acc **1.000**; within-SEL cos **0.9965 / 0.9999 / 1.0000 / 0.9987**, across ~0; K-comp ≫ Q-comp | `rung1_universality.out` |
| 3 EDIT | every lever, pre-registered | pointer-swap **56/56**; within-register no-op; naive splice fails **only SEL=4** (elimination-routed), debugged | `rung1_edit.out`, `rung1_router_elim.out` |
| 4 CERTIFY | per-component + I/O regen | from-weights forward **4.7e-15**; per-component worst **~1e-14**; I/O regen **400/400**, L1 peak==SEL[s] **400/400** | `rung1_certify.out` |
| 5 DELTA | declared FRESH baseline | two axes vs rung 0 (depth + function class); delta binds from rung 2 | — |
| REDUNDANCY | no floating pool | router CONCENTRATED h0.3 K-comp **76%** + co-router h0.0 **18%**; copy distributed; degenerate depth-4 auto-verdict NOT banked | `rung1_router_redundancy.out` |

## The reads, in brief (the real numbers)

- **READ (`rung1_pointer/router.py`):** the router reads the selector at **pos0** (h0.3 attends pos0 from queries 1,2,3,5 — not pos6) and broadcasts into the content-position residuals **{0,1,2,3,5}**; routing channel is **K-composition (Q-comp exactly 0)**; the pointer is a shared **5-state register** (same-SEL → identical routing). Copy = the distributed L1 block.
- **EDIT (`rung1_pointer/edit.py`):** splicing the read's register support {0,1,2,3,5} re-points all **56/56** ordered swaps exactly. The one falsification — the naive content-only splice [1,2,3,4,5] — fails **only the SEL=4 target** (the elimination-routed position, which gets no positive broadcast), traced to the unpatched pos0 key, debugged not waved off.
- **CERTIFY (`certify.py`):** every component (attn0–2, mlp0–2) reconstructed from weights == model to ~1e-15; the model's I/O **regenerated 400/400** from the account via the dereference peak.
- **ALGORITHM (`rung1_pointer/universality.py`):** 4 seeds (1 saved + 3 fresh, each a different SEL), all acc 1.0 — pointer-dereference via a 5-state K-composition register is the *task's* solution, not this draw.

## Frontier (captured — TAG=1 runs of the shared `rung_{genesis,faithfulness,offtask,retarget}.py`)
- **GENESIS** (`rung_genesis.out`): the formation table shows the register (within-SEL crispness) + K-composition forming **with** accuracy — no late birthday.
- **FAITHFULNESS** (`rung_faithfulness.out`): the σ-fixed additive read overstates an LN-shadow / σ-rescaling writer — e.g. mlp1's additive **+2.9** is largely σ-rescaling (LN-shadow **0.60**, magnitude/‖r‖ **0.33**) — and the overstatement is predicted by the LN-shadow factor and the participation ratio, both exact from the weights, nothing removed. The faithfulness law is closed at rung 0; it travels up here unchanged.
- **OFF-TASK** (`rung_offtask.out`): general — trigger not load-bearing (Δ **+0.000**), degenerate **8/8**, off-manifold mechanism **300/300**, domain 1.00.
- **RETARGET** (`rung_retarget.out`): selector-0 → X[5] **500/500**, selectors 1–7 unchanged **420/420**; grain = pointer-install (the SEL is the distributed router, not an isolated weight store).

## What this is
Purpose-built ground-truth model (the answer key is held), so "closed" is literally exact and machine-gated.
