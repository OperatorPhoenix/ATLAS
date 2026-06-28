# RUNG 6 — first composition (locate-then-reduce)

*Every number reproduces from the rung-6 scripts in `showcases/02-ladder/rung6_compose/`; raw outputs in `showcases/02-ladder/originals/rung6/`. The first genuine composition.*

**Axis:** the first composition — extends rung 5 with marker `m=3` = `max(content[SEL_A[s]], content[SEL_B[s]])`, a
**locate-then-reduce** from shared sub-circuits. **Mechanism:** *the locate IS the reduce* — a **single welded
value-weighted softmax** over the two dereferenced positions (carried by the value-weighting set `{h1.0,h1.2,h1.3}`);
`mlp2` is an **additive ghost** (large DLA, but dispensable).

## Per-pillar scorecard (every number traced to its original script)

| pillar | result | grade | source (`showcases/02-ladder/originals/rung6/`) |
|---|---|---|---|
| 1 READ / CARRIERS | reduce = value-weighting set, mlp2 a ghost | reduce carried by **{h1.0,h1.2,h1.3}** (total +6.40, redundant; the minimal completing set); mlp2 a +5.40 **LN-shadow** outside the set | `rung6_native_carriers.out` |
| 4 CERTIFY | whole path machine-zero | fan closure **7.1e-15**; full forward == model **1.25e-14**; organ-write 298/300 certified genuine | `rung6_certify.out` |
| — JOIN | the reduce is **welded** into the value-weighting | each organ head weights the *larger* pointer (gaps attn(max)−attn(min) **+0.68 / +0.55 / +0.62**, h1.1 inert −0.01); mlp2 a +5.40 **LN-shadow** ghost, outside the completing set | `rung6_native_carriers.out` |
| 2 ALGORITHM | K-comp + value-driven reduce universal | universal; which head carries / exact dispensability = realization | `rung6_universality.out` |
| 3 EDIT / RETARGET | the hard pillar | m3 **max → MIN** exhaustive **1.000**, held m0 0.999 / m1 1.000 / m2 1.000 — clean (reduce-writers had slack) | `rung6_edit.out` |
| 6–9 FRONTIER | genesis / faithful / offtask | general (max-of-two, random distinct content **1.000**); mlp2 ghost vs organ welded reduce | `rung6_delta.out`, `rung6_faithfulness.out`, `rung6_offtask.out`, `rung6_genesis.out` |

## The reads, in brief (the real numbers)

- **THE WELDED REDUCE (native, `rung6_compose/native_carriers.py`):** read off the weights, each organ head's attention weights the *larger*-valued of the two pointers — gaps attn(max)−attn(min) **h1.0 +0.68, h1.2 +0.55, h1.3 +0.62**, with h1.1 inert (−0.01, not a floating pool). The max-selection lives *in* the value-weighted attention — *the locate is the reduce* — while mlp2's large additive DLA (+5.40) reads as an **LN-shadow** ghost outside the minimal completing set: it sharpens the pre-selection but doesn't compute the max. No removal — the welded structure is read directly from the signed fan.
- **CARRIERS, native-exact (`rung6_compose/native_carriers.py`):** the reduce is carried redundantly by **{h1.0,h1.2,h1.3}** (joint contribution +6.40 toward an answer margin 15.62 — each single contribution below the margin = a redundant backup, the set is the minimal completing set); mlp2's +5.40 DLA is an **LN-shadow** lying outside that set ⇒ an additive overstater, not a carrier. Necessity and dispensability both read off the signed fan, **no ablation**.
- **CERTIFY (`certify.py`):** the whole path re-derived from the weights == the model (**1.25e-14**), the final fan closes (**7.1e-15**); the organ-write computation is certified genuine (298/300; the 7/8 non-100% shares are genuine distribution, not forced).
- **RETARGET (`rung6_compose/edit.py`):** change the function max → MIN by an in-place fan reshape of the reduce-writers; m3 == MIN **exhaustive 1.000** with the other three tasks held (m0 0.999, m1 1.000, m2 1.000) — a clean reduce retarget (the writers had slack).

## What this is
Purpose-built ground-truth model; "closed" is exact and machine-gated. The composition is *interactive* (a shared head double-duties across pipeline stages) and reads "like cytoplasm" — a real finding, not a defect.
