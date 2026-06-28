# `exact_atlas.py` — API MAP (generated)

> **GENERATED — do not hand-edit.** Produced by `scripts/gen_api_map.py` from the AST of
> `engine/exact_atlas.py`, so it cannot rot. Regenerate after any CLI change:
> `python scripts/gen_api_map.py`. For the full per-command detail (data files, runtimes,
> model dependency) see `COMMAND_MATRIX.md`; for the native/deprecated rules see
> `docs/ATLAS_TOOLS.md`. Columns: flag → handler → status → self-test check → result
> doc → purpose. *Handler is the last in-file call in the dispatch block; check/doc are
> scanned from the handler docstring and blank when not stated there.*

## NATIVE — the acceptable reads

| flag | handler | self-test check | result doc | native replacement | purpose |
|---|---|---|---|---|---|
| `--aggregate` | `cross_map_aggregate` | — | — | — | Load every <pool>_census.json from `results_dir` and print THE MACHINERY MAP (pipeline stages + reused |
| `--census-pool` | `cross_map_census_dump` | — | — | — | Run the per-head per-axis separation + shuffle nulls and DUMP to JSON (analysis-ready, vocab-free): the |
| `--census-pools` | `_atlas_pools` | — | — | — | Named pools for the massive run: {name: (family_files, axes)}. |
| `--cf-collateral` | `cf_collateral_forecast` | — | — | — | the EXACT from-weights forecast of edit collateral on the CounterFact benchmark (the FAN) vs the |
| `--cf-editor` | `cf_editor` | — | — | — | the SUBJECT-KEYED exact knowledge editor, DESIGNED from the c_p geometry (not benchmark-tuned). |
| `--close-rung` | `close_rung` | — | — | — | the SHARED ladder closure backbone. |
| `--collect` | `collect_activity` | — | — | — | Run gpt2-small on the prompts in `prompts_path` -- EITHER a plain-text file with ONE PROMPT PER LINE |
| `--comparator-edit` | `comparator_edit_test` | — | — | — | the read->IMPROVE entry point and the onboarding example for editing. |
| `--coverage-exact` | `coverage_exact` | — | — | — | THE NATIVE whole-model coverage read on the IOI behavior (IO-S) — the FAN that replaces the ablation-recovery |
| `--coverage-exact-factual` | `coverage_exact_factual` | — | — | — | A2 — the NATIVE exact-decomposition coverage read on the FLAGSHIP factual-recall behavior (the geography account), |
| `--cross-map` | `causal_cross_map` | — | — | — | Blind cross-map SUITE: ONE model pass over the pooled facts, then for each named FINGERPRINT SET (a list |
| `--dla-trajectory` | `dla_trajectory_test` | — | — | — | B2 — the EXACT DLA TRAJECTORY on factual recall (the native per-layer commit read). |
| `--json-out` | `emit_json_report` | — | — | — | run the offline gates (--self-test + --validate-real; |
| `--ladder` | `ladder_test` | — | — | — | certify the WHOLE Constructive Ladder from the weights — one instrument exactly reconstructing every |
| `--machinery-atlas` | `cross_map_atlas` | — | — | — | THE MACHINERY ATLAS: run the census over several POOLS (each a set of families with a VARYING axis so |
| `--map-build` | `map_build` | — | — | — | MAP rung 3 — SCALE the validated role read to all 144 heads + 12 MLPs across the behavior battery (prompt-SETS), |
| `--map-crosstask` | `cross_task_copy_test` | — | — | — | MAP PROJECT (L3) — THE HEADLINE TEST (conflict #3): are the late movers 6.9/7.10/7.2 ONE 'move the matched |
| `--map-induction` | `map_induction_test` | — | — | — | MAP PROJECT — the RIGHT-GRAIN read of the induction heads (the headline test). |
| `--map-roles` | `map_roles_test` | — | — | — | MAP rung 2 — prove the full ROLE TAXONOMY (mover/router/suppressor/neg-mover/hollow/sink + store/spray) on the |
| `--map-signature` | `map_signature_test` | — | — | — | MAP PIPELINE rung 1 — prove the NATIVE-SPINE signature (exact decomposition + LN-shadow, NO ablation) |
| `--mlp-neurons` | `mlp_neuron_read` | — | — | — | THE NATIVE per-neuron read of a GELU MLP ON A BEHAVIOR — the grain below `--coverage-exact`, and the native |
| `--self-test` | `self_test` | — | — | — | — |
| `--surgical-edit` | `surgical_edit_test` | — | — | — | THE SURGICAL BLADE EDIT on gpt2 (read->diagnose->blade->exact-solve->surgical-edit; |
| `--surgical-edit-capitals` | `surgical_edit_capitals_test` | — | — | — | THE SURGICAL BLADE EDIT reproduced on a DIFFERENT fact set — capitals ('The capital of {country} is', a |
| `--surgical-edit-trace` | `surgical_edit_trace_test` | — | — | — | TRACE a rank-one blade edit's collateral on general text through the output FAN — and |
| `--trace-path` | `trace_path` | — | — | — | Trace a behavior's EXACT path through the residual stream wherever it COMES FROM — the native answer to a |
| `--trace-verify` | `trace_verify` | — | — | — | VERIFY the exact path tracer before trusting it (turn the prettiest claim over). |
| `--validate-gpt2` | `validate_real_gpt2` | — | — | — | Engage the component readers on real gpt2-small (cached). |
| `--validate-real` | `validate_real` | — | — | — | Run the FOLDED machinery against the banked AlgZoo numbers, on the cached checkpoints (absolute paths). |

_29 commands mapped._
