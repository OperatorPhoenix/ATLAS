# `exact_atlas.py` — COMMAND MATRIX

A reference table of every CLI command in `engine/exact_atlas.py` — its entry function, data needs, model
dependency, and one-line purpose. The CLI is a flat `if "--flag" in sys.argv:` dispatch chain. Every command is a
NATIVE read — the exact signed fan / from-weights re-derivation defined in **`docs/ATLAS_TOOLS.md`** (the rules of
evidence). For the auto-generated flag→handler map, see `API_MAP.md`.

**Runtime is an ESTIMATE.** None of these were run for this matrix (most need a gpt2 download; several need data
files absent from this checkout — see below). The runtime column is a coarse estimate keyed to what the command
does, and is labelled as such. "model load" = the first gpt2 deploy in a session downloads gpt2-small from
HuggingFace (~500 MB) then caches it.

**Data NOT in this checkout (reader must supply):** Only the **full** CounterFact benchmark
(`engine/data/counterfact.json`, used by `--cf-editor`) is **absent from the ATLAS checkout** — it is large
public data the reader must obtain (see `engine/data/README.md`). It is the only command still marked
`MISSING`. The `fact_families/` JSONs (country/landmark) **and** the CounterFact **slice**
(`engine/data/counterfact_slice.json`, used by `--cf-collateral`) are now **VENDORED in-repo**, so those
commands run without setup. Note the CounterFact path is **`engine/data/counterfact*.json`**
(resolved relative to `exact_atlas.py`'s `__file__`), not a repo-root `data/` dir. `collect_results/` and
`census_results/` are **OUTPUT** dirs created on run, not missing inputs. `showcases/01-foundation/algzoo_w/` (cached AlgZoo
`.pth`) **IS** present in-repo, so `--validate-real` runs with no download.

All model deploys load gpt2 via `GPT2LMHeadModel.from_pretrained(...)` (small unless a `model_name` arg says
otherwise); `--cf-collateral`/`--cf-editor` default to **gpt2-medium**.

---

## The commands

### Gates (run these first — they prove the instrument before any deploy)

| command | entry function | tier | native status | required data files | model / network dependency | runtime (estimate) | one-line purpose |
|---|---|---|---|---|---|---|---|
| `--self-test` | `self_test` | gate | NATIVE (the 53-check gate, GATE-R 1e-10) | none — pure planted ground truth | none (no download; a tiny random model is built in-process for the carve-out checks) | instant (no download) | The fast gate: every native primitive against planted ground truth; must stay green. |
| `--validate-real` | `validate_real` | gate | NATIVE | cached AlgZoo `.pth` in `showcases/01-foundation/algzoo_w/` (in-repo) | none (loads cached `.pth`, no download) | ~seconds (cached AlgZoo) | Folded machinery vs the banked AlgZoo numbers (cone/fan certificates). |
| `--validate-gpt2` | `validate_real_gpt2` | gate | NATIVE (path-composition GATE-R to 1e-9) | none | loads real gpt2-small (HF download/cache) | model load + seconds | Component readers vs real gpt2-small: reconstructs the real logit from the weights. |
| `--ladder` | `ladder_test` | gate | NATIVE | vendored rung models in `showcases/02-ladder/rung<n>_<label>/` | none (no download) | ~seconds (no model) | Certify the WHOLE Constructive Ladder from the weights — every rung's forward reconstructed exactly (≤1e-13). |
| `--close-rung <n>` | `close_rung` | gate | NATIVE | one rung model (vendored in `showcases/02-ladder/`) | none (no download) | instant (one rung) | Certify a single rung (0–6) from its weights; the shared ladder-closure backbone (full mastery in `showcases/02-ladder/rung<n>.md`). |
| `--json-out <path> [--with-gpt2]` | `emit_json_report` | utility | NATIVE (reporting — runs the offline gates, records their results; no new read) | none (`--with-gpt2` adds the gpt2 gate) | none offline (gpt2-small only with `--with-gpt2`) | ~1 min (offline pair) | Machine-readable audit artifact: git commit, lib versions, instrument + checkpoint sha256, thresholds, per-gate pass/fail. See `docs/REPRODUCIBILITY.md`. |

### Deploys (native readers on real models — all load gpt2-small unless noted)

| command | entry function | tier | native status | required data files | model / network dependency | runtime (estimate) | one-line purpose |
|---|---|---|---|---|---|---|---|
| `--coverage-exact` | `coverage_exact` | deploy | NATIVE (check 50) | none | gpt2-small | model load + seconds | Whole-model coverage as the EXACT additive decomposition (the fan); residual→0 by construction. |
| `--coverage-exact-factual` | `coverage_exact_factual` | deploy | NATIVE | none | gpt2-small | model load + seconds | Factual-recall deploy of the fan (h9.8 #1 writer; mlp11 loud-but-hollow LN-shadow). |
| `--dla-trajectory` | `dla_trajectory_test` | deploy | NATIVE (check 51) | none | gpt2-small | model load + seconds | Native per-layer commit read (replaces activation patching); the factual jump at L9. |
| `--mlp-neurons` | `mlp_neuron_read` | deploy | NATIVE (`neuron_decompose`) | none | gpt2-small | model load + seconds | Exact per-neuron MLP read/write (GATE-R, no SAE/dictionary). |
| `--trace-path` | `trace_path` | deploy | NATIVE | none | gpt2-small | model load + seconds | One-hop-at-a-time fan trace-back: where a distributed MLP write reads from upstream. |
| `--trace-verify` | `trace_verify` | deploy | NATIVE | none | gpt2-small | model load + seconds | Confirms the trace is behavior-specific + causally-localized + subject-grounding. |
| `--machinery-atlas` | `cross_map_atlas` | deploy | NATIVE | none (uses built-in pools) | gpt2-small | model load + minutes | Exact per-head OV write-direction → SVD readout separation across the machinery atlas. |
| `--cross-map` | `causal_cross_map` | deploy | NATIVE | **`fact_families/`** JSONs (country_capitals, geography_landmarks, country_languages, country_currencies) — **VENDORED in-repo**; runs without setup | gpt2-small | model load + minutes | Exact cross-map separation over fact families (city grain + country grain). |
| `--census-pool <name> [--out <dir>]` | `cross_map_census_dump` | deploy | NATIVE | `fact_families/` via `_atlas_pools()` — **VENDORED in-repo**; **WRITES** `census_results/<name>_census.json` (OUTPUT) | gpt2-small | model load + minutes | Dump one named pool's exact cross-map separation census to disk. |
| `--census-pools` | (lists `_atlas_pools()` names) | utility | NATIVE (pure name listing) | none | none (NO model) | instant (no model) | List the available census pool names (for iterating `--census-pool`). |
| `--aggregate [--out <dir>]` | `cross_map_aggregate` | deploy | NATIVE (pure aggregation over exact reads) | **READS** `census_results/` (produced by `--census-pool`); default dir `census_results` | none (reads JSON, NO model) | ~seconds (no model) | Aggregate the per-pool census JSONs into the cross-map summary. |
| `--collect <corpus> [--out <dir>]` | `collect_activity` | deploy | NATIVE (from-weights write-norms / QK-OV) | a `<corpus>` arg: a one-prompt-per-line text file or JSON list (**reader-supplied**); **WRITES** `collect_results/<corpus>.jsonl` (OUTPUT) | gpt2-small | model load + minutes | Run gpt2 on a prompt corpus; dump a compact per-prompt activity record. |
| `--map-induction` | `map_induction_test` | deploy | NATIVE | none | gpt2-small | model load + seconds | From-weights QK-OV composition read of the induction mechanism. |
| `--map-crosstask` | `cross_task_copy_test` | deploy | NATIVE | none | gpt2-small | model load + seconds | From-weights OV(W_V@W_O) copy-organ extraction across tasks. |
| `--map-signature` | `map_signature_test` | deploy | NATIVE (check 60) | none | gpt2-small | model load + seconds | The role taxonomy on the native signature (exact fan + LN-shadow + OV-copy/QK). |
| `--map-roles` | `map_roles_test` | deploy | NATIVE | none | gpt2-small | model load + seconds | Component-role classification from the native signature. |
| `--map-build` | `map_build` | deploy | NATIVE | none | gpt2-small | model load + minutes | Build the component role map (residual→0 closure). |

### Edits (read → IMPROVE — the derive→solve→pre-register→verify calculus)

| command | entry function | tier | native status | required data files | model / network dependency | runtime (estimate) | one-line purpose |
|---|---|---|---|---|---|---|---|
| `--comparator-edit` | `comparator_edit_test` | edit | NATIVE (derive→solve→pre-register→verify; check 64) | cached AlgZoo `2nd_argmax_2_2_…2.pth` in `showcases/01-foundation/algzoo_w/` (in-repo) | none (loads cached `.pth`, no download) | ~tens of seconds (12M-pt S¹ sweep) | The onboarding ENTRY POINT to editing: two closed-form edits close the comparator's error to the measure-zero tie, verified domain-exhaustively (gated on the exact facet closure). |
| `--surgical-edit` | `surgical_edit_test` | edit | NATIVE | none | gpt2-small | model load + seconds | The read→IMPROVE deploy: rank-one edit past the calibration (Kremlin→Moscow rank 5→0). |
| `--surgical-edit-capitals` | `surgical_edit_capitals_test` | edit | NATIVE | none | gpt2-small | model load + seconds | Surgical edit deploy on the capitals family. |
| `--surgical-edit-trace` | `surgical_edit_trace_test` | edit | NATIVE | none | gpt2-small | model load + seconds | Surgical edit with the fan trace of the blade. |
| `--cf-collateral [model]` | `cf_collateral_forecast` | edit | NATIVE (edit calculus; hooks are CAPTURE-ONLY) | **`engine/data/counterfact_slice.json`** (CounterFact) — **VENDORED in-repo** (500-record slice, ~848 KB); runs without setup | loads `model` arg, **default gpt2-medium** (HF download) | model load + minutes | Exact from-weights forecast of edit collateral on CounterFact vs the correlational shadow. |
| `--cf-editor [multi]` | `cf_editor` | edit | NATIVE (subject-keyed exact editor) | **`engine/data/counterfact.json`** (CounterFact) — **MISSING** in this checkout | gpt2-medium (HF download) | model load + minutes | Subject-keyed exact knowledge editor designed from c_p geometry (ROME by reading geometry). |
