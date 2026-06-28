# `engine/data/` — CounterFact benchmark data

This directory holds the **CounterFact** benchmark data consumed by the native edit
commands in `engine/exact_atlas.py`. The **small slice is vendored** in this repo;
the **full** benchmark is an external public download.

## What lives here

| file | required by | status | what it is |
|---|---|---|---|
| `counterfact_slice.json` | `--cf-collateral` | **VENDORED (in this repo)** | a 500-record slice of CounterFact — `--cf-collateral` runs **out of the box**, no external fetch |
| `counterfact.json` | `--cf-editor` | **NOT vendored (external)** | the **full** CounterFact benchmark — the reader must obtain + place it here |

No other instrument needs this directory. The white-box reads (`--self-test`,
`--validate-real`, `--validate-gpt2`, `--coverage-exact`, `--dla-trajectory`,
`--cross-map`, `--machinery-atlas`, the census/atlas pools, etc.) run without it.

## The vendored slice — `counterfact_slice.json`

A 500-record slice (**~848 KB**, 865,231 bytes) is committed here so `--cf-collateral`
runs without any setup. It is small enough to vendor and not a meaningful fraction of the
full benchmark, so it lives in-repo for convenience.

## How to get the full benchmark — `counterfact.json`

The full file is **not** vendored (it is large public data, not part of this repo's
contribution). `--cf-editor` requires it. Obtain the **CounterFact** benchmark from the
ROME project (Meng et al., 2022, *Locating and Editing Factual Associations in GPT*):

- Paper: <https://arxiv.org/abs/2202.05262>
- Project / data: <https://rome.baulab.info/> · <https://github.com/kmeng01/rome>

Then place the full file here as `engine/data/counterfact.json`.

The code resolves both paths script-relative (`os.path.dirname(__file__)/data/...`), so
the commands run from any working directory.

## License & attribution

The CounterFact benchmark is from the ROME project (Meng et al., 2022, *Locating and Editing
Factual Associations in GPT*), distributed under the **MIT License**
(<https://github.com/kmeng01/rome>), which permits redistribution provided the license notice is
retained. The vendored `counterfact_slice.json` is a 500-record subset included under those terms;
the full benchmark and its license are at the links above.
