# Contributing

## Before you touch anything

Read `docs/METHOD.md` (what the method is), `docs/ATLAS_TOOLS.md` (what counts as a read), and the `docs/agents/` docs (the reading disciplines, and — if you're an AI assistant — the failure modes that apply to you). The method is unusually easy to do *fluently wrong*; the disciplines are why the results hold.

## License

The code in this repository is licensed under the **GNU Affero General Public License v3.0** (see `LICENSE`); the prose and documentation under **Creative Commons Attribution-ShareAlike 4.0** (CC-BY-SA-4.0, see `LICENSE-docs.txt`). Both are copyleft / share-alike by design: derivatives must stay open, so the method cannot be enclosed or have others' right to use it cut off.

## Contributions

Maintainers review and approve contributions before merge. By submitting a contribution, you agree it is licensed under the project's terms **and you grant the maintainer the right to relicense it** — including under different (e.g. more permissive) terms in the future. This keeps the project's licensing future under the maintainer's control: notably, the option to relax the terms later as the landscape becomes clearer.

## One instrument

All new engine code goes in `engine/` and folds into `exact_atlas.py` once its `--self-test` passes on planted ground truth — never a sibling script (per-showcase scripts live in their `showcases/NN-*/` folder). The instrument grows by absorption, and `--self-test` must be green before and after any change.

## The bar for a claim

No number reaches a document without a command that reproduces it. A capability is not a result until its self-test passes; a real-model read is not banked until its raw output has been seen and checked against the claim. It is the same rule the method holds itself to, applied to the docs.
