# AlgZoo checkpoints

The `.pth` files here are bias-free ReLU-RNN checkpoints from **AlgZoo** — the Alignment Research
Center's collection of small uninterpreted models (`2nd_argmax`, `argmedian`, `longest_cycle`, …)
and its "mechanistically estimate the accuracy" challenge. They are vendored so Showcase 1
(`exact_atlas.py --validate-real`, `m22_exact_fan.py`, `m16_boundary_margin.py`,
`argmedian_target_rank.py`) runs with no download.

## Source & license

AlgZoo, Alignment Research Center — <https://github.com/alignment-research-center/alg-zoo>
(public checkpoints at `gs://arc-ml-public/alg/zoo`). Distributed under the **MIT-0** license, which
permits redistribution without conditions. The task definitions, published accuracies, and the
accuracy challenge are ARC's; full citation in `docs/PRIOR_ART.md`. These checkpoints are the
substrate the showcase reads — the reads, certificates, and geometry are this repository's.
