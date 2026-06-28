# findings — validated model reads

Deeper exact-read write-ups that support the showcases (`SHOWCASES.md`). Each reproduces on command via the native `engine/exact_atlas.py` deploys and is authored from raw output.

- `gelu_mlp_exact_mean.md` — the GELU MLP per-neuron **mean**, machine-exact from the weights (the moment grain).
- `gelu_mlp_path_trace.md` — the GELU MLP exact **per-neuron decomposition** (no dictionary) and the distributed-write **path trace**, grounded at the subject (the functional grain).
