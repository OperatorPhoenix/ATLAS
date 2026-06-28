# The GELU MLP, traced — exact per-neuron reading and the distributed write

GPT-2's MLPs are the hardest component to decompose, and the field's main tool there is a sparse autoencoder: a learned, lossy dictionary of the hidden layer. The native read needs no dictionary — it is exact, per-input, and honest about how distributed the computation actually is.

## The per-neuron read is exact — and it sprays

`exact_atlas.py --mlp-neurons` decomposes a GELU MLP's contribution to a behavior into its exact per-neuron contributions: each neuron's is `act[j] · (W_out[j,:] through the final LayerNorm onto the behavior direction)`, and they sum to the MLP's total contribution — residual → 0 by construction, per input, with no learned dictionary and no reconstruction loss (so the superposition problem does not arise). On "The Eiffel Tower is located in the city of" → " Paris", the per-neuron reconstruction equals the MLP write exactly: **mlp8 +1.127, mlp10 +2.389** (GATE-R).

The behavioral contribution is **distributed**: ~1,500–1,600 of 3,072 neurons carry 90% of the write (participation ratio ~300–350). On this behavior the GELU MLP is genuinely high-participation — not a few-neuron story. The exact read says so; a sparse dictionary would impose sparsity and hide it.

## A distributed write is a path, not a wall

The static read- and write-weight bases do not factor the spray (carrier rank ≈ a random control). The structure lives in the **realized-input** basis — what actually drove the neurons on this input. `--trace-path` follows the behavior's exact path through the residual stream (a component's contribution is `w · v_d` onto the fixed behavior direction `v_d`), recursing from the top MLP writer down to its source. The factual write resolves into **two exact pathways, both grounding at the subject token**:

- **a clean attention pathway** through the region-router: h9.8 +0.83, h10.0 +0.47, h8.11 +0.46;
- **a distributed MLP stack:** mlp11 ← mlp10 ← mlp9 ← mlp7 ← mlp3 / mlp0 ← the layer-0 subject heads (h0.1, h0.2, h0.8), with the router also feeding the late stack (mlp10 ← h9.8). The path grounds at mlp0 — subject reinjection — i.e. the subject token.

A spray is more to decompose, not a wall.

## The verification

`--trace-verify` tests the trace by **exact from-weights removal** (`recon_forward` re-derives the forward pass with a component's write zeroed — deterministic, no hook), rather than trusting it:

- **Behavior-specific.** Factual recall grounds through h9.8 (+0.83); IOI (Mary vs John) grounds through h9.6 (+1.16). Different behaviors route through different machinery, so the tracer tracks the behavior, not generic early content.
- **Causally localized.** Removing a predicted driver moves mlp10's answer contribution (clean +0.190) by mean |Δ| **0.177**, far above a low-upstream control (0.060); a downstream control is exactly **0.000** (layer order).
- **Subject grounding is causally necessary.** Removing mlp0 (subject reinjection) shifts mlp10's contribution by +0.098 — the path grounds at a causally-necessary source, not a trivial one.
- **The signed edges are compensatory.** Removing the intermediate drivers *raises* mlp10 (the redundancy / suppression-release dynamic: remove a writer, the backups over-produce). So the per-hop linear sign is the *intended* contribution, not the net causal effect — the trace is verified for path topology and subject grounding, and signed edge magnitudes between redundant MLPs are confirmed by exact removal, not read off the linear hop.

## What this is

The exact read survives a real GELU MLP at the functional grain: an exact, per-input, dictionary-free per-neuron decomposition, honest about distribution, with the distributed write fully traced to a causally-necessary subject grounding through a redundant MLP stack. The companion moment-grain read — the per-neuron mean, machine-exact from the weights — is in `gelu_mlp_exact_mean.md`.

Reproduce: `exact_atlas.py --mlp-neurons | --trace-path | --trace-verify` (native; self-test checks 53–55).
