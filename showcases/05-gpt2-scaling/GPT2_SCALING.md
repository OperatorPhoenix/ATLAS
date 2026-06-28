# GPT-2 scaling — the exact certificates hold from 124M to 1.5B

The program's three exact certificates — the **read**, the **edit**, and the **collateral** forecast — close at every size of the real GPT-2 family (small 124M, medium 355M, xl 1.5B). Where an approximate proxy is run alongside, it degrades with scale while the exact read does not: exactness matters *more* at scale, not less.

> Setup: `pip install -e .` once from the repo root (makes the engine importable), then run the commands below from `showcases/05-gpt2-scaling/`.

## The read certificate

The whole forward pass, re-derived from the weights, matches the model to machine precision, and the signed fan sums to the logit by construction:

| size | L × h × d | substrate certify | fan residual |
|---|---|---|---|
| gpt2 | 12 × 12 × 768 | 6.5e-13 | 7.3e-14 |
| gpt2-medium | 24 × 16 × 1024 | 2.0e-12 | 7.1e-14 |
| gpt2-xl | 48 × 25 × 1600 | 1.1e-13 | 2.7e-15 |

`cd showcases/05-gpt2-scaling && python scale_gates.py --all`

## The edit certificate

The edit calculus forecasts the post-edit logit exactly, before applying it — derived and solved, not searched. The edited fact (Kremlin → Moscow) is a vehicle; the certificate is pred == actual:

| size | target rank before → after | max\|pred − actual\| | general-text Δloss |
|---|---|---|---|
| gpt2 | 5 → 0 | 1.3e-13 | +0.00018 |
| gpt2-medium | 2 → 0 | 9.9e-14 | −0.00040 |
| gpt2-xl | 2 → 0 | 3.4e-14 | +0.00015 |

`python geo_edit.py --all`

## The collateral certificate

On the CounterFact benchmark (N = 30 edits, ~150 neighbour probes per size), the exact from-weights forecast of an edit's collateral matches the empirical applied edit, while the correlational proxy is loose and worsens with scale:

| size | exact-fan corr | correlational-proxy corr |
|---|---|---|
| gpt2 | 1.0000 | 0.73 |
| gpt2-medium | 1.0000 | 0.71 |
| gpt2-xl | 1.0000 | 0.58 |

`python cf_scale.py --hf-model {gpt2,gpt2-medium,gpt2-xl}`

## Not an artifact of this code, nor specific to GPT-2

An independent re-implementation — written from scratch, sharing no code with the instrument — reproduces the keystone read at every size: the from-weights certify closes (≤ 2e-12), the signed fan sums to the logit (residual ≤ 1e-13), and the reconstructed logit-difference matches the banked value to the digit, across factual / IOI / geography at 124M, 355M, and 1.5B.

And the read is not GPT-2-specific. The whole forward of a different architecture — GPT-NeoX/Pythia (rotary position embeddings, the parallel attention+MLP residual, erf-GELU) — re-derives from its weights (substrate certify ~1e-11) and its signed fan closes (residual ~1e-13). The certificate is a property of the model and the method, not of one implementation or one architecture.

## What this is

Instrument calibration at scale. Each test has a ground-truth answer key — the model's own forward pass, or its empirical edit response — and the certificates are size-independent identities and closed forms, so they hold independent of scale. It makes no claim about GPT-2's internal organization; it shows the exact reads, edits, and forecasts stay exact as the model grows.
