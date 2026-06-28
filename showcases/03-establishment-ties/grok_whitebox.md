# Grok (a+b mod 113) — native white-box, characterized and corrected

*First off-ladder establishment-tie at rung-6 grade: a real trained model with a surprising solution — the Fourier/
trig-identity circuit it found on its own — read and corrected with the native-exact readers, not the field's FFT/fit
toolkit. The test the ladder couldn't run: read a solution we didn't author.*

## The model
GPT2-shaped 1L/4H/d128, untied, vocab 114, input `[a,b,"="]`, read pos 2; grokked (test 0.9995, memorize→generalize→
weight-decay-cleanup), Fourier-sparse embeddings (key freqs 10/41/45/38/36/15…). `grok/train.py` (save the late
cleanup checkpoint, not the first generalized one). `grok/grok_model.pt` / `grok/grok_spec.json`.

## GOAL 1 — native-exact characterization (the establishment-tie) — `grok/native.py`
- **from-weights forward == model: 1.47e-14** (the rung-6 certify pattern, 1 layer) — exact reconstruction.
- **the component fan** (`account`, via `native_compiler.py grok`; e.g. a=50 b=58): **mlp0 is the dominant
  answer-writer (+9.84)**, a concentrated per-neuron sum, GATE-R closing; the attention heads are smaller mixed-sign
  routers (|·| ≲ 1.1); fan residual ~2e-15 (machine-zero by construction).
- **`neuron_decompose`**: GATE-R closes 20/20; the answer is a **concentrated exact per-neuron sum** (~74 of 512, PR≈36).
- **EXACT 3D-FFT** of L[a,b,c] (Parseval, residual=0 BY CONSTRUCTION — NOT a fit): **0.808 of logit power on the
  cos(w(a+b−c)) modes**, 0.879 on the (a+b)-diagonal, **0.121 off-diagonal named exactly** = the incomplete-grok cost
  (a STRUCTURAL share, not a decomposition residual — don't "close" it).
- ⚠ METHOD: a first pass used the FIELD toolkit (FFT-embeddings / lstsq-logit-formula-R² / 2D-FFT-neuron-power) —
  that's re-running Nanda's analysis, not the native read. The native readers give the same numbers but exactly +
  closing, and the field lens had manufactured a false "products are weak."

## GOAL 2 — correct the 7 errors, native white-box fan trace — `grok/fan{,2,4}.py`
THE method: the output classes are the fan blades. (1) specify the EXACT sparse output correction (boost correct over
wrong ONLY on the 7 error inputs, zero change on the 12,762 correct); (2) trace it back upwards, **each error only as
deep as it needs**:
- **Readout** (`fan.py`): ΔU = lstsq(LNF, sparse_dL) → **4/7**, 0 collateral.
- **MLP c_proj** (`fan2.py`): desired Δlogit → exact Δr = pinv(U)·dl·σ/gf → lstsq(hidden, sparse Δr) → **+2 (6/7)**, 0 collateral.
  *(Use the ORIGINAL U for the pinv — the residual writes toward the original answer direction; the 67%-of-norm readout
  edit distorts U, so pinv(U_post) breaks it.)*
- **Last (a=b=54, margin 2.151)** (`fan4.py`): NOT a downstream patch — the fan **located the origin h0.0** (its DLA flips
  −2.22 vs +1.67 in a correct case; mlp0 collapses +6.16→+0.75 reading h0.0's broken output). Edit only **head-0's columns**
  of attn.c_proj (where the fan proves a=b=54 is *distinct* — the full-AH lstsq collateral'd 9 because a=b=54 is
  collinear in the 128-dim concat; head-0 slice → 2; **minimal boost** (no overshoot) → **0**). **7/7, acc 1.000000, 0 collateral.**

## The crystallized principle
A sparse output target traced back exactly, **minimal-depth per error** — white-box, every change understood. NOT a
global reshape, NOT gradient (which reaches 1.000 with a 2.3× readout rewrite = brute force, no understanding), NOT a
collapsing per-error blade (saturated space). **The native exact read is the locate, never an ablation.** The two
field-drifts this stretch (FFT/fit characterization; full-AH lstsq force) were both caught by the same native move:
**read first** (the exact fan / decomposition), which locates the fix directly.

## Why it matters
The method recovered AND surgically corrected a real, non-obvious, trained circuit native-exact, with an answer key to
catch frame errors — de-risking the GPT-2 jump to a *scale-only* bisection. Artifacts in `showcases/03-establishment-ties/grok/`.
