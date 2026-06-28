# GPT-2 real-model reads

The method does not change with the model. The same procedure that reconstructs a hand-enumerable ReLU network exactly runs on GPT-2 — the limit is cost, not possibility. Four reads on stock GPT-2 (small unless noted), each computing exactly where the field approximates. Every number reproduces from the command shown; the deeper per-neuron GELU reads are written up in `findings/`.

## 1. Factual recall is composition, not lookup

GPT-2 does not answer *"The Eiffel Tower is located in the city of ___"* by reading a stored fact — it **composes** the answer from a small reusable circuit. Read on the discriminating direction (Paris − Rome), the signed fan names the carrier directly: **h9.8 is the #1 writer, +0.833** — the landmark→region router — with the contributions summing to the logit (residual **3.6e-6 → 0**). The loud component by naive attribution, mlp11 (**+1.26**, magnitude rank 3 of 170), is a hollow impostor: its LN-shadow factor is **0.55**, roughly half of it divided back out by the final LayerNorm. Locate by attribution and you finger the shadow; the signed fan names the real carrier with no ablation.

Worked end to end in **`WALKTHROUGH.md`**. Run: `python exact_atlas.py --coverage-exact-factual`.

## 2. The surgical blade edit — understanding *is* manipulation

The bar for "understood" is control: derive an edit in closed form, predict the exact post-edit behavior *before* touching a weight, apply it, watch prediction meet outcome — no search.

- **The failure (read, not guessed).** *"The Kremlin is in the city of ___"* ranks the answer *Moscow* only **5th** — the region signal (h9.8) is there but overridden by the late LM-calibration tail.
- **The blade.** The part of the Kremlin subject's key that is *unique to it*, orthogonalized against every other subject (`orthogonal_blade`) — an edit keyed to it is **surgical by construction**: other subjects are orthogonal, so it cannot ring them.
- **The value, solved.** The readout is a closed form of the residual, so the minimal scale that makes *Moscow* the argmax — through the *full* final LayerNorm, σ-inflation and all — is **computed from the captured residual, with no model run**: s = **2.5**. Predicted before the weight moves.
- **The edit + the outcome** (a rank-one update on mlp11's down-projection, which writes straight to the readout so the calibration tail cannot compensate):

| | Kremlin → Moscow | the 6 held-out facts | general text (LM loss) |
|---|---|---|---|
| before | rank **5** | Paris 0, Berlin 0, Sydney 0, Rome 4, Athens 16, London 6 | 4.3556 |
| after | rank **0** | *identical* — 0, 0, 0, 4, 16, 6 | 4.3558 (**Δ +0.00018**) |

No optimization, no ripple hunt: the non-interference is *engineered* by the orthogonal key, and the value is *solved*, not searched. This is "ROME done right" — the field optimizes a key/value and *hopes* the ripple is small; here the key **is** the blade and the value is the exact inverse.

- **Scope.** The zero ripple is exact on the *orthogonalized* set (those six held-out facts were the orthogonalization sample), and bounded (+0.00018) on general text — not zero everywhere. *How far* an edit ripples beyond its blade is itself an exact, pre-edit-computable quantity — read #3 forecasts it to the digit.

Run: `python exact_atlas.py --surgical-edit`.

## 3. Editing's collateral, forecast exactly

The same calculus that fixes a fact forecasts its **collateral** — the push the edit lands on every *other* fact — exactly, and before the edit. On CounterFact (gpt2-medium, N=60, 300 pairs) the exact-fan forecast matches the empirical collateral to **corr +1.0000** (mean |pred − emp| = **0.0000**; the ln_f reconstruction gate closes at 7.4e-05), while the correlational proxy — the scalar push alone — reaches only **corr +0.66**. Editing *"the mother tongue of Danielle Darrieux"* → *English*, the fan calls each neighbor's push to the digit: Raymond Barre **+0.47 = +0.47**, Léon Blum **+0.48 = +0.48**, Montesquieu +0.43 = +0.43. Every side-effect is computed, not discovered after.

Run: `python exact_atlas.py --cf-collateral`.

## 4. The GELU MLP, read per-neuron — no dictionary

The field reaches for sparse autoencoders to read an MLP's neurons; the fan reads them exactly. An MLP's contribution to a behavior splits across its neurons through the final LayerNorm with the residual closing to zero (GATE-R), **per input, with no learned dictionary** — so the SAE's superposition and reconstruction-loss problems do not arise. The write is a **spray**: mlp8 contributes **+1.127** to (Paris − mean), distributed across ~1600 of 3072 neurons (participation ratio 297). But a spray is more data to decompose, not a wall — the same read traces it one hop at a time back to its source. The attention pathway is the clean router (h9.8 +0.83, h10.0 +0.47, h8.11 +0.46); the distributed MLP stack grounds, hop by hop, at the subject token (mlp0). Each hop is an exact contribution, not a fitted feature.

Runs: `python exact_atlas.py --mlp-neurons` · `--trace-path`.

---

Each read is deterministic — the numbers reproduce exactly.
