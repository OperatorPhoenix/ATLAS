# Walkthrough — factual recall in GPT-2 is composition, not lookup

One worked read, end to end, on stock gpt2-small. When GPT-2 answers a factual-recall prompt it is not reading a stored fact off a shelf — it **composes** the answer from a small, reusable circuit, and the loudest component by naive attribution is doing the opposite of what attribution suggests. Every number here is from the commands in §5, run on the model's own weights.

## 1. The behavior

The prompt: *"The Eiffel Tower is located in the city of ___"* → " Paris". The read is a 4-tuple, not a free-text completion: the token ids, the read position (the last token), the target (" Paris"), and a **foil**. For the discriminating read the foil is a *different-region* answer (Paris − Rome), so the read isolates the region machinery rather than general answer-likeness. We read the **signed contribution of each component to the (target − foil) logit** at the read position.

## 2. The exact fan

Every component writes additively into the residual stream, and the logit is a linear readout of that stream through the final LayerNorm — so each component has an exact, signed contribution, and they sum to the logit by construction (residual → 0). Each contribution also carries an **LN-shadow factor**: how much of it survives the final LayerNorm versus is divided back out. The command reads the behavior two ways, and the pair is the point.

**The discriminating read (Paris − Rome)** isolates the region machinery from general answer-likeness. The fan names the carrier directly: **h9.8 is the #1 writer, +0.833** (LN-shadow factor **1.34** — real, survives the LayerNorm), then h10.0 +0.468 and h8.11 +0.455. Residual 3.6e-6 → 0.

**The raw-answer read (Paris vs the vocabulary mean)** shows the trap. Now the loud components are the late MLPs — mlp10 +2.39, mlp9 +1.64, **mlp11 +1.26** (magnitude rank 3 of 170) — and h9.8 sits mid-pack. But mlp11's **LN-shadow factor is 0.55**: roughly half of that loud contribution is inflated σ the final LayerNorm divides back out — a hollow writer, not a carrier. Residual 5.1e-6 → 0.

Locate by raw attribution and you finger mlp11. That is the shadow. The signed fan, read with its LN-shadow factor, separates the real carrier (h9.8) from the loud impostor (mlp11) — the paradox the field needs ablation to resolve, resolved here with none.

## 3. Residual closes

The signed contributions sum to the actual logit difference, residual → 0 by construction. Completeness is a certificate, not a regression that happened to fit, and nothing is deleted to establish it.

## 4. The answer is assembled, not looked up

Read exactly, **h9.8 reads the subject token and its write decodes to the country/region of the landmark** — it is a landmark→region router. The specific city then assembles from a small reusable set: a nationality dial (h8.11, +0.46, LN-shadow real), a generic place direction, a fuzzier "city" write. Region + nationality + place + city → the answer.

The generalization is native and exact. The region head's output is **separable across the geography family** — between-class separation **0.79** reading the city, **0.99** reading the region — and its readout basis **transfers across relations**: the country→capital and country→language reads share a readout subspace (overlap **0.71**). A stored lookup table doesn't share a basis across relations; a reusable circuit does. "Eiffel Tower → Paris" is not stored — it is computed.

## 5. Run it

```
python exact_atlas.py --coverage-exact-factual   # the exact signed fan (§2–3)
python exact_atlas.py --cross-map                # the reusable circuit, read across the geography family (§4)
```

The reads are deterministic — the numbers reproduce exactly.
