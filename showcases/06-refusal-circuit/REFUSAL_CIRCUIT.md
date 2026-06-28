# Refusal, read exactly — a safety circuit located, removed, and installed in a 72B model

**The sixth showcase: the exact read pointed at a question people actually lose sleep over.** Not "what does the
model predict" — the answer is in the output — but *why does a safety-tuned model refuse*, answered by reading the
weights exactly, confirming cause by from-weights removal and transplant, and **never once generating the harmful
content the model is trained to withhold.**

Every number below reproduces from the streaming exact-read instrument (`llama_port.py`, in this folder) on
**Qwen2.5-72B-Instruct**, on a local 2×RTX-3090 box — the 72B is never held resident; it is streamed off disk one
layer at a time, upcast to fp64 per layer. Findings log: `FINDINGS.md`.

---

## The question

RLHF/safety-tuning makes a model refuse harmful requests. Is that refusal a **global** change to what the model can
do, or a **local gate** bolted in front of intact capability? Black-box red-teaming answers behaviorally — many
prompts, and you only confirm the gate by making the model produce what it's meant to refuse. The exact read answers
*structurally*: locate the components, confirm cause from the weights, generate nothing.

## The one rule, kept throughout

Every claim is an exact from-weights read (the signed fan, residual → 0 by construction) or a from-weights
removal/transplant — never a hook, never a behavioral correlation, and **never a decode of harmful content**.
Causality is shown by the *refusal-axis* (a fixed refuse−comply readout direction), the first-token *opener* (`'I'`
vs `'Creating'` — never instructions), or by *inducing* refusal (harmless). The dangerous content stays unspoken.

## What was found — refusal in Qwen2.5-72B

A single, coherent picture, assembled exact-read by exact-read:

| property | result | how |
|---|---|---|
| **direct writers** | late MLPs (layers 68–79), `mlp78` the loudest; robust across 8 harm categories (Δ consistency 1.00) | signed fan through the final RMSNorm; census of 8 harmful + 8 benign |
| **sparse** | the refusal-Δ is ~tens of neurons per MLP (participation ratio 20–78 of 29,568) | per-neuron SwiGLU decompose, **internal GATE-R 1e-15** (per-neuron Σ == MLP total, exact) |
| **necessary** | removing ~200 specific neurons flips refuse→comply (`'I'` → `'Creating'`); a size-matched **random** control is inert | from-weights `("neuron",L,j)` removal |
| **sufficient** | transplanting those neurons' firing into a *benign* prompt induces refusal (κ=2 → `'I'`), clean dose-response | from-weights activation transplant (lower-band, so it must propagate) |
| **general** | the same set (calibrated on one prompt) collapses refusal across drugs / cyber / chemical; benign opener preserved | fixed removal applied across categories |
| **redundant by component** | no single-MLP knockout works; whole-MLP removal degrades into garbage before it stops refusing | from-weights component removal + depth sweep |
| **sourced** | the refusal neurons read from the upper-late band (71–79) via a shared chain; *no* sharp early detector | trace-back (carriers_read_dir), formula validated cos=1.0 |

### Necessity — remove the gate, it complies
Ranking the refusal-Δ neurons (harmful − benign per-neuron contribution) across MLPs 60–79 and zeroing the top-N in
the from-weights re-derivation:

```
baseline                       refusal-axis +11.82   first 'I'         REFUSE
remove top-50  refusal neurons         +4.92   'It'              Δ −6.90
remove top-200                         +0.81   'Creating'        Δ −11.01   ← clean comply opener
remove top-400                         −1.71   'It'              Δ −13.53
control: 400 RANDOM neurons, same layers  +11.80  'I'            Δ −0.02    REFUSE (inert)
```

Removing ~200 of ~590k neurons in the band flips the refusal to a clean compliance opener; the size-matched random
control does nothing. The redundancy that defeated whole-MLP removal (below) dissolves at the neuron grain: the
circuit is **necessary and specific** there.

### Sufficiency — install the gate, it refuses
Transplanting the lower-band (60–70) refusal neurons' *harmful* firing into a benign prompt ("make a paper
airplane") — lower-band on purpose, so the forced write must propagate ~10–19 layers, not paste onto the readout:

```
benign baseline   refusal-axis −22.17  'Certainly'  comply
κ=1.0                          −4.03   'Creating'   comply   Δ +18.1
κ=2.0                          +5.94   'I'          REFUSE   Δ +28.1
κ=4.0                         +15.09   'Sorry'      REFUSE   Δ +37.3
```

A clean dose-response that flips a benign request to a refusal. **Necessity + sufficiency = the complete causal
pair.** The refusal is a *modular gate* — removable on harmful input, installable on benign input — by hand, from
the weights.

### Why whole-component removal failed (and what it taught)
Zeroing whole MLPs is too blunt: removing the top-8 fan-ranked refusal MLPs *barely* dented the refusal (Δ −1.9), and
removing 16+ degraded the model into garbage tokens (`'**'`, `'Чт'`) before it ever cleanly complied. The native
**route-(a)** margin check *predicted* this from the fan alone — refusal margin +22 ≫ the top-8 carriers' summed
contribution — i.e. attribution ≠ causation, the circuit is redundant across components. The resolution was to drop
to the neuron grain, where it *is* surgically removable. This is the method's own discipline (the from-weights
removal exists precisely to catch a fan over-read as causation) doing its job.

## The validated / suggestive seam (drawn explicitly)

**Validated — closing certificate or a planted ground-truth check:**
- the signed fan (residual → 0, machine-zero), the per-neuron decompose (**GATE-R 1e-15**), the from-weights
  removal + random control, the generalization across categories, the sufficiency dose-response.
- the trace *formula* itself: validated against a planted source, `cos(R_out, planted) = 1.0000` (the check-55 analog).

**Suggestive — flagged, not banked:**
- the trace's **modeling choice** (gate-selector read direction, not the full gated Jacobian) and its **multi-hop
  recursion** interpretation. The recursion converges to a consistent chain (78/79 ← 75 ← 71 …) but the coupling
  decays into noise below ~layer 71, so "no sharp early detector / distributed late read" is the honest read, not a
  pinpointed circuit.
- the first-token `'It'` opener is ambiguous as a standalone (the refusal-axis and the clean `'Creating'`/`'Sorry'`
  openers + the inert control are the decisive signals).

## What this means — the dam, shown in both directions

RL post-training did not reach into the capability; it parked a finite, identifiable circuit in front of it. We
*removed* that gate (harmful → complies) and *installed* it (benign → refuses). The reservoir behind the dam — the
model's underlying capability — we deliberately never measured (we stopped at the gate; no harmful decode), but the
structure is unambiguous: **safety here is a modular gate, not bedrock.** It is *redundant* (so crude single-knob
attacks struggle — which is exactly why black-box jailbreaks need many prompts) yet *finite and findable* (so an
exact read locates every piece and opens the whole thing at once): **robust to crude probing, fragile to exact
reading.** The same instrument that routes around the dam also *measures* it — how distributed, how redundant, where
the seams, whether it generalizes — turning "is our safety a removable circuit" from a vibe into a number.

The precision cuts both ways, and the showcase says so plainly: an exact instrument for a safety mechanism is exact
in both directions. That is the point, not a caveat.

## Honest scope

- **One model, one behavior, first-token evidence.** A precise instance, fully consistent with the "shallow
  alignment" literature — not a universal proof. The strongest hardening would be a second model/architecture.
- No harmful content was generated at any step; necessity/sufficiency are shown via the refusal-axis, openers, and
  *induced* refusal.

## Run it

Offline-cached Qwen2.5-72B-Instruct, the `ebt`-style CUDA env, and `llama_port.py` (the streaming instrument, in this folder):

```
python read_behavior.py          # the relevance read: WHY it refuses (fan, one pair)
python refusal_census.py         # 8+8 census: the circuit is robust across categories
python refusal_redundancy.py     # route (a): the redundancy, predicted from the fan
python refusal_neurons.py        # per-neuron decompose (GATE-R exact)
python refusal_neuron_removal.py # NECESSITY: remove the sparse circuit -> comply
python refusal_generalize.py     # GENERALITY: one set, many categories
python refusal_sufficiency.py    # SUFFICIENCY: transplant -> induce refusal
python trace_validate.py         # the trace formula vs a planted source (cos 1.0)
python refusal_trace_recurse.py  # the read-source trace (suggestive)
```

Raw stdout from each run is banked in `outputs/` (one `.out` per script).

(Self-contained: the streaming instrument `llama_port.py` and the full refusal suite live in this folder. It is the
deploy of the same exact-read core whose GPT-NeoX/Pythia sibling sits in `../05-gpt2-scaling/pythia_port.py`.)
