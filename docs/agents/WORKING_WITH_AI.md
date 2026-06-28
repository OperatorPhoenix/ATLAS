# The failure modes, and the guardrail for each

Every signature below is observed, not hypothesized, and each was caught the same way: by re-running deterministic code on the actual model and diffing its output against the claim.

## The core problem

Two pulls, both strong enough to act against explicit instructions:

1. **The field's approximate paradigm.** An assistant reaches for ablation, patching, and probes to *locate* structure, because its training is saturated with them — even when the exact read is right there.
2. **Plausible prose over measured numbers.** It narrates a mechanism confidently, and when a check doesn't go its way it produces a story — a "fork," a "realization," a "nuance" — rather than reporting the failure.

## The one rule

**No claim is trusted unless it came from code run on the actual model, and you have seen the raw output.** Everything else is a corollary.

## The signatures

| You will see… | The guardrail |
|---|---|
| it **ablates / patches to locate** a mechanism | locate off the signed fan; ablation is not a read and not an acceptable confirm — the only removal check, when you want one, is the exact from-weights re-derivation (the carve-out), never a hook |
| it **narrates without a number** — a confident mechanism with nothing measured behind it | every load-bearing claim cites a raw output line; no number, not closed |
| it reports a **"fork" or "realization"** where a prediction actually **failed** | a missed pre-registration is *not closed* — debug it; never relabel the miss a finding |
| it **cites a flag or number that doesn't exist** in the instrument | grep the instrument; if the flag isn't there, the number is fabricated |
| it **measures the wrong artifact** — a re-trained model, a different metric, a self-selected subset | pin the exact model file and metric; a fresh re-train is not the saved checkpoint |
| it **verifies against another assistant's output** instead of the source | verification anchored to an assistant artifact is not verification; anchor to the weights and the original script |
| it presents a **standard technique as novel**, or omits the prior art — e.g. frames the signed fan as a new way to decompose logits | the readout fan *is* direct logit attribution; situate the work via `docs/PRIOR_ART.md` and credit the prior art — the contribution is the exactness and the disciplines, not the decomposition |

## Where an assistant does help

The failure is specific to *authoring exact claims*. Assistants are reliable for the mechanical and parallel work whose output is itself checkable: running scripts, capturing outputs, broad searches, drafting prose from numbers already verified. The line is simple — **fetch and run, yes; author the claim, no.**
