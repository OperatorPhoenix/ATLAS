# Working with AI assistants in this repo

These documents are operating instructions for AI coding assistants working on ATLAS. If you're a human reader, you can skip them — they don't describe the method (that's `docs/METHOD.md` and `docs/ATLAS_TOOLS.md`). They exist because of a specific, reproducible problem with AI-assisted work on this codebase.

Current frontier models are trained on a corpus saturated with the field's approximate interpretability paradigm — ablation, patching, probes, dictionary learning — and with producing fluent explanations. Pointed at this repo, they drift back to that paradigm to "locate" structure, and they narrate confident mechanisms with nothing measured behind them — both *against explicit instructions*, because the pull is in the weights. The wrong output is fluent: it looks exactly like the right output.

So these docs hold an assistant to the method the repo actually uses:

- **`WORKING_WITH_AI.md`** — the failure modes, observed rather than hypothesized, and the guardrail for each.
- **`DISCIPLINE.md`** — the reading disciplines that keep a read honest.

The one rule under all of it: **no claim is trusted unless it came from code run on the actual model and the raw output was seen.** Treat any sentence with a number in it as a hypothesis until it's been checked against a raw output — including your own.
