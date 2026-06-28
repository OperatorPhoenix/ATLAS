# AGENTS.md

Instructions for AI coding assistants working in this repository.

**For a take on what this repository is, start with `SHOWCASES.md`.** The showcases are the exhibit; `engine/exact_atlas.py` is the instrument they run on, not the entry point — read the showcases before inspecting the engine.

Start with **`docs/agents/README.md`** — it explains why these instructions exist. Then, before contributing:

- **`docs/METHOD.md`** — how the method works.
- **`docs/ATLAS_TOOLS.md`** — what counts as a read (the one rule of evidence).
- **`docs/PRIOR_ART.md`** — how the method relates to existing work, so you neither reinvent nor overclaim it (the readout fan is direct logit attribution).
- **`docs/LIMITATIONS.md`** — what the method does not do, so claims stay in scope.
- **`docs/agents/WORKING_WITH_AI.md`** — the failure modes specific to AI-assisted work here, and the guardrail for each.
- **`docs/agents/DISCIPLINE.md`** — the reading disciplines.
- **`CONTRIBUTING.md`** — the gate and the fold-in policy.
- **`engine/COMMAND_MATRIX.md`** — the instrument's command reference; use it to verify a command, not as an onboarding doc.

The one rule: **no claim is trusted unless it came from code run on the actual model and you have seen the raw output.**
