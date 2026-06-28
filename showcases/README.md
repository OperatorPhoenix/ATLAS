# Showcases

The six showcases are the exhibit of this repository — each a self-contained demonstration of the exact-read method, traced from ground-truth networks, up through GPT-2 at scale, to an exact read of a *safety* behavior in a 72B model.

**Start with the guided tour in [`../SHOWCASES.md`](../SHOWCASES.md)**, which links each showcase to the one command that reproduces its headline result.

| folder | what it demonstrates |
|---|---|
| `01-foundation/` | the method is exact, not approximate, where the answer is independently checkable |
| `02-ladder/` | *the showpiece* — a model grown one capability at a time, each step read exactly |
| `03-establishment-ties/` | recovering published circuits (grokking, Tracr) before reading a novel one |
| `04-gpt2-reads/` | the method on GPT-2: factual recall as composition, surgical edits, per-neuron reads |
| `05-gpt2-scaling/` | the read, edit, and collateral certificates hold from 124M to 1.5B |
| `06-refusal-circuit/` | the method on a safety behavior at 72B: refusal located as a sparse neuron circuit, shown necessary *and* sufficient, removed *and* installed — from the weights, no harmful content |

The shared instrument the showcases run on lives in [`../engine/`](../engine/) — the tool, not the exhibit.
