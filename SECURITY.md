# Security & responsible use

ATLAS is a research instrument for **exact, from-weights interpretability** — reading and editing the internal computation of trained models directly from their parameters. It is built for defensive and scientific work: understanding what a model computes, and measuring its properties (including safety properties) precisely rather than by behavioral guesswork.

## Responsible use

One showcase — [`showcases/06-refusal-circuit/`](showcases/06-refusal-circuit/) — locates a safety-tuned model's refusal as an internal circuit and shows it is necessary and sufficient, including removing and installing it, **entirely from the weights and without generating any harmful content.** It is published as defensive interpretability: it *measures* how robust a safety mechanism is — a known "shallow alignment" question — with a method that is more precise, and far less reliant on eliciting harmful output, than black-box red-teaming. The same exactness that can route around a safety circuit is what lets you measure it: how distributed it is, how redundant, where the seams are, whether it generalizes.

We ask that you use ATLAS in that spirit:

- for interpretability and safety research;
- in compliance with the licenses and terms of any models you read, and the laws that apply to you;
- **not** to produce, facilitate, or distribute the harm a model is trained to refuse.

## Reporting a concern

If you find a security issue in this code, or a safety concern with how the method is presented or could be misused, please report it privately first — use GitHub's **"Report a vulnerability"** (the repository's *Security* tab) or open an issue if it is not sensitive. We will respond and address it before any public disclosure.
