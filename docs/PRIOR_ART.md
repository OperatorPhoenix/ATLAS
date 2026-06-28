# Prior art and related work

Where ATLAS's reads sit relative to existing interpretability methods, and which techniques it builds on.

## Direct logit attribution and the residual-stream decomposition

The central read — every component writes additively into the residual stream, the logit is a linear readout of that
stream through the final LayerNorm, so each component has a signed contribution to a given logit and those
contributions sum to it — is the residual-stream decomposition and **direct logit attribution (DLA)**:

- nostalgebraist, *interpreting GPT: the logit lens* (2020) — read intermediate residual states through the final
  LayerNorm and unembedding.
- Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) — the residual stream as a sum of
  component outputs with a linear readout; virtual weights / path expansion; query/key/value composition.
- TransformerLens (Nanda et al.) — `decompose_resid`, `stack_head_results`, and `logit_attrs` compute this
  per-component decomposition directly, with LayerNorm-freezing as the standard step; the IOI analysis
  (Wang et al., *Interpretability in the Wild*, 2022) uses DLA throughout.

The **readout fan** — ATLAS's per-component decomposition of an output logit — is this attribution; the atom it is
built from is named accordingly (`dla_dir_through_lnf`, `((write − mean(write)) · γ/σ) · d`). The equivalence is
scoped to that target: "fan" in ATLAS also names objects that are *not* logit attribution — the **verdict fan** of the
geometry reads (accuracy as a solid-angle sum over a network's activation regions; see the piecewise-linear lineage
below) and signed decompositions aimed at a non-logit target (e.g. an attention-pattern contrast). Those share the
technique — an exact signed additive decomposition — but not the target, and are not DLA. Its exactness — the residual summing to the logit
difference with nothing left over — is a property of frozen-LayerNorm DLA when the scale is held at the actual
forward pass's value: for a fixed input, centering and dividing by the single final-layer scale are linear, so the
contributions sum to the logit difference by construction.

## What ATLAS does with it

- **LayerNorm exactly, per input, with a faithfulness characterization.** ATLAS computes both the LayerNorm-frozen
  (additive) contribution and the LayerNorm-recomputed (causal) effect of each write, and relates their gap to the
  fraction of the write surviving the final LayerNorm and to its relative magnitude — i.e. when the additive read
  equals the causal effect and when it overstates.
- **Recursion along the linear paths, with the nonlinear boundary named.** The decomposition is extended inward where
  the structure remains linear — the value/OV paths (path expansion), the per-neuron MLP output, per-source OV with
  the attention pattern held fixed. The softmax (attention-pattern formation) and the MLP activation are the limit of
  additive decomposition: a component's output is not an additive function of its input's parts, so no additive
  decomposition crosses them.
- **An exact causal account past that boundary, from the weights.** Where the additive decomposition stops, ATLAS
  recomputes the whole forward with a component's write set to zero (deterministic, from the weights, no hook) to
  obtain its exact causal effect. This is an exact counterpart to attribution patching (Nanda, 2023) and edge
  attribution patching (Syed, Rager, Conmy, 2023), which estimate everywhere-attribution by linearizing through the
  nonlinearities.
- **From-weights re-derivation as the substrate.** ATLAS recomputes the whole forward from the raw weights in float64
  and certifies it against the model, rather than reading cached activations through a framework. This supports a
  streaming exact read of a model too large to hold resident.

## Related methods in other lines

- **Model editing.** ROME and MEMIT (Meng et al., 2022) locate and edit factual associations with rank-one updates.
  ATLAS's surgical edit is rank-one and subject-keyed in the same spirit; it forecasts the post-edit logit and loss in
  closed form and verifies prediction against outcome, rather than optimizing until the behavior changes.
- **Piecewise-linear / spline analysis of networks.** The geometric reads (accuracy as a solid angle, the chart-sum,
  per-neuron statistics over linear regions) follow the analysis of linear regions (Montúfar et al., 2014; Hanin &
  Rolnick) and spline theory (Balestriero & Baraniuk, 2018), applied to exact statistics of small trained networks.
- **Sparse dictionaries / SAEs.** Dictionary-learning approaches (Cunningham et al.; Bricken et al., 2023) recover a
  learned feature basis. ATLAS reads the MLP through its exact per-neuron decomposition instead — a different
  trade-off (exact but polysemantic vs learned but lossy).
- **Reproduced circuits.** The logit lens, IOI (Wang et al., 2022), greater-than (Hanna et al., 2023), grokking /
  modular-addition Fourier circuits (Nanda et al., 2023), and Tracr-compiled programs (Lindner et al., 2023) are
  recovered to validate the instrument against answers it did not author (Showcase 3 and the GPT-2 reads).
- **Automata extraction from RNNs.** The native-syntax reading — a recurrent net's per-step activation pattern as a
  *letter*, the step sequence as a *word*, letter-to-letter incidence as the *grammar* — reads the model as a
  finite-state language, the frame of automata extraction (Giles et al., 1992; Omlin & Giles, 1996; Weiss, Goldberg,
  Yahav, 2018). That line extracts an *approximate* DFA by clustering continuous states for boolean acceptors; ATLAS
  reads the automaton off the *exact* ReLU linear-region code (no clustering) and carries it to the realized-prefix
  trajectory read and the closed-form accuracy certificate.
- **Infinite-width / NNGP and mean-field.** The cloud reader computes a random ReLU net's per-neuron moments in
  closed form layer-by-layer via the arc-cosine kernel (Cho & Saul, 2009), the read sharpening as width grows — the
  infinite-width Gaussian-process result (Neal, 1996; Daniely et al., 2016; Lee et al., 2018; Matthews et al., 2018)
  and mean-field signal propagation. ATLAS applies the recursion to one fixed trained checkpoint's exact per-neuron
  statistics, not the ensemble/Bayesian limit those works study.
- **Refusal direction.** Showcase 6's reading of refusal — a refuse−comply direction whose removal suppresses
  refusal (necessity) and whose addition induces it on benign prompts (sufficiency), general across harm categories —
  is the paradigm of Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024). ATLAS
  locates it at the neuron grain and emphasizes component redundancy, stated against that direction-level result.

## Models and substrate

- **The foundation models.** Showcase 1 is built on the trained models, published accuracies, and standing challenge
  of *AlgZoo: uninterpreted models with fewer than 1,500 parameters* (Alignment Research Center, 2026). The "mechanistically estimate the accuracy of M₁₆,₁₀" challenge, the ≈1-in-13,000 M₂,₂ figure, the
  0.953 M₁₆,₁₀ accuracy, and the 2nd-argmax / argmedian / longest_cycle tasks are ARC's; the checkpoints are vendored
  from the AlgZoo repository (github.com/alignment-research-center/alg-zoo), distributed under the MIT-0 license,
  which permits redistribution.
- **The real models read.** GPT-2 (Radford et al., 2019), GPT-NeoX / Pythia (Black et al., 2022; Biderman et al.,
  2023), and Qwen2.5 (Qwen Team, 2024); the 72B streaming read uses the Llama architecture (Touvron et al., 2023).

## References

**Attribution & circuits**
- nostalgebraist (2020). *Interpreting GPT: the logit lens*. LessWrong.
- Elhage, N., et al. (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread. <https://transformer-circuits.pub/2021/framework/>
- Nanda, N., & Bloom, J. (2022). *TransformerLens* [software]. <https://github.com/TransformerLensOrg/TransformerLens>
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small*. arXiv:2211.00593.
- Nanda, N. (2023). *Attribution Patching: Activation Patching at Industrial Scale*. <https://www.neelnanda.io/mechanistic-interpretability/attribution-patching>
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution Patching Outperforms Automated Circuit Discovery*. arXiv:2310.10348.
- Hanna, M., Liu, O., & Variengien, A. (2023). *How does GPT-2 compute greater-than?* arXiv:2305.00586.
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability*. arXiv:2301.05217.
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). *Tracr: Compiled Transformers as a Laboratory for Interpretability*. arXiv:2301.05062.
- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717.

**Model editing**
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing Factual Associations in GPT* (ROME; the CounterFact benchmark). arXiv:2202.05262.
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2022). *Mass-Editing Memory in a Transformer* (MEMIT). arXiv:2210.07229.

**Sparse dictionaries / SAEs**
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. arXiv:2309.08600.
- Bricken, T., et al. (2023). *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*. Transformer Circuits Thread.

**Piecewise-linear geometry & verification**
- Montúfar, G., Pascanu, R., Cho, K., & Bengio, Y. (2014). *On the Number of Linear Regions of Deep Neural Networks*. arXiv:1402.1869.
- Hanin, B., & Rolnick, D. (2019). *Deep ReLU Networks Have Surprisingly Few Activation Patterns*. arXiv:1906.00904.
- Balestriero, R., & Baraniuk, R. (2018). *A Spline Theory of Deep Networks*. ICML.

**Automata extraction from RNNs**
- Giles, C. L., et al. (1992). *Learning and Extracting Finite State Automata with Second-Order Recurrent Neural Networks*. Neural Computation, 4(3).
- Omlin, C. W., & Giles, C. L. (1996). *Extraction of Rules from Discrete-Time Recurrent Neural Networks*. Neural Networks, 9(1).
- Weiss, G., Goldberg, Y., & Yahav, E. (2018). *Extracting Automata from Recurrent Neural Networks Using Queries and Counterexamples*. arXiv:1711.09576.

**Infinite-width / NNGP & kernels**
- Cho, Y., & Saul, L. (2009). *Kernel Methods for Deep Learning*. NeurIPS.
- Neal, R. M. (1996). *Bayesian Learning for Neural Networks*. Springer.
- Daniely, A., Frostig, R., & Singer, Y. (2016). *Toward Deeper Understanding of Neural Networks: The Power of Initialization and a Dual View on Expressivity*. arXiv:1602.05897.
- Lee, J., Bahri, Y., Novak, R., Schoenholz, S. S., Pennington, J., & Sohl-Dickstein, J. (2018). *Deep Neural Networks as Gaussian Processes*. arXiv:1711.00165.
- Matthews, A. G. G., Rowland, M., Hron, J., Turner, R. E., & Ghahramani, Z. (2018). *Gaussian Process Behaviour in Wide Deep Neural Networks*. arXiv:1804.11271.

**Models & data**
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI.
- Black, S., et al. (2022). *GPT-NeoX-20B: An Open-Source Autoregressive Language Model*. arXiv:2204.06745.
- Biderman, S., et al. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*. arXiv:2304.01373.
- Qwen Team (2024). *Qwen2.5 Technical Report*. arXiv:2412.15115.
- Touvron, H., et al. (2023). *LLaMA: Open and Efficient Foundation Language Models*. arXiv:2302.13971.
- *AlgZoo: uninterpreted models with fewer than 1,500 parameters* (Alignment Research Center, 2026). <https://github.com/alignment-research-center/alg-zoo> (MIT-0).
