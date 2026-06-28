# Scope and limitations

What the method does not do, in one place, so the boundaries are explicit.

- **"Exact" names a grain, not a guarantee.** A read can close exactly at the component grain (which heads and MLPs
  carry a behavior) while a finer grain (which neurons, which attention pattern) is still owed. Exactness is always
  reported with its grain; closing the coarse grain does not discharge the fine one.

- **The additive fan stops at the nonlinear gates.** The signed fan is exact and additive through *linear* structure —
  the readout, the value/OV paths, the per-neuron MLP output. It does not cross the softmax (attention-pattern
  formation) or the MLP activation: a component's output is not an additive function of its input's parts. Past that
  boundary the account is *causal* (recompute the forward with a write removed — exact, from the weights, but not an
  additive decomposition and O(components) per edge), not additive. ATLAS does not offer the field's cheap
  *approximate* everywhere-attribution (attribution patching / EAP); it trades that cost for exactness.

- **Exactness is cost-bounded, not possibility-bounded — but the cost is real.** The exact reads are float64
  recomputations from the weights. The per-neuron and per-chart reads can spray across many components, and a full
  exact causal edge graph is quadratic in components. The method is for precise reads, not cheap whole-model sweeps.

- **The readout fan is a standard technique, made exact.** The per-component decomposition of a logit is direct logit
  attribution (see `PRIOR_ART.md`); the contribution is the exactness discipline, the recursion, the causal account
  past the wall, and the reach — not a new way to decompose logits.

- **It does not solve feature meaning.** Exactness says *which* components do the work and *how much*, not what a
  feature or a polysemantic neuron *means*. Reading an MLP through its exact per-neuron decomposition is a different
  trade-off from sparse dictionaries (exact-but-polysemantic vs learned-but-lossy), not a solution to semantics.

- **Reproductions are validations, not discoveries.** The establishment-ties (Showcase 3) and the IOI / greater-than
  reads reproduce circuits other people published, used as ground truth to check the instrument. They are credited as
  such and are not presented as new findings.

- **Behavioral conclusions are interpretations over the exact measurements.** The necessity and sufficiency claims for
  the refusal circuit (Showcase 6) are read off exact from-weights removals and transplants, but "necessity" and
  "the circuit" are set- and depth-dependent (no single-MLP knockout suffices); the exact part is the measurement, not
  the label.

- **The 72B read is a read-grain certificate.** The fan closes machine-zero through the final RMSNorm and the
  streaming load matches resident exactly; a distribution-level behavioral characterization at that scale is a
  separate, open read.

- **The showcases are demonstrations, not a benchmark suite.** Each claim is scoped to what its command reproduces
  (`docs/CLAIMS.md`); the repository shows the method on chosen models and behaviors, not an exhaustive evaluation.
