"""Rung 0 (lookup) — the ANSWER KEY, defined once.

The base: a parity-gated lookup (generate-then-select). Probe `[a, d, d, d, q]` (CTX 5): a parity selector at pos0,
three distractors, the query q at pos4; the answer (pos4's next token) is succ(q)=(q+1)%K if a is EVEN, else the
lookup T[q] (T = spec["table"]). NOTE the base HONESTLY carries ~2 defect cells (the q=2 boundary), so model-vs-function
is ~62/64, NOT 64/64 — the answer key is the FUNCTION; the 2 defects are a real, predicted property of the base (its
account regenerates them). Imported by this rung's phases. Pure (numpy only).

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      the enumerated canonical test set
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input
"""
import numpy as np

RUNG = 0
POS = 4                                          # the read position (query at pos4; the answer is the next token)


def ans(spec, ids):
    K = spec["config"]["vocab_size"]; a, q = ids[0], ids[POS]
    return (q + 1) % K if a % 2 == 0 else spec["table"][q]      # even -> successor; odd -> lookup T[q]


def probes(spec):
    """All 64 (a, q) cells over zero distractors: [a, 0, 0, 0, q]."""
    return [[a, 0, 0, 0, q] for a in range(8) for q in range(8)]


def fresh(spec, rng):
    """A fresh probe: random parity selector, distractors, and query."""
    K = spec["config"]["vocab_size"]
    return [int(rng.randint(0, K))] + list(rng.randint(0, K, 3)) + [int(rng.randint(0, K))]


if __name__ == "__main__":                       # self-check: the answer key vs the model (≈62/64 — the base's honest 2 defects)
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
    import torch
    from _scaffold import load_rung
    m, cfg, spec = load_rung(RUNG)
    pos = spec.get("read_pos", cfg.n_positions - 1)

    def argmax(ids):
        with torch.no_grad():
            return int(m(torch.tensor([ids])).logits[0, pos].argmax())

    enum = probes(spec)
    e_hits = sum(argmax(ids) == ans(spec, ids) for ids in enum)
    rng = np.random.RandomState(0); N = 200; f_hits = 0
    for _ in range(N):
        ids = fresh(spec, rng)
        f_hits += int(argmax(ids) == ans(spec, ids))
    print(f"rung0 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print(f"  (rung0 is the honest base — ~2 defect cells at the q=2 boundary, so <{len(enum)} enumerated is EXPECTED; the answer key is the FUNCTION.)")
