"""Rung 3 (product_code) — the ANSWER KEY, defined once.

The two-pointer PRODUCT CODE task: position 0 is a selector `s`; `SEL1[s]` names content position c1; `SEL2[s]` names
content position c2; the answer is the product-code `c1 * 8 + c2`. Factored out of the inline copies the phase scripts
used to each carry, and imported by this rung's phases (`read`/`edit`/...) AND by the shared frontier templates.
Pure (numpy only); the model + spec come from the caller.

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      the enumerated canonical test set
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input (the capacity-sound I/O regime)
"""
import numpy as np

RUNG = 3
CONTENT = [4, 7, 1, 6, 2]                      # fixed probe content at positions 1..5 (dossier convention)


def probes(spec):
    """The 8 enumerated selectors over the fixed content: ids = [s] + CONTENT + [read-slot]."""
    return [[s] + CONTENT + [0] for s in range(8)]


def ans(spec, ids):
    """ids[SEL1[ids[0]]] * 8 + ids[SEL2[ids[0]]] — the two-pointer product code."""
    s = ids[0]
    return ids[spec["SEL1"][s]] * 8 + ids[spec["SEL2"][s]]


def fresh(spec, rng):
    """A fresh-content probe (random content tokens 0..7) — the capacity-sound regime for I/O regeneration."""
    s = int(rng.randint(0, 8))
    # content tokens must be in 0..7 to stay in the factor regime (vocab=64, factor base=8)
    content = list(rng.randint(0, 8, len(CONTENT)))
    return [s] + content + [0]


if __name__ == "__main__":                     # self-check: the answer key matches the model
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
    import torch
    from _scaffold import load_rung
    m, cfg, spec = load_rung(RUNG)
    pos = cfg.n_positions - 1

    def argmax(ids):
        with torch.no_grad():
            return int(m(torch.tensor([ids])).logits[0, pos].argmax())

    enum = probes(spec)
    e_hits = sum(argmax(ids) == ans(spec, ids) for ids in enum)
    rng = np.random.RandomState(0); N = 200
    f_hits = 0
    for _ in range(N):
        ids = fresh(spec, rng)
        f_hits += int(argmax(ids) == ans(spec, ids))
    print(f"rung3 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print("rung3 task OK." if (e_hits == len(enum) and f_hits >= N - 2) else "rung3 task MISMATCH — investigate.")
