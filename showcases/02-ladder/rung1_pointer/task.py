"""Rung 1 (pointer) — the ANSWER KEY, defined once.

The pointer-dereference task `X[SEL[X[0]]]`: position 0 is a selector `s`; `SEL[s]` names a content position;
the answer is the token there. Factored out of the inline copies the phase scripts used to each carry, and imported
by this rung's phases (`read`/`edit`/...) AND by the shared frontier templates
(`showcases/02-ladder/{faithfulness,offtask,genesis,retarget}.py`). Pure (numpy only); the model + spec come from the caller.

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      the enumerated canonical test set
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input (the capacity-sound I/O regime)
"""
import numpy as np

RUNG = 1
CONTENT = [4, 7, 1, 6, 2]                      # fixed probe content at positions 1..5 (dossier convention)


def probes(spec):
    """The 8 enumerated selectors over the fixed content: ids = [s] + CONTENT + [read-slot]."""
    return [[s] + CONTENT + [0] for s in range(8)]


def ans(spec, ids):
    """X[SEL[X[0]]] — dereference: the token at the position named by the selector's pointer."""
    return ids[spec["SEL"][ids[0]]]


def fresh(spec, rng):
    """A fresh-content probe (random content over the vocab) — the capacity-sound regime for I/O regeneration."""
    s = int(rng.randint(0, 8))
    content = list(rng.randint(0, spec["config"]["vocab_size"], len(CONTENT)))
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
    print(f"rung1 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print("rung1 task OK." if (e_hits == len(enum) and f_hits == N) else "rung1 task MISMATCH — investigate.")
