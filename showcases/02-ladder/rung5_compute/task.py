"""Rung 5 (compute) — the ANSWER KEY, defined once.

The 2nd-LARGEST by rank-by-counting task: probe format `[2,3] + content + [0]` where content is NC tokens (all
distinct) drawn from the vocabulary; the answer is `sorted(content, reverse=True)[1]` (the 2nd-largest value). The
markers [2,3] are fixed and inherited from the rung5 multi-task design (marker=2 invokes the 2nd-largest task).
Factored out of the inline copies the phase scripts used to each carry, and imported by this rung's phases + the
shared frontier templates. Pure (numpy only); the model + spec come from the caller.

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      a deterministic sample of distinct-valued content tuples
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input (distinct-valued content)
"""
import numpy as np

RUNG = 5


def probes(spec):
    """A deterministic RandomState(0) sample of DISTINCT-valued content tuples (distinct so 2nd-largest is unambiguous).
    Format: [2, 3] + content + [0] (marker=2, selector=3 are fixed; content = NC distinct tokens from vocab).
    """
    NC = spec["n_content"]; V = spec["config"]["vocab_size"]
    rng = np.random.RandomState(0)
    result = []
    seen = set()
    while len(result) < 8:
        content = tuple(rng.choice(V, NC, replace=False).tolist())
        if content not in seen:
            seen.add(content)
            result.append([2, 3] + list(content) + [0])
    return result


def ans(spec, ids):
    """sorted(content, reverse=True)[1] — the 2nd-largest value in the content positions."""
    NC = spec["n_content"]
    content = ids[2:2 + NC]
    return sorted(content, reverse=True)[1]


def fresh(spec, rng):
    """A fresh distinct-valued content tuple (random, all distinct)."""
    NC = spec["n_content"]; V = spec["config"]["vocab_size"]
    content = list(rng.choice(V, NC, replace=False))
    return [2, 3] + content + [0]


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
    print(f"rung5 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print("rung5 task OK." if (e_hits == len(enum) and f_hits >= N - 5) else "rung5 task MISMATCH — investigate.")
