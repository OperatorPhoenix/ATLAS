"""Rung 4 (multitask) — the ANSWER KEY, defined once.

The MARKER-GATED multi-task pointer-dereference: position 0 is a marker `mk` (0 or 1); position 1 is a selector `s`;
`SEL_A[s]` (mk=0) or `SEL_B[s]` (mk=1) names the content position; the answer is the token there. Factored out of
the inline copies the phase scripts used to each carry, and imported by this rung's phases + the shared frontier
templates. Pure (numpy only); the model + spec come from the caller.

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      the enumerated canonical test set (both markers × all selectors)
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input (the capacity-sound I/O regime)
"""
import numpy as np

RUNG = 4
CONTENT = [4, 7, 1, 6, 2]                      # fixed probe content at positions 2..6 (dossier convention)


def probes(spec):
    """Both markers × 8 selectors over the fixed content: ids = [mk, s] + CONTENT + [read-slot]."""
    return [[mk, s] + CONTENT + [0] for mk in (0, 1) for s in range(8)]


def ans(spec, ids):
    """X[SEL_A[s]] if mk==0 else X[SEL_B[s]] — marker-gated pointer dereference."""
    mk = ids[0]; s = ids[1]
    ptr = (spec["SEL_A"] if mk == 0 else spec["SEL_B"])[s]
    return ids[ptr]


def fresh(spec, rng):
    """A fresh-content probe (random marker, random selector, random content)."""
    mk = int(rng.randint(0, 2))
    s = int(rng.randint(0, 8))
    content = list(rng.randint(0, spec["config"]["vocab_size"], len(CONTENT)))
    return [mk, s] + content + [0]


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
    print(f"rung4 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print("rung4 task OK." if (e_hits == len(enum) and f_hits == N) else "rung4 task MISMATCH — investigate.")
