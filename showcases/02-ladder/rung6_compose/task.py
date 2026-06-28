"""Rung 6 (compose) — the ANSWER KEY, defined once.

The first COMPOSITION: max-of-two-derefs. Probe `[marker, selector] + content + [read-slot]`; the marker selects the op:
m0 -> dereference SEL_A (the value at position SEL_A[s]); m1 -> dereference SEL_B; m3 -> the MAX of the two pointed
values. Content is NC DISTINCT tokens, so the two pointed values (and their max) are unambiguous. Imported by this
rung's phases and by the shared frontier templates. Pure (numpy only).

The uniform task interface every rung implements:
    probes(spec) -> list[ids]      the enumerated canonical test set
    ans(spec, ids) -> int          the answer-key output token for an input
    fresh(spec, rng) -> ids        a fresh random valid input (the capacity-sound I/O regime)
"""
import numpy as np

RUNG = 6
MARKERS = (0, 1, 3)        # m0 = dereference SEL_A, m1 = dereference SEL_B, m3 = max(both) — the composition


def _vals(spec, ids):
    s = ids[1]
    return ids[spec["SEL_A"][s]], ids[spec["SEL_B"][s]]      # the two pointed values (positions are absolute in ids)


def ans(spec, ids):
    mk = ids[0]; vA, vB = _vals(spec, ids)
    return vA if mk == 0 else vB if mk == 1 else max(vA, vB)   # m3 -> the max-reduce


def probes(spec):
    """Markers {0,1,3} x 8 selectors over one fixed DISTINCT content tuple."""
    V = spec["config"]["vocab_size"]; NC = spec["n_content"]
    content = list(np.random.RandomState(0).choice(V, NC, replace=False))
    return [[mk, s] + content + [0] for mk in MARKERS for s in range(8)]


def fresh(spec, rng):
    """A fresh probe: random marker, selector, and a fresh DISTINCT content tuple."""
    V = spec["config"]["vocab_size"]; NC = spec["n_content"]
    mk = int(rng.choice(MARKERS)); s = int(rng.randint(0, 8))
    content = list(rng.choice(V, NC, replace=False))
    return [mk, s] + content + [0]


if __name__ == "__main__":                     # self-check: the answer key matches the model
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
    print(f"rung6 task answer-key vs model:  enumerated {e_hits}/{len(enum)}   fresh-content {f_hits}/{N}")
    print("rung6 task OK." if (e_hits == len(enum) and f_hits == N) else "rung6 task MISMATCH — investigate.")
