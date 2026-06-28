"""Shared scaffold for the Constructive Ladder reconstruction scripts.

REUSE-ONLY: this wraps the instrument's own loaders/readers and defines nothing that `exact_atlas.py` /
`native_compiler.py` already provide. Each rung's phase scripts live in `showcases/02-ladder/rungN_<label>/` and start
with the two-line bootstrap below, then `from _scaffold import ...`:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # showcases/02-ladder -> _scaffold
    from _scaffold import load_rung, npd, ea, nc

CPU, float64 (the certify bar is <=1e-13; float32 only reaches ~1e-6). Smoke-test: `python showcases/02-ladder/_scaffold.py`.
"""
import os, sys, json, math, importlib.util  # noqa: F401  (re-exported convenience for phase scripts)
import numpy as np
import torch

LADDER = os.path.dirname(os.path.abspath(__file__))      # showcases/02-ladder
INSTR = os.path.dirname(LADDER)                           # instruments
for _p in (INSTR, LADDER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exact_atlas as ea          # noqa: E402  (the instrument; resolves the rung models)
import native_compiler as nc      # noqa: E402  (the native primitives: certify, recon_forward, ...)


def load_rung(rung):
    """(model.double().eval(), config, spec) for a ladder rung, via the instrument's own `_load_rung`.

    `rung` may be a rung number 0-6 (resolved through `_LADDER_MODELS`, so rung 0 -> 'tiny_lab2',
    rung 3 -> 'rung3_code') or an explicit model basename ('rung1', 'rung3_lookup', ...).
    """
    name = ea._LADDER_MODELS[rung] if isinstance(rung, int) else rung
    return ea._load_rung(name)


def npd(t):
    """Detach a torch tensor to a float64 numpy array."""
    return t.detach().double().numpy()


def rung_stem(name):
    """Absolute path STEM of a co-located ladder artifact: showcases/02-showcases/02-ladder/<rungN_label>/<name>.
    Append '_model.pt' or '_spec.json'. Use for cross-rung reads (e.g. rung6 reading rung5's model)."""
    return os.path.join(LADDER, ea._LADDER_DIR[name], name)


RUNG_DIR = {0: "rung0_lookup", 1: "rung1_pointer", 2: "rung2_widen", 3: "rung3_product_code",
            4: "rung4_multitask", 5: "rung5_compute", 6: "rung6_compose"}


def load_task(rung):
    """Import a rung's `task.py` (its answer key: probes/ans/fresh) as a module, by rung number 0-6."""
    path = os.path.join(LADDER, RUNG_DIR[rung], "task.py")
    sp = importlib.util.spec_from_file_location(f"rung{rung}_task", path)
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    print("=== showcases/02-ladder/_scaffold smoke-test: load_rung resolves every rung ===")
    ok = True
    for n in sorted(ea._LADDER_MODELS):
        m, c, s = load_rung(n)
        print(f"  rung {n}  {ea._LADDER_MODELS[n]:<11}  L={c.n_layer} d={c.n_embd} vocab={c.vocab_size}  OK")
    print("scaffold OK." if ok else "scaffold FAILED.")
