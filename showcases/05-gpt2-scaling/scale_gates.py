"""
scale_gates.py — GPT-2 SCALING: the identity gates at scale (Phase 0 + Phase 1).

ISOLATED dev harness for the GPT-2 depth-scaling arc. It does NOT edit the canonical instrument:
it IMPORTS the canonical native primitives (recon_forward / certify / from_weights_fan from
native_compiler.py, which themselves compose the validated exact_atlas atoms) and supplies only a
SIZE-PARAMETERIZED loader + a gate runner.

⚑ DISCIPLINE (../../docs/ATLAS_TOOLS.md / ../../docs/agents/DISCIPLINE.md):
  - NO FIELD TOOLS. The reads are the from-weights recompute (certify) and the exact signed fan
    (GATE-R residual). No ablation-to-locate anywhere.
  - The substrate certify (recon_forward == model) and the fan's GATE-R residual are
    SIZE-INDEPENDENT IDENTITIES -> they must close to machine-zero at EVERY size. A miss is a bug
    to debug (dtype/arch detail), NOT a finding to narrate.
  - Calibration-first: run gpt2 (known-good) before any larger size.
  - Every number is printed to raw stdout; capture it.

Fold-in (later, on approval): the --hf-model knob threads into the canonical exact_atlas deploys;
until then this stays isolated here.
"""
import sys, os, math, argparse, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUMENTS = os.path.dirname(HERE)
sys.path.insert(0, INSTRUMENTS)
# Canonical, model-agnostic native primitives (the single source of truth for the reading code):
from native_compiler import recon_forward, certify, from_weights_fan  # noqa: E402

SIZES = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
ORDER = ["gpt2", "gpt2-medium", "gpt2-xl"]  # calibration-first; gpt2-large not cached

# Real-text prompts for the SUBSTRATE CERTIFY (max|recon - model|; a from-weights identity).
CERTIFY_PROMPTS = [
    "When John and Mary went to the store, John gave a drink to",
    "The capital of France is",
    "The Eiffel Tower is located in the city of",
    "Water is made of hydrogen and",
]

# Behaviors for the FAN / GATE-R: (prompt, target_str, foil_str). The GATE-R residual
# (logit_diff - sum of signed component contributions) is an IDENTITY -> must close at every size.
# Target/foil here only fix a readout DIRECTION; the gate holds regardless of whether the token is
# "the right answer" (we are testing the decomposition closes, not the model's accuracy).
BEHAVIORS = [
    ("When John and Mary went to the store, John gave a drink to", " Mary", " John"),
    ("The capital of France is", " Paris", " London"),
]


def load_gpt2_sized(name, dtype):
    """The size-parameterized loader (the only thing not already in the canonical instrument)."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    td = torch.float64 if dtype == "float64" else torch.float32
    m = GPT2LMHeadModel.from_pretrained(name).to(td).eval()
    tok = GPT2TokenizerFast.from_pretrained(name)
    return m, tok


def run(name, dtype):
    tol = 1e-8 if dtype == "float64" else 1e-2  # float32 forward vs float64 recompute => coarser
    print(f"\n================  {name}  (dtype={dtype}, pass tol {tol:.0e})  ================")
    t0 = time.time()
    m, tok = load_gpt2_sized(name, dtype)
    cfg = m.config
    L, NH, D, V = cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.vocab_size
    print(f"  arch: L={L}  heads={NH}  d={D}  vocab={V}  | load {time.time() - t0:.1f}s")

    # --- GATE 1: substrate certify (recon_forward == model), the from-weights identity ---
    id_list = [tok(p, return_tensors="pt").input_ids[0].tolist() for p in CERTIFY_PROMPTS]
    t1 = time.time()
    cerr = certify(m, id_list)
    pass1 = cerr < tol
    print(f"  (1) SUBSTRATE CERTIFY   max|recon - model| = {cerr:.2e}   "
          f"[{'PASS' if pass1 else 'FAIL'}]   ({len(id_list)} prompts, {time.time() - t1:.1f}s)")

    # --- GATE 2: the fan / GATE-R (logit_diff == sum of every component's signed contribution) ---
    worst = 0.0
    for prompt, tstr, fstr in BEHAVIORS:
        ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
        rp = len(ids) - 1
        tgt = tok(tstr).input_ids[0]
        foil = tok(fstr).input_ids[0]
        con, ld, residual = from_weights_fan(m, ids, rp, tgt, foil)
        worst = max(worst, abs(residual))
        print(f"  (2) FAN GATE-R  {prompt!r} -> {tstr.strip()} vs {fstr.strip()}: "
              f"logit_diff={ld:+.4f}  residual={residual:+.2e}  ({len(con)} signed components)")
    pass2 = worst < tol
    print(f"  (2) FAN GATE-R worst |residual| = {worst:.2e}   [{'PASS' if pass2 else 'FAIL'}]")

    green = pass1 and pass2
    print(f"  VERDICT: {name} identity gates {'GREEN' if green else 'NOT GREEN'}  "
          f"(native, no field tools; certify + GATE-R are size-independent identities).")
    return {"name": name, "L": L, "NH": NH, "D": D, "certify": cerr, "fan_residual": worst, "green": green}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="GPT-2 scaling identity gates (Phase 0+1).")
    ap.add_argument("--hf-model", default="gpt2", choices=SIZES)
    ap.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    ap.add_argument("--all", action="store_true", help="run gpt2 -> gpt2-medium -> gpt2-xl (calibration-first)")
    a = ap.parse_args()
    results = []
    for nm in (ORDER if a.all else [a.hf_model]):
        results.append(run(nm, a.dtype))
    if len(results) > 1:
        print("\n==== SCALING SUMMARY (identity gates; pre-registered to close at every size) ====")
        for r in results:
            print(f"  {r['name']:>12}  L={r['L']:>2} h={r['NH']:>2} d={r['D']:>4}  "
                  f"certify={r['certify']:.1e}  fan_resid={r['fan_residual']:.1e}  "
                  f"{'GREEN' if r['green'] else 'NOT GREEN'}")
