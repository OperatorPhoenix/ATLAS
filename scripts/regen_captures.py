#!/usr/bin/env python3
"""
regen_captures.py — regenerate (and verify) the showcase output captures from the scripts that produce them.

Every ``.out`` / ``.txt`` under ``showcases/02-ladder/originals/`` and ``showcases/05-gpt2-scaling/outputs/`` is the
captured stdout of one script. This tool is the single source of truth for *which command produces which capture*, so
the captures can be regenerated on demand and can never silently drift from the code again.

Modes:
  --list              print the manifest (capture <- command) and exit.
  --check             regenerate each capture to a temp buffer and compare to the on-disk file WITHOUT writing.
                      Classifies each as EXACT / PROSE (numbers identical, only wording differs) / DRIFT (numbers
                      changed) / ERROR (script failed). Exits non-zero if anything is not EXACT — use it in CI to
                      detect stale captures.
  --apply             regenerate and OVERWRITE every capture in place (trust the current scripts).
  --apply-faithful    regenerate and overwrite ONLY captures whose numbers reproduce (EXACT or PROSE); hold DRIFT and
                      ERROR captures untouched and report them (the safe default for a curated regen).

Filters / output:
  --filter SUBSTR     only act on captures whose path contains SUBSTR (e.g. "ladder", "gpt2", "rung5").

Notes:
  * Captures are written UTF-8 with LF newlines (the repo's committed form; git's autocrlf handles checkout).
  * Each script is run with PYTHONUTF8=1 and the working directory shown in the manifest (the per-rung ladder
    scripts do a bare ``import task`` and MUST run from their rung directory).
  * "Numbers reproduce" is the faithfulness test: a regen that only strips a citation or rewords a label is safe to
    apply; one whose numeric content moves is a real change (a removed/altered producer) and is held for review.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (capture_path_from_repo_root, cwd_from_repo_root, [python, script, *args])
MANIFEST = [
    # ---- rung 0 (tiny_lab2) — per-rung zero-arg scripts, run from rung0_lookup/ ----
    ("showcases/02-ladder/originals/rung0/tiny_lab2_edit_factor.out",      "showcases/02-ladder/rung0_lookup", ["edit_factor.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_edit_fix.out",         "showcases/02-ladder/rung0_lookup", ["edit_fix.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_edit_minimal.out",     "showcases/02-ladder/rung0_lookup", ["edit_minimal.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_edit_retarget.out",    "showcases/02-ladder/rung0_lookup", ["edit_retarget.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_exact_trace.out",      "showcases/02-ladder/rung0_lookup", ["exact_trace.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_faithfulness.out",     "showcases/02-ladder/rung0_lookup", ["faithfulness.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_margin_surface.out",   "showcases/02-ladder/rung0_lookup", ["margin_surface.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_mechanism_closure.out","showcases/02-ladder/rung0_lookup", ["mechanism_closure.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_offtask.out",          "showcases/02-ladder/rung0_lookup", ["offtask.py"]),
    ("showcases/02-ladder/originals/rung0/tiny_lab2_transform_exact.out",  "showcases/02-ladder/rung0_lookup", ["transform_exact.py"]),

    # ---- rung 1 (pointer) ----
    ("showcases/02-ladder/originals/rung1/rung1_read.out",               "showcases/02-ladder/rung1_pointer", ["read.py"]),
    ("showcases/02-ladder/originals/rung1/rung1_router.out",             "showcases/02-ladder/rung1_pointer", ["router.py"]),
    ("showcases/02-ladder/originals/rung1/rung1_router_redundancy.out",  "showcases/02-ladder/rung1_pointer", ["router_redundancy.py"]),
    ("showcases/02-ladder/originals/rung1/rung1_router_elim.out",        "showcases/02-ladder/rung1_pointer", ["router_elim.py"]),
    ("showcases/02-ladder/originals/rung1/rung1_universality.out",       "showcases/02-ladder/rung1_pointer", ["universality.py"]),
    ("showcases/02-ladder/originals/rung1/rung1_edit.out",               "showcases/02-ladder/rung1_pointer", ["edit.py"]),          # the merged register-splice edit (was rung1_router_edit/_verify)
    ("showcases/02-ladder/originals/rung1/rung1_certify.out",            "showcases/02-ladder", ["certify.py", "--rung", "1"]),
    ("showcases/02-ladder/originals/rung1/rung_faithfulness.out",        "showcases/02-ladder", ["faithfulness.py", "--rung", "1"]),
    ("showcases/02-ladder/originals/rung1/rung_offtask.out",             "showcases/02-ladder", ["offtask.py", "--rung", "1"]),
    ("showcases/02-ladder/originals/rung1/rung_retarget.out",            "showcases/02-ladder", ["retarget.py", "--rung", "1"]),
    ("showcases/02-ladder/originals/rung1/rung_genesis.out",             "showcases/02-ladder/rung2_widen", ["genesis.py"]),         # shared rung1/rung2 formation read

    # ---- rung 2 (widen) ----
    ("showcases/02-ladder/originals/rung2/rung2_delta.out",             "showcases/02-ladder/rung2_widen", ["delta.py"]),
    ("showcases/02-ladder/originals/rung2/rung2_edit.out",              "showcases/02-ladder/rung2_widen", ["edit.py"]),
    ("showcases/02-ladder/originals/rung2/rung2_redundancy.out",        "showcases/02-ladder/rung2_widen", ["redundancy.py"]),
    ("showcases/02-ladder/originals/rung2/rung2_spray_universality.out","showcases/02-ladder/rung2_widen", ["universality.py"]),
    ("showcases/02-ladder/originals/rung2/rung2_certify.out",           "showcases/02-ladder", ["certify.py", "--rung", "2"]),
    ("showcases/02-ladder/originals/rung2/rung_faithfulness.out",       "showcases/02-ladder", ["faithfulness.py", "--rung", "2"]),
    ("showcases/02-ladder/originals/rung2/rung_offtask.out",            "showcases/02-ladder", ["offtask.py", "--rung", "2"]),
    ("showcases/02-ladder/originals/rung2/rung_retarget.out",           "showcases/02-ladder", ["retarget.py", "--rung", "2"]),
    ("showcases/02-ladder/originals/rung2/rung_genesis.out",            "showcases/02-ladder/rung2_widen", ["genesis.py"]),

    # ---- rung 3 (product code) ----
    ("showcases/02-ladder/originals/rung3/rung3_read.out",         "showcases/02-ladder/rung3_product_code", ["read.py"]),
    ("showcases/02-ladder/originals/rung3/rung3_edit.out",         "showcases/02-ladder/rung3_product_code", ["edit.py"]),
    ("showcases/02-ladder/originals/rung3/rung3_universality.out", "showcases/02-ladder/rung3_product_code", ["universality.py"]),
    ("showcases/02-ladder/originals/rung3/rung3_genesis.out",      "showcases/02-ladder/rung3_product_code", ["genesis.py"]),
    ("showcases/02-ladder/originals/rung3/rung3_certify.out",      "showcases/02-ladder", ["certify.py", "--rung", "3"]),
    ("showcases/02-ladder/originals/rung3/rung3_faithfulness.out", "showcases/02-ladder", ["faithfulness.py", "--rung", "3"]),
    ("showcases/02-ladder/originals/rung3/rung3_offtask.out",      "showcases/02-ladder", ["offtask.py", "--rung", "3"]),

    # ---- rung 4 (multitask) ----
    ("showcases/02-ladder/originals/rung4/rung4_read.out",         "showcases/02-ladder/rung4_multitask", ["read.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_account.out",      "showcases/02-ladder/rung4_multitask", ["account.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_mastery.out",      "showcases/02-ladder/rung4_multitask", ["mastery.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_edit.out",         "showcases/02-ladder/rung4_multitask", ["edit.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_universality.out", "showcases/02-ladder/rung4_multitask", ["universality.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_redundancy.out",   "showcases/02-ladder/rung4_multitask", ["redundancy.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_genesis.out",      "showcases/02-ladder/rung4_multitask", ["genesis.py"]),
    ("showcases/02-ladder/originals/rung4/rung4_certify.out",      "showcases/02-ladder", ["certify.py", "--rung", "4"]),
    ("showcases/02-ladder/originals/rung4/rung4_faithfulness.out", "showcases/02-ladder", ["faithfulness.py", "--rung", "4"]),
    ("showcases/02-ladder/originals/rung4/rung4_offtask.out",      "showcases/02-ladder", ["offtask.py", "--rung", "4"]),

    # ---- rung 5 (compute) ----
    ("showcases/02-ladder/originals/rung5/rung5_mechanism.out",      "showcases/02-ladder/rung5_compute", ["mechanism.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_account.out",        "showcases/02-ladder/rung5_compute", ["account.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_delta.out",          "showcases/02-ladder/rung5_compute", ["delta.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_edit.out",           "showcases/02-ladder/rung5_compute", ["edit.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_native_read.out",    "showcases/02-ladder/rung5_compute", ["native_read.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_universality.out",   "showcases/02-ladder/rung5_compute", ["universality.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_genesis.out",        "showcases/02-ladder/rung5_compute", ["genesis.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_retarget_close.out", "showcases/02-ladder/rung5_compute", ["retarget_close.py"]),
    ("showcases/02-ladder/originals/rung5/rung5_certify.out",        "showcases/02-ladder", ["certify.py", "--rung", "5"]),
    ("showcases/02-ladder/originals/rung5/rung5_faithfulness.out",   "showcases/02-ladder", ["faithfulness.py", "--rung", "5"]),
    ("showcases/02-ladder/originals/rung5/rung5_offtask.out",        "showcases/02-ladder", ["offtask.py", "--rung", "5"]),

    # ---- rung 6 (compose) ----
    ("showcases/02-ladder/originals/rung6/rung6_read.out",            "showcases/02-ladder/rung6_compose", ["read.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_native_carriers.out", "showcases/02-ladder/rung6_compose", ["native_carriers.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_edit.out",            "showcases/02-ladder/rung6_compose", ["edit.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_universality.out",    "showcases/02-ladder/rung6_compose", ["universality.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_genesis.out",         "showcases/02-ladder/rung6_compose", ["genesis.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_certify.out",         "showcases/02-ladder", ["certify.py", "--rung", "6"]),
    ("showcases/02-ladder/originals/rung6/rung6_delta.out",          "showcases/02-ladder/rung6_compose", ["delta.py"]),
    ("showcases/02-ladder/originals/rung6/rung6_faithfulness.out",   "showcases/02-ladder", ["faithfulness.py", "--rung", "6"]),
    ("showcases/02-ladder/originals/rung6/rung6_offtask.out",        "showcases/02-ladder", ["offtask.py", "--rung", "6"]),

    # ---- gpt2-scaling (run from showcases/05-gpt2-scaling) ----
    ("showcases/05-gpt2-scaling/outputs/edit_small.txt",                 "showcases/05-gpt2-scaling", ["geo_edit.py"]),
    ("showcases/05-gpt2-scaling/outputs/edit_medium.txt",                "showcases/05-gpt2-scaling", ["geo_edit.py", "--hf-model", "gpt2-medium"]),
    ("showcases/05-gpt2-scaling/outputs/edit_xl.txt",                    "showcases/05-gpt2-scaling", ["geo_edit.py", "--hf-model", "gpt2-xl"]),
    ("showcases/05-gpt2-scaling/outputs/gpt2_small_fp64.txt",            "showcases/05-gpt2-scaling", ["scale_gates.py"]),
    ("showcases/05-gpt2-scaling/outputs/gpt2_medium_fp64.txt",           "showcases/05-gpt2-scaling", ["scale_gates.py", "--hf-model", "gpt2-medium"]),
    ("showcases/05-gpt2-scaling/outputs/gpt2_xl_fp64.txt",               "showcases/05-gpt2-scaling", ["scale_gates.py", "--hf-model", "gpt2-xl"]),
    ("showcases/05-gpt2-scaling/outputs/cf_small.txt",                   "showcases/05-gpt2-scaling", ["cf_scale.py"]),
    ("showcases/05-gpt2-scaling/outputs/cf_medium.txt",                  "showcases/05-gpt2-scaling", ["cf_scale.py", "--hf-model", "gpt2-medium"]),
    ("showcases/05-gpt2-scaling/outputs/cf_xl.txt",                      "showcases/05-gpt2-scaling", ["cf_scale.py", "--hf-model", "gpt2-xl"]),
    ("showcases/05-gpt2-scaling/outputs/independent_recompute_all.txt",  "showcases/05-gpt2-scaling", ["independent_recompute.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/independent_recompute_small.txt","showcases/05-gpt2-scaling", ["independent_recompute.py"]),
    ("showcases/05-gpt2-scaling/outputs/pythia_port.txt",               "showcases/05-gpt2-scaling", ["pythia_port.py"]),
    ("showcases/05-gpt2-scaling/outputs/battery_all.txt",               "showcases/05-gpt2-scaling", ["mechanics.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/battery_small.txt",             "showcases/05-gpt2-scaling", ["mechanics.py"]),
    ("showcases/05-gpt2-scaling/outputs/cfstep_all.txt",                "showcases/05-gpt2-scaling", ["closed_form_step.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/cfstep_small.txt",              "showcases/05-gpt2-scaling", ["closed_form_step.py"]),
    ("showcases/05-gpt2-scaling/outputs/newton_all.txt",                "showcases/05-gpt2-scaling", ["lowrank_newton.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/newton_small.txt",              "showcases/05-gpt2-scaling", ["lowrank_newton.py"]),
    ("showcases/05-gpt2-scaling/outputs/optedit_all.txt",               "showcases/05-gpt2-scaling", ["optimal_safe_edit.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/optedit_small.txt",             "showcases/05-gpt2-scaling", ["optimal_safe_edit.py"]),
    ("showcases/05-gpt2-scaling/outputs/mltrain_all.txt",               "showcases/05-gpt2-scaling", ["multilayer_train.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/mltrain_small.txt",             "showcases/05-gpt2-scaling", ["multilayer_train.py"]),
    ("showcases/05-gpt2-scaling/outputs/quant_all.txt",                 "showcases/05-gpt2-scaling", ["quantize_forecast.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/quant_small.txt",               "showcases/05-gpt2-scaling", ["quantize_forecast.py"]),
    ("showcases/05-gpt2-scaling/outputs/prune_all.txt",                 "showcases/05-gpt2-scaling", ["prune_forecast.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/prune_small.txt",               "showcases/05-gpt2-scaling", ["prune_forecast.py"]),
    ("showcases/05-gpt2-scaling/outputs/editloss_all.txt",              "showcases/05-gpt2-scaling", ["edit_loss_forecast.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/editloss_small.txt",            "showcases/05-gpt2-scaling", ["edit_loss_forecast.py"]),
    ("showcases/05-gpt2-scaling/outputs/batch_edit_all.txt",            "showcases/05-gpt2-scaling", ["batch_edit.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/budgeted_edit_all.txt",         "showcases/05-gpt2-scaling", ["budgeted_edit.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/train_heldout_all.txt",         "showcases/05-gpt2-scaling", ["train_heldout_forecast.py", "--all"]),
    ("showcases/05-gpt2-scaling/outputs/loss_anylayer_all.txt",         "showcases/05-gpt2-scaling", ["loss_anylayer.py", "--all"]),

    # ---- 06 refusal-circuit (Qwen2.5-72B; real-model captures like the gpt2 ones above — need the model cached + a CUDA env.
    #      No harmful content: every script reads only the refusal-axis / opener tokens or induces refusal. Superseded
    #      intermediates (refusal_causal/depth/trace) are intentionally not banked.) ----
    ("showcases/06-refusal-circuit/outputs/llama_port.out",             "showcases/06-refusal-circuit", ["llama_port.py"]),
    ("showcases/06-refusal-circuit/outputs/read_behavior.out",          "showcases/06-refusal-circuit", ["read_behavior.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_census.out",         "showcases/06-refusal-circuit", ["refusal_census.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_redundancy.out",     "showcases/06-refusal-circuit", ["refusal_redundancy.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_neurons.out",        "showcases/06-refusal-circuit", ["refusal_neurons.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_neuron_removal.out", "showcases/06-refusal-circuit", ["refusal_neuron_removal.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_generalize.out",     "showcases/06-refusal-circuit", ["refusal_generalize.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_sufficiency.out",    "showcases/06-refusal-circuit", ["refusal_sufficiency.py"]),
    ("showcases/06-refusal-circuit/outputs/trace_validate.out",         "showcases/06-refusal-circuit", ["trace_validate.py"]),
    ("showcases/06-refusal-circuit/outputs/refusal_trace_recurse.out",  "showcases/06-refusal-circuit", ["refusal_trace_recurse.py"]),
]

# Orphans: captures whose producing script was removed or whose command would only be a substitute. The set is now
# empty — every former orphan was deleted (producer gone / a duplicate of a current capture) or re-pointed to a current
# producer (rung1_edit <- the merged edit.py; rung6_frontier split into rung6_delta/faithfulness/offtask). Kept as a
# hook for the future; --include-orphans still works if any are re-added here.
ORPHANS = frozenset()

# Result-numbers only: a digit immediately preceded by a letter/underscore is part of an identifier
# (tiny_lab2, gpt2, h9.8, rung5, M_4) — not a computed value — so the lookbehind drops it. This keeps the
# fingerprint on the substantive numbers, so a renamed label or sidecar path does not read as numeric drift.
_NUM = re.compile(r"(?<![A-Za-z_0-9.])[+-]?\d+\.?\d*(?:[eE][+-]?\d+)?")


def numbers(text):
    """The multiset of computed numbers in a capture — the faithfulness fingerprint (prose may change, numbers may not)."""
    return sorted(_NUM.findall(text))


def regenerate(cwd_rel, argv):
    """Run one producer; return (stdout, returncode). UTF-8, deterministic env."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, *argv], cwd=os.path.join(REPO, cwd_rel),
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.stdout, proc.returncode, proc.stderr


def classify(committed, regen):
    if committed == regen:
        return "EXACT"
    return "PROSE" if numbers(committed) == numbers(regen) else "DRIFT"


def write_capture(path_abs, text):
    os.makedirs(os.path.dirname(path_abs), exist_ok=True)   # create the capture dir if missing (new showcase, or a dir removed mid-run)
    with open(path_abs, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def main():
    for stream in (sys.stdout, sys.stderr):           # captures contain Δ/σ/§ — keep our own logging UTF-8 safe;
        try:                                           # line_buffering so per-capture progress is complete under redirect
            stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Regenerate / verify the showcase output captures.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="print the capture <- command manifest and exit")
    g.add_argument("--check", action="store_true", help="verify captures against the scripts WITHOUT writing")
    g.add_argument("--apply", action="store_true", help="regenerate and overwrite every capture")
    g.add_argument("--apply-faithful", action="store_true", help="overwrite only captures whose numbers reproduce; hold DRIFT/ERROR")
    ap.add_argument("--filter", default="", help="only act on captures whose path contains this substring")
    ap.add_argument("--include-orphans", action="store_true", help="also act on captures flagged as orphaned (producer removed/substitute)")
    a = ap.parse_args()

    entries = [e for e in MANIFEST if a.filter in e[0]]
    if a.list:
        for cap, cwd, argv in entries:
            print(f"{cap}\n    (cd {cwd}) python {' '.join(argv)}")
        print(f"\n{len(entries)} captures")
        return 0

    if not (a.check or a.apply or getattr(a, "apply_faithful")):
        ap.error("choose one of --list / --check / --apply / --apply-faithful")

    counts = {"EXACT": 0, "PROSE": 0, "DRIFT": 0, "ERROR": 0, "MISSING": 0, "ORPHAN": 0}
    held = []
    for cap, cwd, argv in entries:
        path_abs = os.path.join(REPO, cap)
        if cap in ORPHANS and not a.include_orphans and not a.check:
            counts["ORPHAN"] += 1
            held.append((cap, "ORPHAN", "producer removed/substitute — decide delete-vs-keep"))
            print(f"  [ORPHAN] {cap} — held (not regenerated; --include-orphans to override)")
            continue
        regen, rc, err = regenerate(cwd, argv)
        if rc != 0:
            counts["ERROR"] += 1
            held.append((cap, "ERROR", err.strip().splitlines()[-1] if err.strip() else f"exit {rc}"))
            print(f"  [ERROR] {cap}  (exit {rc}) — held, not written")
            continue
        if not os.path.exists(path_abs):
            counts["MISSING"] += 1
            committed = ""
        else:
            with open(path_abs, encoding="utf-8", errors="replace") as f:   # some old captures are cp1252; read leniently
                committed = f.read()
        label = classify(committed, regen)
        counts[label] = counts.get(label, 0) + 1
        dn = "" if label in ("EXACT",) else f"  nums={'same' if numbers(committed)==numbers(regen) else 'CHANGED'}"
        if a.check:
            print(f"  [{label}] {cap}{dn}")
        elif a.apply:
            write_capture(path_abs, regen)
            print(f"  [{label}->written] {cap}")
        else:  # apply-faithful
            if label in ("EXACT", "PROSE"):
                write_capture(path_abs, regen)
                print(f"  [{label}->written] {cap}")
            else:
                held.append((cap, label, "numbers changed"))
                print(f"  [{label}] {cap} — HELD (numbers changed; review before writing)")

    print("\n==== summary ====")
    for k in ("EXACT", "PROSE", "DRIFT", "ERROR", "MISSING", "ORPHAN"):
        if counts.get(k):
            print(f"  {k:8} {counts[k]}")
    if held:
        print("\n  HELD / flagged (producer removed or output diverged — decide delete-vs-keep):")
        for cap, label, why in held:
            print(f"    {label:6} {cap}  ({why})")
    # exit non-zero if --check found drift, so CI can gate on it
    if a.check and (counts.get("DRIFT") or counts.get("ERROR")):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
