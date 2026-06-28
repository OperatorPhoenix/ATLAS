#!/usr/bin/env bash
# ATLAS — offline reproduction of the trust funnel.  No network, no model download.
#
# Runs the two OFFLINE gates (--self-test on planted ground truth, --validate-real on the
# vendored AlgZoo checkpoints) and writes a machine-readable audit artifact at the repo root:
#   atlas_audit.json  — git commit + dirty flag, python/numpy/torch/transformers versions,
#                       the instrument's own sha256, the checkpoint sha256s, the gate
#                       thresholds, and each gate's pass/fail + captured log tail.
#
# The console summary it prints (commit, versions, per-gate PASS/FAIL) IS the reproduction
# result.  For the full per-check output, run the gates directly (see REPRODUCIBILITY.md).
#
# Gate 3 (--validate-gpt2) needs the ~500 MB gpt2-small download and is NOT run here unless
# you pass  --with-gpt2 .
#
# Usage:  scripts/reproduce_offline.sh [--with-gpt2]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTRA=""
[ "${1:-}" = "--with-gpt2" ] && EXTRA="--with-gpt2"

echo "== ATLAS offline reproduction  (repo: $ROOT) =="
cd "$ROOT/engine"
python exact_atlas.py --json-out "$ROOT/atlas_audit.json" $EXTRA
echo "== done — audit artifact at $ROOT/atlas_audit.json =="
