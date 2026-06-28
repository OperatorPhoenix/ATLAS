# ATLAS - offline reproduction of the trust funnel.  No network, no model download.
#
# Runs the two OFFLINE gates (--self-test on planted ground truth, --validate-real on the
# vendored AlgZoo checkpoints) and writes a machine-readable audit artifact at the repo root:
#   atlas_audit.json  - git commit + dirty flag, python/numpy/torch/transformers versions,
#                       the instrument's own sha256, the checkpoint sha256s, the gate
#                       thresholds, and each gate's pass/fail + captured log tail.
#
# The console summary it prints (commit, versions, per-gate PASS/FAIL) IS the reproduction
# result.  For the full per-check output, run the gates directly (see REPRODUCIBILITY.md).
#
# Gate 3 (--validate-gpt2) needs the ~500 MB gpt2-small download and is NOT run here unless
# you pass  -WithGpt2 .
#
# Usage:  pwsh scripts/reproduce_offline.ps1 [-WithGpt2]
#         (Windows PowerShell 5.1 works too: powershell -File scripts\reproduce_offline.ps1)
param([switch]$WithGpt2)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Artifact = Join-Path $Root "atlas_audit.json"

Write-Host "== ATLAS offline reproduction  (repo: $Root) =="
Push-Location (Join-Path $Root "engine")
try {
    if ($WithGpt2) {
        python exact_atlas.py --json-out $Artifact --with-gpt2
    } else {
        python exact_atlas.py --json-out $Artifact
    }
    if ($LASTEXITCODE -ne 0) { throw "ATLAS gates FAILED (exit $LASTEXITCODE)" }
    Write-Host "== done - audit artifact at $Artifact =="
} finally {
    Pop-Location
}
