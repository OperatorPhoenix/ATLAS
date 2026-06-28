"""
cf_scale.py — Test 5: the EXACT edit-collateral forecast at scale, on the CounterFact (ROME) benchmark.

Thin isolated driver that REUSES the canonical `cf_collateral_forecast(model_name, N)` (exact_atlas.py) — no
reimplementation — across gpt2 / gpt2-medium / gpt2-xl. For N CounterFact edits it forecasts the EXACT collateral
on each fact's neighborhood prompts pre-edit (`predict_edit_collateral`, the FAN) and checks vs the empirical applied
edit, contrasted with the correlational SHADOW corr(s, collateral). The heaviest test of the manipulation claim at
scale: ~5×N pred/empirical pairs on the field's own benchmark.

Calibration: gpt2-medium is the banked anchor (EXACT_EDIT_COLLATERAL_FORECAST_2026-06-17.md, FAN r=1.0). Reproduce it,
then read gpt2-xl. fp32 grain (the canonical deploy loads fp32 — pred==empirical to ~fp32, not machine-zero; the
contrast FAN-r vs SHADOW-r is the point). Native (the fan + the from-weights collateral forecast)
"""
import sys, os, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from exact_atlas import cf_collateral_forecast  # noqa: E402  (canonical deploy, reused verbatim)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Exact edit-collateral forecast at scale (Test 5).")
    ap.add_argument("--hf-model", default="gpt2", choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"])
    ap.add_argument("--N", type=int, default=30)
    a = ap.parse_args()
    cf_collateral_forecast(model_name=a.hf_model, N=a.N)
