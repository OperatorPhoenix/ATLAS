"""_run_battery.py — run the ATLAS test/gate battery and print a verdict table. Avoids shell-quoting fragility
(everything is subprocess argv). Default = OFFLINE gates (no download). --real = the GPT-2 + 72B real-model lane.
--est = establishment-tie gates. Sets PYTHONPATH=engine so the showcase scripts import the engine without install."""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ENG = os.path.join(ROOT, "engine")
EXACT = os.path.join(ENG, "exact_atlas.py")
FOUND = os.path.join(ROOT, "showcases", "01-foundation")
EST = os.path.join(ROOT, "showcases", "03-establishment-ties")
PY = sys.executable

OFFLINE = [
    ("gen_api_map --check", [PY, os.path.join(ROOT, "scripts", "gen_api_map.py"), "--check"], 120),
    ("exact_atlas --self-test", [PY, EXACT, "--self-test"], 300),
    ("exact_atlas --validate-real", [PY, EXACT, "--validate-real"], 300),
    ("exact_atlas --ladder", [PY, EXACT, "--ladder"], 300),
    ("exact_atlas --comparator-edit", [PY, EXACT, "--comparator-edit"], 300),
    ("native_compiler self-test", [PY, "-c", "import native_compiler as n; n.self_test_tiny_lab2()"], 300),
    ("foundation/fan_closes", [PY, os.path.join(FOUND, "fan_closes.py")], 300),
    ("foundation/m22_exact_fan", [PY, os.path.join(FOUND, "algzoo_w", "m22_exact_fan.py")], 600),
    ("foundation/m16_boundary_margin", [PY, os.path.join(FOUND, "algzoo_w", "m16_boundary_margin.py")], 600),
    ("foundation/argmedian_target_rank", [PY, os.path.join(FOUND, "algzoo_w", "argmedian_target_rank.py")], 600),
    ("foundation/chart_sum", [PY, os.path.join(FOUND, "cloud", "chart_sum.py")], 600),
    ("foundation/width_inversion", [PY, os.path.join(FOUND, "cloud", "width_inversion.py")], 600),
    ("llama_port 3B (certify+fan+stream)", [PY, os.path.join(ROOT, "showcases", "06-refusal-circuit", "llama_port.py")], 600),
]

REAL = [
    ("exact_atlas --validate-gpt2", [PY, EXACT, "--validate-gpt2"], 1200),
    ("scale_gates --all", [PY, os.path.join(HERE, "scale_gates.py"), "--all"], 3600),
    ("geo_edit --all", [PY, os.path.join(HERE, "geo_edit.py"), "--all"], 3600),
    ("cf_scale gpt2", [PY, os.path.join(HERE, "cf_scale.py"), "--hf-model", "gpt2"], 1800),
    ("pythia_port", [PY, os.path.join(HERE, "pythia_port.py")], 1200),
    ("independent_recompute --all", [PY, os.path.join(HERE, "independent_recompute.py"), "--all"], 3600),
    ("llama_port 72B bf16 cross-check", [PY, os.path.join(ROOT, "showcases", "06-refusal-circuit", "llama_port.py"), "--70b", "Qwen/Qwen2.5-72B-Instruct"], 3600),
]

EST_TESTS = [
    ("grok/native", [PY, os.path.join(EST, "grok", "native.py")], 600),
    ("grok/fan", [PY, os.path.join(EST, "grok", "fan.py")], 600),
    ("tracr/frac_prevs", [PY, os.path.join(EST, "tracr", "frac_prevs.py")], 600),
    ("tracr/sort_unique", [PY, os.path.join(EST, "tracr", "sort_unique.py")], 600),
]


def run(name, cmd, timeout, env):
    t = time.time()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        lines = [l for l in out.splitlines() if l.strip()]
        tail = lines[-3:] if lines else ["(no output)"]
        # Explicit failure only: nonzero exit, a real traceback, or an uppercase FAIL/NOT GREEN verdict
        # (passing gates print PASS / CLOSES / GREEN / ok — never the token "FAIL").
        bad = (r.returncode != 0) or ("Traceback (most recent call last)" in out) or ("FAIL" in out) or ("NOT GREEN" in out)
        status = "FAIL" if bad else "ok"
        return status, r.returncode, time.time() - t, tail
    except subprocess.TimeoutExpired:
        return "TIMEOUT", None, time.time() - t, ["(timed out)"]
    except Exception as e:
        return "ERROR", None, time.time() - t, [f"{type(e).__name__}: {str(e)[:120]}"]


def main():
    lane = REAL if "--real" in sys.argv else EST_TESTS if "--est" in sys.argv else OFFLINE
    env = dict(os.environ)
    env["PYTHONPATH"] = ENG + os.pathsep + env.get("PYTHONPATH", "")
    if "--real" not in sys.argv:                       # offline lanes never touch the network
        env["HF_HUB_OFFLINE"] = "1"; env["TRANSFORMERS_OFFLINE"] = "1"
    print(f"=== ATLAS battery ({'REAL' if '--real' in sys.argv else 'EST' if '--est' in sys.argv else 'OFFLINE'}) "
          f"— {len(lane)} tests, python={PY} ===\n", flush=True)
    results = []
    for name, cmd, to in lane:
        status, rc, dt, tail = run(name, cmd, to, env)
        results.append((name, status, dt))
        print(f"--- {name}   [{status}]  rc={rc}  {dt:.0f}s", flush=True)
        for l in tail:
            print(f"      {l}", flush=True)
    npass = sum(1 for _, s, _ in results if s == "ok")
    print(f"\n=== SUMMARY: {npass}/{len(results)} ok ===", flush=True)
    for name, status, dt in results:
        print(f"  [{status:>7}] {name}  ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
