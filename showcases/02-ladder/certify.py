"""certify.py — Constructive Ladder: the per-component machine-zero certify, rung-agnostic (`--rung N` / `--all`).

Pillar 4a (CERTIFY, the base way), NOTHING trusted: the whole forward re-derived from the weights == the model AND
each component (every attention-block write + every MLP write) verified to machine-zero (model in float64), over many
fresh random inputs. Reuses the instrument's native recon (`native_compiler.recon_forward`) — no reimplementation.

Generalizes the old `rung2_certify`'s `TAG` to a flag and replaces the per-rung `rungN_certify` (+ `rung1_certify_full`).
The rung-SPECIFIC I/O regeneration via the mechanism (pillar 4c) lives in each rung's `read.py`; the whole-ladder
end-to-end backbone is `exact_atlas --ladder` / `--close-rung`.

    python showcases/02-ladder/certify.py --rung 3
    python showcases/02-ladder/certify.py --all
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # showcases/02-ladder -> _scaffold
import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
from _scaffold import load_rung, npd, ea, nc                     # noqa: E402


def certify_rung(rung, n_inputs=24, seed=0):
    """Per-component machine-zero over `n_inputs` fresh random inputs. Returns (ok, worst_err)."""
    m, cfg, spec = load_rung(rung)
    L, NH, V, P = cfg.n_layer, cfg.n_head, cfg.vocab_size, cfg.n_positions
    rng = np.random.RandomState(seed)
    ids_list = [list(rng.randint(0, V, P)) for _ in range(n_inputs)]
    comp_err = {f"{k}{i}": 0.0 for k in ("attn", "mlp") for i in range(L)}
    logit_err = 0.0
    for ids in ids_list:
        cap_a, cap_m, hk = {}, {}, []
        for i in range(L):
            hk.append(m.transformer.h[i].attn.register_forward_hook(
                lambda mod, ip, o, i=i: cap_a.__setitem__(i, npd((o[0] if isinstance(o, tuple) else o)[0]))))
            hk.append(m.transformer.h[i].mlp.register_forward_hook(
                lambda mod, ip, o, i=i: cap_m.__setitem__(i, npd(o[0]))))
        with torch.no_grad():
            real = npd(m(torch.tensor([ids])).logits[0])
        for h in hk:
            h.remove()
        logits, resid, writes, internals = nc.recon_forward(m, ids)
        logit_err = max(logit_err, float(np.abs(logits - real).max()))
        for i in range(L):
            attn_i = sum(writes[("h", i, hh)] for hh in range(NH)) + writes[("ab", i)]   # per-head + attn bias == block write
            comp_err[f"attn{i}"] = max(comp_err[f"attn{i}"], float(np.abs(attn_i - cap_a[i]).max()))
            comp_err[f"mlp{i}"] = max(comp_err[f"mlp{i}"], float(np.abs(writes[("mlp", i)] - cap_m[i]).max()))
    worst = max(list(comp_err.values()) + [logit_err])
    ok = worst < 1e-9
    name = ea._LADDER_MODELS[rung] if isinstance(rung, int) else rung
    print(f"  rung {rung}  {name:<11}  L={L} d={cfg.n_embd} vocab={V}  ({n_inputs} fresh inputs)")
    for i in range(L):
        print(f"      attn{i}: {comp_err[f'attn{i}']:.1e}   mlp{i}: {comp_err[f'mlp{i}']:.1e}")
    print(f"      end-to-end logit: {logit_err:.1e}   ->  per-component machine-zero {'PASS' if ok else 'FAIL'} (worst {worst:.1e})")
    return ok, worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Per-component machine-zero certify for a ladder rung (pillar 4a).")
    ap.add_argument("--rung", type=int, choices=range(7))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-inputs", type=int, default=24)
    a = ap.parse_args()
    rungs = sorted(ea._LADDER_MODELS) if a.all else [a.rung]
    print("=== ladder certify (per-component machine-zero, base way) ===")
    results = [certify_rung(n, a.n_inputs) for n in rungs]
    if len(results) > 1:
        worst = max(w for _, w in results)
        print(f"\nLADDER CERTIFY: every rung per-component machine-zero {all(o for o, _ in results)} (worst {worst:.0e}).")
