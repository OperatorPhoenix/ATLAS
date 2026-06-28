"""Rung 5 (compute) — the exact DELTA vs rung 4 (the gpt2-relevant payload: what is SHARED vs TASK-SPECIFIC).
Per-component exact DLA on the DEREFERENCE (marker 0; target=answer, foil=runner-up) vs the ALGORITHM
(marker 2; target=2nd-largest, foil=max), side by side. Shared writer = large on both; task-specific = one only. Reuses
`exact_behavior_decompose` via the int-tok shim.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import exact_behavior_decompose                                   # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; CPOS = spec["content_pos"]; CTX = cfg.n_positions; POS = spec["read_pos"]; V = cfg.vocab_size
L = cfg.n_layer; nh = cfg.n_head


class IntTok:
    def __call__(self, s, add_special_tokens=True, return_tensors=None):
        ids = [int(t) for t in s.split()]
        class R: pass
        r = R(); r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r
    def decode(self, ids): return " ".join(str(int(i)) for i in ids)
tok = IntTok()


def fan_avg(marker):
    rng = np.random.RandomState(5); agg = {}
    for _ in range(40):
        s = rng.randint(8); content = list(rng.choice(V, 5, replace=False))
        if marker == 0:
            tgt = content[SEL_A[s] - CPOS[0]]
            with torch.no_grad():
                lg = m(torch.tensor([[0, s] + content + [0]])).logits[0, POS].double().clone()
            lg[tgt] = -1e9; foil = int(lg.argmax())
        else:
            srt = sorted(content, reverse=True); tgt, foil = srt[1], srt[0]
        prm = " ".join(str(t) for t in ([marker, s] + content + [0]))
        fan = exact_behavior_decompose(m, tok, prm, str(tgt), str(foil))
        for k, dv in fan["con"].items():
            if isinstance(k, tuple) and k[0] in ("h", "mlp"):
                nm = f"h{k[1]}.{k[2]}" if k[0] == "h" else f"mlp{k[1]}"
                agg.setdefault(nm, []).append(float(dv))
    return {nm: float(np.mean(v)) for nm, v in agg.items()}


der = fan_avg(0); alg = fan_avg(2)
order = [f"h{i}.{h}" for i in range(L) for h in range(nh)] + [f"mlp{i}" for i in range(L)]
print("=== rung 5 DELTA — exact per-component DLA: DEREFERENCE (marker 0) vs ALGORITHM (marker 2) ===\n")
print(f"  {'comp':>6} | {'deref DLA':>9} | {'algo DLA':>9} | role")
print("  " + "-" * 60)
for nm in order:
    de = der.get(nm, 0.0); al = alg.get(nm, 0.0)
    big_d = abs(de) > 0.5; big_a = abs(al) > 0.5
    role = ("SHARED writer (both tasks)" if big_d and big_a and de * al > 0 else
            "dereference-specific (copy)" if big_d and not big_a else
            "algorithm-specific (compare/select)" if big_a and not big_d else
            "minor" if not big_d and not big_a else "mixed-sign")
    print(f"  {nm:>6} | {de:>+9.2f} | {al:>+9.2f} | {role}")
print(f"\nRUNG-5 DELTA: SHARED = components writing the answer on BOTH tasks (incl. the marker-gate routing, read "
      f"separately); DEREFERENCE-SPECIFIC = the rung-4 copy organ; ALGORITHM-SPECIFIC = the new comparator/selector. "
      f"Partial sharing, named exactly.")
