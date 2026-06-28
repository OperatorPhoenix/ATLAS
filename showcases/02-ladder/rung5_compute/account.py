"""Rung 5 (compute) — the EXACT DECOMPOSITION (the FAN) = the locate primitive (NOTE 8), done BEFORE tracing.
For marker=2 (2nd-largest), target=the 2nd-largest, foil=the MAX (the natural confusion): which component writes
the 2nd OVER the max? Reuses `exact_behavior_decompose` (residual->0 by construction) + the int-tok shim (native
readers unchanged on the toy). Also the full inventory for all 3 markers (the delta). NO experiment.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from collections import Counter                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import exact_behavior_decompose, ln_shadow_factor                 # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; CTX = cfg.n_positions; POS = spec["read_pos"]
L = cfg.n_layer; nh = cfg.n_head; V = cfg.vocab_size


class IntTok:
    def __call__(self, s, add_special_tokens=True, return_tensors=None):
        ids = [int(t) for t in s.split()]
        class R: pass
        r = R(); r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r
    def decode(self, ids): return " ".join(str(int(i)) for i in ids)
tok = IntTok()


def prm(mk, s, content): return " ".join(str(t) for t in ([mk, s] + content + [0]))


# ===== the FAN for marker=2: target = 2nd-largest, foil = MAX (which component writes the 2nd over the max) =====
print("=== rung 5 ACCOUNT — the EXACT FAN (locate primitive), marker=2: target=2nd-largest, foil=MAX ===\n")
rng = np.random.RandomState(5); agg = {}; resid_max = 0.0
for _ in range(40):
    content = list(rng.choice(V, 5, replace=False))
    srt = sorted(content, reverse=True); tgt, foil = srt[1], srt[0]                  # 2nd-largest vs max
    fan = exact_behavior_decompose(m, tok, prm(2, rng.randint(8), content), str(tgt), str(foil))
    resid_max = max(resid_max, abs(sum(fan["con"].values()) - fan["logit_diff"]))
    for key, dla in fan["con"].items():
        if isinstance(key, tuple) and key[0] in ("h", "mlp"):
            nm = f"h{key[1]}.{key[2]}" if key[0] == "h" else f"mlp{key[1]}"
            wr = fan["hwrite"][(key[1], key[2])] if key[0] == "h" else fan["mwrite"][key[1]]
            lns = ln_shadow_factor(fan["resid"], wr, fan["gamma"])
            a = agg.setdefault(nm, {"dla": [], "lns": []}); a["dla"].append(float(dla)); a["lns"].append(float(lns))
print(f"(closure) exact decomposition residual worst over 40 inputs: {resid_max:.1e} (-> 0 BY CONSTRUCTION)\n")
order = [f"h{i}.{h}" for i in range(L) for h in range(nh)] + [f"mlp{i}" for i in range(L)]
rows = sorted([(nm, float(np.mean(a["dla"])), float(np.mean(a["lns"]))) for nm, a in agg.items()], key=lambda r: -r[1])
print(f"  {'comp':>6} | {'mean DLA (2nd - max)':>20} | {'LNsh':>5}  (the answer-writer writes the 2nd OVER the max = large +DLA)")
print("  " + "-" * 60)
for nm, dla, lns in rows:
    flag = "  <- WRITES the 2nd over the max" if dla > 0.5 else ("  (suppresses the 2nd / writes the max)" if dla < -0.5 else "")
    print(f"  {nm:>6} | {dla:>+20.3f} | {lns:>5.2f}{flag}")
top = [nm for nm, dla, lns in rows if dla > 0.5]
print(f"\nRUNG-5 LOCATE (off the fan, not patterns): the 2nd-largest is written over the max by {top}. "
      f"NOW trace THOSE components' QK/OV exactly (the located writers), not eyeballed patterns.")
