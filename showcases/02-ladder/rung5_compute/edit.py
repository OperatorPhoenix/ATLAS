"""Rung 5 (compute) — the TRAJECTORY CONFIRM (native carve-outs, no ablation).

Confirm each component's role in the 2nd-largest computation by the EXACT from-weights carve-out (`recon_forward` with
the component's write ZEROED — direct + downstream effects gone, NOT a mean-ablation). The exact trajectory
(account/mechanism) reads the comparison as happening in L0 and the argmax committing before the late MLPs; this phase
confirms each role by removing it and reading the result:
  - remove mlp2 -> the 2nd-largest SURVIVES (mlp2 is the dominant-DLA AMPLIFIER but NON-DECISIVE); the margin DROPS.
  - remove mlp1 -> the answer SURVIVES too (mlp1 is also a non-decisive amplifier — the carve-out resolves it).
  - remove L0   -> acc COLLAPSES toward chance (L0 is the comparator: no value comparison, the answer cannot form).
Roles are read from the carve-out results (data-driven), not asserted. (The genuine function-change EDIT — retarget the
rank selected — is `retarget_close.py`; this phase is the trajectory confirm.) The answer key is `task.py`. Read the numbers; the printed label is a pointer, not a verdict.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
from _scaffold import load_rung                                                    # noqa: E402
from native_compiler import recon_forward                                         # noqa: E402  (the from-weights carve-out)
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
CTX = cfg.n_positions; POS = spec.get("read_pos", CTX - 1); nh = cfg.n_head; NC = spec["n_content"]

def ans2(ids): return task.ans(spec, ids)                          # the 2nd-largest (the answer key)
def mx(ids): return int(max(ids[2:2 + NC]))                        # the max (the natural foil)

L0 = {("h", 0, h) for h in range(nh)} | {("ab", 0), ("mlp", 0)}    # the whole layer-0 block (the comparator)


def measure(remove, n=800, seed=11):
    rng = np.random.RandomState(seed); acc = 0; flip_to_max = 0; margin = []
    for _ in range(n):
        X = task.fresh(spec, rng)
        logits, _, _, _ = recon_forward(m, X, remove=remove)
        lg = logits[POS]; out = int(np.argmax(lg))
        acc += int(out == ans2(X)); flip_to_max += int(out == mx(X))
        margin.append(float(lg[ans2(X)] - lg[mx(X)]))
    return acc / n, flip_to_max / n, float(np.mean(margin))


print("=== rung 5 TRAJECTORY CONFIRM (native carve-outs, no ablation) — marker=2 (2nd-largest) ===\n")
b_acc, b_fmax, b_marg = measure(set())
print(f"  baseline: 2nd-largest acc {b_acc:.3f}, flip-to-max {b_fmax:.3f}, mean (2nd-max) margin {b_marg:+.2f}\n")
decisive = []; amplifiers = []
for remove, label in [({("mlp", 2)}, "mlp2"), ({("mlp", 1)}, "mlp1"), (L0, "L0")]:
    a, f, mg = measure(remove)
    if a < 0.5:
        role = "DECISIVE — acc COLLAPSES toward chance (the computation cannot form without it)"; decisive.append(label)
    elif a >= 0.95:
        role = f"non-decisive AMPLIFIER — answer survives ({a:.3f}), only the margin drops ({b_marg:+.2f}->{mg:+.2f})"; amplifiers.append(label)
    else:
        role = f"partially decisive — acc {b_acc:.3f}->{a:.3f}"
    print(f"  remove {label:>4}: acc {a:.3f}  flip-to-max {f:.3f}  margin {mg:+.2f}   -> {role}")

print(f"\n  read (exact carve-outs, no mean-ablation): the DECISIVE component is {decisive} (the comparator — removing it "
      f"collapses the answer); {amplifiers} are non-decisive AMPLIFIERS (the answer survives their removal, only the "
      f"confidence/margin drops). The 2nd-largest is computed in L0's value comparison; the late MLPs amplify the "
      f"already-decided answer.")
