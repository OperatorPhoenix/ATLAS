"""offtask.py — DOMAIN OF VALIDITY (frontier #4), rung-agnostic (`--rung N`).

Is the account the model's GENERAL function or fit to the probe regime? (A) and (B) are UNIVERSAL — they read the
rung's answer key (`task.ans`) over random + degenerate inputs, so they run on every rung. (C) — "is the MECHANISM
general off-manifold?" — is mechanism-specific: the single-pointer dereference-peak check below applies only to the
single-`SEL` family (rung0/1/2); the multi-pointer / marker-gated / compute rungs read their mechanism off-manifold in
their OWN mechanism phase (rung3 two peaks, rung4 the marker-gated peak, rung5 rank-by-counting). Native readers.

  (A) FULL DOMAIN — random X: output == the answer key? And is the TRIGGER (pos6=0) load-bearing (random pos6)?
  (B) DEGENERATE — uniform [t]*CTX: output == the degenerate answer?
  (C) MECHANISM (single-pointer family) — off-manifold, does the L1 dereference still attend position SEL[X[0]]?
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))              # showcases/02-ladder -> _scaffold
import numpy as np                                                         # noqa: E402
import torch                                                               # noqa: E402
from _scaffold import load_rung, load_task                                 # noqa: E402
from exact_atlas import downstream_attn_pattern                            # noqa: E402

ap = argparse.ArgumentParser(description="Domain of validity (frontier #4) for a ladder rung.")
ap.add_argument("--rung", type=int, default=1)
a = ap.parse_args()
m, cfg, spec = load_rung(a.rung); task = load_task(a.rung)
CTX = cfg.n_positions; POS = CTX - 1; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
K = cfg.vocab_size


def rule(X):
    return task.ans(spec, X)


def out(X):
    with torch.no_grad():
        return int(m(torch.tensor([X])).logits[0, POS].argmax())


print(f"=== rung {a.rung} OFF-TASK (domain of validity) — is the account the GENERAL function? ===")
rng = np.random.RandomState(3)

# (A) full domain — random X, with trigger=0 vs random pos6 (UNIVERSAL: reads task.ans)
def acc_over(gen, n=2000):
    return float(np.mean([out(X := gen()) == rule(X) for _ in range(n)]))
a_trig = acc_over(lambda: task.fresh(spec, rng))                               # the rung's native valid random input (selector in range, trigger=0)
def _rand_trigger():
    f = task.fresh(spec, rng); f[-1] = int(rng.randint(0, K)); return f        # randomize the read-slot/trigger
a_rand = acc_over(_rand_trigger)
print(f"\n(A) FULL DOMAIN: output==answer-key on random X — trigger(pos6=0) {a_trig:.3f} ; fully-random(pos6 random) {a_rand:.3f}")
print(f"    -> the trigger is {'LOAD-BEARING' if a_trig - a_rand > 0.1 else 'NOT load-bearing'} (Δ {a_trig - a_rand:+.3f})")

# (B) degenerate uniform [t]*CTX (UNIVERSAL: reads task.ans)
print(f"\n(B) DEGENERATE [t]*{CTX}: output == the degenerate answer? (t where the answer key is defined)")
degen = []
for t in range(K):
    try:
        w = rule([t] * CTX)
    except (IndexError, KeyError):
        continue                                                              # t is not a valid selector for this rung
    degen.append((t, out([t] * CTX), w))
print(f"    {[f'{t}->{o}(want {w})' for t, o, w in degen]}  -> {sum(o == w for t, o, w in degen)}/{len(degen)} correct")

# (C) generality of the MECHANISM — single-pointer family only (needs a single spec['SEL'])
if "SEL" in spec:
    SEL = spec["SEL"]
    ln1g = m.transformer.h[1].ln_1.weight.detach().double().numpy(); ln1b = m.transformer.h[1].ln_1.bias.detach().double().numpy()
    def qk1(h):
        Wc = m.transformer.h[1].attn.c_attn.weight.detach().double().numpy(); bc = m.transformer.h[1].attn.c_attn.bias.detach().double().numpy()
        sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
    hits = 0; n = 300
    for _ in range(n):
        X = list(rng.randint(0, K, CTX - 1)) + [0]
        cap = {}; h = m.transformer.h[1].register_forward_pre_hook(lambda mod, ar: cap.__setitem__("r", ar[0].detach()[0].double().numpy()))
        with torch.no_grad():
            m(torch.tensor([X]))
        h.remove()
        peaks = [int(downstream_attn_pattern(cap["r"], cap["r"], ln1g, ln1b, *qk1(hh), dh)[POS].argmax()) for hh in range(nh)]
        hits += int(max(set(peaks), key=peaks.count) == SEL[X[0]])               # the modal head peak == SEL[X[0]]
    print(f"\n(C) MECHANISM off-manifold: L1 dereference modal peak == SEL[X[0]] on {hits}/{n} random inputs")
    mech = f"mechanism {hits}/{n}"
else:
    print(f"\n(C) MECHANISM off-manifold: the single-SEL dereference-peak check is N/A for this rung "
          f"(its mechanism — multi-pointer / marker-gated / compute — is read off-manifold in its own mechanism phase).")
    mech = "mechanism: per-rung (see this rung's mechanism phase)"

deg_ok = sum(o == w for t, o, w in degen)
print(f"\nRUNG-{a.rung} OFF-TASK: the account is {'GENERAL (holds off-manifold)' if a_trig > 0.9 else 'PARTLY task-fit'} "
      f"— domain {a_trig:.2f} (trigger) / {a_rand:.2f} (random read-slot) / degenerate {deg_ok}/{len(degen)} / {mech}.")
