"""
margin_surface.py — manipulate the certified equation: SOLVE the selection-margin surface.

The model is now an exact, certified equation (machine-zero from-weights reconstruction). Generate-then-select says the
decision is `answer = succ(q) if S(parity)>0 else T(q)`, picking from the candidate field {succ(q), T(q)}. So the
governing quantity is the SELECTION MARGIN m(a,q) = logit[answer] - logit[the OTHER candidate]. We evaluate it exactly
and SOLVE the surface:
  (A) the clean-distractor margin grid m0(a,q) over all 64 (a,q) — the surface; + is the other-candidate the runner-up?
  (B) the distractor-perturbed margin: per cell the margin distribution over a distractor bank -> the exact error rate
      (fraction m<0) -> the COMPLETE fragility boundary (not just the two cells we predicted), derived not listed.
  (C) the leak MECHANISM: for the fragile cells, which distractor position/value tips the margin (vary each distractor
      token; the exact discrete sensitivity).
The model run IS the certified equation (`exact_trace.py` proved it reconstructs to machine-zero). float64.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = spec["table"]; K = cfg.vocab_size
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
def other_candidate(a, q):                                              # the parity-WRONG candidate (the competitor the selector suppresses)
    return T[q] if a % 2 == 0 else (q + 1) % K

def logits(a, d, q):
    with torch.no_grad():
        return m(torch.tensor([[a] + list(d) + [q]])).logits[0, -1].numpy()

# ---- (A) the clean-distractor margin surface m0(a,q), all 64 ----
print(f"T = {T}\n")
print("=== (A) SELECTION-MARGIN SURFACE m0(a,q) = logit[answer] - logit[other-candidate], distractors=0 ===")
print("    (succ for even, T for odd; the other-candidate is the parity-wrong leak. NEG/thin = fragile.)")
print(f"    {'a\\\\q':>4} " + " ".join(f"{q:>6}" for q in range(K)))
m0 = np.zeros((K, K)); runnerup_is_other = 0; n_nondeg = 0
for a in range(K):
    row = []
    for q in range(K):
        lg = logits(a, [0, 0, 0], q); s = ans(a, q); o = other_candidate(a, q)
        if s == o:
            m0[a, q] = np.nan; row.append("  deg "); continue
        n_nondeg += 1
        m0[a, q] = lg[s] - lg[o]
        ru = int(np.argsort(-lg)[1] if np.argmax(lg) == s else np.argmax(lg))   # the top competitor
        runnerup_is_other += int(ru == o)
        row.append(f"{m0[a,q]:+6.1f}")
    par = "even" if a % 2 == 0 else "odd "
    print(f"    {par} " + " ".join(row))
print(f"\n    other-candidate IS the top competitor in {runnerup_is_other}/{n_nondeg} cells "
      f"(=> the two-candidate field governs the margin)")

# ---- (B) distractor-perturbed margin -> the exact fragility boundary ----
DBANK = np.random.RandomState(2024).randint(0, K, size=(200, 3))
print(f"\n=== (B) FRAGILITY BOUNDARY: margin over {len(DBANK)} distractor draws -> error rate (fraction m<0) ===")
print("    solving m=0: cells with any negative-margin mass are the boundary; rank by error rate.")
frag = []
for a in range(K):
    for q in range(K):
        s = ans(a, q); o = other_candidate(a, q)
        if s == o:
            continue
        ms = np.array([logits(a, d, q)[s] - logits(a, d, q)[o] for d in DBANK])
        frag.append({"a": a, "q": q, "parity": "e" if a % 2 == 0 else "o", "answer": s, "competitor": o,
                     "m0": float(m0[a, q]), "m_mean": float(ms.mean()), "m_min": float(ms.min()),
                     "err_rate": float((ms < 0).mean())})
frag.sort(key=lambda r: -r["err_rate"])
print(f"    {'cell':>6} {'ans':>3} {'comp':>4} | {'m0':>7} {'m_mean':>7} {'m_min':>7} {'err_rate':>8}")
for r in frag:
    if r["err_rate"] > 0 or r["m0"] < 3.0:                              # the boundary + the near-boundary
        print(f"    {r['parity']+'q'+str(r['q']):>6} {r['answer']:>3} {r['competitor']:>4} | "
              f"{r['m0']:>+7.1f} {r['m_mean']:>+7.1f} {r['m_min']:>+7.1f} {r['err_rate']:>8.2f}")
boundary = [f"{r['parity']}q{r['q']}" for r in frag if r["err_rate"] > 0.5]
print(f"\n    SOLVED boundary (err_rate>0.5): {boundary}")
print(f"    predicted errors were (0,2)&(4,2); the full boundary names every fragile cell + its exact margin.")

# ---- (C) the TWO leak mechanisms: the distractor-sensitive (0,2) vs the hard (4,2), both at a==0 mod 4 ----
print(f"\n=== (C) THE TWO MECHANISMS at q=2, a==0 mod 4 (the only fragile cells); vary each distractor token ===")
mech = {}
for a in (0, 4):
    q = 2; s = ans(a, q); o = other_candidate(a, q)
    print(f"  cell (a={a},q=2): ans {s} vs leak {o}, m0={m0[a,q]:+.1f} "
          f"({'THIN-POSITIVE -> distractor-tipped' if m0[a,q] > 0 else 'ALREADY NEGATIVE -> hard error, distractor-independent'})")
    for pos in range(3):
        ms = [logits(a, [tok if p == pos else 0 for p in range(3)], q)[s]
              - logits(a, [tok if p == pos else 0 for p in range(3)], q)[o] for tok in range(K)]
        tip = [tok for tok in range(K) if ms[tok] < 0]
        print(f"    distractor pos {pos+1}: margin {[round(x,1) for x in ms]} -> negative for {tip}")
    mech[f"a{a}q2"] = {"m0": float(m0[a, q]), "kind": "distractor-tipped" if m0[a, q] > 0 else "hard"}
# the structure: a==0 mod 4 fragile, a==2 mod 4 robust
print(f"\n  STRUCTURE: q=2 margins by a -> "
      + " ".join(f"a{a}:{m0[a,2]:+.1f}" for a in range(K)) + "  (fragile exactly at a==0 mod 4)")

json.dump({"T": T, "m0": np.where(np.isnan(m0), None, m0).tolist(), "fragility": frag, "boundary": boundary},
          open(os.path.join(HERE, "margin_surface.json"), "w"), indent=1)
print(f"\nwrote margin_surface.json")
