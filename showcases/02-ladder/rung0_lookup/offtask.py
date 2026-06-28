"""
offtask.py — frontier #4, the DOMAIN OF VALIDITY (off-task). Does generate-then-select PERSIST or BREAK
off the task manifold? The exact equation is valid everywhere; the question is whether the STRUCTURE (mlp0 generates
{succ(q),T(q)} of the pos-4 token, mlp1 selects by pos-0 parity) is the model's GENERAL function or narrowly task-fit.

  (A) FULL DOMAIN MAP — err-rate over distractors for ALL 64 (a,q): where does the rule hold vs break (the boundary)?
  (B) DEGENERATE inputs — uniform [t,t,t,t,t] (distractors = the answer-relevant token): does the rule survive?
  (C) GENERALITY of the generate stage — for ON-TASK, UNIFORM, and RANDOM off-manifold inputs, does mlp0 STILL write a
      2-candidate field {succ(x),T(x)} of whatever token x sits at pos 4? (general generator) and does mlp1 STILL flip
      by pos-0 parity? (general selector).
float64 = exact. Native: decode_direction_to_tokens.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, numpy as np, json                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import decode_direction_to_tokens                                # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = spec["table"]; K = cfg.vocab_size; POS = task.POS
def succ(q): return (q + 1) % K
def rule(a, q): return succ(q) if a % 2 == 0 else T[q]                  # the learned function: parity(pos0), token(pos4)
gamma = m.transformer.ln_f.weight.detach().double().numpy(); U = m.lm_head.weight.detach().double().numpy()

def run(ids):
    cap = {}
    h = m.transformer.h[0].mlp.register_forward_hook(lambda mod, ip, o: cap.__setitem__("m0", o[0, POS].detach().double().numpy()))
    with torch.no_grad():
        lg = m(torch.tensor([ids])).logits[0, POS].double().numpy()
    h.remove()
    return lg, cap["m0"]
def mlp0_top2(m0):
    return [int(t) for t, _ in decode_direction_to_tokens(m0, U, topk=2, ln_gain=gamma)]

held = set(tuple(p) for p in spec["held"])
print(f"T = {T}\n=== (A) FULL DOMAIN MAP: err-rate over distractors for all 64 (a,q); where does generate-then-select hold? ===")
DB = np.random.RandomState(7).randint(0, K, size=(100, 3))
broken = []; robust = 0
for a in range(K):
    for q in range(K):
        errs = np.mean([int(np.argmax(run([a] + list(d) + [q])[0]) != rule(a, q)) for d in DB])
        if errs > 0.5:
            broken.append((a, q, errs))
        elif errs < 0.05:
            robust += 1
print(f"    robust cells (err<5%): {robust}/64 ;  broken cells (err>50%): {[(a,q,round(e,2)) for a,q,e in broken]}")
print(f"    -> generate-then-select holds across {robust}/64 of the input space; the ONLY breaks are "
      f"{[(a,q) for a,q,_ in broken]} (held-out: {[(a,q) in held for a,q,_ in broken]}).")

print(f"\n=== (B) DEGENERATE: uniform [t,t,t,t,t] (distractors = the token itself) ===")
print(f"    {'t':>2} {'out':>4} {'rule':>5} {'ok':>3} | mlp0 top-2 (want {{succ,T}})")
for t in range(K):
    lg, m0 = run([t] * 5); out = int(np.argmax(lg)); r = rule(t, t); cand = mlp0_top2(m0)
    print(f"    {t:>2} {out:>4} {r:>5} {'Y' if out==r else '.':>3} | {cand}  (want {{{succ(t)},{T[t]}}})")

print(f"\n=== (C) GENERALITY: does mlp0 generate the candidate field {{succ(x),T(x)}} of pos-4's token x, off-manifold? ===")
rng = np.random.RandomState(3)
def candidate_hit(ids):
    q = ids[POS]; lg, m0 = run(ids); cand = set(mlp0_top2(m0)); want = {succ(q), T[q]}
    return len(cand & want), out_is_rule(ids, lg)
def out_is_rule(ids, lg): return int(np.argmax(lg)) == rule(ids[0], ids[POS])
for label, gen in [("on-task [a,0,0,0,q]", lambda: [rng.randint(K), 0, 0, 0, rng.randint(K)]),
                   ("random off-manifold", lambda: list(rng.randint(K, size=5))),
                   ("uniform [t]*5", lambda: [rng.randint(K)] * 5)]:
    hits = []; rulematch = []
    for _ in range(40):
        ids = gen(); h, rm = candidate_hit(ids); hits.append(h); rulematch.append(rm)
    print(f"    {label:>22}: mlp0 surfaces {np.mean(hits):.2f}/2 of the pos-4 candidate pair ; output==rule {np.mean(rulematch):.0%}")
print(f"\n  -> if mlp0 surfaces ~2/2 candidates and output==rule even off-manifold, generate-then-select is the model's")
print(f"     GENERAL function (it generates candidates of whatever is at pos 4, selects by pos-0 parity), not task-fit.")

json.dump({"T": T, "broken": [[a, q, e] for a, q, e in broken], "robust": robust},
          open(os.path.join(HERE, "offtask.json"), "w"), indent=1)
print(f"\nwrote offtask.json")
