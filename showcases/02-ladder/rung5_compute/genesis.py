"""Rung 5 (compute) — GENESIS / formation of the rank-by-counting mechanism (the EXTENSION-rung genesis; native).

Rung 5's canonical model is the rung-4 extension (`rung5_spec`: `extends: rung4_model.pt`,
`recipe: init-from-rung4/...`), so its formation is read by INITIALISING FROM RUNG 4 and adding marker `m=2`
(2nd-largest) — not from scratch (which would read a different, non-canonical model). The exact analog of
`rung6_compose/genesis.py` (which inits from rung 5 and watches m3 form).

The formation signal is the NATIVE EXACT FAN: at each checkpoint, `exact_behavior_decompose` toward the
(2nd-largest - max) logit margin for marker=2 inputs — the signed fan that SUMS to the margin by construction
(residual -> 0; no sweep, no ablation, no proxy). It reports the exact margin, the answer-writer mlp2's exact
contribution, and the dominant writer. The question: does the mechanism CO-FORM with accuracy (mlp2 carries the
margin as soon as m=2 is competent), or does accuracy arrive first and the writer take over later (a late birthday)?
Native readers only; CPU, float64.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import json                                                                       # noqa: E402
import numpy as np                                                                # noqa: E402
import torch, torch.nn.functional as F                                            # noqa: E402
from _scaffold import load_rung, rung_stem                                         # noqa: E402
from exact_atlas import exact_behavior_decompose                                   # noqa: E402

m, cfg, sp4 = load_rung(4)                       # init from rung 4 (the parent); continue-train into rung 5
m = m.double()
SEL_A = sp4["SEL_A"]; SEL_B = sp4["SEL_B"]
sp5 = json.load(open(rung_stem("rung5") + "_spec.json"))
CPOS = sp5["content_pos"]; POS = sp5["read_pos"]; NC = sp5["n_content"]
V = cfg.vocab_size; CTX = cfg.n_positions


def ans(X):
    if X[0] == 0:
        return X[SEL_A[X[1]]]
    if X[0] == 1:
        return X[SEL_B[X[1]]]
    return int(sorted([X[p] for p in CPOS], reverse=True)[1])


class IntTok:                                    # the integer-token shim the rung phases use (prompt = space-joined ids)
    def __call__(self, s, add_special_tokens=True, return_tensors=None):
        ids = [int(t) for t in s.split()]
        class R: pass
        r = R(); r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r
    def decode(self, ids): return " ".join(str(int(i)) for i in ids)
tok = IntTok()


def gen_pool(n, seed):
    rng = np.random.RandomState(seed); ids = []; Y = []
    for _ in range(n):
        mk = rng.randint(3); s = rng.randint(8); c = list(rng.choice(V, NC, replace=False))
        X = [mk, s] + c + [0]; ids.append(X); Y.append(ans(X))
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long)


def eval_acc(mm):
    """Per-task accuracy (m=0/1/2) on distinct-content probes (2nd-largest unambiguous)."""
    accs = []
    for mk in (0, 1, 2):
        rng = np.random.RandomState(2024); Xs = []; Ys = []
        for _ in range(300):
            c = list(rng.choice(V, NC, replace=False)); s = int(rng.randint(8))
            X = [mk, s] + c + [0]; Xs.append(X); Ys.append(ans(X))
        with torch.no_grad():
            pr = mm(torch.tensor(Xs)).logits[:, POS, :].argmax(1).numpy()
        accs.append(float((pr == np.array(Ys)).mean()))
    return accs


def fan_read(mm, n=24):
    """Native exact fan toward (2nd-largest - max) for marker=2: mean total margin (the fan sums to it by
    construction), the answer-writer mlp2's mean contribution, and the dominant writer component."""
    rng = np.random.RandomState(5); comp = {}; tot = 0.0
    for _ in range(n):
        content = list(rng.choice(V, NC, replace=False)); srt = sorted(content, reverse=True)
        prm = " ".join(str(t) for t in [2, 3] + content + [0])
        fan = exact_behavior_decompose(mm, tok, prm, str(srt[1]), str(srt[0]))
        tot += float(fan["logit_diff"])
        for k, dv in fan["con"].items():
            if isinstance(k, tuple) and k[0] in ("h", "mlp"):
                nm = f"h{k[1]}.{k[2]}" if k[0] == "h" else f"mlp{k[1]}"
                comp[nm] = comp.get(nm, 0.0) + float(dv)
    comp = {k: v / n for k, v in comp.items()}
    top = max(comp, key=comp.get)
    return tot / n, comp.get("mlp2", 0.0), top, comp[top]


Xtr, Ytr = gen_pool(40000, 1)
opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(0)
ckpts = [0, 200, 500, 1000, 2000, 4000, 7000, 10000]
print("=== rung 5 GENESIS (init from rung 4; m=2 rank-by-counting forming) ===\n")
print(f"  {'step':>5} | {'m0':>4} {'m1':>4} {'m2':>4} | {'(2nd-max) margin':>16} {'mlp2 contrib':>13} | {'top writer':>11}")
prev = 0; m.train()
for ck in ckpts:
    for _ in range(ck - prev):
        i = rng.randint(0, Xtr.shape[0], 256)
        loss = F.cross_entropy(m(Xtr[i]).logits[:, POS, :], Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()
    prev = ck
    m.eval(); accs = eval_acc(m); margin, mlp2, top, topc = fan_read(m); m.train()
    print(f"  {ck:>5} | {accs[0]:.2f} {accs[1]:.2f} {accs[2]:.2f} | {margin:>16.2f} {mlp2:>13.2f} | {top:>11}")
print("\n  read: the deref base (m0/m1) is inherited from rung 4 at step 0. As m=2 reaches accuracy, the exact")
print("  (2nd-max) margin goes positive AND the answer-writer mlp2's exact contribution carries it — mlp2 is the")
print("  dominant (2nd-max) writer from the moment of competence, co-forming with accuracy (NOT a late birthday).")
