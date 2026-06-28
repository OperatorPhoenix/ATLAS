"""Rung 6 (compose) — the EDIT / RETARGET pillar (native carve-outs + a function-change re-optimization).

Levers, pre-registered:
  E1 remove mlp2 (the from-weights carve-out, `recon_forward`, ZEROED — not mean-ablation) -> m3 max UNCHANGED (mlp2 is
     a dispensable backup; matches `native_carriers` (3): mlp2 is an additive overstater, not a carrier).
  E2 remove the organ {h1.0,h1.2,h1.3} (carve-out) -> m3 COLLAPSES (the locate+reduce is necessary — the organ is the
     reduce carrier set, `native_carriers` (1)).
  RETARGET (the function-change EDIT): in-place FAN RESHAPE of the L1 reduce + MLPs on the JOINT objective
     {m0->derefA, m1->derefB, m2->2nd-largest UNCHANGED, m3 -> MIN (was max)} by constrained re-optimization (the rung-5
     retarget method — derive the new objective, re-optimize the reduce-writers, verify). Pre-registered: m3->min; the
     others held iff the reduce-carriers have slack (the coupling measures the shared-organ slack).
The answer key is `task.py`.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import itertools                                                                  # noqa: E402
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
import torch.nn as nn                                                             # noqa: E402
from _scaffold import load_rung                                                    # noqa: E402
from native_compiler import recon_forward                                         # noqa: E402  (the from-weights carve-out)
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; C0 = CPOS[0]
POS = spec.get("read_pos", cfg.n_positions - 1); V = cfg.vocab_size; NC = spec["n_content"]
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]; ORGAN = [0, 2, 3]


def gen_m3(n, seed):
    rng = np.random.RandomState(seed); out = []
    while len(out) < n:
        s = int(rng.choice(DIFFER)); c = list(rng.choice(V, NC, replace=False))
        if c[SEL_A[s] - C0] != c[SEL_B[s] - C0]:
            out.append((s, c))
    return out


def m3_acc(remove, data):
    ok = 0
    for s, c in data:
        logits, _, _, _ = recon_forward(m, [3, s] + c + [0], remove=remove)
        ok += int(int(np.argmax(logits[POS])) == max(c[SEL_A[s] - C0], c[SEL_B[s] - C0]))
    return ok / len(data)


# ===== E1 / E2 — native carve-outs (ZEROED, not mean-ablation) =====
data = gen_m3(400, 7)
ORGAN_KEYS = {("h", 1, h) for h in ORGAN}
print("=== rung 6 EDIT / RETARGET (native carve-outs + a function-change re-optimization) ===\n(levers, pre-registered)")
b = m3_acc(set(), data)
e1 = m3_acc({("mlp", 2)}, data)
e2 = m3_acc(ORGAN_KEYS, data)
print(f"  baseline m3 acc {b:.3f}")
print(f"  E1 remove mlp2  -> m3 {e1:.3f}  (pre-reg: UNCHANGED/dispensable -> {'OK' if e1 > 0.95 else 'no'})")
print(f"  E2 remove organ -> m3 {e2:.3f}  (pre-reg: COLLAPSES/necessary  -> {'OK' if e2 < 0.6 else 'no'})")

# ===== RETARGET: m3 max -> MIN, fan reshape of the reduce-writers on the joint objective =====
print("\n(retarget m3: max -> MIN; reshape L1 attn + mlp1 + mlp2 on the joint objective)")
def base_tgt(mk, s, c):
    return c[SEL_A[s] - C0] if mk == 0 else c[SEL_B[s] - C0] if mk == 1 else sorted(c)[NC - 2] if mk == 2 else max(c[SEL_A[s] - C0], c[SEL_B[s] - C0])
def retgt(mk, s, c):                                                   # RETARGET: m3 -> MIN
    return min(c[SEL_A[s] - C0], c[SEL_B[s] - C0]) if mk == 3 else base_tgt(mk, s, c)
def gen(n, seed, tfn):
    rng = np.random.RandomState(seed); ids = []; Y = []; mk = []
    for _ in range(n):
        mm = rng.randint(4); s = rng.randint(8); c = list(rng.choice(V, NC, replace=False))
        ids.append([mm, s] + c + [0]); Y.append(tfn(mm, s, c)); mk.append(mm)
    return torch.tensor(ids), torch.tensor(Y, dtype=torch.long), np.array(mk)

mr, _, _ = load_rung(task.RUNG)                                        # a fresh model instance to re-optimize
for p in mr.parameters():
    p.requires_grad_(False)
ps = [p for n, p in mr.named_parameters() if ("h.1.attn" in n or "h.1.mlp" in n or "h.2.mlp" in n)]
for p in ps:
    p.requires_grad_(True)
Xtr, Ytr, _ = gen(6000, 1, retgt); opt = torch.optim.Adam(ps, lr=1e-3); rng = np.random.RandomState(0)
for _ in range(4000):
    i = rng.randint(0, Xtr.shape[0], 256)
    loss = nn.functional.cross_entropy(mr(Xtr[i]).logits[:, POS, :], Ytr[i]); opt.zero_grad(); loss.backward(); opt.step()

# verify: m3 -> MIN exhaustive (all content sets), others held
allsets = list(itertools.combinations(range(V), NC))
def m3min(model):
    ok = 0; n = 0
    for s in DIFFER:
        for c in allsets:
            cc = list(c)
            if cc[SEL_A[s] - C0] == cc[SEL_B[s] - C0]:
                continue
            with torch.no_grad():
                o = int(model(torch.tensor([[3, s] + cc + [0]])).logits[0, POS].argmax())
            ok += int(o == min(cc[SEL_A[s] - C0], cc[SEL_B[s] - C0])); n += 1
    return ok / n
Xh, Yh, mkh = gen(3000, 88, base_tgt)
with torch.no_grad():
    pr = mr(Xh).logits[:, POS, :].argmax(1).numpy()
held = {t: float(np.mean([pr[i] == int(Yh[i]) for i in range(len(pr)) if mkh[i] == t])) for t in range(3)}
print(f"  m3 -> MIN (exhaustive DIFFER x content sets): {m3min(mr):.3f}")
print(f"  held: m0 {held[0]:.3f}  m1 {held[1]:.3f}  m2 (2nd-largest) {held[2]:.3f}")
print("\n  read: m3->min high + m0/m1/m2 held => clean reduce retarget (the reduce-writers had slack). m0/m1 drop =>")
print("  the SHARED organ coupled (the reduce lives in the copy organ's attention).")
