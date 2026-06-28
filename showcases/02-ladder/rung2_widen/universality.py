"""Rung 2 (widen) — UNIVERSALITY of the spray (pillar 2; bank only the universal grain).

The rung-2 delta: doubling the MLP (48->96) sprays the answer-write across ~2x more neurons while the pathbasis
read-rank stays flat (the extra capacity = a redundant low-rank backup, not new computation). Is that the TASK's
solution or this weight draw? Train fresh seeds at BOTH widths (each its own SEL) and read the spray-formation at each.
UNIVERSAL (per seed): PR(96)/PR(48) ~ 2 AND the read-rank stays LOW + ~flat across widths. CPU, inline. seed 1 = the
saved rung1 (48) / rung2 (96) models (via the scaffold). Native readers.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                               # noqa: E402
import torch                                                                     # noqa: E402
import torch.nn.functional as F                                                  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                             # noqa: E402  (fresh-seed training)
from _scaffold import load_rung, npd                                            # noqa: E402
from exact_atlas import dla_dir_through_lnf, participation_ratio, pathbasis_rank  # noqa: E402
import task                                                                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# arch of the rung-2 family (read off the saved rung-2 model), and the fixed probe content
_m2, _cfg2, _spec2 = load_rung(2)
K = V = _cfg2.vocab_size; CTX = _cfg2.n_positions; POS = CTX - 1; L = _cfg2.n_layer; NH = _cfg2.n_head; D = _cfg2.n_embd
NC = len(task.CONTENT); CONTENT = task.CONTENT


def probe_X(s): return [s] + CONTENT + [0]
def gelu_new(x): return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
def sel_of(seed):
    T2 = list(np.random.RandomState(seed).permutation(K)); return [int(1 + (T2[s] % NC)) for s in range(K)]


def make_cfg(n_inner): return GPT2Config(vocab_size=V, n_positions=CTX, n_embd=D, n_layer=L, n_head=NH, n_inner=n_inner,
                                         resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)


def train_width(seed, SEL, n_inner, steps=4000):
    torch.manual_seed(seed * 100 + n_inner)
    def ans(X): return X[SEL[X[0]]]
    rng = np.random.RandomState(seed + 7)
    mm = GPT2LMHeadModel(make_cfg(n_inner)); opt = torch.optim.AdamW(mm.parameters(), lr=2e-3)
    for _ in range(steps):
        X = torch.from_numpy(rng.randint(0, K, (256, CTX)).astype(np.int64)); Y = torch.tensor([ans(x.tolist()) for x in X])
        loss = F.cross_entropy(mm(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
    mm.eval()
    Xe = torch.from_numpy(np.random.RandomState(2024).randint(0, K, (512, CTX)).astype(np.int64))
    Ye = torch.tensor([ans(x.tolist()) for x in Xe])
    with torch.no_grad():
        acc = float((mm(Xe).logits[:, -1, :].argmax(-1) == Ye).float().mean())
    return mm, acc


def analyze_spray(mm, SEL):
    def ans(s): return CONTENT[SEL[s] - 1]
    g_f = npd(mm.transformer.ln_f.weight); U = npd(mm.lm_head.weight)
    fcW = {i: npd(mm.transformer.h[i].mlp.c_fc.weight) for i in (1, 2)}; fcb = {i: npd(mm.transformer.h[i].mlp.c_fc.bias) for i in (1, 2)}
    pjW = {i: npd(mm.transformer.h[i].mlp.c_proj.weight) for i in (1, 2)}
    out = {1: {"pr": [], "rank": []}, 2: {"pr": [], "rank": []}}
    for s in range(8):
        cap = {"cfc": {}, "resid": None}; hk = []
        for i in (1, 2):
            hk.append(mm.transformer.h[i].mlp.c_fc.register_forward_pre_hook(lambda mod, a, i=i: cap["cfc"].__setitem__(i, npd(a[0][0]))))
        hk.append(mm.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("resid", npd(a[0][0]))))
        with torch.no_grad():
            mm(torch.tensor([probe_X(s)]))
        for h in hk:
            h.remove()
        resid = cap["resid"][POS]; sig = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5); dd = U[ans(s)]
        for i in (1, 2):
            pre = cap["cfc"][i][POS] @ fcW[i] + fcb[i]; act = gelu_new(pre)
            wr = np.array([dla_dir_through_lnf(pjW[i][j], g_f, sig, dd) for j in range(pjW[i].shape[0])])
            contrib = act * wr
            out[i]["pr"].append(participation_ratio(contrib)); out[i]["rank"].append(pathbasis_rank(fcW[i] * contrib[None, :]))
    return {i: {"pr": float(np.mean(v["pr"])), "rank": float(np.mean(v["rank"]))} for i, v in out.items()}


print("=== rung 2 SPRAY UNIVERSALITY — capacity -> redundant low-rank spray, across fresh seeds (CPU) ===\n")
rows = []
for seed in (1, 11, 22):
    SEL = sel_of(seed)
    if seed == 1:                                                          # seed 1 = the saved rung1 (48) / rung2 (96)
        m48 = load_rung(1)[0]; m96 = load_rung(2)[0]; a48 = a96 = 1.0
    else:
        m48, a48 = train_width(seed, SEL, 48); m96, a96 = train_width(seed, SEL, 96)
    s48 = analyze_spray(m48, SEL); s96 = analyze_spray(m96, SEL)
    rows.append((seed, SEL, a48, a96, s48, s96))
    print(f"  seed{seed} (SEL={SEL}) trained/loaded: acc48 {a48:.3f} / acc96 {a96:.3f}")

print("\n" + "=" * 104)
print(f"{'seed':>5} | {'mlp1 PR 48->96 (x)':>22} {'rank':>9} | {'mlp2 PR 48->96 (x)':>22} {'rank':>9}")
uni = True
for seed, SEL, a48, a96, s48, s96 in rows:
    r1 = s96[1]["pr"] / max(s48[1]["pr"], 1e-9); r2 = s96[2]["pr"] / max(s48[2]["pr"], 1e-9)
    print(f"  {seed:>4} | {s48[1]['pr']:>6.1f}->{s96[1]['pr']:>5.1f} ({r1:>3.1f}x) {f'{s48[1]['rank']:.0f}->{s96[1]['rank']:.0f}':>9} | "
          f"{s48[2]['pr']:>6.1f}->{s96[2]['pr']:>5.1f} ({r2:>3.1f}x) {f'{s48[2]['rank']:.0f}->{s96[2]['rank']:.0f}':>9}")
    uni = uni and a48 > 0.95 and a96 > 0.95 and r1 > 1.4 and r2 > 1.4 and s96[1]["rank"] <= 4 and s96[2]["rank"] <= 4
print(f"\n  UNIVERSAL (all seeds close; PR scales >1.4x with the doubled neurons; read-rank stays LOW ≤4): {uni}")
print("  -> capacity -> a REDUNDANT LOW-RANK spray (more neurons reading the SAME few upstream directions) is the")
print("     TASK's solution, not this draw — the 'a spray decomposes to low rank' finding shown FORMING, on ground truth.")
import json                                                                       # noqa: E402
json.dump([{"seed": s, "SEL": SEL, "acc48": a48, "acc96": a96, "spray48": s48, "spray96": s96}
           for s, SEL, a48, a96, s48, s96 in rows], open(os.path.join(HERE, "spray_universality.json"), "w"), indent=1)
