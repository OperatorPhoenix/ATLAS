"""Rung 2 (widen) — GENESIS / formation of the pointer-dereference circuit (native; the dereference-family formation).

Does the pointer-dereference circuit form GRADUALLY or suddenly, and in what ORDER (router register / copy / the rung-2
spray)? Train fresh (rung-2 width n_inner=96) saving checkpoints, and read the mechanism at each: accuracy, the register
crispness (within-SEL L1 attention cosine), the K-composition routing, and the answer-writer spray (PR + read-rank).
Native readers only; trains the dereference family at rung-2 width (the shared rung1/rung2 formation read).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root -> engine (editable install)
import math                                                                       # noqa: E402
import torch, torch.nn.functional as F, numpy as np                              # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from exact_atlas import downstream_attn_pattern, qk_composition_shift, dla_dir_through_lnf, participation_ratio, pathbasis_rank  # noqa: E402

K = 8; V = 8; CTX = 7; NC = 5; POS = CTX - 1; L = 3; NH = 4; D = 32; dh = D // NH
CONTENT = [4, 7, 1, 6, 2]
def probe_X(s): return [s] + CONTENT + [0]
def gelu_new(x): return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
def npd(t): return t.detach().double().numpy()
torch.manual_seed(1); np.random.seed(1)
T2 = list(np.random.permutation(K)); SEL = [int(1 + (T2[s] % NC)) for s in range(K)]
def ans(s): return CONTENT[SEL[s] - 1]
def answer_token(X): return X[SEL[X[0]]]

def read_mech(m):
    m = m.double().eval()
    ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias); Wp0 = npd(m.transformer.h[0].attn.c_proj.weight)
    g_f = npd(m.transformer.ln_f.weight); Uu = npd(m.lm_head.weight)
    fcW = npd(m.transformer.h[1].mlp.c_fc.weight); fcb = npd(m.transformer.h[1].mlp.c_fc.bias); pjW = npd(m.transformer.h[1].mlp.c_proj.weight)
    def qk(i, h):
        Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :D][:, sl], bc[:D][sl], Wc[:, D:2 * D][:, sl], bc[D:2 * D][sl]
    R1 = {}; CIN0 = {}; CFC = {}; RESID = {}
    for s in range(8):
        cap = {}; hk = []
        hk.append(m.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("c0", npd(a[0][0]))))
        hk.append(m.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("r1", npd(a[0][0]))))
        hk.append(m.transformer.h[1].mlp.c_fc.register_forward_pre_hook(lambda mod, a: cap.__setitem__("cfc", npd(a[0][0]))))
        hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("rf", npd(a[0][0]))))
        with torch.no_grad():
            m(torch.tensor([probe_X(s)]))
        for h in hk:
            h.remove()
        R1[s] = cap["r1"]; CIN0[s] = cap["c0"]; CFC[s] = cap["cfc"]; RESID[s] = cap["rf"]
    # register crispness (within-SEL vs across) + lands
    within = []; across = []; lands = 0; tot = 0
    for hh in range(NH):
        pats = {s: downstream_attn_pattern(R1[s], R1[s], ln1g, ln1b, *qk(1, hh), dh)[POS] for s in range(8)}
        for s in range(8):
            tot += 1; lands += int(pats[s].argmax() == SEL[s])
            for t in range(s + 1, 8):
                c = float(pats[s] @ pats[t] / (np.linalg.norm(pats[s]) * np.linalg.norm(pats[t]) + 1e-12))
                (within if SEL[s] == SEL[t] else across).append(c)
    # K-comp
    kc = []
    for h1 in range(NH):
        for s in range(8):
            w = np.zeros((CTX, D))
            for h0 in range(NH):
                sl = slice(h0 * dh, (h0 + 1) * dh); w += CIN0[s][:, sl] @ Wp0[sl, :]
            cs = qk_composition_shift(R1[s], w - np.mean([sum(CIN0[u][:, slice(hh0 * dh, (hh0 + 1) * dh)] @ Wp0[slice(hh0 * dh, (hh0 + 1) * dh), :] for hh0 in range(NH)) for u in range(8)], axis=0),
                                      ln1g, ln1b, *qk(1, h1), dh, POS, SEL[s])
            kc.append(cs["kcomp"])
    # spray PR + read-rank (mlp1)
    prs = []; ranks = []
    for s in range(8):
        resid = RESID[s][POS]; sig = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5)
        pre = CFC[s][POS] @ fcW + fcb; act = gelu_new(pre)
        wr = np.array([dla_dir_through_lnf(pjW[j], g_f, sig, Uu[ans(s)]) for j in range(pjW.shape[0])])
        contrib = act * wr; prs.append(participation_ratio(contrib)); ranks.append(pathbasis_rank(fcW * contrib[None, :]))
    return {"lands": lands / tot, "within": float(np.mean(within)), "across": float(np.mean(across)),
            "kcomp": float(np.mean(kc)), "pr": float(np.mean(prs)), "rank": float(np.mean(ranks))}

print(f"=== rung GENESIS — formation of the pointer-dereference circuit over training (n_inner=96); SEL={SEL} ===\n")
cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=D, n_layer=L, n_head=NH, n_inner=96, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(7)
print(f"{'step':>5} {'acc':>6} | {'register(within/across)':>24} {'lands':>6} | {'K-comp':>7} | {'spray PR':>9} {'read-rank':>9}")
for step in range(3001):
    if step % 300 == 0:
        m.eval()
        Xe = torch.from_numpy(np.random.RandomState(2024).randint(0, K, (256, CTX)).astype(np.int64))
        with torch.no_grad():
            acc = float((m(Xe).logits[:, -1, :].argmax(-1) == torch.tensor([answer_token(x.tolist()) for x in Xe])).float().mean())
        r = read_mech(m)
        print(f"{step:>5} {acc:>6.3f} | {r['within']:>11.3f} / {r['across']:<10.3f} {r['lands']:>6.2f} | "
              f"{r['kcomp']:>+7.3f} | {r['pr']:>9.1f} {r['rank']:>9.1f}")
        m.train()
    if step == 3000:
        break
    X = torch.from_numpy(rng.randint(0, K, (256, CTX)).astype(np.int64)); Y = torch.tensor([answer_token(x.tolist()) for x in X])
    loss = F.cross_entropy(m(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
print("\n  -> the FORMATION order: read down the columns — does the register (within-SEL crispness) + K-comp form BEFORE,")
print("     WITH, or AFTER accuracy saturates, and does the spray (PR/rank) form gradually or jump? (the genesis read).")
