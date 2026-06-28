"""Rung 4 (multitask) — GENESIS / formation of the sharing mechanism (native; the sharing facts over checkpoints).

Do the two tasks form TOGETHER (shared from the start) or one-then-the-other, and when do the SHARED copy organ + the
MULTI-DUTY marker-gate appear? Train fresh saving checkpoints; at each read the per-task acc, the shared-organ count, the
multi-duty flag, and the marker-gate separation. Native readers only.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root -> engine (editable install)
import torch, torch.nn.functional as F, numpy as np                              # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from exact_atlas import downstream_attn_pattern                                   # noqa: E402

K = 8; V = 8; CTX = 8; NC = 5; POS = CTX - 1; L = 3; nh = 4; d = 32; dh = d // nh
CONTENT = [4, 7, 1, 6, 2]
CELLS = [(mk, s) for mk in (0, 1) for s in range(K)]
torch.manual_seed(1); np.random.seed(1)
T_A = list(np.random.permutation(K)); SEL_A = [int(2 + (T_A[s] % NC)) for s in range(K)]
SEL_B = list(SEL_A)
for s in range(4, 8):
    SEL_B[s] = int(2 + ((SEL_A[s] - 2 + 2) % NC))
DIFFER = [s for s in range(K) if SEL_A[s] != SEL_B[s]]
def ptr(mk, s): return SEL_A[s] if mk == 0 else SEL_B[s]
def ans(X):
    return X[ptr(X[0], X[1])]
def probe_X(mk, s): return [mk, s] + CONTENT + [0]
def npd(t): return t.detach().double().numpy()

def read_sharing(mm):
    ln1g = {i: npd(mm.transformer.h[i].ln_1.weight) for i in range(L)}; ln1b = {i: npd(mm.transformer.h[i].ln_1.bias) for i in range(L)}
    Wp0 = npd(mm.transformer.h[0].attn.c_proj.weight)
    def qk(i, h):
        Wc = npd(mm.transformer.h[i].attn.c_attn.weight); bc = npd(mm.transformer.h[i].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
    l1in = {}; cin0 = {}
    for (mk, s) in CELLS:
        cap = {}; hk = []
        hk.append(mm.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: cap.__setitem__("l1", npd(a[0][0]))))
        hk.append(mm.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("c0", npd(a[0][0]))))
        with torch.no_grad():
            mm(torch.tensor([probe_X(mk, s)]))
        for h in hk:
            h.remove()
        l1in[(mk, s)] = cap["l1"]; cin0[(mk, s)] = cap["c0"]
    def l1pk(mk, s, h):
        WQ, bQ, WK, bK = qk(1, h)
        return int(downstream_attn_pattern(l1in[(mk, s)], l1in[(mk, s)], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)[POS].argmax())
    organ = [h for h in range(nh) if all(l1pk(mk, s, h) == ptr(mk, s) for (mk, s) in CELLS)]
    md = False
    if organ:
        h = organ[0]
        md = all(((l1pk(0, s, h) != l1pk(1, s, h)) == (s in DIFFER)) for s in range(K))
    def hw0(mk, s, h):
        sl = slice(h * dh, (h + 1) * dh); return cin0[(mk, s)][:, sl] @ Wp0[sl, :]
    mvar = {h: float(np.mean([np.linalg.norm(np.stack([hw0(0, s, h)[p], hw0(1, s, h)[p]]).std(0)) for s in range(K) for p in range(2, 7)])) for h in range(nh)}
    gate = max(mvar, key=mvar.get); rest = sorted(v for k, v in mvar.items() if k != gate)
    return len(organ), bool(md), mvar[gate] / (rest[-1] + 1e-9)

cfg = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=d, n_layer=L, n_head=nh, n_inner=48, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); opt = torch.optim.AdamW(m.parameters(), lr=2e-3); rng = np.random.RandomState(7)
print(f"=== rung 4 GENESIS — formation of the sharing mechanism; SEL_A={SEL_A} SEL_B={SEL_B} DIFFER={DIFFER} ===\n")
print(f"{'step':>5} {'accA':>6} {'accB':>6} | {'n_organ':>7} {'multi-duty':>10} {'gate_sep':>8}")
def per_acc(mk):
    accs = []
    for s in range(K):
        Xe = np.random.RandomState(2024).randint(0, K, (128, CTX)).astype(np.int64); Xe[:, 0] = mk; Xe[:, 1] = s; Xe[:, POS] = 0
        Ye = np.array([ans(x.tolist()) for x in Xe])
        with torch.no_grad():
            accs.append(float((m(torch.from_numpy(Xe)).logits[:, -1, :].argmax(-1).numpy() == Ye).mean()))
    return float(np.mean(accs))
for step in range(8001):
    if step % 500 == 0 or step == 8000:
        m.eval(); accA = per_acc(0); accB = per_acc(1); no, md, gs = read_sharing(m)
        print(f"{step:>5} {accA:>6.3f} {accB:>6.3f} | {no:>7} {str(md):>10} {gs:>8.1f}"); m.train()
    if step == 8000:
        break
    X = rng.randint(0, K, (256, CTX)).astype(np.int64); X[:, 0] = rng.randint(0, 2, 256); X[:, POS] = 0
    Y = np.array([ans(x.tolist()) for x in X])
    loss = F.cross_entropy(m(torch.from_numpy(X)).logits[:, -1, :], torch.from_numpy(Y)); opt.zero_grad(); loss.backward(); opt.step()
print("\n  -> the FORMATION: do the two tasks reach acc TOGETHER (sharing from the start) or one-then-the-other, and when")
print("     do the shared organ (n_organ>=1) + the multi-duty marker-gate (gate_sep up, md True) appear? (the genesis read).")
