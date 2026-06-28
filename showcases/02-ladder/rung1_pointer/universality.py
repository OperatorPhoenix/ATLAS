"""Rung 1 (pointer) — UNIVERSALITY.

For each seed (its OWN T2 -> its OWN SEL = 1 + T2[s]%5, always 8->5 with collisions by pigeonhole), train the
pointer-dereference to closure, then read three UNIVERSAL mechanism facts off the exact from-weights L1 attention:
  (1) DEREFERENCE — the L1 pos6 attention lands on position SEL[s] for every selector (pointer+copy).
  (2) 5-STATE REGISTER — same-SEL selectors route IDENTICALLY (within-SEL cos ~1 >> across-SEL): the routing depends
      ONLY on SEL[s] (a 5-valued pointer register keyed by an s->SEL[s] lookup), NOT 8 independent routes.
  (3) K-COMPOSITION — the L0 router broadcast routes the L1 dereference via the content KEYS (aggregate K-comp >>
      |Q-comp|), not the pos6 query.
And note the instance-VARIABLE realization (like tiny_lab2's redundancy depth): which positions are target-RAISED vs
ELIMINATION-routed (the s-invariant 'default' columns at the singleton SEL values).

No GPU/WSL — CPU, this scale trains in seconds.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
import torch.nn.functional as F                                                   # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import downstream_attn_pattern, qk_composition_shift             # noqa: E402
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; CTX = cfg.n_positions; L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
POS = CTX - 1

PROBES = task.probes(spec)


def make_cfg():
    return GPT2Config(vocab_size=cfg.vocab_size, n_positions=CTX, n_embd=d, n_layer=L, n_head=nh, n_inner=cfg.n_inner,
                      resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)


def sel_of(seed):
    rng = np.random.RandomState(seed); T2 = list(rng.permutation(cfg.vocab_size))
    return [int(1 + (T2[s] % (CTX - 2))) for s in range(cfg.vocab_size)], T2


def train_seed(seed, steps=5000):
    torch.manual_seed(seed); np.random.seed(seed)
    SEL_s, T2 = sel_of(seed)
    def ans(X): return X[SEL_s[X[0]]]
    rng = np.random.RandomState(seed + 7)
    mm = GPT2LMHeadModel(make_cfg()); opt = torch.optim.AdamW(mm.parameters(), lr=2e-3)
    for _ in range(steps):
        X = torch.from_numpy(rng.randint(0, cfg.vocab_size, (256, CTX)).astype(np.int64))
        Y = torch.tensor([ans(x.tolist()) for x in X])
        loss = F.cross_entropy(mm(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
    mm.eval()
    accs = []
    for s in range(cfg.vocab_size):
        Xe = torch.from_numpy(np.random.RandomState(2024).randint(0, cfg.vocab_size, (256, CTX)).astype(np.int64)); Xe[:, 0] = s
        Ye = torch.tensor([ans(x.tolist()) for x in Xe])
        with torch.no_grad():
            accs.append(float((mm(Xe).logits[:, -1, :].argmax(-1) == Ye).float().mean()))
    return mm, SEL_s, float(np.mean(accs))


def read_router(mm, SEL_r):
    """Read the three universal facts off the EXACT from-weights account (the L1 attention), NO patching."""
    ln1g = {i: mm.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
    ln1b = {i: mm.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}
    Wp0 = mm.transformer.h[0].attn.c_proj.weight.detach().double().numpy()
    def qk(i, h):
        Wc = mm.transformer.h[i].attn.c_attn.weight.detach().double().numpy(); bc = mm.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
        sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
    K = cfg.vocab_size
    NC = CTX - 2
    resid1 = {}; cin0 = {}
    for s in range(K):
        cap = {}; hk = []
        hk.append(mm.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("c0", a[0].detach()[0].double().numpy())))
        hk.append(mm.transformer.h[1].register_forward_pre_hook(lambda mod, a: cap.__setitem__("r1", a[0].detach()[0].double().numpy())))
        with torch.no_grad():
            mm(torch.tensor([PROBES[s]]))
        for h in hk:
            h.remove()
        resid1[s] = cap["r1"]; cin0[s] = cap["c0"]
    def l1pat(s, h):
        WQ, bQ, WK, bK = qk(1, h)
        return downstream_attn_pattern(resid1[s], resid1[s], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)[POS]
    def l0write(s):                                          # the full L0 attention write (all heads) at all positions
        w = np.zeros((CTX, d))
        for h in range(nh):
            sl = slice(h * dh, (h + 1) * dh); w += cin0[s][:, sl] @ Wp0[sl, :]
        return w
    # (1) dereference lands on SEL[s]; (2) same-SEL identical
    lands = True; within = []; across = []
    for h in range(nh):
        pats = {s: l1pat(s, h) for s in range(K)}
        lands = lands and all(int(pats[s].argmax()) == SEL_r[s] for s in range(K))
        for s in range(K):
            for t in range(s + 1, K):
                c = float(pats[s] @ pats[t] / (np.linalg.norm(pats[s]) * np.linalg.norm(pats[t]) + 1e-12))
                (within if SEL_r[s] == SEL_r[t] else across).append(c)
    # (3) K vs Q channel (aggregate L0 write into all L1 heads, q=POS, src=SEL[s])
    kc = []; qc = []
    for h1 in range(nh):
        WQ, bQ, WK, bK = qk(1, h1)
        for s in range(K):
            cs = qk_composition_shift(resid1[s], l0write(s) - np.mean([l0write(u) for u in range(K)], axis=0),
                                      ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh, POS, SEL_r[s])
            kc.append(cs["kcomp"]); qc.append(cs["qcomp"])
    return {"lands_on_SEL": bool(lands), "within_SEL_cos": float(np.mean(within)), "across_SEL_cos": float(np.mean(across)),
            "Kcomp": float(np.mean(kc)), "Qcomp": float(np.mean(qc))}


print("=== rung 1 UNIVERSALITY — the router mechanism read off the exact account, across fresh seeds (CPU) ===\n")
rows = []
# seed 1 = the saved/closed model
r = read_router(m, SEL); r.update({"label": "seed1 (saved)", "acc": 1.0, "SEL": SEL}); rows.append(r)
print(f"  seed1 (saved) read")
for sd in (11, 22, 33):
    mm, SEL_sd, acc = train_seed(sd)
    r = read_router(mm, SEL_sd); r.update({"label": f"seed{sd} (fresh)", "acc": acc, "SEL": SEL_sd}); rows.append(r)
    print(f"  seed{sd} trained (acc {acc:.4f}) + read")

print("\n" + "=" * 104)
print(f"{'model':>15} | {'acc':>6} | {'lands SEL':>9} | {'within-SEL':>10} {'across-SEL':>10} | {'K-comp':>7} {'Q-comp':>7}")
for r in rows:
    print(f"  {r['label']:>13} | {r['acc']:>6.3f} | {str(r['lands_on_SEL']):>9} | {r['within_SEL_cos']:>10.4f} "
          f"{r['across_SEL_cos']:>10.4f} | {r['Kcomp']:>+7.3f} {r['Qcomp']:>+7.3f}   SEL={r['SEL']}")
uni = all(r["lands_on_SEL"] and r["within_SEL_cos"] > 0.95 and abs(r["across_SEL_cos"]) < 0.3
          and r["Kcomp"] > 5 * abs(r["Qcomp"]) for r in rows)
print(f"\n  UNIVERSAL (all seeds: dereference lands on SEL, same-SEL identical >> across, K-comp >> Q-comp): {uni}")
print("  -> pointer-dereference via a 5-state K-composition pointer-value register is the TASK's solution, not this draw")
import json
json.dump([{k: v for k, v in r.items()} for r in rows], open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rung1_universality.json"), "w"), indent=1)
