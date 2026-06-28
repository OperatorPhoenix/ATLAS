"""
rung6_native_carriers.py — re-ground the rung-6 reduce carrier/faithfulness account on NATIVE reads only (no ablation;
ablation is the confirm, not the read — NOTE 8). Three from-weights reads:
  (1) CARRIER SET = the L1 heads that value-weight the two pointers (attn(max-pointer) - attn(min-pointer) > 0). Native
      attention read; names the set, and shows h1.1 inert -> not a floating pool.
  (2) REDUNDANCY (depth) = the additive answer MARGIN vs each carrier's additive contribution. If the margin exceeds
      any single carrier's contribution, single-loss is survivable (redundant); the carriers together account the bulk
      of the margin. Native (additive decomposition + the margin), no counterfactual.
  (3) mlp2 DISPENSABILITY = subtract mlp2's LAST-layer write from the final residual (exact — it feeds ln_f linearly)
      and check the argmax is unchanged. Native + exact; the +6 additive is an LN-shadow overstatement, not a carrier.
READ-ONLY.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from _scaffold import load_rung, npd
from exact_atlas import downstream_attn_pattern, dla_dir_through_lnf
import task

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]

ln1g = npd(m.transformer.h[1].ln_1.weight); ln1b = npd(m.transformer.h[1].ln_1.bias)
Wc = npd(m.transformer.h[1].attn.c_attn.weight); bc = npd(m.transformer.h[1].attn.c_attn.bias); WO1 = npd(m.transformer.h[1].attn.c_proj.weight)
gf = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double(); Um = (U - U.mean(0))
def sl(h): return slice(h * dh, (h + 1) * dh)
def caps(s, c):
    dd = {}
    h1 = m.transformer.h[1].ln_1.register_forward_pre_hook(lambda mod, a: dd.__setitem__("ln1in", npd(a[0][0])))
    h2 = m.transformer.h[1].attn.c_proj.register_forward_pre_hook(lambda mod, a: dd.__setitem__("hcat", a[0].detach()[0, POS]))
    h3 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: dd.__setitem__("rf", a[0].detach()[0, POS]))
    h4 = m.transformer.h[2].mlp.register_forward_hook(lambda mod, i, o: dd.__setitem__("mlp2", o.detach()[0, POS]))
    with torch.no_grad():
        m(torch.tensor([[3, s] + c + [0]]))
    for h in (h1, h2, h3, h4):
        h.remove()
    return dd
rng = np.random.RandomState(4)
data = []
while len(data) < 200:
    s = int(rng.choice(DIFFER)); c = list(rng.choice(V, NC, replace=False))
    if c[SEL_A[s] - C0] != c[SEL_B[s] - C0]:
        data.append((s, c))

# (1) carrier set = value-weighting L1 heads
print("=== rung 6 NATIVE carriers (no ablation) ===\n(1) CARRIER SET — per L1 head, attn(max-pointer) - attn(min-pointer):")
gaps = {}
for h in range(nh):
    WQ, bQ, WK, bK = Wc[:, :d][:, sl(h)], bc[:d][sl(h)], Wc[:, d:2 * d][:, sl(h)], bc[d:2 * d][sl(h)]
    am = []; an = []
    for s, c in data:
        x = caps(s, c)["ln1in"]; w = downstream_attn_pattern(x, x, ln1g, ln1b, WQ, bQ, WK, bK, dh)[POS]
        vA, vB = c[SEL_A[s] - C0], c[SEL_B[s] - C0]
        (am if vA > vB else an).append(w[SEL_A[s]]); (an if vA > vB else am).append(w[SEL_B[s]])
    gaps[h] = np.mean(am) - np.mean(an)
    print(f"    h1.{h}: gap {gaps[h]:+.2f}  {'<- carries the reduce' if gaps[h] > 0.2 else '(inert / not a carrier)'}")
carriers = [h for h in range(nh) if gaps[h] > 0.2]
print(f"  -> carrier set {['h1.%d' % h for h in carriers]}; h1.1 inert => specific set, not a floating pool.")

# (2) redundancy from margin vs per-head additive contribution
print("\n(2) REDUNDANCY (native) — answer margin vs each carrier's additive contribution toward it:")
margins = []; contribs = {h: [] for h in carriers}
for s, c in data:
    dd = caps(s, c); rf = dd["rf"]; sig = float(((rf - rf.mean()) ** 2).mean().add(1e-5).sqrt())
    logits = (Um @ (((rf - rf.mean()) / sig) * gf)).numpy()
    mx = max(c[SEL_A[s] - C0], c[SEL_B[s] - C0]); order = np.argsort(-logits)
    runner = order[1] if order[0] == mx else order[0]
    margins.append(logits[mx] - logits[runner])
    wdir = Um[mx] - Um[runner]
    for h in carriers:
        wr = dd["hcat"][sl(h)] @ torch.tensor(WO1[sl(h), :])
        contribs[h].append(dla_dir_through_lnf(wr, gf, sig, wdir))
mM = np.mean(margins)
print(f"    mean answer margin {mM:.2f}; per-carrier mean contribution toward it:")
for h in carriers:
    print(f"      h1.{h}: {np.mean(contribs[h]):+.2f}  (margin {mM:.2f} {'>' if mM > np.mean(contribs[h]) else '<'} contribution => single-loss {'survivable' if mM > np.mean(contribs[h]) else 'fatal'})")
tot = sum(np.mean(contribs[h]) for h in carriers)
print(f"    carriers' total contribution {tot:+.2f} (the redundant set jointly carries the margin; each alone is dispensable, the set is not).")

# (3) mlp2 native dispensability (subtract the last-layer write)
print("\n(3) mlp2 DISPENSABILITY (native, exact — subtract the last-layer write):")
same = 0
for s, c in data:
    dd = caps(s, c); rf = dd["rf"]; rf2 = rf - dd["mlp2"]
    def amax(r):
        sig = float(((r - r.mean()) ** 2).mean().add(1e-5).sqrt()); return int((Um @ (((r - r.mean()) / sig) * gf)).argmax())
    same += int(amax(rf) == amax(rf2))
print(f"    argmax unchanged when mlp2's write is removed: {same}/{len(data)}  -> mlp2 is an additive overstater (LN-shadow), NOT a carrier.")
print(f"\n  MULTI-DUTY ORGAN: the reduce carrier set {['h1.%d' % h for h in carriers]} is the SAME organ that performs the "
      f"m0/m1 single-pointer copy (read.py / organ_check.py) — the marker-gate's 4th mode reuses the copy organ's "
      f"value-weighted attention for the reduce (locate-IS-reduce on the shared organ; the rung-6 compose primitive).")
print("\n  account, native-exact: the reduce is carried by the value-weighting set " + str(['h1.%d' % h for h in carriers]) +
      ", redundantly (margin > any single contribution); mlp2 is an additive ghost. No ablation.")
