"""
rung6_read.py — READ rung 6's m3 (= max(content[SEL_A[s]], content[SEL_B[s]])) as a FAN-OF-FANS, off the exact
account. Two reads:
  (A) THE REDUCE (the fan locate): exact_behavior_decompose for m3, target=max(vA,vB), foil=min(vA,vB) over DIFFER
      selectors -> which component writes the LARGER of the two pointed values over the smaller (the new max-reduce).
      The copy organ brings BOTH values, so it nets ~0 on max-vs-min; the REDUCE shows the +DLA.
  (B) THE LOCATE (composition of shared sub-circuits): from-weights attention at read_pos per L1 head to the SEL_A[s]
      and SEL_B[s] positions, for markers 0/1/3. m0 should attend SEL_A, m1 SEL_B, and m3 BOTH — m3's locate = m0's +
      m1's locate through the SAME copy organ. Read HOW the two organ heads split the two locates.
Reuses exact_behavior_decompose + the int-tok shim + downstream_attn_pattern. READ-ONLY.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from _scaffold import load_rung, npd
from exact_atlas import exact_behavior_decompose, ln_shadow_factor, downstream_attn_pattern
import task

m, cfg, spec = load_rung(task.RUNG)
SEL_A = spec["SEL_A"]; SEL_B = spec["SEL_B"]; CPOS = spec["content_pos"]; POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]; C0 = CPOS[0]
L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
DIFFER = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
np.set_printoptions(precision=2, suppress=True)

class IntTok:
    def __call__(self, s, add_special_tokens=True, return_tensors=None):
        ids = [int(t) for t in s.split()]
        class R: pass
        r = R(); r.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return r
    def decode(self, ids): return " ".join(str(int(i)) for i in ids)
tok = IntTok()
def prm(mk, s, content): return " ".join(str(t) for t in ([mk, s] + content + [0]))

# ===== (A) the REDUCE — the fan for m3, max(vA,vB) over min(vA,vB) =====
print("=== rung 6 READ — m3 = max(content[SEL_A], content[SEL_B]); a fan-of-fans ===\n(A) THE REDUCE — fan: who writes the LARGER pointed value over the smaller? (target=max, foil=min, DIFFER selectors)")
rng = np.random.RandomState(5); agg = {}; resid_max = 0.0
for _ in range(60):
    s = int(rng.choice(DIFFER)); content = list(rng.choice(V, NC, replace=False))
    vA, vB = content[SEL_A[s] - C0], content[SEL_B[s] - C0]
    if vA == vB:
        continue
    fan = exact_behavior_decompose(m, tok, prm(3, s, content), str(max(vA, vB)), str(min(vA, vB)))
    resid_max = max(resid_max, abs(sum(fan["con"].values()) - fan["logit_diff"]))
    for key, dla in fan["con"].items():
        if isinstance(key, tuple) and key[0] in ("h", "mlp"):
            nm = f"h{key[1]}.{key[2]}" if key[0] == "h" else f"mlp{key[1]}"
            agg.setdefault(nm, []).append(float(dla))
print(f"  (closure) exact decomposition residual worst: {resid_max:.1e} (-> 0 by construction)")
rows = sorted([(nm, float(np.mean(v))) for nm, v in agg.items()], key=lambda r: -r[1])
for nm, dla in rows:
    flag = "  <- WRITES max over min (the REDUCE)" if dla > 0.5 else ("  (writes min / suppresses max)" if dla < -0.5 else "")
    print(f"    {nm:>6} | mean DLA(max-min) {dla:>+7.3f}{flag}")

# ===== (B) the LOCATE — attention at read_pos to SEL_A[s] / SEL_B[s], per L1 head, for m0/m1/m3 =====
print("\n(B) THE LOCATE — from-weights attn at read_pos to the SEL_A[s] and SEL_B[s] positions (avg over DIFFER), per L1 head:")
ln1g = {i: npd(m.transformer.h[i].ln_1.weight) for i in range(L)}; ln1b = {i: npd(m.transformer.h[i].ln_1.bias) for i in range(L)}
def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias); sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]
def cap_ln(content, mk, s):
    c = {}; hk = [m.transformer.h[i].ln_1.register_forward_pre_hook(lambda mod, a, i=i: c.__setitem__(i, npd(a[0][0]))) for i in range(L)]
    with torch.no_grad():
        m(torch.tensor([[mk, s] + content + [0]]))
    for h in hk:
        h.remove()
    return c
print(f"    {'head':>6} | {'marker':>6} | {'attn->SEL_A pos':>15} | {'attn->SEL_B pos':>15}")
rng2 = np.random.RandomState(9)
for h in range(nh):
    WQ, bQ, WK, bK = qk(1, h)
    for mk in (0, 1, 3):
        aA = []; aB = []
        for _ in range(40):
            s = int(rng2.choice(DIFFER)); content = list(rng2.choice(V, NC, replace=False))
            c = cap_ln(content, mk, s)
            w = downstream_attn_pattern(c[1], c[1], ln1g[1], ln1b[1], WQ, bQ, WK, bK, dh)[POS]
            aA.append(w[SEL_A[s]]); aB.append(w[SEL_B[s]])
        tag = ""
        if np.mean(aA) > 0.3 or np.mean(aB) > 0.3:
            tag = "  <- locate carrier"
        print(f"    h1.{h:>1} | {('m'+str(mk)):>6} | {np.mean(aA):>15.3f} | {np.mean(aB):>15.3f}{tag}")
    print()
print("  read: m3's REDUCE = the (A) writer; m3's LOCATE = the (B) heads attending BOTH SEL positions (= m0's locate +")
print("  m1's locate, the SAME copy organ). If both hold off the exact account, m3 is a fan-of-fans from shared parts.")
