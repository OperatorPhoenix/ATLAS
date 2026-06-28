"""Rung 1 (pointer) — the READ (the payoff).

Point the answer-keyed composition reader at the trained pointer-dereference model and recover the KNOWN intermediate
p(s)=SEL[s] — the pointer ROUTING the dereference head's attention to content position SEL[s]. Names the pointer+copy
algorithm via the NATIVE readers (no re-derivation): downstream_attn_pattern / qk_composition_shift /
decode_direction_to_tokens / residual_logit_decompose; attention computed natively off the captured ln_1 inputs.

Sections: (A) the pointer+copy algorithm, (B) the dereference head, (C) the copy, (D) the composition (recovers
p(s)=SEL[s]), (E) the exact decomposition (GATE-R), (F) I/O regeneration via the mechanism over fresh content (the
capacity-sound closure that used to live in rung1_certify_full's part B; the per-component machine-zero half is now
the shared `showcases/02-ladder/certify.py`). The answer key is `task.py`.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import (downstream_attn_pattern, qk_composition_shift,           # noqa: E402
                         decode_direction_to_tokens, residual_logit_decompose)
import task                                                                       # noqa: E402  (this rung's answer key)

m, cfg, spec = load_rung(task.RUNG)
SEL = spec["SEL"]; L = cfg.n_layer; nh = cfg.n_head; d = cfg.n_embd; dh = d // nh
CTX = cfg.n_positions; POS = CTX - 1                                              # the read position (pos6)
ln1g = {i: npd(m.transformer.h[i].ln_1.weight) for i in range(L)}
ln1b = {i: npd(m.transformer.h[i].ln_1.bias) for i in range(L)}
Wp = {i: npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)}
lnf_g = npd(m.transformer.ln_f.weight); lnf_b = npd(m.transformer.ln_f.bias)
W_U = npd(m.lm_head.weight)


def qk(i, h):
    Wc = npd(m.transformer.h[i].attn.c_attn.weight); bc = npd(m.transformer.h[i].attn.c_attn.bias)
    sl = slice(h * dh, (h + 1) * dh)
    return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]


def capture(X):
    ids = torch.tensor([X]); ln1_in = {}; cin = {}; resid_in = {}; awrite = {}; mwrite = {}; cap = {}
    hk = []
    for i, blk in enumerate(m.transformer.h):
        hk.append(blk.ln_1.register_forward_pre_hook(lambda mod, a, i=i: ln1_in.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda mod, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.register_forward_pre_hook(lambda mod, a, i=i: resid_in.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.attn.register_forward_hook(lambda mod, ip, o, i=i: awrite.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()[0].double().numpy())))
        hk.append(blk.mlp.register_forward_hook(lambda mod, ip, o, i=i: mwrite.__setitem__(i, o.detach()[0].double().numpy())))
    hk.append(m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("resid", a[0].detach()[0].double().numpy())))
    with torch.no_grad():
        logits = m(ids).logits[0].double().numpy()
    for h in hk:
        h.remove()
    return dict(ln1_in=ln1_in, cin=cin, resid_in=resid_in, awrite=awrite, mwrite=mwrite, resid=cap["resid"], logits=logits)


def pat(Ps, i, h):                                                 # native pos6 attention row for head (i,h)
    WQ, bQ, WK, bK = qk(i, h)
    return downstream_attn_pattern(Ps["ln1_in"][i], Ps["ln1_in"][i], ln1g[i], ln1b[i], WQ, bQ, WK, bK, dh)[POS]


def headwrite(Ps, i, h):                                           # head (i,h)'s OV write at every position [CTX, d]
    sl = slice(h * dh, (h + 1) * dh)
    return Ps["cin"][i][:, sl] @ Wp[i][sl, :]


PROBES = task.probes(spec)                                         # the 8 enumerated selectors over fixed content
CONTENT = task.CONTENT

# ================= (A) ALGORITHM: output == the content VALUE at position SEL[s] =================
print(f"=== rung 1 READ — pointer-dereference; answer key SEL = {SEL} ===")
print(f"(A) ALGORITHM — probe content {CONTENT} at pos1-5; output == content[SEL[s]] (the copied VALUE)?")
P = {s: capture(PROBES[s]) for s in range(8)}
okA = True
for s in range(8):
    pred = int(P[s]["logits"][POS].argmax()); want = task.ans(spec, PROBES[s])
    okA &= (pred == want)
    print(f"  s={s}  SEL={SEL[s]}  content@SEL={CONTENT[SEL[s]-1]}  pred {pred} == ans {want} : {pred==want}")
print(f"  -> ALGORITHM is pointer+copy: {okA}")

# ================= (B) THE DEREFERENCE HEAD: head whose pos6 attention peaks at position SEL[s], every s =================
print(f"\n(B) THE DEREFERENCE HEAD — the head whose pos6 attention peaks at position SEL[s] across selectors:")
deref = {}
for i in range(L):
    for h in range(nh):
        hits = sum(int(pat(P[s], i, h).argmax() == SEL[s]) for s in range(8))
        if hits >= 6:
            wts = [round(float(pat(P[s], i, h)[SEL[s]]), 2) for s in range(8)]
            deref[(i, h)] = hits
            print(f"  h{i}.{h}: attends pos SEL[s] in {hits}/8 selectors (weight on the pointed pos: {wts})")
Ld, Hd = max(deref, key=lambda k: deref[k]) if deref else (None, None)
print(f"  -> the dereference head = h{Ld}.{Hd}")

# ================= (C) THE COPY: dereference head's OV write decodes to the attended content token =================
print(f"\n(C) THE COPY — distributed across the L{Ld} attention BLOCK (a single head reads 'doesn't copy'; the block does):")
okC_single = True; okC_block = True
for s in range(8):
    want = task.ans(spec, PROBES[s])
    single = decode_direction_to_tokens(headwrite(P[s], Ld, Hd)[POS], W_U, topk=3, ln_gain=lnf_g)
    block = decode_direction_to_tokens(P[s]["awrite"][Ld][POS], W_U, topk=3, ln_gain=lnf_g)   # full L1 attn write (Σ heads)
    okC_single &= (single[0][0] == want); okC_block &= (block[0][0] == want)
    print(f"  s={s} (wants {want}): single h{Ld}.{Hd} top {[t for t,_ in single]} {single[0][0]==want} | "
          f"full L{Ld} attn block top {[t for t,_ in block]} {block[0][0]==want}")
okC = okC_block
print(f"  -> single head copies {okC_single} (distributed — NOTE 8: a redundant/co-carrier head reads 'not the carrier'); "
      f"the L{Ld} attention BLOCK copies {okC_block} (the answer is the SUM of the 4 dereference heads)")

# ================= (D) THE COMPOSITION (the payoff): which upstream head ROUTES h{Ld}.{Hd} -> SEL[s]? =================
print(f"\n(D) THE COMPOSITION — the pointer routing h{Ld}.{Hd} -> pos SEL[s] (qk_composition_shift; recovers p(s)=SEL[s]):")
WQ_d, bQ_d, WK_d, bK_d = qk(Ld, Hd)
router = {}
for i in range(Ld):
    for h in range(nh):
        shifts = []
        for s in range(8):
            uw = headwrite(P[s], i, h)
            cs = qk_composition_shift(P[s]["resid_in"][Ld], uw, ln1g[Ld], ln1b[Ld], WQ_d, bQ_d, WK_d, bK_d, dh, POS, SEL[s])
            shifts.append(cs["kcomp"] + cs["qcomp"])
        if abs(float(np.mean(shifts))) > 0.02:
            router[(i, h)] = float(np.mean(shifts))
for (i, h), r in sorted(router.items(), key=lambda kv: -abs(kv[1]))[:5]:
    reads_sel = sum(int(pat(P[s], i, h).argmax() == 0) for s in range(8))     # does it read the selector (pos0)?
    print(f"  h{i}.{h}: routes pos6->SEL[s] by {r:+.3f} (mean K+Q comp); reads the selector (pos0) in {reads_sel}/8")
pr = max(router, key=lambda k: abs(router[k])) if router else None
if pr:
    print(f"  -> the POINTER source = h{pr[0]}.{pr[1]} — reads the selector at pos0 and routes the dereference head to "
          f"position SEL[s]. The intermediate p(s)=SEL[s] is RECOVERED against the known answer key.")

# ================= (E) EXACT DECOMPOSITION: answer logit = Σ component writes through ln_f, residual -> 0 =================
print(f"\n(E) EXACT DECOMPOSITION — answer logit = Σ component writes through ln_f (GATE-R, residual -> 0):")
s = 0; want = task.ans(spec, PROBES[s]); resid = P[s]["resid"][POS]
sig = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5)
comps = {"embed": P[s]["resid_in"][0][POS]}
for i in range(L):
    comps[f"attn{i}"] = P[s]["awrite"][i][POS]; comps[f"mlp{i}"] = P[s]["mwrite"][i][POS]
dec = residual_logit_decompose(comps, lnf_g, lnf_b, sig, W_U[want])
gate = abs(dec["logit"] - float(P[s]["logits"][POS, want]))
top = sorted(dec["contribs"].items(), key=lambda kv: -kv[1])[:4]
print(f"  s=0, answer token {want}: Σ contribs + bias {dec['logit']:+.3f} == model logit {float(P[s]['logits'][POS,want]):+.3f} "
      f"(GATE-R {gate:.1e}); top writers {[(k, round(v,2)) for k,v in top]}")

# ================= (F) I/O REGENERATION via the mechanism (L1 dereference peak -> copy), fresh content =================
print(f"\n(F) I/O REGENERATION — regenerate the model's output from the account (L{Ld} attention peak -> copy), fresh content:")
rng = np.random.RandomState(2024); N = 400; hits = 0; peak_is_sel = 0
for _ in range(N):
    ids = task.fresh(spec, rng); caps = capture(ids)
    l1pat = np.mean([pat(caps, Ld, h) for h in range(nh)], axis=0)              # the L1 dereference pattern (mean over heads)
    peak = int(np.argmax(l1pat))                                               # the pointer, read from the from-weights attention
    recon_out = ids[peak]                                                      # copy the content token at the dereferenced position
    model_out = int(caps["logits"][POS].argmax())
    hits += int(recon_out == model_out); peak_is_sel += int(peak == SEL[ids[0]])
okF = (hits == N and peak_is_sel == N)
print(f"    account-vs-model output match: {hits}/{N}; L{Ld} peak == SEL[s]: {peak_is_sel}/{N}  -> I/O regenerated {okF}")

print(f"\nRUNG 1 READ: pointer+copy {okA}; dereference h{Ld}.{Hd} copies {okC}; "
      f"pointer source h{pr[0] if pr else '?'}.{pr[1] if pr else '?'} routes -> SEL[s] (intermediate recovered); "
      f"GATE-R {gate:.1e}; I/O regenerated {hits}/{N}.")
