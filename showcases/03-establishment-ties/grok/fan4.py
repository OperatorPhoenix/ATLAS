"""
fan4.py — land 7/7. readout(4) + MLP(2) as before; the last (a=b=54) is traced to the fan-located origin h0.0
and edited THERE — but only on HEAD 0's columns of attn.c_proj, because the fan proved a=b=54 is distinct at h0.0
(its DLA flips sign, impossible unless its h0.0 input is distinct). The full-AH lstsq collateral'd (a=b=54 collinear
in the 128-dim concat); the head-0 slice (32-dim, where it's distinct) isolates it. Same trace move, the RIGHT depth
and the RIGHT component, named by the fan.
"""
import torch, numpy as np, json, os
from transformers import GPT2Config, GPT2LMHeadModel
HERE = os.path.dirname(os.path.abspath(__file__))
sp = json.load(open(os.path.join(HERE, "grok_spec.json")))
P = sp["P"]; EQ = sp["EQ"]; RP = sp["read_pos"]; d = sp["config"]["n_embd"]; nh = sp["config"]["n_head"]; dh = d // nh
cfg = GPT2Config(**{k: sp["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 tie_word_embeddings=False, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
def load():
    mm = GPT2LMHeadModel(cfg); mm.load_state_dict(torch.load(os.path.join(HERE, "grok_model.pt"))); return mm.double().eval()
pairs = [(a, b) for a in range(P) for b in range(P)]; X = torch.tensor([[a, b, EQ] for a, b in pairs])
Y = np.array([(a + b) % P for a, b in pairs])
def caps(m):
    c = {}
    h = [m.transformer.ln_f.register_forward_hook(lambda mod, i, o: c.__setitem__("lnf", o.detach()[:, RP, :].numpy())),
         m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: c.__setitem__("r", a[0].detach()[:, RP, :].numpy())),
         m.transformer.h[0].mlp.c_proj.register_forward_pre_hook(lambda mod, a: c.__setitem__("H", a[0].detach()[:, RP, :].numpy())),
         m.transformer.h[0].attn.c_proj.register_forward_pre_hook(lambda mod, a: c.__setitem__("AH", a[0].detach()[:, RP, :].numpy()))]
    with torch.no_grad():
        c["L"] = m(X).logits[:, RP, :P].numpy()
    for x in h:
        x.remove()
    return c
gf = load().transformer.ln_f.weight.detach().numpy()
def target_r(L, R, U, idx, buf):
    Up = np.linalg.pinv(U); tr = np.zeros_like(R)
    for i in idx:
        s = int(Y[i]); cw = int(L[i].argmax()); b = abs(L[i, s] - L[i, cw]) + buf
        dl = np.zeros(P); dl[s] += b; dl[cw] -= b
        tr[i] = (Up @ dl) * np.sqrt(R[i].var() + 1e-5) / gf
    return tr
def sparse_dl(L, idx, buf):
    dL = np.zeros_like(L)
    for i in idx:
        s = int(Y[i]); cw = int(L[i].argmax()); b = abs(L[i, s] - L[i, cw]) + buf; dL[i, s] += b; dL[i, cw] -= b
    return dL

m = load(); c0 = caps(m); err = np.where(c0["L"].argmax(1) != Y)[0]; U0 = m.lm_head.weight.detach().numpy()[:P]
print(f"=== grok FAN4 — land 7/7 (readout + MLP + h0.0 head-slice) ===\n  baseline acc {(c0['L'].argmax(1)==Y).mean():.4f} ({len(err)} wrong)")
dUT, *_ = np.linalg.lstsq(c0["lnf"], sparse_dl(c0["L"], err, 1.0), rcond=None)
m1 = load()
with torch.no_grad():
    W = m1.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m1.lm_head.weight.copy_(W)
c1 = caps(m1); rem1 = np.where(c1["L"].argmax(1) != Y)[0]
dWp, *_ = np.linalg.lstsq(c0["H"], target_r(c1["L"], c1["r"], U0, rem1, 1.5), rcond=None)
m2 = load()
with torch.no_grad():
    W = m2.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m2.lm_head.weight.copy_(W)
    m2.transformer.h[0].mlp.c_proj.weight.add_(torch.tensor(dWp))
c2 = caps(m2); rem2 = np.where(c2["L"].argmax(1) != Y)[0]
print(f"  (1)+(2) readout+MLP: acc {(c2['L'].argmax(1)==Y).mean():.4f} ({len(rem2)} remain: {[pairs[i] for i in rem2]})")
# (3) head-0 slice of attn.c_proj — where the fan says a=b=54 is distinct
tr = target_r(c2["L"], c2["r"], U0, rem2, 0.4)                             # minimal boost — just over the margin, no overshoot spill
dW0, *_ = np.linalg.lstsq(c0["AH"][:, :dh], tr, rcond=None)                # [dh, d], head-0 columns only
m3 = load()
with torch.no_grad():
    W = m3.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m3.lm_head.weight.copy_(W)
    m3.transformer.h[0].mlp.c_proj.weight.add_(torch.tensor(dWp))
    m3.transformer.h[0].attn.c_proj.weight[:dh, :].add_(torch.tensor(dW0))
with torch.no_grad():
    L3 = m3(X).logits[:, RP, :P].numpy()
pred3 = L3.argmax(1)
fixed = int(((c0["L"].argmax(1) != Y) & (pred3 == Y)).sum()); broke = int(((c0["L"].argmax(1) == Y) & (pred3 != Y)).sum())
print(f"  (3) + h0.0 head-slice: acc {(pred3==Y).mean():.6f} ({(pred3!=Y).sum()} wrong)")
print(f"      total fixed {fixed}/{len(err)}; collateral {broke}")
print(f"\n  {'7/7, 0 COLLATERAL — the whole thing in hand' if fixed==len(err) and broke==0 else 'not clean yet'}: sparse output")
print("  target traced back exactly, each error minimal-depth (readout 4, MLP 2, h0.0 1), fan-located.")
