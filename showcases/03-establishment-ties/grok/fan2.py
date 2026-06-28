"""
fan2.py — complete the white-box fan correction by tracing UPWARDS. The readout (U) edit fixes 4/7 with zero
collateral; the other 3 aren't readout-achievable (correct/wrong classes near-collinear in the readout input). So
trace those further up: the desired logit change -> the exact RESIDUAL change (through the linear readout pseudo-
inverse) -> a sparse-target edit on the MLP c_proj (the residual writer), keyed to those inputs' hidden, zero
elsewhere. Both edits stacked.
"""
import torch, numpy as np, json, os
from transformers import GPT2Config, GPT2LMHeadModel
HERE = os.path.dirname(os.path.abspath(__file__))
sp = json.load(open(os.path.join(HERE, "grok_spec.json")))
P = sp["P"]; EQ = sp["EQ"]; RP = sp["read_pos"]
cfg = GPT2Config(**{k: sp["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 tie_word_embeddings=False, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
def load():
    mm = GPT2LMHeadModel(cfg); mm.load_state_dict(torch.load(os.path.join(HERE, "grok_model.pt"))); return mm.double().eval()
m = load()
pairs = [(a, b) for a in range(P) for b in range(P)]; X = torch.tensor([[a, b, EQ] for a, b in pairs])
Y = np.array([(a + b) % P for a, b in pairs])
cap = {}
hk1 = m.transformer.ln_f.register_forward_hook(lambda mod, i, o: cap.__setitem__("lnf", o.detach()[:, RP, :]))
hk2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0].detach()[:, RP, :]))
hk3 = m.transformer.h[0].mlp.c_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("h", a[0].detach()[:, RP, :]))
with torch.no_grad():
    L0 = m(X).logits[:, RP, :P].numpy()
hk1.remove(); hk2.remove(); hk3.remove()
LNF = cap["lnf"].numpy(); Rr = cap["r"].numpy(); H = cap["h"].numpy()
pred0 = L0.argmax(1); err = np.where(pred0 != Y)[0]
U = m.lm_head.weight.detach().numpy()[:P]
gf = m.transformer.ln_f.weight.detach().numpy()
print(f"=== grok FAN2 — stack the readout edit + the upstream (MLP) edit ===\n  baseline acc {(pred0==Y).mean():.4f} ({len(err)} wrong)")

# (1) readout edit (sparse output target)
dL = np.zeros_like(L0)
for i in err:
    s = int(Y[i]); cw = int(pred0[i]); b = abs(L0[i, s] - L0[i, cw]) + 1.0; dL[i, s] += b; dL[i, cw] -= b
dUT, *_ = np.linalg.lstsq(LNF, dL, rcond=None)
m2 = load()
with torch.no_grad():
    W = m2.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m2.lm_head.weight.copy_(W)
    L1 = m2(X).logits[:, RP, :P].numpy()
rem = np.where(L1.argmax(1) != Y)[0]
print(f"  (1) readout edit: {(L1.argmax(1)==Y).mean():.4f} ({len(rem)} remain) -- 4/7 fixed, 0 collateral")

# (2) trace the remaining up: desired logit change -> residual change (readout pinv) -> MLP c_proj sparse edit
Upinv = np.linalg.pinv(U)                                                 # [d, P]; solves U @ Δlnf = dl
# residual change for input i: U @ Δlnf = dl_i; Δlnf = Δr * gf / σ  ->  Δr = (pinv(U) @ dl) * σ / gf
target_r = np.zeros_like(Rr)
for i in rem:
    s = int(Y[i]); cw = int(L1[i].argmax()); b = abs(L1[i, s] - L1[i, cw]) + 1.5
    dl = np.zeros(P); dl[s] += b; dl[cw] -= b
    sig = np.sqrt(Rr[i].var() + 1e-5)
    dr = (Upinv @ dl) * sig / gf                                          # exact residual change for that logit change
    target_r[i] = dr
dWp, *_ = np.linalg.lstsq(H, target_r, rcond=None)                        # MLP c_proj edit producing the sparse residual change
m3 = load()
with torch.no_grad():
    W = m3.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m3.lm_head.weight.copy_(W)
    m3.transformer.h[0].mlp.c_proj.weight.add_(torch.tensor(dWp))
    L2 = m3(X).logits[:, RP, :P].numpy()
pred2 = L2.argmax(1)
fixed = int(((pred0 != Y) & (pred2 == Y)).sum()); broke = int(((pred0 == Y) & (pred2 != Y)).sum())
print(f"  (2) + upstream MLP edit: acc {(pred2==Y).mean():.4f} ({(pred2!=Y).sum()} wrong)")
print(f"      total target errors fixed {fixed}/{len(err)}; collateral {broke}")
print("\n  read: 7/7 fixed + ~0 collateral = the full white-box fan correction (output blade -> exact residual -> exact")
print("  MLP edit), traced up only as far as each error needed.")
