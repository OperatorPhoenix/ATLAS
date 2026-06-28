"""
fan.py — the WHITE-BOX correction: the output classes ARE the fan blades; find where a blade gives the
wrong answer; specify the EXACT minimal output correction (boost the correct class over the wrong one, ONLY on the 7
error inputs); trace it back UPWARDS to the exact weight change. This is a SPARSE output target (the 12762 correct
inputs demand zero change) traced back exactly -- not a dense re-fit (which smoothed) and not a collapsing rank-one
blade. Trace back to the readout first (dU = least-squares that produces the sparse dL); if collateral is too big,
trace further upstream.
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
cap = []
hk = m.transformer.ln_f.register_forward_hook(lambda mod, i, o: cap.append(o.detach()[:, RP, :]))
with torch.no_grad():
    L0 = m(X).logits[:, RP, :P].numpy()
hk.remove(); LNF = cap[0].numpy()                                        # [N, d] readout input (the fan's coordinates)
pred0 = L0.argmax(1); err = np.where(pred0 != Y)[0]
print(f"=== grok FAN correction — output blades, traced back to U ===\n  baseline acc {(pred0==Y).mean():.4f} ({len(err)} wrong)")

# (1) the EXACT sparse output correction: only the 7 errors, boost s over c_w by their margin + buffer
dL = np.zeros_like(L0)
for i in err:
    s = int(Y[i]); cw = int(pred0[i]); b = abs(L0[i, s] - L0[i, cw]) + 1.0
    dL[i, s] += b; dL[i, cw] -= b
# (2) trace back to U: least-squares dU s.t. LNF @ dU^T == dL (the 12762 zeros demand no collateral)
dUT, *_ = np.linalg.lstsq(LNF, dL, rcond=None)                           # [d, P]
fit = np.abs(LNF @ dUT - dL)
print(f"  trace-back fit: on the 7 targets |LNF@dU - dL|max {fit[err].max():.3f}; on the 12762 others {fit[pred0==Y].max():.3f}")
m2 = load()
with torch.no_grad():
    W = m2.lm_head.weight.clone(); W[:P] += torch.tensor(dUT.T); m2.lm_head.weight.copy_(W)
    L1 = m2(X).logits[:, RP, :P].numpy()
pred1 = L1.argmax(1)
fixed = int(((pred0 != Y) & (pred1 == Y)).sum()); broke = int(((pred0 == Y) & (pred1 != Y)).sum())
print(f"\n  after the traced-back dU edit: acc {(pred1==Y).mean():.4f} ({(pred1!=Y).sum()} wrong)")
print(f"    target errors fixed {fixed}/{len(err)}; collateral (newly broken) {broke}")
print(f"    edit size ||dU||/||U|| {float(np.linalg.norm(dUT) / np.linalg.norm(m.lm_head.weight.detach().numpy()[:P])):.4f}")
print("\n  read: 7 fixed + 0 collateral => the white-box fan correction works (specify the output blade change, solve")
print("  the exact upstream dU); collateral => the sparse target isn't readout-achievable, trace further up.")
