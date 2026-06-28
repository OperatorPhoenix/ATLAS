"""
native.py — redo the grok characterization with the native-exact readers, not the field's FFT/fit/stat toolkit.
  (1) FROM-WEIGHTS FORWARD == model (machine-zero) — we reconstruct the model exactly (the certify).
  (2) neuron_decompose — the per-neuron EXACT contribution to the answer (GATE-R, residual->0); concentration (PR) =
      the native carrier read of the MLP, replacing the 2D-FFT power stat.
  (3) EXACT Fourier decomposition (Parseval-complete, residual=0 BY CONSTRUCTION, NOT a fit): of the logit tensor
      L[a,b,c], the fraction of power on the (a+b)-diagonal modes (f_a=f_b) vs the off-diagonal residual — exact, no R^2.
"""
import torch, numpy as np, json, os, sys
from transformers import GPT2Config, GPT2LMHeadModel
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # showcases/03-establishment-ties/grok -> engine (editable install)
from exact_atlas import neuron_decompose, participation_ratio, internal_gate_r
HERE = os.path.dirname(os.path.abspath(__file__))
sp = json.load(open(os.path.join(HERE, "grok_spec.json")))
P = sp["P"]; EQ = sp["EQ"]; RP = sp["read_pos"]
cfg = GPT2Config(**{k: sp["config"][k] for k in ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                 tie_word_embeddings=False, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg); m.load_state_dict(torch.load(os.path.join(HERE, "grok_model.pt"))); m = m.double().eval()
t = m.transformer; d = cfg.n_embd; nh = cfg.n_head; dh = d // nh
wte = t.wte.weight.detach().double(); wpe = t.wpe.weight.detach().double(); U = m.lm_head.weight.detach().double()
def Wb(o): return o.weight.detach().double(), o.bias.detach().double()
def gelu_new(x): return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
def lnf(x, o): g, b = Wb(o); return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + 1e-5) * g + b
def forward(ids):                                                        # from-weights, 1 layer
    x = wte[ids] + wpe[torch.arange(len(ids))]
    a = lnf(x, t.h[0].ln_1); Wc, bc = Wb(t.h[0].attn.c_attn); qkv = a @ Wc + bc
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]; out = torch.zeros_like(x)
    mask = torch.triu(torch.ones(len(ids), len(ids), dtype=torch.bool), 1)
    for h in range(nh):
        sl = slice(h * dh, (h + 1) * dh); sc = q[:, sl] @ k[:, sl].T / np.sqrt(dh); sc = sc.masked_fill(mask, -1e30)
        out[:, sl] = torch.softmax(sc, -1) @ v[:, sl]
    Wo, bo = Wb(t.h[0].attn.c_proj); x = x + out @ Wo + bo
    a2 = lnf(x, t.h[0].ln_2); Wf, bf = Wb(t.h[0].mlp.c_fc); Wp, bp = Wb(t.h[0].mlp.c_proj)
    x = x + gelu_new(a2 @ Wf + bf) @ Wp + bp
    return lnf(x, t.ln_f) @ U.T

# (1) from-weights forward == model
rng = np.random.RandomState(0); err = 0.0
for _ in range(60):
    a, b = int(rng.randint(P)), int(rng.randint(P)); ids = torch.tensor([a, b, EQ])
    with torch.no_grad():
        md = m(torch.tensor([[a, b, EQ]])).logits[0, RP, :P].double()
    err = max(err, float((forward(ids)[RP, :P] - md).abs().max()))
print(f"=== grok NATIVE ===\n(1) from-weights forward == model (read_pos logits, 60 inputs): max err {err:.2e}  "
      f"-> {'MACHINE-ZERO' if err < 1e-10 else 'mismatch'}")

# (2) neuron_decompose — per-neuron exact answer contributions, GATE-R, concentration
gamma, _ = Wb(t.ln_f); cfc_w, cfc_b = Wb(t.h[0].mlp.c_fc); cpj_w, cpj_b = Wb(t.h[0].mlp.c_proj)
prs = []; oks = []; k90s = []
for _ in range(20):
    a, b = int(rng.randint(P)), int(rng.randint(P)); s = (a + b) % P
    cap = {}
    h1 = t.h[0].mlp.c_fc.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("cfc", ar[0].detach()[0, RP]))
    h2 = t.ln_f.register_forward_pre_hook(lambda mod, ar: cap.__setitem__("rf", ar[0].detach()[0, RP]))
    with torch.no_grad():
        m(torch.tensor([[a, b, EQ]]))
    h1.remove(); h2.remove()
    sig = float(cap["rf"].var(unbiased=False).add(1e-5).sqrt()); wdir = U[s] - U.mean(0)
    nd = neuron_decompose(cap["cfc"], cfc_w, cfc_b, t.h[0].mlp.act, cpj_w, cpj_b, gamma, sig, wdir, wdir)
    ok, _ = internal_gate_r(nd["neurons_sum"], nd["bias_contrib"], nd["mlp_total_dla"])
    c = nd["contrib"].numpy(); order = np.argsort(-np.abs(c)); cum = np.cumsum(np.abs(c)[order])
    prs.append(participation_ratio(c)); oks.append(ok); k90s.append(int(np.searchsorted(cum, 0.9 * cum[-1]) + 1))
print(f"\n(2) neuron_decompose (answer = U[a+b]): GATE-R closes {sum(oks)}/{len(oks)}; mean PR {np.mean(prs):.1f}/{cfc_w.shape[1]} "
      f"neurons; 90% of |contrib| in {int(np.mean(k90s))} neurons -> the MLP's answer is a CONCENTRATED exact per-neuron sum.")

# (3) exact Fourier decomposition (residual=0 by Parseval), NOT a fit
pairs = [(a, b) for a in range(P) for b in range(P)]
with torch.no_grad():
    L = m(torch.tensor([[a, b, EQ] for a, b in pairs])).logits[:, RP, :P].numpy().reshape(P, P, P)  # [a,b,c]
Lc = L - L.mean()
F = np.fft.fftn(Lc) / Lc.size                                            # exact, complete, invertible
pw = np.abs(F) ** 2; pw /= pw.sum()                                      # power per mode, sums to 1 EXACTLY
fa, fb, fc = np.indices(pw.shape)
diag = pw[(fa == fb)].sum()                                              # f_a == f_b == (a+b) structure
addc = pw[(fa == fb) & ((fa + fc) % P == 0)].sum()                       # the cos(w(a+b-c)) modes exactly
print(f"\n(3) EXACT Fourier decomposition of L[a,b,c] (Parseval, residual=0 by construction — NOT a fit):")
print(f"    power on (f_a==f_b) 'depends on a+b' modes: {diag:.4f}   of which the cos(w(a+b-c)) modes: {addc:.4f}")
print(f"    off-diagonal residual (genuine a,b-structure): {1-diag:.4f}  (exact, named — the noisier-circuit cost).")
print("\n  read: forward machine-zero + GATE-R-closing per-neuron answer + exact (not fitted) Fourier power = the")
print("  native account; the establishment-tie is the cos(w(a+b-c)) mode power, read exactly.")
