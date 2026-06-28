"""
train.py — train a grokking modular-addition model (GPT2-shaped, so the exact_atlas instruments work unchanged)
and save it. The ESTABLISHMENT-TIE target (Nanda et al., "Progress measures for grokking"): a grokked a+b mod P model
implements addition with a FOURIER / trig-identity circuit — the answer key the native-exact reads must recover. The
model GROKS: train acc hits ~1.0 fast (memorization), test acc lags, then catches up (generalization), and only AFTER
that does the weight-decay CLEANUP sparsify the embeddings into the Fourier circuit. We therefore train PAST
generalization and save the best LATE checkpoint by Fourier sparsity. CPU works (slow); GPU recommended for P=113.

USAGE: python train.py            # P=113 (canonical), GPU if available
       python train.py 53         # smaller prime, CPU-feasible fallback
Outputs: grok_model.pt, grok_spec.json (+ prints the grok curve and the Fourier sanity).

NOTE: an early-break at the first generalized step saves the model BEFORE the Fourier cleanup, so it reads dense
(top-6 ~0.39). The gpt2 arch DOES sparsify (top-6 -> ~0.74 by ~38k under wd=1.0) — the fix is to train past
generalization. wd is set to 1.5 (the task's first iterate lever; Nanda-range) to drive firmer cleanup with margin
over the 0.70 gate. Provenance script: the shipped grok_model.pt is the saved late checkpoint; grokking dynamics are
stochastic, so a fresh run reproduces the circuit, not the byte-identical checkpoint.
"""
import torch, torch.nn as nn, numpy as np, json, os, sys, copy
from transformers import GPT2Config, GPT2LMHeadModel
P = int(sys.argv[1]) if len(sys.argv) > 1 else 113          # prime modulus
EQ = P                                                       # the "=" token id; vocab = P+1 (numbers 0..P-1 plus "=")
HERE = os.path.dirname(os.path.abspath(__file__))
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = GPT2Config(vocab_size=P + 1, n_positions=3, n_embd=128, n_layer=1, n_head=4, n_inner=512,
                 tie_word_embeddings=False, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
m = GPT2LMHeadModel(cfg).to(dev)

pairs = [(a, b) for a in range(P) for b in range(P)]
X = torch.tensor([[a, b, EQ] for a, b in pairs], device=dev)
Y = torch.tensor([(a + b) % P for a, b in pairs], device=dev)
torch.manual_seed(0); perm = torch.randperm(len(pairs)); ntr = int(0.30 * len(pairs))
tr, te = perm[:ntr], perm[ntr:]
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=1.5)
def acc(idx):
    m.eval()
    with torch.no_grad():
        pr = m(X[idx]).logits[:, 2, :P].argmax(1)
    m.train(); return (pr == Y[idx]).float().mean().item()
def fourier_power():
    WE = m.transformer.wte.weight.detach().cpu().numpy()[:P]   # [P, d] number embeddings
    Fp = (np.abs(np.fft.rfft(WE - WE.mean(0), axis=0)) ** 2).sum(1); Fp /= Fp.sum()
    return Fp
def top6(power):
    return float(power[np.argsort(-power)[:6]].sum())

# Train PAST generalization: grokking cleans up into the sparse Fourier circuit only AFTER test acc saturates, so we
# do NOT break at first generalization. Track the best late (generalized) checkpoint by Fourier sparsity and save THAT.
MAX_STEPS = 40000
print(f"=== train: a+b mod {P} (GPT2-shaped, untied, 1L/4H/d128), wd=1.5, device={dev} ===")
print(f"  {'step':>6} {'train':>6} {'test':>6} {'top6_F':>7} {'loss':>7}")
best = {"f6": -1.0, "step": -1, "sd": None}
generalized_at = None
for step in range(MAX_STEPS + 1):
    m.train(); opt.zero_grad()
    loss = nn.functional.cross_entropy(m(X[tr]).logits[:, 2, :P], Y[tr]); loss.backward(); opt.step()
    if step % 1000 == 0:
        atr, ate = acc(tr), acc(te); f6 = top6(fourier_power())
        print(f"  {step:>6} {atr:>6.3f} {ate:>6.3f} {f6:>7.3f} {loss.item():>7.3f}")
        if ate > 0.99 and atr > 0.99:
            if generalized_at is None: generalized_at = step
            if f6 > best["f6"]:
                best = {"f6": f6, "step": step,
                        "sd": copy.deepcopy({k: v.detach().cpu() for k, v in m.state_dict().items()})}
        if best["f6"] >= 0.80:   # comfortable margin over the 0.70 gate -> circuit clearly formed, stop early
            print(f"  -> sparse Fourier circuit formed (top6={best['f6']:.3f} at step {best['step']}); stopping.")
            break

grokked = best["f6"] >= 0.70 and generalized_at is not None
if best["sd"] is not None:
    m = m.to("cpu"); m.load_state_dict(best["sd"])
    print(f"  -> GROKKED. saved checkpoint: step {best['step']}, top6_Fourier {best['f6']:.3f} "
          f"(train saturated early; test generalized at step {generalized_at}).")
else:
    print("  WARNING: never reached test>0.99 (no generalized checkpoint). Try wd 1.0 or 2.0, more steps, smaller P,")
    print("  or the no-LN/ReLU fallback arch. Saving final state for inspection.")
    m = m.to("cpu")
m = m.double().eval()
torch.save(m.state_dict(), os.path.join(HERE, "grok_model.pt"))
json.dump({"task": "modular_addition", "P": P, "EQ": EQ, "read_pos": 2, "grokked": bool(grokked),
           "establishment_tie": "Fourier/trig-identity circuit (Nanda et al.)",
           "train_frac": 0.30, "weight_decay": 1.5, "saved_step": int(best["step"]),
           "generalized_at_step": (int(generalized_at) if generalized_at is not None else None),
           "top6_fourier_power": round(best["f6"], 4),
           "config": {"vocab_size": P + 1, "n_positions": 3, "n_embd": 128, "n_layer": 1, "n_head": 4, "n_inner": 512, "tie_word_embeddings": False}},
          open(os.path.join(HERE, "grok_spec.json"), "w"), indent=1)

# Fourier sanity (establishment-tie pre-check): is W_E[0:P] sparse in frequency? (computed on the SAVED model)
power = fourier_power()
top = np.argsort(-power)[:8]
print(f"\n  Fourier sanity — power per frequency (top 8): {[(int(k), round(float(power[k]), 3)) for k in top]}")
print(f"  top-6 frequencies hold {top6(power):.2f} of embedding power "
      f"-> {'SPARSE = Fourier circuit formed' if top6(power) > 0.7 else 'dense = likely still memorizing'}")
print(f"\n  saved grok_model.pt + grok_spec.json (P={P}, grokked={grokked}).")
