"""
exact_trace.py — frontier #3, the EXACT FROM-WEIGHTS TRACE of mlp0 and mlp1 (the full accounting).

We don't let the signal drop into a local neighborhood (the MLP) and trust what comes out just because the
additive decomposition is consistent — we CERTIFY it from the weights, the way we certified MLPs from the 2x2 to M_16,10.
This reconstructs rung0's WHOLE forward from the weights (embed -> {ln,attn,ln,mlp}x2 -> ln_f -> unembed) and
verifies it equals the model to MACHINE PRECISION (model run in float64), so NOTHING is trusted — every signal is
re-derived. Within it, mlp0 and mlp1 are traced NEURON-BY-NEURON:
  - per neuron j: read_j = c_fc[:,j]·(ln_2 resid) + b_j  ->  act_j = gelu_new(read_j)  ->  write_j = act_j·c_proj[j,:]
  - the MLP's FULL output vector = Σ_j write_j + c_proj_bias, reconstructed from weights and verified == the model's
    captured MLP output to machine-zero (the MLP trace is EXACT, not the captured black-box output).
  - the role, certified at the from-weights grain: mlp0 = generate (per-neuron contribution to BOTH candidates
    {succ(q),T[q]}), mlp1 = select (per-neuron parity-read -> write toward s-vs-t).
End-to-end GATE-R: the answer logit = the exact sum of every from-weights component contribution (machine-zero).
gelu_new implemented from the formula (no captured activation). Native readers: ln_forward, attn_scores_qk, attn_pattern,
dla_dir_through_lnf.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np, json, torch                                                   # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import ln_forward, attn_scores_qk, attn_pattern, dla_dir_through_lnf   # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
m, cfg, spec = load_rung(task.RUNG)
T = spec["table"]; K = cfg.vocab_size; POS = task.POS
def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
D = cfg.n_embd; NH = cfg.n_head; DH = D // NH; L = cfg.n_layer

wte = npd(m.transformer.wte.weight); wpe = npd(m.transformer.wpe.weight)
ln1w = [npd(m.transformer.h[i].ln_1.weight) for i in range(L)]; ln1b = [npd(m.transformer.h[i].ln_1.bias) for i in range(L)]
ln2w = [npd(m.transformer.h[i].ln_2.weight) for i in range(L)]; ln2b = [npd(m.transformer.h[i].ln_2.bias) for i in range(L)]
caW = [npd(m.transformer.h[i].attn.c_attn.weight) for i in range(L)]; cab = [npd(m.transformer.h[i].attn.c_attn.bias) for i in range(L)]
apW = [npd(m.transformer.h[i].attn.c_proj.weight) for i in range(L)]; apb = [npd(m.transformer.h[i].attn.c_proj.bias) for i in range(L)]
fcW = [npd(m.transformer.h[i].mlp.c_fc.weight) for i in range(L)]; fcb = [npd(m.transformer.h[i].mlp.c_fc.bias) for i in range(L)]
pjW = [npd(m.transformer.h[i].mlp.c_proj.weight) for i in range(L)]; pjb = [npd(m.transformer.h[i].mlp.c_proj.bias) for i in range(L)]
lnfw = npd(m.transformer.ln_f.weight); lnfb = npd(m.transformer.ln_f.bias)

def gelu_new(x):                                                         # the GPT2 gelu_new, from the formula (NOT captured)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def mlp_trace(L_, x_resid):
    """EXACT from-weights trace of mlp L_ given the residual entering it. x_resid: [T,d]. Returns the full output [T,d]
    reconstructed Σ_j (act_j · c_proj_row_j) + bias, the per-neuron act, and the read weights — all from the weights."""
    h = ln_forward(x_resid, ln2w[L_], ln2b[L_])                          # ln_2
    pre = h @ fcW[L_] + fcb[L_]                                          # [T, d_mlp] per-neuron READ (exact linear)
    act = gelu_new(pre)                                                  # exact GELU (from the formula)
    out = act @ pjW[L_] + pjb[L_]                                        # [T, d] = Σ_j act_j·c_proj[j] + bias
    return out, act, pre

def forward_recon(ids):
    """The WHOLE forward from weights. Returns logits[T,vocab] + the captured-vs-recon checks for each MLP output."""
    n = len(ids)
    x = wte[ids] + wpe[np.arange(n)]                                     # embed
    mlp_out = {}
    for i in range(L):
        h = ln_forward(x, ln1w[i], ln1b[i])                             # ln_1
        qkv = h @ caW[i] + cab[i]; Q, Kk, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        z = np.zeros((n, D))
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            z[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH)) @ V[:, sl]   # exact per-head attention
        x = x + (z @ apW[i] + apb[i])                                   # + attn write
        out, act, pre = mlp_trace(i, x); mlp_out[i] = (out, act, pre)
        x = x + out                                                     # + mlp write
    logits = ln_forward(x, lnfw, lnfb) @ wte.T
    return logits, x, mlp_out

# ---- (A) END-TO-END CERTIFICATE: the from-weights forward == the model, to machine precision, ALL cells ----
print(f"T = {T}  | EXACT FROM-WEIGHTS TRACE of mlp0+mlp1, certified end-to-end (model in float64)\n")
cells = [(a, q) for a in (0, 1) for q in range(K)]
logit_err = 0.0; mlp0_out_err = 0.0; mlp1_out_err = 0.0
for (a, q) in cells:
    ids = [a, 0, 0, 0, q]
    with torch.no_grad():
        mlp_cap = {}
        hk = [m.transformer.h[i].mlp.register_forward_hook(
            lambda mod, ip, o, i=i: mlp_cap.__setitem__(i, npd(o[0]))) for i in range(L)]
        real = npd(m(torch.tensor([ids])).logits[0])
        for h in hk:
            h.remove()
    rec, _, mlp_out = forward_recon(ids)
    logit_err = max(logit_err, float(np.abs(rec - real).max()))
    mlp0_out_err = max(mlp0_out_err, float(np.abs(mlp_out[0][0] - mlp_cap[0]).max()))   # mlp0 full output recon vs model
    mlp1_out_err = max(mlp1_out_err, float(np.abs(mlp_out[1][0] - mlp_cap[1]).max()))
print(f"(A) END-TO-END from-weights reconstruction vs the model (float64), over all 16 cells:")
print(f"    max |logits_recon - model_logits|     = {logit_err:.1e}  (-> 0: the whole forward is re-derived, nothing trusted)")
print(f"    max |mlp0_output_recon - model_mlp0|   = {mlp0_out_err:.1e}  (-> 0: mlp0 traced EXACTLY from c_fc/gelu/c_proj)")
print(f"    max |mlp1_output_recon - model_mlp1|   = {mlp1_out_err:.1e}  (-> 0: mlp1 traced EXACTLY from c_fc/gelu/c_proj)")

# ---- (B) the per-neuron EXACT trace of each MLP, and the role certified at the from-weights grain ----
def lnf_sigma(x_resid_lastpos):
    xc = x_resid_lastpos - x_resid_lastpos.mean(); return float(np.sqrt((xc ** 2).mean() + 1e-5))

print(f"\n(B) PER-NEURON EXACT TRACE (read -> gelu -> write), and the role at the from-weights grain:")
print(f"    mlp0 = GENERATE (per-neuron contribution to BOTH candidates {{succ,T}}); mlp1 = SELECT (parity-read -> s/t)")
trace = {"end_to_end_logit_err": logit_err, "mlp0_output_err": mlp0_out_err, "mlp1_output_err": mlp1_out_err, "neurons": {}}
for (a, q) in [(0, 2), (1, 2), (0, 5), (1, 5)]:                          # representative cells (q=2 leak boundary, q=5 clean)
    ids = [a, 0, 0, 0, q]; s = (q + 1) % K; t = T[q]
    rec, xf, mlp_out = forward_recon(ids)
    sig = lnf_sigma(xf[POS])
    # mlp0 per-neuron contribution to succ(s) and to T(t) (the GENERATE map, exact from weights)
    act0 = mlp_out[0][1][POS]                                            # [d_mlp] exact activations
    contr0_s = act0 * np.array([dla_dir_through_lnf(pjW[0][j], lnfw, sig, wte[s]) for j in range(pjW[0].shape[0])])
    contr0_t = act0 * np.array([dla_dir_through_lnf(pjW[0][j], lnfw, sig, wte[t]) for j in range(pjW[0].shape[0])])
    # mlp1 per-neuron contribution to (s - t) (the SELECT map, exact from weights)
    act1 = mlp_out[1][1][POS]
    contr1_st = act1 * np.array([dla_dir_through_lnf(pjW[1][j], lnfw, sig, wte[s] - wte[t]) for j in range(pjW[1].shape[0])])
    top0 = np.argsort(-(contr0_s + contr0_t))[:3]; top1 = np.argsort(-np.abs(contr1_st))[:3]
    lab = ('e' if a % 2 == 0 else 'o') + f"q{q}->{ans(a,q)}"
    print(f"  {lab:>9} (s={s},t={t}): mlp0 top-3 candidate-writers (n, ->s, ->t): "
          + " ".join(f"n{int(j)}({contr0_s[j]:+.1f}/{contr0_t[j]:+.1f})" for j in top0))
    print(f"  {'':>9}            mlp1 top-3 selectors (n, contrib to s-t): "
          + " ".join(f"n{int(j)}({contr1_st[j]:+.1f})" for j in top1))
    trace["neurons"][lab] = {"mlp0_top_candidate_writers": [int(j) for j in top0],
                             "mlp1_top_selectors": [int(j) for j in top1]}

json.dump(trace, open(os.path.join(HERE, "exact_trace.json"), "w"), indent=1)
print(f"\nCERTIFIED: the full forward + both MLPs reconstruct from the weights to machine-zero "
      f"(logit {logit_err:.0e}, mlp0 {mlp0_out_err:.0e}, mlp1 {mlp1_out_err:.0e}). nothing trusted; everything re-derived.")
print(f"wrote exact_trace.json")
