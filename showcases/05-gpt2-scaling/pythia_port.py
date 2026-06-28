"""
pythia_port.py — port the exact read to a DIFFERENT architecture (GPT-NeoX / Pythia): architecture generality.

The whole arc so far is GPT-2. The biggest open question: is the exact-read METHOD GPT-2-specific? This re-derives the
WHOLE forward of Pythia (GPT-NeoX) FROM THE WEIGHTS — rotary position embeddings (rotary_pct 0.25), the PARALLEL
attention+MLP residual (x = x + attn(ln1(x)) + mlp(ln2(x))), erf-gelu, untied embed_out — and certifies recon == model
to machine-zero. That certify is the gate: if it closes on a non-GPT-2 architecture, the exact read generalizes. Then
the signed-fan GATE-R (through final_layer_norm) on a behavior, reusing the generic atoms (ln_forward / dla_dir_through_lnf).

Answer key = the model's own forward (certify) + the logit (GATE-R). Native; float64.
"""
import sys, os, math
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
INSTR = os.path.dirname(HERE)
sys.path.insert(0, INSTR)
from exact_atlas import ln_forward, dla_dir_through_lnf                                # noqa: E402

try:
    from scipy.special import erf as _erf
    def erf(x): return _erf(x)
except Exception:
    _vec = np.vectorize(math.erf)
    def erf(x): return _vec(x)

MODEL = "EleutherAI/pythia-70m-deduped"
PROMPTS = ["The capital of France is", "When John and Mary went to the store, John gave a drink to",
           "The Eiffel Tower is located in the city of", "Water is made of hydrogen and"]


def npd(t):
    return t.detach().double().numpy()


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def softmax_causal(scores):                                                           # [n,n] -> row softmax with causal mask
    n = scores.shape[0]
    s = scores.copy()
    s[np.triu(np.ones((n, n), bool), 1)] = -np.inf
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def recon_neox(model, ids):
    """Re-derive Pythia's whole forward FROM THE WEIGHTS. Returns (logits, x_final, writes)."""
    c = model.config
    L, NH, H = c.num_hidden_layers, c.num_attention_heads, c.hidden_size
    HD = H // NH; rot = int(HD * c.rotary_pct); base = c.rotary_emb_base
    ne = model.gpt_neox
    wte = npd(ne.embed_in.weight)
    n = len(ids)
    x = wte[list(ids)]                                                                 # no learned positions (rotary)
    # The rotary table is a deterministic, parameter-free function of position. A hand recompute lands ~5e-8 off
    # the model's (its table is fp32-precision), which accumulates to a ~1e-6 residual at the logits — so take
    # the model's OWN cos/sin from its rotary sub-module: exact, and no hand-rolled table to mis-match.
    # Borrow the model's OWN cos/sin — version-robust across transformers' rotary refactors:
    #   newer (>=4.45): model-level  ne.rotary_emb(x, position_ids) -> cos/sin [1, n, head_dim]
    #   older (<=4.44): per-layer    ne.layers[0].attention.rotary_emb(x, seq_len) -> cos/sin [n, rot]
    # Either way we normalize to [n, rot]. (Hand-computing would sit ~5e-8 off the model's fp32 table -> ~1e-6 residual.)
    with torch.no_grad():
        if hasattr(ne, "rotary_emb"):
            _cos, _sin = ne.rotary_emb(torch.zeros(1, n, H, dtype=torch.float64), torch.arange(n).unsqueeze(0))
        else:
            _r = ne.layers[0].attention.rotary_emb
            _cos, _sin = _r(torch.zeros(1, 1, n, 1, dtype=torch.float64), seq_len=n)
    cos = npd(_cos); cos = cos.reshape(-1, cos.shape[-1])[:n, :rot]                     # [n, rot], fp64 (either API)
    sin = npd(_sin); sin = sin.reshape(-1, sin.shape[-1])[:n, :rot]
    half = rot // 2

    def rope(t):                                                                       # t [n, NH, HD]
        tr, tp = t[..., :rot], t[..., rot:]
        rh = np.concatenate([-tr[..., half:], tr[..., :half]], axis=-1)
        return np.concatenate([tr * cos[:, None, :] + rh * sin[:, None, :], tp], axis=-1)

    writes = {"embed": x.copy()}
    for i in range(L):
        ly = ne.layers[i]
        a = ln_forward(x, npd(ly.input_layernorm.weight), npd(ly.input_layernorm.bias))
        qkv = (a @ npd(ly.attention.query_key_value.weight).T + npd(ly.attention.query_key_value.bias)).reshape(n, NH, 3 * HD)
        q, k, v = rope(qkv[..., :HD]), rope(qkv[..., HD:2 * HD]), qkv[..., 2 * HD:]
        z = np.zeros((n, H)); scale = 1.0 / math.sqrt(HD)
        for hh in range(NH):
            z[:, hh * HD:(hh + 1) * HD] = softmax_causal((q[:, hh] @ k[:, hh].T) * scale) @ v[:, hh]
        attn_out = z @ npd(ly.attention.dense.weight).T + npd(ly.attention.dense.bias)
        b = ln_forward(x, npd(ly.post_attention_layernorm.weight), npd(ly.post_attention_layernorm.bias))
        mlp_out = gelu(b @ npd(ly.mlp.dense_h_to_4h.weight).T + npd(ly.mlp.dense_h_to_4h.bias)) \
            @ npd(ly.mlp.dense_4h_to_h.weight).T + npd(ly.mlp.dense_4h_to_h.bias)
        writes[("attn", i)] = attn_out.copy(); writes[("mlp", i)] = mlp_out.copy()
        x = x + attn_out + mlp_out                                                     # PARALLEL residual
    fln_w, fln_b = npd(ne.final_layer_norm.weight), npd(ne.final_layer_norm.bias)
    U = npd(model.embed_out.weight)
    return ln_forward(x, fln_w, fln_b) @ U.T, x, writes


def run():
    from transformers import GPTNeoXForCausalLM, AutoTokenizer
    m = GPTNeoXForCausalLM.from_pretrained(MODEL).double().eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    L = m.config.n_layer if hasattr(m.config, "n_layer") else m.config.num_hidden_layers
    print(f"================  {MODEL}  (GPT-NeoX: rotary + parallel residual + erf-gelu, L={L})  ================")
    gf = npd(m.gpt_neox.final_layer_norm.weight); bf = npd(m.gpt_neox.final_layer_norm.bias)
    U = npd(m.embed_out.weight)

    # CERTIFY: recon == model (the gate)
    cerr = 0.0
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids[0].tolist()
        with torch.no_grad():
            real = npd(m(torch.tensor([ids])).logits[0])
        rec, _, _ = recon_neox(m, ids)
        cerr = max(cerr, float(np.abs(rec - real).max()))
    print(f"  (1) SUBSTRATE CERTIFY  max|recon - model| = {cerr:.2e}  "
          f"[{'PASS — the exact read GENERALIZES to GPT-NeoX' if cerr < 1e-8 else 'FAIL — debug the recon'}] ({len(PROMPTS)} prompts)")

    # FAN GATE-R: the signed contributions sum to the logit through final_layer_norm
    ids = tok("The capital of France is", return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
    tgt = tok(" Paris", add_special_tokens=False).input_ids[0]; foil = tok(" London", add_special_tokens=False).input_ids[0]
    logits, xf, writes = recon_neox(m, ids)
    r = xf[rp]; sigma = math.sqrt(float(r.var()) + 1e-5); d = U[tgt] - U[foil]
    con = {kk: dla_dir_through_lnf(w[rp], gf, sigma, d) for kk, w in writes.items()}
    con["ln_f_bias"] = float(bf @ d)
    ld = float(logits[rp][tgt] - logits[rp][foil]); resid = abs(ld - sum(con.values()))
    print(f"  (2) FAN GATE-R  'The capital of France is' -> Paris vs London: logit_diff {ld:+.4f}, "
          f"residual {resid:.2e}  ({len(con)} signed components) [{'PASS' if resid < 1e-8 else 'FAIL'}]")
    print(f"  VERDICT: the exact-read method is {'ARCHITECTURE-GENERAL (certify + fan close on GPT-NeoX)' if cerr < 1e-8 and resid < 1e-8 else 'NOT YET — debug'}.")


if __name__ == "__main__":
    run()
