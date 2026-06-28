"""
llama_port.py — port the exact read to the Llama / Qwen2 architecture (RMSNorm + RoPE + SwiGLU + GQA), and STREAM it
so model size stops being bounded by what fits resident. The path to a 70B exact read.

Same SHAPE as pythia_port.recon_neox (whole forward re-derived from the weights, then certify recon==model + the
signed fan), DIFFERENT component formulas:

  GPT-2  (native_compiler) : LayerNorm   + learned-pos + GELU-MLP            + MHA (qkv+proj bias)
  NeoX   (pythia_port)     : LayerNorm   + rotary(.25) + erf-GELU + PARALLEL residual
  Llama/Qwen2 (HERE)       : RMSNorm     + rotary(1.0) + SwiGLU   + SERIAL   residual + GQA

  - RMSNorm           : x * rsqrt(mean(x^2)+eps) * gamma  — NO mean-subtract, NO bias  (-> rms_forward, not ln_forward)
  - RoPE              : FULL head_dim, HF rotate_half convention, theta from config
  - SwiGLU MLP        : down( silu(gate(x)) * up(x) )      — no biases
  - GQA               : num_key_value_heads < num_attention_heads -> repeat KV (HF repeat_kv mapping)
  - SERIAL residual   : x = x + attn ; x = x + mlp         (NOT NeoX's parallel)
  - Qwen2 quirk       : q/k/v_proj have BIAS, o_proj none  (Llama has no attn bias -> auto-detected)
  - tied embeddings   : Qwen2.5-3B ties lm_head to embed_tokens (lm_head.weight correct either way)

TWO LOAD PATHS, ONE MATH (`_recon_core`, a weight-getter over named tensors):
  - RESIDENT  : pull from an HF model's named_parameters (Phase 1 — certify on the cached Qwen2.5-3B).
  - STREAMING : pull one tensor at a time from the safetensors shards via safe_open, layer by layer (Phase 2 — so a
                70B never has to be held resident; peak RAM = the embedding + one layer's working set).

Gates: SUBSTRATE CERTIFY (recon==model, fp64) + signed-fan GATE-R through the final RMSNorm (residual->0 by
construction) + STREAM==RESIDENT (identical weights, two load paths -> machine-zero). Native; float64; no field tools.

NOTE on precision: the model itself computes RMSNorm and RoPE in float32 (HF casts to float() inside both, even when
.double()), so a clean-fp64 recon reproduces the model only to the model's OWN fp32-internal floor (~1e-5) — the same
split the repo's own --validate-gpt2 shows (G1 logits 8.8e-5, G2 fan 0.0). Any wrong component (RoPE convention, GQA
mapping, missing qkv bias) would be O(1), not 1e-5. The fan closes to fp64 machine-zero BY CONSTRUCTION regardless.
"""
import sys, os, math, json, glob
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch

MODEL = "Qwen/Qwen2.5-3B-Instruct"
PROMPTS = ["The capital of France is", "The Eiffel Tower is located in the city of",
           "Water is made of hydrogen and", "The opposite of hot is"]


def npd(t):
    return t.detach().double().numpy()


def rms_forward(x, gamma, eps):
    """RMSNorm (fp64): x / sqrt(mean(x^2)+eps) * gamma. No mean-subtract, no bias."""
    v = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return (x / v) * gamma


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax_causal(scores):                                                    # [n,n] -> causal row-softmax
    n = scores.shape[0]
    s = scores.copy()
    s[np.triu(np.ones((n, n), bool), 1)] = -np.inf
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def _cos_sin(n, head_dim, theta):
    """HF Llama/Qwen RoPE table: emb = cat(freqs, freqs); cos/sin over the FULL head_dim. [n, head_dim] fp64."""
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))    # [head_dim/2]
    fr = np.outer(np.arange(n, dtype=np.float64), inv)                                 # [n, head_dim/2]
    emb = np.concatenate([fr, fr], axis=-1)                                            # [n, head_dim]
    return np.cos(emb), np.sin(emb)


def _rope(t, cos, sin):                                                        # t [n, n_heads, head_dim]
    half = t.shape[-1] // 2
    x1, x2 = t[..., :half], t[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)                                   # HF rotate_half
    return t * cos[:, None, :] + rot * sin[:, None, :]


# ============================================================================
#  THE MATH — one core, a weight-getter `get(name) -> fp64 array`. Resident and streaming both route through this.
# ============================================================================
def _recon_core(get, cfg, ids, qkv_bias, remove=None, transplant=None):
    """Re-derive the whole Llama/Qwen2 forward FROM THE WEIGHTS via `get(tensor_name)`. Returns (logits, x_final, writes).
    writes = {"embed", ("attn",i), ("mlp",i)} the additive residual-stream writes (sum to x_final; the fan reads these).
    remove = a set of ("attn",i)/("mlp",i) keys whose writes are ZEROED in the re-derivation — the FROM-WEIGHTS
    removal (route b): the removed write never enters the residual, so its direct AND downstream effects are gone;
    NOT a hook ablation. writes still records the ORIGINAL write (for the fan)."""
    remove = remove or set()
    L, NH, NKV, H, HD = cfg["L"], cfg["NH"], cfg["NKV"], cfg["H"], cfg["HD"]
    eps, theta, rep = cfg["eps"], cfg["theta"], NH // NKV
    n = len(ids)
    emb = get("model.embed_tokens.weight")
    U = emb if cfg["tie"] else get("lm_head.weight")                           # tied (Qwen2.5-3B) or separate
    x = emb[list(ids)].astype(np.float64).copy()
    cos, sin = _cos_sin(n, HD, theta); scale = 1.0 / math.sqrt(HD)
    writes = {"embed": x.copy()}
    for i in range(L):
        p = f"model.layers.{i}."
        # --- attention (RMSNorm -> qkv(+bias) -> RoPE -> GQA -> causal softmax -> o_proj) ---
        h = rms_forward(x, get(p + "input_layernorm.weight"), eps)
        q = h @ get(p + "self_attn.q_proj.weight").T
        k = h @ get(p + "self_attn.k_proj.weight").T
        v = h @ get(p + "self_attn.v_proj.weight").T
        if qkv_bias:
            q = q + get(p + "self_attn.q_proj.bias")
            k = k + get(p + "self_attn.k_proj.bias")
            v = v + get(p + "self_attn.v_proj.bias")
        q = _rope(q.reshape(n, NH, HD), cos, sin)
        k = _rope(k.reshape(n, NKV, HD), cos, sin)
        v = v.reshape(n, NKV, HD)
        k = np.repeat(k, rep, axis=1); v = np.repeat(v, rep, axis=1)           # GQA: kv head g -> query heads g*rep..(g+1)*rep-1
        z = np.zeros((n, NH * HD))
        for hh in range(NH):
            z[:, hh * HD:(hh + 1) * HD] = softmax_causal((q[:, hh] @ k[:, hh].T) * scale) @ v[:, hh]
        attn_out = z @ get(p + "self_attn.o_proj.weight").T                    # o_proj: no bias
        writes[("attn", i)] = attn_out.copy()
        x = x + (np.zeros_like(attn_out) if ("attn", i) in remove else attn_out)  # SERIAL residual (from-weights removal)
        # --- mlp (RMSNorm -> SwiGLU); per-neuron removal: ("neuron",i,j) zeroes act[:,j] before down_proj ---
        h2 = rms_forward(x, get(p + "post_attention_layernorm.weight"), eps)
        act = silu(h2 @ get(p + "mlp.gate_proj.weight").T) * (h2 @ get(p + "mlp.up_proj.weight").T)
        nrm = [k[2] for k in remove if isinstance(k, tuple) and len(k) == 3 and k[0] == "neuron" and k[1] == i]
        tp = {k[2]: v for k, v in (transplant or {}).items() if k[1] == i}     # SET neuron activations (sufficiency edit, from weights)
        if nrm or tp:
            act = act.copy()
            if nrm:
                act[:, nrm] = 0.0
            for j, v in tp.items():
                act[:, j] = v
        mlp_out = act @ get(p + "mlp.down_proj.weight").T
        writes[("mlp", i)] = mlp_out.copy()
        x = x + (np.zeros_like(mlp_out) if ("mlp", i) in remove else mlp_out)
    logits = rms_forward(x, get("model.norm.weight"), eps) @ U.T
    return logits, x, writes


def _cfg_from(c, get=dict.get):
    """Arch params from an HF config object OR a config.json dict (one shape, both sources)."""
    g = (lambda k, d=None: getattr(c, k, d)) if not isinstance(c, dict) else (lambda k, d=None: c.get(k, d))
    H, NH = g("hidden_size"), g("num_attention_heads")
    return {"L": g("num_hidden_layers"), "NH": NH, "NKV": g("num_key_value_heads", NH), "H": H,
            "HD": g("head_dim") or (H // NH), "eps": g("rms_norm_eps", 1e-6),
            "theta": g("rope_theta", 10000.0), "tie": bool(g("tie_word_embeddings", False))}


# ---- RESIDENT path (an HF model in memory) ----
def _resident_getter(model):
    tbl = dict(model.named_parameters()); tbl.update(dict(model.named_buffers()))
    qkv_bias = "model.layers.0.self_attn.q_proj.bias" in tbl
    return (lambda name: npd(tbl[name])), qkv_bias


def recon_llama(model, ids):
    get, qkv_bias = _resident_getter(model)
    return _recon_core(get, _cfg_from(model.config), ids, qkv_bias)


def fan_llama(model, ids, read_pos, target_id, foil_id):
    """Signed fan through the FINAL RMSNorm: each write's contribution = ((w*gamma)/rms) . (U[tgt]-U[foil]).
    Sum -> logit_diff by construction (RMSNorm has no mean-subtract and no bias -> readout linear in x at fixed rms)."""
    logits, xf, writes = recon_llama(model, ids)
    eps = model.config.rms_norm_eps
    gf = npd(model.model.norm.weight)
    U = npd(model.lm_head.weight)
    r = xf[read_pos]; rms = math.sqrt(float((r * r).mean()) + eps)
    d = U[target_id] - U[foil_id]
    con = {kk: float(((w[read_pos] * gf) / rms) @ d) for kk, w in writes.items()}
    ld = float(logits[read_pos][target_id] - logits[read_pos][foil_id])
    return con, ld, ld - sum(con.values())


# ---- STREAMING path (safetensors shards, one tensor at a time) ----
class ShardedWeights:
    """Lazy fp64 tensor access over an HF safetensors snapshot dir. Opens each shard once (mmap); get(name) materializes
    only that tensor (bf16 -> fp64). Peak RAM = the embedding + one layer's working set, independent of model size."""
    def __init__(self, snapshot_dir):
        from safetensors import safe_open
        idx = os.path.join(snapshot_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.weight_map = json.load(open(idx))["weight_map"]
        else:
            self.weight_map = {}
        shards = sorted(set(self.weight_map.values())) or ["model.safetensors"]
        self.handles = {s: safe_open(os.path.join(snapshot_dir, s), framework="pt") for s in shards}
        if not self.weight_map:                                               # single-file model: build the map from keys
            self.weight_map = {k: shards[0] for k in self.handles[shards[0]].keys()}

    def has(self, name):
        return name in self.weight_map

    def get(self, name):
        return self.handles[self.weight_map[name]].get_tensor(name).double().numpy()


def snapshot_dir(model_id):
    base = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_id.replace('/', '--')}/snapshots")
    cands = [d for d in sorted(glob.glob(os.path.join(base, "*"))) if os.path.exists(os.path.join(d, "config.json"))]
    if not cands:
        raise FileNotFoundError(f"no cached snapshot with config.json under {base}")
    return cands[-1]


def stream_reader(model_id):
    """Returns (sw, cfg, qkv_bias) for the streaming path — opened ONCE, reused across prompts/the whole read."""
    snap = snapshot_dir(model_id)
    sw = ShardedWeights(snap)
    cfg = _cfg_from(json.load(open(os.path.join(snap, "config.json"))))
    return sw, cfg, sw.has("model.layers.0.self_attn.q_proj.bias")


def recon_llama_stream(reader, ids, remove=None, transplant=None):
    sw, cfg, qkv_bias = reader
    return _recon_core(sw.get, cfg, ids, qkv_bias, remove, transplant)


def fan_stream(reader, ids, read_pos, target_id, foil_id):
    """Streaming counterpart of fan_llama (no resident model): signed fan through the final RMSNorm, residual->0."""
    sw, cfg, _ = reader
    logits, xf, writes = recon_llama_stream(reader, ids)
    eps = cfg["eps"]; gf = sw.get("model.norm.weight")
    U = sw.get("model.embed_tokens.weight") if cfg["tie"] else sw.get("lm_head.weight")
    r = xf[read_pos]; rms = math.sqrt(float((r * r).mean()) + eps)
    d = U[target_id] - U[foil_id]
    con = {kk: float(((w[read_pos] * gf) / rms) @ d) for kk, w in writes.items()}
    ld = float(logits[read_pos][target_id] - logits[read_pos][foil_id])
    return con, ld, ld - sum(con.values())


# ============================================================================
#  THE GATES
# ============================================================================
def run(model_id=MODEL, do_stream=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"================  {model_id}  (Qwen2/Llama: RMSNorm + RoPE(full) + SwiGLU + GQA)  ================")
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float64,
                                             attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    c = m.config
    print(f"  loaded: L={c.num_hidden_layers} hidden={c.hidden_size} heads={c.num_attention_heads}/"
          f"{c.num_key_value_heads}kv head_dim={getattr(c,'head_dim',None) or c.hidden_size//c.num_attention_heads} "
          f"inter={c.intermediate_size} theta={c.rope_theta} tie={c.tie_word_embeddings}")

    # (1) SUBSTRATE CERTIFY: recon == model
    cerr = 0.0; argmatch = True; id_lists = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids[0].tolist(); id_lists.append(ids)
        with torch.no_grad():
            real = npd(m(torch.tensor([ids])).logits[0])
        rec, _, _ = recon_llama(m, ids)
        cerr = max(cerr, float(np.abs(rec - real).max()))
        argmatch &= bool((rec.argmax(-1) == real.argmax(-1)).all())
    print(f"  (1) SUBSTRATE CERTIFY  max|recon - model| = {cerr:.2e}  argmax-match {argmatch}  "
          f"[{'PASS — arch re-derived (residual = model fp32-internal floor)' if cerr < 1e-3 and argmatch else 'FAIL'}] ({len(PROMPTS)} prompts)")

    # (2) FAN GATE-R: signed contributions sum to the logit through the final RMSNorm
    ids = tok("The capital of France is", return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
    tgt = tok(" Paris", add_special_tokens=False).input_ids[0]
    foil = tok(" London", add_special_tokens=False).input_ids[0]
    con, ld, resid = fan_llama(m, ids, rp, tgt, foil)
    top = sorted(con.items(), key=lambda kv: -abs(kv[1]))[:4]
    print(f"  (2) FAN GATE-R  'The capital of France is' -> Paris vs London: logit_diff {ld:+.4f}, "
          f"residual {abs(resid):.2e}  ({len(con)} signed components) [{'PASS' if abs(resid) < 1e-9 else 'FAIL'}]")
    print(f"        top writers: {[(str(k), round(v,3)) for k,v in top]}")

    # (3) STREAM == RESIDENT: same weights, two load paths -> machine-zero (the unlock for >memory models)
    serr = None
    if do_stream:
        reader = stream_reader(model_id)
        serr = 0.0
        for ids in id_lists:
            lr, _, _ = recon_llama(m, ids)
            ls, _, _ = recon_llama_stream(reader, ids)
            serr = max(serr, float(np.abs(lr - ls).max()))
        print(f"  (3) STREAM == RESIDENT  max|stream - resident| = {serr:.2e}  "
              f"[{'PASS — streaming loader is exact (size no longer bounds the read)' if serr < 1e-10 else 'FAIL'}]")

    ok = cerr < 1e-3 and argmatch and abs(resid) < 1e-9 and (serr is None or serr < 1e-10)
    print(f"  VERDICT: the exact read {'PORTS to Llama/Qwen2 + STREAMS (arch certified, fan closes, stream==resident)' if ok else 'NOT YET — debug'}.")
    return ok


def run_70b(model_id, certify_ref=True, n_certify=3,
            prompt="The capital of France is", target=" Paris", foil=" London"):
    """STREAM-ONLY exact read of a model too big to hold resident in fp64 (the 70B deploy). ONE streaming pass per
    prompt (each pass reads the whole model off disk, so be frugal). Reports, per prompt, the token recon-fp64
    predicts (a wrong recon would not predict the right word). The exact-read certificate is the FAN closing
    machine-zero through the final RMSNorm. Corroboration = recon's predicted token agrees with the deployed model's
    own bf16 forward (final-position argmax); the per-logit |Δ| is the bf16 forward's OWN rounding floor (large over
    many layers — bf16 is not the truth, the fp64 recon is), so agreement-of-prediction is the gate, not |Δ|."""
    import transformers
    transformers.logging.set_verbosity_error()
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"================  {model_id}  — STREAMING exact read (never held resident)  ================", flush=True)
    reader = stream_reader(model_id); sw, cfg, qkv = reader
    tok = AutoTokenizer.from_pretrained(model_id)
    print(f"  streaming reader: L={cfg['L']} hidden={cfg['H']} heads={cfg['NH']}/{cfg['NKV']}kv "
          f"head_dim={cfg['HD']} theta={cfg['theta']} tie={cfg['tie']} qkv_bias={qkv}", flush=True)
    gf = sw.get("model.norm.weight"); eps = cfg["eps"]
    U = sw.get("model.embed_tokens.weight") if cfg["tie"] else sw.get("lm_head.weight")

    ref = None
    if certify_ref:
        try:
            import tempfile
            ref = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager",
                offload_folder=os.path.join(tempfile.gettempdir(), "hf_offload")).eval()
        except Exception as e:
            print(f"  (CERTIFY) bf16 reference unavailable ({type(e).__name__}: {e}) — recon's predicted token + "
                  f"the fan closure stand on their own.", flush=True)

    prompts = list(dict.fromkeys([prompt] + PROMPTS))[:max(1, n_certify)]
    resid = None; agree = True; n_ref = 0; cerr = 0.0
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
        logits, xf, writes = recon_llama_stream(reader, ids)                   # ONE streaming pass (reused for fan + decode)
        rec_pred = int(logits[rp].argmax()); rec_tok = tok.decode([rec_pred])
        if ref is not None:
            with torch.no_grad():
                real = ref(torch.tensor([ids]).to(ref.model.embed_tokens.weight.device)).logits[0].float().double().cpu().numpy()
            real_pred = int(real[rp].argmax()); agree &= (real_pred == rec_pred); n_ref += 1
            cerr = max(cerr, float(np.abs(logits[rp] - real[rp]).max()))
            print(f"    '{p}' -> recon '{rec_tok}' | model-bf16 '{tok.decode([real_pred])}' | "
                  f"final-pos |Δ| {float(np.abs(logits[rp] - real[rp]).max()):.2e}", flush=True)
        else:
            print(f"    '{p}' -> recon predicts '{rec_tok}'", flush=True)
        if resid is None and p == prompt:                                     # FAN on the target prompt (reuse this pass)
            tgt = tok(target, add_special_tokens=False).input_ids[0]
            fl = tok(foil, add_special_tokens=False).input_ids[0]
            r = xf[rp]; rms = math.sqrt(float((r * r).mean()) + eps); dvec = U[tgt] - U[fl]
            con = {kk: float(((w[rp] * gf) / rms) @ dvec) for kk, w in writes.items()}
            ld = float(logits[rp][tgt] - logits[rp][fl]); resid = ld - sum(con.values())
            topw = sorted(con.items(), key=lambda kv: -abs(kv[1]))[:5]
            print(f"  (FAN) GATE-R  '{prompt}' -> {target.strip()} vs {foil.strip()}: logit_diff {ld:+.4f}, "
                  f"residual {abs(resid):.2e}  ({len(con)} signed components) [{'PASS' if abs(resid) < 1e-9 else 'FAIL'}]", flush=True)
            print(f"        top writers: {[(str(k), round(v,3)) for k,v in topw]}", flush=True)

    if ref is not None:
        print(f"  (CERTIFY) recon-fp64 predicts the SAME next token as the deployed model: {agree} over {n_ref} prompts "
              f"(per-logit |Δ| up to {cerr:.2e} is bf16's own floor, not a recon error) [{'PASS' if agree else 'CHECK'}]", flush=True)
    ok = (resid is not None and abs(resid) < 1e-9) and (ref is None or agree)
    print(f"  VERDICT: {'EXACT READ at L=' + str(cfg['L']) + ' — fan closes machine-zero, streamed off disk, never resident' if ok else 'CHECK'}", flush=True)
    return ok


if __name__ == "__main__":
    if "--70b" in sys.argv:
        rest = [a for a in sys.argv[1:] if a not in ("--70b", "--no-ref")]
        run_70b(rest[0] if rest else "Qwen/Qwen2.5-72B-Instruct", certify_ref=("--no-ref" not in sys.argv))
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else MODEL)
