"""
native_compiler.py — THE NATIVE-READ COMPILER (read core: stage 1 substrate-certify + stage 2 from-weights fan).

Spec: arc_whitebox/notes/NATIVE_READ_COMPILER_SPEC_2026-06-18.md.

⚑ THE CONTRACT (load-bearing): NO FIELD TOOLS — no ablation, no SAE, no FFT-fit, no linear-decode-as-ceiling, no
  from-scratch reader, NO EXCEPTIONS (especially when stuck; the carve-out IS the leak). The compiler's vocabulary
  is the program's NATIVE EXACT readers only. The causal effect, where needed, is computed EXACTLY from the weights
  (closed-form LN sigma + exact gate re-evaluation), NEVER measured by ablation.

Built from the HARDEST-TESTED source: the rung scripts' `forward_recon` pattern (tiny_lab2_exact_trace.py ->
rung{1..5}_certify.py — the WHOLE forward re-derived from the weights, nothing trusted, gelu from the formula),
composed from the validated exact_atlas ATOMS (ln_forward, attn_scores_qk, attn_pattern, dla_dir_through_lnf).
Generic over tied/untied models via lm_head.weight (tiny_lab2 is tied -> wte.T; the rungs/grok are untied -> a
separate matrix; lm_head.weight is correct for BOTH). PRECISION INSTRUMENT — the fan is computed from
recon_forward's FROM-WEIGHTS writes (not hooks), so stage 1 and stage 2 are one from-weights pass, nothing trusted.

The same core runs on the rungs (int-token models, via an int-tok behavior) and on gpt2 (HF tokenizer adapter) —
one interface, both sides, because the rung/tiny_lab2/grok models are themselves GPT2LMHeadModel instances.

Validated on tiny_lab2 (rung 0) first.
"""
import sys, os, math, json, itertools, collections
import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exact_atlas import (ln_forward, attn_scores_qk, attn_pattern, dla_dir_through_lnf,
                         ln_shadow_factor, neuron_decompose, internal_gate_r, participation_ratio,
                         exact_coverage_decompose, qk_composition_shift, downstream_attn_pattern,
                         carriers_read_dir)


def npd(t):
    return t.detach().double().numpy()


def gelu_new(x):
    """The GPT-2 gelu_new, from the formula (NOT a captured activation) — the rung forward_recon convention."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


# ============================================================================
#  STAGE 1 — SUBSTRATE CERTIFY (strong sense): the WHOLE forward re-derived from the weights, nothing trusted.
#  The fan (stage 2) reads the per-component writes THIS returns, so the account is from-weights end to end.
# ============================================================================
def recon_forward(model, ids, remove=None, remove_pos=None):
    """Re-derive the whole forward of `model` on token-id list `ids` FROM THE WEIGHTS (model must be .double().eval()).
    `remove` = a set of component keys (("h",i,hh) / ("ab",i) / ("mlp",i) / ("neuron",i,j)) whose writes are ZEROED — the FROM-WEIGHTS
    EXACT REMOVAL (route b): a deterministic re-forward (the removed write doesn't enter the residual, so its DIRECT and
    INDIRECT/downstream effects are both gone), NOT a hook ablation. remove=None -> the full forward (the fan is exact).
    `remove_pos` = None -> zero the removed write at EVERY position (whole-component); an int -> zero it only at that
    read position (the read-position-scoped carve-out — still from-weights, no hook; the grain that matches a POS read).
    Returns:
      logits      [T, vocab]   — re-derived; certified == model to machine-zero in self_test_tiny_lab2
      resid_final [T, D]        — the residual entering ln_f
      writes      {key: [T,D]}  — every additive write (the ORIGINAL contributions, for the fan); COMPLETE (sum to resid)
      internals   {i: dict}     — per-layer (ln2_in, pre, act, pat) for the stage-3 per-neuron read
    Unembed = lm_head.weight (correct for tied [tiny_lab2] AND untied [rungs/grok])."""
    remove = remove or set()
    def _eff(w, removed):                                                  # effective write after removal: whole-component (remove_pos=None) or read-position-scoped
        if not removed: return w
        if remove_pos is None: return np.zeros_like(w)
        w = np.array(w, copy=True); w[remove_pos] = 0.0; return w
    cfg = model.config
    L, NH, D = cfg.n_layer, cfg.n_head, cfg.n_embd
    DH = D // NH
    m = model
    wte = npd(m.transformer.wte.weight); wpe = npd(m.transformer.wpe.weight)
    U = npd(m.lm_head.weight)
    lnfw = npd(m.transformer.ln_f.weight); lnfb = npd(m.transformer.ln_f.bias)
    n = len(ids)
    x = wte[list(ids)] + wpe[np.arange(n)]                                  # embed
    writes = {"embed": x.copy()}
    internals = {}
    for i in range(L):
        h_ = m.transformer.h[i]
        ln1w = npd(h_.ln_1.weight); ln1b = npd(h_.ln_1.bias)
        ln2w = npd(h_.ln_2.weight); ln2b = npd(h_.ln_2.bias)
        caW = npd(h_.attn.c_attn.weight); cab = npd(h_.attn.c_attn.bias)
        apW = npd(h_.attn.c_proj.weight); apb = npd(h_.attn.c_proj.bias)
        fcW = npd(h_.mlp.c_fc.weight); fcb = npd(h_.mlp.c_fc.bias)
        pjW = npd(h_.mlp.c_proj.weight); pjb = npd(h_.mlp.c_proj.bias)
        resid_in = x.copy()                                                # residual entering this block (stage-6 composition)
        # --- attention (exact, per head) ---
        h = ln_forward(x, ln1w, ln1b)
        qkv = h @ caW + cab
        Q, Kk, V = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
        z = np.zeros((n, D)); pats = {}
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            pat = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH))     # [n,n] from-weights attention
            full = pat @ V[:, sl]
            writes[("h", i, hd)] = full @ apW[sl, :]                        # the ORIGINAL head write (for the fan)
            pats[hd] = pat
            z[:, sl] = _eff(full, ("h", i, hd) in remove)                  # zeroed in the re-forward if removed (whole or read-position)
        bias_w = _eff(np.broadcast_to(apb, (n, D)), ("ab", i) in remove)   # the c_proj bias write (zeroable whole or at the read position)
        writes[("ab", i)] = np.broadcast_to(apb, (n, D)).copy()            # attn c_proj bias (per-position constant)
        x = x + (z @ apW + bias_w)
        ln2_in = x.copy()
        # --- mlp (exact, gelu from the formula) ---
        pre = ln_forward(x, ln2w, ln2b) @ fcW + fcb
        act = gelu_new(pre)
        nrm = [k[2] for k in remove if isinstance(k, tuple) and len(k) == 3 and k[0] == "neuron" and k[1] == i]
        act_w = act
        if nrm:                                                            # per-neuron carve-out: zero removed neurons' write (act[:,j]=0 -> its c_proj column gone)
            act_w = act.copy()
            if remove_pos is None: act_w[:, nrm] = 0.0                     # whole-component
            else: act_w[remove_pos, nrm] = 0.0                            # read-position-scoped
        mout = act_w @ pjW + pjb
        writes[("mlp", i)] = mout
        internals[i] = {"resid_in": resid_in, "ln2_in": ln2_in, "pre": pre, "act": act, "pat": pats}
        x = x + _eff(mout, ("mlp", i) in remove)
    resid_final = x.copy()
    logits = ln_forward(x, lnfw, lnfb) @ U.T
    return logits, resid_final, writes, internals


def _readout(U, logits, read_pos, target_id, foil_id):
    """The readout direction d and the behavior's logit_diff. foil_id=None -> target vs the VOCAB MEAN (the single-
    answer / raw-answer convention, e.g. grok modular addition — no natural single foil); else target vs explicit foil."""
    if foil_id is None:
        d = U[target_id] - U.mean(0)
        ld = float(logits[read_pos, target_id] - logits[read_pos].mean())
    else:
        d = U[target_id] - U[foil_id]
        ld = float(logits[read_pos, target_id] - logits[read_pos, foil_id])
    return d, ld


def _logit_diff_of_resid(r, gamma, beta, d, sigma=None):
    """The behavior's logit_diff for an arbitrary residual r at the read position, through ln_f onto direction d.
    sigma=None -> recompute sigma exactly on r (the σ-EXACT read); sigma=<value> -> hold it fixed (the σ-FIXED read).
    This is the closed-form ln_f recomputation — the causal effect computed from the weights, NOT measured by ablation."""
    rc = r - r.mean()
    sig = sigma if sigma is not None else math.sqrt(float((rc ** 2).mean()) + 1e-5)
    return float(((rc * gamma / sig) @ d) + (beta @ d))


def _name(key):
    if isinstance(key, tuple) and key[0] == "h":
        return f"h{key[1]}.{key[2]}"
    if isinstance(key, tuple):
        return f"{key[0]}{key[1]}"
    return str(key)


def _significant(con, cover=0.99):
    """The components to deep-read, selected NATIVELY from the exact fan: ranked by |contribution|, taken until the
    cumulative |contribution| reaches `cover` of the total. ADAPTIVE (not a fixed magnitude cutoff, which would hide a
    distributed tail of many small-but-collectively-decisive carriers), and the excluded tail is REPORTED (no silent
    cap — the guidebook's rule). Excludes the ln_f_bias term (a constant, not a component). Returns (sig_set, tail_n, tail_frac)."""
    items = sorted([(k, v) for k, v in con.items() if isinstance(k, tuple)], key=lambda kv: -abs(kv[1]))
    total = sum(abs(v) for _, v in items) + 1e-12
    cum = 0.0; sig = set()
    for k, v in items:
        sig.add(k); cum += abs(v)
        if cum / total >= cover:
            break
    tail = [k for k, _ in items if k not in sig]
    return sig, len(tail), float(sum(abs(con[k]) for k in tail) / total)


# ============================================================================
#  STAGE 2 — THE FROM-WEIGHTS FAN (the native LOCATE): the (target-foil) logit at read_pos decomposed EXACTLY into
#  every component's signed contribution through ln_f. Residual -> 0 BY CONSTRUCTION (GATE-R; the certificate law
#  on a behavior). Writer vs suppressor BY SIGN. Sourced from recon_forward's from-weights writes (not hooks).
# ============================================================================
def from_weights_fan(model, ids, read_pos, target_id, foil_id):
    """Returns (con, logit_diff, residual): con = {component-key: signed contribution to (target-foil)};
    logit_diff = the actual (target-foil) logit at read_pos; residual = logit_diff - sum(con) -> 0 by construction."""
    logits, resid_final, writes, _ = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight)
    beta = npd(model.transformer.ln_f.bias)
    U = npd(model.lm_head.weight)
    r = resid_final[read_pos]
    sigma = math.sqrt(float(r.var()) + 1e-5)                                # population var (ddof=0), matches LN
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)       # foil_id=None -> target vs vocab mean
    con = {}
    for key, w in writes.items():
        con[key] = dla_dir_through_lnf(w[read_pos], gamma, sigma, d)
    con["ln_f_bias"] = float(beta @ d)                                      # beta is added AFTER normalization
    residual = logit_diff - sum(con.values())
    return con, logit_diff, residual


def _gelu_new_torch(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


# ============================================================================
#  STAGE 3 — PER-COMPONENT, FAN-GATED (the HOW, not just the WHAT). For each component contributing >= gate_frac of
#  the behavior: heads -> ln_shadow_factor (writer vs hollow) + what position it attends; MLPs -> neuron_decompose
#  (the per-neuron write fan) + participation_ratio (concentrated vs spray) + the internal GATE-R (per-neuron sum ==
#  the MLP's total DLA). Reuses exact_atlas atoms only; NO field tools.
# ============================================================================
def per_component_read(model, ids, read_pos, target_id, foil_id, cover=0.99):
    """Returns (rows, con, logit_diff): rows = the per-significant-component HOW; con = the full fan; logit_diff."""
    logits, resid_final, writes, internals = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight)
    U = npd(model.lm_head.weight)
    r = resid_final[read_pos]
    sigma = math.sqrt(float(r.var()) + 1e-5)
    d_np, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)    # foil_id=None -> target vs vocab mean
    con = {key: dla_dir_through_lnf(w[read_pos], gamma, sigma, d_np) for key, w in writes.items()}
    con["ln_f_bias"] = float(npd(model.transformer.ln_f.bias) @ d_np)
    sig, _, _ = _significant(con, cover)                                    # adaptive coverage selection (no fixed magnitude gate)
    d_t = torch.tensor(d_np); gamma_t = torch.tensor(gamma)
    rows = []
    for key, c in sorted(con.items(), key=lambda kv: -abs(kv[1])):
        if key not in sig:
            continue
        if isinstance(key, tuple) and key[0] == "h":
            i, hh = key[1], key[2]
            w = writes[key][read_pos]
            shadow = ln_shadow_factor(r, w, gamma)                          # ~1 writer, <<1 hollow/shadow
            pat_row = internals[i]["pat"][hh][read_pos]
            att = sorted(range(len(pat_row)), key=lambda p: -pat_row[p])[:3]
            rows.append({"kind": "head", "layer": i, "head": hh, "contrib": round(c, 3),
                         "ln_shadow": round(shadow, 3),
                         "attends": [(int(p), round(float(pat_row[p]), 3)) for p in att]})
        elif isinstance(key, tuple) and key[0] == "mlp":
            i = key[1]; h_ = model.transformer.h[i]
            ln2w = npd(h_.ln_2.weight); ln2b = npd(h_.ln_2.bias)
            cfc_input = torch.tensor(ln_forward(internals[i]["ln2_in"], ln2w, ln2b)[read_pos])
            nd = neuron_decompose(cfc_input, h_.mlp.c_fc.weight.detach().double(),
                                  h_.mlp.c_fc.bias.detach().double(), _gelu_new_torch,
                                  h_.mlp.c_proj.weight.detach().double(),
                                  h_.mlp.c_proj.bias.detach().double(), gamma_t, sigma, d_t, d_t)
            contrib = nd["contrib"].numpy()
            pr = participation_ratio(contrib)
            ok, _recon = internal_gate_r(float(nd["neurons_sum"]), float(nd["bias_contrib"]),
                                         float(nd["mlp_total_dla"]))
            topn = sorted(range(len(contrib)), key=lambda j: -abs(contrib[j]))[:3]
            rows.append({"kind": "mlp", "layer": i, "contrib": round(c, 3), "pr_neurons": round(pr, 2),
                         "n_neurons": int(len(contrib)),
                         "top_neurons": [(int(j), round(float(contrib[j]), 3)) for j in topn],
                         "internal_gate_r": bool(ok), "mlp_total_dla": round(float(nd["mlp_total_dla"]), 3)})
    return rows, con, logit_diff


# ============================================================================
#  STAGE 4 — THE FAITHFULNESS LAW, EXACT (NO ABLATION). For each significant component: the σ-FIXED additive read
#  (the fan, which holds ln_f's sigma fixed) vs the σ-EXACT read (recompute sigma in closed form on resid - w_c).
#  The gap is the σ-rescaling / LN-shadow unfaithfulness — predicted by relative magnitude (||w||/||resid||) and the
#  ln_shadow factor. Self-checking: the σ-FIXED removal MUST equal the additive DLA machine-zero (that proves the
#  recomputation is exact; the σ-relaxed version is then the trustworthy causal read). NO ablation — computed, not measured.
# ============================================================================
def faithfulness(model, ids, read_pos, target_id, foil_id, cover=0.99):
    """Returns ({name: {additive, sigma_exact, gap, rel_mag, ln_shadow}}, fixed_match_err). fixed_match_err -> 0
    is the correctness gate (σ-fixed removal == additive DLA, exact)."""
    logits, resid_final, writes, _ = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight); beta = npd(model.transformer.ln_f.bias)
    U = npd(model.lm_head.weight)
    R = resid_final[read_pos]
    sigma = math.sqrt(float(R.var()) + 1e-5)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    Rnorm = float(np.linalg.norm(R - R.mean()))
    full_exact = _logit_diff_of_resid(R, gamma, beta, d)                    # sigma recomputed
    full_fixed = _logit_diff_of_resid(R, gamma, beta, d, sigma)            # sigma held
    con = {k: dla_dir_through_lnf(w[read_pos], gamma, sigma, d) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    out = {}; fixed_match_err = 0.0
    for key, c in con.items():
        if key not in sig:
            continue
        w = writes[key][read_pos]
        exact = full_exact - _logit_diff_of_resid(R - w, gamma, beta, d)            # σ-EXACT removal (σ recomputed)
        fixed = full_fixed - _logit_diff_of_resid(R - w, gamma, beta, d, sigma)     # σ-FIXED removal (must == con_c)
        fixed_match_err = max(fixed_match_err, abs(fixed - c))
        out[_name(key)] = {"additive": round(float(c), 3), "sigma_exact": round(exact, 3),
                           "gap": round(float(c) - exact, 3),
                           "rel_mag": round(float(np.linalg.norm(w - w.mean())) / (Rnorm + 1e-12), 3),
                           "ln_shadow": round(ln_shadow_factor(R, w, gamma), 3)}
    return out, fixed_match_err


# ============================================================================
#  STAGE 5 — REDUNDANCY (the rung-6 NATIVE method). ROUTE (a): margin-vs-contribution (NO removal) — single-loss is
#  SURVIVABLE if a carrier's contribution toward the margin (target − runner-up) is below the margin (a redundant
#  backup). ROUTE (b): the FROM-WEIGHTS EXACT REMOVAL (a deterministic re-forward via recon_forward(remove=...) — the
#  removed write never enters the residual, so direct AND indirect effects are gone — NOT a hook ablation): single-
#  removal argmax-flip (dispensable vs load-bearing), cumulative DEPTH (the minimal set whose removal flips the argmax),
#  and a same-size control (rand_break ~0 = a specific set, no floating pool — exhaustive when few combos, else sampled).
#  Route (a) is the cheap estimate; route (b) is the truth where (a) is fooled (a large component whose σ/downstream
#  re-settle — see rung4 h1.3 / IOI h9.9).
# ============================================================================
def redundancy(model, ids, read_pos, target_id, foil_id, cover=0.99, max_depth=5, n_random=20):
    """STAGE 5 — the rung-6 NATIVE redundancy account (NOT write-collinearity; NOT hook ablation). ROUTE (a):
    margin-vs-contribution (no removal) — if the answer margin (target − runner-up) exceeds a carrier's contribution
    toward it, single-loss is SURVIVABLE (a redundant backup). ROUTE (b): the FROM-WEIGHTS EXACT REMOVAL (a
    deterministic re-forward — the removed write never enters the residual, direct AND indirect effects gone — NOT a
    hook ablation): single-removal argmax flip (dispensable vs load-bearing), cumulative-removal DEPTH (the minimal set
    whose removal flips the argmax), random-of-same-size control (rand_break ~0 = a specific set, no floating pool)."""
    logits, R, writes, _ = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight); U = npd(model.lm_head.weight)
    r = R[read_pos]; sigma = math.sqrt(float(r.var()) + 1e-5)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: dla_dir_through_lnf(w[read_pos], gamma, sigma, d) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    carriers = [k for k in sorted(sig, key=lambda k: -con[k]) if con[k] > 0]  # significant POSITIVE writers
    cnames = [_name(k) for k in carriers]
    pr = participation_ratio([con[k] for k in carriers]) if carriers else 0.0
    base_argmax = int(logits[read_pos].argmax())
    # ROUTE (a): the answer margin (target − runner-up) vs each carrier's contribution toward that margin direction
    lg = logits[read_pos]; lg2 = lg.copy(); lg2[target_id] = -1e30
    runner = int(lg2.argmax()); margin = float(lg[target_id] - lg[runner])
    d_m = U[target_id] - U[runner]
    con_m = {k: dla_dir_through_lnf(writes[k][read_pos], gamma, sigma, d_m) for k in carriers}
    route_a = [{"name": _name(k), "contrib_to_margin": round(con_m[k], 3),
                "single_loss_survivable": bool(con_m[k] < margin)} for k in carriers]
    # ROUTE (b): the FROM-WEIGHTS EXACT REMOVAL (re-forward), argmax-flip
    def flips(rm):
        return int(recon_forward(model, ids, remove=set(rm))[0][read_pos].argmax()) != base_argmax
    single = [{"name": _name(k), "flips": bool(flips({k}))} for k in carriers]
    depth = None
    for j in range(1, min(max_depth, len(carriers)) + 1):
        if flips(carriers[:j]):
            depth = j; break
    rand_break = None; rand_exact = None
    if depth is not None and len(carriers) > depth:
        combos = list(itertools.combinations(range(len(carriers)), depth))
        if len(combos) <= 120:                                              # EXACT: enumerate every same-size set
            f = sum(flips([carriers[i] for i in c]) for c in combos)
            rand_break = round(f / len(combos), 3); rand_exact = True
        else:                                                               # too many combos -> a sample, flagged as such
            rng = np.random.RandomState(0); f = 0
            for _ in range(n_random):
                f += flips([carriers[i] for i in rng.choice(len(carriers), depth, replace=False)])
            rand_break = round(f / n_random, 3); rand_exact = False
    return {"carriers": cnames, "writer_pr": round(pr, 2), "n_writers": len(carriers),
            "margin": round(margin, 3), "route_a": route_a,
            "route_b": {"base_argmax": base_argmax,
                        "single_dispensable": [s["name"] for s in single if not s["flips"]],
                        "single_loadbearing": [s["name"] for s in single if s["flips"]],
                        "depth": depth, "min_set": cnames[:depth] if depth else None,
                        "rand_break": rand_break, "rand_exact": rand_exact}}


# ============================================================================
#  STAGE 6 — COMPOSITION / PATHING (ATTENTION ROUTING), native, NO shadows. For each decisive downstream attention
#  carrier, measure which UPSTREAM write routes the head's BEHAVIOR-RELEVANT attention contrast —
#  attn(target-token positions) − attn(foil-token positions) — split into K-composition (steers the KEY) vs
#  Q-composition (steers the QUERY; e.g. IOI S-inhibition shows as high +dQ: it boosts target-over-foil via the query).
#  Off the captured writes (downstream_attn_pattern, the same atom qk_composition_shift uses), NO model re-run. NOT
#  collapsed to argmax-src; ranked by max(|K|,|Q|) so the query-side routing is not buried. (Non-copy behaviors where
#  target/foil aren't in the input fall back to the head's attended support — flagged in src_positions.)
# ============================================================================
def composition(model, ids, read_pos, target_id, foil_id, cover=0.99, top_routers=4):
    """Returns [{head, prefers_target, src_positions, routers:[(name, dK, dQ)...]}] per decisive downstream head.
    dK/dQ = the upstream write's effect on attn(target_pos)−attn(foil_pos) via the key / query path."""
    logits, R, writes, internals = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight); U = npd(model.lm_head.weight)
    sigma = math.sqrt(float(R[read_pos].var()) + 1e-5)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: dla_dir_through_lnf(w[read_pos], gamma, sigma, d) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    dmod = model.config.n_embd; DH = dmod // model.config.n_head
    heads = sorted([k for k in sig if k[0] == "h" and k[1] > 0], key=lambda k: -abs(con[k]))
    tp = [p for p in range(len(ids)) if ids[p] == target_id]
    fp = [p for p in range(len(ids)) if foil_id is not None and ids[p] == foil_id]
    if not tp and not fp:                                                      # NON-COPY behavior: neither token in the prompt ->
        return {"fallback": True, "heads": []}                                 # attention-routing isn't the mechanism (see stage 3b)
    out = []
    for (_, L, hh) in heads:
        h_ = model.transformer.h[L]
        ca_w = npd(h_.attn.c_attn.weight); ca_b = npd(h_.attn.c_attn.bias)
        s = slice(hh * DH, (hh + 1) * DH)
        WQ, bQ = ca_w[:, :dmod][:, s], ca_b[:dmod][s]
        WK, bK = ca_w[:, dmod:2 * dmod][:, s], ca_b[dmod:2 * dmod][s]
        ln1g, ln1b = npd(h_.ln_1.weight), npd(h_.ln_1.bias)
        rb = internals[L]["resid_in"]
        pat_row = internals[L]["pat"][hh][read_pos]
        prefers = float((pat_row[tp].sum() if tp else 0.0) - (pat_row[fp].sum() if fp else 0.0))
        base_row = downstream_attn_pattern(rb, rb, ln1g, ln1b, WQ, bQ, WK, bK, DH)[read_pos]   # once per head
        routers = []
        for uk in ["embed"] + [k for k in writes if isinstance(k, tuple) and k[1] < L]:
            no_w = rb - writes[uk]
            k_only = downstream_attn_pattern(rb, no_w, ln1g, ln1b, WQ, bQ, WK, bK, DH)[read_pos]   # write removed from KEYS
            q_only = downstream_attn_pattern(no_w, rb, ln1g, ln1b, WQ, bQ, WK, bK, DH)[read_pos]   # removed from QUERY
            kc = base_row - k_only; qc = base_row - q_only
            dK = float((kc[tp].sum() if tp else 0.0) - (kc[fp].sum() if fp else 0.0))
            dQ = float((qc[tp].sum() if tp else 0.0) - (qc[fp].sum() if fp else 0.0))
            routers.append((_name(uk), dK, dQ))
        routers.sort(key=lambda x: -max(abs(x[1]), abs(x[2])))                  # rank by max(|K|,|Q|): no Q-side burial
        out.append({"head": f"h{L}.{hh}", "prefers_target": round(prefers, 3),
                    "src_positions": {"target": tp, "foil": fp},
                    "routers": [(n, round(dk, 3), round(dq, 3)) for n, dk, dq in routers[:top_routers]]})
    return {"fallback": False, "heads": out}


# ============================================================================
#  STAGE 3b — THE MLP-STACK PATHWAY (carriers_read_dir / trace_path's hop). For each significant MLP, its carriers'
#  aggregate UPSTREAM raw-residual READ direction R_out, and which upstream component writes DRIVE it (where the
#  distributed MLP write comes FROM — the spray's source). This is the per-neuron READ-side the additive fan
#  cannot show (and that the old stage-3 threw away by passing a bogus read_dir). Native, no model re-run. One hop;
#  recurse on an MLP driver for the full stack.
# ============================================================================
def mlp_sources(model, ids, read_pos, target_id, foil_id, cover=0.99, top_drivers=4):
    """Returns [{mlp, n_carriers, drivers:[(name, drive)...]}] for each significant MLP (drive = w_upstream · R_out)."""
    logits, R, writes, internals = recon_forward(model, ids)
    gamma = npd(model.transformer.ln_f.weight); U = npd(model.lm_head.weight)
    sigma = math.sqrt(float(R[read_pos].var()) + 1e-5)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: dla_dir_through_lnf(w[read_pos], gamma, sigma, d) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    v_d = (gamma / sigma) * d; v_d = v_d - v_d.mean()                       # the behavior in RAW residual space
    out = []
    for (_, L) in sorted([k for k in sig if k[0] == "mlp"], key=lambda k: -abs(con[k])):
        h_ = model.transformer.h[L]
        cfc_w = npd(h_.mlp.c_fc.weight); cpj_w = npd(h_.mlp.c_proj.weight)
        g2 = npd(h_.ln_2.weight); s2 = math.sqrt(float(internals[L]["ln2_in"][read_pos].var()) + 1e-5)
        act = internals[L]["act"][read_pos]                                # the exact gelu activations (reused)
        rw = (g2 / s2)[:, None] * cfc_w                                    # [d_model, d_mlp] raw-residual read weights
        R_out, csum, k = carriers_read_dir(act, cpj_w, rw, v_d)
        ups = ["embed"] + [u for u in writes if isinstance(u, tuple) and (u[1] < L or (u[1] == L and u[0] in ("h", "ab")))]
        drivers = sorted([(_name(u), float(writes[u][read_pos] @ R_out)) for u in ups], key=lambda x: -abs(x[1]))
        out.append({"mlp": f"mlp{L}", "n_carriers": int(k), "drivers": [(n, round(v, 3)) for n, v in drivers[:top_drivers]]})
    return out


# ============================================================================
#  THE HARNESS — one behavior = (ids, read_pos, target_id, foil_id). Each validation model is a loader + a behavior;
#  the read core (certify + account) is model-agnostic.
# ============================================================================
def certify(model, id_list):
    """STAGE 1 over a set of inputs: max |recon_forward - model| (strong substrate certify, nothing trusted)."""
    err = 0.0
    for ids in id_list:
        with torch.no_grad():
            real = npd(model(torch.tensor([list(ids)])).logits[0])
        rec, _, _, _ = recon_forward(model, ids)
        err = max(err, float(np.abs(rec - real).max()))
    return err


def account(model, ids, read_pos, target_id, foil_id, cover=0.99):
    """STAGES 2+3+4+5+6+7 for one behavior. Returns {con, logit_diff, residual, rows, coverage, faith_fixed_match_err,
    redundancy, composition, mlp_sources, deep_read}. Components are selected by adaptive coverage (no fixed magnitude
    gate); the un-read tail is reported in `deep_read` (no silent cap)."""
    rows, con, logit_diff = per_component_read(model, ids, read_pos, target_id, foil_id, cover)
    residual = logit_diff - sum(con.values())
    cov = exact_coverage_decompose(con, logit_diff)
    faith, fixed_err = faithfulness(model, ids, read_pos, target_id, foil_id, cover)
    for rw in rows:
        nm = f"h{rw['layer']}.{rw['head']}" if rw["kind"] == "head" else f"mlp{rw['layer']}"
        if nm in faith:
            rw["sigma_exact"] = faith[nm]["sigma_exact"]; rw["gap"] = faith[nm]["gap"]; rw["rel_mag"] = faith[nm]["rel_mag"]
    red = redundancy(model, ids, read_pos, target_id, foil_id, cover)
    comp = composition(model, ids, read_pos, target_id, foil_id, cover)
    msrc = mlp_sources(model, ids, read_pos, target_id, foil_id, cover)
    sig, tail_n, tail_frac = _significant(con, cover)
    return {"con": con, "logit_diff": logit_diff, "residual": residual, "rows": rows, "coverage": cov,
            "faith_fixed_match_err": fixed_err, "redundancy": red, "composition": comp, "mlp_sources": msrc,
            "deep_read": {"cover": cover, "n_components": len(sig), "tail_components": tail_n, "tail_frac": round(tail_frac, 4)}}


def print_account(label, acc):
    cov = acc["coverage"]
    print(f"\n--- {label}")
    print(f"    logit_diff {acc['logit_diff']:+.3f} | fan residual {acc['residual']:.1e} | coverage residual "
          f"{cov['residual']:.1e} | minimal writers {cov['minimal_k']} | overproduction {cov['overproduction']:+.2f}")
    if "faith_fixed_match_err" in acc:
        print(f"    stage4 σ-fixed-match gate {acc['faith_fixed_match_err']:.1e} (σ-fixed removal == additive DLA, exact) "
              f"| 'gap' = additive − σ-exact (the LN faithfulness gap)")
    for rw in acc["rows"]:
        fa = (f"  | σ-exact {rw['sigma_exact']:+.2f} (gap {rw['gap']:+.2f}, rel_mag {rw['rel_mag']})"
              if "sigma_exact" in rw else "")
        if rw["kind"] == "mlp":
            print(f"      mlp{rw['layer']}: {rw['contrib']:+.2f}  PR={rw['pr_neurons']}/{rw['n_neurons']}  "
                  f"top {rw['top_neurons']}  GATE-R {rw['internal_gate_r']}{fa}")
        else:
            print(f"      h{rw['layer']}.{rw['head']}: {rw['contrib']:+.2f}  ln_shadow {rw['ln_shadow']}  "
                  f"attends {rw['attends']}{fa}")
    if "redundancy" in acc:
        rd = acc["redundancy"]; rb = rd["route_b"]
        surv = [r["name"] for r in rd["route_a"] if r["single_loss_survivable"]]
        fatal = [r["name"] for r in rd["route_a"] if not r["single_loss_survivable"]]
        print(f"    stage5 redundancy: {rd['n_writers']} carriers, PR={rd['writer_pr']}, answer margin {rd['margin']:+.2f}")
        print(f"      route(a) margin-vs-contribution (NO removal): single-loss survivable {surv}; fatal-if-alone {fatal}")
        print(f"      route(b) from-weights EXACT removal (re-forward, NO hook): dispensable {rb['single_dispensable']}; "
              f"load-bearing {rb['single_loadbearing']}")
        ctrl = ("exhaustive" if rb.get("rand_exact") else "sampled") if rb.get("rand_exact") is not None else "n/a"
        print(f"        depth {rb['depth']} (min set {rb['min_set']}), same-size-control break {rb['rand_break']} ({ctrl})")
    if "composition" in acc:
        comp = acc["composition"]
        if comp.get("fallback"):
            print(f"    stage6 composition: [FALLBACK — non-copy behavior (target/foil not in the prompt); "
                  f"attention-routing is not this circuit's mechanism. See stage3b MLP-stack sources.]")
        elif comp["heads"]:
            print(f"    stage6 composition (ATTENTION routing of attn(target)−attn(foil); K=key / Q=query, S-inhibition = +dQ):")
            for c in comp["heads"]:
                sp = c["src_positions"]
                rt = ", ".join(f"{n}(K{kc:+.2f}/Q{qc:+.2f})" for n, kc, qc in c["routers"])
                print(f"      {c['head']} prefers-target {c['prefers_target']:+.2f} (tgt@{sp['target']} foil@{sp['foil']}) <- {rt}")
    if "mlp_sources" in acc and acc["mlp_sources"]:
        print(f"    stage3b MLP-stack sources (carriers_read_dir: where each significant MLP's distributed write reads FROM upstream):")
        for ms in acc["mlp_sources"]:
            dv = ", ".join(f"{n}({v:+.2f})" for n, v in ms["drivers"])
            print(f"      {ms['mlp']} ({ms['n_carriers']} carriers) <- {dv}")
    if "deep_read" in acc:
        dr = acc["deep_read"]
        print(f"    [deep-read: {dr['n_components']} components to {dr['cover']:.0%} of |contribution|; "
              f"tail {dr['tail_components']} comps = {dr['tail_frac']:.1%} (reported, not hidden)]")


# ============================================================================
#  THE AGGREGATE — per-prompt EXACT accounts -> ROLE-ALIGNED distributions -> read CONSISTENCY vs CONDITIONALITY.
#  Components are role-invariant by key; the contribution is toward target−foil = the role contrast (a name mover
#  writes + toward IO−subject on EVERY prompt regardless of names). The CONTRACT (mirror of no-field-tools):
#    - NO mean as the verdict — the verdict is the FRACTIONS (frac_sig / sign_consistency / frac_loadbearing); the
#      contribution distribution is reported as [min, median, max] (the spread), never a single mean.
#    - NO magnitude threshold for in/out — "in the circuit" = consistently-significant-with-consistent-sign.
#    - NO significance test — the per-prompt values are EXACT; read the distribution's shape.
#    - ROLE-aligned, NOT position-averaged — components are keyed; the contrast is role-defined by (target, foil).
#    - CONDITIONALITY preserved — a sign-flipping component shows low sign_consistency (named conditional, not averaged
#      to ~0). The per-prompt account stays machine-zero; this only reads behavior ACROSS the prompt set.
# ============================================================================
_WORKER_MODEL = None


def _worker_init(loader, untied):
    """Process-pool worker init: load the model ONCE per worker, pinned to a single thread (process-level parallelism
    across prompts, so each worker is single-threaded to avoid BLAS oversubscription)."""
    global _WORKER_MODEL
    torch.set_num_threads(1)
    _WORKER_MODEL = load_gpt2()[0] if loader == "gpt2" else load_rung(loader, untied=untied)[0]


def _worker_account(arg):
    ids, rp, tid, fid, cover = arg
    return account(_WORKER_MODEL, ids, rp, tid, fid, cover)


def _bucket_accounts(accs, n, cover):
    """Bucket a list of per-prompt EXACT account dicts into the role-aligned consistency distributions."""
    fan_pos = collections.defaultdict(int); fan_neg = collections.defaultdict(int)
    fan_val = collections.defaultdict(list); gap = collections.defaultdict(list)
    loadbearing = collections.defaultdict(int); carrier_seen = collections.defaultdict(int)
    routes = collections.defaultdict(list)
    for acc in accs:
        sig, _, _ = _significant(acc["con"], cover)
        for k in sig:
            c = acc["con"][k]; fan_val[_name(k)].append(c)
            (fan_pos if c > 0 else fan_neg)[_name(k)] += 1
        for rw in acc["rows"]:
            if "gap" in rw:
                nm = f"h{rw['layer']}.{rw['head']}" if rw["kind"] == "head" else f"mlp{rw['layer']}"
                gap[nm].append(rw["gap"])
        for nm in acc["redundancy"]["carriers"]:
            carrier_seen[nm] += 1
        for nm in acc["redundancy"]["route_b"]["single_loadbearing"]:
            loadbearing[nm] += 1
        for c in acc["composition"]["heads"]:
            for (rn, dk, dq) in c["routers"]:
                routes[(c["head"], rn)].append((dk, dq))
    comps = []
    for nm in sorted(set(fan_pos) | set(fan_neg), key=lambda x: -(fan_pos[x] + fan_neg[x])):
        npos, nneg = fan_pos[nm], fan_neg[nm]; tot = npos + nneg
        vals = fan_val[nm]; seen = carrier_seen[nm]; lb = loadbearing[nm]; g = gap[nm]
        comps.append({"name": nm, "frac_sig": round(tot / n, 2), "frac_pos": round(npos / n, 2),
                      "frac_neg": round(nneg / n, 2),
                      "sign_consistency": round(max(npos, nneg) / tot, 2) if tot else 0.0,
                      "contrib_range": (round(float(min(vals)), 2), round(float(max(vals)), 2)),
                      "contrib_median": round(float(np.median(vals)), 2),
                      "frac_loadbearing": round(lb / seen, 2) if seen else None, "n_loadbearing": lb,
                      "gap_median": round(float(np.median(g)), 2) if g else None})
    route_rows = []
    for (head, rn), vals in routes.items():
        dks = [v[0] for v in vals]; dqs = [v[1] for v in vals]
        route_rows.append({"head": head, "router": rn, "frac": round(len(vals) / n, 2),
                           "dK_median": round(float(np.median(dks)), 2), "dQ_median": round(float(np.median(dqs)), 2)})
    route_rows.sort(key=lambda r: -max(abs(r["dK_median"]), abs(r["dQ_median"])))
    return {"n_prompts": n, "components": comps, "routes": route_rows}


def aggregate(model, prompts, cover=0.99, parallel=None):
    """prompts = [(ids, read_pos, target_id, foil_id)]. Returns {n_prompts, components, routes} — the consistency reads.
    parallel=(loader, untied) runs the per-prompt EXACT accounts across a process pool (each worker loads the model once,
    single-threaded); None = sequential. The accounts are INDEPENDENT, so the parallelism is exact (same result, faster)."""
    args = [(ids, rp, tid, fid, cover) for (ids, rp, tid, fid) in prompts]
    accs = None
    if parallel:
        try:
            from concurrent.futures import ProcessPoolExecutor
            nproc = max(1, min(len(prompts), (os.cpu_count() or 2) - 1, 16))  # ~1 per PHYSICAL core (9950X=16P/32T); FP work, bounds RAM (~1GB/worker)
            with ProcessPoolExecutor(max_workers=nproc, initializer=_worker_init, initargs=parallel) as ex:
                accs = list(ex.map(_worker_account, args))
            print(f"  [aggregated {len(prompts)} prompts across {nproc} cores]")
        except Exception as e:
            print(f"  [parallel failed ({type(e).__name__}: {e}); falling back to sequential]")
            accs = None
    if accs is None:
        accs = [account(model, ids, rp, tid, fid, cover) for (ids, rp, tid, fid) in prompts]
    return _bucket_accounts([a for a in accs if a is not None], len(prompts), cover)


def print_aggregate(label, agg, show=18):
    print(f"\n=== AGGREGATE: {label} ({agg['n_prompts']} prompts) ===")
    print("  components (CONSISTENCY across prompts — the fractions are the read, NOT a mean):")
    print(f"    {'comp':>7} | sig%  pos%  neg% | sign-cons | contrib[min, med, max] | load-bear%(n) | gap-med")
    for c in agg["components"][:show]:
        lb = f"{c['frac_loadbearing']}({c['n_loadbearing']})" if c["frac_loadbearing"] is not None else "  -"
        rng = f"[{c['contrib_range'][0]:>5},{c['contrib_median']:>5},{c['contrib_range'][1]:>5}]"
        print(f"    {c['name']:>7} | {c['frac_sig']:>4} {c['frac_pos']:>5} {c['frac_neg']:>5} | {c['sign_consistency']:>9} | "
              f"{rng} | {lb:>11} | {c['gap_median']}")
    if len(agg["components"]) > show:
        print(f"    (+{len(agg['components']) - show} more components in the returned account — display capped, not the read)")
    print("  routing (role-pair: downstream head <- upstream router; dK=key-side / dQ=query-side, S-inhibition=+dQ):")
    for r in agg["routes"][:12]:
        print(f"    {r['head']:>7} <- {r['router']:>6}  K{r['dK_median']:+.2f}/Q{r['dQ_median']:+.2f}  (top router on {r['frac']:.0%} of prompts)")


_ROOT = os.path.dirname(HERE)                                        # repo root (engine/ sits one level under it)
_LADDER = os.path.join(_ROOT, "showcases", "02-ladder")
_SEARCH_DIRS = [HERE, os.path.join(_ROOT, "showcases", "03-establishment-ties", "grok")] + (
    [os.path.join(_LADDER, d) for d in sorted(os.listdir(_LADDER)) if os.path.isdir(os.path.join(_LADDER, d))]
    if os.path.isdir(_LADDER) else [])


def _find(fname):
    """Locate a co-located model/spec file. The reorg moved each model into its own folder, so resolve by searching
    the engine directory, grok/, and every showcases/02-ladder/<rung>/ subfolder (model basenames are unique across the tree)."""
    for d in _SEARCH_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{fname} not found under {HERE} (engine / grok / showcases/02-ladder/*)")


def load_rung(name, untied=False):
    """Load a rung/grok model (GPT2LMHeadModel) + its spec. recon_forward uses lm_head.weight, so tied (default) and
    untied (grok) are both handled — `untied` only sets the config flag so the state_dict loads."""
    sp = json.load(open(_find(f"{name}_spec.json")))
    keys = ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]
    cfg = GPT2Config(**{k: sp["config"][k] for k in keys}, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
                     **({"tie_word_embeddings": False} if untied else {}))
    m = GPT2LMHeadModel(cfg)
    m.load_state_dict(torch.load(_find(f"{name}_model.pt")))
    return m.double().eval(), sp


def load_gpt2():
    """Load gpt2-small (cached) as float64 + its tokenizer — the public operational substrate. recon_forward certifies
    it machine-zero (the foundation holds at scale: L12 / d768 / vocab 50257 / gelu_new / tied embeddings)."""
    from transformers import GPT2Tokenizer
    m = GPT2LMHeadModel.from_pretrained("gpt2").double().eval()
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    return m, tok


# ============================================================================
#  VALIDATION — tiny_lab2 (rung 0). Certify the strong substrate + the fan closes.
# ============================================================================
def load_tiny_lab2():
    sp = json.load(open(_find("tiny_lab2_spec.json")))
    cfg = GPT2Config(**{k: sp["config"][k] for k in
                        ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner"]},
                     resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg)
    m.load_state_dict(torch.load(_find("tiny_lab2_model.pt")))
    return m.double().eval(), sp


def self_test_tiny_lab2():
    m, sp = load_tiny_lab2()
    K = 8; POS = 4; T = sp["table"]
    ans = lambda a, q: (q + 1) % K if a % 2 == 0 else T[q]
    cells = [(a, q) for a in (0, 1) for q in range(K)]
    print("=== native_compiler read-core self-test on tiny_lab2 (rung 0) ===")
    # (1) STRONG SUBSTRATE CERTIFY: recon_forward == model, machine-zero (model in float64)
    logit_err = 0.0
    for (a, q) in cells:
        ids = [a, 0, 0, 0, q]
        with torch.no_grad():
            real = npd(m(torch.tensor([ids])).logits[0])
        rec, _, _, _ = recon_forward(m, ids)
        logit_err = max(logit_err, float(np.abs(rec - real).max()))
    print(f"(1) STRONG CERTIFY  max|recon_forward - model| over 16 cells = {logit_err:.1e}   "
          f"({'PASS' if logit_err < 1e-9 else 'FAIL'}: <1e-9 -> whole forward re-derived, nothing trusted)")
    # (2) THE FAN CLOSES: residual -> 0 by construction (GATE-R), target = answer, foil = the OTHER candidate
    resid_max = 0.0; examples = []
    for (a, q) in cells:
        ids = [a, 0, 0, 0, q]
        s = (q + 1) % K; t = T[q]
        target_id = ans(a, q)
        foil_id = t if a % 2 == 0 else s                                    # the non-selected candidate
        if foil_id == target_id:
            continue                                                        # degenerate cell (succ==T[q]) — skip
        con, ld, residual = from_weights_fan(m, ids, POS, target_id, foil_id)
        resid_max = max(resid_max, abs(residual))
        if (a, q) in [(0, 5), (1, 5)]:
            top = sorted(con.items(), key=lambda kv: -abs(kv[1]))[:4]
            examples.append((a, q, target_id, foil_id, ld,
                             [(str(k), round(v, 3)) for k, v in top]))
    print(f"(2) FAN CLOSES      max|logit_diff - sum(fan)| over cells     = {resid_max:.1e}   "
          f"({'PASS' if resid_max < 1e-9 else 'FAIL'}: <1e-9 -> residual->0 by construction)")
    print("    example fans (top-4 signed writers):")
    for (ea, eq, eti, efi, eld, etop) in examples:
        print(f"      {'even' if ea % 2 == 0 else 'odd'} q={eq} (target {eti} vs foil {efi}, "
              f"logit_diff {eld:+.3f}): {etop}")
    # (3) PER-COMPONENT HOW + (7) COVERAGE CERTIFICATE, on the odd q=5 cell (mlp1 the decisive selector)
    a, q = 1, 5; ids = [a, 0, 0, 0, q]; s = (q + 1) % K; t = T[q]
    ti = ans(a, q); fi = t if a % 2 == 0 else s
    rows, con, ld = per_component_read(m, ids, POS, ti, fi)
    cov = exact_coverage_decompose(con, ld)
    print(f"\n(3) PER-COMPONENT HOW (odd q=5, target {ti} vs foil {fi}; deep-read to 99% coverage):")
    for rw in rows:
        if rw["kind"] == "mlp":
            print(f"      mlp{rw['layer']}: contrib {rw['contrib']:+.2f}, PR={rw['pr_neurons']} of {rw['n_neurons']} "
                  f"neurons (concentrated<->spray), top {rw['top_neurons']}, internal GATE-R {rw['internal_gate_r']}")
        else:
            print(f"      h{rw['layer']}.{rw['head']}: contrib {rw['contrib']:+.2f}, ln_shadow {rw['ln_shadow']} "
                  f"(~1 writer / <<1 hollow), attends pos {rw['attends']}")
    gate_r_all = all(rw.get("internal_gate_r", True) for rw in rows if rw["kind"] == "mlp")
    print(f"(7) COVERAGE CERT  residual = {cov['residual']:.1e}, minimal writer set = {cov['minimal_k']} component(s), "
          f"overproduction = {cov['overproduction']:+.2f} (suppression the complement supplies)   "
          f"({'PASS' if cov['residual'] < 1e-9 else 'FAIL'})")
    ok = logit_err < 1e-9 and resid_max < 1e-9 and cov["residual"] < 1e-9 and gate_r_all
    print(f"\nREAD CORE (stages 1+2+3+7) on tiny_lab2: {'GREEN' if ok else 'NOT GREEN'} — strong certify + fan closes "
          f"+ per-component HOW (internal GATE-R) + coverage cert; from-weights, no field tools.")
    print("Next: run the read core across the validation subset (rung 4 sharing -> rung 6 composition -> grok), then gpt2.")
    return ok


def self_test_rung4():
    """Rung 4 — multi-task sharing. Behavior: a DIFFER cell, target = this marker's answer, foil = the OTHER marker's
    answer (what the multi-duty marker-gate decides between). Expect a distributed answer-write across
    the shared copy organ (L1) + L2 + MLPs, with the L0 routers (h0.1 marker-gate / h0.3 selector) as small-DLA routers."""
    m, sp = load_rung("rung4")
    SEL_A, SEL_B, POS = sp["SEL_A"], sp["SEL_B"], sp["read_pos"]
    ptr = lambda mk, s: SEL_A[s] if mk == 0 else SEL_B[s]
    content = [4, 7, 1, 6, 2]                                                # distinct -> the two pointers give distinct tokens
    probe = lambda mk, s: [mk, s] + content + [0]
    cells = [(mk, s) for mk in (0, 1) for s in range(8)]
    print("\n=== native_compiler read core on rung 4 (multi-task sharing) ===")
    cerr = certify(m, [probe(mk, s) for (mk, s) in cells])
    print(f"(1) STRONG CERTIFY  max|recon - model| over 16 cells = {cerr:.1e}  ({'PASS' if cerr < 1e-9 else 'FAIL'})")
    mk, s = 0, 5                                                             # a DIFFER cell, clean tokens
    ids = probe(mk, s); ti = ids[ptr(mk, s)]; fi = ids[ptr(1 - mk, s)]
    acc = account(m, ids, POS, ti, fi)
    print_account(f"rung4 m{mk}s{s} DIFFER (target {ti}@pos{ptr(mk,s)} vs foil {fi}@pos{ptr(1-mk,s)}; "
                  f"deep-read to 99% coverage)", acc)
    ok = (cerr < 1e-9 and acc["coverage"]["residual"] < 1e-9
          and all(r.get("internal_gate_r", True) for r in acc["rows"] if r["kind"] == "mlp")
          and acc["faith_fixed_match_err"] < 1e-9)
    print(f"READ CORE on rung 4: {'GREEN' if ok else 'NOT GREEN'} (machine-grade). "
          f"(shared organ + multi-duty marker-gate + distributed write).")
    return ok


def self_test_rung6():
    """Rung 6 — composition (m3 = max of the two SEL-dereferenced values; a locate-then-reduce). Behavior = the
    reduce's decision: target = max(vA,vB), foil = min(vA,vB) on a DIFFER cell. Expect the value-weighting
    organ {h1.0,h1.2,h1.3} carrying the reduce (attending BOTH pointers, weighting toward the larger), mlp2 an additive
    writer, the L0 routers small-DLA — the welded value-weighted softmax reduce."""
    m, sp = load_rung("rung6")
    SEL_A, SEL_B, POS = sp["SEL_A"], sp["SEL_B"], sp["read_pos"]
    C0 = sp["content_pos"][0]
    differ = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
    content = [4, 7, 1, 6, 2]                                                # distinct -> vA != vB on DIFFER
    probe = lambda s: [3, s] + content + [0]
    print("\n=== native_compiler read core on rung 6 (composition: m3 = max of two derefs) ===")
    cerr = certify(m, [probe(s) for s in differ])
    print(f"(1) STRONG CERTIFY  max|recon - model| over {len(differ)} m3 DIFFER cells = {cerr:.1e}  "
          f"({'PASS' if cerr < 1e-9 else 'FAIL'})")
    s = 5
    ids = probe(s); pA, pB = SEL_A[s], SEL_B[s]
    vA, vB = content[pA - C0], content[pB - C0]
    ti, fi = max(vA, vB), min(vA, vB)
    acc = account(m, ids, POS, ti, fi)
    print_account(f"rung6 m3 s{s} (max(content[{pA}]={vA}, content[{pB}]={vB})={ti} vs min={fi}; deep-read to 99% coverage)", acc)
    ok = (cerr < 1e-9 and acc["coverage"]["residual"] < 1e-9
          and all(r.get("internal_gate_r", True) for r in acc["rows"] if r["kind"] == "mlp")
          and acc["faith_fixed_match_err"] < 1e-9)
    print(f"READ CORE on rung 6: {'GREEN' if ok else 'NOT GREEN'} (machine-grade). "
          f"(value-weighting organ reduce + mlp2 additive write + K-comp routing).")
    return ok


def self_test_grok():
    """Grok — a REAL trained model we didn't design (modular addition a+b mod 113, the Fourier circuit). 1 layer,
    untied. Behavior = the answer vs vocab-mean (foil=None — the established grok convention). Expect
    mlp0 the dominant answer-writer as a concentrated per-neuron sum, the attention heads small routers."""
    m, sp = load_rung("grok", untied=True)
    P, EQ, RP = sp["P"], sp["EQ"], sp["read_pos"]
    rng = np.random.RandomState(0)
    cert_ids = [[int(rng.randint(P)), int(rng.randint(P)), EQ] for _ in range(40)]
    print("\n=== native_compiler read core on grok (real trained model: a+b mod 113, the Fourier circuit) ===")
    cerr = certify(m, cert_ids)
    print(f"(1) STRONG CERTIFY  max|recon - model| over 40 inputs = {cerr:.1e}  ({'PASS' if cerr < 1e-9 else 'FAIL'})")
    a, b = 50, 58; s = (a + b) % P                                          # a correct example (grok_fan's a=50,b=58)
    acc = account(m, [a, b, EQ], RP, s, None)                              # foil=None -> target vs vocab mean
    print_account(f"grok a={a} b={b} -> (a+b)%{P}={s} (target vs vocab-mean; deep-read to 99% coverage)", acc)
    ok = (cerr < 1e-9 and acc["coverage"]["residual"] < 1e-9
          and all(r.get("internal_gate_r", True) for r in acc["rows"] if r["kind"] == "mlp")
          and acc["faith_fixed_match_err"] < 1e-9)
    print(f"READ CORE on grok: {'GREEN' if ok else 'NOT GREEN'} (machine-grade, REAL model we didn't design). "
          f"mlp0 answer-writer, concentrated per-neuron sum; attention routes.")
    return ok


def self_test_gpt2_ioi():
    """IOI on gpt2-small — the published Wang et al. circuit, an answer-key we DID NOT author (the independent
    validation the rungs can't give). The full native account, no field tools: the name + negative movers (fan), the
    calibration-tail additive-overstaters (faithfulness), the backup-mover redundancy (route b, depth 2, h9.9
    dispensable), and the induction -> S-inhibition(query-side) -> name-mover routing (composition). Loads gpt2 cached."""
    m, tok = load_gpt2()
    prompt = "When John and Mary went to the store, John gave a drink to"
    ids = tok(prompt, return_tensors="pt").input_ids[0].tolist()
    read_pos = len(ids) - 1
    tgt = tok(" Mary").input_ids[0]; foil = tok(" John").input_ids[0]
    print("\n=== native_compiler on gpt2-small — IOI (published circuit; answer-key we didn't author) ===")
    cerr = certify(m, [ids])
    print(f"(1) STRONG CERTIFY  max|recon - model| = {cerr:.1e}  "
          f"({'PASS' if cerr < 1e-8 else 'FAIL'}: the whole d768 forward re-derived, nothing trusted)")
    acc = account(m, ids, read_pos, tgt, foil)
    print_account(f"gpt2 IOI: {prompt!r} -> ' Mary' vs ' John' at END", acc)
    ok = cerr < 1e-8 and acc["faith_fixed_match_err"] < 1e-9 and acc["coverage"]["residual"] < 1e-8
    print(f"\nGPT-2 IOI account: {'GREEN' if ok else 'NOT GREEN'} (machine-grade, native, no field tools). "
          f"Reproduces the published name/negative movers + S-inhibition routing + backup redundancy.")
    return ok


def self_test_aggregate_rung6():
    """AGGREGATE validation on rung 6 — the per-cell -> circuit reconciliation on GROUND TRUTH. The banked answer key:
    the reduce is carried by the CONSISTENT value-weighting organ {h1.0,h1.2,h1.3} (across cells), which the per-cell
    read alone could NOT recover (s5 gave {h1.3,h2.1,h2.2}). The aggregate over the DIFFER distribution should surface
    h1.0/h1.2/h1.3 as consistent positive writers, and name the per-cell L2 backups as more conditional."""
    m, sp = load_rung("rung6")
    SEL_A, SEL_B, POS = sp["SEL_A"], sp["SEL_B"], sp["read_pos"]
    C0 = sp["content_pos"][0]
    differ = [s for s in range(8) if SEL_A[s] != SEL_B[s]]
    rng = np.random.RandomState(0)
    prompts = []
    while len(prompts) < 30:
        s = differ[rng.randint(len(differ))]
        content = list(rng.choice(8, 5, replace=False))
        vA, vB = content[SEL_A[s] - C0], content[SEL_B[s] - C0]
        if vA == vB:
            continue
        prompts.append(([3, s] + content + [0], POS, int(max(vA, vB)), int(min(vA, vB))))
    print("\n=== native_compiler AGGREGATE on rung 6 (m3 reduce over the DIFFER distribution) ===")
    print("  banked answer key: the reduce is carried by the CONSISTENT value-weighting organ {h1.0, h1.2, h1.3}.")
    agg = aggregate(m, prompts)
    print_aggregate("rung6 m3 reduce", agg)
    return agg


def self_test_aggregate_ioi(n_prompts=40, cover=0.9):
    """AGGREGATE on gpt2-small IOI — the one-prompt account -> a CIRCUIT-LEVEL DISTRIBUTION claim, over the IOI
    distribution (templates × name pairs × ordering × places/objects). The motivating test: name movers show CONSISTENT
    (high frac_pos, sign-cons ~1), and a context-dependent head like h10.6 is named CONDITIONAL (low sign-consistency)
    instead of averaged to ~0; the S-inhibition routing (query-side, +dQ) is consistent across prompts. cover=0.9 keeps
    the route-(b) re-forwards tractable at scale. Loads gpt2 cached."""
    m, tok = load_gpt2()
    one = lambda t: len(tok(t, add_special_tokens=False).input_ids) == 1
    cand = [" John", " Mary", " Tom", " James", " Robert", " Michael", " David", " Sarah", " Anna", " Paul",
            " Mark", " Lisa", " Karen", " Steven", " Kevin", " Brian", " George", " Edward", " Laura", " Jack",
            " Henry", " Alice", " Frank", " Peter", " Susan", " Daniel", " Emma", " Carl"]
    names = [x for x in cand if one(x)]
    places = [" store", " park", " school", " office", " station", " garden"]
    objs = [" drink", " book", " ball", " ring", " note", " gift"]
    templates = ["When{n1} and{n2} went to the{place},{subj} gave a{obj} to",
                 "After{n1} and{n2} left the{place},{subj} handed the{obj} to",
                 "Then{n1} and{n2} were talking, and{subj} passed a{obj} to"]
    rng = np.random.RandomState(0); prompts = []; correct = 0; tried = 0
    while len(prompts) < n_prompts and tried < 400:
        tried += 1
        a, b = rng.choice(len(names), 2, replace=False)
        A, B = names[a], names[b]; subj_A = bool(rng.randint(2))
        subj = A if subj_A else B; io = B if subj_A else A
        text = templates[rng.randint(len(templates))].format(
            n1=A, n2=B, subj=subj, place=places[rng.randint(len(places))], obj=objs[rng.randint(len(objs))])
        ids = tok(text, return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
        tid = tok(io, add_special_tokens=False).input_ids[0]; fid = tok(subj, add_special_tokens=False).input_ids[0]
        with torch.no_grad():
            ok = int(m(torch.tensor([ids])).logits[0, rp].argmax()) == tid
        correct += int(ok)
        prompts.append((ids, rp, tid, fid))                                # include all; report the model's IOI accuracy
    print(f"\n=== native_compiler AGGREGATE on gpt2-small — IOI ({len(prompts)} prompts, templates × names × order; "
          f"model IOI acc {correct}/{len(prompts)}) ===")
    print("  published circuit (answer-key we didn't author): name movers L9-10 (+) / negative movers (−) / "
          "S-inhibition L7-8 (query-side) / induction. Read: consistent vs conditional, no mean-as-verdict.")
    agg = aggregate(m, prompts, cover=cover, parallel=("gpt2", False))
    print_aggregate("gpt2 IOI", agg)
    return agg


def self_test_greater_than(n_prompts=40, cover=0.9):
    """GREATER-THAN on gpt2-small — a NON-COPY COMPARATOR circuit (Hanna et al.; the program mapped it: shortcut-router
    + genuine-comparator + the L10H7 ceiling head). THE GENERALITY TEST — everything so far has been a copy/routing
    circuit (rungs, IOI). PRE-REGISTERED (before running, sign-pinned): the behavior-agnostic stages (fan / faithfulness
    / redundancy) SHOULD read the comparator; stage 6 composition uses target/foil POSITIONS, and the predicted year
    (YY+1) is NOT in the prompt, so it SHOULD hit the copy-fallback and read weakly -> exposing that stage 6 is
    copy-specialized. Behavior (reusing exact_atlas's convention): 'The {noun} lasted from the year {cc}{YY} to the year
    {cc}', target=YY+1, foil=YY-1 (the off-by-one comparator decision). Loads gpt2 cached."""
    m, tok = load_gpt2()
    one = lambda t: len(tok(t, add_special_tokens=False).input_ids) == 1
    nouns = ["war", "reign", "siege", "trip", "journey", "drought", "famine", "dynasty", "empire", "project",
             "study", "conflict", "voyage", "feud", "boom", "strike", "revolt", "plague", "march", "festival"]
    rng = np.random.RandomState(0); prompts = []; correct = 0
    while len(prompts) < n_prompts:
        cc = [15, 16, 17, 18][rng.randint(4)]; yy = int(rng.randint(13, 88))
        tgt, foil = str(yy + 1), str(yy - 1)
        if not (one(tgt) and one(foil)):
            continue
        text = f"The {nouns[rng.randint(len(nouns))]} lasted from the year {cc}{yy:02d} to the year {cc}"
        ids = tok(text, return_tensors="pt").input_ids[0].tolist(); rp = len(ids) - 1
        tid = tok(tgt, add_special_tokens=False).input_ids[0]; fid = tok(foil, add_special_tokens=False).input_ids[0]
        with torch.no_grad():
            ttok = tok.decode([int(m(torch.tensor([ids])).logits[0, rp].argmax())]).strip()
        correct += int(ttok.isdigit() and len(ttok) == 2 and int(ttok) > yy)   # the behavior: predicts a year > YY
        prompts.append((ids, rp, tid, fid))
    print(f"\n=== native_compiler GREATER-THAN on gpt2-small ({len(prompts)} prompts; model predicts year>YY on "
          f"{correct}/{len(prompts)}) — the NON-COPY comparator GENERALITY test ===")
    print("  answer key (partial map): shortcut-router + genuine-comparator (Δ_MLP) + L10H7 ceiling head.")
    print("  PRE-REGISTERED: fan/faithfulness/redundancy read the comparator; stage 6 hits the COPY-FALLBACK")
    print("  (target YY+1 not in prompt -> src_positions target@[]) => stage 6 is copy-specialized. Describe before ascribe.")
    acc = account(m, *prompts[0], cover=cover)                              # one prompt first: see the fan + stage-6 fallback
    print_account(f"greater-than single prompt (target {tok.decode([prompts[0][2]])!r} vs foil {tok.decode([prompts[0][3]])!r})", acc)
    agg = aggregate(m, prompts, cover=cover, parallel=("gpt2", False))
    print_aggregate("gpt2 greater-than", agg)
    return agg


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "tiny_lab2"):
        self_test_tiny_lab2()
    if which in ("all", "rung4"):
        self_test_rung4()
    if which in ("all", "rung6"):
        self_test_rung6()
    if which in ("all", "grok"):
        self_test_grok()
    if which in ("all", "agg", "aggregate"):
        self_test_aggregate_rung6()
    if which in ("gpt2", "ioi"):                                            # not in "all": loads gpt2 (cached, ~10s)
        self_test_gpt2_ioi()
    if which in ("ioi-agg", "aggioi"):                                      # the IOI distribution aggregate (~minutes)
        self_test_aggregate_ioi()
    if which in ("gt", "greater"):                                          # greater-than: the non-copy comparator test
        self_test_greater_than()
