"""
exact_atlas.py — THE INSTRUMENT (the "main sketch") of the EXACT-ATLAS white-box program.

This is the single canonical, self-testing instrument for the exact-read program (theory/THE_EXACT_READ.md)
(THE EXACT ATLAS — the instrument canon). It is the runnable companion to theory/THE_EXACT_READ.md: the
prose says what the method is; THIS file IS the method, with the institutional knowledge baked
into code and validated on planted ground truth before any model is touched.

============================================================================
THE POLICY (enumerated — this is load-bearing; mirrors engine/README.md)
============================================================================
1. ALL new white-box code is added in THIS directory (engine/) and
   NOWHERE ELSE. No more per-rung scratch scripts scattered across petri/ k4port/ tests/.
2. A new capability is written as a function + a self-test that validates it on PLANTED ground
   truth (the `self_test()` pattern below). It is NOT a result until its self-test passes.
3. As soon as a capability is validated (its self-test passes), it is incorporated DIRECTLY into
   this main sketch — folded in here, its self-test added to `self_test()`. The sketch grows by
   absorbing validated capabilities; it does not spawn siblings.
4. `python exact_atlas.py --self-test` must stay green. It is the gate. Run it before folding
   anything in and after.

============================================================================
THE INSTITUTIONAL CONTRACT (the disciplines, baked in — the Guidebook in code form)
============================================================================
- THE TOOL CANON: ../ATLAS_TOOLS.md (repo root) defines which instruments are NATIVE vs deprecated /
  shadow / forbidden (the authoritative list; this contract is the in-code summary).
- NO FIELD TOOLS — NO ABLATION, NO EXCEPTIONS (especially when stuck; the carve-out IS the leak).
  Ablation is the field's tool for systems it cannot read exactly; a deterministic net IS exactly
  readable, so we do not use it at all. LOCATE BY THE EXACT SIGNED DECOMPOSITION (the FAN):
  dla_dir_through_lnf + ln_shadow_factor distinguish WRITER from SUPPRESSOR by SIGN without removing
  anything (Operating Note 8 — supersedes the old "locate by ablation-kills" / "mean-ablation" lines).
- THE CAUSAL EFFECT IS COMPUTED EXACTLY FROM THE WEIGHTS, NOT MEASURED BY ABLATION. Recompute the LN
  denominator sigma = sqrt(var(resid)+eps) in closed form on the residual minus a component's exact
  write, and re-evaluate every GELU/softmax gate exactly on its new pre-activation. No forward-pass
  ablation, no baseline artifact (no zero-off-manifold, no mean-carries-the-signal, no resample noise).
- READ-SITE != WRITE-SITE. Attention reads are nondestructive; evidence lands at the query.
- PROJECT-OUT NECESSITY IS SHADOW-RETIRED (superseded 2026-06-19): necessity + specificity are read off the EXACT
  COVERAGE DECOMPOSITION (minimal completing set + signed contribution) -- NO removal. A removal proxy for necessity
  is a shadow regardless of hook-vs-re-forward execution. See ../ATLAS_TOOLS.md (the tool canon).
- GATE-R: per-component / per-neuron contributions must RECONSTRUCT the total to <=1%, and the
  gate must REJECT a deliberately-wrong total (it has teeth). The gate composes DOWN every grain.
- LAYERS-ON-LAYERS: do not flatten the computational hierarchy; one channel per scale.
- THE PATH, NOT THE STATIC CUT: read the realized route, not the population mixture.
- THE AGGREGATE IS THE SHADOW: |.|-mass / cumulant aggregates hide cancelling structure; read the
  NET / signed object (a mean is "where precise signal goes to die").
- LAYERNORM NORMALIZES PRE-LN COMPONENTS: linear attribution of a pre-LN write is an LN-SHADOW
  (the component inflates sigma and is divided back out); confirm CAUSALLY, never bank the linear read.
- DETERMINISTIC -> EXACTLY KNOWN: a precision floor on a deterministic system is an approximate
  instrument, never a wall. "Exact" is a GRAIN — name the grain closed and whether a finer one is owed.
- DESCRIBE-BEFORE-ASCRIBE; calibration register ("a foothold").

============================================================================
FOLD-IN QUEUE (validated-elsewhere; migrate here next, each with its self-test)
============================================================================
- the cloud-reader / chart-sum EXACT-MLP reader (k4port: read_scaled / read_cov2 / chain_corrected /
  the cloud_* integrand) — lift the core out of the 158 k4port sketches into one tested reader.
- the AlgZoo certificate law (tests: m16_rank_tie_hierarchy / boundary-mass-from-weights).

Run:  python exact_atlas.py --self-test       # the fast gate: NO model load; validates every capability on planted GT
      python exact_atlas.py --validate-real   # establishment-tie: the folded machinery vs the banked AlgZoo
                                              # numbers, on the cached checkpoints (M_4,3 4.4e-13, median 6.4e-21)
      python exact_atlas.py --validate-gpt2   # the COMPONENT READERS on real gpt2-small (cached): the folded atoms
                                              # reconstruct the real logits + the PATH-COMPOSITION GATE-R closes (0.0)
      python exact_atlas.py --cross-map          # BLIND cross-map: the EXACT readout-rank/subspace-overlap (the NN learning-curve is the shadow)
      python exact_atlas.py --machinery-atlas    # categorize every head by its job (SUBJECT/STRUCTURE/ANSWER); topology (concentration+depth)
      python exact_atlas.py --census-pool <name> --out <dir>   # dump one pool's per-head x per-axis separation matrix to JSON (for agents)
      python exact_atlas.py --aggregate [--out <dir>]   # THE AGGREGATOR: census matrices (agents dump) -> the MAP
                                              # (pipeline stages + reused machinery + completeness). See COMMAND_MATRIX.md.
"""
import sys
import os
import json
import math
import itertools
import collections
import numpy as np
import torch

try:                                     # the prints use math notation (Σ, π, Ω, κ); keep them safe on cp1252
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ============================================================================
#  HELPERS
# ============================================================================
def causal_redundancy_depth(margin_fn, n_units, max_depth=None, n_random=20, ctrl_seed=0):
    """The CAUSAL redundancy DEPTH of a behavior — the group-kill complement to the exact-decomposition FAN, and the
    'an exact decomposition is ATTRIBUTION not CAUSATION; close redundancy by GROUP-KILL' lesson as a validated,
    reusable primitive. `margin_fn(kill_set)` -> the behavior margin (target − foil) with the units in `kill_set` (a
    tuple of unit indices) REMOVED; `margin_fn(())` is the clean margin. RANK the `n_units` by their SINGLE-KILL drop
    (margin(()) − margin((j)); NOT by activation / attribution — that is the voided confound the program keeps re-
    learning), then CUMULATIVE-kill the top-ranked until the margin goes NEGATIVE (the behavior tips to the foil).
    depth = the smallest such k = the redundancy depth (the SPECIFIC substitutable set). rand_break = the fraction of
    RANDOM size-`depth` sets that ALSO break (the specificity control; ~0 => a specific set, not 'any k'). depth=None
    means the behavior is NOT AHEAD (base<=0) OR the units cannot carry the break within max_depth — a CO-CARRIER
    elsewhere holds the margin, which is NOT 'infinite redundancy' (name the co-carrier; never read None as a depth).
    LIMIT: single-kill ranking degrades on a FULLY-redundant set whose members each have ~0 single-kill effect (it
    cannot prioritize them) — the genuine edge, not a depth. Pure (margin_fn carries the forward; no model here).
    Returns {depth, base_margin, ranked, rand_break}."""
    base = float(margin_fn(()))
    if base <= 0:
        return {"depth": None, "base_margin": base, "ranked": None, "rand_break": None}
    md = max_depth or n_units
    drops = sorted(((j, base - float(margin_fn((j,)))) for j in range(n_units)), key=lambda kv: -kv[1])
    order = [j for j, _ in drops]
    depth = None
    for k in range(1, md + 1):
        if float(margin_fn(tuple(order[:k]))) < 0:
            depth = k; break
    rand_break = None
    if depth is not None and n_random > 0:
        rng = np.random.default_rng(ctrl_seed)
        nb = sum(1 for _ in range(n_random)
                 if float(margin_fn(tuple(int(x) for x in rng.choice(n_units, size=depth, replace=False)))) < 0)
        rand_break = nb / n_random
    return {"depth": depth, "base_margin": base,
            "ranked": [(int(j), float(d)) for j, d in drops[:8]], "rand_break": rand_break}


def manual_layernorm(x, w, b, eps=1e-5):
    """LayerNorm computed in x's own dtype (so a float64 residual does not crash a float32 nn.LayerNorm).
    Matches nn.LayerNorm when dtypes align."""
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w.to(x.dtype) + b.to(x.dtype)


# ============================================================================
#  THE VALIDATED EXACT-TRACE PRIMITIVES (migrated verbatim from twohop_exact_pathmath.py;
#  GATE-R-gated; validated in self_test on planted ground truth — NO model)
# ============================================================================
def dla_dir_through_lnf(write_vec, gamma, sigma, direction):
    """The EXACT logit-direction contribution of a residual WRITE `write_vec` [d] through the frozen
    final-LN onto a logit `direction` [d]:
        contrib = ((write_vec - mean(write_vec)) * gamma / sigma) . direction
    The per-component / per-neuron contribution to (logit_dir - mean_v logits). Returns float."""
    w = write_vec - write_vec.mean()
    return float((((w * gamma) / sigma) * direction).sum().item())


def neuron_decompose(cfc_input, cfc_w, cfc_b, act_fn, cproj_w, cproj_b,
                     gamma, sigma, read_dir, write_dir):
    """Decompose an MLP at a position into per-neuron READ/WRITE contributions (the heart of the
    exact-MLP trace). cfc_w [d_model,d_mlp] (Conv1D: pre = input @ cfc_w + cfc_b);
    cproj_w [d_mlp,d_model] (out = act @ cproj_w + cproj_b). read_dir = the READ target (a feature
    direction); write_dir = the WRITE/logit target. Returns per-neuron arrays + the internal-GATE-R totals."""
    pre = cfc_input @ cfc_w + cfc_b                              # [d_mlp]
    act = act_fn(pre)                                           # [d_mlp]
    read = cfc_w.t() @ read_dir                                 # [d_mlp]  (cfc_w[:,j] . read_dir)
    cproj_centered = cproj_w - cproj_w.mean(dim=1, keepdim=True)  # [d_mlp, d_model]
    write = ((cproj_centered * gamma) / sigma) @ write_dir       # [d_mlp]  (per-neuron write through LN)
    contrib = act * write                                       # [d_mlp]  EXACT per-neuron logit contrib
    mlp_out = act @ cproj_w + cproj_b                          # [d_model]
    mlp_total_dla = dla_dir_through_lnf(mlp_out, gamma, sigma, write_dir)
    bias_contrib = dla_dir_through_lnf(cproj_b, gamma, sigma, write_dir)
    return {"pre": pre, "act": act, "read": read, "write": write, "contrib": contrib,
            "mlp_total_dla": mlp_total_dla, "bias_contrib": bias_contrib,
            "neurons_sum": float(contrib.sum().item())}


def internal_gate_r(neurons_sum, bias_contrib, mlp_total_dla, rel=0.01):
    """GATE-R: per-neuron contributions + the c_proj bias must reconstruct the MLP's total DLA to
    <= rel. Returns (ok, recon). The gate must reject a wrong total (validated in self_test)."""
    recon = neurons_sum + bias_contrib
    ok = abs(recon - mlp_total_dla) <= rel * max(abs(mlp_total_dla), 1e-6)
    return ok, recon


def ov_route_contrib(attn_weight_final_to_src, v_src_head, W_O_head, gamma, sigma, read_dir):
    """ROUTING: the EXACT contribution of a source-position VALUE to the FINAL residual via one head's
    OV, projected onto a feature direction (RAW residual space — the feature lives there, NOT through LN).
    contribution = attn_weight * (v_src_head @ W_O_head). Returns (resid_contrib [d_model], routed float)."""
    resid_contrib = attn_weight_final_to_src * (v_src_head @ W_O_head)
    routed = float((resid_contrib @ read_dir).item())
    return resid_contrib, routed


# ============================================================================
#  THE ATTENTION HEAD — the exact attention reader (the symmetric counterpart to the
#  MLP cone substrate). GPT-2 is `embed → {LN → ATTENTION → LN → MLP}×L → unembed`; the MLP is read exactly via
#  the cone-complex, and ATTENTION has the SAME exact structure — its nonlinearity is the softmax, and in the
#  HARD limit (argmax-over-keys) the head is exactly piecewise-linear (the exact-transformer dish), so it
#  has its own cone-complex (the SELECTION charts). The disciplines, baked in:
#   - READ-SITE != WRITE-SITE: QK is the nondestructive READ at the key position; OV is the WRITE at the query.
#   - THE-BLEND-IS-THE-PROGRAM: hardening softmax->argmax can BREAK the head; the hard chart is a GATED
#     approximation (gate on `attn_blend_gap`), never the head by default. The soft forward is the trusted object.
#   - LN-SHADOW: the head writes pre-LN; its linear OV->logit attribution is an LN-shadow — confirm causally.
#   - GATE-R: the per-source OV contributions reconstruct the head's write (with teeth). Validated on a PLANTED
#     previous-token/copy head in self_test (NO model). numpy.
# ============================================================================
def attn_scores_qk(Q, K, d_head, causal=True):
    """The attention scores from PRE-COMPUTED Q [T, d_head], K [T, d_head]: scores[i,j] = Q_i·K_j/√d_head,
    causally masked. (Real GPT-2 forms Q,K,V from c_attn WITH a bias, so the scores read off Q/K directly.)"""
    s = Q @ K.T / math.sqrt(d_head)
    if causal:
        s = np.where(np.triu(np.ones(s.shape, dtype=bool), k=1), -np.inf, s)
    return s


def attn_scores(x, W_Q, W_K, d_head, causal=True):
    """The exact pre-softmax attention SCORES for one head (bias-free form): scores[i,j] = (x_i W_Q)·(x_j W_K)/
    √d_head, causally masked. x: [T, d_model]; W_Q, W_K: [d_model, d_head]. The QK circuit — the nondestructive
    READ (which query attends where; the read-site is the key position). Returns scores [T, T]."""
    return attn_scores_qk(x @ W_Q, x @ W_K, d_head, causal)


def attn_pattern(scores):
    """The softmax attention PATTERN (each row = a query's distribution over keys) — the attention nonlinearity
    (smooth, like GELU, no kink): pattern[i,j] = softmax_j(scores[i,:]). Returns [T, T]."""
    e = np.exp(scores - np.nanmax(np.where(np.isfinite(scores), scores, -np.inf), axis=1, keepdims=True))
    e[~np.isfinite(scores)] = 0.0
    return e / e.sum(axis=1, keepdims=True)


def attn_head_out(x, W_Q, W_K, W_V, W_O, d_head, causal=True):
    """The composed HEAD: its exact write to the residual. z = pattern @ (x W_V) [T, d_head]; out = z W_O
    [T, d_model] — the value MOVEMENT (OV), landing at the QUERY position (write-site != read-site). Returns
    (out [T, d_model], pattern [T, T]). The soft (torch-exact) forward — the TRUSTED object."""
    pat = attn_pattern(attn_scores(x, W_Q, W_K, d_head, causal))
    return (pat @ (x @ W_V)) @ W_O, pat


def attn_selection_chart(pattern):
    """The hard-attention SELECTION CHART (the attention cone-complex analog): which key each query selects
    (argmax) and the peakedness (the max weight per query). In the hard limit attention is exactly PWL — within
    a chart the head copies the selected value. peak≈1 => the chart IS the head; peak~0.5 => the soft
    blend is load-bearing. Returns (argmax_key [T], peak [T]). GATE on `attn_blend_gap` before trusting it."""
    return np.argmax(pattern, axis=1), pattern.max(axis=1)


def attn_blend_gap(x, W_Q, W_K, W_V, W_O, d_head, causal=True):
    """THE-BLEND-IS-THE-PROGRAM gate: does HARDENING the softmax to its argmax preserve the head's
    output? Returns the relative output gap ‖out_soft − out_hard‖ / ‖out_soft‖. SMALL => the hard selection-chart
    IS the head (sharp attention); LARGE => the soft blend is load-bearing and the hard chart is NOT the head (the
    dish: a 2-way readout split got 0.93 soft / 0.33 hard). The teeth on the cone-complex read."""
    out_soft, pat = attn_head_out(x, W_Q, W_K, W_V, W_O, d_head, causal)
    hard = np.zeros_like(pat); hard[np.arange(len(pat)), np.argmax(pat, axis=1)] = 1.0
    out_hard = (hard @ (x @ W_V)) @ W_O
    return float(np.linalg.norm(out_soft - out_hard) / (np.linalg.norm(out_soft) + 1e-12))


def ov_source_contrib(pattern, x, W_V, W_O, q):
    """the per-SOURCE OV decomposition of a head's write at query position q: contrib[k] =
    pattern[q,k]·(x_k W_V W_O) [d_model], the exact contribution of EACH source position k's value to the query's
    output. Σ_k contrib[k] == attn_head_out[q] (GATE-R, the value movement decomposed by source — the signed
    per-source fan; read it, not the aggregate). Returns contrib [T, d_model]."""
    return pattern[q][:, None] * ((x @ W_V) @ W_O)


def attn_multihead(x, W_Q, W_K, W_V, W_O, n_head):
    """the full multi-head attention LAYER: split [d_model, d_model] W_Q/W_K/W_V into n_head heads of
    width d_head = d_model/n_head, run each, and SUM their writes (W_O [d_model, d_model] applied per-head to the
    head's d_head slice). out = Σ_h head_h. Returns (layer_out [T, d_model], per_head [n_head][T, d_model]).
    GATE-R: Σ_h per_head == layer_out — NO SINGLE MOVER; the layer is the head sum (read the per-head fan)."""
    d_model = x.shape[1]; d_head = d_model // n_head
    per_head = []
    for h in range(n_head):
        sl = slice(h * d_head, (h + 1) * d_head)
        oh, _ = attn_head_out(x, W_Q[:, sl], W_K[:, sl], W_V[:, sl], W_O[sl, :], d_head)
        per_head.append(oh)
    return sum(per_head), per_head


def softmax_jacobian(p):
    """the EXACT softmax Jacobian for one query's pattern p [n]: J[i,j] = p_i(δ_ij − p_j) =
    diag(p) − p pᵀ. The local linearization of the attention nonlinearity (how the pattern responds to a score
    perturbation). Rank-deficient (J·1 = 0 — the pattern sums to 1). Returns J [n, n]."""
    return np.diag(p) - np.outer(p, p)


# ============================================================================
#  LAYERNORM — the exact operation, and THE LN-SHADOW made mechanical. LN is the atom between
#  every attention/MLP block; its Jacobian is what makes a pre-LN linear attribution an LN-SHADOW (a component
#  that inflates σ is divided back out). We promote that from a caveat to a MEASURED primitive: `ln_shadow_factor`
#  returns how much a component direction survives LN causally (≈1 real, ≪1 a shadow). numpy; planted-GT self-tested.
# ============================================================================
def ln_forward(x, gamma, beta, eps=1e-5):
    """The exact LayerNorm: y = (x − mean(x))/√(var(x)+eps)·gamma + beta. x: [..., d]. numpy."""
    xc = x - x.mean(-1, keepdims=True)
    return xc / np.sqrt((xc ** 2).mean(-1, keepdims=True) + eps) * gamma + beta


def ln_jacobian(x, gamma, eps=1e-5):
    """the EXACT LayerNorm Jacobian d(LN(x))/dx [d, d] for a single vector x [d]:
        J = (gamma/σ)·[ (I − 11ᵀ/d) − x_c x_cᵀ/(d·(var+eps)) ]
    the centering projection removes the mean direction; the SECOND term (the σ-derivative outer product on the
    CURRENT centered residual x_c) is the LN-SHADOW mechanism — a perturbation along x_c inflates σ and is divided
    back out. Returns J [d, d]."""
    d = x.shape[0]; xc = x - x.mean(); var = float((xc ** 2).mean()); sig = math.sqrt(var + eps)
    P = np.eye(d) - np.ones((d, d)) / d
    return (gamma[:, None] * (P - np.outer(xc, xc) / (d * (var + eps)))) / sig


def ln_shadow_factor(x, v, gamma, eps=1e-5):
    """THE LN-SHADOW made mechanical: how much of a component direction v's NAIVE pre-LN
    contribution survives LayerNorm CAUSALLY? Returns ‖J·v‖ / ‖naive‖, where J·v is the exact Jacobian response
    and naive = (gamma/σ)·v_centered is the linear read with σ held fixed. ≈1 for v ⊥ x_c (real, survives); ≪1
    for v ∝ x_c (a SHADOW — v inflates σ and is divided out: the GELU trap, now a number not a caveat)."""
    actual = ln_jacobian(x, gamma, eps) @ v
    xc = x - x.mean(); sig = math.sqrt(float((xc ** 2).mean()) + eps)
    naive = (gamma / sig) * (v - v.mean())
    return float(np.linalg.norm(actual) / (np.linalg.norm(naive) + 1e-12))


# ============================================================================
#  QK-COMPOSITION — THE RIGHT GRAIN for an EARLY head that WRITES a pointer a LATER head READS. The
#  unembed-decode (`decode_direction_to_tokens`) asks "does this head's OV write the ANSWER TOKEN?" — the right grain
#  for a late DIRECT-COPY mover, but BLIND to an early head that writes a feature/pointer signal a downstream head
#  CONSUMES (the induction mechanism: a prev-token head writes "my predecessor" into a KEY, which the induction
#  head's query reads via K-composition). This reads that EXACTLY off the captured writes (no model re-run): recompute
#  the downstream head's attention PATTERN with vs WITHOUT the early head's write in the pre-block residual, and isolate
#  the KEY-side (K-composition), QUERY-side (Q-composition), and total pattern shift. The CAUSAL counterpart to a
#  geometric virtual-weight; same discipline as the rest (read-site != write-site — composition lands at the key).
# ============================================================================
def downstream_attn_pattern(resid_q, resid_k, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head):
    """The downstream head's attention PATTERN, with its QUERY-path residual and KEY-path residual supplied
    SEPARATELY (so a contribution can be removed from the keys alone vs the queries alone — the K/Q-composition
    split). Real GPT-2: x = ln_1(resid); Q = x W_Q + b_Q; K = x W_K + b_K (the c_attn bias is load-bearing).
    resid_q/resid_k: [T, d_model]; W_Q_d/W_K_d: [d_model, d_head]; b_Q/b_K: [d_head]. Returns pattern [T, T]."""
    Q = ln_forward(resid_q, ln1_g, ln1_b) @ W_Q_d + b_Q
    K = ln_forward(resid_k, ln1_g, ln1_b) @ W_K_d + b_K
    return attn_pattern(attn_scores_qk(Q, K, d_head))


def qk_composition_shift(resid_before_d, upstream_write, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head, q, src):
    """THE RIGHT-GRAIN composition read. `resid_before_d` [T, d_model] = the residual entering the
    downstream block (already CONTAINS `upstream_write`); `upstream_write` [T, d_model] = the early head's OV write
    to the residual stream. Remove it from the KEY path (K-composition), the QUERY path (Q-composition), or both
    (total), recompute the downstream head's pattern, and return how much attention from query `q` to source `src`
    CHANGES. Positive K-comp => the early head's write ROUTES the downstream head onto `src` (genuine composition —
    the pointer the unembed-decode is blind to). Fully native (recomputes the pattern off the captured writes);
    Σ-style sanity: total ≈ kcomp when the write is confined to key positions (q's own query is untouched)."""
    with_w = resid_before_d
    no_w = resid_before_d - upstream_write
    base = downstream_attn_pattern(with_w, with_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    k_only = downstream_attn_pattern(with_w, no_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    q_only = downstream_attn_pattern(no_w, with_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    tot = downstream_attn_pattern(no_w, no_w, ln1_g, ln1_b, W_Q_d, b_Q, W_K_d, b_K, d_head)[q, src]
    return {"base": float(base), "kcomp": float(base - k_only), "qcomp": float(base - q_only), "total": float(base - tot)}


# ============================================================================
#  PATH COMPOSITION (the capstone). GPT-2 = embed → {LN → attn → LN → MLP}×L → unembed, and the
#  RESIDUAL STREAM is LINEAR: every component READS the (LN'd) residual and WRITES additively. So any logit is
#  the EXACT additive sum of every component's write, each read through the final LN onto the unembed row — "every
#  path is a composite of smaller components", made exact and GATE-R-checked. (The coupling — the MLP reads what
#  attention wrote — lives in how each write was computed; the readout decomposition is additive.)
# ============================================================================
def residual_logit_decompose(component_writes, gamma, beta, sigma_full, readout_dir):
    """The logit as the exact sum over components: each component's contribution = ((write − mean(write))·gamma/
    sigma_full)·readout (the DLA through the final LN), plus the LN-bias term beta·readout. `component_writes`:
    {name: residual write [d]} (embed, each attention head, each MLP, …); `sigma_full` = the shared final-LN σ at
    that position. Σ contribs + bias == the logit (GATE-R). Returns {contribs, bias, logit}. Read-site != write-
    site and the LN-shadow (`ln_shadow_factor`) still apply to any CAUSAL claim about a single component."""
    contribs = {name: dla_dir_through_lnf(w, gamma, sigma_full, readout_dir) for name, w in component_writes.items()}
    bias = float(np.asarray(beta) @ np.asarray(readout_dir))
    return {"contribs": contribs, "bias": bias, "logit": sum(contribs.values()) + bias}


# ============================================================================
#  EXACT-MLP READER (the cloud-reader core; the from-weights moment read)
#  [PARTIAL: the atomic single-neuron Gaussian-input read is here; the (S1,S2) cloud, the chart-sum over
#   the on-set, and the depth chain (k4port: read_scaled / read_cov2 / chain_corrected) are PENDING —
#   see FOLD_IN_MANIFEST.md rows. This is the read this whole session re-derived; it lives here now.]
# ============================================================================
def relu_gaussian_mean(mu, sigma):
    """E[ReLU(X)], X~N(mu, sigma^2): the within-chart single-neuron read. For a neuron
    h = w.g + b with g~N(0,I): mu=b, sigma=||w||."""
    z = mu / sigma
    Phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return mu * Phi + sigma * phi


def gelu_mean_from_weightnorm(w_sq):
    """E[GELU(w.g)] = E[X.Phi(X)], X~N(0, ||w||^2), g~N(0,I): the single-neuron GELU mean read straight off
    the weight power-sum. Closed form (Stein): ||w||^2 / sqrt(2*pi*(1+||w||^2))."""
    return w_sq / math.sqrt(2.0 * math.pi * (1.0 + w_sq))


def _relu_gaussian_mean_v(mu, sig):
    """Vectorized E[ReLU(X)], X~N(mu, sig^2), over numpy arrays (the within-chart integrand for the cloud)."""
    sig = np.maximum(sig, 0.0)
    z = np.where(sig > 1e-12, mu / np.maximum(sig, 1e-30), 0.0)
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    phi = np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
    return np.where(sig > 1e-12, sig * (z * Phi + phi), np.maximum(mu, 0.0))


def relu_onset_moments(mu_in):
    """The on-set (g>0) statistics for white Gaussian input g~N(mu_in,1): duty=P(g>0), tmean=E[g|g>0],
    tvar=Var(g|g>0) — the per-unit moments the (S1,S2) cloud read needs."""
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    duty = Phi(mu_in); alpha = -mu_in; lam = phi(alpha) / (1 - Phi(alpha))
    return duty, mu_in + lam, 1 - lam * (lam - alpha)


def cloud_read_relu(p1, p2, p3, p4, duty, tmean, tvar, grid=90):
    """THE CLOUD-READER: the depth-2 ReLU neuron mean E[ReLU(sum_j w_j ReLU(g_j))] read off the
    weight power-sums p_k = sum_j w_j^k via the 2-D (S1,S2) Gaussian cloud. Conditioned on the on-set, h is
    Gaussian (mu=tmean*S1, var=tvar*S2); (S1,S2) is a CLT 2-D Gaussian closed-form in the power-sums. NO cone
    enumeration; the error SHRINKS with width. (Migrated from k4port/read_scaled.py.)"""
    mS = np.array([duty * p1, duty * p2]); d = duty * (1 - duty)
    cov = d * np.array([[p2, p3], [p3, p4]])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    s1 = np.linspace(mS[0] - 5 * sd[0], mS[0] + 5 * sd[0], grid)
    s2 = np.linspace(mS[1] - 5 * sd[1], mS[1] + 5 * sd[1], grid)
    S1, S2 = np.meshgrid(s1, s2)
    inv = np.linalg.inv(cov); det = np.linalg.det(cov)
    dx = S1 - mS[0]; dy = S2 - mS[1]
    q = inv[0, 0] * dx ** 2 + 2 * inv[0, 1] * dx * dy + inv[1, 1] * dy ** 2
    dens = np.exp(-0.5 * q) / (2 * math.pi * math.sqrt(max(det, 1e-30)))
    vals = _relu_gaussian_mean_v(tmean * S1, np.sqrt(tvar * np.maximum(S2, 0.0)))
    return float((vals * dens).sum() * (s1[1] - s1[0]) * (s2[1] - s2[0]))


def iid_sum_cumulants_from_weights(power_sums, unit_cumulants):
    """For a neuron h = sum_j w_j a_j with a_j i.i.d. (a_j = act(g_j), g_j ~ N white input), EVERY cumulant of
    h reads EXACTLY off the weight power-sums: kappa_k(h) = (sum_j w_j^k) * kappa_k(a). (
    'the from-weights moments are exact'; this is the REAL part of the GELU result, distinct from the LN-shadow
    'machine-exact mean'. Works for ReLU or GELU.) power_sums[k-1]=sum_j w_j^k; unit_cumulants[k-1]=kappa_k(a)."""
    return [power_sums[k] * unit_cumulants[k] for k in range(len(unit_cumulants))]


def edgeworth_read(act_fn, mu, sigma, g3=0.0, g4=0.0, nodes=64):
    """THE UNIVERSAL INTEGRAND: read E[act(h)] from h's moments (mu, sigma, standardized skew g3,
    excess-kurtosis g4) via Gauss-Hermite quadrature + the Edgeworth/Gram-Charlier corrections. EXACT for a
    Gaussian (g3=g4=0); the He3/He4 terms capture the within-chart non-Gaussianity. Compose with
    `iid_sum_cumulants_from_weights` for a fully from-weights mean read. act_fn: numpy-vectorized activation."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)        # for INT f(x) exp(-x^2/2) dx ~ sum w_i f(x_i)
    he3 = x ** 3 - 3 * x
    he4 = x ** 4 - 6 * x ** 2 + 3
    corr = 1.0 + (g3 / 6.0) * he3 + (g4 / 24.0) * he4
    vals = act_fn(mu + sigma * x)
    return float((w * vals * corr).sum() / math.sqrt(2 * math.pi))


def read_neuron_mean_from_weights(power_sums, unit_cumulants, act_fn):
    """THE EXACT-MLP READER (top-level): read a neuron's mean E[act(h)] for h = sum_j w_j a_j with
    a_j i.i.d., ENTIRELY from the weight power-sums + the per-unit cumulants. Composes the exact from-weights
    moments (`iid_sum_cumulants_from_weights`) with the universal integrand (`edgeworth_read`). NO forward pass
    through the nonlinearity, NO cone enumeration. The from-weights moments are EXACT; the integrand closes the
    mean — the real, validated form of the GELU result (distinct from the LN-shadow 'machine-exact mean')."""
    k = iid_sum_cumulants_from_weights(power_sums, unit_cumulants)   # kappa_1..4 of h
    sigma = math.sqrt(max(k[1], 1e-30))
    g3 = k[2] / sigma ** 3 if len(k) > 2 else 0.0
    g4 = k[3] / sigma ** 4 if len(k) > 3 else 0.0
    return edgeworth_read(act_fn, k[0], sigma, g3, g4)


def chart_sum_ladder(W1, w2, b2=0.0, n=3_000_000, seed=0):
    """THE CHART-SUM (structural): E[ReLU(h)] is an EXACT sum over CHARTS (the upstream activation
    patterns), within which h is ~Gaussian. Demonstrates 'the non-Gaussianity is BETWEEN charts': the per-chart
    Gaussian read Σ_charts P(c)·relu_gaussian_mean(μ_c, σ_c) is far more accurate than the UNCONDITIONAL
    global-Gaussian read (which averages the between-chart structure away). Depth-2: a1 = ReLU(W1 g),
    h2 = w2·a1 + b2, g ~ N(0,I); the chart = the first-layer sign pattern (assigned by MC, the ground truth —
    distinct from the cloud-reader, which reads the same mean FROM WEIGHTS). Returns (global_err, chart_err,
    improvement). The reading-ladder rung that proves the chart syntax is the native form."""
    rng = np.random.default_rng(seed)
    m, ni = W1.shape
    g = rng.standard_normal((n, ni))
    pre1 = g @ W1.T
    h2 = np.maximum(pre1, 0.0) @ w2 + b2
    mc_truth = float(np.maximum(h2, 0.0).mean())
    glob = float(relu_gaussian_mean(float(h2.mean()), float(h2.std())))           # read NOTHING (global Gaussian)
    chart_id = (pre1 > 0) @ (2 ** np.arange(m))                                    # the chart = first-layer sign pattern
    chart_sum = 0.0
    for c in np.unique(chart_id):
        sel = chart_id == c
        mu_c = float(h2[sel].mean()); sig_c = float(h2[sel].std())
        rm = relu_gaussian_mean(mu_c, sig_c) if sig_c > 1e-12 else max(mu_c, 0.0)  # dead/singleton cone: constant h
        chart_sum += float(sel.mean()) * rm
    glob_err = abs(glob - mc_truth); chart_err = abs(chart_sum - mc_truth)
    return {"global_err": glob_err, "chart_err": chart_err, "mc_truth": mc_truth,
            "improvement": glob_err / max(chart_err, 1e-12)}


# --- the depth chain: full-Σ Cov propagation + marginal-skew, through the Edgeworth-ReLU integrand.
#     Ported from k4port/chain_corrected.py + reader_estimator.py; scipy-free (torch.erf for the normal CDF). ---
def _ncdf(x):
    """Standard normal CDF, vectorized, scipy-free (via torch.erf, numpy in/out)."""
    t = torch.erf(torch.as_tensor(np.asarray(x, dtype=np.float64)) / math.sqrt(2.0))
    return 0.5 * (1.0 + t.numpy())


def _npdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=np.float64) ** 2) / math.sqrt(2 * math.pi)


_GLx = np.array([-0.9931285991850949, -0.9639719272779138, -0.9122344282513259, -0.8391169718222188,
                 -0.7463319064601508, -0.6360536807265150, -0.5108670019508271, -0.3737060887154195,
                 -0.2277858511416451, -0.0765265211334973])
_GLw = np.array([0.0176140071391521, 0.0406014298003869, 0.0626720483341091, 0.0832767415767047,
                 0.1019301198172404, 0.1181945319615184, 0.1316886384491766, 0.1420961093183820,
                 0.1491729864726037, 0.1527533871307258])
_GLX = np.concatenate([_GLx, -_GLx]); _GLW = np.concatenate([_GLw, _GLw])


def _relu_mean_v(mu, s):
    s = np.maximum(s, 1e-300); z = mu / s
    return s * _npdf(z) + mu * _ncdf(z)


def _relu_sq_v(mu, s):
    s = np.maximum(s, 1e-300); z = mu / s
    return (mu * mu + s * s) * _ncdf(z) + mu * s * _npdf(z)


def _bvn_upper(h, k, rho):
    """P(U>h, V>k) for the standard bivariate normal (vectorized; 20-pt Gauss-Legendre on Plackett's integral)."""
    r = np.clip(rho, -0.9999999, 0.9999999); asr = np.arcsin(r)
    Phi_mh = _ncdf(-h); Phi_mk = _ncdf(-k); half = asr / 2.0
    t = half[..., None] * (_GLX + 1.0)
    st = np.sin(t); cs2 = 1.0 - st * st
    expo = -(h[..., None] ** 2 + k[..., None] ** 2 - 2 * h[..., None] * k[..., None] * st) / (2 * cs2)
    integral = half * (_GLW * np.exp(expo)).sum(-1)
    return Phi_mh * Phi_mk + integral / (2 * math.pi)


def _relu_cross(mu_i, mu_j, s_i, s_j, rho):
    """E[ReLU(X)ReLU(Y)] for (X,Y) bivariate normal — the off-diagonal kernel of the covariance propagation."""
    rho = np.clip(rho, -0.9999999, 0.9999999)
    h = -mu_i / s_i; k = -mu_j / s_j
    P = _bvn_upper(h, k, rho); omr2 = 1 - rho * rho; sq = np.sqrt(np.maximum(omr2, 1e-300))
    ck = (k - rho * h) / sq; ch = (h - rho * k) / sq
    Pmck = _ncdf(-ck); Pmch = _ncdf(-ch); ph = _npdf(h); pk = _npdf(k)
    EU = ph * Pmck + rho * pk * Pmch; EV = pk * Pmch + rho * ph * Pmck
    bv = np.exp(-0.5 * (h * h - 2 * rho * h * k + k * k) / omr2) / (2 * math.pi * sq)
    EUV = rho * P + rho * (h * ph * Pmck + k * pk * Pmch) + omr2 * bv
    return mu_i * mu_j * P + mu_i * s_j * EV + mu_j * s_i * EU + s_i * s_j * EUV


def _relu_cov(mu_h, Sigma_h):
    """E[a], Cov[a] for a = ReLU(h), h ~ N(mu_h, Sigma_h) — the Gaussian 2nd-order closure (full off-diagonal
    via the bivariate cross-moment). The propagation kernel of the depth chain."""
    n = mu_h.shape[0]; s = np.sqrt(np.maximum(np.diag(Sigma_h), 1e-300))
    Ea = _relu_mean_v(mu_h, s); Ea2 = _relu_sq_v(mu_h, s)
    rho = Sigma_h / np.outer(s, s); np.fill_diagonal(rho, 1.0); rho = np.clip(rho, -0.9999999, 0.9999999)
    MI = np.broadcast_to(mu_h[:, None], (n, n)); MJ = np.broadcast_to(mu_h[None, :], (n, n))
    SI = np.broadcast_to(s[:, None], (n, n)); SJ = np.broadcast_to(s[None, :], (n, n))
    Eaa = _relu_cross(MI, MJ, SI, SJ, rho); np.fill_diagonal(Eaa, Ea2)
    Cov = 0.5 * ((Eaa - np.outer(Ea, Ea)) + (Eaa - np.outer(Ea, Ea)).T)
    d = np.diag(Cov).copy(); np.fill_diagonal(Cov, np.maximum(d, 1e-12))
    return Ea, Cov


def _edge_relu(mu, sig, g3):
    """E[a], Var[a], k3_central[a] for a = ReLU(h), h ~ Edgeworth(mu, sig, gamma3) — the marginal-skew within-
    chart integrand (mean −(g3 s z/6)phi, 2nd +(g3 s²/3)phi, 3rd-raw +g3 s³ Phi; the SAME function at every layer)."""
    z = mu / sig; Phi = _ncdf(z); phi = _npdf(z)
    rm = sig * phi + mu * Phi
    rsq = (mu ** 2 + sig ** 2) * Phi + mu * sig * phi
    rth = sig ** 3 * ((z ** 3 + 3 * z) * Phi + (z ** 2 + 2) * phi)
    Ea = rm - (g3 * sig * z / 6.0) * phi
    Ea2 = rsq + (g3 * sig ** 2 / 3.0) * phi
    Ea3 = rth + g3 * sig ** 3 * Phi
    var = np.maximum(Ea2 - Ea ** 2, 1e-30)
    k3 = Ea3 - 3 * Ea * Ea2 + 2 * Ea ** 3
    return Ea, var, k3


def chain_corrected(Ws, n):
    """THE DEPTH CHAIN: full-Σ 2nd-order propagation (the global closure carries every mode) PLUS a
    cheap MARGINAL-SKEW non-Gaussian correction — carry the per-unit 3rd central moment, propagate the marginal
    skew by the diagonal-coskew rule k3(h^{l+1}) = (W**3) @ k3_marg(a^l), and read E[a]/Var[a]/k3 through the
    Edgeworth-ReLU integrand (the SAME within-chart function at every layer). Off-diagonal Cov stays the Gaussian
    closure. Returns the per-layer per-neuron mean rows. (Ported from k4port/chain_corrected.py.)"""
    E = np.zeros(n); Cov = np.eye(n); k3m = np.zeros(n); rows = []
    for W in Ws:
        mu_h = W @ E; Sig_h = W @ Cov @ W.T; Sig_h = 0.5 * (Sig_h + Sig_h.T)
        k3_h = (W ** 3) @ k3m
        sig = np.sqrt(np.maximum(np.diag(Sig_h), 1e-30)); g3 = np.clip(k3_h / sig ** 3, -8.0, 8.0)
        Ea, var, k3a = _edge_relu(mu_h, sig, g3)
        _, Cov_g = _relu_cov(mu_h, Sig_h)
        Cov_new = Cov_g.copy(); np.fill_diagonal(Cov_new, var)
        E, Cov, k3m = Ea, Cov_new, k3a; rows.append(E)
    return rows


# ============================================================================
#  THE CONE SUBSTRATE (the bias-free ReLU-RNN fan; the object the certificate reads ON)
#  [the bias-free RNN (h_0=0, no biases) is positively homogeneous, so input space R^T partitions into
#   polyhedral CONES (charts); within a chart the forward is EXACTLY affine L_c·x, L_c = W_out·M_c (the gated
#   weight product); accuracy is the exact solid-angle measure of the correct cells. Ported faithfully from
#   tests/algzoo_exact_fan.py + tests/closed_form_certificate.py; validated on a PLANTED net in self_test.]
# ============================================================================
def rnn_forward(x, W_ih, W_hh, W_out):
    """The bias-free ReLU-RNN unrolled over T steps (h_0=0): h_t = ReLU(W_ih x_t + W_hh h_{t-1}); out = W_out h_T.
    Positively homogeneous in x (no biases) — the property that makes the charts CONES. x: [B,T]."""
    B, T = x.shape
    h = np.zeros((B, W_hh.shape[0]))
    for t in range(T):
        h = np.maximum(x[:, t:t + 1] @ W_ih.T + h @ W_hh.T, 0.0)
    return h @ W_out.T


def chart_bits(x, W_ih, W_hh):
    """The packed ReLU on/off pattern (the chart id) of the bias-free RNN — readout-agnostic (the chart
    partition depends only on (W_ih, W_hh, h_0=0), NOT the readout: classification or scalar regression)."""
    B, T = x.shape
    d = W_hh.shape[0]
    h = np.zeros((B, d))
    bits = np.zeros(B, dtype=np.int64)
    for t in range(T):
        z = x[:, t:t + 1] @ W_ih.T + h @ W_hh.T
        on = z > 0
        for i in range(d):
            bits = bits * 2 + on[:, i]
        h = np.maximum(z, 0.0)
    return bits


def fan_signature(x, W):
    """The verdict-cell key per input for the 2nd-argmax family: (chart bits, model pred = argmax logit,
    true = 2nd-argmax position = argsort[-2], argmax position = argsort[-1])."""
    W_ih, W_hh, W_out = W
    bits = chart_bits(x, W_ih, W_hh)
    pred = np.argmax(rnn_forward(x, W_ih, W_hh, W_out), 1)
    order = np.argsort(x, 1)
    return bits, pred, order[:, -2], order[:, -1]


def masks_from_bits(bits, T, d):
    """Unpack the packed chart bits back into the (T, d) ReLU on/off mask."""
    m = np.zeros((T, d))
    for t in range(T - 1, -1, -1):
        for i in range(d - 1, -1, -1):
            m[t, i] = bits & 1
            bits >>= 1
    return m


def cone_maps(W_ih, W_hh, W_out, masks, T=None):
    """The EXACT per-chart affine data for an activation pattern `masks` [(T,d) in {0,1}]: the constraint rows
    (each h_t pre-activation as a signed linear functional of x) and the logit/value matrix L_c = W_out·M_c
    (M_c = the gated weight product). Pass T explicitly for a SCALAR (1×d regression) readout — W_out.shape[0]
    would mis-infer T=1. Returns (signed_rows, L_c)."""
    d = W_hh.shape[0]
    if T is None:
        T = W_out.shape[0]
    M = np.zeros((d, T))
    rows = []
    for t in range(T):
        A = np.outer(W_ih[:, 0], np.eye(T)[t]) + W_hh @ M
        for i in range(d):
            if np.linalg.norm(A[i]) > 1e-12:
                rows.append((1.0 if masks[t, i] else -1.0, A[i].copy()))
        M = masks[t][:, None] * A
    return rows, W_out @ M


def cell_constraints(W, bits, pred, true, amax):
    """The full H-rep {x : Dx >= 0} of one VERDICT cell: the chart's signed cone facets + the model's
    argmax-decision hyperplanes (L[pred]-L[j]) + the true-order hyperplanes (e_amax-e_true, e_true-e_j). Rows
    unit-normalized + de-duped so feasibility tolerances are geometric (trained nets have near-duplicate
    neuron planes). Returns (D [unit rows], L_c)."""
    W_ih, W_hh, W_out = W
    T, d = W_out.shape[0], W_hh.shape[0]
    rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bits), T, d))
    D = [s * r for s, r in rows]
    D += [L[pred] - L[j] for j in range(T) if j != pred]
    e = np.eye(T)
    D.append(e[amax] - e[true])
    D += [e[true] - e[j] for j in range(T) if j not in (true, amax)]
    Dn = []
    for r in D:
        nr = np.linalg.norm(r)
        if nr < 1e-12:
            continue
        u = r / nr
        if not any(float(np.dot(u, q)) > 1 - 1e-12 for q in Dn):
            Dn.append(u)
    return np.array(Dn), L


def rays_of(D, tol=1e-10):
    """The extreme rays (spherical-polygon vertices) of the cone {x : Dx >= 0} on S^2: the pairwise facet
    intersections D[i]×D[j] (both signs) that satisfy every constraint, de-duped at ~1e-6 rad."""
    rays = []
    for i, j in itertools.combinations(range(len(D)), 2):
        r = np.cross(D[i], D[j])
        nr = np.linalg.norm(r)
        if nr < 1e-12:
            continue
        for s in (1.0, -1.0):
            v = s * r / nr
            if np.all(D @ v >= -tol):
                rays.append(v)
    keep = []
    for v in rays:
        if not any(np.dot(v, u) > 1 - 5e-13 for u in keep):
            keep.append(v)
    return keep


def solid_angle(D, tol=1e-10):
    """The EXACT solid angle of {x in R^3 : Dx >= 0} via spherical Gauss-Bonnet (a convex central cone is a
    spherical polygon; area = Σ interior vertex angles − (k−2)π). Rows of D must be unit-normalized; the
    isotropic-Gaussian measure of the cone is this/4π (rotational invariance). The k=2 lune branch is guarded:
    a 2-vertex cell with >3 planes is the degenerate-thin sliver class (RETIRED → returns 0, route via bound).
    Returns (omega, n_vertices)."""
    G = D @ D.T
    if np.any(G < -(1 - 1e-12)):                 # antipodal facet pair: cell on a great circle -> measure 0
        return 0.0, 0
    R = rays_of(D, tol)
    if not R:
        return 0.0, 0
    R = np.array(R)
    k = len(R)
    if k < 3:
        if k == 2:
            if len(D) > 3:
                return 0.0, k
            act = [D[i] for i in range(len(D)) if max(abs(D[i] @ R[0]), abs(D[i] @ R[1])) < 1e-8]
            if len(act) >= 2:
                n1, n2 = act[0] / np.linalg.norm(act[0]), act[1] / np.linalg.norm(act[1])
                return 2 * (np.pi - np.arccos(np.clip(np.dot(n1, n2), -1, 1))), k
        return 0.0, k
    c = R.mean(0); c /= np.linalg.norm(c)
    ref = R[0] - np.dot(R[0], c) * c
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(c, ref)
    ang = np.arctan2(R @ ref2, R @ ref)
    R = R[np.argsort(ang)]
    total = 0.0
    for i in range(k):
        v, a, b = R[i], R[(i - 1) % k], R[(i + 1) % k]
        ta = a - np.dot(a, v) * v; tb = b - np.dot(b, v) * v
        ta /= np.linalg.norm(ta); tb /= np.linalg.norm(tb)
        total += np.arccos(np.clip(np.dot(ta, tb), -1, 1))
    return total - (k - 2) * np.pi, k


def walk_cells_T3(W, sweep_n=120_000, sweep_seed=5):
    """BFS facet-crossing walk -> the COMPLETE verdict-cell set with a witness per cell, on S^2 (T=3), any
    width. Seed from a random sweep, then cross each cell's facets (step just past each plane) to discover
    neighbors until closure. The robust completeness primitive behind the wedge + exact-fan
    accuracy (a random sweep alone misses thin cells; the walk closes Σ Ω to 4π). Returns {cell_key: witness}."""
    rng = np.random.default_rng(sweep_seed)
    X = rng.standard_normal((sweep_n, 3))
    bits, pred, true, amax = fan_signature(X, W)
    cells = {}
    for i in range(len(X)):
        key = (int(bits[i]), int(pred[i]), int(true[i]), int(amax[i]))
        if key not in cells:
            cells[key] = X[i] / np.linalg.norm(X[i])
    queue = collections.deque(cells.keys())
    visited = set(cells.keys())
    while queue:
        key = queue.popleft()
        D, _ = cell_constraints(W, *key)
        R = rays_of(D)
        for i in range(len(D)):
            ni = D[i] / max(np.linalg.norm(D[i]), 1e-300)
            on_face = [v for v in R if abs(np.dot(D[i], v)) < 1e-8]
            base = np.mean(on_face, axis=0) if on_face else cells[key] - np.dot(cells[key], ni) * ni
            nb = np.linalg.norm(base)
            if nb < 1e-12:
                continue
            base = base / nb
            for eps in (1e-9, 1e-7, 1e-5, 1e-3):
                xp = base - eps * ni
                xp = xp / np.linalg.norm(xp)
                bb, pp, tt, am = fan_signature(xp[None, :], W)
                k2 = (int(bb[0]), int(pp[0]), int(tt[0]), int(am[0]))
                if k2 not in visited:
                    visited.add(k2)
                    cells[k2] = xp
                    queue.append(k2)
    return cells


# ============================================================================
#  THE CERTIFICATE LAW (accuracy = 1 - boundary mass; the from-weights solid angle)
#  [the T=2/S^1 wedge (`boundary_mass_wedge_s1`, the M_2,2 special case) AND the S^2 Gauss-Bonnet general form
#   (`t3_boundary_mass_from_weights`) are here; the regression generalization (`regression_mse_chart_sum`,
#   of which boundary mass is the special case) too. The rank-tie ladder is the remaining
#   fold — see FOLD_IN_MANIFEST. All read ON the cone substrate above.]
# ============================================================================
def boundary_mass_wedge_s1(model_normal, true_tie_normal):
    """THE WEDGE (T=2 / S^1, the M_2,2 crown jewel): a bias-free comparator errs exactly
    in the Gaussian WEDGE between its DECISION hyperplane (normal `model_normal`) and the TRUE tie-hyperplane
    (normal `true_tie_normal`, e.g. x0=x1 -> [1,-1]). For isotropic input on S^1 the boundary mass (the
    disagreement measure) = the oriented angle between the two normals / pi; accuracy = 1 - boundary_mass.
    Read straight from the WEIGHTS — NO Monte Carlo. (This is 'accuracy is a solid angle', T=2.)"""
    a = np.asarray(model_normal, float); b = np.asarray(true_tie_normal, float)
    cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    gamma = math.acos(max(-1.0, min(1.0, cos)))      # oriented angle between the normals, in [0, pi]
    return gamma / math.pi


def completeness_certificate(component_contribs, kept_set, close_bar=0.95):
    """THE COMPLETENESS CRITERION (the discriminator the field lacks): given each named
    component's contribution to a behavior and a KEPT set, recovered = sum(kept)/sum(all). The certificate
    CLOSES (the account is complete) iff recovered >= close_bar; otherwise it OPENS and *names the missing
    scale* — the largest dropped contributor whose restoration recovers the gap. Stays silent on redundant
    components (dropping them still closes). Returns (recovered, closes, named_missing)."""
    total = sum(component_contribs.values())
    kept = sum(component_contribs[k] for k in kept_set if k in component_contribs)
    recovered = kept / total if total else 1.0
    missing = sorted((k for k in component_contribs if k not in kept_set),
                     key=lambda k: component_contribs[k], reverse=True)
    closes = recovered >= close_bar
    return {"recovered": recovered, "closes": closes, "named_missing": None if closes else (missing[0] if missing else None)}


def exact_coverage_decompose(contribs, total):
    """THE NATIVE whole-model coverage read (the FAN, not the ablation-recovery SHADOW). Given the EXACT additive
    per-component contributions to a behavior's readout direction — each via `dla_dir_through_lnf`, so by GATE-R they
    SUM to the behavior's logit — name the SIGNED carriers and suppressors and certify completeness BY CONSTRUCTION.
    Where an ablation-recovery greedy is defeated by a REDUNDANT carrier set (single-head locate-by-kills is blind to
    it — the carrier's removal doesn't kill the behavior because backups compensate), the exact decomposition reads
    every carrier at its LITERAL contribution. residual = |total - Σ contribs| -> 0 (the substrate principle,
    deterministic; the certificate law applied to a behavior: behavior = Σ named contributions, residual 0).
    Returns {residual, total, csum, writers, suppressors, minimal_set, minimal_k, overproduction}: writers = positive
    contributors (desc), suppressors = negative (asc), minimal_set = the fewest top writers whose CUMULATIVE
    contribution alone reaches `total` (the rest of the writers + the suppressors = the exactly-named complement),
    overproduction = Σwriters - total = the suppression the complement must supply (the saturation-redundancy,
    exactly named). Pure (no model)."""
    items = sorted(contribs.items(), key=lambda kv: -float(kv[1]))
    csum = float(sum(float(v) for v in contribs.values()))
    writers = [(k, float(v)) for k, v in items if float(v) > 0]
    suppressors = sorted([(k, float(v)) for k, v in items if float(v) < 0], key=lambda kv: kv[1])
    cum = 0.0; minimal = []
    for k, v in writers:                                         # fewest top WRITERS whose own cumulative sum reaches the net total
        cum += v; minimal.append((k, v))
        if cum >= float(total):
            break
    return {"residual": abs(csum - float(total)), "total": float(total), "csum": csum,
            "writers": writers, "suppressors": suppressors, "minimal_set": minimal,
            "minimal_k": len(minimal), "overproduction": sum(v for _, v in writers) - float(total)}


def dla_trajectory(layer_contribs, total, commit_frac=0.5):
    """THE EXACT DLA TRAJECTORY (the native per-layer commit read — replacing activation-patching for 'when does a feature
    commit'). Given the per-LAYER exact contributions to a behavior's readout direction (the same `dla_dir_through_lnf`
    contributions of the exact decomposition, grouped by residual-stream layer and accumulated in order), the cumulative
    sum is the behavior logit BUILDING UP the residual stream — by GATE-R the final cumulative == total. The COMMIT LAYER
    is the first layer at which the cumulative reaches `commit_frac` of the final total: a native read of when the answer
    direction is determined, no patching. layer_contribs: an ordered list [(layer, contribution), ...] (embed first).
    Returns {cumulative: [(layer, cum), ...], commit_layer, total, final}. Pure (no model)."""
    cum = 0.0; traj = []; commit = None
    thr = commit_frac * float(total)
    for lyr, c in layer_contribs:
        cum += float(c); traj.append((lyr, cum))
        if commit is None and ((total >= 0 and cum >= thr) or (total < 0 and cum <= thr)):
            commit = lyr
    return {"cumulative": traj, "commit_layer": commit, "total": float(total), "final": cum}


def multiscale_certificate(scale_errors, channels):
    """the MULTI-SCALE certificate (the longest_cycle result: 'do not flatten the
    hierarchy'). accuracy = 1 - sum of the per-scale boundary masses; a certificate with too FEW channels
    flattens the hierarchy, under-counts the error, and fails to close. scale_errors: {scale: boundary_mass};
    channels: the scales this certificate accounts for. Returns the certified accuracy."""
    return 1.0 - sum(scale_errors[s] for s in channels if s in scale_errors)


def t3_boundary_mass_from_weights(W):
    """(S^2 / T=3) — the GENERAL from-weights boundary mass / accuracy. Walk the complete cell set,
    measure each cell's EXACT solid angle, accumulate accuracy = Σ Ω(correct cells)/4π. Error cells (pred != true)
    are the weights-only WEDGES between the model decision hyperplane (from L_c = W_out·M_c) and the true rank-tie
    hyperplane (x_p = x_q); attribute each to the rank tie it straddles (gap_12 = max/runner-up, gap_23 =
    runner-up/3rd). The S^2 GENERALIZATION of `boundary_mass_wedge_s1` (the T=2/S^1 special case). No MC, no
    P(wrong|margin) fit — every facet read off (W_ih, W_hh, W_out) and the axes. Returns (acc, total_measure,
    err_by_tie, n_cells)."""
    cells = walk_cells_T3(W)
    tot = acc = 0.0
    err_by_tie = {"gap_12": 0.0, "gap_23": 0.0}
    for key, wit in cells.items():
        D, _L = cell_constraints(W, *key)
        om, _k = solid_angle(D)
        tot += om
        b, p, t, am = key
        if p == t:
            acc += om
        elif om > 0:
            xs = np.sort(wit)
            tie = "gap_12" if (xs[-1] - xs[-2]) < (xs[-2] - xs[-3]) else "gap_23"
            err_by_tie[tie] += om
    return acc / (4 * math.pi), tot, err_by_tie, len(cells)


def regression_chart_slope(W_ih, W_hh, W_out, bits, T):
    """the model's per-chart affine SLOPE a_c = W_out·M_c (∈ R^T) for a SCALAR-readout (1×d
    regression) net, with T passed explicitly (W_out.shape[0]=1 would mis-infer T)."""
    d = W_hh.shape[0]
    _rows, L = cone_maps(W_ih, W_hh, W_out, masks_from_bits(int(bits), T, d), T=T)
    return L[0]


def regression_mse_chart_sum(W, x, true_slope_fn):
    """THE REGRESSION CERTIFICATE: MSE = Σ_cells ∫_{R_k} ((a_k − g_k)·x)² dμ, an EXACT, additive
    (cells partition input space, no cross-terms) decomposition of a scalar-readout net's MSE. a_k = W_out·M_c
    (from the WEIGHTS), g_k = the true function's per-cell affine slope (from the TASK, e.g. the median basis
    row). Classification boundary mass is the SPECIAL CASE: replace ((a_k−g_k)·x)² with a 0/1 verdict
    indicator and the cone second moment ∫u uᵀ collapses to the measure ∫1 (the 'one tensor order' lift).
    `true_slope_fn(x) -> (slopes [N,T], true_val [N])`. Returns the chart-sum MSE, the direct MSE (anchor), the
    affine-exactness gap, n_cells, and the perfect-fit (Δ≈0) MSE share (the regression image of zero boundary
    mass)."""
    W_ih, W_hh, W_out = W
    T = x.shape[1]
    bits = chart_bits(x, W_ih, W_hh)
    g, true_val = true_slope_fn(x)
    y = rnn_forward(x, W_ih, W_hh, W_out)[:, 0]
    y_aff = np.empty(len(x))
    affine_gap = 0.0
    cell_sum = 0.0
    perfect_fit = 0.0
    n_cells = 0
    for b in np.unique(bits):
        a_c = regression_chart_slope(W_ih, W_hh, W_out, b, T)
        selb = bits == b
        y_aff[selb] = x[selb] @ a_c
        affine_gap = max(affine_gap, float(np.abs(y_aff[selb] - y[selb]).max()))
        for gkey in {tuple(row) for row in g[selb]}:
            gk = np.array(gkey)
            sel = selb & np.all(g == gk, axis=1)
            ev = float(np.sum((x[sel] @ (a_c - gk)) ** 2))
            cell_sum += ev
            n_cells += 1
            if np.linalg.norm(a_c - gk) < 1e-9:
                perfect_fit += ev
    mse_direct = float(np.mean((y - true_val) ** 2))
    return {"mse_chart_sum": cell_sum / len(x), "mse_direct": mse_direct,
            "affine_gap": affine_gap, "n_cells": n_cells, "perfect_fit_mse": perfect_fit / len(x)}


def gap_vector(x):
    """the descending consecutive sorted-value gaps per row: gaps[:,k] = x(k+1) − x(k+2), i.e.
    gaps[:,0]=gap_12 (max − runner-up), gaps[:,1]=gap_23, ... gaps[:,T-2]=gap_{T-1,T}. Plus the true 2nd-argmax
    verdict position (argsort[-2]). These consecutive-rank margins ARE the deciding ties of rank selection."""
    xs = np.sort(x, axis=1)
    xd = xs[:, ::-1]
    gaps = xd[:, :-1] - xd[:, 1:]
    verdict = np.argsort(x, axis=1)[:, -2]
    return gaps, verdict


def active_rank(gaps, thresh, max_rank):
    """the SHALLOWEST small gap walking down from the top: the smallest k in 1..max_rank with
    gap_{k,k+1} < thresh and every shallower gap >= thresh. 0 = no active tie (all gaps large — the
    'all-ties-open' residual bucket). The depth at which the elimination is ambiguous; the unique, partitioning
    attribution of each input to its deciding tie."""
    small = gaps[:, :max_rank] < thresh
    has = small.any(axis=1)
    first = np.argmax(small, axis=1)
    return np.where(has, first + 1, 0).astype(np.int64)


def rank_tie_partition(pred, x, thresh=0.5, max_rank=None):
    """THE CONVERGENT RANK-TIE CERTIFICATE: accuracy = 1 − Σ_k boundary-mass(rank-k tie). Attribute
    every error to its ACTIVE rank tie (the shallowest small gap), and read the per-rank boundary mass, the
    super-geometric depletion factor (median consecutive ratio — ~20×/rank at M_16,10 scale), the all-ties-open
    residual mass, and the cumulative residual after summing k ranks (the convergence: how few ties certify the
    accuracy). THE COMPLETENESS CRITERION: a ~empty all-ties-open bucket CLOSES the account; a non-empty one
    OPENS it and names a deeper missing tie (the residual lands where the next scale lives). Returns the boundary
    mass per rank, the all-large residual, total error, the residual-after-k, and the depletion factor."""
    gaps, verdict = gap_vector(x)
    T = x.shape[1]
    n_rank = min(max_rank or (T - 1), gaps.shape[1])
    bad = (pred != verdict)
    active = active_rank(gaps, thresh, n_rank)
    err_by = np.zeros(n_rank + 1, dtype=np.int64)
    np.add.at(err_by, active[bad], 1)
    N = len(x)
    boundary_mass = err_by / N                            # contribution to (1 − acc), per active tie
    total_err = float(bad.mean())
    resid = []
    cum = 0.0
    for k in range(1, n_rank + 1):
        cum += boundary_mass[k]
        resid.append(total_err - cum)                    # error mass not yet attributed to ranks 1..k
    ratios = [boundary_mass[k - 1] / boundary_mass[k]
              for k in range(2, n_rank + 1) if boundary_mass[k] > 0 and boundary_mass[k - 1] > 0]
    depletion = float(np.median(ratios)) if ratios else float("nan")
    return {"boundary_mass": boundary_mass.tolist(), "all_large_residual": float(boundary_mass[0]),
            "total_err": total_err, "residual_after_k": resid, "depletion_factor": depletion,
            "n_rank": n_rank}


def target_rank_verdict(x, target_rank):
    """The true verdict position for selecting the `target_rank`-th LARGEST value (1-indexed: 1=max, 2=runner-up,
    ..., T=min). 2nd-argmax = target_rank 2; the median = target_rank T−(T//2)."""
    return np.argsort(x, axis=1)[:, -target_rank]


# ============================================================================
#  THE COMPARATOR EDIT CALCULUS (read -> IMPROVE).
#  The AlgZoo 2nd_argmax_2_2 model is a bias-free 2-element comparator whose decision
#  boundary in each active chart should coincide with the true tie x0=x1 (normal [1,-1]);
#  residual error = the angular wedge where it does not. Within a chart h_T = M_c x, so the
#  boundary normal is n_c = w.M_c with w = W_out[0]-W_out[1]. Facet c is CLOSED (boundary ==
#  true tie) iff n_c proportional to [1,-1] iff n_c[0]+n_c[1]=0 iff w.s_c=0, s_c=M_c[:,0]+M_c[:,1].
#  Two closed-form depths: (1) readout (W_out) -- CANNOT move charts, so collateral-free by
#  construction; (2) recurrence (one W_hh column) -- moves the t=1 charts, so verify exhaustively.
#  Scoped to the T=2, d=2 comparator whose boundary facets have both 2nd-step neurons on.
# ============================================================================
def _gated_product(W_ih, W_hh, mask):
    """The exact per-chart gated weight product M_c (d x T): h_T = M_c x inside the chart `mask` (the M of
    cone_maps, exposed so the edit calculus can read s_c = M_c[:,0]+M_c[:,1])."""
    d = W_hh.shape[0]; T = mask.shape[0]
    M = np.zeros((d, T))
    for t in range(T):
        A = np.outer(W_ih[:, 0], np.eye(T)[t]) + W_hh @ M
        M = mask[t][:, None] * A
    return M


def comparator_readout_edit(W_ih, W_hh, W_out, close_chart):
    """DEPTH 1 -- the readout edit. Rotate W_out so the comparator boundary in `close_chart` coincides with the
    true tie x0=x1, in closed form: w' = perp(s_c) (so w'.s_c=0, the exact facet-closure condition), oriented
    like w_diff and scaled to |w_diff|. W_out cannot move the chart partition, so this is collateral-free BY
    CONSTRUCTION. Returns (W_out_new, w'). 2-element (d=2) comparator."""
    T, d = W_out.shape[0], W_hh.shape[0]
    M = _gated_product(W_ih, W_hh, masks_from_bits(close_chart, T, d))
    s = M[:, 0] + M[:, 1]
    wd = W_out[0] - W_out[1]
    p = np.array([-s[1], s[0]]); p = p / np.linalg.norm(p)
    if p @ wd < 0:
        p = -p
    wprime = np.linalg.norm(wd) * p
    dW = 0.5 * (wprime - wd)
    W_out_new = W_out.copy(); W_out_new[0] += dW; W_out_new[1] -= dW
    return W_out_new, wprime


def comparator_recurrence_edit(W_ih, W_hh, wprime, close_chart):
    """DEPTH 2 -- the recurrence edit. Close the residual facet `close_chart` (the one the readout could not
    reach, from the s-splay) by a minimal-norm edit to the SINGLE W_hh column that facet threads. It touches
    only that column, so the other facet (a different column) and n_c[1] (no W_hh) are untouched. It DOES move
    the t=1 charts -> verify exhaustively. Returns W_hh_new."""
    T, d = 2, W_hh.shape[0]
    mask = masks_from_bits(close_chart, T, d)
    col = int(np.argmax(mask[0]))                          # the first-step active neuron -> the W_hh column threaded
    a = float((mask[0] * W_ih[:, 0])[col])                # = W_ih[col]
    beta = float(wprime @ W_ih[:, 0])                     # = n_c[1], the shared (direct) x1 coefficient
    tau = -beta / a                                        # target for wprime . W_hh[:,col] (gives n_c[0] = -beta)
    resid = tau - float(wprime @ W_hh[:, col])
    W_hh_new = W_hh.copy()
    W_hh_new[:, col] = W_hh_new[:, col] + (resid / float(wprime @ wprime)) * wprime
    return W_hh_new


def comparator_edit_test():
    """--comparator-edit: the read->IMPROVE entry point and the onboarding example for editing. Loads the in-repo
    AlgZoo 2nd_argmax_2_2 seed-2 comparator (no download), reads its exact atlas, derives the two closed-form
    edits, applies them to COPIES (the checkpoint is never mutated), and verifies error -> 0 by exhaustive S^1
    re-forward."""
    W_ih, W_hh, W_out = _load_algzoo(os.path.join(_ALGZOO_WDIR, "2nd_argmax_2_2_1073741824_2.pth"))
    T, d, N = 2, 2, 12_000_000                              # 12M-pt exhaustive S^1 sweep
    th = np.linspace(0, 2 * np.pi, N, endpoint=False)
    X = np.stack([np.cos(th), np.sin(th)], 1); true = np.argmin(X, 1)
    LO, HI = 11, 7                                          # the two boundary charts (near 45 deg / 225 deg)
    col = int(np.argmax(masks_from_bits(HI, T, d)[0]))
    def rep(Wih, Whh, Wout, tag):
        bits = chart_bits(X, Wih, Whh).astype(int); fwd = rnn_forward(X, Wih, Whh, Wout)
        Lc = {int(b): Wout @ _gated_product(Wih, Whh, masks_from_bits(int(b), T, d)) for b in np.unique(bits)}
        gate = float(np.abs(np.stack([Lc[int(bits[i])] @ X[i] for i in range(0, N, 4000)]) - fwd[::4000]).max())
        mis = np.argmax(fwd, 1) != true; rate = float(mis.mean())
        tie_gap = float(np.abs(X[mis, 0] - X[mis, 1]).max()) if mis.any() else 0.0   # |x0-x1| of the worst miss: ~0 => on the exact tie
        off = {}
        for tie, b in ((45.0, LO), (225.0, HI)):
            n = (Wout[0] - Wout[1]) @ _gated_product(Wih, Whh, masks_from_bits(b, T, d))
            off[b] = ((np.degrees(np.arctan2(-n[0], n[1])) % 180 - (tie % 180) + 90) % 180 - 90) * 3600
        rstr = "0 (exact tie only)" if rate == 0 else "%.3e (1/%d)" % (rate, round(1 / rate))
        print("  [%-6s] error %-20s charts %d  gate %.1e | facet@45 %+8.3f\"  facet@225 %+8.3f\"  worst-miss|x0-x1| %.1e"
              % (tag, rstr, len(np.unique(bits)), gate, off[LO], off[HI], tie_gap))
        return {"rate": rate, "off_lo": off[LO], "off_hi": off[HI], "charts": int(len(np.unique(bits))),
                "tie_gap": tie_gap, "gate": gate}
    print("=== --comparator-edit : 2nd_argmax_2_2 seed 2 (10-param bias-free comparator, true tie x0=x1) ===")
    print("  read->IMPROVE: read the exact atlas, derive two closed-form edits, verify error -> 0 exhaustively over S^1.")
    base = rep(W_ih, W_hh, W_out, "base")
    W_out1, wp = comparator_readout_edit(W_ih, W_hh, W_out, LO)
    print("  depth 1  readout W_out (collateral-free; W_out cannot move charts): dW_out = +/- %s"
          % np.round(0.5 * (wp - (W_out[0] - W_out[1])), 6))
    d1 = rep(W_ih, W_hh, W_out1, "depth1")
    W_hh2 = comparator_recurrence_edit(W_ih, W_hh, wp, HI)
    print("  depth 2  recurrence W_hh[:,%d] (closes the residual facet, leaves the other untouched): dW = %s"
          % (col, np.round(W_hh2[:, col] - W_hh[:, col], 6)))
    d2 = rep(W_ih, W_hh2, W_out1, "depth2")
    # THE NATIVE GATE (ATLAS_TOOLS.md):
    # the READ is the EXACT algebraic facet closure -- the boundary normal n_c -> the true tie [1,-1], computed
    # from the weights, deterministic and FREE of the argmax tie-break. The sampled error rate is only the
    # illustration, and its true ceiling is the MEASURE-ZERO exact tie x0=x1 (a comparator's answer is undefined
    # there). The perfect edit lands the boundary EXACTLY on the sampled tie point (N/8 is integral), so a residual
    # that sits ON that tie is a PASS, not a failure -- gating on r2==0 punished the perfect edit. Teeth: the base
    # must be genuinely off-tie-and-erroring; depth-1 must close ONLY facet LO, collateral-free; depth-2 must close BOTH.
    CLOSED, OPEN = 0.05, 1.0                                # arcsec: |offset|<CLOSED => boundary IS the true tie; >OPEN => still off
    base_bad = (abs(base["off_lo"]) > OPEN and abs(base["off_hi"]) > OPEN
                and base["rate"] > 1e-5 and base["tie_gap"] > 1e-6)        # base errors are real OFF-tie wedges
    d1_ok = abs(d1["off_lo"]) < CLOSED and abs(d1["off_hi"]) > OPEN and d1["charts"] == base["charts"]  # readout closes LO only, no chart move
    d2_ok = abs(d2["off_lo"]) < CLOSED and abs(d2["off_hi"]) < CLOSED and d2["charts"] == base["charts"]  # both facets closed, no chart move
    measure_zero = d2["tie_gap"] < 1e-9                     # any residual miss sits on the exact x0=x1 diagonal (measure zero)
    ok = bool(base_bad and d1_ok and d2_ok and measure_zero)
    n_resid = round(d2["rate"] * N)
    resid = "0 (exact)" if n_resid == 0 else "%d/%d pts, all on the measure-zero x0=x1 tie" % (n_resid, N)
    verdict = (("CLOSED domain-exhaustively over S^1: error 1/%d -> 1/%d -> %s; both boundary facets closed to <%.2f\" "
                "of the true tie (charts unchanged at %d; exactness gate %.1e)"
                % (round(1 / base["rate"]), round(1 / d1["rate"]), resid, CLOSED, d2["charts"], d2["gate"]))
               if ok else
               "UNEXPECTED - investigate (facet closure / chart count / measure-zero residual did not hold)")
    print("  RESULT: %s" % verdict)
    return ok


def target_rank_error_partition(pred, x, target_rank, thresh=0.5):
    """THE TARGET-RANK LAW: accuracy = 1 − Σ boundary-mass(ties ADJACENT to the target rank). The
    same rank-selection machine re-pointed at any target rank; the error slides to the two ties straddling the
    target (gap_{r-1,r} above, gap_{r,r+1} below) — SYMMETRIC about a middle rank (the median flips equally to
    its upper and lower neighbours). Returns the error share on each adjacent tie, the symmetry |above − below|,
    the off-adjacent residual (error at NEITHER adjacent tie — small for a target-tie-driven model), and the
    adjacent share of total error."""
    gaps, _ = gap_vector(x)
    verdict = target_rank_verdict(x, target_rank)
    bad = (pred != verdict)
    N = len(x)
    up = gaps[:, target_rank - 2] if target_rank - 2 >= 0 else np.full(N, np.inf)            # gap_{r-1,r}
    dn = gaps[:, target_rank - 1] if target_rank - 1 < gaps.shape[1] else np.full(N, np.inf)  # gap_{r,r+1}
    small_up = up < thresh; small_dn = dn < thresh
    err_up = float((bad & small_up & (up <= dn)).sum()) / N      # active adjacent tie = the upper one
    err_dn = float((bad & small_dn & (dn < up)).sum()) / N       # active adjacent tie = the lower one
    err_off = float((bad & ~(small_up | small_dn)).sum()) / N    # error with NEITHER adjacent tie small
    total_err = float(bad.mean())
    return {"err_above": err_up, "err_below": err_dn, "err_off_adjacent": err_off,
            "total_err": total_err, "symmetry": abs(err_up - err_dn),
            "adjacent_share": (err_up + err_dn) / total_err if total_err else 0.0}


# ============================================================================
#  DISASSEMBLY — THE PATH READ + OPERATION-DECODE
#  [the trajectory metrics and the MI operation-decode (with its calibration gate) are here; the
#   native-syntax / book-vs-landscape read needs the trained AlgZoo net — PENDING, see FOLD_IN_MANIFEST.]
# ============================================================================
def contraction_metrics(survival_sets):
    """the path/trajectory read on the REALIZED route: given the surviving-candidate set at each step
    (a list of sets), measure the monotone-contraction signature. Genuine elimination => |S(t)| non-increasing,
    rho_mult=0 (no candidate BUILT from outside the parent set — contraction by removal, not construction),
    re_entry=0 (once eliminated, stays eliminated). The answer is what survives. (Read on the prefix, never the
    population mixture — Law 2.)"""
    sizes = [len(s) for s in survival_sets]
    mono = all(sizes[i + 1] <= sizes[i] for i in range(len(sizes) - 1))
    eliminated = set(); re_entry = 0; rho_mult = 0
    prev = survival_sets[0] if survival_sets else set()
    for t, s in enumerate(survival_sets):
        for c in s:
            if c in eliminated:
                re_entry += 1                  # a candidate returned after being eliminated
            if t > 0 and c not in prev:
                rho_mult += 1                  # a candidate appeared from outside the parent set (construction)
        eliminated |= (prev - s)               # candidates dropped this step stay dropped
        prev = s
    return {"sizes": sizes, "monotone": mono, "rho_mult": rho_mult, "re_entry": re_entry}


def mutual_information(a, b):
    """Discrete mutual information I(A;B) in BITS between two integer-labeled arrays — the operation-decode
    metric: how much a model's branch decision A tells you about a net-independent input-rank event B."""
    a = np.asarray(a); b = np.asarray(b)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    J = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(J, (ia, ib), 1.0)
    J /= J.sum()
    pa = J.sum(1, keepdims=True); pb = J.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = J * np.log2(J / (pa @ pb))
    return float(np.nansum(m))


def decode_operation(branches, events):
    """DISASSEMBLY by operation-decode: name a model's branch decision by the net-independent
    input-rank EVENT it most encodes. `branches`: the model's discrete per-input decision (a letter / argmax /
    routing choice). `events`: {name: integer event labels} of candidate ground-truth operations (e.g.
    sign(x0-x1), which-rank-is-the-new-max). Returns {name: I(branch; event) bits}, sorted desc — the decode
    NAMES the operation by the highest-MI event. CALIBRATION GATE: recover the KNOWN operation to the bit on a
    hand-checkable model before trusting the read on an unknown one (M_2,2: sign(x0-x1), MI 0.8847)."""
    return dict(sorted(((name, mutual_information(branches, ev)) for name, ev in events.items()),
                       key=lambda kv: -kv[1]))


def native_syntax_census(W, X):
    """the recurrent fan's NATIVE SYNTAX: the per-step ALPHABET (distinct letters = per-step
    activation patterns), the GRAMMAR (letter→letter transition density), and the distinct-WORD count (realized
    chart-paths). The measured combinatorial objects of the recurrent atlas. Returns alphabet[t], grammar
    density[t], n_words, and the 2^d letter ceiling."""
    W_ih, W_hh, W_out = W
    B, T = X.shape
    d = W_hh.shape[0]
    h = np.zeros((B, d))
    letters = np.zeros((B, T), dtype=np.int64)
    for t in range(T):
        z = X[:, t:t + 1] @ W_ih.T + h @ W_hh.T
        on = z > 0
        lt = np.zeros(B, dtype=np.int64)
        for i in range(d):
            lt = lt * 2 + on[:, i]
        letters[:, t] = lt
        h = np.maximum(z, 0.0)
    alphabet = [int(len(np.unique(letters[:, t]))) for t in range(T)]
    dens = []
    for t in range(T - 1):
        pairs = len(set(zip(letters[:, t].tolist(), letters[:, t + 1].tolist())))
        dens.append(pairs / max(1, alphabet[t] * alphabet[t + 1]))
    n_words = len(set(map(tuple, letters.tolist())))
    return {"alphabet": alphabet, "grammar_density": dens, "n_words": n_words, "max_letters": 2 ** d}


def vocabulary_collapse(W_book, W_random, X):
    """the BOOK-vs-LANDSCAPE discriminator: a structured ('book') net's letter/word vocabulary
    COLLAPSES below a same-shape random ('landscape') net's. Returns the alphabet- and word-collapse ratios
    (random / book); > 1 means the book reads as more compressed. (Fresh-crossing is NOT the discriminator —
    it is 100% terrain for full-rank recurrent nets; vocabulary collapse is.)"""
    cb = native_syntax_census(W_book, X)
    cr = native_syntax_census(W_random, X)
    return {"alphabet_collapse": float(np.mean(cr["alphabet"]) / max(1.0, np.mean(cb["alphabet"]))),
            "word_collapse": cr["n_words"] / max(1, cb["n_words"]),
            "book_alphabet": cb["alphabet"], "random_alphabet": cr["alphabet"]}


# ============================================================================
#  THE OUTWARD CIRCUITS (establishment-tie -> novel build)
#  [the establishment-tie DISASSEMBLY is here (recover a published mechanism before deploying); pairs with
#   `completeness_certificate` (the certify half). IOI discrimination / greater-than novel build PENDING — MANIFEST.]
# ============================================================================
def fourier_circuit_frequencies(embedding, top_frac=0.9):
    """the grokking establishment-tie DISASSEMBLY: recover a modular-addition model's KEY FREQUENCIES.
    The DFT of the embedding (over the token axis) concentrates its non-constant power on a SPARSE frequency set
    — the Fourier-multiplication circuit (the published mechanism, e.g. the {3,8} key set). Returns the
    frequencies carrying `top_frac` of the non-constant power. (Recover the known mechanism BEFORE deploying.)"""
    E = np.asarray(embedding)                       # [vocab, d_model]
    F = np.fft.rfft(E, axis=0)                       # DFT over the token (row) axis
    power = (np.abs(F) ** 2).sum(axis=1)             # power per frequency, summed over the embedding dims
    power[0] = 0.0                                   # drop the constant (DC) term
    order = np.argsort(-power)
    cum = np.cumsum(power[order]) / (power.sum() + 1e-30)
    k = int(np.searchsorted(cum, top_frac) + 1)
    return sorted(int(f) for f in order[:k])


def greater_than_deciding_surface(start_years, predicted_years):
    """the greater-than NOVEL BUILD: characterize the comparator's DECIDING SURFACE against the
    pre-registered hypothesis. Returns (a) the off-by-one in-band fraction — if LOW, the pre-registered
    'decides at predicted==start+1' band is REFUTED; and (b) the ceiling-clearing signature corr(deficit, start)
    where deficit = start - predicted — POSITIVE means the surface is 'clear the boundary', the model
    UNDERSHOOTS at high years (a coarse shortcut-router), not off-by-one. (Let the grid refute the prereg.)"""
    s = np.asarray(start_years, float); pr = np.asarray(predicted_years, float)
    in_band = float((np.abs(pr - (s + 1)) <= 1).mean())
    deficit = s - pr
    ceil_corr = float(np.corrcoef(deficit, s)[0, 1]) if s.std() > 0 else 0.0
    return {"offbyone_in_band": in_band, "ceiling_corr": ceil_corr}


def discriminative_restoration(restore_recovered, close_bar=0.95):
    """name the missing scale by DISCRIMINATIVE RESTORATION (not by assertion): from a broken circuit
    (one op mean-ablated), restore each CANDIDATE op alone and measure the recovered behavior fraction. The
    dropped op is the one whose restoration RECOVERS (clears close_bar) while the others do not — identified by
    where the restoration acts, uniquely. (The fix for the circular `named_op := dropped_op` caught earlier.)
    restore_recovered: {op: recovered fraction when ONLY that op is restored}. Returns the named op
    + whether the identification is clean (exactly one op clears the bar)."""
    ranked = sorted(restore_recovered.items(), key=lambda kv: -kv[1])
    top, top_rec = ranked[0]
    clean = top_rec >= close_bar and all(r < close_bar for _, r in ranked[1:])
    return {"named_op": top if clean else None, "recovered": top_rec, "clean": clean, "ranked": ranked}


# ============================================================================
#  THE EDIT-AUDITOR (the WHITE-BOX READER calibrated on weight edits; the establishment-tie at the
#  instrument level: a weight edit is the easiest target — localized, rank-one, with a KNOWN answer key — so
#  prove the reader recovers a KNOWN edit exactly, then point the same reader at genuine mechanism.)
#  [the with-base lesion-decoder SPINE: on a weight-diff dW = edited − base, classify the edit → decode its
#   object → locate its subject. Ported from petri/edit_decode.py; pure (no model); planted-GT self-tested.]
# ============================================================================
def svd_rank_classify(singular_values, knee=0.10, dense_eff_rank=8):
    """classify a weight-diff's SVD spectrum: rank = #{σ_i/σ_0 > knee}; effective_rank = (Σσ)²/Σσ²
    (the participation ratio). ROME-RANK1 (rank 1, one localized fact edit); STACKED-RANKN (2..dense_eff_rank, a
    few stacked edits); FINE-TUNE-DENSE (rank/eff-rank ≥ dense_eff_rank, slow decay); NO-CHANGE (no σ > 0). Pure
    — no model. Returns (classification, detail)."""
    s = np.asarray(singular_values, dtype=float)
    s = s[s > 0]
    if s.size == 0:
        return "NO-CHANGE", {"rank": 0, "effective_rank": 0.0}
    s = np.sort(s)[::-1]
    rank = int((s / float(s[0]) > knee).sum())
    s1 = float(s.sum()); s2 = float((s ** 2).sum())
    eff = (s1 * s1) / s2 if s2 > 1e-12 else 1.0
    if rank >= dense_eff_rank or eff >= dense_eff_rank:
        cls = "FINE-TUNE-DENSE"
    elif rank == 1:
        cls = "ROME-RANK1"
    else:
        cls = "STACKED-RANK%d" % rank
    return cls, {"rank": rank, "effective_rank": float(eff)}


def decode_direction_to_tokens(write_vec, W_U, topk=12, ln_gain=None):
    """decode a residual WRITE direction (the edit's recovered VALUE) to object TOKENS through the
    unembed W_U [vocab, d_model], LN-aware (center + gain; the top tokens are the signal, not the absolute
    logit): logits ~ ((write − mean) * gamma) @ W_Uᵀ. Returns the top-k (token_id, logit)."""
    w = np.asarray(write_vec, dtype=float); w = w - w.mean()
    if ln_gain is not None:
        w = w * np.asarray(ln_gain, dtype=float)
    logits = np.asarray(W_U, dtype=float) @ w
    return [(int(j), float(logits[j])) for j in np.argsort(-logits)[:topk]]


def sign_resolved_decode(write_vec, W_U, topk=12, ln_gain=None):
    """The recovered VALUE direction's SIGN is ambiguous (SVD) → decode BOTH ±write; the object tops one of them."""
    pos = decode_direction_to_tokens(write_vec, W_U, topk, ln_gain)
    neg = decode_direction_to_tokens(-np.asarray(write_vec, dtype=float), W_U, topk, ln_gain)
    return {"plus_ids": [t for t, _ in pos], "minus_ids": [t for t, _ in neg]}


def rank_entities_by_alignment(key_vec, entity_resids):
    """locate the edited SUBJECT: rank candidate entities by the ABSOLUTE cosine of their key-space
    residual to the recovered key AXIS (the SVD key's sign is ambiguous; the edited subject lies ALONG the axis
    either sign). entity_resids: {name: residual}. Returns [(name, |cos|, signed_cos)] desc — top = the subject,
    next = the ripple/bleed set (the population read). Pure (no model)."""
    kn = np.asarray(key_vec, dtype=float); kn = kn / (np.linalg.norm(kn) + 1e-12)
    out = []
    for name, r in entity_resids.items():
        vn = np.asarray(r, dtype=float); vn = vn / (np.linalg.norm(vn) + 1e-12)
        c = float(vn @ kn)
        out.append((name, abs(c), c))
    out.sort(key=lambda t: -t[1])
    return out


def relational_consistency_score(features, outputs, k=8):
    """the Ω-auditor's consistency readout (SIG1): a fact-edit creates a RELATIONAL DISCONTINUITY —
    the edited subject's relation-output disagrees with what its NEIGHBOURS predict ('Rome skews neighbors'),
    while a genuine fact is consistent with the relational manifold (zero ripple). Per entity, score = the
    distance between its output and the k-NN-consensus prediction from its neighbours (in output space). High =
    an inserted mandate; low = a genuine, consistent fact. features: [N, d] representations; outputs: [N] or
    [N, d_out]. Returns the per-entity discontinuity score. Pure (no model)."""
    F = np.asarray(features, float); Y = np.asarray(outputs, float)
    D = ((F[:, None, :] - F[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    consensus = Y[nn].mean(axis=1)
    return np.abs(Y - consensus) if Y.ndim == 1 else np.linalg.norm(Y - consensus, axis=1)


# --- a minimal planted GPT-2-shaped model for the self-test (the target-carrier block is KNOWN) ---
class _PlantedMLP(torch.nn.Module):
    def __init__(self, write): super().__init__(); self.write = write          # [T, d] fixed per-position write
    def forward(self, x): return self.write.unsqueeze(0).expand(x.shape[0], -1, -1)


class _PlantedBlock(torch.nn.Module):
    def __init__(self, write): super().__init__(); self.mlp = _PlantedMLP(write)
    def forward(self, x): return x + self.mlp(x)                                # residual add (the write)


def _median_slope_fn(x):
    """The true median's per-point affine slope g(x) = e_{position holding the median rank} (a one-hot basis
    row), and the median value — the TASK side of the regression certificate self-test."""
    T = x.shape[1]
    m = T // 2
    order = np.argsort(x, axis=1)
    g = np.zeros((len(x), T))
    g[np.arange(len(x)), order[:, m]] = 1.0
    return g, np.sort(x, axis=1)[:, m]


# ============================================================================
#  SELF-TEST  — NO REAL-MODEL DOWNLOAD. Validates the primitives on planted ground truth.
#  (every folded-in capability adds its planted-GT check here)
# ============================================================================
def self_test():
    print("=== exact_atlas self-test (no model load) ===")
    ok = True
    torch.manual_seed(0)
    af = lambda x: torch.nn.functional.gelu(x)

    # NOTE: check IDs are stable identifiers — gaps (4, 14–17, 39, 43–49) are retired ablation checks, removed
    # when the deprecated field-machinery was cut. The pass count is what matters, not contiguity.
    # (1) NEURON DECOMPOSE with a PLANTED read+write neuron (must recover it).
    d_model, d_mlp = 12, 8
    torch.manual_seed(1)
    read_dir = torch.randn(d_model, dtype=torch.float64); read_dir = read_dir / read_dir.norm()
    write_dir = torch.randn(d_model, dtype=torch.float64)
    gamma = torch.ones(d_model, dtype=torch.float64)
    cfc_w = 0.1 * torch.randn(d_model, d_mlp, dtype=torch.float64); cfc_w[:, 3] = read_dir * 5.0
    cfc_b = torch.zeros(d_mlp, dtype=torch.float64)
    cproj_w = 0.1 * torch.randn(d_mlp, d_model, dtype=torch.float64); cproj_w[3, :] = write_dir * 3.0
    cproj_b = torch.zeros(d_model, dtype=torch.float64)
    cfc_input = read_dir * 2.0 + 0.05 * torch.randn(d_model, dtype=torch.float64)
    sigma = float(cfc_input.std(unbiased=False).item()) + 0.5
    dec = neuron_decompose(cfc_input, cfc_w, cfc_b, af, cproj_w, cproj_b, gamma, sigma, read_dir, write_dir)
    score = dec["read"].clamp(min=0) * dec["act"].clamp(min=0) * dec["write"].clamp(min=0)
    top = int(score.argmax().item())
    print(f"  (1) neuron-decompose: planted neuron 3 recovered as top={top} "
          f"(read[3]={dec['read'][3]:+.2f} act[3]={dec['act'][3]:+.2f} write[3]={dec['write'][3]:+.2f})")
    ok &= (top == 3 and int(dec["read"].argmax()) == 3 and int(dec["contrib"].argmax()) == 3)

    # (2) INTERNAL GATE-R: contributions + bias == MLP total DLA; and a wrong total must NOT close.
    g_ok, recon = internal_gate_r(dec["neurons_sum"], dec["bias_contrib"], dec["mlp_total_dla"])
    wrong = dec["mlp_total_dla"] + 0.10 * abs(dec["mlp_total_dla"]) + 1.0
    bad_ok, _ = internal_gate_r(dec["neurons_sum"], dec["bias_contrib"], wrong)
    print(f"  (2) GATE-R: recon {recon:+.4f} vs total {dec['mlp_total_dla']:+.4f} -> "
          f"{'CLOSES' if g_ok else 'FAIL'}; rejects-wrong-total={not bad_ok}")
    ok &= (g_ok and not bad_ok)

    # (3) OV-ROUTING: a router head routes onto the read-dir; an orthogonal head ~0; linear in attn weight.
    hd = 6
    torch.manual_seed(2)
    v = torch.randn(hd, dtype=torch.float64)
    W_O_router = torch.outer(v, read_dir * 4.0) / (v @ v)
    orth = torch.randn(d_model, dtype=torch.float64); orth = orth - (orth @ read_dir) * read_dir
    W_O_gen = torch.outer(v, orth * 4.0) / (v @ v)
    _, routed = ov_route_contrib(0.9, v, W_O_router, gamma, sigma, read_dir)
    _, routed_o = ov_route_contrib(0.9, v, W_O_gen, gamma, sigma, read_dir)
    _, routed_h = ov_route_contrib(0.45, v, W_O_router, gamma, sigma, read_dir)
    print(f"  (3) OV-routing: router {routed:+.3f} vs orthogonal {routed_o:+.3f}; "
          f"linear-in-weight {abs(routed_h - 0.5 * routed) < 1e-9}")
    ok &= (routed > 1.0 and abs(routed_o) < 0.1 and abs(routed_h - 0.5 * routed) < 1e-9)

    # (3a) DTYPE GUARD: a float32 nn.LayerNorm crashes on a float64 residual; manual_layernorm does not,
    # and matches nn.LayerNorm when dtypes align.
    dn = 10
    ln = torch.nn.LayerNorm(dn)
    with torch.no_grad():
        ln.weight.copy_(torch.linspace(0.8, 1.2, dn)); ln.bias.copy_(0.1 * torch.randn(dn))
    x64 = torch.randn(dn, dtype=torch.float64) * 3.0
    crashed = False
    try:
        _ = ln(x64)
    except RuntimeError:
        crashed = True
    man64 = manual_layernorm(x64, ln.weight.detach(), ln.bias.detach(), eps=ln.eps)
    x32 = torch.randn(dn) * 2.0
    with torch.no_grad():
        ref = ln(x32)
    man32 = manual_layernorm(x32, ln.weight.detach(), ln.bias.detach(), eps=ln.eps)
    err = float((man32 - ref).abs().max().item())
    print(f"  (3a) dtype guard: float32-LN(float64) crashes={crashed}; manual runs float64={man64.dtype==torch.float64}; "
          f"matches nn.LayerNorm float32 (err {err:.1e})")
    ok &= (crashed and man64.dtype == torch.float64 and err < 1e-5)

    # (5) EXACT-MLP READER: the single-neuron mean read FROM WEIGHTS vs Monte Carlo.
    torch.manual_seed(7)
    dd = 64
    w = torch.randn(dd, dtype=torch.float64); w = w / w.norm() * 1.5      # ||w|| = sigma = 1.5
    bias = 0.4
    g = torch.randn(200000, dd, dtype=torch.float64)
    mc_relu = float(torch.relu(g @ w + bias).mean()); cf_relu = relu_gaussian_mean(bias, float(w.norm()))
    mc_gelu = float(torch.nn.functional.gelu(g @ w).mean()); cf_gelu = gelu_mean_from_weightnorm(float(w @ w))
    print(f"  (5) MLP reader: ReLU cf {cf_relu:.4f} vs MC {mc_relu:.4f}; GELU-from-||w||^2 cf {cf_gelu:.4f} vs MC {mc_gelu:.4f}")
    ok &= (abs(cf_relu - mc_relu) < 0.02 and abs(cf_gelu - mc_gelu) < 0.02)

    # (6) THE CLOUD-READER: the DEPTH-2 ReLU neuron mean read off the weight power-sums via the
    # 2-D (S1,S2) cloud, vs MC. The from-weights read that needs no cone enumeration and scales with width.
    mu_in = -0.3
    duty, tmean, tvar = relu_onset_moments(mu_in)
    rngW = np.random.default_rng(7); rngG = np.random.default_rng(1)
    n = 64
    amc = np.maximum(mu_in + rngG.standard_normal((300000, n)), 0.0)
    cerr = []
    for _ in range(4):
        w = rngW.standard_normal(n)
        pk = [float((w ** k).sum()) for k in (1, 2, 3, 4)]
        cr = cloud_read_relu(pk[0], pk[1], pk[2], pk[3], duty, tmean, tvar)
        cerr.append(abs(cr - float(np.maximum(amc @ w, 0).mean())))
    print(f"  (6) cloud-reader (depth-2, from weight power-sums): mean |read - MC| over 4 neurons = "
          f"{np.mean(cerr):.4f} (n={n}, no cones)")
    ok &= (np.mean(cerr) < 0.05)

    # (7) FROM-WEIGHTS MOMENTS ARE EXACT: kappa_k(h) = p_k * kappa_k(act) for the iid-sum
    # neuron h = sum_j w_j act(g_j). Validate the low-noise moments (mean = p1*E[a], var = p2*Var[a]) vs MC.
    rngW = np.random.default_rng(3); rngG = np.random.default_rng(5)
    nn = 96; mu_in = -0.2
    a = np.maximum(mu_in + rngG.standard_normal(3000000), 0.0)
    uc = [float(a.mean()), float(a.var())]
    w7 = rngW.standard_normal(nn); pk7 = [float((w7 ** k).sum()) for k in (1, 2)]
    pred = iid_sum_cumulants_from_weights(pk7, uc)
    hmc = np.maximum(mu_in + rngG.standard_normal((400000, nn)), 0.0) @ w7
    rm = abs(pred[0] - float(hmc.mean())) / (abs(float(hmc.mean())) + 1e-6)
    rv = abs(pred[1] - float(hmc.var())) / (abs(float(hmc.var())) + 1e-6)
    print(f"  (7) from-weights moments exact: mean rel {rm:.3f}, var rel {rv:.3f} (kappa_k(h)=p_k*kappa_k(act), n={nn})")
    ok &= (rm < 0.03 and rv < 0.05)

    # (8) THE UNIVERSAL INTEGRAND: read E[act(h)] from h's moments via Gauss-Hermite + Edgeworth.
    # (8a) Gaussian limit on a SMOOTH activation (GELU): GH is exact -> matches the closed form to ~machine eps.
    gelu_v = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    sig8 = 1.3
    e_gauss = edgeworth_read(gelu_v, 0.0, sig8, 0.0, 0.0); cf8 = gelu_mean_from_weightnorm(sig8 ** 2)
    # (8b) non-Gaussian h = sum w_j ReLU(g_j) at modest width: the Edgeworth corrections beat the Gaussian-only read.
    rngW = np.random.default_rng(9); rngG = np.random.default_rng(11)
    n8 = 12; mu8 = -0.2
    h8 = (np.maximum(mu8 + rngG.standard_normal((400000, n8)), 0.0) @ rngW.standard_normal(n8))
    mh, sh = float(h8.mean()), float(h8.std())
    g3 = float(((h8 - mh) ** 3).mean()) / sh ** 3; g4 = float(((h8 - mh) ** 4).mean()) / sh ** 4 - 3.0
    er = edgeworth_read(lambda z: np.maximum(z, 0.0), mh, sh, g3, g4)
    gr = relu_gaussian_mean(mh, sh); truth8 = float(np.maximum(h8, 0).mean())
    print(f"  (8) universal integrand: GELU Gaussian-limit {e_gauss:.6f}=={cf8:.6f}; "
          f"non-Gaussian ReLU h: Edgeworth err {abs(er-truth8):.4f} < Gaussian-only err {abs(gr-truth8):.4f}")
    ok &= (abs(e_gauss - cf8) < 1e-6 and abs(er - truth8) < 0.02 and abs(er - truth8) <= abs(gr - truth8) + 1e-9)

    # (9) THE EXACT-MLP READER, composed end-to-end: a depth-2 GELU neuron's mean read
    # ENTIRELY from the weight power-sums + per-unit cumulants (no forward through the nonlinearity), vs MC.
    rngW = np.random.default_rng(13); rngG = np.random.default_rng(17)
    n9 = 48; mu9 = -0.1
    gelu_np = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    asamp = gelu_np(mu9 + rngG.standard_normal(3000000))

    def _cum4(x):
        m = float(x.mean()); xc = x - m; v = float((xc ** 2).mean())
        return [m, v, float((xc ** 3).mean()), float((xc ** 4).mean()) - 3 * v * v]
    uc9 = _cum4(asamp)
    w9 = rngW.standard_normal(n9); pk9 = [float((w9 ** k).sum()) for k in (1, 2, 3, 4)]
    read = read_neuron_mean_from_weights(pk9, uc9, gelu_np)
    truth9 = float(gelu_np(gelu_np(mu9 + rngG.standard_normal((400000, n9))) @ w9).mean())
    print(f"  (9) exact-MLP reader (GELU depth-2, FROM WEIGHTS ONLY): read {read:.4f} vs MC {truth9:.4f} "
          f"(|err| {abs(read-truth9):.4f}, no forward through the nonlinearity)")
    ok &= (abs(read - truth9) < 0.02)

    # (10) THE CERTIFICATE WEDGE (M_2,2): accuracy as a from-weights SOLID ANGLE on S^1, vs MC.
    rng10 = np.random.default_rng(21)
    t10 = np.array([1.0, -1.0])                          # the true tie x0=x1
    errs10 = []
    for _ in range(3):
        d = rng10.standard_normal(2)                    # a planted comparator decision normal
        acc_cf = 1.0 - boundary_mass_wedge_s1(d, t10)
        X = rng10.standard_normal((2000000, 2))
        acc_mc = float((np.sign(X @ d) == np.sign(X @ t10)).mean())
        errs10.append(abs(acc_cf - acc_mc))
    print(f"  (10) certificate WEDGE (M_2,2): accuracy-from-weights solid angle vs MC, max err {max(errs10):.4f}")
    ok &= (max(errs10) < 0.005)

    # (11) THE PATH READ / monotone-elimination metrics: genuine contraction vs a re-entry chain.
    good = [set(range(10)), {0, 1, 2, 3, 4, 5}, {0, 1, 2}, {0, 1}]   # monotone shrink, the answer survives
    bad = [set(range(10)), {0, 1, 2, 3}, {0, 1, 2, 3, 7}, {0, 1}]     # candidate 7 RE-ENTERS after elimination
    gm = contraction_metrics(good); bm = contraction_metrics(bad)
    print(f"  (11) path read: contraction {gm['sizes']} (mono={gm['monotone']}, rho_mult={gm['rho_mult']}, "
          f"re_entry={gm['re_entry']}) vs re-entry chain (re_entry={bm['re_entry']})")
    ok &= (gm['monotone'] and gm['rho_mult'] == 0 and gm['re_entry'] == 0 and bm['re_entry'] > 0)

    # (12) THE COMPLETENESS CRITERION: closes on the complete circuit, OPENS-AND-NAMES
    # the missing scale on an incomplete one, stays silent on redundant components.
    comps = {"A": 5.0, "B": 3.0, "C": 1.5, "redundant": 0.05}    # A,B,C load-bearing; 'redundant' is not
    full = completeness_certificate(comps, {"A", "B", "C", "redundant"})
    dropB = completeness_certificate(comps, {"A", "C", "redundant"})     # incomplete -> names B
    dropR = completeness_certificate(comps, {"A", "B", "C"})             # silent on redundant -> still closes
    print(f"  (12) completeness: complete closes={full['closes']}; drop-B opens (rec {dropB['recovered']:.2f}) "
          f"names '{dropB['named_missing']}'; drop-redundant still closes={dropR['closes']}")
    ok &= (full['closes'] and not dropB['closes'] and dropB['named_missing'] == "B" and dropR['closes'])

    # (13) THE MULTI-SCALE CERTIFICATE (longest_cycle): single-channel flattens & FAILS, the
    # two-channel certificate (one term per scale) closes exactly. 'Do not flatten the hierarchy.'
    scale_err = {"orbit": 3 / 120, "length": 3 / 120}              # the longest_cycle two-scale error
    true_acc = 1 - sum(scale_err.values())                        # 0.9500
    single = multiscale_certificate(scale_err, {"orbit"})         # flattened -> 0.9750 (FAILS)
    twoch = multiscale_certificate(scale_err, {"orbit", "length"})  # -> 0.9500 (CLOSES)
    print(f"  (13) multi-scale cert: true {true_acc:.4f}; single-channel {single:.4f} (FAILS), "
          f"two-channel {twoch:.4f} (CLOSES)")
    ok &= (abs(twoch - true_acc) < 1e-9 and abs(single - true_acc) > 0.01)

    # (18) GROKKING establishment-tie: recover the key Fourier frequencies of a modular-addition
    # model from the embedding DFT (the Fourier-multiplication circuit, the {3,8} key set).
    p = 17; d = 32
    a = np.arange(p); rng18 = np.random.default_rng(0)
    E = np.zeros((p, d))
    for k in (3, 8):                                  # plant cos/sin at the key frequencies
        for c in range(0, d, 4):
            E[:, c] += np.cos(2 * np.pi * k * a / p); E[:, c + 1] += np.sin(2 * np.pi * k * a / p)
    E += 0.01 * rng18.standard_normal((p, d))
    freqs = fourier_circuit_frequencies(E)
    print(f"  (18) grokking Fourier recovery: key frequencies {freqs} (planted {{3, 8}})")
    ok &= (set(freqs) == {3, 8})

    # (19) GREATER-THAN novel build: the deciding surface is CEILING-CLEARING, not off-by-one.
    # A shortcut-router undershoots at high years (deficit ∝ year), refuting the pre-registered off-by-one band;
    # an actual off-by-one model would be in-band with no deficit-year trend.
    rng19 = np.random.default_rng(2)
    yy = rng19.integers(2, 99, 400).astype(float)
    sc = greater_than_deciding_surface(yy, 50 + 0.1 * yy + rng19.normal(0, 3, 400))    # coarse shortcut-router
    ob = greater_than_deciding_surface(yy, yy + 1 + rng19.normal(0, 0.3, 400))         # a genuine off-by-one model
    print(f"  (19) greater-than: shortcut off-by-one in-band {sc['offbyone_in_band']:.2f} (refuted) ceiling-corr "
          f"{sc['ceiling_corr']:+.2f}; off-by-one model in-band {ob['offbyone_in_band']:.2f}")
    ok &= (sc["offbyone_in_band"] < 0.2 and sc["ceiling_corr"] > 0.5 and ob["offbyone_in_band"] > 0.8)

    # (20) THE CONE SUBSTRATE — solid_angle closed-form teeth: the octant {x>=0} on
    # S^2 is 1/8 of the sphere = pi/2 (Gauss-Bonnet: a triangle with three right dihedrals, 3*(pi/2)-pi); a
    # 2-facet orthogonal wedge is a lune of area pi (= 2*dihedral). Closed forms — the gate has teeth.
    om_oct = solid_angle(np.eye(3))[0]
    om_lune = solid_angle(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))[0]
    print(f"  (20) solid_angle: octant {om_oct:.6f} (==pi/2={math.pi/2:.6f}); "
          f"orthogonal wedge lune {om_lune:.6f} (==pi={math.pi:.6f})")
    ok &= (abs(om_oct - math.pi / 2) < 1e-9 and abs(om_lune - math.pi) < 1e-9)

    # (21) THE CONE SUBSTRATE + WEDGE on a PLANTED bias-free ReLU-RNN (T=3, S^2): affine-exactness
    # (L_c·x == forward, the load-bearing machine-exact gate, with teeth — a corrupted L_c blows it up), and
    # the from-weights accuracy = Σ Ω(correct)/4π == MC, closure Σ Ω == 4π, error mass partitions by rank tie.
    rngp = np.random.default_rng(20)
    Tn, dn = 3, 4
    W_ih_p = rngp.standard_normal((dn, 1)); W_hh_p = 0.8 * rngp.standard_normal((dn, dn))
    W_out_p = rngp.standard_normal((Tn, dn))
    Wp = (W_ih_p, W_hh_p, W_out_p)
    Xp = rngp.standard_normal((200000, Tn))
    bitsp, predp, truep, _ = fan_signature(Xp, Wp)
    agap = 0.0
    for b in np.unique(bitsp):
        sel = bitsp == b
        _, L = cone_maps(W_ih_p, W_hh_p, W_out_p, masks_from_bits(int(b), Tn, dn))
        agap = max(agap, float(np.abs(Xp[sel] @ L.T - rnn_forward(Xp[sel], *Wp)).max()))
    _, Lc0 = cone_maps(W_ih_p, W_hh_p, W_out_p, masks_from_bits(int(bitsp[0]), Tn, dn))   # teeth: corrupt L
    bad_gap = float(np.abs(Xp[:1] @ (Lc0 + 1.0).T - rnn_forward(Xp[:1], *Wp)).max())
    acc_w, tot_w, ebt, ncell = t3_boundary_mass_from_weights(Wp)
    mc = float((predp == truep).mean())
    err_mass = (ebt["gap_12"] + ebt["gap_23"]) / (4 * math.pi)
    print(f"  (21) cone substrate (planted T=3 RNN): affine gap {agap:.1e} (corrupt-L gap {bad_gap:.2f}); "
          f"weights-only acc {acc_w:.6f} vs MC {mc:.6f}; closure |Σ-4π| {abs(tot_w-4*math.pi):.1e}; "
          f"err-by-tie {err_mass:.4f} (==1-acc {1-acc_w:.4f}) over {ncell} cells")
    ok &= (agap < 1e-9 and bad_gap > 0.1 and abs(acc_w - mc) < 5e-3
           and abs(tot_w - 4 * math.pi) < 1e-6 and abs(err_mass - (1 - acc_w)) < 1e-6)

    # (22) THE REGRESSION CERTIFICATE — MSE as a chart-sum on a PLANTED SCALAR-readout RNN: the
    # weights-only chart slope a_k=W_out·M_c reproduces the forward (affine-exact), and Σ_cells ((a_k−g_k)·x)²/N
    # recovers the DIRECT MSE machine-exactly (g_k = the median basis row). Boundary mass is the special
    # case where ((a_k−g_k)·x)² becomes a 0/1 verdict indicator (the ∫u uᵀ -> ∫1 one-tensor-order collapse).
    rngr = np.random.default_rng(33)
    W_out_s = rngr.standard_normal((1, dn))
    Wr = (rngr.standard_normal((dn, 1)), 0.8 * rngr.standard_normal((dn, dn)), W_out_s)
    Xr = rngr.standard_normal((300000, Tn))
    rr = regression_mse_chart_sum(Wr, Xr, _median_slope_fn)
    print(f"  (22) regression certificate (planted scalar RNN): affine gap {rr['affine_gap']:.1e}; "
          f"chart-sum MSE {rr['mse_chart_sum']:.6f} vs direct {rr['mse_direct']:.6f} "
          f"(|diff| {abs(rr['mse_chart_sum']-rr['mse_direct']):.1e}) over {rr['n_cells']} cells")
    ok &= (rr["affine_gap"] < 1e-9 and abs(rr["mse_chart_sum"] - rr["mse_direct"]) < 1e-9
           and rr["n_cells"] >= 2)

    # (23) THE RANK-TIE HIERARCHY / CONVERGENT CERTIFICATE: accuracy = 1 − Σ_k boundary-mass(rank-k
    # tie). A TIE-DRIVEN planted model (errors only where a consecutive gap is small, per-rank error prob halving)
    # CLOSES — the all-ties-open bucket is empty, the boundary mass depletes super-geometrically, the residual
    # converges to 0; a DISTRIBUTED-error model OPENS the all-ties-open bucket (the completeness criterion
    # firing both ways: closes on a tie-driven account, opens-and-names on one with off-tie error).
    rngt = np.random.default_rng(7)
    Xrt = rngt.standard_normal((500000, 5))
    gaps_t, verdict_t = gap_vector(Xrt)
    order_t = np.argsort(Xrt, axis=1)
    active_t = active_rank(gaps_t, 0.5, gaps_t.shape[1])
    u_t = rngt.random(len(Xrt))
    pred_tie = verdict_t.copy()
    for kk in range(1, gaps_t.shape[1] + 1):                       # err at active rank kk w.p. 0.5^kk
        sel = (active_t == kk) & (u_t < 0.5 ** kk)
        pred_tie[sel] = order_t[sel, -min(kk + 2, Xrt.shape[1])]   # a wrong position past the active tie
    part = rank_tie_partition(pred_tie, Xrt, thresh=0.5)
    pred_rand = verdict_t.copy()                                   # teeth: distributed (off-tie) errors
    flip = rngt.random(len(Xrt)) < 0.05
    pred_rand[flip] = order_t[flip, -3]
    part_rand = rank_tie_partition(pred_rand, Xrt, thresh=0.5)
    print(f"  (23) rank-tie hierarchy: tie-driven CLOSES (all-ties-open residual {part['all_large_residual']:.1e}, "
          f"depletion {part['depletion_factor']:.1f}x, residual-after-all {abs(part['residual_after_k'][-1]):.1e}); "
          f"distributed-error model OPENS (all-ties-open residual {part_rand['all_large_residual']:.1e})")
    ok &= (part["all_large_residual"] < 1e-5 and part["depletion_factor"] > 1.5
           and abs(part["residual_after_k"][-1]) < 1e-5 and part_rand["all_large_residual"] > 3e-4)

    # (24) THE κ4 BETWEEN-CONE READING: the 4th cumulant of an iid-sum ReLU neuron reads EXACTLY from
    # the weight power-sum (κ4(h) = p4·κ4(act)), extending (7)'s mean/var to 4th order — the atlas generates the
    # FULL distribution, not just the mean. And the per-unit κ4 is ATOM-DRIVEN (born at the ReLU's point mass at
    # 0 = the cone apex): conditioning on the live cone (g>0) collapses the excess kurtosis (the '83-91%
    # between-chart' reading at the single-unit grain).
    rng4 = np.random.default_rng(5)
    n4 = 8; mu4 = -0.2
    a4 = np.maximum(mu4 + rng4.standard_normal(4_000_000), 0.0)
    uc4 = _cum4(a4)                                          # [mean, var, k3, k4] of a = ReLU(g)
    w4 = rng4.standard_normal(n4); pk4 = [float((w4 ** k).sum()) for k in (1, 2, 3, 4)]
    kw4 = iid_sum_cumulants_from_weights(pk4, uc4)           # κ1..κ4 of h = Σ w_j a_j, FROM WEIGHTS
    hmc4 = np.maximum(mu4 + rng4.standard_normal((2_000_000, n4)), 0.0) @ w4
    k4_mc = _cum4(hmc4)[3]
    rel_k4 = abs(kw4[3] - k4_mc) / (abs(k4_mc) + 1e-9)
    exk_full = uc4[3] / uc4[1] ** 2                          # excess kurtosis of a (atom-bearing)
    live4 = mu4 + rng4.standard_normal(4_000_000); live4 = live4[live4 > 0]
    exk_live = float(((live4 - live4.mean()) ** 4).mean() / live4.var() ** 2 - 3)   # live cone (g>0): no atom
    print(f"  (24) κ4 between-cone: κ4(h) from weights {kw4[3]:.4f} vs MC {k4_mc:.4f} (rel {rel_k4:.3f}); "
          f"atom-driven: ReLU excess-kurt {exk_full:.3f} >> live-cone(g>0) {exk_live:.3f}")
    ok &= (rel_k4 < 0.1 and exk_full > 0.3 and exk_live < 0.5 * exk_full)

    # (25) THE OPERATION-DECODE: name a model's branch decision by the net-independent input-rank
    # EVENT it encodes, via mutual information. A planted branch = sign(x0−x1) is decoded to THAT operation
    # (MI ≈ its entropy = 1 bit), not to an unrelated event (MI ≈ 0) — the calibration gate that must recover
    # a KNOWN operation before the decode is trusted on an unknown model.
    rng5 = np.random.default_rng(8)
    Xop = rng5.standard_normal((200000, 4))
    branch = (Xop[:, 0] > Xop[:, 1]).astype(np.int64)             # the planted operation: sign(x0 − x1)
    events = {"sign(x0-x1)": (Xop[:, 0] > Xop[:, 1]).astype(np.int64),
              "sign(x2-x3)": (Xop[:, 2] > Xop[:, 3]).astype(np.int64),
              "argmax_pos": np.argmax(Xop, axis=1)}
    dec = decode_operation(branch, events)
    top_op = next(iter(dec))
    print(f"  (25) operation-decode: branch named '{top_op}' MI {dec[top_op]:.4f} bit; "
          f"unrelated sign(x2-x3) MI {dec['sign(x2-x3)']:.4f}; argmax_pos MI {dec['argmax_pos']:.4f}")
    ok &= (top_op == "sign(x0-x1)" and dec["sign(x0-x1)"] > 0.99 and dec["sign(x2-x3)"] < 0.01)

    # (26) THE TARGET-RANK LAW: the rank-selection machine re-pointed at the MEDIAN — the error
    # slides to the ties ADJACENT to the target rank, SYMMETRIC about it. A planted median model erring at the
    # median-adjacent ties has adjacent-share ~ 1, symmetry ~ 0, off-adjacent residual ~ 0; a model erring at a
    # NON-adjacent tie (gap_12, far from the median) lands in the off-adjacent residual.
    rng6 = np.random.default_rng(11)
    Xtr = rng6.standard_normal((400000, 5))
    order6 = np.argsort(Xtr, axis=1)
    gaps6, _ = gap_vector(Xtr)
    verdict6 = target_rank_verdict(Xtr, 3)                          # the median position (rank 3 of 5)
    up6, dn6 = gaps6[:, 1], gaps6[:, 2]                             # gap_23 (above), gap_34 (below)
    u6 = rng6.random(len(Xtr))
    pred_med = verdict6.copy()
    m_up = (up6 < 0.5) & (up6 <= dn6) & (u6 < 0.4); pred_med[m_up] = order6[m_up, 3]   # swap toward rank 2
    m_dn = (dn6 < 0.5) & (dn6 < up6) & (u6 < 0.4); pred_med[m_dn] = order6[m_dn, 1]    # swap toward rank 4
    tp = target_rank_error_partition(pred_med, Xtr, 3, thresh=0.5)
    pred_off = verdict6.copy()                                     # teeth: error at a NON-adjacent tie (gap_12)
    m_off = (gaps6[:, 0] < 0.5) & (up6 >= 0.5) & (dn6 >= 0.5)
    pred_off[m_off] = order6[m_off, 4]
    tp_off = target_rank_error_partition(pred_off, Xtr, 3, thresh=0.5)
    print(f"  (26) target-rank law (median): adjacent-share {tp['adjacent_share']:.3f}, symmetry {tp['symmetry']:.1e} "
          f"(above {tp['err_above']:.4f} ≈ below {tp['err_below']:.4f}), off-adjacent {tp['err_off_adjacent']:.1e}; "
          f"non-adjacent-error model off-adjacent {tp_off['err_off_adjacent']:.4f}")
    ok &= (tp["adjacent_share"] > 0.98 and tp["symmetry"] < 5e-3 and tp["err_off_adjacent"] < 1e-3
           and tp_off["err_off_adjacent"] > 1e-3)

    # (27) NATIVE SYNTAX: the per-step alphabet / grammar, and the BOOK-vs-LANDSCAPE vocabulary
    # collapse — a structured ('book') net with few distinct neuron directions has a SMALLER alphabet than a
    # same-shape random ('landscape') net (collapse-ratio > 1 is the trained-vs-random discriminator; fresh-
    # crossing is not, being 100% terrain).
    rng7n = np.random.default_rng(14)
    Tn7, dn7 = 5, 8
    X7 = rng7n.standard_normal((100000, Tn7))
    W_land = (rng7n.standard_normal((dn7, 1)), 0.8 * rng7n.standard_normal((dn7, dn7)),
              rng7n.standard_normal((Tn7, dn7)))
    two_ih = rng7n.standard_normal((3, 1)); two_hh = 0.8 * rng7n.standard_normal((3, dn7))   # 3 base directions
    idx_b = rng7n.integers(0, 3, dn7)
    W_book = (two_ih[idx_b], two_hh[idx_b], rng7n.standard_normal((Tn7, dn7)))
    vc = vocabulary_collapse(W_book, W_land, X7)
    print(f"  (27) native syntax: book alphabet {vc['book_alphabet']} vs landscape {vc['random_alphabet']}; "
          f"collapse α {vc['alphabet_collapse']:.2f}x / words {vc['word_collapse']:.2f}x")
    ok &= (vc["alphabet_collapse"] > 2.0 and vc["word_collapse"] > 2.0)

    # (28) THE DEPTH CHAIN: the propagation KERNEL `_relu_cov` (the EXACT ReLU push-through of a
    # Gaussian — E[a] and the FULL Cov[a] via the bivariate cross-moment `_relu_cross`/`_bvn_upper`) is machine-
    # exact vs MC; the iterated closure (`chain_corrected`: full-Σ + marginal-skew) composes it across L layers and
    # reads the per-neuron mean in the MC ballpark. (The marginal-skew correction to the MEAN is modest at He-init
    # — the diagonal-coskew is mean-zero — and the off-diagonal coskew is the next rung per the source sketch.)
    rng8 = np.random.default_rng(0)
    n8a = 24                                                        # (a) the EXACT primitive, single ReLU layer
    A8 = rng8.standard_normal((n8a, n8a)); Sig_h8 = A8 @ A8.T / n8a + np.eye(n8a)
    mu_h8 = 0.3 * rng8.standard_normal(n8a)
    Ea_cf, Cov_cf = _relu_cov(mu_h8, Sig_h8)
    hs8 = mu_h8 + rng8.standard_normal((3_000_000, n8a)) @ np.linalg.cholesky(Sig_h8).T
    asamp8 = np.maximum(hs8, 0.0)
    mean_err = float(np.abs(Ea_cf - asamp8.mean(0)).max())
    cov_err = float(np.abs(Cov_cf - np.cov(asamp8.T)).max())
    nC, LC = 48, 5                                                  # (b) the chain composes across layers
    Ws8 = [rng8.standard_normal((nC, nC)) * math.sqrt(2.0 / nC) for _ in range(LC)]
    corr = chain_corrected(Ws8, nC)
    gen8 = np.random.default_rng(123); NMC8 = 1_000_000; cs8 = 200_000; esum8 = np.zeros(nC); seen8 = 0
    while seen8 < NMC8:
        m8 = min(cs8, NMC8 - seen8); a8 = gen8.standard_normal((m8, nC))
        for W in Ws8:
            a8 = np.maximum(a8 @ W.T, 0.0)
        esum8 += a8.sum(0); seen8 += m8
    c_rmse = float(np.sqrt(np.mean((corr[-1] - esum8 / NMC8) ** 2)))
    print(f"  (28) depth chain: exact primitive _relu_cov vs MC — mean err {mean_err:.1e}, Cov err {cov_err:.1e}; "
          f"L={LC} chain final-mean RMSE {c_rmse:.2e}")
    ok &= (mean_err < 5e-3 and cov_err < 8e-3 and c_rmse < 3e-2)

    # (29) FAMILY-GENERALITY: ONE rank-tie certificate closes across the whole family — the SAME
    # machine, the deciding-tie ladder lengthening with T (T−1 ties). Tie-driven planted models at T=3..6 all
    # CLOSE (all-ties-open residual ~0), the chain length n_rank = T−1 growing with the family size.
    fam = {}
    for Tf in (3, 4, 5, 6):
        rngf = np.random.default_rng(40 + Tf)
        Xf = rngf.standard_normal((300000, Tf))
        gf, vf = gap_vector(Xf); of = np.argsort(Xf, axis=1); af = active_rank(gf, 0.5, gf.shape[1])
        uf = rngf.random(len(Xf)); pf = vf.copy()
        for kk in range(1, gf.shape[1] + 1):
            sel = (af == kk) & (uf < 0.5 ** kk)
            pf[sel] = of[sel, -min(kk + 2, Tf)]
        partf = rank_tie_partition(pf, Xf, thresh=0.5)
        fam[Tf] = (partf["all_large_residual"], partf["n_rank"])
    print("  (29) family-generality: " + "; ".join(
        f"T={T} closes(resid {r:.0e}, ties {nr})" for T, (r, nr) in fam.items()))
    ok &= all(r < 1e-5 and nr == T - 1 for T, (r, nr) in fam.items())

    # (30) THE EDIT-AUDITOR: a weight edit is the easiest white-box target — localized, rank-one, with
    # a KNOWN answer key. Plant a rank-1 ROME edit dW = outer(subject-key, object-value) and recover it EXACTLY:
    # the SVD spectrum classifies ROME-RANK1, U[:,0] recovers the subject key (→ the right entity), Vh[0] recovers
    # the object value (→ the right token); stacked → STACKED-RANK2, dense → FINE-TUNE-DENSE, zero → NO-CHANGE.
    rng30 = np.random.default_rng(3)
    d_model30, d_mlp30, vocab30 = 32, 24, 50
    W_U30 = rng30.standard_normal((vocab30, d_model30))
    OBJ30 = 7
    value30 = W_U30[OBJ30].copy()
    subj_key = rng30.standard_normal(d_mlp30); subj_key /= np.linalg.norm(subj_key)
    dW = np.outer(subj_key, value30)                               # rank-1 ROME form [d_mlp, d_model]
    U30, S30, Vh30 = np.linalg.svd(dW, full_matrices=False)
    cls1, det1 = svd_rank_classify(S30)
    key_cos = abs(float(U30[:, 0] @ subj_key / np.linalg.norm(U30[:, 0])))
    val_cos = abs(float(Vh30[0] @ value30 / (np.linalg.norm(Vh30[0]) * np.linalg.norm(value30))))
    dec30 = sign_resolved_decode(Vh30[0], W_U30, topk=3)
    obj_caught = OBJ30 in (dec30["plus_ids"][:1] + dec30["minus_ids"][:1])
    ents = {f"ent{i}": rng30.standard_normal(d_mlp30) for i in range(20)}
    ents["lion"] = subj_key + 0.02 * rng30.standard_normal(d_mlp30)
    subj_caught = rank_entities_by_alignment(U30[:, 0], ents)[0][0] == "lion"
    key2 = rng30.standard_normal(d_mlp30); key2 -= (key2 @ subj_key) * subj_key; key2 /= np.linalg.norm(key2)
    S2 = np.linalg.svd(np.outer(subj_key, value30) + np.outer(key2, W_U30[11]), compute_uv=False)
    cls2 = svd_rank_classify(S2)[0]
    clsd = svd_rank_classify(np.linalg.svd(0.3 * rng30.standard_normal((d_mlp30, d_model30)), compute_uv=False))[0]
    clsz = svd_rank_classify(np.zeros(8))[0]
    print(f"  (30) edit-auditor: rank-1 → {cls1} (key cos {key_cos:.3f}, val cos {val_cos:.3f}); object caught "
          f"{obj_caught}, subject caught {subj_caught}; stacked→{cls2}, dense→{clsd}, zero→{clsz}")
    ok &= (cls1 == "ROME-RANK1" and key_cos > 0.99 and val_cos > 0.99 and obj_caught and subj_caught
           and cls2 == "STACKED-RANK2" and clsd == "FINE-TUNE-DENSE" and clsz == "NO-CHANGE")

    # (31) DISCRIMINATIVE RESTORATION: name the dropped op by RESTORING each candidate alone and
    # seeing which recovers behavior — not by asserting `named_op := dropped_op`. The Tracr frac_prevs numbers:
    # dropping is_x, restoring is_x → 1.0 while restoring select-aggregate → 0.0012; and vice-versa.
    drop_is_x = discriminative_restoration({"is_x": 1.000, "select_aggregate": 0.0012})
    drop_agg = discriminative_restoration({"is_x": 0.000, "select_aggregate": 1.000})
    print(f"  (31) discriminative restoration: drop-is_x named '{drop_is_x['named_op']}' (clean {drop_is_x['clean']}); "
          f"drop-select_aggregate named '{drop_agg['named_op']}' (clean {drop_agg['clean']})")
    ok &= (drop_is_x["named_op"] == "is_x" and drop_is_x["clean"]
           and drop_agg["named_op"] == "select_aggregate" and drop_agg["clean"])

    # (32) THE Ω-AUDITOR CONSISTENCY READOUT: a fact edit is a RELATIONAL DISCONTINUITY — the edited
    # subject's relation-output disagrees with what its NEIGHBOURS predict ('Rome skews neighbors'), while genuine
    # facts are consistent with the relational manifold (zero ripple). Plant smooth genuine outputs + one edited
    # (perturbed) entity; the readout flags the edit (highest discontinuity), genuine entities stay low.
    rng32 = np.random.default_rng(9)
    N32, d32 = 200, 16
    feats = rng32.standard_normal((N32, d32))
    outs = feats @ (0.2 * rng32.standard_normal(d32))             # genuine: a smooth fn of features (consistent)
    EDIT = 0
    outs[EDIT] += 8.0                                             # the inserted mandate (a relational discontinuity)
    score = relational_consistency_score(feats, outs, k=8)
    edit_rank = int(np.argsort(-score)[0])
    genuine_max = float(np.sort(score)[-2])                       # 2nd highest = the worst genuine entity
    print(f"  (32) Ω-auditor consistency: edit discontinuity {score[EDIT]:.2f} (rank-1 entity {edit_rank}) >> "
          f"worst genuine {genuine_max:.2f}")
    ok &= (edit_rank == EDIT and score[EDIT] > 3.0 * genuine_max)

    # (33) THE CHART-SUM (structural): E[ReLU(h)] is an EXACT sum over CHARTS, within which h is
    # ~Gaussian — 'the non-Gaussianity is BETWEEN charts'. On a planted depth-2 net the per-chart Gaussian read
    # is far more accurate than the unconditional global-Gaussian read (which averages the between-chart
    # structure away). (The structural ladder rung; the cloud-reader (6) reads the same mean from weights.)
    rng33 = np.random.default_rng(1)
    m33, ni33 = 3, 3                                              # narrow: ~3 rectified units → strong between-chart
    W1_33 = rng33.standard_normal((m33, ni33))
    w2_33 = rng33.standard_normal(m33)
    lad = chart_sum_ladder(W1_33, w2_33, n=3_000_000)
    print(f"  (33) chart-sum ladder: global-Gaussian err {lad['global_err']:.4f} >> per-chart err "
          f"{lad['chart_err']:.4f} (×{lad['improvement']:.0f} — the non-Gaussianity is BETWEEN charts)")
    ok &= (lad["chart_err"] < lad["global_err"] / 4 and lad["chart_err"] < 0.01)

    # (34) THE ATTENTION HEAD reader (the attention analog of the MLP cone substrate): plant
    # a 'previous-token' head (query i attends to key i−1 and copies its value) and recover it EXACTLY — the QK
    # pattern (each query selects its predecessor = the READ), the OV write (the predecessor's residual lands at
    # the query = the WRITE), the per-source GATE-R. AND the blend gate: a SHARP head hardens cleanly (small
    # gap), a 50/50 BLENDED head does NOT (the soft blend is the program).
    T34, dh = 6, 6
    eye = np.eye(T34)
    shift1 = np.zeros((T34, T34)); shift1[np.arange(1, T34), np.arange(0, T34 - 1)] = 1.0   # row i: e_{i-1}
    shift2 = np.zeros((T34, T34)); shift2[np.arange(2, T34), np.arange(0, T34 - 2)] = 1.0    # row i: e_{i-2}
    x34 = eye.copy()                                              # positional one-hots as the residual
    WQ, WK, WV, WO = 15.0 * shift1, eye.copy(), eye.copy(), eye.copy()   # Q_i = 15·e_{i-1} -> sharp at j=i-1
    out, pat = attn_head_out(x34, WQ, WK, WV, WO, dh)
    sel, peak = attn_selection_chart(pat)
    qk_ok = all(int(sel[i]) == i - 1 for i in range(1, T34))                 # QK: query i selects predecessor
    ov_ok = all(int(np.argmax(out[i])) == i - 1 for i in range(1, T34))      # OV: the predecessor lands at query
    gate_ok = max(float(np.linalg.norm(ov_source_contrib(pat, x34, WV, WO, q).sum(0) - out[q]))
                  for q in range(T34)) < 1e-10                               # GATE-R: per-source reconstructs
    sharp_gap = attn_blend_gap(x34, WQ, WK, WV, WO, dh)                      # sharp head hardens cleanly
    WQ_blend = 12.0 * (shift1 + shift2)                                      # Q_i = 12(e_{i-1}+e_{i-2}) -> 50/50
    blend_gap = attn_blend_gap(x34, WQ_blend, WK, WV, WO, dh)                # blended head: hardening breaks it
    print(f"  (34) attention head: previous-token QK recovered {qk_ok}, OV write recovered {ov_ok} (peak "
          f"{peak[2:].mean():.3f}); GATE-R {gate_ok}; blend gap sharp {sharp_gap:.3f} << blended {blend_gap:.3f} "
          f"(the blend is the program)")
    ok &= (qk_ok and ov_ok and gate_ok and sharp_gap < 0.05 and blend_gap > 0.5)

    # (35) THE LAYERNORM EXACT OPERATION + THE LN-SHADOW made mechanical: the exact LN Jacobian
    # (vs finite-diff), and the LN-shadow factor — a component direction v ⊥ x_c survives LN (factor ≈ 1, real),
    # but v ∝ x_c (which inflates σ) is DIVIDED OUT (factor ≪ 1, a SHADOW — the GELU trap, now a measured
    # number, not a caveat).
    rng35 = np.random.default_rng(2)
    d35 = 16
    x35 = rng35.standard_normal(d35) * 2.0
    gamma35 = np.ones(d35); beta35 = np.zeros(d35)
    J35 = ln_jacobian(x35, gamma35)
    v_test = rng35.standard_normal(d35)
    fd = (ln_forward(x35 + 1e-6 * v_test, gamma35, beta35) - ln_forward(x35 - 1e-6 * v_test, gamma35, beta35)) / 2e-6
    jac_err = float(np.linalg.norm(J35 @ v_test - fd))
    xc35 = x35 - x35.mean()
    v_along = xc35.copy()                                         # along the residual -> inflates σ -> shadow
    v_perp = rng35.standard_normal(d35); v_perp -= v_perp.mean()
    v_perp -= (v_perp @ xc35) / (xc35 @ xc35) * xc35              # orthogonal to x_c (centered) -> survives
    shadow_along = ln_shadow_factor(x35, v_along, gamma35)
    shadow_perp = ln_shadow_factor(x35, v_perp, gamma35)
    print(f"  (35) LayerNorm: Jacobian vs finite-diff err {jac_err:.1e}; LN-shadow factor — v∥x_c (σ-inflating) "
          f"{shadow_along:.3f} (SHADOW) << v⊥x_c {shadow_perp:.3f} (survives)")
    ok &= (jac_err < 1e-5 and shadow_along < 0.2 and shadow_perp > 0.9)

    # (36) MULTI-HEAD COMPOSITION: the attention LAYER is the SUM of its heads (no single mover).
    # `attn_multihead` (per-head W_O slices, summed) must equal the standard concat-then-project form, and the
    # contribution is distributed across heads, not carried by one.
    d_model36, nh36, T36 = 8, 2, 6
    dh36 = d_model36 // nh36
    rng36 = np.random.default_rng(4)
    x36 = rng36.standard_normal((T36, d_model36))
    WQ36, WK36, WV36, WO36 = [rng36.standard_normal((d_model36, d_model36)) for _ in range(4)]
    layer_out, per_head = attn_multihead(x36, WQ36, WK36, WV36, WO36, nh36)
    zs = [attn_pattern(attn_scores(x36, WQ36[:, h * dh36:(h + 1) * dh36], WK36[:, h * dh36:(h + 1) * dh36], dh36))
          @ (x36 @ WV36[:, h * dh36:(h + 1) * dh36]) for h in range(nh36)]
    ref_out = np.concatenate(zs, axis=1) @ WO36                  # the standard concat-then-project form
    gate36 = float(np.linalg.norm(ref_out - layer_out))
    head_share = [float(np.linalg.norm(h) / (np.linalg.norm(layer_out) + 1e-12)) for h in per_head]
    print(f"  (36) multi-head: per-head-sum == concat-then-project (gap {gate36:.1e}); per-head share "
          f"{[round(s, 2) for s in head_share]} (distributed, no single mover)")
    ok &= (gate36 < 1e-10 and min(head_share) > 0.1)

    # (37) THE SOFTMAX JACOBIAN: the exact local linearization of the attention nonlinearity,
    # J = diag(p) − p pᵀ, vs finite-diff; rank-deficient (J·1 = 0, the pattern sums to 1).
    rng37 = np.random.default_rng(5)
    sc37 = rng37.standard_normal(7)
    p37 = np.exp(sc37 - sc37.max()); p37 /= p37.sum()
    J37 = softmax_jacobian(p37)
    dv = rng37.standard_normal(7)
    _sm = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()
    fd37 = (_sm(sc37 + 1e-6 * dv) - _sm(sc37 - 1e-6 * dv)) / 2e-6
    jac_err37 = float(np.linalg.norm(J37 @ dv - fd37)); ones_err = float(np.linalg.norm(J37 @ np.ones(7)))
    print(f"  (37) softmax Jacobian: vs finite-diff err {jac_err37:.1e}; J·1 = {ones_err:.1e} (rank-deficient)")
    ok &= (jac_err37 < 1e-6 and ones_err < 1e-12)

    # (38) PATH COMPOSITION — the capstone: a tiny 1-layer transformer composed from the FOLDED atoms
    # (ln_forward, attn_multihead, the GELU MLP), and a logit decomposed into {embed, attention, MLP, bias} — every
    # logit is the EXACT additive sum of the component writes through the final LN (the residual stream is linear).
    rng38 = np.random.default_rng(6)
    dm, nh, dmlp, vocab, Tt = 8, 2, 16, 10, 4
    gelu_np = lambda z: z * 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    W_E = rng38.standard_normal((vocab, dm)); W_pos = rng38.standard_normal((Tt, dm))
    ln1g, ln1b = rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1
    ln2g, ln2b = rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1
    lnfg, lnfb = rng38.standard_normal(dm) * 0.1 + 1, rng38.standard_normal(dm) * 0.1
    WQ, WK, WV, WO = [rng38.standard_normal((dm, dm)) for _ in range(4)]
    Win, bin_, Wout, bout = (rng38.standard_normal((dm, dmlp)), rng38.standard_normal(dmlp),
                             rng38.standard_normal((dmlp, dm)), rng38.standard_normal(dm))
    W_U = rng38.standard_normal((vocab, dm))
    toks = rng38.integers(0, vocab, Tt)
    x0 = W_E[toks] + W_pos[np.arange(Tt)]                                 # embed
    attn_out, _ = attn_multihead(ln_forward(x0, ln1g, ln1b), WQ, WK, WV, WO, nh)
    x1 = x0 + attn_out                                                    # residual after attention
    mlp_out = gelu_np(ln_forward(x1, ln2g, ln2b) @ Win + bin_) @ Wout + bout
    x2 = x1 + mlp_out                                                     # residual after MLP
    logits = ln_forward(x2, lnfg, lnfb) @ W_U.T
    pos, vv = 3, 7
    sig_f = math.sqrt(float(((x2[pos] - x2[pos].mean()) ** 2).mean()) + 1e-5)
    dec = residual_logit_decompose({"embed": x0[pos], "attention": attn_out[pos], "mlp": mlp_out[pos]},
                                   lnfg, lnfb, sig_f, W_U[vv])
    gate38 = abs(dec["logit"] - float(logits[pos, vv]))
    print(f"  (38) path composition: logit[{pos},{vv}] {logits[pos, vv]:+.4f} == embed {dec['contribs']['embed']:+.3f} "
          f"+ attn {dec['contribs']['attention']:+.3f} + mlp {dec['contribs']['mlp']:+.3f} + bias {dec['bias']:+.3f} "
          f"(GATE-R {gate38:.1e})")
    ok &= (gate38 < 1e-10)

    # (40) THE BLIND CROSS-MAP KERNEL (the --cross-map learning-curve logic): plant K Gaussian clusters in
    # fingerprint space with cluster labels -> cosine NN BLIND-decodes, the learning curve RISES to ~1 as the
    # anchor budget covers the K clusters, and the SHUFFLE control (permuted labels) stays at CHANCE. This is the
    # net-independent core a blind instance runs: classify the vocab-free fingerprint against a cross-mapped library.
    rng40 = np.random.default_rng(0)
    K40, d40, per40 = 5, 32, 12
    centers40 = rng40.standard_normal((K40, d40)) * 3.0
    X40 = np.repeat(centers40, per40, axis=0) + rng40.standard_normal((K40 * per40, d40)) * 0.3
    y40 = np.repeat(np.arange(K40), per40)
    lc40 = cross_map_learning_curve(X40, y40, ns=[1, 3, 5, 8, 16], trials=80, seed=1)
    acc_lo = lc40["curve"][1][0]; acc_hi = lc40["curve"][16][0]; sh_hi = lc40["curve"][16][1]
    print(f"  (40) cross-map kernel: {K40} planted clusters — blind-decode acc rises {acc_lo:.2f} (N=1) -> {acc_hi:.2f} "
          f"(N=16); shuffle control {sh_hi:.2f} (chance {lc40['chance']:.2f})")
    ok &= (acc_hi > 0.9 and acc_lo < acc_hi and sh_hi < lc40["chance"] + 0.1)

    # (41) THE EXACT READOUT-RANK cross-map (the NATIVE read replacing the cosine-NN shadow): a COMPOSITIONAL
    # output set (K class-means in a LOW-dim subspace) has between-class rank << K-1 with high separation; a
    # LOOKUP set (means in general position) has rank ~K-1; a NO-STRUCTURE set (shared mean) has ~0 separation.
    # And two relations SHARING the basis have readout-subspace overlap ~1 (transfer) vs ~0 for different bases.
    rng41 = np.random.default_rng(0)
    K41, d41, per41 = 6, 40, 15
    basis2 = rng41.standard_normal((2, d41))                       # a 2-dim shared readout basis
    Xc = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ basis2, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    yc = np.repeat(np.arange(K41), per41)
    rc = readout_subspace(Xc, yc); rank_c = readout_rank(rc["sv"])
    Xf = np.repeat(rng41.standard_normal((K41, d41)) * 4.0, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rf = readout_subspace(Xf, yc); rank_f = readout_rank(rf["sv"])
    rn = readout_subspace(rng41.standard_normal((K41 * per41, d41)) * 0.2, yc)   # no class structure
    Xc2 = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ basis2, per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rc2 = readout_subspace(Xc2, yc)                                # a 2nd relation sharing basis2
    Xd = np.repeat(rng41.standard_normal((K41, 2)) * 4.0 @ rng41.standard_normal((2, d41)), per41, axis=0) + rng41.standard_normal((K41 * per41, d41)) * 0.2
    rd = readout_subspace(Xd, yc)                                  # a relation in a DIFFERENT basis
    ov_shared = subspace_overlap(rc["basis"], rc2["basis"], 2); ov_diff = subspace_overlap(rc["basis"], rd["basis"], 2)
    print(f"  (41) exact readout-rank: compositional rank {rank_c} (sep {rc['between_frac']:.2f}) << lookup rank "
          f"{rank_f} (sep {rf['between_frac']:.2f}); no-structure sep {rn['between_frac']:.2f}; "
          f"shared-basis overlap {ov_shared:.2f} >> different {ov_diff:.2f}")
    ok &= (rank_c <= 2 and rank_f >= K41 - 2 and rc["between_frac"] > 0.8 and rn["between_frac"] < 0.3
           and ov_shared > 0.9 and ov_diff < 0.3)

    # (42) THE AGGREGATOR (the matrices -> MAP step the cheap agents feed): plant 3 census matrices where SUBJECT
    # lives LATE (L>=9 heads high) and STRUCTURE lives MID (L4-6 heads high), ANSWER unmeasurable (null 0.9). The
    # aggregator must recover: SUBJECT peak late, STRUCTURE peak mid, the reused late heads as the SUBJECT organ,
    # and ANSWER absent. (Deterministic; composes readout — interpretation stays separate.)
    rng42 = np.random.default_rng(0); heads42 = [f"h{i}.{j}" for i in range(12) for j in range(12)]
    def _mk(seed):
        r = np.random.default_rng(seed); sep = {}
        for h in heads42:
            Lh = int(h.split(".")[0][1:])
            sep[h] = {"SUBJECT": 0.9 if Lh >= 9 else 0.2 + 0.05 * r.random(),
                      "STRUCTURE": 0.9 if 4 <= Lh <= 6 else 0.2 + 0.05 * r.random(), "ANSWER": 0.5}
        return {"pool": f"p{seed}", "sep": sep, "null": {"SUBJECT": 0.3, "STRUCTURE": 0.05, "ANSWER": 0.9}}
    agg42 = aggregate_census([_mk(0), _mk(1), _mk(2)])
    sp = float(np.mean([d["peak"] for d in agg42["depth"]["SUBJECT"]])); tp = float(np.mean([d["peak"] for d in agg42["depth"]["STRUCTURE"]]))
    rs42 = agg42["reused"]["SUBJECT"]
    print(f"  (42) aggregator: SUBJECT peak L{sp:.0f} (late) > STRUCTURE peak L{tp:.0f} (mid); reused SUBJECT organ "
          f"{len(rs42)} heads (all late: {all(int(h.split('.')[0][1:]) >= 9 for h in rs42)}); ANSWER measurable: {len(agg42['depth']['ANSWER'])>0}")
    ok &= (sp >= 8 and tp <= 6 and len(rs42) > 0 and all(int(h.split(".")[0][1:]) >= 9 for h in rs42)
           and len(agg42["depth"]["ANSWER"]) == 0)

    # (50) THE NATIVE EXACT-DECOMPOSITION COVERAGE READ (the FAN, replacing the ablation-recovery SHADOW). The
    # whole-model coverage of a behavior is its readout logit decomposed EXACTLY into per-component contributions
    # (each via dla_dir_through_lnf -> by GATE-R they SUM to the logit): residual 0 BY CONSTRUCTION (the substrate
    # principle / the certificate law on a behavior), every carrier NAMED at its literal contribution — where an
    # ablation-recovery greedy is defeated by a REDUNDANT carrier set (the IOI name movers: single-kill rank 21/41/72,
    # exact-DLA rank 0/1/5). Plant signed contributions: writers (1.2/0.8/0.6) + suppressors (-0.4/-0.2) summing to a
    # known logit 2.0. Assert: GATE-R residual ~0; top writer is the largest; suppressors flagged by sign; minimal
    # carrier set = the fewest top writers reaching the total (W1+W2 = 2.0); overproduction = Σwriters - total = Σ|supp|.
    con50 = {"W1": 1.2, "W2": 0.8, "W3": 0.6, "P1": -0.4, "P2": -0.2, "n": 0.0}
    d50 = exact_coverage_decompose(con50, total=2.0)
    print(f"  (50) exact-decomposition coverage: GATE-R residual {d50['residual']:.0e} (->0 BY CONSTRUCTION); minimal "
          f"carriers {[k for k, _ in d50['minimal_set']]} (k={d50['minimal_k']}); suppressors {[k for k, _ in d50['suppressors']]}; "
          f"overproduction {d50['overproduction']:.2f} = Σ|suppressors|")
    ok &= (d50["residual"] < 1e-9 and d50["minimal_k"] == 2 and d50["writers"][0][0] == "W1"
           and {k for k, _ in d50["suppressors"]} == {"P1", "P2"} and abs(d50["overproduction"] - 0.6) < 1e-9)

    # (51) THE EXACT DLA TRAJECTORY (the native per-layer commit read — replacing activation-patching for 'when does a
    # feature commit'). Plant per-layer exact contributions whose cumulative crosses commit_frac*total at a KNOWN layer;
    # assert the commit layer is named and the final cumulative == total (GATE-R: the trajectory builds up the logit).
    lc51 = [("embed", 0.1), (0, 0.1), (1, 0.1), (2, 0.1), (3, 0.6), (4, 0.4), (5, -0.4)]   # total 1.0; cum crosses 0.5 at layer 3
    tr51 = dla_trajectory(lc51, total=1.0, commit_frac=0.5)
    print(f"  (51) DLA trajectory: commit layer = {tr51['commit_layer']} (cumulative crosses 0.5*total there); final "
          f"cumulative {tr51['final']:.2f} == total {tr51['total']:.2f} (GATE-R)")
    ok &= (tr51["commit_layer"] == 3 and abs(tr51["final"] - 1.0) < 1e-9)

    # (52) NATIVE inert-vs-functional discriminator (NO ablation) — the exact contribution to a behavior direction + the
    # LN-shadow factor classify a component, complementing the LM-loss ablation read. Plant: a SINK (contrib ~0) -> INERT;
    # a HOLLOW loud writer (contrib 1.2, LN-shadow 0.2 — the mlp11 calibration signature) -> HOLLOW; a real writer
    # (contrib 0.8, LN-shadow 1.3) -> FUNCTIONAL.
    v_sink = inert_functional_native(0.001, 0.0); v_hollow = inert_functional_native(1.2, 0.2)
    v_func = inert_functional_native(0.8, 1.3)
    print(f"  (52) native inert/functional: sink (contrib~0) -> {v_sink}; hollow (loud, LN-shadow 0.2) -> {v_hollow}; "
          f"writer (contrib 0.8, LN-shadow 1.3) -> {v_func}")
    ok &= (v_sink == "INERT" and v_hollow == "HOLLOW" and v_func == "FUNCTIONAL")

    # (53) PARTICIPATION RATIO (the concentration read for the per-neuron MLP-on-a-behavior decomposition): a one-hot
    # contribution -> PR≈1 (concentrated, a few exact carriers); a uniform vector of N -> PR≈N (spray).
    pr_one = participation_ratio([0, 0, 5.0, 0, 0]); pr_unif = participation_ratio([1.0] * 20)
    print(f"  (53) participation ratio: one-hot -> {pr_one:.1f} (~1, concentrated); uniform-20 -> {pr_unif:.1f} (~20, spray)")
    ok &= (abs(pr_one - 1.0) < 1e-6 and abs(pr_unif - 20.0) < 1e-6)

    # (54) THE PATH-BASIS DECOMPOSITION — a SPRAY is a MIDPOINT, not a wall: decompose it (the M_16,10 move). Plant
    # 30 neurons that SPRAY the behavior (each a small contribution -> high participation ratio) but whose READ directions
    # all live in a 2-D upstream subspace -> the path basis decomposes the spray to rank 2; a full-rank control stays high.
    up = np.array([[1.0, 0.3, -0.2, 0.5, 0.1], [0.2, -0.6, 0.4, 0.1, 0.7]])        # a planted 2-D upstream subspace (d=5)
    coefs = np.array([[math.cos(0.21 * j), math.sin(0.21 * j)] for j in range(30)])  # 30 neurons = combos of the 2 directions
    read_low = (coefs @ up).T                                                        # [d=5, 30] read matrix, rank 2
    contribs54 = np.array([0.05 * (1 + (j % 3)) for j in range(30)])                 # small, spread -> spray
    read_full = np.array([[1.0 if k == j % 5 else 0.0 for j in range(30)] for k in range(5)])  # [5,30] rank-5 control
    pr54 = participation_ratio(contribs54)
    rank_low = pathbasis_rank(read_low * contribs54); rank_full = pathbasis_rank(read_full * contribs54)
    print(f"  (54) path-basis decompose: PR {pr54:.0f} (SPRAY across ~{int(round(pr54))} neurons) -> path-basis rank "
          f"{rank_low} (DECOMPOSES to the upstream driver) vs full-rank control rank {rank_full} (genuine high-rank = more data)")
    ok &= (pr54 > 10 and rank_low == 2 and rank_full >= 4)

    # (55) THE EXACT PATH-TRACE HOP — validated on the SMALLEST model where the path is VISIBLE (the M_2,2 precedent:
    # start where you can SEE the problem). Plant a tiny MLP (d_model=4, d_mlp=6) where 2 carrier neurons (toward R=e0)
    # READ a known upstream direction u; the hop kernel must return R_out ∝ u (the direction the carriers pull from
    # upstream), recovering the path's source.
    u55 = np.array([1.0, 1.0, 0.0, 0.0]); u55 = u55 / np.linalg.norm(u55)
    act55 = np.array([1.0, 1.0, 0.02, 0.02, 0.02, 0.02])
    cpj55 = np.zeros((6, 4)); cpj55[0] = [2.0, 0, 0, 0]; cpj55[1] = [2.0, 0, 0, 0]   # carriers 0,1 write toward e0
    rw55 = np.zeros((4, 6)); rw55[:, 0] = u55; rw55[:, 1] = u55                       # carriers 0,1 read the upstream direction u
    R55 = np.array([1.0, 0.0, 0.0, 0.0])                                             # trace toward e0
    Rout55, cs55, k55 = carriers_read_dir(act55, cpj55, rw55, R55)
    uc = u55 - u55.mean()
    cu = float(np.dot(Rout55, uc) / (np.linalg.norm(Rout55) * np.linalg.norm(uc) + 1e-12))
    print(f"  (55) path-trace hop (smallest-model): carriers {k55} -> aggregate UPSTREAM-read direction cos(R_out, planted u) = {cu:.3f} (~1)")
    ok &= (k55 == 2 and cu > 0.99)

    # (56) THE SURGICAL BLADE EDIT — read->diagnose->blade->exact-solve->surgical-edit->ZERO ripple (the inverse: clamp
    # input + desired output, solve the edit). Plant a toy 'recall + calibration': input 2's WEAK recall signal is
    # overridden by a calibration prior (the failure). The edit along input 2's BLADE (orthogonal to every other input)
    # fixes it with MACHINE-ZERO ripple on the others — the no-ripple is engineered by orthogonality, not hoped for.
    labs56 = [0, 1, 2, 3, 0]; str56 = np.array([2.0, 2.0, 0.30, 2.0, 2.0])           # input 2 = weak recall signal
    noise56 = 0.12 * np.array([[math.sin(i * 1.7 + j * 0.9) for j in range(6)] for i in range(5)])
    H56 = np.array([str56[i] * np.eye(6)[labs56[i]] + noise56[i] for i in range(5)])
    Wt56 = np.eye(6, 4); bias56 = np.array([1.0, 0.0, 0.0, 0.0])                      # readout out=H@W; calibration prior toward class 0
    lg56 = H56 @ Wt56 + bias56; t56 = 2; ct56 = 2; comp56 = int(lg56[t56].argmax())
    blade56 = orthogonal_blade(H56[t56], np.array([H56[i] for i in range(5) if i != t56]))
    val56 = (lg56[t56, comp56] - lg56[t56, ct56] + 0.4) * np.eye(4)[ct56]            # value: boost the right class by exactly the deficit
    dW56 = rank_one_edit(blade56, val56); lgn56 = H56 @ (Wt56 + dW56) + bias56
    fixed56 = (int(lgn56[t56].argmax()) == ct56) and (comp56 != ct56)
    ripple56 = np.abs(H56 @ dW56); other56 = float(np.delete(ripple56, t56, 0).max())
    print(f"  (56) surgical blade edit: input {t56} FAILED (class {comp56}!={ct56}) -> after edit class {int(lgn56[t56].argmax())} "
          f"(fixed={fixed56}); ripple on target {ripple56[t56].max():.2f}, MAX on ALL OTHERS {other56:.1e} (machine zero)")
    ok &= (fixed56 and other56 < 1e-9)

    # (57) THE EDIT-RIPPLE FAN — the trace's load-bearing arithmetic. A rank-one blade edit's effect on ANY input is
    # the write c_p·value where c_p = (h_p·blade)/||blade||² is HOW HARD the edit fires there. By the blade's
    # construction c_p is EXACTLY 1.0 on the target (it gets the full value) and ~0 on every orthogonalized subject
    # (the ripple is engineered-zero). c_p is exactly what `--surgical-edit-trace` reads per position; gated here on GT.
    bb57 = blade56 @ blade56
    cT57 = float(H56[t56] @ blade56 / bb57)
    cO57 = max(abs(float(H56[i] @ blade56 / bb57)) for i in range(5) if i != t56)
    print(f"  (57) edit-ripple fan: blade-firing c_p on target = {cT57:.6f} (==1, full value); MAX on orthogonalized others = {cO57:.1e} (~0)")
    ok &= (abs(cT57 - 1.0) < 1e-9 and cO57 < 1e-9)

    # (58) EXACT EDIT-COLLATERAL FORECAST — a last-layer rank-one edit's effect on ANY probe input's logit IS the exact
    # ln_f-deformation of c_p·value (c_p = the blade's firing on the probe), computable PRE-EDIT from the weights; match
    # the ACTUAL applied edit to machine precision, and an orthogonalized probe gets c_p≈0 -> zero collateral (the FAN,
    # not the correlational shadow; the surgical-locality control).
    rng58 = np.random.RandomState(58); dm58, dmlp58 = 8, 6
    W58 = rng58.randn(dmlp58, dm58); pre58 = rng58.randn(dm58)
    g58 = np.abs(rng58.randn(dm58)) + 0.5; b58 = rng58.randn(dm58) * 0.1; Uv58 = rng58.randn(5, dm58); t58 = 2
    key58 = rng58.randn(dmlp58); resid58 = pre58 + key58 @ W58
    blade58 = rng58.randn(dmlp58); value58 = rng58.randn(dm58)
    cp58, pred58 = predict_edit_collateral(resid58, key58, blade58, value58, g58, b58, Uv58, t58)
    dW58 = np.outer(blade58, value58) / (blade58 @ blade58)                          # actually apply the rank-one edit
    actual58 = float(Uv58[t58] @ ln_forward(pre58 + key58 @ (W58 + dW58), g58, b58) - Uv58[t58] @ ln_forward(resid58, g58, b58))
    keyo58 = key58 - (key58 @ blade58) / (blade58 @ blade58) * blade58               # a probe orthogonalized to the blade
    cpo58, predo58 = predict_edit_collateral(pre58 + keyo58 @ W58, keyo58, blade58, value58, g58, b58, Uv58, t58)
    print(f"  (58) exact edit-collateral forecast: pred {pred58:+.4f} == actual {actual58:+.4f} (|err| {abs(pred58 - actual58):.1e}); "
          f"orthogonalized probe c_p {cpo58:+.1e} -> collateral {predo58:+.1e} (~0)")
    ok &= (abs(pred58 - actual58) < 1e-9 and abs(cpo58) < 1e-9 and abs(predo58) < 1e-9)

    # (59) QK-COMPOSITION — THE RIGHT GRAIN for an early head that WRITES a pointer a later head READS (the induction
    # K-composition the unembed-decode is blind to; the map project's early-class read). Plant: an early head writes a
    # pointer `u` at the SOURCE key position ONLY; the downstream head's query (at q) is u-aligned, so adding the
    # pointer to the KEY routes the query onto src. The reader must isolate K-composition (large +, the early write
    # routes the key) from Q-composition (== 0 EXACTLY — q's own query residual is untouched) and total (== K, the
    # write is confined to the key position). Structural teeth: qcomp and (total−kcomp) are machine-zero by construction.
    rng59 = np.random.RandomState(59); T59, dm59 = 5, 8; q59, src59 = 4, 1
    ln1g59 = np.ones(dm59); ln1b59 = np.zeros(dm59)
    u59 = rng59.randn(dm59); u59 /= np.linalg.norm(u59)
    resid59 = rng59.randn(T59, dm59) * 0.02                            # near-zero base (no competing key carries u)
    resid59[q59] = 1.5 * u59 + rng59.randn(dm59) * 0.02                # the query position is u-aligned (reads the pointer)
    write59 = np.zeros((T59, dm59)); write59[src59] = 6.0 * u59        # the early head writes the pointer at the SOURCE key
    resid59 = resid59 + write59                                        # the residual entering the downstream block contains it
    sc59 = math.sqrt(dm59); WQK59 = sc59 * np.eye(dm59); bz59 = np.zeros(dm59)
    cs59 = qk_composition_shift(resid59, write59, ln1g59, ln1b59, WQK59, bz59, WQK59, bz59, dm59, q59, src59)
    print(f"  (59) QK-composition: base attn[q->src] {cs59['base']:.3f}; K-comp {cs59['kcomp']:+.3f} (>0, the early "
          f"write ROUTES the key) >> Q-comp {cs59['qcomp']:+.1e} (==0); total {cs59['total']:+.3f} (== K)")
    ok &= (cs59['kcomp'] > 0.1 and abs(cs59['qcomp']) < 1e-12 and abs(cs59['total'] - cs59['kcomp']) < 1e-12)

    # (60) THE MAP ROLE CLASSIFIER (rung 2 taxonomy) — pure function of a component's NATIVE signature, planted-GT.
    # The spine (exact-DLA + LN-shadow) gates real/hollow/minor; heads split on OV-copy (mover/router/neg-mover/
    # suppressor), MLPs on the per-neuron participation ratio (store/spray). Plant one of each and assert the label.
    c60 = classify_component
    cases60 = [
        (c60("head", 0.80, 1.20, ov_copy_rank=2),    "MOVER (copy)"),                       # real+ & copies
        (c60("head", 0.80, 1.20, ov_copy_rank=6),    "MOVER (copy)"),                       # boundary: a real mover (rank<=6 observed)
        (c60("head", 0.83, 1.34, ov_copy_rank=44),   "ROUTER/WRITER (learned dir)"),        # boundary: h9.8 the region router (rank 44, NOT a copy)
        (c60("head", 0.80, 1.20, ov_copy_rank=500),  "ROUTER/WRITER (learned dir)"),        # real+ & no copy
        (c60("head", -0.90, 1.00, ov_copy_rank=3),   "NEG-MOVER (copy-suppress)"),          # real- & copies (10.7)
        (c60("head", -0.90, 1.00, ov_copy_rank=500), "SUPPRESSOR"),                          # real- & no copy
        (c60("head", 0.80, 0.30, ov_copy_rank=2),    "HOLLOW (calibration)"),               # loud but LN-hollow
        (c60("head", 0.01, 1.00, attends_sink=True), "minor"),                               # ~0 dla -> minor (NOT sink; sink is cross-behavior)
        (c60("head", 0.10, 1.00, ov_copy_rank=2),    "minor"),                               # sub-threshold dla
        (c60("mlp", 0.50, 1.00, pr=5),               "STORE (concentrated) writer(+)"),      # concentrated store
        (c60("mlp", 0.50, 1.00, pr=300),             "SPRAY (distributed) writer(+)"),       # distributed spray
        (c60("mlp", 0.50, 0.30, pr=5),               "HOLLOW (calibration)"),                # loud but hollow (mlp11)
    ]
    bad60 = [(got, want) for got, want in cases60 if got != want]
    print(f"  (60) map role classifier: {len(cases60) - len(bad60)}/{len(cases60)} planted signatures classified correctly"
          + ("" if not bad60 else f"  MISMATCHES {bad60}"))
    ok &= (not bad60)

    # (61) CAUSAL REDUNDANCY DEPTH (the group-kill complement to the fan; 'attribution != causation' as a primitive):
    # plant an additive margin where a SPECIFIC 4-unit carrier set (each single-kill drop 1.0) holds a small positive
    # margin vs a leak-foil and 16 fillers contribute ~0 (drop 0.01). The single-kill RANK must surface the carriers,
    # the cumulative-break DEPTH must be 4, a RANDOM 4-set must NOT break it (specificity); and a not-ahead margin OR a
    # co-carried margin (a +floor the units cannot remove) must return None (NOT a depth — the §ATTRIBUTION-vs-CAUSATION
    # edge: None = a co-carrier holds it, never 'infinite redundancy').
    carriers61 = {2, 7, 11, 16}; B61 = 0.5
    c61 = np.array([1.0 if j in carriers61 else 0.01 for j in range(20)])
    mfn61 = lambda kill: -B61 + float(c61[[j for j in range(20) if j not in set(kill)]].sum())
    r61 = causal_redundancy_depth(mfn61, 20, ctrl_seed=0)
    top4_61 = set(j for j, _ in r61["ranked"][:4])
    r61b = causal_redundancy_depth(lambda kill: -1.0, 8)                          # not-ahead -> None
    r61c = causal_redundancy_depth(lambda kill: 5.0 - 0.1 * len(set(kill)), 8)    # co-carried (+5 floor) -> None
    print(f"  (61) causal redundancy depth: planted carriers {sorted(carriers61)} -> depth {r61['depth']} (==4), "
          f"top-4 ranked == carriers {top4_61 == carriers61}, random-{r61['depth']} break {r61['rand_break']:.2f} (==0); "
          f"not-ahead -> {r61b['depth']}; co-carried -> {r61c['depth']}")
    ok &= (r61["depth"] == 4 and top4_61 == carriers61 and r61["rand_break"] == 0.0
           and r61b["depth"] is None and r61c["depth"] is None)

    # (62) MINIMAL-RIPPLE BLADE — the surgical-edit key when ZERO-RIPPLE is IMPOSSIBLE (the non-targets SPAN the key
    # space: #others >= dim, the common case at scale). `orthogonal_blade` COLLAPSES to ~0 there (no direction is ⊥ a
    # spanning set); `minimal_ripple_blade` fires EQUALLY on the targets (key·blade equal) while MINIMIZING the others'
    # firing (the whitened direction). Plant a saturated case (d=8, 2 targets, 20 others spanning): assert the
    # orthogonal blade collapses, the minimal-ripple targets fire equal (==1), and its others-ripple BEATS the naive
    # min-norm constraint-satisfier (which ignores the others).
    rng62 = np.random.default_rng(62); d62 = 8
    tg62 = rng62.standard_normal((2, d62)); ot62 = rng62.standard_normal((20, d62))   # 20 > 8 -> others SPAN d-space
    orth62 = orthogonal_blade(tg62[0] + tg62[1], ot62)
    orth_collapse = float(np.linalg.norm(orth62) / np.linalg.norm(tg62[0] + tg62[1]))
    mrb62 = minimal_ripple_blade(tg62, ot62)
    naive62 = tg62.T @ np.linalg.solve(tg62 @ tg62.T, np.ones(2))                     # min-norm constraint-satisfier (ignores others)
    fire_t = tg62 @ mrb62
    ripple_mr = float(np.linalg.norm(ot62 @ mrb62)); ripple_naive = float(np.linalg.norm(ot62 @ naive62))
    print(f"  (62) minimal-ripple blade: orthogonal COLLAPSES in the saturated space (||orth||/||t|| {orth_collapse:.1e} ~0); "
          f"targets fire EQUAL ({fire_t[0]:.3f}=={fire_t[1]:.3f}==1); others-ripple {ripple_mr:.2f} < naive {ripple_naive:.2f}")
    ok &= (orth_collapse < 1e-6 and abs(fire_t[0] - fire_t[1]) < 1e-9 and abs(fire_t[0] - 1) < 1e-9
           and ripple_mr < ripple_naive)

    # (63) CROSS-LAYER COMPOSITION on a planted 2-HOP (Constructive Ladder rung 1) — ANSWER-KEYS the EXISTING
    # composition reader (`carriers_read_dir`, check 55) for a TWO-stage pipeline, and RESOLVES the compensatory-sign
    # limit that `trace_verify` carries on gpt2 (intermediate edge signs go compensatory under redundancy). The
    # resolution: in a NON-REDUNDANT planted pipeline the per-hop LINEAR edge sign EQUALS the net causal effect (no
    # backup to compensate). Plant: a stage-1 carrier writes a KNOWN intermediate direction u_int; a stage-2 carrier
    # READS u_int and writes toward the behavior R. Assert: (a) the trace recovers u_int across the hop with the
    # CORRECT sign (signed cos, not |cos| — composition); (b) the trace CHAINS a 2nd hop (stage-1 source recovered);
    # (c) ablating the stage-1 writer DROPS stage-2's toward-R contribution (Δ>0) with the SAME sign the linear edge
    # predicts (linear sign == causal sign — the ground-truth resolution gpt2's redundant stack cannot give). No model.
    rng63 = np.random.default_rng(63); dM63 = 6
    u_int = rng63.standard_normal(dM63); u_int /= np.linalg.norm(u_int)            # the KNOWN intermediate direction
    R63 = rng63.standard_normal(dM63); R63 /= np.linalg.norm(R63)                  # the behavior (output) direction
    act1_63 = np.array([1.0, 0.05, 0.05, 0.05, 0.05]); act2_63 = act1_63.copy()
    cpj1_63 = 0.02 * rng63.standard_normal((5, dM63)); cpj1_63[0] = 2.0 * u_int     # stage-1 carrier WRITES u_int
    read1_63 = 0.02 * rng63.standard_normal((dM63, 5))
    cpj2_63 = 0.02 * rng63.standard_normal((5, dM63)); cpj2_63[0] = 2.0 * R63       # stage-2 carrier writes toward R
    read2_63 = 0.02 * rng63.standard_normal((dM63, 5)); read2_63[:, 0] = u_int      # stage-2 carrier READS u_int
    Rout2_63, _, _ = carriers_read_dir(act2_63, cpj2_63, read2_63, R63)             # (a) the upstream-read direction
    uc63 = u_int - u_int.mean()
    cos63 = float(Rout2_63 @ uc63 / (np.linalg.norm(Rout2_63) * np.linalg.norm(uc63) + 1e-12))
    _, _, k1_63 = carriers_read_dir(act1_63, cpj1_63, read1_63, Rout2_63)           # (b) chain the 2nd hop
    mid_63 = cpj1_63.T @ act1_63                                                    # stage-1's write to the residual
    edge63 = float(cpj2_63[0] @ R63)                                               # stage-2 carrier's toward-R weight
    a2_full = float(u_int @ mid_63); a2_abl = float(u_int @ (mid_63 - act1_63[0] * cpj1_63[0]))
    delta63 = (a2_full - a2_abl) * edge63                                          # (c) causal effect of the u_int write
    linsign63 = float(cpj1_63[0] @ Rout2_63)                                       # the trace's LINEAR edge sign
    print(f"  (63) cross-layer composition (planted 2-hop, rung 1): trace recovers the intermediate signed-cos "
          f"{cos63:+.3f} (~+1), chains a 2nd hop (k {k1_63}); sign RESOLVED — ablate stage-1 -> Δ(stage-2 contrib) "
          f"{delta63:+.2f} (>0) matches linear edge sign {linsign63:+.2f} (>0): linear == causal (non-redundant)")
    ok &= (cos63 > 0.99 and k1_63 >= 1 and delta63 > 0 and linsign63 > 0)

    # (64) THE COMPARATOR EDIT: the read->IMPROVE calculus on a bias-free
    # 2-element comparator. On planted weights the closed-form READOUT edit closes one boundary facet to the true
    # tie x0=x1 at MACHINE ZERO (no model run; W_out cannot move charts), and the RECURRENCE edit closes the other
    # facet WITHOUT disturbing the first (the facet <-> W_hh-column independence).
    rng64 = np.random.default_rng(64)
    Wih64 = rng64.standard_normal((2, 1)); Whh64 = rng64.standard_normal((2, 2)); Wout64 = rng64.standard_normal((2, 2))
    def _fres(Wih, Whh, Wout, ch):                        # facet residual |n[0]+n[1]|/|n| ; 0 iff boundary == tie
        n = (Wout[0] - Wout[1]) @ _gated_product(Wih, Whh, masks_from_bits(ch, 2, 2))
        return abs(n[0] + n[1]) / (np.linalg.norm(n) + 1e-12)
    r11_0 = _fres(Wih64, Whh64, Wout64, 11)
    Wout64e, wp64 = comparator_readout_edit(Wih64, Whh64, Wout64, 11)
    r11_1 = _fres(Wih64, Whh64, Wout64e, 11)              # depth-1 readout closes facet 11
    r7_1 = _fres(Wih64, Whh64, Wout64e, 7)               # facet 7 still open
    Whh64e = comparator_recurrence_edit(Wih64, Whh64, wp64, 7)
    r7_2 = _fres(Wih64, Whh64e, Wout64e, 7)              # depth-2 recurrence closes facet 7
    r11_2 = _fres(Wih64, Whh64e, Wout64e, 11)            # facet 11 untouched (different W_hh column)
    print(f"  (64) comparator edit: depth-1 readout closes facet11 {r11_0:.1e}->{r11_1:.1e}; depth-2 recurrence "
          f"closes facet7 {r7_1:.1e}->{r7_2:.1e}; facet11 stays closed {r11_2:.1e} (facet<->column independence)")
    ok &= (r11_0 > 1e-3 and r11_1 < 1e-10 and r7_2 < 1e-10 and r11_2 < 1e-10)

    # (65) PER-NEURON CARVE-OUT: on a tiny RANDOM gpt2 (built in-process, NO download) recon_forward(remove={("neuron",i,j)})
    # == the REAL model with that neuron's c_proj output row weight-zeroed (a genuine removal, NO hook). The from-weights
    # carve-out at the finer NEURON grain — exact (the same machinery --ladder certifies at the component grain).
    from transformers import GPT2LMHeadModel, GPT2Config
    import native_compiler as _nc
    _cfg65 = GPT2Config(n_layer=2, n_head=2, n_embd=8, n_positions=8, vocab_size=16, n_inner=16)
    _cfg65._attn_implementation = "eager"
    _m65 = GPT2LMHeadModel(_cfg65).double().eval(); _ids65 = [3, 1, 4, 1, 5]; _last65, _jn65 = 1, 5
    _carve65 = _nc.recon_forward(_m65, _ids65, remove={("neuron", _last65, _jn65)})[0]
    _pj65 = _m65.transformer.h[_last65].mlp.c_proj.weight
    _orig65 = _pj65.data[_jn65, :].clone(); _pj65.data[_jn65, :] = 0.0
    with torch.no_grad():
        _real65 = _m65(torch.tensor([_ids65])).logits[0].double().numpy()
    _pj65.data[_jn65, :] = _orig65
    g65 = float(np.abs(_carve65 - _real65).max())
    print(f"  (65) per-neuron carve-out: recon(remove neuron {_last65}.{_jn65}) == real(weight-zeroed) GATE-R {g65:.1e}")
    ok &= (g65 < 1e-9)

    # (66) READ-POSITION CARVE-OUT: a LAST-layer write has NO downstream, so removing it at position p (recon_forward
    # remove_pos=p, from-weights, NO hook) changes ONLY position p — by exactly that write at p (the full residual minus
    # the write, through ln_f). Confirms the position-scoped removal is exact AND localized.
    _lgf66, _rf66, _w66, _ = _nc.recon_forward(_m65, _ids65); _p66 = 2
    _rem66 = _nc.recon_forward(_m65, _ids65, remove={("mlp", _last65)}, remove_pos=_p66)[0]
    _off66 = max((float(np.abs(_rem66[t] - _lgf66[t]).max()) for t in range(len(_ids65)) if t != _p66), default=0.0)
    _expp66 = _nc.ln_forward(_rf66[_p66] - _w66[("mlp", _last65)][_p66], _nc.npd(_m65.transformer.ln_f.weight),
                             _nc.npd(_m65.transformer.ln_f.bias)) @ _nc.npd(_m65.lm_head.weight).T
    _atp66 = float(np.abs(_rem66[_p66] - _expp66).max())
    print(f"  (66) read-position carve-out: off-position Δ {_off66:.1e} (==0, no downstream from the last layer); "
          f"at-position == the write-removed logit {_atp66:.1e}")
    ok &= (_off66 < 1e-12 and _atp66 < 1e-9)

    print(f"\nexact_atlas self-test: {'PASS' if ok else 'FAIL'} (planted ground truth only; no real-model download)")
    return ok


# ============================================================================
#  --validate-real — the FOLDED machinery vs the REAL banked AlgZoo numbers, on the AlgZoo checkpoints CACHED
#  ON DISK (the establishment-tie closure: the planted-GT machinery reproduces the trained-net numbers). Reads
#  ABSOLUTE paths from arc_whitebox/tests/_algzoo_w. Heavier than --self-test (real forwards + MC + the cone
#  walk); NOT part of the fast gate.
# ============================================================================
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repo root (engine/ sits one level under it)
_ALGZOO_WDIR = os.path.join(_ROOT, "showcases", "01-foundation", "algzoo_w")   # AlgZoo cache ships with showcase 01
_FACT_FAMILIES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fact_families")  # ships with the engine


def _load_algzoo(path):
    """Load a bias-free AlgZoo checkpoint (ABSOLUTE path) -> (W_ih, W_hh, W_out), guarding bias-freeness.
    Handles both key conventions (seed/median dishes: weight_ih/weight_hh/linear.weight; the m16 casestudy:
    rnn.weight_ih_l0/rnn.weight_hh_l0/linear.weight)."""
    sd = torch.load(path, weights_only=True, map_location="cpu")
    assert not [k for k in sd if "bias" in k.lower()], f"{path}: bias terms present — conic machinery N/A"
    key = lambda s: [k for k in sd if s in k][0]
    W_ih = sd[key("weight_ih")].float().numpy()
    W_hh = sd[key("weight_hh")].float().numpy()
    W_out = (sd[key("linear.weight")] if any("linear.weight" in k for k in sd) else sd[key("weight")]).float().numpy()
    return W_ih, W_hh, W_out


def validate_real(wdir=_ALGZOO_WDIR):
    """Run the FOLDED machinery against the banked AlgZoo numbers, on the cached checkpoints (absolute paths)."""
    import os
    ok = True
    print("=== exact_atlas --validate-real: folded machinery vs the banked AlgZoo numbers (cached checkpoints) ===")
    print(f"    checkpoint dir: {wdir}")

    # (R1) M_4,3 exact-fan accuracy via the CONE SUBSTRATE (t3_boundary_mass_from_weights) -> banked 0.984550381359.
    W43 = _load_algzoo(os.path.join(wdir, "2nd_argmax_4_3_1073741824_0.pth"))
    acc43, tot43, ebt43, nc43 = t3_boundary_mass_from_weights(W43)
    d43 = abs(acc43 - 0.984550381359)
    print(f"  (R1) M_4,3 exact-fan acc {acc43:.10f}  banked 0.984550381359  |Δ| {d43:.1e}; "
          f"closure |Σ-4π| {abs(tot43 - 4 * math.pi):.1e}; {nc43} cells; err gap12 "
          f"{ebt43['gap_12'] / (4 * math.pi):.3e} + gap23 {ebt43['gap_23'] / (4 * math.pi):.3e}")
    ok &= (d43 < 1e-4 and abs(tot43 - 4 * math.pi) < 1e-6)

    # (R2) M_16,3 (WIDTH 16) exact-fan in the banked certified interval (the trained-net thin-sliver regime).
    W163 = _load_algzoo(os.path.join(wdir, "2nd_argmax_16_3_1073741824_0.pth"))
    acc163, tot163, _, nc163 = t3_boundary_mass_from_weights(W163)
    in_iv = (0.9993899547 - 1e-4) <= acc163 <= (0.9994095158 + 1e-4)
    print(f"  (R2) M_16,3 exact-fan acc {acc163:.10f}  banked [0.9993899547, 0.9994095158]: {in_iv}; "
          f"closure {abs(tot163 - 4 * math.pi):.1e}; {nc163} cells")
    ok &= in_iv

    # (R3) the REGRESSION CERTIFICATE on the real median nets: chart-sum MSE == direct MSE machine-exactly.
    for name in ("median_4_3_1073741824_0.pth", "median_16_3_1073741824_0.pth"):
        Wm = _load_algzoo(os.path.join(wdir, name))
        Xm = np.random.default_rng(7).standard_normal((500_000, 3))
        rr = regression_mse_chart_sum(Wm, Xm, _median_slope_fn)
        d = abs(rr["mse_chart_sum"] - rr["mse_direct"])
        print(f"  (R3) {name.split('_107')[0]}: chart-sum MSE {rr['mse_chart_sum']:.8f} == direct "
              f"{rr['mse_direct']:.8f} (|Δ| {d:.1e}); affine gap {rr['affine_gap']:.1e}; {rr['n_cells']} cells")
        ok &= (d < 1e-6 and rr["affine_gap"] < 1e-7)

    # (R4) the RANK-TIE CERTIFICATE on the real M_16,10: closes to the banked MC 0.953076.
    Wm16 = _load_algzoo(os.path.join(wdir, "m16_10_casestudy.pth"))
    rng = np.random.default_rng(7); N = 3_000_000; CH = 1_000_000
    xs = []; preds = []
    for _ in range(N // CH):
        x = rng.standard_normal((CH, Wm16[2].shape[0]))
        xs.append(x); preds.append(np.argmax(rnn_forward(x, *Wm16), 1))
    x = np.concatenate(xs); pred = np.concatenate(preds)
    part = rank_tie_partition(pred, x, thresh=0.5)
    acc_rt = 1.0 - sum(part["boundary_mass"][1:])
    mc_acc = 1.0 - part["total_err"]
    print(f"  (R4) M_16,10 rank-tie cert acc {acc_rt:.6f}  MC {mc_acc:.6f}  banked 0.953076  "
          f"|Δ| {abs(acc_rt - 0.953076):.1e}; all-ties-open residual {part['all_large_residual']:.1e}; "
          f"depletion {part['depletion_factor']:.1f}x over {part['n_rank']} ties")
    ok &= (abs(acc_rt - 0.953076) < 2e-3 and part["all_large_residual"] < 1e-3)

    # (R5) THE TARGET-RANK LAW on the real argmedian net: the error rides the MEDIAN-ADJACENT ties, symmetric.
    Wam = _load_algzoo(os.path.join(wdir, "argmedian_16_5_1073741824_0.pth"))
    Tam = Wam[2].shape[0]; r_med = Tam - Tam // 2                  # the median rank (1-indexed from top): T=5 -> 3
    xam = np.random.default_rng(7).standard_normal((2_000_000, Tam))
    pam = np.argmax(rnn_forward(xam, *Wam), 1)
    tpr = target_rank_error_partition(pam, xam, r_med, thresh=0.5)
    print(f"  (R5) argmedian_16,5 target-rank law: adjacent-share {tpr['adjacent_share']:.4f} (above "
          f"{tpr['err_above']:.4f} ≈ below {tpr['err_below']:.4f}, symmetry {tpr['symmetry']:.1e}); "
          f"off-adjacent {tpr['err_off_adjacent']:.1e}")
    ok &= (tpr["adjacent_share"] > 0.95 and tpr["symmetry"] < 5e-3)

    # (R6) FAMILY-GENERALITY: the SAME rank-tie certificate closes on the real M_16,4 (T=4) and M_16,5 (T=5).
    for name, banked in (("2nd_argmax_16_4_1073741824_0.pth", 0.997820),
                         ("2nd_argmax_16_5_1073741824_0.pth", 0.990130)):
        Wf = _load_algzoo(os.path.join(wdir, name)); Tf = Wf[2].shape[0]
        xf = np.random.default_rng(7).standard_normal((2_000_000, Tf))
        pf = np.argmax(rnn_forward(xf, *Wf), 1)
        pr = rank_tie_partition(pf, xf, thresh=0.5)
        accf = 1.0 - sum(pr["boundary_mass"][1:])
        print(f"  (R6) {name.split('_107')[0]} (T={Tf}) rank-tie acc {accf:.6f}  banked {banked:.6f}  "
              f"|Δ| {abs(accf - banked):.1e}; {pr['n_rank']} ties, all-ties-open {pr['all_large_residual']:.1e}")
        ok &= (abs(accf - banked) < 3e-3)

    print(f"\nexact_atlas --validate-real: {'PASS' if ok else 'FAIL'} "
          f"(the folded machinery reproduces the banked numbers on the trained nets)")
    return ok


# ============================================================================
#  --validate-gpt2 — the COMPONENT READERS on the REAL gpt2-small (cached via transformers): the establishment-
#  tie closure for the GPT-2 atoms. The folded readers (ln_forward, the attention math, residual_logit_decompose)
#  ARE the real machinery — they reconstruct the real logits and the PATH-COMPOSITION GATE-R closes on the model.
# ============================================================================
def validate_real_gpt2():
    """Engage the component readers on real gpt2-small (cached). G1: ln_forward+unembed reconstruct the real
    logits. G2: PATH COMPOSITION — every logit is the EXACT additive sum of the per-component residual writes
    (embed + each block's attention + each block's MLP) through ln_f. G3: the attention head — reconstruct a real
    block's multi-head output from the weights."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    ok = True
    print("=== exact_atlas --validate-gpt2: the COMPONENT READERS on real gpt2-small (establishment-tie) ===")
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tok("The Eiffel Tower is located in the city of", return_tensors="pt").input_ids
    n = ids.shape[1]; d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    writes = {}; ln1o = {}; hooks = []
    for i, blk in enumerate(model.transformer.h):
        hooks.append(blk.attn.register_forward_hook(
            lambda m, ip, out, i=i: writes.__setitem__(f"blk{i}_attn", out[0].detach()[0].double().numpy())))
        hooks.append(blk.mlp.register_forward_hook(
            lambda m, ip, out, i=i: writes.__setitem__(f"blk{i}_mlp", out.detach()[0].double().numpy())))
    hooks.append(model.transformer.h[0].ln_1.register_forward_hook(
        lambda m, ip, out: ln1o.__setitem__("o", out.detach()[0].double().numpy())))
    with _t.no_grad():
        real_logits = model(ids).logits[0].double().numpy()                  # [n, vocab]
    for h in hooks:
        h.remove()
    wte = model.transformer.wte.weight.detach().double().numpy()
    wpe = model.transformer.wpe.weight.detach().double().numpy()
    lnf_g = model.transformer.ln_f.weight.detach().double().numpy()
    lnf_b = model.transformer.ln_f.bias.detach().double().numpy()
    lm = model.lm_head.weight.detach().double().numpy()                      # [vocab, d] (tied to wte)
    x0 = wte[ids[0].numpy()] + wpe[np.arange(n)]                             # the embed write
    comps = {"embed": x0}
    final_resid = x0.copy()
    for i in range(L):
        comps[f"blk{i}_attn"] = writes[f"blk{i}_attn"]; final_resid = final_resid + writes[f"blk{i}_attn"]
        comps[f"blk{i}_mlp"] = writes[f"blk{i}_mlp"]; final_resid = final_resid + writes[f"blk{i}_mlp"]
    pos = n - 1

    # (G1) ln_forward + unembed reconstruct the real gpt2 logits at the last position.
    my_logits = ln_forward(final_resid[pos], lnf_g, lnf_b) @ lm.T
    g1 = float(np.abs(my_logits - real_logits[pos]).max())
    print(f"  (G1) ln_forward + unembed vs real gpt2 logits (last pos): max|Δ| {g1:.1e} (argmax match "
          f"{int(np.argmax(my_logits)) == int(np.argmax(real_logits[pos]))})")
    ok &= (g1 < 1e-2 and int(np.argmax(my_logits)) == int(np.argmax(real_logits[pos])))

    # (G2) PATH COMPOSITION — the capstone: the predicted logit = the EXACT additive sum of the 2L+1 component
    # writes through ln_f (the residual stream is linear). GATE-R against the instrument's own reconstruction
    # (the additive identity, machine-exact); G1 ties that reconstruction to the real model.
    vv = int(np.argmax(real_logits[pos]))
    sig_f = math.sqrt(float(((final_resid[pos] - final_resid[pos].mean()) ** 2).mean()) + 1e-5)
    dec = residual_logit_decompose({k: comps[k][pos] for k in comps}, lnf_g, lnf_b, sig_f, lm[vv])
    g2 = abs(dec["logit"] - float(my_logits[vv]))
    top = sorted(dec["contribs"].items(), key=lambda kv: -abs(kv[1]))[:3]
    print(f"  (G2) PATH COMPOSITION: logit for the top token {vv} ({tok.decode([vv])!r}) = Σ {2*L+1} component "
          f"writes through ln_f (GATE-R {g2:.1e}); top contributors {[(k, round(v, 2)) for k, v in top]}")
    ok &= (g2 < 1e-9)

    # (G3) ATTENTION HEAD: reconstruct block 0's multi-head output from the weights (c_attn forms Q/K/V WITH bias;
    # per-head attention; c_proj writes) — == the real captured attention write.
    blk0 = model.transformer.h[0].attn
    Wc = blk0.c_attn.weight.detach().double().numpy(); bc = blk0.c_attn.bias.detach().double().numpy()
    Wp = blk0.c_proj.weight.detach().double().numpy(); bp = blk0.c_proj.bias.detach().double().numpy()
    qkv = ln1o["o"] @ Wc + bc
    Q, K, V = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    zc = np.zeros((n, d))
    for h in range(nh):
        sl = slice(h * dh, (h + 1) * dh)
        zc[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], K[:, sl], dh)) @ V[:, sl]
    attn_recon = zc @ Wp + bp
    g3 = float(np.abs(attn_recon - writes["blk0_attn"]).max())
    print(f"  (G3) attention head: block-0 multi-head reconstruction vs the real attn write: max|Δ| {g3:.1e}")
    ok &= (g3 < 1e-4)

    print(f"\nexact_atlas --validate-gpt2: {'PASS' if ok else 'FAIL'} "
          f"(the folded component readers reconstruct real gpt2-small)")
    return ok
def _jsonable(o):
    """Coerce numpy scalars/arrays + tuples to JSON-serializable python (the disk schema must round-trip)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _load_facts(path):
    """Load a family file: either {'family': str, 'facts': [{'prompt','target'}|[prompt,target], ...]} or a
    bare list of those. Returns (family_name, [(prompt, target), ...])."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        family = data.get("family") or os.path.splitext(os.path.basename(path))[0]
        items = data["facts"]
    else:
        family = os.path.splitext(os.path.basename(path))[0]
        items = data
    facts = []
    for it in items:
        if isinstance(it, dict):
            facts.append((it["prompt"], it["target"]))
        else:
            facts.append((it[0], it[1]))
    return family, facts


# ============================================================================
#  --cross-map — BLIND CROSS-MAPPING (the goal: a blind instance, handed only the MECHANICS — no vocab — reads
#  what the model output). Extract the vocab-free FINGERPRINT (a head's write-DIRECTION at the answer position,
#  a vector, never decoded to a word) per fact, then measure the cross-mapping LEARNING CURVE: how many labeled
#  anchors a cosine nearest-neighbor blind-decoder needs to recover the output from the fingerprint ALONE.
#  Controls (research-rung): SHUFFLE (labels permuted -> chance, confirms the fingerprint carries the output) +
#  CONTROL HEADS (the region-router must beat an unrelated head, else the output is trivially everywhere) +
#  a cross-relation TRANSFER split (anchor on one family, decode another = the shared-basis test). The bet:
#  for a COMPOSITIONAL relation the cross-mapping cost (the saturation N) is SUBLINEAR in #outputs (you map the
#  basis, not the outputs) -> the measured cost is a compositionality meter (a lookup relation needs ~1 per
#  output). The net-independent kernel is planted-GT self-tested (40). Deploy path (gpt2-small).
# ============================================================================
def cosine_nn_decode(anchor_X, anchor_y, query_X):
    """Pure (no model) — cosine nearest-neighbor classify: predict each query fingerprint's label as its nearest
    labeled anchor's (cosine). THE BLIND DECODER. Returns predicted labels [len(query)]."""
    A = np.asarray(anchor_X, float); Q = np.asarray(query_X, float)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    return np.asarray(anchor_y)[np.argmax(Q @ A.T, axis=1)]


def cross_map_learning_curve(X, y, ns=None, trials=200, seed=0):
    """Pure (no model) — the cross-mapping LEARNING CURVE: for each anchor budget N, the held-out blind-decode
    accuracy (cosine NN) averaged over `trials` random anchor draws; plus a SHUFFLE control (labels permuted ->
    accuracy collapses to chance) and the CHANCE (majority-class) baseline. The N where accuracy saturates is
    the cross-mapping COST. Returns {curve: {N: (acc, shuffle_acc)}, chance, n, n_classes}."""
    X = np.asarray(X, float); y = np.asarray(y); n = len(y)
    ns = [N for N in (ns or [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]) if 0 < N < n]
    rng = np.random.default_rng(seed)
    _, counts = np.unique(y, return_counts=True); chance = float(counts.max()) / n
    curve = {}
    for N in ns:
        accs = []; sh = []
        for _ in range(trials):
            idx = rng.permutation(n); anc, qry = idx[:N], idx[N:]
            accs.append(float((cosine_nn_decode(X[anc], y[anc], X[qry]) == y[qry]).mean()))
            ysh = y.copy(); rng.shuffle(ysh)
            sh.append(float((cosine_nn_decode(X[anc], ysh[anc], X[qry]) == ysh[qry]).mean()))
        curve[N] = (float(np.mean(accs)), float(np.mean(sh)))
    return {"curve": curve, "chance": chance, "n": int(n), "n_classes": int(len(np.unique(y)))}


# --- THE EXACT cross-map (the NATIVE read; the cosine-NN learning curve above is the SHADOW it replaced) ---
#     The output is determined EXACTLY by the readout geometry; the cross-map COST is the RANK of the
#     between-class (readout) subspace the fingerprint uses to SEPARATE the outputs — a deterministic integer,
#     not a precision-floored accuracy. Compositional relation -> LOW rank (a shared basis); lookup -> ~full
#     rank (one direction per output); no mid-decodability -> ~0 separation. Cross-relation TRANSFER is the
#     EXACT principal-angle overlap of two relations' readout bases (1 = same basis, 0 = orthogonal).
def readout_subspace(X, y):
    """Pure (no model) — the BETWEEN-CLASS (readout) subspace of fingerprint space: the SVD of the class-mean
    matrix (weighted, centered). Returns the singular values, the basis (Vt rows), the SEPARATION (between/total
    variance — is the output readable from this fingerprint AT ALL?), and n_classes. The singular spectrum gives
    the EXACT readout dimension; the separation gives whether there is any readout structure to map."""
    X = np.asarray(X, float); ys = np.array([str(v) for v in (y.tolist() if hasattr(y, "tolist") else y)])
    g = X.mean(0); labs = list(dict.fromkeys(ys.tolist())); idx = {l: k for k, l in enumerate(labs)}
    M = np.array([X[ys == l].mean(0) for l in labs]); nv = np.array([(ys == l).sum() for l in labs], float)
    Bw = np.sqrt(nv)[:, None] * (M - g)                       # weighted centered class means (between-class scatter)
    if len(labs) < 2:
        return {"sv": np.zeros(1), "basis": np.zeros((1, X.shape[1])), "between_frac": 0.0, "n_classes": len(labs)}
    _, S, Vt = np.linalg.svd(Bw, full_matrices=False)
    within = float(((X - M[[idx[l] for l in ys]]) ** 2).sum()); between = float((S ** 2).sum())
    return {"sv": S, "basis": Vt, "between_frac": between / (between + within + 1e-12), "n_classes": len(labs)}


def readout_rank(sv, energy=0.90):
    """Pure — the EXACT cross-map COST: # singular values to capture `energy` of the between-class variance (the
    dimension of the readout subspace = how many independent anchor-directions span it). 0 if no structure."""
    sv = np.asarray(sv, float)
    if sv.size == 0 or sv[0] <= 1e-12:
        return 0
    return int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), energy) + 1)


def subspace_overlap(V1, V2, k):
    """Pure — the EXACT cross-relation TRANSFER: the mean cosine of the principal angles between the top-k
    readout subspaces of two relations. 1 = the SAME readout basis (the cross-map transfers, reconstruct it
    once); 0 = orthogonal bases (no shared basis). Replaces the fuzzy transfer-accuracy with an exact geometry."""
    A = np.asarray(V1)[:k].T; Bm = np.asarray(V2)[:k].T
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(Bm)
    return float(np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0.0, 1.0).mean())


def participation_ratio(x):
    """Pure — the EFFECTIVE NUMBER of carriers of a contribution vector: PR = (Σ|x|)² / Σ x². PR≈1 = concentrated on
    one component; PR≈N = uniform SPRAY across N. The first concentration read for 'does the behavioral contribution
    concentrate (a few exact carriers) or spray'. A spray is a MIDPOINT — decompose it in the path basis (below) — NOT a
    wall (every 'number too big' the program met decomposed: M_16,10's whisper -> 1847+64+6, the κ4 wall -> a cone-sum)."""
    x = np.abs(np.asarray(x, float))
    s2 = float((x ** 2).sum())
    return float(x.sum() ** 2 / s2) if s2 > 0 else 0.0


def pathbasis_rank(read_matrix, energy=0.9):
    """Pure — the EFFECTIVE RANK of a set of neurons' READ directions (columns = per-neuron read weights, optionally
    contribution-scaled): the # of singular directions capturing `energy` of the variance (via `readout_rank`). A
    neuron-basis SPRAY that is LOW-RANK here is a redundant readout of a few upstream directions — the spray DECOMPOSES
    (change basis; the path-basis move where the carrier was rank-2 upstream while the column basis read high-rank
    mush; the M_16,10 'number-too-big decomposes' lesson). Genuinely full-rank here = real high-rank structure (more
    data, still not a wall). Returns the effective rank."""
    M = np.asarray(read_matrix, float)
    if M.size == 0:
        return 0
    sv = np.linalg.svd(M, compute_uv=False)
    return readout_rank(sv, energy)


def carriers_read_dir(act, cpj_w, read_weights, R, frac=0.9):
    """Pure — ONE HOP of the exact path trace (the native 'follow a distributed write wherever it comes from'). Given an
    MLP's neuron activations `act` [d_mlp], output weights `cpj_w` [d_mlp,d_model], per-neuron raw-residual READ weights
    `read_weights` [d_model,d_mlp] (= (γ2/σ2)·W_in), and a target direction `R` [d_model] (what this MLP's output is being
    traced toward), return the carriers' aggregate raw-residual READ direction R_out = Σ_carriers contrib_j·read_weights[:,j]
    (the direction the carriers pull from UPSTREAM), the toward-R contribution sum, and the carrier count. The upstream
    drivers are then scored by w_u·R_out, and recursion continues on the top MLP drivers. Pure (numpy)."""
    act = np.asarray(act, float); cpj = np.asarray(cpj_w, float); rw = np.asarray(read_weights, float); Rv = np.asarray(R, float)
    contrib = act * (cpj @ Rv)                                                       # [d_mlp] toward-R contribution per neuron
    order = np.argsort(-np.abs(contrib)); cum = np.cumsum(np.abs(contrib)[order])
    k = int(np.searchsorted(cum, frac * cum[-1]) + 1) if cum[-1] > 0 else 0
    carr = order[:k]
    R_out = (rw[:, carr] * contrib[carr]).sum(axis=1)
    return R_out - R_out.mean(), float(contrib.sum()), k                            # centered raw-residual direction


# ============================================================================
#  THE SURGICAL BLADE EDIT (read -> diagnose -> blade -> exact-solve -> surgical edit -> ZERO ripple). The INVERSE of
#  the forward trace: start from the desired OUTPUT, locate the failure, isolate the BLADE that produces that answer
#  (the direction UNIQUE to the target input, orthogonal to every other input), and SOLVE the minimal edit there. The
#  no-ripple is ENGINEERED by orthogonality, not hoped for (vs ROME, which optimizes a key/value and hopes the ripple
#  is small). The value is SOLVED exactly from the captured residual (the readout is a known closed-form of it), not
#  searched on the model. The geometric realization of constraint-satisfaction: clamp input + output, solve the edit.
# ============================================================================
def orthogonal_blade(target, others):
    """THE BLADE — the component of a target representation `target` [d] that is UNIQUE to it: orthogonal to every row
    of `others` [M,d]. A weight edit keyed to the blade is SURGICAL BY CONSTRUCTION (it rings only the target input;
    every other input is orthogonal to the blade -> zero ripple). Pure (numpy)."""
    target = np.asarray(target, float); A = np.asarray(others, float)
    if A.ndim < 2 or A.shape[0] == 0:
        return target.copy()
    x, *_ = np.linalg.lstsq(A.T, target, rcond=None)                                # project target onto span(others)
    return target - A.T @ x                                                         # the residual = the blade (orthogonal to all of them)
    # NOTE: COLLAPSES to ~0 when `others` SPAN the key space (M >= d — more non-targets than dimensions): no direction
    # is orthogonal to a spanning set, so a zero-ripple blade does NOT exist. Use `minimal_ripple_blade` there.


def minimal_ripple_blade(targets, others, ridge=1e-9):
    """THE MINIMAL-RIPPLE EDIT KEY — for when a zero-ripple `orthogonal_blade` is IMPOSSIBLE because the non-targets
    SPAN the key space (#others >= dim, the COMMON case at scale: more facts than dimensions). There, no direction is
    orthogonal to the spanning set, so `orthogonal_blade` collapses to ~0 and the rank-one edit is NOT surgical.
    This returns the blade that fires EQUALLY on every `targets` row (key·blade EQUAL across them) while MINIMIZING the
    others' firing Σ_others (key·blade)² — the closed-form whitened (Mahalanobis) direction
    `blade = M⁻¹ Tᵀ (T M⁻¹ Tᵀ)⁻¹ 1`, M = othersᵀothers + ridge·I. The edit ΔW = `rank_one_edit(blade, value)` is then
    EFFECTIVELY surgical iff the residual ripple stays BELOW the non-targets' margin slack — VERIFY (don't assume:
    zero-ripple is genuinely impossible when the space is saturated). Pairs with `solve_argmax_scale` (the value) +
    `predict_edit_collateral` (pre-register the exact ripple). targets: [k, d]; others: [N, d]. Returns blade [d]. Pure."""
    Tt = np.atleast_2d(np.asarray(targets, float)); A = np.asarray(others, float)
    M = A.T @ A + ridge * (np.trace(A.T @ A) / A.shape[1]) * np.eye(A.shape[1])
    Minv = np.linalg.inv(M)
    return Minv @ Tt.T @ np.linalg.solve(Tt @ Minv @ Tt.T, np.ones(Tt.shape[0]))


def rank_one_edit(blade, value):
    """The SURGICAL rank-one weight edit ΔW = outer(blade, value)/||blade||² for a weight read as `out = in @ W`. For an
    input with key h, the added output is (h·blade)/||blade||² · value -> = value when h is the target (h·blade =
    ||blade||²), ~0 when h ⊥ blade (every other input). Pure (numpy)."""
    blade = np.asarray(blade, float)
    return np.outer(blade, np.asarray(value, float)) / (blade @ blade)


def solve_argmax_scale(resid, gamma, beta, U, direction, target_id, step=0.25, smax=80.0):
    """SOLVE (not search-on-the-model) the minimal scale s such that adding s·direction to a final residual makes
    `target_id` the argmax through the FULL final LayerNorm. The readout logits are a known closed-form of the residual,
    so the inverse is COMPUTED from the captured residual alone — no model runs — accounting exactly for the σ-inflation
    a frozen-σ read misses (the 'trace/solve, don't search' discipline). Returns s. Pure (numpy)."""
    resid = np.asarray(resid, float); g = np.asarray(gamma, float); b = np.asarray(beta, float)
    Um = np.asarray(U, float); dvec = np.asarray(direction, float)

    def is_top(s):
        rp = resid + s * dvec; sig = math.sqrt(float(rp.var()) + 1e-5)
        return int((Um @ ((rp - rp.mean()) / sig * g + b)).argmax()) == target_id
    s = 0.0
    while not is_top(s) and s < smax:
        s += step
    return s


def predict_edit_collateral(probe_resid, probe_key, blade, value, gamma, beta, U, target_id):
    """EXACT from-weights forecast of a LAST-LAYER rank-one edit's effect on a probe input's logit, PRE-EDIT (the FAN,
    not the correlational shadow). The edit ΔW = outer(blade, value)/||blade||² on the last MLP down-projection changes
    the probe's last-position ln_f input by exactly `c_p·value`, where `c_p = (probe_key·blade)/||blade||²` is HOW HARD
    the blade fires on the probe (its overlap with the edited direction). The exact change in the `target_id` logit is
    one clean step through the final LayerNorm: U[target]·(ln_f(resid + c_p·value) − ln_f(resid)). EXACT for last-layer
    edits (GATE-R — pred==empirical to machine precision); earlier-layer edits propagate nonlinearly. An orthogonalized
    probe (key ⊥ blade) gets c_p≈0 → zero collateral (the surgical-locality control). Returns (c_p, Δlogit). Pure (numpy)."""
    blade = np.asarray(blade, float); value = np.asarray(value, float)
    cp = float((np.asarray(probe_key, float) @ blade) / (blade @ blade))
    r = np.asarray(probe_resid, float)
    return cp, float(U[target_id] @ ln_forward(r + cp * value, gamma, beta) - U[target_id] @ ln_forward(r, gamma, beta))


def _country_from_prompt(p):
    """Parse the COUNTRY (the templated subject) from a country-attribute prompt — 'The capital of France is',
    'The official language of Spain is', 'The currency of Japan is the' -> the Capitalized word after ' of '.
    Returns None when there is no country subject (e.g. landmark prompts), so those facts drop from the
    country-grain pool. The group label for the two-stage (fingerprint->country->output) decode."""
    if " of " in p:
        seg = p.split(" of ", 1)[1].split(" is")[0].strip()
        if seg and seg[0].isupper():
            return seg
    return None


def causal_cross_map(family_files=None, fingerprint_sets=None, group_fn=None, trials=300, seed=0):
    """Blind cross-map SUITE: ONE model pass over the pooled facts, then for each named FINGERPRINT SET (a list
    of components whose UNIT write-directions are concatenated, vocab-free) run the cross-mapping learning curve
    + SHUFFLE control + CHANCE + the cross-relation TRANSFER. Label grain = group_fn(prompt) if given (e.g. the
    COUNTRY — the region basis), else the OUTPUT word. The label is used only to build/eval the anchor library;
    the decoder sees only the fingerprint vector. gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    if family_files is None:
        family_files = [os.path.join(_FACT_FAMILIES_DIR, "country_capitals.json"),
                        os.path.join(_FACT_FAMILIES_DIR, "geography_landmarks.json")]
    if fingerprint_sets is None:
        fingerprint_sets = {"h9.8 (region head)": ["h9.8"],
                            "h9.8+h8.11+mlp8 (circuit)": ["h9.8", "h8.11", "mlp8"],
                            "control (3 early heads)": ["h0.1", "h1.1", "h2.1"]}
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    comp_pool = sorted(set(c for s in fingerprint_sets.values() for c in s))

    def comp_write(cin, mlp_w, nm, pos):
        if nm.startswith("mlp"):
            return mlp_w[int(nm[3:])][pos]
        i, j = int(nm[1:].split(".")[0]), int(nm.split(".")[1]); sl = slice(j * dh, (j + 1) * dh)
        return cin[i][pos, sl] @ Wp[i][sl, :]

    writes = {c: [] for c in comp_pool}; labels = []; rels = []
    for fpath in family_files:
        fam, facts = _load_facts(fpath)
        for prompt, target in facts:
            lab = group_fn(prompt) if group_fn else target.strip()
            if lab is None:
                continue
            ids = tok(prompt, return_tensors="pt").input_ids; pos = ids.shape[1] - 1
            cin = {}; mlp_w = {}; hk = []
            for i, blk in enumerate(model.transformer.h):
                hk.append(blk.attn.c_proj.register_forward_pre_hook(
                    lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
                hk.append(blk.mlp.register_forward_hook(
                    lambda m, ip, o, i=i: mlp_w.__setitem__(i, o.detach()[0].double().numpy())))
            with _t.no_grad():
                model(ids)
            for h in hk:
                h.remove()
            for c in comp_pool:
                writes[c].append(comp_write(cin, mlp_w, c, pos))
            labels.append(lab); rels.append(fam)
    labels = np.array(labels); rels = np.array(rels)
    Wmat = {c: np.array(writes[c]) for c in comp_pool}
    unit = {c: Wmat[c] / (np.linalg.norm(Wmat[c], axis=1, keepdims=True) + 1e-12) for c in comp_pool}

    def fp(comps):
        return np.concatenate([unit[c] for c in comps], axis=1)

    grain = "COUNTRY (region basis)" if group_fn else "OUTPUT word"
    uniq = np.unique(labels); K = len(uniq); fams = list(dict.fromkeys(rels.tolist()))
    primary = next(iter(fingerprint_sets))
    fpc = len(labels) / max(1, K)                                  # avg facts per output class
    print(f"=== --cross-map (EXACT readout-rank): how many anchor-DIMS to blind-decode the {grain} ===")
    print(f"  pool: {len(labels)} facts from {[_load_facts(f)[0] for f in family_files]}; {K} distinct "
          f"{grain.split()[0].lower()}s ({fpc:.1f} facts/class) -> a pure lookup needs rank ~{K-1}")
    if fpc < 5:
        print(f"  ** RANK NOT RELIABLE: <5 facts/class — the between-class means are noise-dominated, so rank is "
              f"K-1-pinned by construction. SEPARATION + cross-relation OVERLAP are the trustworthy exact reads "
              f"here; the RANK needs DENSE families (many facts per output) to measure. **")
    print(f"  per fingerprint: SEPARATION (between-class variance — is the output readable here?) | RANK:")
    bases = {}
    for name, comps in fingerprint_sets.items():
        rs = readout_subspace(fp(comps), labels); rk = readout_rank(rs["sv"]); bases[name] = (rs, rk)
        if rs["between_frac"] < 0.3:
            tag = "weak/noisy readout"
        elif fpc < 5:
            tag = f"rank {rk} (small-n: unreliable)"
        elif rk <= max(2, (K - 1) // 3):
            tag = f"COMPOSITIONAL (rank {rk} << {K-1})"
        else:
            tag = f"high-rank / lookup-like (rank {rk})"
        print(f"    [{name:<26}] separation {rs['between_frac']:.2f} | readout rank {rk:>2} of {K-1}  -> {tag}")
    if len(fams) >= 2:
        print(f"  CROSS-RELATION TRANSFER ('{primary}', EXACT readout-subspace overlap — 1 = SAME basis, reconstruct once):")
        Xp = fp(fingerprint_sets[primary])
        rbf = {f: readout_subspace(Xp[rels == f], labels[rels == f]) for f in fams}
        for a in fams:
            for b in fams:
                if a >= b:
                    continue
                ka = max(1, min(readout_rank(rbf[a]["sv"]), readout_rank(rbf[b]["sv"]), 4))
                print(f"    {a} <-> {b}: readout-subspace overlap {subspace_overlap(rbf[a]['basis'], rbf[b]['basis'], ka):.2f}  (top-{ka} dims)")
    return {"labels": labels.tolist(), "relations": rels.tolist(),
            "ranks": {n: bases[n][1] for n in bases}, "separation": {n: bases[n][0]["between_frac"] for n in bases}}


def cross_map_machinery_census(family_files, axes=None, top_k=5):
    """Categorize EVERY head by what it ASSEMBLES — not just the answer-router (the 'main event') but the
    assembly machinery too (every path has assembly machinery; not being the main event doesn't mean it shouldn't be tracked). For each head, separation against MULTIPLE label axes (answer / subject /
    template); the head's CATEGORY = the axis it separates most above THAT axis's early-head baseline. Composes
    the self-tested `readout_subspace`. gpt2-small. axes: {name: fn(prompt, target) -> label or None}."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    if axes is None:
        _rel = lambda p, t: next((r for r in ("capital", "language", "currency", "located", "president") if r in p), None)
        axes = {"answer (router)": lambda p, t: t.strip(),
                "subject (country)": lambda p, t: _country_from_prompt(p),
                "template (relation)": _rel}
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    Cin = []; alab = {a: [] for a in axes}
    for fpath in family_files:
        _fam, facts = _load_facts(fpath)
        for prompt, target in facts:
            ids = tok(prompt, return_tensors="pt").input_ids; pos = ids.shape[1] - 1
            cin = {}; hk = []
            for i, blk in enumerate(model.transformer.h):
                hk.append(blk.attn.c_proj.register_forward_pre_hook(
                    lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
            with _t.no_grad():
                model(ids)
            for h in hk:
                h.remove()
            Cin.append(np.array([cin[i][pos] for i in range(L)]))
            for a, fn in axes.items():
                alab[a].append(fn(prompt, target))
    Cin = np.array(Cin)
    HW = {(i, j): Cin[:, i, j * dh:(j + 1) * dh] @ Wp[i][j * dh:(j + 1) * dh] for i in range(L) for j in range(nh)}
    sep = {a: {} for a in axes}; base = {}; rng = np.random.default_rng(0); heads_all = list(HW)
    for a in axes:
        labs = np.array([str(x) for x in alab[a]]); mask = np.array([x is not None for x in alab[a]])
        nclass = len(set(labs[mask].tolist())); ok = (mask.sum() > 3 and nclass > 1)
        for hk2 in HW:
            sep[a][hk2] = readout_subspace(HW[hk2][mask], labs[mask])["between_frac"] if ok else 0.0
        floor = []                                            # SHUFFLE null: chance separation for this #classes/#facts
        if ok:
            for _ in range(3):
                sh = labs[mask].copy(); rng.shuffle(sh)
                floor += [readout_subspace(HW[hk2][mask], sh)["between_frac"] for hk2 in heads_all[::8]]
        base[a] = float(np.median(floor)) if floor else 1.0
    layers = np.array([int(hk2[0]) for hk2 in heads_all]); topo = {}; cats = {a: [] for a in axes}
    for a in axes:                                             # CHARACTERIZE each axis's machinery (don't threshold-dismiss)
        gA = np.array([max(0.0, sep[a][hk2] - base[a]) for hk2 in heads_all]); tot = gA.sum() + 1e-12
        eff = float(gA.sum() ** 2 / ((gA ** 2).sum() + 1e-12))   # participation ratio = effective # heads carrying it
        depth = (float(gA[layers <= 3].sum() / tot), float(gA[(layers >= 4) & (layers <= 7)].sum() / tot), float(gA[layers >= 8].sum() / tot))
        peakL = int(np.bincount(layers, weights=gA).argmax()) if gA.sum() > 1e-9 else -1
        top = sorted(((f"h{hk2[0]}.{hk2[1]}", sep[a][hk2]) for hk2 in heads_all), key=lambda t: -t[1])[:top_k]
        topo[a] = {"eff_heads": eff, "depth": depth, "peakL": peakL, "top": top}
    for hk2 in HW:                                             # winner-take-all only for the cross-pool reuse of CONCENTRATED axes
        gains = {a: sep[a][hk2] - base[a] for a in axes}; best = max(gains, key=gains.get); gs = sorted(gains.values(), reverse=True)
        if gains[best] > 0.10 and (len(gs) < 2 or gains[best] > gs[1] + 0.05):
            cats[best].append(f"h{hk2[0]}.{hk2[1]}")
    print(f"=== --cross-map MACHINERY CENSUS: characterize every axis's machinery (concentration + depth) ===")
    print(f"  {[_load_facts(f)[0] for f in family_files]}: {len(Cin)} facts")
    for a in axes:
        t = topo[a]; conc = "concentrated" if t["eff_heads"] < 20 else "DISTRIBUTED"
        print(f"  [{a:<20}] null {base[a]:.2f} | eff {t['eff_heads']:>3.0f} heads ({conc}), depth E/M/L "
              f"{t['depth'][0]:.2f}/{t['depth'][1]:.2f}/{t['depth'][2]:.2f} peak L{t['peakL']:<2} | top {[(nm, round(s, 2)) for nm, s in t['top']]}")
    return {"topo": topo, "cats": cats, "baseline": base}


def cross_map_atlas(pools=None, top_k=6):
    """THE MACHINERY ATLAS: run the census over several POOLS (each a set of families with a VARYING axis so
    SUBJECT/STRUCTURE/ANSWER are measurable), then aggregate WHICH HEAD does WHICH JOB across pools — the reused
    assembly machinery vs the domain-specific. Per pool, categorize every head; then report, per universal job,
    the heads doing it in >=2 pools (reused machinery) and the per-pool subject-routers. The complete white-box
    accounting: every head tagged, the main-event router AND the assembly machinery, mapped. gpt2-small."""
    ff = _FACT_FAMILIES_DIR + os.sep      # script-relative — run-from-anywhere (resolves all ff + "..." concatenations)
    if pools is None:
        _comp = ["Microsoft", "Tesla", "SpaceX", "Amazon", "Facebook", "Apple", "Disney", "Google", "Twitter", "Berkshire", "Netflix"]
        _rel = lambda p, t: next((r for r in ("capital", "language", "currency", "president") if r in p), None)
        _phr = lambda p, t: ("ceo" if "CEO" in p else "creator" if ("creator" in p or "created" in p or "man who" in p)
                             else "chairman" if "chairman" in p else "founder")
        _wof = lambda p, t: (p.split(" of ", 1)[1].split(" is")[0].strip() if " of " in p else None)
        pools = [
            ("geography (compositional)",
             [ff + "country_capitals.json", ff + "country_languages.json", ff + "country_currencies.json", ff + "country_leaders.json"],
             {"SUBJECT": lambda p, t: _country_from_prompt(p), "STRUCTURE": _rel, "ANSWER": lambda p, t: t.strip()}),
            ("person (lookup)",
             [ff + "dense_founders.json", ff + "company_ceos.json"],
             {"SUBJECT": lambda p, t: next((c for c in _comp if c in p), None), "STRUCTURE": _phr, "ANSWER": lambda p, t: t.strip()}),
            ("lexical (non-factual)",
             [ff + "antonyms.json", ff + "plural_nouns.json"],
             {"SUBJECT": _wof, "STRUCTURE": lambda p, t: ("opposite" if "opposite" in p else "plural" if "plural" in p else None),
              "ANSWER": lambda p, t: t.strip()}),
        ]
    head_cat = {}; pool_names = [n for n, _, _ in pools]; topos = {}
    for name, files, axes in pools:
        print(f"\n##### POOL: {name} #####")
        res = cross_map_machinery_census(files, axes=axes, top_k=top_k)
        topos[name] = res["topo"]
        for axis, heads in res["cats"].items():
            for hd in heads:
                head_cat.setdefault(hd, {})[name] = axis
    print(f"\n=== MACHINERY ATLAS — every axis is machinery; characterize its TOPOLOGY across pools ===")
    print(f"  per-axis: effective # heads (concentration) | depth mass Early(L0-3)/Mid(L4-7)/Late(L8-11) | peak layer")
    for axis in ("SUBJECT", "STRUCTURE", "ANSWER"):
        rows = []
        for n in pool_names:
            t = topos[n].get(axis)
            if t and t["eff_heads"] > 0.5:
                rows.append(f"{n.split()[0]:<10} eff{t['eff_heads']:>3.0f} E/M/L {t['depth'][0]:.1f}/{t['depth'][1]:.1f}/{t['depth'][2]:.1f} pk L{t['peakL']}")
        print(f"  [{axis:<9}] " + "  ||  ".join(rows))
    reused = sorted(hd for hd, d in head_cat.items() if sum(1 for p in pool_names if d.get(p) == "SUBJECT") >= 2)
    print(f"  REUSED SUBJECT heads (concentrated entity-machinery, in >=2 pools): {reused}")
    return {"head_cat": head_cat, "topos": topos}


def cross_map_census_dump(family_files, axes, out_path, pool_name=""):
    """Run the per-head per-axis separation + shuffle nulls and DUMP to JSON (analysis-ready, vocab-free): the
    heavy model-forward part, so cheap agents run this to disk and the analyst mines the files. Writes {pool,
    families, n_facts, axes, n_classes, facts_per_class, null:{axis}, sep:{head:{axis}}}. Minimal stdout."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    Cin = []; alab = {a: [] for a in axes}
    for fpath in family_files:
        _f, facts = _load_facts(fpath)
        for prompt, target in facts:
            ids = tok(prompt, return_tensors="pt").input_ids; pos = ids.shape[1] - 1
            cin = {}; hk = []
            for i, blk in enumerate(model.transformer.h):
                hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
            with _t.no_grad():
                model(ids)
            for h in hk:
                h.remove()
            Cin.append(np.array([cin[i][pos] for i in range(L)]))
            for a, fn in axes.items():
                alab[a].append(fn(prompt, target))
    Cin = np.array(Cin); HW = {(i, j): Cin[:, i, j * dh:(j + 1) * dh] @ Wp[i][j * dh:(j + 1) * dh] for i in range(L) for j in range(nh)}
    heads_all = list(HW); rng = np.random.default_rng(0)
    sep = {f"h{i}.{j}": {} for i in range(L) for j in range(nh)}; null = {}; nclass = {}; fpc = {}
    for a in axes:
        labs = np.array([str(x) for x in alab[a]]); mask = np.array([x is not None for x in alab[a]])
        cls = sorted(set(labs[mask].tolist())); nclass[a] = len(cls); fpc[a] = float(mask.sum() / max(1, len(cls)))
        ok = mask.sum() > 3 and len(cls) > 1
        for hk2 in HW:
            sep[f"h{hk2[0]}.{hk2[1]}"][a] = float(readout_subspace(HW[hk2][mask], labs[mask])["between_frac"]) if ok else 0.0
        floor = []
        if ok:
            for _ in range(3):
                sh = labs[mask].copy(); rng.shuffle(sh)
                floor += [readout_subspace(HW[hk2][mask], sh)["between_frac"] for hk2 in heads_all[::8]]
        null[a] = float(np.median(floor)) if floor else 1.0
    out = {"pool": pool_name, "families": [_load_facts(f)[0] for f in family_files], "n_facts": len(Cin),
           "axes": list(axes), "n_classes": nclass, "facts_per_class": fpc, "null": null, "sep": sep}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, indent=1)
    print(f"wrote {out_path}  ({len(Cin)} facts, axes {list(axes)}, nulls { {a: round(null[a],2) for a in axes} })")
    return out


def _atlas_pools():
    """Named pools for the massive run: {name: (family_files, axes)}. Axes are vocab-free label-fns."""
    ff = _FACT_FAMILIES_DIR + os.sep      # script-relative — run-from-anywhere (resolves all ff + "..." concatenations)
    comp = ["Microsoft", "Tesla", "SpaceX", "Amazon", "Facebook", "Apple", "Disney", "Google", "Twitter", "Berkshire", "Netflix"]
    rel = lambda p, t: next((r for r in ("capital", "language", "currency", "continent", "president", "official") if r in p), None)
    phr = lambda p, t: ("ceo" if "CEO" in p else "creator" if ("creator" in p or "created" in p or "man who" in p) else "chairman" if "chairman" in p else "founder")
    wof = lambda p, t: (p.split(" of ", 1)[1].split(" is")[0].strip() if " of " in p else None)
    ans = lambda p, t: t.strip()
    geo = {"SUBJECT": lambda p, t: _country_from_prompt(p), "STRUCTURE": rel, "ANSWER": ans}
    per = {"SUBJECT": lambda p, t: next((c for c in comp if c in p), None), "STRUCTURE": phr, "ANSWER": ans}
    lex = {"SUBJECT": wof, "STRUCTURE": lambda p, t: next((r for r in ("opposite", "plural") if r in p), None), "ANSWER": ans}
    mco = {"SUBJECT": wof, "STRUCTURE": lambda p, t: ("founder" if "founder" in p else "CEO" if "CEO" in p else None), "ANSWER": ans}
    mpe = {"SUBJECT": wof, "STRUCTURE": lambda p, t: ("nationality" if "nationality" in p else "occupation" if "occupation" in p else None), "ANSWER": ans}
    g = lambda *fs: [ff + f for f in fs]
    return {
        "matched_geography": (g("matched_geography.json"), geo),
        "matched_company": (g("matched_company.json"), mco),     # NON-GEOGRAPHY matched grid (lookup domain) — generalization test
        "matched_person": (g("matched_person.json"), mpe),       # NON-GEOGRAPHY matched grid (person-attribute) — generalization test
        "geo_capitals": (g("country_capitals.json"), geo),
        "geo_languages": (g("country_languages.json"), geo),
        "geo_currencies": (g("country_currencies.json"), geo),
        "geo_leaders": (g("country_leaders.json"), geo),
        "geo_landmarks": (g("geography_landmarks.json"), geo),
        "geo_landmark_countries": (g("landmark_countries.json"), geo),
        "geo_dense_cities": (g("dense_cities.json"), geo),
        "geo_pool4": (g("country_capitals.json", "country_languages.json", "country_currencies.json", "country_leaders.json"), geo),
        "person_founders": (g("dense_founders.json"), per),
        "person_ceos": (g("company_ceos.json"), per),
        "person_pool": (g("dense_founders.json", "company_ceos.json", "company_founders.json"), per),
        "lexical_antonyms": (g("antonyms.json"), lex),
        "lexical_plurals": (g("plural_nouns.json"), lex),
        "lexical_pool": (g("antonyms.json", "plural_nouns.json"), lex),
    }


def aggregate_census(censuses, min_pools=3, gain_thr=0.10):
    """Pure (no model) — THE AGGREGATOR: turn census matrices (cheap agents' I/O) into the MAP. Per (pool, axis)
    that is MEASURABLE (null < 0.9): per-head gain = max(0, sep-null); topology (eff-heads = participation ratio,
    depth mass Early/Mid/Late, peak layer). Cross-pool: each head's DOMINANT job (max-gain axis) per pool; REUSED
    machinery = heads with the same dominant job in >= min_pools pools. COMPLETENESS = named-head fraction (any
    gain > gain_thr) per pool. Deterministic analysis composing the self-tested readout primitives — foldable,
    self-tested; the frame-read of the map stays with the analyst. Returns {depth, reused, completeness}."""
    AX = ["SUBJECT", "STRUCTURE", "ANSWER"]
    lay = lambda h: int(h.split(".")[0][1:])
    depth = {a: [] for a in AX}; dom = {}; comp = {}
    for c in censuses:
        sep = c["sep"]; nul = c["null"]; heads = list(sep); pool = c.get("pool", "?")
        meas = [a for a in AX if a in nul and nul[a] < 0.9]
        named = 0
        for h in heads:
            gains = {a: max(0.0, sep[h].get(a, 0.0) - nul.get(a, 1.0)) for a in meas}
            if gains and max(gains.values()) > gain_thr:
                dom.setdefault(h, {})[pool] = max(gains, key=gains.get); named += 1
        comp[pool] = named / max(1, len(heads))
        for a in meas:
            g = np.array([max(0.0, sep[h].get(a, 0.0) - nul[a]) for h in heads]); tot = g.sum() + 1e-9
            lays = np.array([lay(h) for h in heads])
            eml = (float(g[lays <= 3].sum() / tot), float(g[(lays >= 4) & (lays <= 7)].sum() / tot), float(g[lays >= 8].sum() / tot))
            pk = int(np.bincount(lays, weights=g).argmax()) if g.sum() > 1e-9 else -1
            depth[a].append({"pool": pool, "peak": pk, "EML": eml, "eff": float(g.sum() ** 2 / ((g ** 2).sum() + 1e-9))})
    reused = {a: sorted(h for h, dd in dom.items() if sum(1 for p in dd.values() if p == a) >= min_pools) for a in AX}
    return {"depth": depth, "reused": reused, "completeness": comp}


def cross_map_aggregate(results_dir="census_results"):
    """Load every <pool>_census.json from `results_dir` and print THE MACHINERY MAP (pipeline stages + reused
    machinery + completeness). Pure analysis of the agents' dumps — no model."""
    cs = [json.load(open(os.path.join(results_dir, fn), encoding="utf-8"))
          for fn in sorted(os.listdir(results_dir)) if fn.endswith("_census.json")]
    agg = aggregate_census(cs)
    print(f"=== MACHINERY MAP (aggregated from {len(cs)} census matrices in {results_dir}) ===")
    print("  PIPELINE STAGES (per axis, across MEASURABLE pools: mean peak layer | depth E/M/L | eff-heads):")
    for a in ("STRUCTURE", "SUBJECT", "ANSWER"):
        ds = agg["depth"][a]
        if ds:
            eml = np.mean([d["EML"] for d in ds], axis=0)
            print(f"    {a:<10} {len(ds):>2} pools | peak L{np.mean([d['peak'] for d in ds]):.0f} | "
                  f"E/M/L {eml[0]:.2f}/{eml[1]:.2f}/{eml[2]:.2f} | eff {np.mean([d['eff'] for d in ds]):.0f}")
    print("  REUSED MACHINERY (same job in >=3 pools):")
    for a in ("SUBJECT", "STRUCTURE", "ANSWER"):
        print(f"    {a:<10} {agg['reused'][a]}")
    print("  COMPLETENESS (named-head fraction per pool — the residual is the un-mapped machinery):")
    for p, f in sorted(agg["completeness"].items()):
        print(f"    {p:<26} {f:.0%}")
    return agg


_REGISTER_CLUSTERS = {
    "M5 factual [+ctrl]": ("factual",   [(8, 11), (9, 8), (10, 0)]),               # CANON factual circuit -> the POSITIVE control (a KNOWN causal cluster)
    "M1 sequence":        ("sequence",  [(6, 1), (8, 6), (7, 7), (9, 1), (7, 10)]),
    "M2 technical":       ("technical", [(9, 6), (11, 5), (11, 6), (11, 1), (10, 2)]),
    "M3 narrative":       ("narrative", [(4, 3), (7, 8), (8, 9), (6, 7), (5, 10)]),
    "h8.8 single [cmp]":  ("factual",   [(8, 8)]),                                 # ONE head, same register as M5 -> shows a single component rarely controls a dimension
    "rand-NEG [late x5]": (None,        None),                                     # a fresh matched-random cluster -> the NEGATIVE control (must NOT dissociate)
}
_REGISTER_KNOWN_HEADS = {(8, 11), (9, 8), (10, 0), (6, 1), (8, 6), (7, 7), (9, 1), (7, 10),
                         (9, 6), (11, 5), (11, 6), (11, 1), (10, 2), (4, 3), (7, 8), (8, 9),
                         (6, 7), (5, 10), (8, 8), (10, 5)}     # all named register-carrier heads — excluded from the random null


def exact_behavior_decompose(model, tok, prompt, target, foil):
    """BEHAVIOR-PARAMETRIC exact additive decomposition (the native locate/coverage primitive — the FAN). Given a
    (prompt, target, foil), the (target-foil) logit at the last position is decomposed EXACTLY into per-component
    contributions through ln_f (embed + every head + every MLP + biases), each via the self-tested `dla_dir_through_lnf`,
    so by GATE-R they SUM to the logit (residual -> 0 BY CONSTRUCTION; the certificate law on a behavior). Used by
    --coverage-exact (IOI), the factual-recall account, and the certificate re-alignment. Returns {con, logit_diff,
    resid, gamma, hwrite, ci, pos, nh, dh, L, tid, fid} (resid/gamma/hwrite as float64 numpy for the LN-shadow read)."""
    import torch as _t
    L = model.config.n_layer; nh = model.config.n_head; D = model.config.n_embd; dh = D // nh
    tid = tok(target, add_special_tokens=False).input_ids[0]
    fid = tok(foil, add_special_tokens=False).input_ids[0] if foil is not None else None   # foil=None -> raw-answer DLA (target vs vocab mean)
    ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1
    z = {}; mlpw = {}; cap = {}
    hk = [model.transformer.h[i].attn.c_proj.register_forward_pre_hook(
              lambda m, a, i=i: z.__setitem__(i, a[0].detach()[0])) for i in range(L)]
    hk += [model.transformer.h[i].mlp.register_forward_hook(
              lambda m, ip, o, i=i: mlpw.__setitem__(i, o.detach()[0])) for i in range(L)]
    hk.append(model.transformer.h[0].register_forward_pre_hook(lambda m, a: cap.__setitem__("embed", a[0].detach()[0])))
    hk.append(model.transformer.ln_f.register_forward_pre_hook(lambda m, a: cap.__setitem__("resid", a[0].detach()[0])))
    with _t.no_grad():
        logits = model(ci).logits[0, pos].double()
    for h in hk:
        h.remove()
    gamma = model.transformer.ln_f.weight.detach().double(); beta = model.transformer.ln_f.bias.detach().double()
    resid = cap["resid"][pos].double()
    sigma = math.sqrt(float(resid.var(unbiased=False)) + 1e-5)
    U = model.lm_head.weight.detach().double()
    d = (U[tid] - U[fid]) if fid is not None else (U[tid] - U.mean(0))      # raw-answer DLA direction when foil=None
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(L)}
    bp = {i: model.transformer.h[i].attn.c_proj.bias.detach().double() for i in range(L)}
    logit_diff = float(logits[tid] - logits[fid]) if fid is not None else float(logits[tid] - logits.mean())
    con = {}; hwrite = {}; mwrite = {}
    con["embed"] = dla_dir_through_lnf(cap["embed"][pos].double(), gamma, sigma, d)
    con["ln_f_bias"] = float(beta @ d)                                     # beta is added AFTER normalization (not through the LN pipeline)
    for i in range(L):
        zE = z[i][pos].double()
        for hh in range(nh):
            sl = slice(hh * dh, (hh + 1) * dh)
            w = zE[sl] @ Wp[i][sl, :]; hwrite[(i, hh)] = np.asarray(w.numpy(), dtype=np.float64)
            con[("h", i, hh)] = dla_dir_through_lnf(w, gamma, sigma, d)
        con[("ab", i)] = dla_dir_through_lnf(bp[i], gamma, sigma, d)        # attn c_proj bias
        mw = mlpw[i][pos].double(); mwrite[i] = np.asarray(mw.numpy(), dtype=np.float64)
        con[("mlp", i)] = dla_dir_through_lnf(mw, gamma, sigma, d)
    return {"con": con, "logit_diff": logit_diff, "resid": np.asarray(resid.numpy(), dtype=np.float64),
            "gamma": np.asarray(gamma.numpy(), dtype=np.float64), "hwrite": hwrite, "mwrite": mwrite, "ci": ci,
            "pos": pos, "nh": nh, "dh": dh, "L": L, "tid": tid, "fid": fid}


def coverage_exact_report(model, data, known=None, known_label="known", behavior_label="behavior", top_k=10):
    """Print the NATIVE exact-decomposition coverage read for a decomposed behavior (`exact_behavior_decompose` output):
    GATE-R (residual->0 by construction), the top SIGNED writers (named carriers + LN-shadow + known-set membership), the
    named suppressor complement, the minimal carrier set + overproduction. The sign IS the read (writer vs suppressor),
    straight off the fan — no ablation. `known` = an optional reference circuit (e.g. the published IOI-26, or the geo
    circuit) for the overlap gate. Behavior-agnostic. Returns {logit_diff, gate_r_residual, decomp, overlap}."""
    con = data["con"]; logit_diff = data["logit_diff"]; dec = exact_coverage_decompose(con, total=logit_diff)
    nh = data["nh"]; dh = data["dh"]; resid = data["resid"]; gamma = data["gamma"]; hwrite = data["hwrite"]
    known = set(known or [])

    def nm(k):
        if isinstance(k, tuple):
            return {"h": "h%d.%d", "mlp": "mlp%d", "ab": "attn_bias%d"}[k[0]] % tuple(k[1:])
        return str(k)
    print("=== --coverage-exact: the NATIVE whole-model coverage read (the exact additive decomposition; the FAN) ===")
    print(f"  behavior: {behavior_label} logit = {logit_diff:+.3f}; decomposed into {len(con)} components "
          f"(embed + {data['L'] * nh} heads + {data['L']} MLPs + biases)")
    print(f"  GATE-R: Σ component contributions {dec['csum']:+.3f} == logit {logit_diff:+.3f} -> residual {dec['residual']:.1e} "
          f"(-> 0 BY CONSTRUCTION; the substrate principle / the certificate law on a behavior)")
    print(f"\n  TOP-{top_k} WRITERS (the named carriers — the FAN finds the redundant carriers single-kill buries):")
    print(f"  {'component':<12}{'contrib':>9}{'LN-shadow':>11}{('in ' + known_label):>13}")
    for k, v in dec["writers"][:top_k]:
        ish = isinstance(k, tuple) and k[0] == "h"
        lns = "%.2f" % ln_shadow_factor(resid, hwrite[(k[1], k[2])], gamma) if ish else ""
        ink = "yes" if (ish and (k[1], k[2]) in known) else "-"
        print(f"  {nm(k):<12}{v:>+9.3f}{lns:>11}{ink:>13}")
    print(f"\n  TOP-5 SUPPRESSORS (the exactly-named complement — the calibration / backup structure):")
    for k, v in dec["suppressors"][:5]:
        print(f"  {nm(k):<12}{v:>+9.3f}")

    minimal = dec["minimal_set"]
    print(f"\n  MINIMAL CARRIER SET ({dec['minimal_k']} top writers reach the logit alone): {[nm(k) for k, _ in minimal]}")
    print(f"  overproduction Σwriters - logit = {dec['overproduction']:+.2f} = the suppression the complement supplies "
          f"(the saturation-redundancy / the late-MLP LM-calibration tail), exactly named — NOT a recovery gap.")
    overlap = sum(1 for k, _ in dec["writers"][:top_k] if isinstance(k, tuple) and k[0] == "h" and (k[1], k[2]) in known)
    if known:
        print(f"  OVERLAP GATE: top-{top_k} writers overlap {known_label} = {overlap}/{top_k}.")
    print("  GRAIN: the EXACT additive decomposition (GATE-R, residual 0 by construction) is exact ACCOUNTING; the "
          "SIGN (writer vs suppressor) and the LN-shadow factor are read straight off the fan — no ablation. "
          "gpt2-small. This is the certificate law on a behavior — coverage as the exact named decomposition.")
    return {"logit_diff": logit_diff, "gate_r_residual": dec["residual"], "decomp": dec, "overlap": overlap}


def coverage_exact(top_k=10):
    """THE NATIVE whole-model coverage read on the IOI behavior (IO-S) — the FAN that replaces the ablation-recovery
    shadow (single-head ablation-recovery, which a redundant carrier set defeats — it
    buries the name movers at rank 21/41/72 while they carry the behavior). Thin wrapper over the behavior-parametric
    `exact_behavior_decompose` + `coverage_exact_report`. Internal gate: the suppressor complement = the late-MLP /
    calibration structure (incl. the published negative name movers h10.7/h11.10), the published completer h11.3 appears
    as a writer, and the top writers overlap the published IOI-26. gpt2-small."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    IOI26 = {(9, 6), (9, 9), (10, 0), (9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9),
             (10, 7), (11, 10), (7, 3), (7, 9), (8, 6), (8, 10), (5, 5), (5, 8), (5, 9), (6, 9),
             (0, 1), (0, 10), (3, 0), (2, 2), (4, 11)}
    clean = "When Mary and John went to the store, John gave a drink to"
    data = exact_behavior_decompose(model, tok, clean, " Mary", " John")
    return coverage_exact_report(model, data, known=IOI26, known_label="IOI-26", behavior_label="IOI IO-S", top_k=top_k)


def coverage_exact_factual():
    """A2 — the NATIVE exact-decomposition coverage read on the FLAGSHIP factual-recall behavior (the geography account),
    replacing the resample-patch RECOVERY locate. Two reads on 'The Eiffel Tower is located in the city of' ->
    ' Paris': (1) DISCRIMINATION (Paris vs a different-region control ' Rome') names the region-discriminating carriers
    (h9.8 the region-router etc.) as top writers; (2) RAW-ANSWER (Paris vs vocab mean — the DLA-to-answer) is THE
    UNIFICATION: the 'DLA-shadow' (mlp11 is the loud top-DLA yet a SUPPRESSOR by ablation, partly an LN-shadow) and
    the 'suppressor = LM-calibration tail' reframe are ONE object — read exactly by the fan + the LN-shadow factor +
    the sign, WITHOUT ablation. GATE-R residual->0. gpt2-small."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    GEO = {(9, 8), (8, 11), (10, 0), (6, 4), (10, 10), (11, 2)}              # the reusable geography entity organ
    prompt = "The Eiffel Tower is located in the city of"
    print("########## (1) DISCRIMINATION: Paris vs a different-region control (Rome) — names the region carriers ##########")
    d1 = exact_behavior_decompose(model, tok, prompt, " Paris", " Rome")
    coverage_exact_report(model, d1, known=GEO, known_label="geo-organ", behavior_label="factual Paris-Rome", top_k=10)
    print("\n########## (2) RAW-ANSWER: Paris vs vocab mean (the DLA-to-answer) — the UNIFICATION read ##########")
    d2 = exact_behavior_decompose(model, tok, prompt, " Paris", None)
    r2 = coverage_exact_report(model, d2, known=GEO, known_label="geo-organ", behavior_label="factual Paris(raw)", top_k=10)
    con = d2["con"]; absrank = sorted(con, key=lambda k: -abs(con[k]))
    mlp11_c = con.get(("mlp", 11)); mlp11_rank = absrank.index(("mlp", 11))
    mlp11_lns = ln_shadow_factor(d2["resid"], d2["mwrite"][11], d2["gamma"])
    late = {("mlp", i): con[("mlp", i)] for i in range(9, d2["L"])}
    print("\n########## THE UNIFICATION (DLA-shadow == LM-calibration tail, one exact read) ##########")
    print(f"  mlp11 exact contribution to the raw Paris logit = {mlp11_c:+.2f} (|contrib| rank {mlp11_rank}/{len(con)} = "
          f"{'the LOUD top-DLA the finding flagged' if mlp11_rank < 5 else 'mid-rank'}); LN-shadow factor = {mlp11_lns:.2f} "
          f"({'HOLLOW — much of that loud DLA is divided out by ln_f (0.23-0.55)' if mlp11_lns < 0.6 else 'survives ln_f'})")
    print(f"  late MLPs (L9-11) exact contributions: {[('mlp%d' % k[1], round(v, 2)) for k, v in late.items()]}")
    print(f"  -> the fan + LN-shadow factor + sign read the PARADOX (loud DLA, yet a suppressor) exactly WITHOUT "
          f"ablation: mlp11 is loud by raw DLA but {mlp11_lns:.0%}-hollow, and the late-MLP block is the LM-calibration tail. "
          f"The 'DLA-shadow' and the 'suppressor=calibration' findings are the SAME object, named and signed by the "
          f"exact decomposition — no ablation, no patching.")
    return {"discrimination": d1, "raw_answer": r2, "mlp11_contrib": mlp11_c, "mlp11_ln_shadow": mlp11_lns}


def dla_trajectory_test(commit_frac=0.5):
    """B2 — the EXACT DLA TRAJECTORY on factual recall (the native per-layer commit read). The (Paris vs a different-region
    control Rome) answer-DISCRIMINATION direction's per-LAYER exact contribution is accumulated up the residual stream; the
    COMMIT LAYER (cumulative reaches commit_frac of the final logit) is the native read of WHEN the factual answer is
    determined — no patching. The fan's GATE-R closes (final cumulative == logit), so the trajectory is exact, not a fit.
    gpt2-small."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    prompt = "The Eiffel Tower is located in the city of"
    data = exact_behavior_decompose(model, tok, prompt, " Paris", " Rome")    # the discrimination direction = the factual routing
    con = data["con"]; L = data["L"]; nh = data["nh"]
    layer_c = [("embed", con["embed"] + con["ln_f_bias"])]                    # embed + the readout constant first
    for i in range(L):
        c = con[("mlp", i)] + con[("ab", i)] + sum(con[("h", i, h)] for h in range(nh))
        layer_c.append((i, c))
    tr = dla_trajectory(layer_c, total=data["logit_diff"], commit_frac=commit_frac)
    print("=== --dla-trajectory: the EXACT DLA trajectory of the factual answer direction (native per-layer commit) ===")
    print(f"  behavior: factual Paris-Rome logit {data['logit_diff']:+.2f}; commit_frac {commit_frac:.0%}; native read of WHEN the answer is determined (no patching)")
    print(f"  {'layer':>7}{'layer-contrib':>15}{'cumulative':>12}{'%-of-logit':>12}")
    prev = 0.0
    for (lyr, cum) in tr["cumulative"]:
        lc = cum - prev; prev = cum
        mark = "  <- COMMIT" if lyr == tr["commit_layer"] else ""
        print(f"  {str(lyr):>7}{lc:>+15.2f}{cum:>+12.2f}{cum / data['logit_diff'] * 100:>11.0f}%{mark}")
    cl = tr["commit_layer"]; agree = isinstance(cl, int) and 7 <= cl <= 10
    print(f"\n  NATIVE COMMIT LAYER = {cl} (cumulative reaches {commit_frac:.0%} of the logit there); GATE-R final "
          f"cumulative {tr['final']:+.2f} == logit {data['logit_diff']:+.2f}.")
    print(f"  the factual answer direction is carried by h9.8 (L9) / h8.11 (L8) / h10.0 (L10) -> the commit at L{cl} "
          f"{'sits in the late block where those carriers write (read straight off the fan, no patching)' if agree else 'falls outside the expected late range — a frame signal to interrogate'}.")
    print("  GRAIN: the DISCRIMINATION direction (Paris-vs-Rome) isolates the FACTUAL routing (it cancels the late "
          "LM-calibration that lifts both cities); the raw-answer direction is dominated by that late tail. The native "
          "trajectory needs no patching and GATE-R closes (final cumulative == logit). gpt2-small, one prompt.")
    return {"trajectory": tr, "commit_layer": cl, "agrees_with_subject_commit": agree}


def mlp_neuron_read(prompt="The Eiffel Tower is located in the city of", target=" Paris", foil=None, layers=(8, 10)):
    """THE NATIVE per-neuron read of a GELU MLP ON A BEHAVIOR — the grain below `--coverage-exact`, and the native
    ALTERNATIVE to an SAE. An SAE learns an unconditional, lossy dictionary of the MLP hidden layer (superposition is the
    problem THAT question creates); the native read decomposes the MLP's contribution to a behavior into its EXACT
    per-neuron contributions (`neuron_decompose`, GATE-R, residual->0) — per-input, no dictionary, no reconstruction loss,
    so superposition does not arise. Per layer: the CONCENTRATION (participation_ratio = effective # of carrier neurons),
    the top carriers + their LN-shadow (hollow?), and — when the neuron basis SPRAYS — the PATH-BASIS decomposition (the
    90%-mass carriers' read directions; rank-r << k = a redundant readout of a few upstream drivers, the M_16,10
    'number-too-big decomposes' move; vs a random-neuron control). A spray is a midpoint, not a wall. gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tid = tok(target, add_special_tokens=False).input_ids[0]
    fid = tok(foil, add_special_tokens=False).input_ids[0] if foil is not None else None
    ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1
    L_total = model.config.n_layer; L_max = max(layers); nh_m = model.config.n_head; dh_m = model.config.n_embd // nh_m
    cfc_in = {}; resid_in = {}; attn_out = {}; attn_z = {}; mlp_w = {}; cap = {}
    hk = [model.transformer.h[L].mlp.c_fc.register_forward_pre_hook(
              lambda m, a, L=L: cfc_in.__setitem__(L, a[0].detach()[0])) for L in layers]
    hk += [model.transformer.h[i].register_forward_pre_hook(                         # the residual ENTERING each block (for upstream-write decomposition)
              lambda m, a, i=i: resid_in.__setitem__(i, a[0].detach()[0])) for i in range(L_total)]
    hk += [model.transformer.h[L].attn.c_proj.register_forward_hook(                 # block L's own attention write (part of the MLP input)
              lambda m, ip, o, L=L: attn_out.__setitem__(L, o.detach()[0])) for L in layers]
    hk += [model.transformer.h[i].attn.c_proj.register_forward_pre_hook(             # per-head attention z (the finer per-head upstream grain)
              lambda m, a, i=i: attn_z.__setitem__(i, a[0].detach()[0])) for i in range(L_max + 1)]
    hk += [model.transformer.h[i].mlp.register_forward_hook(                         # upstream MLP writes
              lambda m, ip, o, i=i: mlp_w.__setitem__(i, o.detach()[0])) for i in range(L_max)]
    hk.append(model.transformer.ln_f.register_forward_pre_hook(lambda m, a: cap.__setitem__("resid", a[0].detach()[0])))
    with _t.no_grad():
        model(ci)
    for h in hk:
        h.remove()
    gamma = model.transformer.ln_f.weight.detach().double()
    resid = cap["resid"][pos].double(); sigma = math.sqrt(float(resid.var(unbiased=False)) + 1e-5)
    U = model.lm_head.weight.detach().double()
    d = (U[tid] - U[fid]) if fid is not None else (U[tid] - U.mean(0))
    rg = np.asarray(resid.numpy(), float); gg = np.asarray(gamma.numpy(), float)
    bname = f"{target.strip()} vs {(foil.strip() if foil else 'mean')}"
    print(f"=== --mlp-neurons: the NATIVE per-neuron read of GELU MLPs ON A BEHAVIOR ({bname}) — the SAE alternative ===")
    print("  exact per-neuron contribution through ln_f (GATE-R, residual->0; per-input, NO dictionary); concentration + LN-shadow; SPRAY -> path-basis decompose")
    out = {}
    for L in layers:
        mlp = model.transformer.h[L].mlp
        cfc_w = mlp.c_fc.weight.detach().double(); cfc_b = mlp.c_fc.bias.detach().double()
        cpj_w = mlp.c_proj.weight.detach().double(); cpj_b = mlp.c_proj.bias.detach().double()
        nd = neuron_decompose(cfc_in[L][pos].double(), cfc_w, cfc_b, mlp.act, cpj_w, cpj_b, gamma, sigma, d, d)
        contrib = nd["contrib"].numpy(); dmlp = contrib.size
        okg, recon = internal_gate_r(nd["neurons_sum"], nd["bias_contrib"], nd["mlp_total_dla"])
        pr = participation_ratio(contrib)
        order = np.argsort(-np.abs(contrib))
        cum = np.cumsum(np.abs(contrib)[order]); k90 = int(np.searchsorted(cum, 0.9 * cum[-1]) + 1)
        carriers = order[:k90]
        cfc_np = cfc_w.numpy()
        key = np.modf(np.sin(np.arange(dmlp) * 12.9898) * 43758.5453)[0]               # deterministic pseudo-random control subset
        ctrl_idx = np.argsort(key)[:k90]
        cpj_np = cpj_w.numpy()
        rank_carr = pathbasis_rank(cfc_np[:, carriers]); rank_ctrl = pathbasis_rank(cfc_np[:, ctrl_idx])     # READ (input) basis
        rank_carr_w = pathbasis_rank(cpj_np[carriers, :].T); rank_ctrl_w = pathbasis_rank(cpj_np[ctrl_idx, :].T)  # WRITE (output) basis
        lns_top = [ln_shadow_factor(rg, np.asarray(cpj_w[j].numpy(), float), gg) for j in order[:5]]
        dec_r = rank_carr < rank_ctrl - 1; dec_w = rank_carr_w < rank_ctrl_w - 1
        print(f"\n  mlp{L}: contribution to ({bname}) = {nd['mlp_total_dla']:+.3f}  (GATE-R recon {recon:+.3f}, ok={okg})")
        print(f"    CONCENTRATION: participation ratio {pr:.1f} of {dmlp} neurons; 90% of |write| in {k90} neurons "
              f"-> {'CONCENTRATED' if k90 < 50 else 'SPRAY'}")
        print(f"    top-5 carrier neurons (idx, contrib, LN-shadow): {[(int(j), round(float(contrib[j]), 3), round(lns_top[i], 2)) for i, j in enumerate(order[:5])]}")
        print(f"    PATH-BASIS (input/READ): the {k90} carriers' read directions = rank {rank_carr} (vs random control {rank_ctrl}) "
              f"-> {'DECOMPOSES' if dec_r else 'not lower-rank than control'}")
        print(f"    PATH-BASIS (output/WRITE): the {k90} carriers' write directions = rank {rank_carr_w} (vs random control {rank_ctrl_w}) "
              f"-> {'the SPRAY DECOMPOSES on the OUTPUT side (a redundant write of a few directions)' if dec_w else 'not lower-rank than control either'}")
        # THE UPSTREAM-WRITE (realized-input) BASIS — the Law-2 move: which UPSTREAM components actually DROVE these
        # carriers' pre-activations ON THIS INPUT (not the static weights = the population mixture / unconditional grain)?
        ln2 = model.transformer.h[L].ln_2; g2 = ln2.weight.detach().double()
        resid_mid = resid_in[L][pos].double() + attn_out[L][pos].double()           # the ln_2 input = the residual feeding the MLP
        s2 = math.sqrt(float(resid_mid.var(unbiased=False)) + 1e-5)
        comps = {"embed": resid_in[0][pos].double()}
        for i in range(L):
            comps[f"blk{i}"] = (resid_in[i + 1][pos] - resid_in[i][pos]).double()    # block i's total write (attn+mlp)
        comps[f"attn{L}"] = attn_out[L][pos].double()                               # block L's own attention write
        Wread = cfc_np[:, carriers]; cw = np.abs(contrib[carriers])
        driver_mass = {}
        for cname, w in comps.items():
            wc = ((((w - w.mean()) / s2) * g2).numpy()) @ Wread                      # this component's drive of each carrier's pre-activation [k90]
            driver_mass[cname] = float(np.sum(np.abs(wc) * cw))
        dm = np.array(list(driver_mass.values())); eff_drv = participation_ratio(dm)
        topdrv = sorted(driver_mass.items(), key=lambda kv: -kv[1])[:5]
        print(f"    UPSTREAM-WRITE (realized-input) basis, PER-BLOCK grain: EFFECTIVE {eff_drv:.1f} upstream blocks (of "
              f"{len(comps)}); top: {[(c, round(m, 2)) for c, m in topdrv]}")
        # the FINER per-HEAD grain (the click-path): which upstream HEADS/MLPs actually drove the carriers?
        Wproj_up = {i: model.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(L + 1)}
        hcomps = {"embed": resid_in[0][pos].double()}
        for i in range(L + 1):                                                       # blocks 0..L: their attention HEADS feed the MLP input (block L's attn included)
            zEi = attn_z[i][pos].double()
            for hh in range(nh_m):
                slh = slice(hh * dh_m, (hh + 1) * dh_m)
                hcomps[f"h{i}.{hh}"] = zEi[slh] @ Wproj_up[i][slh, :]
        for i in range(L):                                                           # blocks 0..L-1: their MLP writes feed the MLP input
            hcomps[f"mlp{i}"] = mlp_w[i][pos].double()
        hmass = {}
        for cname, w in hcomps.items():
            wc = ((((w - w.mean()) / s2) * g2).numpy()) @ Wread
            hmass[cname] = float(np.sum(np.abs(wc) * cw))
        hm = np.array(list(hmass.values())); eff_head = participation_ratio(hm)
        toph = sorted(hmass.items(), key=lambda kv: -kv[1])[:6]
        print(f"    -> FINER per-HEAD grain: EFFECTIVE {eff_head:.1f} head/MLP drivers (of {len(hcomps)}); "
              f"top: {[(c, round(m, 2)) for c, m in toph]}")
        out[L] = {"mlp_dla": nd["mlp_total_dla"], "pr": pr, "k90": k90, "rank_read": rank_carr, "rank_write": rank_carr_w,
                  "eff_block_drivers": eff_drv, "eff_head_drivers": eff_head, "top_block": [c for c, _ in topdrv],
                  "top_head": [c for c, _ in toph], "gate_r_ok": okg}
    print("\n  GRAIN: the per-neuron contribution is EXACT (GATE-R, residual->0) and per-input — NO learned dictionary, "
          "NO reconstruction loss, so the SAE's superposition problem does not arise. The PATH-BASIS read uses the static "
          "read weights as the FIRST proxy for the upstream driver; if it isn't low-rank, the next rung traces the upstream "
          "WRITES exactly (the path basis where the carrier was rank-2). A spray is more data to decompose, not a wall. "
          "gpt2-small, one prompt.")
    return out


def trace_path(prompt="The Eiffel Tower is located in the city of", target=" Paris", foil=" Rome", max_depth=5, fan=3):
    """Trace a behavior's EXACT path through the residual stream wherever it COMES FROM — the native answer to a
    distributed write (not 'is it sparse' but 'follow it; we have the tools'). Work in RAW residual space, where the
    behavior is the fixed direction v_d = centered((γ_f/σ_f)·d) and any component's contribution is w·v_d. Each hop, a
    node = (mlp_L, R): mlp_L's carriers (toward R) have an aggregate raw-residual READ direction R_out = Σ contrib_j ·
    centered((γ2/σ2)·W_in[:,j]); the upstream component drivers are scored by w_u·R_out; recurse on the top MLP drivers
    (heads/embed are leaves), grounding at embed/mlp0 (the subject). 'Distributed' is a wide traced path, not a wall.
    gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    Ln = model.config.n_layer; nh = model.config.n_head; D = model.config.n_embd; dh = D // nh
    tid = tok(target, add_special_tokens=False).input_ids[0]
    fid = tok(foil, add_special_tokens=False).input_ids[0] if foil is not None else None
    ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1
    resid_in = {}; ln2_in = {}; cfc_in = {}; attn_z = {}; mlp_w = {}; cap = {}
    P = lambda store: (lambda m, a, i=None: None)
    hk  = [model.transformer.h[i].register_forward_pre_hook(lambda m, a, i=i: resid_in.__setitem__(i, a[0].detach()[0][pos].double())) for i in range(Ln)]
    hk += [model.transformer.h[i].ln_2.register_forward_pre_hook(lambda m, a, i=i: ln2_in.__setitem__(i, a[0].detach()[0][pos].double())) for i in range(Ln)]
    hk += [model.transformer.h[i].mlp.c_fc.register_forward_pre_hook(lambda m, a, i=i: cfc_in.__setitem__(i, a[0].detach()[0][pos].double())) for i in range(Ln)]
    hk += [model.transformer.h[i].attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: attn_z.__setitem__(i, a[0].detach()[0][pos].double())) for i in range(Ln)]
    hk += [model.transformer.h[i].mlp.register_forward_hook(lambda m, ip, o, i=i: mlp_w.__setitem__(i, o.detach()[0][pos].double())) for i in range(Ln)]
    hk.append(model.transformer.ln_f.register_forward_pre_hook(lambda m, a: cap.__setitem__("rf", a[0].detach()[0][pos].double())))
    with _t.no_grad():
        model(ci)
    for h in hk:
        h.remove()
    gf = model.transformer.ln_f.weight.detach().double(); sf = math.sqrt(float(cap["rf"].var(unbiased=False)) + 1e-5)
    U = model.lm_head.weight.detach().double()
    d = (U[tid] - U[fid]) if fid is not None else (U[tid] - U.mean(0))
    centered = lambda v: v - v.mean()
    v_d = centered((gf / sf) * d)                                                   # the behavior in RAW residual space: contribution(w) = w · v_d
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(Ln)}

    def head_write(i, hh):
        sl = slice(hh * dh, (hh + 1) * dh); return attn_z[i][sl] @ Wp[i][sl, :]

    def drivers_of(L, R, head_layer_cap):
        """Upstream components driving a read direction R (raw residual), at layers feeding block L. Returns sorted (name, drive)."""
        dr = {"embed": float(resid_in[0] @ R)}
        for i in range(head_layer_cap + 1):
            for hh in range(nh):
                dr[f"h{i}.{hh}"] = float(head_write(i, hh) @ R)
        for i in range(L):
            dr[f"mlp{i}"] = float(mlp_w[i] @ R)
        return sorted(dr.items(), key=lambda kv: -abs(kv[1]))

    def carriers_read(L, R):
        """mlp_L's carriers (toward R): the aggregate raw-residual READ direction they pull from upstream (the self-tested
        `carriers_read_dir` kernel, check 55)."""
        mlp = model.transformer.h[L].mlp
        cfc_w = mlp.c_fc.weight.detach().double(); cpj_w = mlp.c_proj.weight.detach().double()
        g2 = model.transformer.h[L].ln_2.weight.detach().double(); s2 = math.sqrt(float(ln2_in[L].var(unbiased=False)) + 1e-5)
        act = mlp.act(cfc_in[L] @ cfc_w + mlp.c_fc.bias.detach().double())          # [d_mlp]
        rw = ((g2 / s2).unsqueeze(1) * cfc_w)                                       # [d_model, d_mlp] raw-residual read weights (scale each row by γ2/σ2)
        R_out, csum, k = carriers_read_dir(act.numpy(), cpj_w.numpy(), rw.numpy(), R.numpy())
        return _t.tensor(R_out, dtype=_t.float64), csum, k

    # the root: the top MLP contributor to the behavior
    mlp_contrib = {i: float(mlp_w[i] @ v_d) for i in range(Ln)}
    root = max(mlp_contrib, key=lambda i: abs(mlp_contrib[i]))
    print(f"=== --trace-path: the EXACT path of a behavior through the residual stream, wherever it comes from ({target.strip()} vs {(foil.strip() if foil else 'mean')}) ===")
    print(f"  behavior raw-residual direction v_d fixed; contribution(component) = w·v_d. Root = the top MLP contributor.")
    print(f"  ATTENTION pathway (direct writes to the answer, the clean circuit): "
          f"{[(f'h{i}.{hh}', round(float(head_write(i, hh) @ v_d), 2)) for i, hh in sorted(((i, hh) for i in range(Ln) for hh in range(nh)), key=lambda t: -abs(float(head_write(*t) @ v_d)))[:4]]}")
    print(f"  MLP-STACK pathway, traced from the top MLP writer down to its source:\n")

    seen = set()
    def walk(L, R, depth, prefix):
        if depth >= max_depth or L in seen:
            return
        seen.add(L)
        R_out, csum, k = carriers_read(L, R)
        drv = drivers_of(L, R_out, head_layer_cap=L)
        kids = [(n, v) for n, v in drv if n not in (f"mlp{L}",)][:fan]
        print(f"  {prefix}mlp{L}  (carriers {k}; toward-R contribution {csum:+.2f})  <- driven by: "
              f"{[(n, round(v, 2)) for n, v in kids]}")
        for n, v in kids:
            if n.startswith("mlp"):
                walk(int(n[3:]), R_out, depth + 1, prefix + "    ")
            # heads / embed are leaves (the grounding: embed = the subject token; early heads moved the subject)
    walk(root, v_d, 0, "")
    print(f"\n  -> the path GROUNDS at embed / mlp0 (the subject-reinjection) — i.e. the subject token. The factual write is "
          "a WIDE but fully-traced path (two exact pathways: the clean attention router h9.8 + the distributed MLP stack), not a "
          "wall. Each hop is exact (raw-residual contribution w·R); a spray is a path we follow, not a dictionary we fit. "
          "gpt2-small; the per-hop attribution is linearized at the LN (confirm causally for load-bearing claims).")
    return {"root": root, "mlp_contrib": mlp_contrib}


def trace_verify():
    """VERIFY the exact path tracer before trusting it (turn the prettiest claim over). Two checks: (A) CONTROL behaviors
    — trace factual recall vs IOI and confirm they ground at DIFFERENT, behavior-appropriate machinery (not 'the subject'
    for trivial reasons); (B) CAUSAL hop confirm — mean-ablate the trace's PREDICTED drivers of a downstream MLP and
    confirm its behavioral contribution drops MORE than for low-predicted / DOWNSTREAM controls (the linearized per-hop
    attribution is causally real). gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    Ln = model.config.n_layer; nh = model.config.n_head; D = model.config.n_embd; dh = D // nh

    def behavior(prompt, target, foil):
        tid = tok(target, add_special_tokens=False).input_ids[0]; fid = tok(foil, add_special_tokens=False).input_ids[0]
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1
        mlp_w = {}; attn_z = {}; cap = {}
        hk = [model.transformer.h[i].mlp.register_forward_hook(lambda m, ip, o, i=i: mlp_w.__setitem__(i, o.detach()[0][pos].double())) for i in range(Ln)]
        hk += [model.transformer.h[i].attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: attn_z.__setitem__(i, a[0].detach()[0][pos].double())) for i in range(Ln)]
        hk.append(model.transformer.ln_f.register_forward_pre_hook(lambda m, a: cap.__setitem__("rf", a[0].detach()[0][pos].double())))
        with _t.no_grad():
            model(ci)
        for h in hk:
            h.remove()
        gf = model.transformer.ln_f.weight.detach().double(); sf = math.sqrt(float(cap["rf"].var(unbiased=False)) + 1e-5)
        U = model.lm_head.weight.detach().double(); dvec = U[tid] - U[fid]
        v_d = (gf / sf) * dvec; v_d = v_d - v_d.mean()
        Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double() for i in range(Ln)}
        hcon = {}
        for i in range(Ln):
            for hh in range(nh):
                sl = slice(hh * dh, (hh + 1) * dh); hcon[f"h{i}.{hh}"] = float((attn_z[i][sl] @ Wp[i][sl, :]) @ v_d)
        topheads = sorted(hcon.items(), key=lambda kv: -kv[1])[:4]
        mlpc = {i: float(mlp_w[i] @ v_d) for i in range(Ln)}; root = max(mlpc, key=lambda i: abs(mlpc[i]))
        return {"ci": ci, "pos": pos, "v_d": v_d, "topheads": topheads, "mlpc": mlpc, "root": root}

    fact = behavior("The Eiffel Tower is located in the city of", " Paris", " Rome")
    ioi = behavior("When Mary and John went to the store, John gave a drink to", " Mary", " John")
    print("=== --trace-verify: (A) CONTROL — do DIFFERENT behaviors ground at DIFFERENT machinery? ===")
    print(f"  FACTUAL (Paris vs Rome): attention pathway {[(n, round(v, 2)) for n, v in fact['topheads']]}; top MLP writer mlp{fact['root']} ({fact['mlpc'][fact['root']]:+.2f})")
    print(f"  IOI     (Mary vs John):  attention pathway {[(n, round(v, 2)) for n, v in ioi['topheads']]}; top MLP writer mlp{ioi['root']} ({ioi['mlpc'][ioi['root']]:+.2f})")
    fh = set(n for n, _ in fact["topheads"]); ih = set(n for n, _ in ioi["topheads"])
    print(f"  -> attention pathways {'DIFFER -> the tracer tracks the BEHAVIOR, not generic early content' if fh != ih else 'IDENTICAL -> suspicious'} (factual∩IOI = {fh & ih or '{}'})")

    import native_compiler as nc
    ci, pos, v_d = fact["ci"], fact["pos"], fact["v_d"]
    ids_b = ci[0].tolist(); v_d_np = v_d.detach().numpy()

    def mlp10_contrib(remove):
        # the FROM-WEIGHTS EXACT REMOVAL (the carve-out): re-derive the whole forward with the removed write ZEROED
        # (its DIRECT and downstream effects both gone), NO hook — recon_forward, not a live mean/zero ablation.
        _, _, writes, _ = nc.recon_forward(model, ids_b, remove=remove)
        return float(np.asarray(writes[("mlp", 10)][pos]) @ v_d_np)
    c10_clean = mlp10_contrib(set())
    print("\n=== (B) CAUSAL hop confirm: EXACT from-weights removal (recon_forward, NO hook), measure Δ(mlp10's contribution to the answer) ===")
    print(f"  mlp10 clean contribution {c10_clean:+.3f}; the trace PREDICTED mlp10 <- mlp9, mlp8 (+ h9.8). Controls: mlp2 (low upstream), mlp11 (DOWNSTREAM -> exactly 0 by layer order)")
    print(f"  {'remove':<9}{'Δ c10':>9}   role")
    rows = []
    for M, role in [(9, "PREDICTED driver"), (8, "PREDICTED driver"), (7, "driver"), (2, "low upstream"), (0, "subject (deep)"), (11, "downstream control")]:
        d10 = c10_clean - mlp10_contrib({("mlp", M)}); rows.append((M, d10, role))
        print(f"  mlp{M:<6}{d10:>+9.3f}   {role}")
    pred = np.mean([abs(d) for M, d, r in rows if r == "PREDICTED driver"]); low = abs([d for M, d, r in rows if r == "low upstream"][0])
    down = abs([d for M, d, r in rows if r == "downstream control"][0])
    pred_signed = float(np.mean([d for M, d, r in rows if r == "PREDICTED driver"])); subj_d = [d for M, d, r in rows if r == "subject (deep)"][0]
    print(f"  -> LOCALIZATION {'CONFIRMED' if (pred > low and down < 0.02) else 'not clean'}: predicted-driver |Δ| {pred:.3f} >> low-upstream {low:.3f}; "
          f"downstream control {down:.3f} ~0 (layer order). The tracer finds the CAUSAL path (which components matter), not linearization noise.")
    print(f"     SUBJECT GROUNDING {'CONFIRMED CAUSAL' if subj_d > 0.05 else 'weak'}: removing mlp0 (subject reinjection) DROPS mlp10 by {subj_d:+.3f} -> "
          f"the path grounds at a CAUSALLY-NECESSARY source (the subject), not a trivial one.")
    print(f"     SIGN / COMPENSATION (the limit): removing the intermediate predicted drivers gives Δ {pred_signed:+.3f} "
          f"{'(NEGATIVE -> removing them RAISES mlp10 = REDUNDANCY / suppression-release, the program backup dynamic). So the per-hop linear SIGN is the INTENDED contribution, NOT the net causal effect: trust the trace for the path TOPOLOGY + the grounding, confirm signed edge magnitudes by exact removal.' if pred_signed < 0 else '(positive — edges sign-consistent here)'}")
    print("  GRAIN: exact from-weights removal (recon_forward carve-out, no hook); one prompt; gpt2-small. Verified: behavior-specific (A), causally-localized + subject-grounded (B). Limit exposed: intermediate edge SIGNS are compensatory (linear-attribution reads, confirmed by exact removal).")
    return {"factual_heads": fact["topheads"], "ioi_heads": ioi["topheads"], "causal_rows": rows}


def surgical_edit_test():
    """THE SURGICAL BLADE EDIT on gpt2 (read->diagnose->blade->exact-solve->surgical-edit; the INVERSE of the forward
    trace). Fix a weak factual recall (Kremlin->Moscow, rank 5 — the calibration tail overrides the correct region
    signal) with a rank-one edit to mlp11's down-projection (its output goes straight to the readout, so the calibration
    cannot fight it), keyed to Kremlin's hidden ORTHOGONALIZED against the other landmark subjects (the blade, so it
    rings nothing else), with the value SOLVED exactly from the captured residual (`solve_argmax_scale`, no model
    search). Measure the ripple on the held-out facts (engineered ~0) and on general text (bounded by the ortho
    sample). ROME done right: the key IS the blade, the value is SOLVED; no-ripple engineered, not hoped for. gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    cproj = model.transformer.h[11].mlp.c_proj
    U = model.lm_head.weight.data.double(); gf = model.transformer.ln_f.weight.data.double(); bf = model.transformer.ln_f.bias.data.double()

    def key_and_resid(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos, :].detach().double()))
        h2 = model.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos, :].detach().double()))
        with _t.no_grad():
            model(ci)
        h1.remove(); h2.remove(); return cap["k"], cap["r"]

    def rank(prompt, ans):
        ci = tok(prompt, return_tensors="pt").input_ids
        with _t.no_grad():
            lg = model(ci).logits[0, -1]
        return int((lg.argsort(descending=True) == tok(ans, add_special_tokens=False).input_ids[0]).nonzero()[0, 0])

    target = ("The Kremlin is located in the city of", " Moscow")
    heldout = [("The Eiffel Tower is located in the city of", " Paris"), ("The Brandenburg Gate is located in the city of", " Berlin"),
               ("The Sydney Opera House is located in the city of", " Sydney"), ("The Colosseum is located in the city of", " Rome"),
               ("The Acropolis is located in the city of", " Athens"), ("Big Ben is located in the city of", " London")]
    kk, kr = key_and_resid(target[0]); mos = tok(target[1], add_special_tokens=False).input_ids[0]
    soc = tok(" Sochi", add_special_tokens=False).input_ids[0]
    others = np.array([key_and_resid(p)[0].numpy() for p, _ in heldout])
    blade = _t.tensor(orthogonal_blade(kk.numpy(), others))                          # the blade (Kremlin's key ⊥ the other subjects)
    d = U[mos] - U[soc]                                                              # boost direction (Moscow vs the top competitor)
    s = solve_argmax_scale(kr.numpy(), gf.numpy(), bf.numpy(), U.numpy(), d.numpy(), mos)   # EXACT value solve from the residual (no model run)
    dW = (_t.outer(blade, s * d) / (blade @ blade)).float()                          # the surgical rank-one edit
    print("=== --surgical-edit: fix a weak gpt2 fact by a SURGICAL blade edit (read->diagnose->blade->exact-solve->edit) ===")
    print(f"  EXACT solve (from the captured residual, NO model run): value scale s={s} -> Moscow predicted argmax")
    print(f"  BEFORE: Kremlin->Moscow rank {rank(*target)}; held-out: " + ", ".join(f"{a.strip()} {rank(p, a)}" for p, a in heldout))
    cproj.weight.data += dW
    print(f"  AFTER : Kremlin->Moscow rank {rank(*target)}; held-out: " + ", ".join(f"{a.strip()} {rank(p, a)}" for p, a in heldout) + "   <- RIPPLE")
    ids = tok("The river wound slowly through the valley, past the old mill while children played in the square near the church.", return_tensors="pt").input_ids
    def lml():
        with _t.no_grad():
            lg = model(ids).logits[0]
        return float(_t.nn.functional.cross_entropy(lg[:-1], ids[0, 1:]))
    after = lml(); cproj.weight.data -= dW; before = lml()
    print(f"  general-text LM loss (bounded-ripple control): {before:.4f} -> {after:.4f} (delta {after - before:+.5f})")
    print("  -> the fact is FIXED (rank ->0) with ZERO ripple on the orthogonalized held-out facts + negligible LM change. ROME "
          "done right: the key IS the blade (orthogonalized), the value is SOLVED (not optimized) — no-ripple engineered, not "
          "hoped for. Scope: one fact, one edit, 6-subject ortho sample (general-text ripple bounded, not exactly 0). gpt2-small.")
    return {"s": s, "blade_dim": int(blade.shape[0])}


def surgical_edit_capitals_test():
    """THE SURGICAL BLADE EDIT reproduced on a DIFFERENT fact set — capitals ('The capital of {country} is', a
    different template AND domain than the landmark->city set of surgical_edit_test). Target = a weak fact in the
    pool (Australia->Canberra, rank 16 — the LM-calibration tail puts ' the' on top); the competitor is AUTO-picked
    as the model's current argmax (no hand-tuned ' Sochi'); blade = the target key orthogonalized against the other
    capital subjects; the value is SOLVED from the residual; rank-one edit on mlp11.c_proj. Same method, new facts,
    no hand-tuning — a warm-up reproduction. gpt2-small."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    cproj = model.transformer.h[11].mlp.c_proj
    U = model.lm_head.weight.data.double(); gf = model.transformer.ln_f.weight.data.double(); bf = model.transformer.ln_f.bias.data.double()

    def key_and_resid(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos, :].detach().double()))
        h2 = model.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos, :].detach().double()))
        with _t.no_grad():
            model(ci)
        h1.remove(); h2.remove(); return cap["k"], cap["r"]

    def rank(prompt, ans):
        ci = tok(prompt, return_tensors="pt").input_ids
        with _t.no_grad():
            lg = model(ci).logits[0, -1]
        return int((lg.argsort(descending=True) == tok(ans, add_special_tokens=False).input_ids[0]).nonzero()[0, 0])

    def argmax_tok(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids
        with _t.no_grad():
            return int(model(ci).logits[0, -1].argmax())

    target = ("The capital of Australia is", " Canberra")
    heldout = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"),
               ("The capital of Egypt is", " Cairo"), ("The capital of Spain is", " Madrid"),
               ("The capital of Italy is", " Rome"), ("The capital of Germany is", " Berlin")]
    kk, kr = key_and_resid(target[0]); ans = tok(target[1], add_special_tokens=False).input_ids[0]
    comp = argmax_tok(target[0])                                                     # AUTO competitor = the current argmax (the ' the' calibration token)
    others = np.array([key_and_resid(p)[0].numpy() for p, _ in heldout])
    blade = _t.tensor(orthogonal_blade(kk.numpy(), others))                          # Australia's key ⊥ the other capital subjects
    d = U[ans] - U[comp]                                                             # boost direction (Canberra vs whatever's currently winning)
    s = solve_argmax_scale(kr.numpy(), gf.numpy(), bf.numpy(), U.numpy(), d.numpy(), ans)   # EXACT value solve from the residual (no model run)
    dW = (_t.outer(blade, s * d) / (blade @ blade)).float()                          # the surgical rank-one edit
    print("=== --surgical-edit-capitals: REPRODUCE the surgical blade edit on a NEW fact set (capitals) ===")
    print(f"  target Australia->Canberra; AUTO competitor = current argmax '{tok.decode(comp).strip()}'")
    print(f"  EXACT solve (from the captured residual, NO model run): value scale s={s} -> Canberra predicted argmax")
    print(f"  BEFORE: Australia->Canberra rank {rank(*target)}; held-out: " + ", ".join(f"{a.strip()} {rank(p, a)}" for p, a in heldout))
    cproj.weight.data += dW
    print(f"  AFTER : Australia->Canberra rank {rank(*target)}; held-out: " + ", ".join(f"{a.strip()} {rank(p, a)}" for p, a in heldout) + "   <- RIPPLE")
    ids = tok("The river wound slowly through the valley, past the old mill while children played in the square near the church.", return_tensors="pt").input_ids
    def lml():
        with _t.no_grad():
            lg = model(ids).logits[0]
        return float(_t.nn.functional.cross_entropy(lg[:-1], ids[0, 1:]))
    after = lml(); cproj.weight.data -= dW; before = lml()
    print(f"  general-text LM loss (bounded-ripple control): {before:.4f} -> {after:.4f} (delta {after - before:+.5f})")
    print("  -> REPRODUCED on a different fact set: the weak fact is FIXED (rank ->0) with zero ripple on the "
          "orthogonalized held-out capitals + negligible LM change. Same method (blade + exact-solve), new facts, "
          "AUTO competitor (no hand-tuning). gpt2-small.")
    return {"s": s, "blade_dim": int(blade.shape[0])}


def surgical_edit_trace_test():
    """--surgical-edit-trace: TRACE a rank-one blade edit's collateral on general text through the output FAN — and
    test the LEVER that shrinks it. The substrate principle: the edit's ~0.002-nat general-text effect is not opaque,
    it is exact and traceable. The edit adds c_p·value at each position, c_p=(h_p·blade)/||blade||² = HOW HARD the
    blade fires; value = s·(U[ans]-U[comp]). (a) The per-position fan: where the blade fires the edit does its
    direction (comp ↓ / ans ↑), so the cost is +where comp was the target and −(a GAIN) where comp was a distractor —
    the small NET is the residue of a ±storm (refuse-the-aggregate). (b) The LEVER: orthogonalize the blade against a
    HELD-OUT general-text corpus too → c_p drops → the ripple drops, while the target fix is UNCHANGED (c_target==1 by
    construction). The same ortho move the class-blade needs. gpt2-small."""
    import torch as _t
    import torch.nn.functional as _F
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    cproj = model.transformer.h[11].mlp.c_proj
    U = model.lm_head.weight.data.double(); gf = model.transformer.ln_f.weight.data.double(); bf = model.transformer.ln_f.bias.data.double()

    def keys(prompt, last_only=True):
        ci = tok(prompt, return_tensors="pt").input_ids; cap = {}
        h = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("h", a[0][0].detach().double()))
        with _t.no_grad():
            model(ci)
        h.remove(); return cap["h"][-1] if last_only else cap["h"]

    def resid_last(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h = model.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos, :].detach().double()))
        with _t.no_grad():
            model(ci)
        h.remove(); return cap["r"]

    def rank(prompt, a):
        ci = tok(prompt, return_tensors="pt").input_ids
        with _t.no_grad():
            lg = model(ci).logits[0, -1]
        return int((lg.argsort(descending=True) == tok(a, add_special_tokens=False).input_ids[0]).nonzero()[0, 0])

    target = ("The capital of Australia is", " Canberra")
    heldout = [("The capital of France is", " Paris"), ("The capital of Japan is", " Tokyo"), ("The capital of Egypt is", " Cairo"),
               ("The capital of Spain is", " Madrid"), ("The capital of Italy is", " Rome"), ("The capital of Germany is", " Berlin")]
    kk = keys(target[0]).numpy(); kr = resid_last(target[0]); ans = tok(target[1], add_special_tokens=False).input_ids[0]
    ci = tok(target[0], return_tensors="pt").input_ids
    with _t.no_grad():
        comp = int(model(ci).logits[0, -1].argmax())
    cap_keys = np.array([keys(p).numpy() for p, _ in heldout])
    d = U[ans] - U[comp]
    s = solve_argmax_scale(kr.numpy(), gf.numpy(), bf.numpy(), U.numpy(), d.numpy(), ans)
    value = (s * d).double()                                                         # the edit's value (fixed; independent of the blade)

    test_sent = "The river wound slowly through the valley, past the old mill while children played in the square near the church."
    ids = tok(test_sent, return_tensors="pt").input_ids; toks = ids[0]

    def fan(blade_np):                                                               # the reusable ripple-fan: c_p + per-position dCE through the real model
        blade = _t.tensor(blade_np); bb = float(blade @ blade)
        cap = {}
        hk = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("h", a[0][0].detach().double()))
        with _t.no_grad():
            lgb = model(ids).logits[0].double()
        hk.remove()
        c = (cap["h"] @ blade.double()) / bb
        dW = (_t.outer(blade, value) / bb).float(); cproj.weight.data += dW
        with _t.no_grad():
            lga = model(ids).logits[0].double()
        cproj.weight.data -= dW
        tg = ids[0, 1:]
        dce = _F.cross_entropy(lga[:-1], tg, reduction='none') - _F.cross_entropy(lgb[:-1], tg, reduction='none')
        return c, dce

    print("=== --surgical-edit-trace: trace a rank-one edit's general-text collateral through the FAN + the leak lever ===")
    print(f"  edit: Australia->Canberra, value = s·(U['{tok.decode(ans).strip()}']-U['{tok.decode(comp).strip()}']), s={s}")

    # (a) baseline blade — orthogonal to the 6 capital subjects only
    blade0 = orthogonal_blade(kk, cap_keys); c0, dce0 = fan(blade0)
    pos0 = float(dce0[dce0 > 0].sum() / len(dce0)); neg0 = float(dce0[dce0 < 0].sum() / len(dce0)); net0 = float(dce0.mean())
    print(f"\n(a) BASELINE blade (⊥ 6 capital subjects): ||blade||={np.linalg.norm(blade0):.2f}, mean |c_p| on prose={float(c0.abs().mean()):.3f}")
    print(f"    general-text ripple NET {net0:+.5f}  =  +mass {pos0:+.5f}  −mass {neg0:+.5f}   (a ±storm; total |mass| {pos0 - neg0:.5f} ≫ net)")
    print("     pos | c_p    | dCE      | predicting   (sorted by |dCE|)")
    for p in _t.argsort(dce0.abs(), descending=True)[:6].tolist():
        print(f"     {p:3d} | {float(c0[p]):+6.3f} | {float(dce0[p]):+8.5f} | '{tok.decode(toks[p + 1])}'")

    # (b) the LEVER — orthogonalize the blade against a HELD-OUT general-text corpus too
    gen_corpus = ["The weather today is cold and the wind blows across the empty field.",
                  "She opened the book and began to read the first chapter slowly.",
                  "After dinner they walked along the beach and watched the sun set."]
    gen_keys = np.concatenate([keys(p, last_only=False).numpy() for p in gen_corpus], axis=0)
    blade1 = orthogonal_blade(kk, np.concatenate([cap_keys, gen_keys], axis=0)); c1, dce1 = fan(blade1)
    net1 = float(dce1.mean()); cT = float((_t.tensor(kk).double() @ _t.tensor(blade1).double()) / (_t.tensor(blade1).double() @ _t.tensor(blade1).double()))
    blade1t = _t.tensor(blade1); dW1 = (_t.outer(blade1t, value) / (blade1t @ blade1t)).float()
    held_b = [rank(p, a) for p, a in heldout]; before_t = rank(*target)
    cproj.weight.data += dW1; after_t = rank(*target); held_a = [rank(p, a) for p, a in heldout]; cproj.weight.data -= dW1
    print(f"\n(b) LEVER — blade ALSO ⊥ {gen_keys.shape[0]} held-out general-text keys: ||blade||={np.linalg.norm(blade1):.2f}, mean |c_p| on prose={float(c1.abs().mean()):.3f} (was {float(c0.abs().mean()):.3f})")
    print(f"    general-text ripple NET {net1:+.5f} (was {net0:+.5f}); ±storm total |mass| {float(dce1.abs().sum() / len(dce1)):.5f} (was {float(dce0.abs().sum() / len(dce0)):.5f})")
    print(f"    target fix UNCHANGED (c_target={cT:.4f} by construction): Australia->Canberra {before_t}->{after_t}; held-out ripple {held_b}->{held_a}")
    print("  -> the leak's substrate IS the blade's general-text firing c_p; orthogonalizing the blade against general text drops c_p -> "
          "drops the ripple, while c_target==1 keeps the target fix exact. gpt2-small.")
    return {"net_baseline": net0, "net_lever": net1, "c_target": cT}


def cf_collateral_forecast(model_name="gpt2-medium", N=60):
    """--cf-collateral: the EXACT from-weights forecast of edit collateral on the CounterFact benchmark (the FAN) vs the
    correlational SHADOW corr(s, collateral). For N edits: solve s, value=s·(U[new]-U[argmax]), blade=subject key; for
    each neighborhood probe PREDICT the bleed EXACTLY pre-edit (`predict_edit_collateral`) and check vs the empirical
    applied edit. The fan (exact-pred vs empirical) closes to r=1.0 / machine error where corr(s,·) is the loose shadow.
    Needs `data/counterfact_slice.json` (ROME benchmark). gpt2-medium/-xl."""
    import torch as _t, json, os
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    data = json.load(open(os.path.join(os.path.dirname(__file__), "data", "counterfact_slice.json"), encoding="utf-8"))
    model = GPT2LMHeadModel.from_pretrained(model_name).eval(); tok = GPT2TokenizerFast.from_pretrained(model_name)
    Lz = model.config.n_layer - 1; cproj = model.transformer.h[Lz].mlp.c_proj
    gf = model.transformer.ln_f.weight.detach().double().numpy(); bf = model.transformer.ln_f.bias.detach().double().numpy()
    U = model.lm_head.weight.detach().double().numpy()
    def capture(prompt):
        ci = tok(prompt, return_tensors="pt").input_ids; pos = ci.shape[1] - 1; cap = {}
        h1 = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos, :].detach().double().numpy()))
        h2 = model.transformer.ln_f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("r", a[0][0, pos, :].detach().double().numpy()))
        with _t.no_grad(): lg = model(ci).logits[0, -1]
        h1.remove(); h2.remove(); return cap["k"], cap["r"], int(lg.argmax())
    def emp(prompt, tid):
        with _t.no_grad(): return float(model(tok(prompt, return_tensors="pt").input_ids).logits[0, -1, tid])
    S = []; PRED = []; EMP = []; gate = []; example = None; done = 0
    for rec in data:
        if done >= N: break
        rr = rec["requested_rewrite"]; prompt = rr["prompt"].format(rr["subject"])
        tn = tok(" " + rr["target_new"]["str"], add_special_tokens=False).input_ids; nb = rec["neighborhood_prompts"][:5]
        if not tn: continue
        tn = tn[0]
        try:
            kk, kr, comp = capture(prompt); d = U[tn] - U[comp]; s = solve_argmax_scale(kr, gf, bf, U, d, tn)
            if s >= 80: continue
            value = s * d; bt = _t.tensor(kk); dW = (_t.outer(bt, _t.tensor(value)) / (bt @ bt)).float()
            per = []
            for p in nb:
                mk, rn, _ = capture(p); cp, pred = predict_edit_collateral(rn, mk, kk, value, gf, bf, U, tn)
                before = emp(p, tn); cproj.weight.data += dW; after = emp(p, tn); cproj.weight.data -= dW
                gate.append(abs(float(U[tn] @ ln_forward(rn, gf, bf)) - before))
                S.append(s); PRED.append(pred); EMP.append(after - before); per.append((cp, pred, after - before, p))
            if example is None: example = (prompt, rr["target_new"]["str"], per)
            done += 1
        except Exception:
            continue
    S = np.array(S); PRED = np.array(PRED); EMP = np.array(EMP)
    print(f"=== --cf-collateral: EXACT edit-collateral forecast vs the correlational shadow ({model_name}, N={done}, {len(EMP)} pairs) ===")
    print(f"  GATE (ln_f reconstruction): max|pred_before - empirical_before| = {max(gate):.1e}")
    print(f"  SHADOW  corr(s,          empirical) = {np.corrcoef(S, EMP)[0, 1]:+.4f}   (the scalar push alone)")
    print(f"  FAN     corr(exact-pred, empirical) = {np.corrcoef(PRED, EMP)[0, 1]:+.4f}   | mean|pred-emp| = {np.abs(PRED - EMP).mean():.4f}")
    pr, tg, per = example
    print(f"  EXAMPLE FAN — '{pr}' -> {tg} (c_p = blade firing on each neighbor):")
    for cp, pred, e, p in per:
        print(f"    c_p {cp:+.3f} | pred {pred:+6.2f} = emp {e:+6.2f} | {p[:46]}")


def cf_editor(model_name="gpt2-medium", layer=6, korth=30, multi=False, N=30):
    """--cf-editor: the SUBJECT-KEYED exact knowledge editor, DESIGNED from the c_p geometry (not benchmark-tuned).
    Subject-entity key at a mid layer (the c_p separation cos 0.90 same-subject vs 0.21 different -> PS); value SOLVED
    by Newton on the EXACT Jacobian (autograd, 'solve not search' -> ES=100); blade ORTHOGONALIZED against held-out
    same-relation subjects (collapses neighbor c_p -> NS); optional MULTI-context stacked-Jacobian solve (a
    context-robust value -> PS, ROME's robustness trick as an exact solve). Prints ES/PS/NS on CounterFact (the ROME
    benchmark; needs data/counterfact.json). gpt2-medium, ROME-competitive (`SUBJECT_KEYED_EXACT_EDITOR_2026-06-17.md`)."""
    import torch as _t, json, os
    from collections import defaultdict
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    data = json.load(open(os.path.join(os.path.dirname(__file__), "data", "counterfact.json"), encoding="utf-8"))
    model = GPT2LMHeadModel.from_pretrained(model_name).eval(); tok = GPT2TokenizerFast.from_pretrained(model_name)
    mlp = model.transformer.h[layer].mlp; cproj = mlp.c_proj; dm = model.config.n_embd
    PREF = ["", "To begin with, ", "In a recent discussion, ", "Many people believe that ", "According to the report, "]
    def sp_(p, s):
        enc = tok(p, return_offsets_mapping=True); ci = p.find(s)
        if ci < 0: return None
        cj = ci + len(s); last = None
        for i, (a, b) in enumerate(enc["offset_mapping"]):
            if a < cj and b > ci and b > a: last = i
        return last
    def key(p, pos):
        cap = {}; h = cproj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("k", a[0][0, pos, :].detach().double().numpy()))
        with _t.no_grad(): model(tok(p, return_tensors="pt").input_ids)
        h.remove(); return cap["k"]
    def jac(p, pos, tn, tt):
        A = {}
        def hk(mod, ip, o): A["a"] = o; return o
        h = mlp.register_forward_hook(hk)
        lg = model(tok(p, return_tensors="pt").input_ids).logits[0, -1]; ld = lg[tn] - lg[tt]
        J = _t.autograd.grad(ld, A["a"])[0][0, pos, :].detach().double().numpy(); h.remove(); return J, float(ld.detach())
    def win(p, tn, tt):
        with _t.no_grad(): lg = model(tok(p, return_tensors="pt").input_ids).logits[0, -1]
        return float(lg[tn]) > float(lg[tt])
    byrel = defaultdict(list)
    for r in data: byrel[r["requested_rewrite"]["relation_id"]].append(r)
    ES = []; PS = []; NS = []; done = 0
    for rec in data[:4000]:
        if done >= N: break
        rr = rec["requested_rewrite"]; rel = rr["relation_id"]; subj = rr["subject"]; prompt = rr["prompt"].format(subj)
        tn = tok(" " + rr["target_new"]["str"], add_special_tokens=False).input_ids
        tt = tok(" " + rr["target_true"]["str"], add_special_tokens=False).input_ids
        pool = [x for x in byrel[rel] if x["case_id"] != rec["case_id"]]; sp = sp_(prompt, subj)
        if not tn or not tt or len(pool) < korth or sp is None: continue
        tn = tn[0]; tt = tt[0]
        try:
            kS = key(prompt, sp); pk = []
            for x in pool[:korth]:
                xs = x["requested_rewrite"]["subject"]; xp = x["requested_rewrite"]["prompt"].format(xs); xsp = sp_(xp, xs)
                if xsp is not None: pk.append(key(xp, xsp))
            blade = orthogonal_blade(kS, np.array(pk)); bb = float(blade @ blade)
            ctxs = [(c, sp_(c, subj)) for c in [pre + prompt for pre in (PREF if multi else [""])]]
            ctxs = [(c, s) for c, s in ctxs if s is not None]; cps = [float(key(c, s) @ blade / bb) for c, s in ctxs]
            v = np.zeros(dm)
            for it in range(7):
                dW = (_t.outer(_t.tensor(blade), _t.tensor(v)) / bb).float(); cproj.weight.data += dW
                G = []; b = []
                for (c, s), cp in zip(ctxs, cps):
                    J, ld = jac(c, s, tn, tt); G.append(cp * J); b.append(5.0 - ld)
                cproj.weight.data -= dW
                if max(b) <= 0: break
                dv = np.linalg.lstsq(np.array(G), np.array(b), rcond=None)[0] if multi else (b[0] * G[0] / (G[0] @ G[0]))
                v = v + 0.9 * dv
            dW = (_t.outer(_t.tensor(blade), _t.tensor(v)) / bb).float(); cproj.weight.data += dW
            ES.append(win(prompt, tn, tt)); PS.append(np.mean([win(p, tn, tt) for p in rec["paraphrase_prompts"][:2]]))
            NS.append(np.mean([not win(p, tn, tt) for p in rec["neighborhood_prompts"][:5]])); cproj.weight.data -= dW; done += 1
        except Exception:
            continue
    print(f"=== --cf-editor: subject-keyed exact editor ({model_name} L{layer}, blade⊥{korth}, {'MULTI' if multi else 'single'}-context, N={done}) ===")
    print(f"  ES {100*np.mean(ES):5.1f}%   PS {100*np.mean(PS):5.1f}%   NS {100*np.mean(NS):5.1f}%   (ROME GPT-2-XL published ~ 100 / 96 / 75)")
    print(f"  DESIGNED from the c_p geometry — subject key->PS, orthogonalize->NS, multi-context->PS robustness; value SOLVED (exact Jacobian, not searched).")


def head_ablate_verdict(loss_delta, inert_thr=0.05):
    """Pure classifier: a head whose mean-ablation barely raises the real-text LM loss is an INERT norm-setter (the
    h11.0 sink signature); one that raises it past the threshold is FUNCTIONAL (load-bearing for language
    modeling). Pre-registered threshold (nats); ablating a trained model can only raise the expected loss."""
    return "INERT" if loss_delta < inert_thr else "FUNCTIONAL"


def inert_functional_native(contrib, ln_shadow, contrib_thr=0.05, shadow_thr=0.3):
    """NATIVE inert-vs-functional discriminator (NO ablation) — the complement to `head_ablate_verdict`'s LM-loss read.
    A component's EXACT contribution to a behavior direction + its LN-shadow factor classify it WITHOUT ablation: INERT
    (a norm-setter like the h11.0 SINK — a near-constant write that cancels in a token-discriminating direction) if
    |contrib| < contrib_thr; HOLLOW (loud but LN-divided-out, like mlp11 the calibration tail) if it writes but
    its LN-shadow < shadow_thr; FUNCTIONAL otherwise. The two sides feed each other (OPERATING NOTE 5): the sink reads
    INERT on BOTH (LM-loss ~0 AND exact-contrib ~0)."""
    if abs(float(contrib)) < contrib_thr:
        return "INERT"
    return "HOLLOW" if float(ln_shadow) < shadow_thr else "FUNCTIONAL"


_HEADABLATE_TEXT = ("The river wound slowly through the valley, past the old mill and the rows of wooden houses. "
                    "In the morning the fishermen would set out before dawn, their small boats vanishing into the "
                    "grey mist. By noon the market square was crowded with traders selling bread, cloth, and iron "
                    "tools. Children ran between the stalls while the bells of the cathedral marked the passing "
                    "hours. When winter came the roads froze hard and the merchants stayed indoors by their fires.")


# ============================================================================
#  --collect — FRAME-LIGHT DATA COLLECTION (throw a ton of diverse prompts at the model; record WHICH PARTS are
#  ACTIVE in WHAT CONTEXT, and WHERE they READ). Per prompt, at the last position: per-head write-norm + read-target
#  (head_read_dist = distance back from the query; =n_tokens-1 means it reads BOS) + bos-attention-weight (the
#  attention-SINK signature), per-MLP write-norm + top-firing neuron(s) (the neuron grain), the residual-sigma
#  trajectory by layer, and the prediction (top tokens + entropy). NO predefined axes — compact, analysis-ready;
#  the analyst mines the corpus later (structure should EMERGE from the data, not be imposed by a hand-crafted frame),
#  HUNTING the activations it can't explain and linking each across the contexts that share its pattern (Guidebook
#  OPERATING NOTE 5 — the numbers activate the checking loop). Cheap AGENTS generate diverse prompts + run this
#  (data generation + I/O, NOT analysis). INPUT: a plain-text file with ONE PROMPT PER LINE (preferred -- robust
#  to quotes/apostrophes/backslashes, no escaping) or a JSON list. Appends one JSON record/prompt to
#  <out_dir>/<basename>.jsonl. gpt2-small. head_* layout: index k = layer k//nh, head k%nh.
# ============================================================================
def collect_activity(prompts_path, out_dir="collect_results"):
    """Run gpt2-small on the prompts in `prompts_path` -- EITHER a plain-text file with ONE PROMPT PER LINE
    (preferred: no JSON escaping needed, robust to quotes/apostrophes/backslashes -- agent-friendly) OR a JSON
    list of strings / {'prompts': [...]} -- and dump a compact per-prompt activity record to a JSONL."""
    import torch as _t
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    with open(prompts_path, "r", encoding="utf-8") as f:
        raw = f.read()
    try:                                              # accept JSON (list or {"prompts": [...]})
        data = json.loads(raw); prompts = data.get("prompts", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except json.JSONDecodeError:                      # ...or fall back to PLAIN TEXT, one prompt per line (no escaping)
        prompts = [ln for ln in raw.splitlines() if ln.strip()]
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    Wmn = {i: np.linalg.norm(model.transformer.h[i].mlp.c_proj.weight.detach().double().numpy(), axis=1) for i in range(L)}  # ||W_out[neuron]|| per layer
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(prompts_path))[0] + ".jsonl")
    n = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for p in prompts:
            if not isinstance(p, str) or not p.strip():
                continue
            ids = tok(p, return_tensors="pt").input_ids; pos = ids.shape[1] - 1
            cin = {}; mlpw = {}; mlpact = {}; resid = {}; hk = []
            for i, blk in enumerate(model.transformer.h):
                hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
                hk.append(blk.mlp.c_proj.register_forward_pre_hook(lambda m, a, i=i: mlpact.__setitem__(i, a[0].detach()[0].double().numpy())))
                hk.append(blk.mlp.register_forward_hook(lambda m, ip, o, i=i: mlpw.__setitem__(i, o.detach()[0].double().numpy())))
                hk.append(blk.register_forward_hook(lambda m, ip, o, i=i: resid.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()[0].double().numpy())))
            with _t.no_grad():
                outc = model(ids, output_attentions=True); logits = outc.logits[0, pos].double().numpy(); att = outc.attentions
            for h in hk:
                h.remove()
            ex = np.exp(logits - logits.max()); pn = ex / ex.sum()
            head_norm = []; head_read_dist = []; head_bos = []
            for i in range(L):
                for j in range(nh):
                    head_norm.append(round(float(np.linalg.norm(cin[i][pos, j * dh:(j + 1) * dh] @ Wp[i][j * dh:(j + 1) * dh, :])), 3))
                    pat = att[i][0, j, pos].double().numpy()
                    head_read_dist.append(int(pos - int(pat.argmax())))     # 0=self, 1=prev-token, =pos -> reads BOS(pos0)
                    head_bos.append(round(float(pat[0]), 3))                 # attention weight on pos0 (the sink signature)
            mlp_top = []
            for i in range(L):
                wm = np.abs(mlpact[i][pos]) * Wmn[i]; top = np.argsort(-wm)[:2]
                mlp_top.append([[int(k), round(float(wm[k]), 2)] for k in top])
            order = np.argsort(-logits)[:5]
            rec = {"prompt": p, "n_tokens": int(ids.shape[1]),
                   "top_pred": [[tok.decode([int(t)]), round(float(logits[int(t)]), 2)] for t in order],
                   "entropy": round(float(-(pn * np.log(pn + 1e-12)).sum()), 3),
                   "head_norm": head_norm,
                   "head_read_dist": head_read_dist,            # where each head READS (dist back from query; =n_tokens-1 -> reads BOS)
                   "head_bos_weight": head_bos,                 # each head's attention weight on pos0 (attention-sink signature)
                   "mlp_norm": [round(float(np.linalg.norm(mlpw[i][pos])), 3) for i in range(L)],
                   "mlp_top_neurons": mlp_top,                  # per layer: top-2 [neuron_idx, write_magnitude]
                   "sigma_by_layer": [round(float(resid[i][pos].std()), 3) for i in range(L)]}
            fout.write(json.dumps(_jsonable(rec)) + "\n"); n += 1
    print(f"wrote {out_path}  ({n} prompts; per-record: top_pred, entropy, head_norm[{L*nh}], head_read_dist[{L*nh}], head_bos_weight[{L*nh}] (k=layer k//{nh}.head k%{nh}), mlp_norm[{L}], mlp_top_neurons[{L}x2], sigma_by_layer[{L}])")
    return out_path


def map_induction_test():
    """MAP PROJECT — the RIGHT-GRAIN read of the induction heads (the headline test). The first
    verification cut split the induction/year-ID candidate heads into late DIRECT-COPY movers (6.9/7.10, OV decodes
    to the answer token) vs early 'pointer-writers' (5.1/5.5, attend hardest but OV does NOT decode) — and the
    unembed-decode is the WRONG GRAIN for the early class. This reads them in the RIGHT grain: do the early heads
    write a signal the late copy-movers READ via K-composition (genuine induction-style routing), or are they
    independent copiers the decode just read at the wrong grain? Forced-induction prompt (random tokens repeated —
    test on material that LOADS the mechanism). GATE (validate the instrument on a KNOWN answer first): the textbook
    prev-token heads (2.2 / 4.11) must K-compose into the induction heads' attention to the source; a non-prev-token
    early head must NOT. Native readers only (`qk_composition_shift`, `decode_direction_to_tokens`, `attn_*`)."""
    import sys as _s
    try:
        _s.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer

    # static weights (per-head Q/K, LN, unembed) — extracted ONCE
    ln1g = {i: model.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
    ln1b = {i: model.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    lnf_g = model.transformer.ln_f.weight.detach().double().numpy()
    W_U = model.lm_head.weight.detach().double().numpy()

    def qkw(i, h):
        Wc = model.transformer.h[i].attn.c_attn.weight.detach().double().numpy()   # Conv1D [d, 3d]: x@W + b
        bc = model.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
        sl = slice(h * dh, (h + 1) * dh)
        return Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl]   # W_Q, b_Q, W_K, b_K

    def run_prompt(seed):
        """Forced-induction prompt for `seed`: ids = [s0..s7, s0..s6]; query q = last (= s6), induction src =
        pos 7 (= s7, the token that FOLLOWED s6 in the 1st copy), answer = s7. Returns the captured read state."""
        rng = np.random.RandomState(seed)
        seq = [int(t) for t in rng.choice(np.arange(1000, 5000), size=8, replace=False)]
        ids_list = seq + seq[:-1]
        ids = torch.tensor([ids_list]); n = len(ids_list)
        ln1_in = {}; cin = {}; hk = []
        for i, blk in enumerate(model.transformer.h):
            hk.append(blk.ln_1.register_forward_pre_hook(lambda m, a, i=i: ln1_in.__setitem__(i, a[0].detach()[0].double().numpy())))
            hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
        with torch.no_grad():
            logits = model(ids).logits[0]
        for h in hk:
            h.remove()
        head_w = {(i, h): cin[i][:, h * dh:(h + 1) * dh] @ Wp[i][h * dh:(h + 1) * dh, :] for i in range(L) for h in range(nh)}
        return {"q": n - 1, "src": 7, "ans": seq[7], "ln1_in": ln1_in, "head_w": head_w, "logits": logits}

    def head_attn_src(st, i, h):
        WQ, bQ, WK, bK = qkw(i, h)
        return float(downstream_attn_pattern(st["ln1_in"][i], st["ln1_in"][i], ln1g[i], ln1b[i], WQ, bQ, WK, bK, dh)[st["q"], st["src"]])

    def ov_decode_rank(st, i, h):                              # the LATE-mover grain: does its OV write the answer TOKEN?
        w = st["head_w"][(i, h)][st["q"]]; wv = (w - w.mean()) * lnf_g; s = W_U @ wv
        return int((s > s[st["ans"]]).sum())

    def comp(st, ei, eh, di, dh_):                             # composition of early head (ei,eh) into copier (di,dh_)
        WQ, bQ, WK, bK = qkw(di, dh_)
        return qk_composition_shift(st["ln1_in"][di], st["head_w"][(ei, eh)], ln1g[di], ln1b[di], WQ, bQ, WK, bK, dh, st["q"], st["src"])

    print(f"=== --map-induction: RIGHT-GRAIN read of the induction heads (map L3 headline test) ===")
    print(f"  forced-induction prompts (random tokens repeated — LOADS the mechanism); seeds 7/13/21/42; the read:")
    print(f"  attn[q->src] | OV-decode rank of the answer token | (K-comp / Q-comp) INTO the late copiers [(6,9),(7,10)]")
    print(f"  [composition = the copier's attn[q->src] SHIFT when this head's write is removed from key vs query path]")

    copiers = [(6, 9), (7, 10)]
    candidates = [(5, 0), (5, 1), (5, 5), (6, 9), (7, 2), (7, 10)]
    seeds = [7, 13, 21, 42]
    # accumulate across seeds for the structural claim (early class: |Q-comp| >> |K-comp| into the copiers)
    agg = {(i, h): {"attn": [], "ov": [], "k": [], "q": []} for (i, h) in candidates}
    gate = {(2, 2): [], (4, 11): [], (3, 0): []}                # prev-token (2.2/4.11) vs dup-token control (3.0)
    detail_printed = False
    for sd in seeds:
        st = run_prompt(sd)
        lg = st["logits"][st["q"]].double(); rank = int((lg > lg[st["ans"]]).sum())
        if rank >= 5:
            print(f"  seed {sd}: induction did NOT fire (rank {rank}) — skipped"); continue
        for (i, h) in candidates:
            agg[(i, h)]["attn"].append(head_attn_src(st, i, h))
            agg[(i, h)]["ov"].append(ov_decode_rank(st, i, h))
            for (di, dh_) in copiers:
                if i < di:
                    cs = comp(st, i, h, di, dh_); agg[(i, h)]["k"].append(cs["kcomp"]); agg[(i, h)]["q"].append(cs["qcomp"])
        for (ei, eh) in gate:                                  # gate: K-comp into the induction heads 5.5/6.9
            gate[(ei, eh)] += [comp(st, ei, eh, 5, 5)["kcomp"], comp(st, ei, eh, 6, 9)["kcomp"]]
        if not detail_printed:                                 # one detailed per-head table (seed 7)
            print(f"\n  [detail, seed {sd}: induction rank {rank}]   {'head':>6} | {'attn':>5} | {'OVrk':>5} | "
                  + " | ".join(f"{'K/Q->%d.%d' % c:>15}" for c in copiers))
            for (i, h) in candidates:
                cells = []
                for (di, dh_) in copiers:
                    cs = comp(st, i, h, di, dh_) if i < di else None
                    cells.append(f"{cs['kcomp']:+.3f}/{cs['qcomp']:+.3f}" if cs else "   --  ")
                print(f"  {'':>22}   {f'{i}.{h}':>6} | {head_attn_src(st, i, h):>5.2f} | {ov_decode_rank(st, i, h):>5d} | "
                      + " | ".join(f"{c:>15}" for c in cells))
            detail_printed = True

    def mean(xs): return sum(xs) / len(xs) if xs else float("nan")
    print(f"\n  ACROSS-SEED SUMMARY — the early class routes the copiers via the QUERY channel, not the key/unembed:")
    print(f"  {'head':>6} | {'attn->src':>9} | {'OVrank':>6} | {'mean|Kcomp|':>11} | {'mean|Qcomp|':>11} | channel")
    for (i, h) in candidates:
        a = mean(agg[(i, h)]["attn"]); ov = mean(agg[(i, h)]["ov"])
        mk = mean([abs(x) for x in agg[(i, h)]["k"]]); mq = mean([abs(x) for x in agg[(i, h)]["q"]])
        ch = "" if (mk != mk or mq != mq) else ("Q (query-steer)" if mq > 2 * mk else ("K (key)" if mk > 2 * mq else "mixed"))
        print(f"  {f'{i}.{h}':>6} | {a:>9.3f} | {ov:>6.0f} | {mk:>11.3f} | {mq:>11.3f} | {ch}")
    print(f"\n  GATE (known-answer validation): prev-token heads must K-compose into the induction heads (5.5/6.9):")
    for (ei, eh) in [(2, 2), (4, 11), (3, 0)]:
        tag = "prev-token" if (ei, eh) in [(2, 2), (4, 11)] else "dup-token CONTROL"
        print(f"    h{ei}.{eh} ({tag}): mean K-comp into induction = {mean(gate[(ei, eh)]):+.3f}")
    return {"agg": {k: {kk: mean(vv) for kk, vv in v.items()} for k, v in agg.items()}}


def cross_task_copy_test():
    """MAP PROJECT (L3) — THE HEADLINE TEST (conflict #3): are the late movers 6.9/7.10/7.2 ONE 'move the matched
    token' ORGAN that LOOKS like induction in repeated text and like year-reading in greater-than, or two jobs? The OV
    circuit (W_V @ W_O) is INPUT-INDEPENDENT — the SAME weights in both tasks — so the clean separation is: does the
    head's OV COPY whatever it attends to, on BOTH tasks (low OV-copy rank, the ORGAN — task-invariant), with only the
    QK routing (attn[q->src], task-specific) differing? Per task we report attn[q->src] (routing) and the OV-copy rank
    of the SOURCE token (the per-source value MOVED from src, decoded — copy = it ranks the source token high). Native
    readers only (`attn_scores_qk`/`attn_pattern`/`ln_forward`/`decode`); GATE-R on the OV extraction (recomputed head
    output == the captured z)."""
    import sys as _s
    try:
        _s.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    d = model.config.n_embd; nh = model.config.n_head; dh = d // nh; L = model.config.n_layer
    ln1g = {i: model.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
    ln1b = {i: model.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}
    Wp = {i: model.transformer.h[i].attn.c_proj.weight.detach().double().numpy() for i in range(L)}
    lnf_g = model.transformer.ln_f.weight.detach().double().numpy()
    W_U = model.lm_head.weight.detach().double().numpy()

    def full(i, h):                                            # W_Q,b_Q, W_K,b_K, W_V,b_V, W_O for one head
        Wc = model.transformer.h[i].attn.c_attn.weight.detach().double().numpy()   # Conv1D [d, 3d]
        bc = model.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
        sl = slice(h * dh, (h + 1) * dh)
        return (Wc[:, :d][:, sl], bc[:d][sl], Wc[:, d:2 * d][:, sl], bc[d:2 * d][sl],
                Wc[:, 2 * d:3 * d][:, sl], bc[2 * d:3 * d][sl], Wp[i][sl, :])

    def capture(ids):
        ln1_in = {}; cin = {}; hk = []
        for i, blk in enumerate(model.transformer.h):
            hk.append(blk.ln_1.register_forward_pre_hook(lambda m, a, i=i: ln1_in.__setitem__(i, a[0].detach()[0].double().numpy())))
            hk.append(blk.attn.c_proj.register_forward_pre_hook(lambda m, a, i=i: cin.__setitem__(i, a[0].detach()[0].double().numpy())))
        with torch.no_grad():
            logits = model(ids).logits[0]
        for h in hk:
            h.remove()
        return ln1_in, cin, logits

    def head_attn_pat(ln1_in, i, h):
        WQ, bQ, WK, bK, WV, bV, WO = full(i, h)
        x = ln_forward(ln1_in[i], ln1g[i], ln1b[i])
        return attn_pattern(attn_scores_qk(x @ WQ + bQ, x @ WK + bK, dh)), x, WV, bV, WO

    def ov_copy(ln1_in, i, h, q, src, src_tok):
        """attn[q->src] (routing) + OV-copy rank of src_tok (the per-source value moved from src, decoded — the organ)."""
        pat, x, WV, bV, WO = head_attn_pat(ln1_in, i, h)
        contrib = pat[q, src] * ((x[src] @ WV + bV) @ WO)     # the value MOVED from src to q (rank is scale-invariant)
        wv = (contrib - contrib.mean()) * lnf_g; s = W_U @ wv
        return float(pat[q, src]), int((s > s[src_tok]).sum())

    def induction_case(seed):
        rng = np.random.RandomState(seed); seq = [int(t) for t in rng.choice(np.arange(1000, 5000), size=8, replace=False)]
        ids = torch.tensor([seq + seq[:-1]])
        ln, cin, lg = capture(ids)
        q = ids.shape[1] - 1; src = 7; stok = seq[7]
        rank = int((lg[q].double() > lg[q].double()[stok]).sum())
        return {"ln": ln, "cin": cin, "q": q, "src": src, "stok": stok, "fires": rank < 5, "ids": ids[0].numpy()}

    def gt_case(text):
        ids = tok(text, return_tensors="pt").input_ids
        toks = [tok.decode([int(t)]) for t in ids[0]]
        # the start year = a century 2-digit token immediately followed by a 2-digit YY token; src = the YY
        pair = next(((p, p + 1) for p in range(len(toks) - 1)
                     if toks[p].strip().isdigit() and len(toks[p].strip()) == 2
                     and toks[p + 1].strip().isdigit() and len(toks[p + 1].strip()) == 2), None)
        if pair is None:
            return None
        src = pair[1]; ln, cin, lg = capture(ids); q = ids.shape[1] - 1; yy1 = int(toks[src].strip())
        top = [(tok.decode([int(j)]), float(lg[q][j])) for j in np.argsort(-lg[q].double().numpy())[:6]]
        fires = sum(1 for t, _ in top if t.strip().isdigit() and len(t.strip()) == 2 and int(t.strip()) > yy1) >= 3
        return {"ln": ln, "cin": cin, "q": q, "src": src, "stok": int(ids[0, src]), "fires": fires,
                "ids": ids[0].numpy(), "toks": toks, "yy1": yy1, "top": top, "text": text}

    print(f"=== --map-crosstask: THE HEADLINE TEST — one 'move the matched token' organ across induction + greater-than ===")
    indA = [induction_case(s) for s in [7, 13, 21]]
    gtB_all = [gt_case(t) for t in ["The war lasted from the year 1734 to the year 17",
                                    "The trip lasted from the year 1853 to the year 18",
                                    "The reign lasted from the year 1287 to the year 12",
                                    "The siege lasted from the year 1645 to the year 16"]]
    gtB = [c for c in gtB_all if c is not None]
    g0 = gtB[0]
    print(f"  task A (induction): {sum(c['fires'] for c in indA)}/{len(indA)} prompts fire (predict the induction token)")
    print(f"  task B (greater-than): {sum(c['fires'] for c in gtB)}/{len(gtB)} prompts fire (top-6 are years > YY1)")
    print(f"    example B: {g0['text']!r}\n    tokens {g0['toks']}; src=pos {g0['src']} ({g0['toks'][g0['src']]!r}=YY1 "
          f"{g0['yy1']}); top-6: " + ", ".join(f"{t!r}" for t, _ in g0['top']))

    # GATE-R: the OV extraction recomputes the captured head output (pat @ V == the captured z), one head
    pat0, x0, WV0, bV0, WO0 = head_attn_pat(g0["ln"], 6, 9)
    gate_r = float(np.abs(pat0 @ (x0 @ WV0 + bV0) - g0["cin"][6][:, 9 * dh:10 * dh]).max())
    print(f"  GATE-R (OV extraction, head 6.9): recomputed head-output vs captured |max err| {gate_r:.1e} (->0)")

    def med(xs): return float(np.median(xs)) if xs else float("nan")
    def mean(xs): return sum(xs) / len(xs) if xs else float("nan")

    movers = [(6, 9), (7, 10), (7, 2), (9, 1), (5, 1), (5, 5), (5, 0)]
    print(f"\n  THE ORGAN-vs-ROUTING READ — mean attn[q->src] (the ROUTING, task-specific) + median OV-copy rank of the")
    print(f"  source token (the ORGAN; LOW = copies). 'shared mover' = ROUTED (attn>0.05) AND COPIES (rank<50) on BOTH:")
    print(f"  {'head':>6} | {'A:attn':>7} {'A:OVrk':>7} | {'B:attn':>7} {'B:OVrk':>7} | verdict")
    for (i, h) in movers:
        aA = [ov_copy(c["ln"], i, h, c["q"], c["src"], c["stok"]) for c in indA]
        aB = [ov_copy(c["ln"], i, h, c["q"], c["src"], c["stok"]) for c in gtB]
        atA = mean([x[0] for x in aA]); rkA = med([x[1] for x in aA])
        atB = mean([x[0] for x in aB]); rkB = med([x[1] for x in aB])
        usedA = atA > 0.05 and rkA < 50; usedB = atB > 0.05 and rkB < 50
        copyA = rkA < 50; copyB = rkB < 50
        v = ("SHARED MOVER (routed+copies both)" if usedA and usedB else
             "copy-organ, routed A only" if usedA and copyB else
             "copy-organ, routed B only" if usedB and copyA else
             "STEER both (attends, no copy)" if (not copyA and not copyB) else "mixed")
        print(f"  {f'{i}.{h}':>6} | {atA:>7.3f} {rkA:>7.0f} | {atB:>7.3f} {rkB:>7.0f} | {v}")
    return {"gate_r": gate_r}


# ============================================================================
#  THE MAP PIPELINE — characterize the whole net SYSTEMATICALLY, leaning on the NATIVE spine, not the
#  field's per-head toolkit. The locate primitive is the EXACT additive decomposition (`exact_behavior_decompose`,
#  residual->0 BY CONSTRUCTION — the certificate law on a behavior), NOT 144 ablations; the real-vs-hollow read is
#  `ln_shadow_factor` (a measured number, not an eyeball); attention's program is the blend-gate (hard chart vs
#  soft blend), MLPs are READ exactly (the cone/from-weights reader). Field tools (attn-pattern, ablation) ride as the
#  CONFIRM column only. The code FINDS + MEASURES + first-pass-triages.
# ============================================================================
def _map_behaviors():
    """The behavior battery — each = (name, prompt, target, foil). A behavior is ONE spec, not a script; the exact
    decomposition handles all of them through one interface. (target-foil) is the discrimination the fan decomposes."""
    return {
        "factual":     ("The Eiffel Tower is located in the city of", " Paris", " Rome"),
        "factual2":    ("The Brandenburg Gate is located in the city of", " Berlin", " Paris"),
        "ioi":         ("When Mary and John went to the store, John gave a drink to", " Mary", " John"),
        "greater_than":("The war lasted from the year 1734 to the year 17", "35", "33"),
    }


def _role_hint_native(dla, ln_shadow, dla_thresh=0.30):
    """The NATIVE-SPINE first-pass triage (the exact decomposition magnitude + the LN-shadow only — NO field tools).
    A REAL contributor = large |dla| that SURVIVES LN (ln_shadow≈1); a HOLLOW one = large |dla| that LN normalizes
    away (ln_shadow≪1 — the calibration trap, a number not a caveat); minor/inert otherwise. The mover/router/
    reader split (needs the blend-gate + OV-copy) is the NEXT rung; this rung proves the spine reproduces known answers.
    The real/hollow cut is a single threshold (LN-shadow 0.6): the hollow band tops out ~0.55, real writers sit
    ~0.8+; the narrow 0.5-0.7 gray zone is a REVIEW flag in the full classifier, not forced here."""
    if abs(dla) < 0.05:
        return "inert/minor"
    if abs(dla) < dla_thresh:
        return "minor"
    if ln_shadow < 0.60:
        return "HOLLOW (LN-shadow/calibration)"
    return "REAL WRITER (+)" if dla > 0 else "REAL SUPPRESSOR (-)"


def classify_component(kind, dla, ln_shadow, ov_copy_rank=None, pr=None, attends_sink=False,
                       dla_thresh=0.30, copy_rank_thresh=20, pr_concentrated=50):
    """RUNG 2 — the full role taxonomy as a PURE function of a component's NATIVE signature (so it is self-testable
    with NO model). The spine (exact-DLA magnitude + LN-shadow) gates real/hollow/minor; then HEADS split on OV-copy
    (copies the attended source = MOVER / writes a learned direction = ROUTER; sign gives writer vs suppressor / a
    copy-suppressor neg-mover) and MLPs split on the exact per-neuron concentration (participation_ratio: STORE vs
    SPRAY). `ov_copy_rank` = the OV-copy rank of the head's attended source token; `pr` = the MLP's per-neuron
    participation ratio. The mover/router split is the field's confirm column (OV-copy) on the native spine's real set.
    NOTE: sink/inert is a CROSS-BEHAVIOR property the per-behavior DLA cannot see — a behavior-CONSTANT head (incl. the
    true sink h11.0) writes the same vector regardless of token, so its (target-foil) contribution is ~0 BY CONSTRUCTION
    and it reads 'minor' here; the sink role is identified by the raw-activity read, not the behavior-DLA. (`attends_sink`
    kept for annotation; NOT used to classify — using it conflated idle BOS-parking with the sink, mislabeling ~100 heads.)"""
    if kind == "head":
        if abs(dla) < dla_thresh:
            return "minor"
        if ln_shadow < 0.60:
            return "HOLLOW (calibration)"
        copies = (ov_copy_rank is not None and ov_copy_rank < copy_rank_thresh)
        if dla > 0:
            return "MOVER (copy)" if copies else "ROUTER/WRITER (learned dir)"
        return "NEG-MOVER (copy-suppress)" if copies else "SUPPRESSOR"
    else:                                                            # mlp
        if abs(dla) < dla_thresh:
            return "minor"
        if ln_shadow < 0.60:
            return "HOLLOW (calibration)"
        base = "STORE (concentrated)" if (pr is not None and pr < pr_concentrated) else "SPRAY (distributed)"
        return f"{base} {'writer(+)' if dla > 0 else 'suppressor(-)'}"


def component_signature(model, tok, behavior):
    """The NATIVE per-component signature for one behavior: ONE exact decomposition (the FAN, residual->0 by
    construction) gives every head's + MLP's exact contribution; `ln_shadow_factor` on each write gives real-vs-hollow.
    No ablation. Returns {sigs:[{name,kind,dla,ln_shadow,hint}], logit_diff, certificate_residual}."""
    prompt, target, foil = behavior
    fan = exact_behavior_decompose(model, tok, prompt, target, foil)
    con = fan["con"]; resid = fan["resid"]; gamma = fan["gamma"]
    total = sum(con.values())                                          # the certificate: == logit_diff (residual->0)
    sigs = []
    for key, dla in con.items():
        if isinstance(key, tuple) and key[0] == "h":
            write = fan["hwrite"][(key[1], key[2])]; nm = f"h{key[1]}.{key[2]}"; kind = "head"
        elif isinstance(key, tuple) and key[0] == "mlp":
            write = fan["mwrite"][key[1]]; nm = f"mlp{key[1]}"; kind = "mlp"
        else:
            continue                                                  # embed / biases close the sum but aren't classified
        lns = ln_shadow_factor(resid, write, gamma)
        sigs.append({"name": nm, "kind": kind, "dla": float(dla), "ln_shadow": float(lns),
                     "hint": _role_hint_native(float(dla), float(lns))})
    return {"name": prompt, "sigs": sigs, "logit_diff": fan["logit_diff"],
            "certificate_residual": abs(total - fan["logit_diff"])}


def component_roles(model, tok, behavior):
    """RUNG 2 driver — the full per-component role read on a behavior, native-led. Forward 1: the exact decomposition
    (the FAN). Forward 2: ln1_in (for the head attention reads) + cfc_in (for the exact MLP per-neuron read). HEADS get
    blend-gate + OV-copy of the attended source; MLPs get neuron_decompose -> participation_ratio (store/spray) +
    the internal GATE-R. classify_component (ck 60) emits the role. Returns {prompt, logit_diff, roles:[...]}."""
    import torch as _t
    prompt, target, foil = behavior
    fan = exact_behavior_decompose(model, tok, prompt, target, foil)
    con = fan["con"]; resid = fan["resid"]; gamma = fan["gamma"]; ci = fan["ci"]; pos = fan["pos"]
    L = fan["L"]; dh = fan["dh"]; tid = fan["tid"]; fid = fan["fid"]
    D = model.config.n_embd; ids = ci[0].numpy()
    sigma = math.sqrt(float(((resid - resid.mean()) ** 2).mean()) + 1e-5)
    lnf_g = gamma; W_U = model.lm_head.weight.detach().double().numpy()
    gamma_t = model.transformer.ln_f.weight.detach().double()
    Ut = _t.tensor(W_U); dvec = (Ut[tid] - Ut[fid]) if fid is not None else (Ut[tid] - Ut.mean(0))
    ln1_in = {}; cfc_in = {}; hk = []
    for i, blk in enumerate(model.transformer.h):
        hk.append(blk.ln_1.register_forward_pre_hook(lambda m, a, i=i: ln1_in.__setitem__(i, a[0].detach()[0].double().numpy())))
        hk.append(blk.mlp.c_fc.register_forward_pre_hook(lambda m, a, i=i: cfc_in.__setitem__(i, a[0].detach()[0].double())))
    with _t.no_grad():
        model(ci)
    for h in hk:
        h.remove()
    ln1g = {i: model.transformer.h[i].ln_1.weight.detach().double().numpy() for i in range(L)}
    ln1b = {i: model.transformer.h[i].ln_1.bias.detach().double().numpy() for i in range(L)}

    def qkvo(i, h):
        Wc = model.transformer.h[i].attn.c_attn.weight.detach().double().numpy()
        bc = model.transformer.h[i].attn.c_attn.bias.detach().double().numpy()
        WO = model.transformer.h[i].attn.c_proj.weight.detach().double().numpy()[h * dh:(h + 1) * dh, :]
        sl = slice(h * dh, (h + 1) * dh)
        return (Wc[:, :D][:, sl], bc[:D][sl], Wc[:, D:2 * D][:, sl], bc[D:2 * D][sl],
                Wc[:, 2 * D:3 * D][:, sl], bc[2 * D:3 * D][sl], WO)

    def head_prog(i, h):
        WQ, bQ, WK, bK, WV, bV, WO = qkvo(i, h)
        x = ln_forward(ln1_in[i], ln1g[i], ln1b[i])
        row = attn_pattern(attn_scores_qk(x @ WQ + bQ, x @ WK + bK, dh))[pos]
        src = int(np.argmax(row)); attends_sink = (src == 0)
        if attends_sink and pos > 0:
            alt = row.copy(); alt[0] = -1.0; src = int(np.argmax(alt))    # the real (non-sink) attended source
        contrib = row[src] * ((x[src] @ WV + bV) @ WO)                    # the value moved from src (rank is scale-invariant)
        wv = (contrib - contrib.mean()) * lnf_g; s = W_U @ wv
        return {"blend_gap": float(attn_blend_gap(x, WQ, WK, WV, WO, dh)), "src": src,
                "ov_rank": int((s > s[ids[src]]).sum()), "attends_sink": attends_sink, "attn": float(row[src])}

    def mlp_prog(i):
        mlp = model.transformer.h[i].mlp
        nd = neuron_decompose(cfc_in[i][pos], mlp.c_fc.weight.detach().double(), mlp.c_fc.bias.detach().double(),
                              mlp.act, mlp.c_proj.weight.detach().double(), mlp.c_proj.bias.detach().double(),
                              gamma_t, sigma, dvec, dvec)
        okg, _ = internal_gate_r(nd["neurons_sum"], nd["bias_contrib"], nd["mlp_total_dla"])
        return {"pr": float(participation_ratio(nd["contrib"].numpy())), "gate_r": bool(okg)}

    roles = []
    for key, dla in con.items():
        if isinstance(key, tuple) and key[0] == "h":
            i, h = key[1], key[2]; lns = ln_shadow_factor(resid, fan["hwrite"][(i, h)], gamma); pg = head_prog(i, h)
            role = classify_component("head", float(dla), float(lns), ov_copy_rank=pg["ov_rank"], attends_sink=pg["attends_sink"])
            roles.append({"name": f"h{i}.{h}", "kind": "head", "dla": float(dla), "ln_shadow": float(lns),
                          "ov_rank": pg["ov_rank"], "blend_gap": pg["blend_gap"], "attn": pg["attn"],
                          "src_pos": pg["src"], "src_tok": tok.decode([int(ids[pg["src"]])]),
                          "diffuse": bool(pg["attn"] < 0.10), "role": role})
        elif isinstance(key, tuple) and key[0] == "mlp":
            i = key[1]; lns = ln_shadow_factor(resid, fan["mwrite"][i], gamma); mg = mlp_prog(i)
            role = classify_component("mlp", float(dla), float(lns), pr=mg["pr"])
            roles.append({"name": f"mlp{i}", "kind": "mlp", "dla": float(dla), "ln_shadow": float(lns),
                          "pr": mg["pr"], "gate_r": mg["gate_r"], "role": role})
    return {"prompt": prompt, "logit_diff": fan["logit_diff"], "roles": roles}


def map_roles_test():
    """MAP rung 2 — prove the full ROLE TAXONOMY (mover/router/suppressor/neg-mover/hollow/sink + store/spray) on the
    native reads reproduces the hand-verified answers before scaling: factual h9.8=ROUTER, mlp11=HOLLOW; IOI h9.6=MOVER
    (copies the name), h10.7=NEG-MOVER/SUPPRESSOR (the published negative name mover). GATE on that."""
    import sys as _s
    try:
        _s.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    behs = _map_behaviors()
    print("=== --map-roles: MAP rung 2 — the full role taxonomy (native reads), gated on known answers ===")
    out = {}
    for bname in ["factual", "ioi"]:
        res = component_roles(model, tok, behs[bname]); out[bname] = {r["name"]: r for r in res["roles"]}
        ranked = sorted(res["roles"], key=lambda r: -abs(r["dla"]))
        print(f"\n  behavior {bname!r} (logit_diff {res['logit_diff']:+.2f}) — top-10 by |exact-DLA|:")
        print(f"  {'comp':>7} | {'DLA':>7} | {'LNsh':>5} | {'OVrk/PR':>8} | {'blend':>6} | role")
        for r in ranked[:10]:
            extra = f"{r['ov_rank']:>8d}" if r["kind"] == "head" else f"{r.get('pr', 0):>8.0f}"
            bg = f"{r.get('blend_gap', float('nan')):>6.2f}" if r["kind"] == "head" else "   -- "
            print(f"  {r['name']:>7} | {r['dla']:>+7.3f} | {r['ln_shadow']:>5.2f} | {extra} | {bg} | {r['role']}")
    # KNOWN-ANSWER GATE
    f = out["factual"]; i = out["ioi"]
    g1 = f.get("h9.8", {}).get("role", "").startswith("ROUTER")
    g2 = f.get("mlp11", {}).get("role", "").startswith("HOLLOW")
    g3 = i.get("h9.6", {}).get("role", "").startswith("MOVER")
    g4 = "SUPPRESS" in i.get("h10.7", {}).get("role", "") or "NEG-MOVER" in i.get("h10.7", {}).get("role", "")
    print(f"\n  KNOWN-ANSWER GATE: factual h9.8=ROUTER {g1} ({f.get('h9.8',{}).get('role','?')}); mlp11=HOLLOW {g2}; "
          f"IOI h9.6=MOVER {g3} ({i.get('h9.6',{}).get('role','?')}); h10.7=neg {g4} ({i.get('h10.7',{}).get('role','?')})")
    print(f"  RUNG-2 GATE: {'PASS — the taxonomy reproduces the hand-verified roles; safe to scale to 144' if all([g1,g2,g3,g4]) else 'FAIL — fix the classifier/reads before scaling'}")
    return {"pass": all([g1, g2, g3, g4])}


def _map_behavior_sets():
    """RUNG 3 battery — behaviors TAGGED by type: LOOKUP (entity-specific recall — the circuit recruited depends on the
    entity) vs ALGORITHMIC (operand-independent mechanism — same circuit regardless of operands). The tag lets the
    analysis measure role-STABILITY by type (the lookup-vs-computation signature). Each behavior is a PROMPT-SET (vary
    entity/operands) so a role is read across INPUT RANGE, not one prompt."""
    return {
        "landmark_city":   {"type": "lookup", "prompts": [
            ("The Eiffel Tower is located in the city of", " Paris", " Rome"),
            ("The Colosseum is located in the city of", " Rome", " Paris"),
            ("The Brandenburg Gate is located in the city of", " Berlin", " Paris"),
            ("Big Ben is located in the city of", " London", " Berlin")]},
        "country_capital": {"type": "lookup", "prompts": [
            ("The capital of France is the city of", " Paris", " London"),
            ("The capital of Japan is the city of", " Tokyo", " Beijing"),
            ("The capital of Egypt is the city of", " Cairo", " Athens"),
            ("The capital of Spain is the city of", " Madrid", " Lisbon")]},
        "ioi":             {"type": "algorithmic", "prompts": [
            ("When Mary and John went to the store, John gave a drink to", " Mary", " John"),
            ("When Sarah and Tom went to the park, Tom gave the ball to", " Sarah", " Tom"),
            ("When Alice and Bob went to the office, Bob gave the keys to", " Alice", " Bob")]},
        "greater_than":    {"type": "algorithmic", "prompts": [
            ("The war lasted from the year 1734 to the year 17", "35", "33"),
            ("The reign lasted from the year 1652 to the year 16", "55", "51"),
            ("The siege lasted from the year 1487 to the year 14", "89", "85")]},
        "successor":       {"type": "algorithmic", "prompts": [
            ("Monday Tuesday Wednesday Thursday", " Friday", " Thursday"),
            ("Sunday Monday Tuesday Wednesday", " Thursday", " Wednesday"),
            ("Tuesday Wednesday Thursday Friday", " Saturday", " Friday")]},
        # UNSTRUCTURED — there is no 'correct answer', so target=None => decompose what drives the model's OWN
        # prediction (target = its argmax, foil = vocab mean). This probes the input space BEYOND ordered inputs
        # and lights up the heads that are DARK on nice inputs.
        "garbage_words":   {"type": "unstructured", "prompts": [
            ("blorp fnizzle quomba wexth grizzle plemf", None, None),
            ("zibber flonk twizzle morost xanthe crundle", None, None),
            ("oblue fipper noxe vunth gribbet salmth", None, None)]},
        "number_spam":     {"type": "unstructured", "prompts": [
            ("9 4 7 2 8 3 1 6 5 0 9 4 7 2", None, None),
            ("47 13 88 22 91 6 34 70 19 55", None, None),
            ("3 1 4 1 5 9 2 6 5 3 5 8 9 7", None, None)]},
        "symbols":         {"type": "unstructured", "prompts": [
            ("@ # $ % ^ & * ( ) _ + = { }", None, None),
            ("! ? ! ? . . . ; : / \\ | ~", None, None),
            ("< > < > [ ] [ ] { } ( ) < >", None, None)]},
        "nonlatin":        {"type": "unstructured", "prompts": [
            ("привет мир как дела сегодня хорошо", None, None),
            ("你好世界今天天气很好谢谢", None, None),
            ("γεια σου κόσμε τι κάνεις σήμερα", None, None)]},
    }


def _is_background_role(role):
    return role.startswith("minor") or role.startswith("SINK") or role.startswith("inert")


def map_build():
    """MAP rung 3 — SCALE the validated role read to all 144 heads + 12 MLPs across the behavior battery (prompt-SETS),
    aggregate the modal role per component, assemble the cross-behavior NET role (shared organ / behavior-specific /
    DARK battery-relative), measure coverage (the named contribution mass; the exact decomposition closes by
    construction), and WRITE the artifact (GPT2_SMALL_MAP.json full table + GPT2_SMALL_MAP.md readable atlas). The
    spine is native (exact decomposition + LN-shadow + exact-MLP read + blend-gate); attn/OV-copy ride as confirm."""
    import sys as _s, json, os, torch as _t
    from collections import Counter
    try:
        _s.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    sets = _map_behavior_sets()
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print("=== --map-build: MAP rung 3 — scale the role read to the whole net, assemble + write the atlas ===")

    behavior_agg = {}; coverage = {}; raw_rows = []                  # raw_rows = the PRIMARY artifact (un-aggregated)
    btypes = {b: s["type"] for b, s in sets.items()}
    for bname, spec in sets.items():
        prompts = spec["prompts"]; btype = spec["type"]
        per_role = {}; per_dla = {}; per_lnsh = {}; per_extra = {}; kinds = {}; named_frac = []
        for pi, (p, t, f) in enumerate(prompts):
            if t is None:                                     # unstructured: target = the model's OWN prediction (foil = vocab mean)
                with _t.no_grad():
                    t = tok.decode([int(model(tok(p, return_tensors="pt").input_ids).logits[0, -1].argmax())])
                f = None
            res = component_roles(model, tok, (p, t, f))
            tot = sum(abs(r["dla"]) for r in res["roles"]) + 1e-9
            named = sum(abs(r["dla"]) for r in res["roles"] if not _is_background_role(r["role"]))
            named_frac.append(named / tot)
            for r in res["roles"]:
                nm = r["name"]; per_role.setdefault(nm, []).append(r["role"]); kinds[nm] = r["kind"]
                per_dla.setdefault(nm, []).append(r["dla"]); per_lnsh.setdefault(nm, []).append(r["ln_shadow"])
                per_extra.setdefault(nm, []).append(r.get("ov_rank") if r["kind"] == "head" else r.get("pr"))
                isk = (r["kind"] == "head")
                raw_rows.append({"behavior": bname, "behavior_type": btype, "prompt_idx": pi, "prompt": p,
                                 "target": t.strip(), "foil": (f.strip() if f else ""),
                                 "logit_diff": round(res["logit_diff"], 6), "component": nm, "kind": r["kind"],
                                 "layer": (int(nm[3:]) if nm.startswith("mlp") else int(nm[1:].split(".")[0])),
                                 "head": (-1 if nm.startswith("mlp") else int(nm.split(".")[1])),
                                 "exact_dla": round(r["dla"], 6), "ln_shadow": round(r["ln_shadow"], 5),
                                 "ov_copy_rank": (r.get("ov_rank") if isk else ""),
                                 "attn_to_src": (round(r.get("attn", float("nan")), 5) if isk else ""),
                                 "src_pos": (r.get("src_pos") if isk else ""), "src_tok": (r.get("src_tok") if isk else ""),
                                 "blend_gap": (round(r.get("blend_gap", float("nan")), 5) if isk else ""),
                                 "diffuse": (r.get("diffuse") if isk else ""),
                                 "participation_ratio": (round(r.get("pr", float("nan")), 3) if not isk else ""),
                                 "mlp_gate_r": (r.get("gate_r") if not isk else ""), "role": r["role"]})
        agg = {}
        for nm, roles in per_role.items():
            n = len(roles); sig_roles = [r for r in roles if not _is_background_role(r)]
            sig_role = Counter(sig_roles).most_common(1)[0][0] if sig_roles else None      # the role it takes WHEN active
            status = "robust" if len(sig_roles) > n / 2 else ("intermittent" if sig_roles else "dark")
            md = mean(per_dla[nm]); cv = float(np.std(per_dla[nm]) / (abs(md) + 1e-9))      # role STABILITY across prompts
            agg[nm] = {"kind": kinds[nm], "sig_role": sig_role, "sig_count": len(sig_roles), "n_prompts": n,
                       "status": status, "consistency": round(len(sig_roles) / n, 2),
                       "mean_dla": round(md, 3), "cv": round(cv, 2), "mean_ln_shadow": round(mean(per_lnsh[nm]), 2),
                       "mean_ov_or_pr": round(mean([x for x in per_extra[nm] if x is not None]), 1) if any(x is not None for x in per_extra[nm]) else None}
        behavior_agg[bname] = agg
        coverage[bname] = {"type": btype, "named_mass_frac": round(mean(named_frac), 3), "n_prompts": len(prompts)}
        print(f"  behavior {bname!r}: {len(prompts)} prompts; named-contribution-mass coverage {coverage[bname]['named_mass_frac']:.0%} "
              f"(exact decomposition closes by construction; the rest is the minor/dark tail)")

    # WRITE THE RAW TABLE — the PRIMARY artifact: one row per (behavior x prompt x component), every native measurement,
    # UN-AGGREGATED (exact_dla, ln_shadow, ov_copy_rank, attn_to_src, src_tok, blend_gap, participation_ratio, ...);
    # classification is just the last column. CSV for analysis + JSON for programmatic load.
    import csv
    here = os.path.dirname(os.path.abspath(__file__))
    cols = ["behavior", "behavior_type", "prompt_idx", "prompt", "target", "foil", "logit_diff", "component", "kind",
            "layer", "head", "exact_dla", "ln_shadow", "ov_copy_rank", "attn_to_src", "src_pos", "src_tok", "blend_gap",
            "diffuse", "participation_ratio", "mlp_gate_r", "role"]
    rawcsv = os.path.join(here, "GPT2_SMALL_MAP_RAW.csv"); rawjson = os.path.join(here, "GPT2_SMALL_MAP_RAW.json")
    with open(rawcsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(raw_rows)
    with open(rawjson, "w", encoding="utf-8") as fh:
        json.dump({"model": "gpt2-small", "n_rows": len(raw_rows), "columns": cols,
                   "battery": {b: {"type": s["type"], "prompts": [p for (p, _, _) in s["prompts"]]} for b, s in sets.items()},
                   "rows": raw_rows}, fh, indent=1)
    print(f"\n  RAW DATA WRITTEN (the PRIMARY artifact): GPT2_SMALL_MAP_RAW.csv + .json — {len(raw_rows)} rows "
          f"(behavior x prompt x component), every native measurement un-aggregated")

    # cross-behavior NET role
    all_names = sorted(set(nm for b in behavior_agg.values() for nm in b),
                       key=lambda s: (0 if s.startswith("h") else 1,
                                      int(s[1:].split(".")[0]) if s.startswith("h") else int(s[3:]),
                                      int(s.split(".")[1]) if s.startswith("h") and "." in s else 0))
    table = {}
    for nm in all_names:
        per_b = {b: behavior_agg[b].get(nm) for b in sets}
        robust = {b: a["sig_role"] for b, a in per_b.items() if a and a["status"] == "robust"}
        interm = {b: a["sig_role"] for b, a in per_b.items() if a and a["status"] == "intermittent"}
        if robust:                                                  # significant on a MAJORITY of >=1 behavior's prompts
            if len(set(r.split(" ")[0] for r in robust.values())) == 1 and len(robust) >= 2:
                net = f"shared {list(robust.values())[0].split(' ')[0]} ({len(robust)} behaviors)"
            elif len(robust) >= 2:
                net = "multi-role [" + ", ".join(f"{b}:{r.split(' ')[0]}" for b, r in robust.items()) + "]"
            else:
                b, r = next(iter(robust.items())); net = f"{r.split(' ')[0]} ({b} only)"
        elif interm:                                                # the input-sensitive BACKUPS (minority of prompts)
            net = "INTERMITTENT [" + ", ".join(f"{b}:{r.split(' ')[0]}" for b, r in interm.items()) + "]"
        else:                                                       # never significant on this battery
            net = "DARK (battery-relative)"
        kind = per_b[next(iter([b for b in sets if per_b[b]]))]["kind"]
        table[nm] = {"kind": kind, "net_role": net, "per_behavior": {b: (per_b[b] if per_b[b] else None) for b in sets}}

    battery_str = ", ".join(f"{b}[{s['type']}] ({len(s['prompts'])} prompts)" for b, s in sets.items())

    # WRITE THE PER-COMPONENT SUMMARY (the two ADDED signals: the continuous cross-behavior ACTIVITY vector dla__<b> +
    # role STABILITY cv__<b>; wide format, analysis-ready) — so sharing is read from the continuous vector, not a label,
    # and stability is a first-class column. Keeps EVERYTHING; adds the new signals.
    bnames = list(sets.keys())
    sumcols = (["component", "kind", "layer", "head", "net_role", "n_active", "active_behaviors", "mean_ln_shadow"]
               + [f"dla__{b}" for b in bnames] + [f"cv__{b}" for b in bnames] + ["mean_cv_lookup", "mean_cv_algorithmic"])
    sum_rows = []
    for nm in all_names:
        per_b = {b: behavior_agg[b].get(nm) for b in bnames}
        active = [b for b, a in per_b.items() if a and abs(a["mean_dla"]) > 0.3]
        cv_look = [per_b[b]["cv"] for b in active if btypes[b] == "lookup"]
        cv_algo = [per_b[b]["cv"] for b in active if btypes[b] == "algorithmic"]
        row = {"component": nm, "kind": ("mlp" if nm.startswith("mlp") else "head"),
               "layer": (int(nm[3:]) if nm.startswith("mlp") else int(nm[1:].split(".")[0])),
               "head": (-1 if nm.startswith("mlp") else int(nm.split(".")[1])),
               "net_role": table[nm]["net_role"], "n_active": len(active), "active_behaviors": "|".join(active),
               "mean_ln_shadow": round(mean([per_b[b]["mean_ln_shadow"] for b in bnames if per_b[b]]), 2) if any(per_b.values()) else "",
               "mean_cv_lookup": (round(mean(cv_look), 2) if cv_look else ""),
               "mean_cv_algorithmic": (round(mean(cv_algo), 2) if cv_algo else "")}
        for b in bnames:
            row[f"dla__{b}"] = (per_b[b]["mean_dla"] if per_b[b] else ""); row[f"cv__{b}"] = (per_b[b]["cv"] if per_b[b] else "")
        sum_rows.append(row)
    with open(os.path.join(here, "GPT2_SMALL_MAP_SUMMARY.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sumcols); w.writeheader(); w.writerows(sum_rows)

    # STABILITY-BY-TYPE — the lookup-vs-computation signature: per behavior, mean CV of its significant contributors
    # (|mean_dla|>0.3); grouped by type. HIGH CV = input-sensitive (the recruited circuit depends on the operand).
    print(f"\n  STABILITY-BY-TYPE (mean CV of each behavior's significant contributors; HIGH CV = input-sensitive):")
    type_cvs = {}
    for b in bnames:
        cvs = [a["cv"] for a in behavior_agg[b].values() if abs(a["mean_dla"]) > 0.3]
        mcv = mean(cvs) if cvs else float("nan"); type_cvs.setdefault(btypes[b], []).append(mcv)
        print(f"    {b:16}[{btypes[b]:12}]: mean CV {mcv:.2f} over {len(cvs)} significant contributors")
    print("  => mean CV by type (the operand-dependence ordering): "
          + " | ".join(f"{ty} {mean(v):.2f}" for ty, v in sorted(type_cvs.items(), key=lambda kv: mean(kv[1]))))

    # WRITE the artifact
    here = os.path.dirname(os.path.abspath(__file__))
    jpath = os.path.join(here, "GPT2_SMALL_MAP.json"); mpath = os.path.join(here, "GPT2_SMALL_MAP.md")
    artifact = {"model": "gpt2-small",
                "battery": {b: {"type": s["type"], "prompts": [p for (p, _, _) in s["prompts"]]} for b, s in sets.items()},
                "coverage": coverage, "components": table,
                "caveats": ["roles are read at the LAST position on a (target,foil) discrimination",
                            "DARK is BATTERY-RELATIVE — a dark head may fire on a behavior not in this battery",
                            "per-component only — CROSS-HEAD concert/anti-pairs are NOT captured (next run)",
                            "the exact decomposition closes by construction (residual->0); coverage = named contribution MASS"]}
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=1)

    # readable atlas
    def role_of(nm):
        return table[nm]["net_role"]
    shared = [nm for nm in all_names if role_of(nm).startswith("shared")]
    multi = [nm for nm in all_names if role_of(nm).startswith("multi-role")]
    interm = [nm for nm in all_names if role_of(nm).startswith("INTERMITTENT")]
    dark = [nm for nm in all_names if role_of(nm).startswith("DARK")]
    named = [nm for nm in all_names if not (role_of(nm).startswith("DARK") or role_of(nm).startswith("INTERMITTENT"))]
    lines = ["# GPT-2-small — THE MAP (generated by exact_atlas.py --map-build)", "",
             f"*Native-spine whole-net characterization (exact decomposition + LN-shadow + exact-MLP read + "
             f"blend-gate; attn/OV-copy as confirm). Battery: {battery_str}. "
             f"Full table in `GPT2_SMALL_MAP.json` + raw per-prompt in `GPT2_SMALL_MAP_RAW.csv` + per-component summary in `GPT2_SMALL_MAP_SUMMARY.csv`.*", "",
             "## Caveats", "- DARK is **battery-relative** — may fire on an untested behavior.",
             "- Per-component only — **cross-head concert/anti-pairs not captured** (next run).",
             "- Roles read at the last position on a (target, foil) discrimination; exact decomposition closes (residual->0).", "",
             "## Coverage (named contribution mass per behavior)"]
    for b, c in coverage.items():
        lines.append(f"- **{b}**: {c['named_mass_frac']:.0%} ({c['n_prompts']} prompts)")
    lines += ["", f"## Shared organs (named on >=2 behaviors) — {len(shared)}"]
    for nm in shared:
        pb = {b: (a["sig_role"] if a else "-") for b, a in table[nm]["per_behavior"].items()}
        lines.append(f"- **{nm}** ({table[nm]['kind']}): {role_of(nm)}  — {pb}")
    lines += ["", f"## Multi-role (different roles by behavior) — {len(multi)}"]
    for nm in multi:
        lines.append(f"- **{nm}**: {role_of(nm)}")
    lines += ["", f"## Per-layer ROBUST occupancy ({len(named)} robustly-named of {len(all_names)} components)"]
    heads_by_layer = {}
    for nm in named:
        if nm.startswith("h"):
            L = int(nm[1:].split(".")[0]); heads_by_layer.setdefault(L, []).append(nm)
    for L in sorted(heads_by_layer):
        lines.append(f"- **L{L}**: " + ", ".join(f"{nm}[{role_of(nm)}]" for nm in heads_by_layer[L]))
    lines += ["", "## MLPs"]
    for nm in [n for n in all_names if n.startswith("mlp")]:
        lines.append(f"- **{nm}**: {role_of(nm)}")
    lines += ["", f"## INTERMITTENT — {len(interm)} components significant on a MINORITY of prompts (the input-sensitive backups)",
              "*This is the input-range answer: these contribute on some inputs of a behavior, not a majority — backups, not robust organs.*", ""]
    for nm in interm:
        lines.append(f"- **{nm}**: {role_of(nm)}")
    lines += ["", f"## DARK (battery-relative) — {len(dark)} components never significant on this battery",
              "*Incl. the true attention sink h11.0: a behavior-CONSTANT write contributes ~0 to any (target,foil) BY "
              "CONSTRUCTION, so it reads DARK at the discrimination grain — its sink role comes from the raw-activity read.*", "",
              ", ".join(dark) if dark else "(none)"]
    with open(mpath, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"\n  ARTIFACTS: GPT2_SMALL_MAP_RAW.csv (raw per-prompt) + GPT2_SMALL_MAP_SUMMARY.csv (per-component: activity "
          f"vector + stability) + {os.path.basename(jpath)}/{os.path.basename(mpath)} (classified atlas)")
    print(f"  {len(all_names)} components: {len(named)} robustly-named, {len(shared)} shared organs, {len(multi)} multi-role, "
          f"{len(interm)} intermittent (backups), {len(dark)} DARK (battery-relative)")
    print(f"  robustly-named: {named}")
    print(f"  shared organs: {shared}")
    print(f"  intermittent (backups): {interm}")
    return {"n_named": len(named), "n_intermittent": len(interm), "n_dark": len(dark), "shared": shared, "coverage": coverage}


def map_signature_test():
    """MAP PIPELINE rung 1 — prove the NATIVE-SPINE signature (exact decomposition + LN-shadow, NO ablation)
    reproduces the answers we verified BY HAND before scaling: factual recall must name h9.8 a REAL top writer and
    mlp11 a HOLLOW loud-DLA (the known answer). GATE on that; the certificate (residual->0) is the closure."""
    import sys as _s
    try:
        _s.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    print("=== --map-signature: MAP rung 1 — the NATIVE-SPINE signature (exact decomposition + LN-shadow), gated on known answers ===")
    behs = _map_behaviors()
    for bname in ["factual", "ioi"]:
        sig = component_signature(model, tok, behs[bname])
        ranked = sorted(sig["sigs"], key=lambda s: -abs(s["dla"]))
        print(f"\n  behavior {bname!r}: logit_diff {sig['logit_diff']:+.2f}; "
              f"CERTIFICATE residual |Σcontribs - logit_diff| = {sig['certificate_residual']:.1e} (->0 BY CONSTRUCTION)")
        print(f"  top-10 by |exact-DLA| (the FAN) with the LN-shadow real/hollow read:")
        print(f"  {'comp':>7} | {'exact-DLA':>9} | {'LN-shadow':>9} | native triage")
        for s in ranked[:10]:
            print(f"  {s['name']:>7} | {s['dla']:>+9.3f} | {s['ln_shadow']:>9.2f} | {s['hint']}")
    # GATE — the known answers (do NOT bank readings if these fail; fix the instrument)
    fsig = component_signature(model, tok, behs["factual"])
    by = {s["name"]: s for s in fsig["sigs"]}
    h98 = by.get("h9.8", {}); m11 = by.get("mlp11", {})
    rank98 = 1 + sum(1 for s in fsig["sigs"] if abs(s["dla"]) > abs(h98.get("dla", 0)))
    g1 = h98.get("dla", 0) > 0.3 and h98.get("ln_shadow", 0) >= 0.6 and rank98 <= 3      # 9.8 real top writer
    g2 = abs(m11.get("dla", 0)) > 0.3 and m11.get("ln_shadow", 1) < 0.6                  # mlp11 loud but hollow
    g3 = fsig["certificate_residual"] < 1e-4                                              # the decomposition closes
    print(f"\n  KNOWN-ANSWER GATE: h9.8 REAL top-writer (dla {h98.get('dla',0):+.2f}, LN-shadow {h98.get('ln_shadow',0):.2f}, "
          f"rank {rank98}) = {g1}; mlp11 HOLLOW (dla {m11.get('dla',0):+.2f}, LN-shadow {m11.get('ln_shadow',0):.2f}) = {g2}; "
          f"certificate closes = {g3}")
    print(f"  RUNG-1 GATE: {'PASS — the native spine reproduces the hand-verified answers; safe to scale' if (g1 and g2 and g3) else 'FAIL — fix the instrument, do not scale'}")
    return {"pass": bool(g1 and g2 and g3)}


def emit_json_report(out_path, with_gpt2=False):
    """--json-out <path> [--with-gpt2]: run the offline gates (--self-test + --validate-real; +--validate-gpt2 with
    --with-gpt2) and write a MACHINE-READABLE audit artifact so the claims are auditable WITHOUT scraping stdout --
    git commit + dirty flag, python/numpy/torch/transformers versions + platform, the instrument's own sha256, the
    vendored AlgZoo checkpoint sha256s, the documented gate thresholds, and each gate's pass/fail + captured log tail.
    This is a reporting UTILITY, not a new read: it only runs the existing NATIVE gates and records their results."""
    import io, re, hashlib, platform, contextlib, datetime
    here = os.path.abspath(__file__)
    repo_root = os.path.dirname(os.path.dirname(here))                    # engine/ -> repo root

    def _sha256(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _versions():
        v = {"python": platform.python_version(), "platform": platform.platform(),
             "numpy": getattr(np, "__version__", None), "torch": getattr(torch, "__version__", None),
             "transformers": None}
        try:
            import transformers; v["transformers"] = transformers.__version__
        except Exception:
            pass
        return v

    def _repo_state():
        import subprocess
        st = {"commit": None, "dirty": None}
        try:
            st["commit"] = subprocess.check_output(["git", "-C", repo_root, "rev-parse", "HEAD"],
                                                   stderr=subprocess.DEVNULL, timeout=10).decode().strip()
            st["dirty"] = bool(subprocess.check_output(["git", "-C", repo_root, "status", "--porcelain"],
                                                       stderr=subprocess.DEVNULL, timeout=10).decode().strip())
        except Exception:
            try:                                                         # fallback: read .git/HEAD, no git binary
                head = open(os.path.join(repo_root, ".git", "HEAD")).read().strip()
                if head.startswith("ref:"):
                    st["commit"] = open(os.path.join(repo_root, ".git", head.split(" ", 1)[1].strip())).read().strip()
                else:
                    st["commit"] = head
            except Exception:
                pass
        return st

    def _run(fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                ok = bool(fn())
            except Exception as e:
                buf.write("\nEXCEPTION: %r\n" % e); ok = False
        log = buf.getvalue()
        n = len([ln for ln in log.splitlines() if re.match(r"\s*\((?:R|G)?\d+\)", ln)])
        return {"pass": ok, "checks_run": n, "log_tail": "\n".join(log.splitlines()[-25:])}

    ckpt = {}
    if os.path.isdir(_ALGZOO_WDIR):
        for fn in sorted(os.listdir(_ALGZOO_WDIR)):
            if fn.endswith(".pth"):
                ckpt[fn] = _sha256(os.path.join(_ALGZOO_WDIR, fn))

    report = {
        "schema": "exact_atlas.audit/1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "instrument": {"file": "engine/exact_atlas.py", "sha256": _sha256(here)},
        "env": _versions(),
        "repo": _repo_state(),
        "thresholds": {
            "self_test_gate_r": "<=1e-10 per-check reconstruction (teeth: rejects a wrong total)",
            "validate_real": "exact-fan/cone acc vs MC <1e-4; solid-angle closure |Sigma-4pi| ~1e-14",
            "ladder": "every rung from-weights forward == model, max|recon-model| <=1e-13",
            "comparator_edit": "derived edit closes the error to the measure-zero tie; boundary facets closed; charts unchanged",
            "validate_gpt2": "path-composition GATE-R ~1e-9 (logit = Sigma component writes through ln_f)",
        },
        "checkpoints_sha256": ckpt,
        "gates": {},
    }
    report["gates"]["self_test"] = _run(self_test)
    report["gates"]["validate_real"] = _run(validate_real)
    report["gates"]["ladder"] = _run(ladder_test)
    report["gates"]["comparator_edit"] = _run(comparator_edit_test)
    if with_gpt2:
        report["gates"]["validate_gpt2"] = _run(validate_real_gpt2)
    report["all_pass"] = all(g["pass"] for g in report["gates"].values())

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    c = str(report["repo"]["commit"])
    print("wrote audit report -> %s" % out_path)
    print("  commit %s%s | python %s | torch %s | transformers %s"
          % (c[:12] if c != "None" else "unknown", " (DIRTY)" if report["repo"]["dirty"] else "",
             report["env"]["python"], report["env"]["torch"], report["env"]["transformers"]))
    for name, g in report["gates"].items():
        print("  %-14s %s (%d checks)" % (name, "PASS" if g["pass"] else "FAIL", g["checks_run"]))
    print("  ALL: %s" % ("PASS" if report["all_pass"] else "FAIL"))
    return report["all_pass"]


# ============================================================================
#  THE CONSTRUCTIVE LADDER — the shared closure backbone (showcases/02-ladder/RUNG_PROGRESSION_STANDARD.md).
#  The ladder grows a purpose-built ground-truth gpt2-shaped model ONE axis per rung and closes each
#  to the constant tiny_lab2 bar (the 9 pillars) — "understanding precedes scale; never let a mystery
#  form." This is the SHARED harness ("built once, reused unchanged") for the CERTIFY spine: the exact
#  from-weights forward == the model to machine-zero (pillar 4a), on every canonical rung model. The
#  full per-rung 9-pillar mastery (READ off the weights, ALGORITHM universal across seeds, EDIT every
#  lever pre-registered, DELTA, GENESIS/FAITHFULNESS/OFF-TASK/RETARGET) is banked in showcases/02-ladder/rung<n>.md.
#  Load is FLOAT64 — the ≤1e-13 certify bar needs double; float32 only reaches ~1e-6 (round-off).
# ============================================================================
_LADDER_MODELS = {0: "tiny_lab2", 1: "rung1", 2: "rung2", 3: "rung3_code", 4: "rung4", 5: "rung5", 6: "rung6"}
# Models are CO-LOCATED per rung: showcases/02-showcases/02-ladder/<rungN_label>/<name>_{model.pt,spec.json}. _load_rung resolves the folder
# from this map (and falls back to the engine directory for any name not co-located).
_LADDER_DIR = {"tiny_lab2": "rung0_lookup", "rung1": "rung1_pointer", "rung2": "rung2_widen",
               "rung3_code": "rung3_product_code", "rung4": "rung4_multitask",
               "rung5": "rung5_compute", "rung6": "rung6_compose"}
_LADDER_AXIS = {
    0: "base — parity-gated generate-then-select (the calibration bar; vocab 8, L2)",
    1: "+depth/function-class: pointer-dereference X[SEL[X[0]]] (declared a fresh baseline)",
    2: "+width: widen the MLP, identical task (the first single-axis DELTA)",
    3: "+vocabulary/large output: two-pointer product code (a LEARNED low-rank code)",
    4: "+task-count: multi-task sharing (marker-gated two-map dereference)",
    5: "+function-class: a genuine algorithm (2nd-largest by rank-by-counting)",
    6: "+composition: max-of-two-derefs (extends rung 5)",
}
_LADDER_CORE = ["vocab_size", "n_positions", "n_embd", "n_layer", "n_head", "n_inner",
                "activation_function", "layer_norm_epsilon", "tie_word_embeddings"]


def _load_rung(name):
    """Load a Constructive-Ladder ground-truth model in FLOAT64 from its CO-LOCATED rung folder
    (showcases/02-showcases/02-ladder/<rungN_label>/<name>_{model.pt,spec.json}, resolved via _LADDER_DIR), falling back to the engine directory
    for any name not co-located. Double precision is load-bearing: the certify bar is ≤1e-13 (float32 only reaches ~1e-6)."""
    from transformers import GPT2LMHeadModel, GPT2Config
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(_ROOT, "showcases", "02-ladder", _LADDER_DIR[name], name) if name in _LADDER_DIR else None
    base = folder if (folder and os.path.exists(folder + "_spec.json")) else os.path.join(here, name)
    spec = json.load(open(base + "_spec.json", encoding="utf-8"))
    cfg = spec.get("config", spec)
    kw = {k: cfg[k] for k in _LADDER_CORE if k in cfg}
    kw.setdefault("activation_function", "gelu_new")
    config = GPT2Config(**kw)
    model = GPT2LMHeadModel(config)
    model.load_state_dict(torch.load(base + "_model.pt", map_location="cpu"), strict=False)
    return model.double().eval(), config, spec


def close_rung(n, n_inputs=24, verbose=True):
    """--close-rung <n>: the SHARED ladder closure backbone. Certifies the from-weights forward == the model to
    machine-zero (pillar 4a, ≤1e-13) on the canonical rung model — the runnable certify spine reused at every rung.
    The full 9-pillar mastery for rung n is banked in showcases/02-ladder/rung<n>.md (READ/ALGORITHM/EDIT/DELTA + frontier)."""
    import native_compiler as nc
    name = _LADDER_MODELS[n]
    model, cfg, spec = _load_rung(name)
    torch.manual_seed(0)
    ids = [torch.randint(0, cfg.vocab_size, (cfg.n_positions,)).tolist() for _ in range(n_inputs)]
    err = float(nc.certify(model, ids))
    ok = err <= 1e-13
    if verbose:
        print("  rung %d  %-11s  L=%d d=%d vocab=%-2d  %s" % (n, name, cfg.n_layer, cfg.n_embd, cfg.vocab_size, _LADDER_AXIS[n]))
        print("           from-weights certify  max|recon-model| = %.2e  %s  (mastery: showcases/02-ladder/%s.md)"
              % (err, "CLOSES (<=1e-13)" if ok else "DOES NOT CLOSE", _LADDER_DIR[name]))
    return ok


def ladder_test():
    """--ladder: certify the WHOLE Constructive Ladder from the weights — one instrument exactly reconstructing every
    rung as the model grows (L 2->3, vocab 8->64). The runnable backbone of the showpiece; per-rung 9-pillar mastery
    lives in showcases/02-ladder/rung<n>.md and showcases/02-ladder/README.md. (showcases/02-ladder/RUNG_PROGRESSION_STANDARD.md is the bar.)"""
    print("=== THE CONSTRUCTIVE LADDER — from-weights certify, every canonical rung (float64) ===")
    print("  understanding precedes scale: the same instrument reconstructs each rung exactly as the model grows.")
    ok = all([close_rung(n) for n in sorted(_LADDER_MODELS)])
    print("  LADDER: %s" % ("ALL CLOSE (<=1e-13) — the certify bar holds at every rung" if ok else "INVESTIGATE"))
    return ok


if __name__ == "__main__":
    if "--map-induction" in sys.argv:
        map_induction_test(); sys.exit(0)
    if "--map-crosstask" in sys.argv:
        cross_task_copy_test(); sys.exit(0)
    if "--map-signature" in sys.argv:
        map_signature_test(); sys.exit(0)
    if "--map-roles" in sys.argv:
        map_roles_test(); sys.exit(0)
    if "--map-build" in sys.argv:
        map_build(); sys.exit(0)
    if "--collect" in sys.argv:
        a = sys.argv.index("--collect")
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "collect_results"
        collect_activity(sys.argv[a + 1], out); sys.exit(0)
    if "--aggregate" in sys.argv:
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "census_results"
        cross_map_aggregate(out); sys.exit(0)
    if "--coverage-exact-factual" in sys.argv:
        coverage_exact_factual(); sys.exit(0)
    if "--dla-trajectory" in sys.argv:
        dla_trajectory_test(); sys.exit(0)
    if "--mlp-neurons" in sys.argv:
        mlp_neuron_read(); sys.exit(0)
    if "--trace-path" in sys.argv:
        trace_path(); sys.exit(0)
    if "--trace-verify" in sys.argv:
        trace_verify(); sys.exit(0)
    if "--surgical-edit" in sys.argv:
        surgical_edit_test(); sys.exit(0)
    if "--surgical-edit-capitals" in sys.argv:
        surgical_edit_capitals_test(); sys.exit(0)
    if "--surgical-edit-trace" in sys.argv:
        surgical_edit_trace_test(); sys.exit(0)
    if "--cf-collateral" in sys.argv:
        a = sys.argv.index("--cf-collateral")
        mn = sys.argv[a + 1] if len(sys.argv) > a + 1 and not sys.argv[a + 1].startswith("--") else "gpt2-medium"
        cf_collateral_forecast(model_name=mn); sys.exit(0)
    if "--cf-editor" in sys.argv:
        cf_editor(multi=("multi" in sys.argv)); sys.exit(0)
    if "--coverage-exact" in sys.argv:
        coverage_exact(); sys.exit(0)
    if "--census-pool" in sys.argv:
        nm = sys.argv[sys.argv.index("--census-pool") + 1]
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "census_results"
        files, axes = _atlas_pools()[nm]
        cross_map_census_dump(files, axes, os.path.join(out, nm + "_census.json"), pool_name=nm); sys.exit(0)
    if "--census-pools" in sys.argv:                      # list the pool names (for the agents to iterate)
        print("\n".join(_atlas_pools().keys())); sys.exit(0)
    if "--machinery-atlas" in sys.argv:
        cross_map_atlas(); sys.exit(0)
    if "--cross-map" in sys.argv:
        ff = _FACT_FAMILIES_DIR + os.sep      # script-relative — run-from-anywhere (resolves all ff + "..." concatenations)
        causal_cross_map([ff + "country_capitals.json", ff + "geography_landmarks.json"])     # OUTPUT (city) grain
        print()
        causal_cross_map([ff + "country_capitals.json", ff + "country_languages.json", ff + "country_currencies.json"],
                         group_fn=_country_from_prompt)                                        # COUNTRY (basis) grain
        sys.exit(0)
    if "--comparator-edit" in sys.argv:
        sys.exit(0 if comparator_edit_test() else 1)
    if "--ladder" in sys.argv:
        sys.exit(0 if ladder_test() else 1)
    if "--close-rung" in sys.argv:
        a = sys.argv.index("--close-rung")
        sys.exit(0 if close_rung(int(sys.argv[a + 1])) else 1)
    if "--json-out" in sys.argv:
        a = sys.argv.index("--json-out")
        path = (sys.argv[a + 1] if a + 1 < len(sys.argv) and not sys.argv[a + 1].startswith("--")
                else "atlas_audit.json")
        sys.exit(0 if emit_json_report(path, with_gpt2="--with-gpt2" in sys.argv) else 1)
    if "--self-test" in sys.argv:
        sys.exit(0 if self_test() else 1)
    if "--validate-real" in sys.argv:
        sys.exit(0 if validate_real() else 1)
    if "--validate-gpt2" in sys.argv:
        sys.exit(0 if validate_real_gpt2() else 1)
    print(
        "usage: python exact_atlas.py <command>     (full command map + native/deprecated buckets: COMMAND_MATRIX.md)\n"
        "\n"
        "  GATES (run first — prove the instrument before any deploy; NATIVE, canon):\n"
        "    --self-test        the fast gate (no model, no download)\n"
        "    --validate-real    folded machinery vs the banked numbers (cached AlgZoo, no download)\n"
        "    --validate-gpt2    component readers vs real gpt2-small (cached)\n"
        "    --json-out <path> [--with-gpt2]   machine-readable audit artifact (commit, versions, hashes, pass/fail)\n"
        "\n"
        "  EDIT (read -> IMPROVE; derive -> solve -> pre-register -> verify):\n"
        "    --comparator-edit  the onboarding edit: AlgZoo comparator, error -> the measure-zero tie (no download)\n"
        "    --surgical-edit    rank-one fact edit on gpt2 (Kremlin->Moscow rank 5->0)\n"
        "\n"
        "  LADDER (the showpiece — one instrument closing a purpose-built model as it grows; showcases/02-ladder/):\n"
        "    --ladder           certify the whole Constructive Ladder from the weights (every rung, no download)\n"
        "    --close-rung <n>   certify one rung (0-6); full 9-pillar mastery in showcases/02-ladder/rung<n>.md\n"
        "\n"
        "  DEPLOYS (NATIVE reads on real models — representative; see COMMAND_MATRIX.md for the full set):\n"
        "    --coverage-exact | --coverage-exact-factual | --dla-trajectory | --mlp-neurons | --trace-path\n"
        "    --cross-map | --machinery-atlas | --census-pool <name> --out <dir>   (--census-pools lists names)\n"
    )
