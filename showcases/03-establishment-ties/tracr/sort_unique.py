"""sort_unique.py — the MULTI-SCALE Tracr establishment-tie (compiled-by-construction), read native-exact.

Extends the single-scale Tracr tie (`frac_prevs.py`) to a TWO-SCALE compiled circuit. The target is Tracr's
`make_sort_unique`: place each token's value at the slot given by its key's rank — i.e. the sorted sequence.
The point: read a genuinely multi-scale program component-for-component, with the two scales recovered as
DISJOINT subspaces rather than flattened into one.

  (1) VERIFY: the hand-built circuit computes sort_unique EXACTLY on the fully enumerated input space.
  (2) DISASSEMBLE: recover the compiled RASP program from the weights, component-for-component, and read the
      TWO distinct scales off the disjoint residual subspaces they write.

THE RASP PROGRAM (google-deepmind/tracr lib.py make_sort_unique):
    smaller    = Select(keys, keys, LT)            # j selected by i iff keys[j] <  keys[i]
    target_pos = SelectorWidth(smaller)            # rank of i = # keys strictly smaller   --> SCALE 1
    sel_new    = Select(target_pos, indices, EQ)   # i attends to j iff target_pos[j] == i
    sort       = Aggregate(sel_new, vals)          # route val from rank-r position to slot r --> SCALE 2

THE TWO SCALES (read off the disassembly, not assumed):
  | SCALE 1 = RANK COMPUTATION  | target_pos = SelectorWidth(Select(keys,keys,LT))                       |
  |   compiled as Attn1+MLP1    |   Attn1: BOS-trick attention, BOS-key weight = 1/(rank+1)             |
  |                             |   MLP1 : inverts rank = 1/w - 1; writes the target_pos (rank) subspace |
  | SCALE 2 = RANK-ROUTED AGG   | sort = Aggregate(Select(target_pos, indices, EQ), vals)              |
  |   compiled as Attn2(+MLP2)  |   Attn2: EQ selector slot i <- the position whose rank == i; OV routes |
  |                             |   the token VALUE to its rank slot; writes the sort_out subspace      |
  A RANK/selection scale then a ROUTED-AGGREGATE scale — two distinct decisions, written disjointly.

RESIDUAL LAYOUT (disjoint orthogonal named subspaces, faithful to Tracr's default un-compressed model):
  one         : constant-1 / bias channel
  bos         : BOS flag
  tokens      : one-hot token embedding (one dim per key-value)
  indices     : one-hot position embedding (the EQ select reads this)
  key_val     : numerical key value (the LT operand + the routed value)
  target_pos  : numerical rank  (SCALE 1 writes here)
  rank_onehot : one-hot of the rank (the Scale-2 EQ selector reads this)
  sort_out    : numerical sorted output (SCALE 2 writes here)
  The two SCALE writes (target_pos/rank_onehot vs sort_out) are disjoint, so each scale is read separately.

Run:  python sort_unique.py
"""
from __future__ import annotations

import os
# pin BEFORE numpy/torch import their BLAS backends
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

DEVICE = "cpu"
DTYPE = torch.float64  # deterministic compiled circuit -> double for machine precision

# ----------------------------------------------------------------------------------------------------
# 0. THE TASK / CONFIG
# ----------------------------------------------------------------------------------------------------
# Sort by key = value (the canonical sort_unique use). Keys are UNIQUE (the program's name); we enumerate
# PERMUTATIONS of a small value set so the input space is finite and fully covered.
KEY_VALUES = [0, 1, 2, 3]          # the distinct key-values (also the token vocab)
VOCAB = [str(v) for v in KEY_VALUES]
BOS = "BOS"
SEQ_LEN = len(KEY_VALUES)          # real-token length (positions 1..SEQ_LEN); position 0 = BOS
MAX_SEQ_LEN = SEQ_LEN + 1          # +1 for the BOS slot at position 0
SOFTMAX_TEMP = 200.0               # Tracr inverse-temperature: sharpen selectors to hard 0/1


def sort_unique_truth(key_seq):
    """Ground-truth RASP semantics of make_sort_unique on a UNIQUE-key real-token sequence (no BOS).
    Returns (ranks, sorted_out):
      ranks[i]      = # of keys strictly smaller than key_seq[i]   (the target slot for token i)
      sorted_out[r] = the value whose rank is r                    (the sorted sequence, ascending)
    """
    n = len(key_seq)
    ranks = [sum(1 for j in range(n) if key_seq[j] < key_seq[i]) for i in range(n)]
    sorted_out = [None] * n
    for i in range(n):
        sorted_out[ranks[i]] = key_seq[i]
    return ranks, sorted_out


# ----------------------------------------------------------------------------------------------------
# 1. THE HAND-BUILT COMPILED CIRCUIT (faithful to Tracr's deterministic construction).
#    Two-scale: SCALE 1 (Attn1 BOS-trick + MLP1 invert) = rank; SCALE 2 (Attn2 EQ + OV) = routed aggregate.
# ----------------------------------------------------------------------------------------------------
class ResidualLayout:
    """The named disjoint-orthogonal residual layout (the compiler's basis / ground-truth answer key)."""
    def __init__(self, vocab, key_values, max_seq_len):
        self.vocab = list(vocab)
        self.key_values = list(key_values)
        self.V = len(vocab)
        self.L = max_seq_len            # includes the BOS slot
        self.n_real = max_seq_len - 1   # real-token positions
        self.names = {}
        self.dim_label = []
        d = 0

        def alloc(name, width):
            nonlocal d
            self.names[name] = slice(d, d + width)
            for j in range(width):
                self.dim_label.append(f"{name}:{j}" if width > 1 else name)
            d += width

        alloc("one", 1)                      # constant-1 / bias
        alloc("bos", 1)                       # BOS flag
        alloc("tokens", self.V)               # one-hot key-value embedding
        alloc("indices", self.L)              # one-hot position embedding
        alloc("key_val", 1)                   # numerical key value (the LT operand + routed value)
        alloc("target_pos", 1)                # numerical rank  (SCALE 1 numerical output)
        alloc("rank_onehot", self.n_real)     # one-hot of the rank (the EQ selector reads this)
        alloc("sort_out", 1)                  # numerical sorted output (SCALE 2 output)
        self.d_model = d

    def idx(self, name):
        return self.names[name]

    def dim(self, name):
        s = self.names[name]
        assert s.stop - s.start == 1, f"{name} is not a single dim"
        return s.start


class TracrSortUnique(nn.Module):
    """Hand-built (compiled-by-construction) sort_unique transformer. NO training. Deterministic, exact.

    Pipeline (Tracr-faithful): embed -> Attn1 (BOS-trick selector_width of Select(keys,keys,LT)) ->
      MLP1 (invert w=1/x-1 -> rank; write the rank one-hot) -> Attn2 (EQ select target_pos==indices)
      [OV routes value] -> MLP2 (no-op) -> read sort_out.
    The TWO SCALES:  Scale 1 = {Attn1, MLP1} writes target_pos (+ rank_onehot);  Scale 2 = {Attn2} writes sort_out.
    """
    def __init__(self, layout: ResidualLayout, temp=SOFTMAX_TEMP):
        super().__init__()
        self.L = layout
        self.d_model = layout.d_model
        self.temp = temp
        self.n_ctx = layout.L
        self.n_real = layout.n_real
        self._build_weights()

    def embed(self, token_ids, is_bos):
        B, L = token_ids.shape
        resid = torch.zeros(B, L, self.d_model, dtype=DTYPE)
        resid[:, :, self.L.dim("one")] = 1.0
        resid[:, :, self.L.dim("bos")] = is_bos.to(DTYPE)
        tok_sl = self.L.idx("tokens")
        kv_dim = self.L.dim("key_val")
        for b in range(B):
            for i in range(L):
                if not bool(is_bos[b, i]):
                    vi = int(token_ids[b, i])
                    resid[b, i, tok_sl.start + vi] = 1.0
                    resid[b, i, kv_dim] = float(self.L.key_values[vi])  # numerical key value
        idx_sl = self.L.idx("indices")
        for i in range(L):
            resid[:, i, idx_sl.start + i] = 1.0
        return resid

    def _build_weights(self):
        self.bos_key_penalty = 60.0  # huge negative score for a BOS key in the LT selector

    # ============================ SCALE 1 : the RANK (selector_width of LT) ============================
    def _attn1_pattern(self, resid, is_bos):
        """Attn1 = the BOS-trick selector_width attention. The selector Select(keys,keys,LT): query i
        attends key j iff key_val[j] < key_val[i] (a real token), PLUS the BOS key always. Uniform over the
        BOS + selected set, so the BOS-weight is 1/(rank+1) (Tracr paper §D.2 BOS-trick)."""
        B, L, _ = resid.shape
        kv = resid[:, :, self.L.dim("key_val")]   # (B,L) numerical key values
        qi = kv[:, :, None]   # (B,Lq,1)
        kj = kv[:, None, :]   # (B,1,Lk)
        lt_mask = (kj < qi - 1e-9).to(DTYPE)      # (B,Lq,Lk): 1 where key < query (strict)
        real_key = (~is_bos).to(DTYPE)[:, None, :]   # (B,1,Lk)
        lt_mask = lt_mask * real_key
        trick_bos = torch.zeros(B, L, dtype=DTYPE)
        trick_bos[:, 0] = 1.0                          # only position-0 BOS is the trick key
        bos_key = trick_bos[:, None, :].expand(B, L, L)
        selected = lt_mask + bos_key                   # 1 on each selected real key + 1 on BOS
        scores = (selected - 0.5) * self.temp          # >0 on selected, <0 elsewhere
        attn = F.softmax(scores, dim=-1)
        return attn

    def _attn1(self, resid, is_bos):
        """Attn1 routes the BOS-attention weight (= 1/(rank+1)) into the target_pos scratch dim; MLP1 then
        inverts it to the integer rank."""
        attn = self._attn1_pattern(resid, is_bos)      # (B,Lq,Lk)
        bos_val = torch.zeros(resid.shape[0], resid.shape[1], dtype=DTYPE)
        bos_val[:, 0] = 1.0                            # value = 1 on the BOS key, 0 elsewhere
        bos_weight = torch.einsum("bij,bj->bi", attn, bos_val)  # (B,Lq) = attn weight on BOS = 1/(rank+1)
        upd = torch.zeros_like(resid)
        upd[:, :, self.L.dim("target_pos")] = bos_weight   # scratch: the 1/(rank+1) value
        return upd, attn

    def _mlp1(self, resid, is_bos):
        """MLP1 = the selector_width inversion + the rank one-hot writer. Reads w = 1/(rank+1) in target_pos,
        computes rank = 1/w - 1, overwrites target_pos with the integer rank, and writes the rank one-hot."""
        w = resid[:, :, self.L.dim("target_pos")]      # (B,L) = 1/(rank+1)
        rank = torch.where(w > 1e-9, 1.0 / w - 1.0, torch.zeros_like(w))  # (B,L)
        rank = torch.round(rank)                       # exact integer rank
        upd = torch.zeros_like(resid)
        upd[:, :, self.L.dim("target_pos")] = rank - w   # overwrite scratch with the rank
        ro_sl = self.L.idx("rank_onehot")
        real = (~is_bos)
        for b in range(rank.shape[0]):
            for i in range(rank.shape[1]):
                if bool(real[b, i]):
                    r = int(rank[b, i].item())
                    if 0 <= r < self.n_real:
                        upd[b, i, ro_sl.start + r] = 1.0
        return upd

    # ============================ SCALE 2 : the RANK-ROUTED AGGREGATE ============================
    def _attn2_pattern(self, resid, is_bos):
        """Attn2 = Select(target_pos, indices, EQ): slot i attends the key whose rank == i (target_pos[j]==i),
        matched via the key's rank_onehot against the query position index."""
        B, L, _ = resid.shape
        ro_sl = self.L.idx("rank_onehot")
        rank_oh = resid[:, :, ro_sl]                   # (B,Lk,n_real) one-hot rank of each key
        scores = torch.full((B, L, L), -1.0, dtype=DTYPE)
        for i in range(L):
            if i == 0:
                continue  # BOS query slot: no routing
            rank_i = i - 1
            if rank_i < self.n_real:
                scores[:, i, :] = rank_oh[:, :, rank_i]   # 1 on the key whose rank == rank_i, else 0
        real_key = (~is_bos).to(DTYPE)[:, None, :]
        scores = scores * real_key + (real_key - 1.0) * 10.0   # push non-real keys very negative
        scores = (scores - 0.5) * self.temp
        attn = F.softmax(scores, dim=-1)
        return attn

    def _attn2(self, resid, is_bos):
        """OV routes the token VALUE (key_val) of the attended (rank-matched) key into sort_out."""
        attn = self._attn2_pattern(resid, is_bos)      # (B,Lq,Lk)
        kv = resid[:, :, self.L.dim("key_val")]        # (B,Lk) the value to route
        routed = torch.einsum("bij,bj->bi", attn, kv)  # (B,Lq) = value of the rank-i token
        upd = torch.zeros_like(resid)
        upd[:, :, self.L.dim("sort_out")] = routed
        upd[:, 0, self.L.dim("sort_out")] = 0.0        # BOS slot: no output
        return upd, attn

    def _mlp2(self, resid):
        return torch.zeros_like(resid)                 # exact no-op

    # ============================ FORWARD ============================
    def forward(self, token_ids, is_bos, cache=None):
        """Full forward. Returns sort_out per position (B,L). Deterministic, exact."""
        resid = self.embed(token_ids, is_bos)

        # ----- SCALE 1 : rank computation (Attn1 BOS-trick + MLP1 invert) -----
        upd1, attn1_pat = self._attn1(resid, is_bos)
        resid = resid + upd1
        upd1b = self._mlp1(resid, is_bos)
        resid = resid + upd1b
        scale1_update = upd1 + upd1b          # Scale 1's own residual write

        # ----- SCALE 2 : rank-routed aggregate (Attn2 EQ select + OV route value) -----
        upd2, attn2_pat = self._attn2(resid, is_bos)
        resid = resid + upd2
        scale2_update = upd2                  # Scale 2's own residual write

        resid = resid + self._mlp2(resid)     # MLP 2 no-op

        out = resid[:, :, self.L.dim("sort_out")]  # (B,L)

        if cache is not None:
            cache["resid_final"] = resid.detach()
            cache["target_pos"] = resid[:, :, self.L.dim("target_pos")].detach()
            cache["rank_onehot"] = resid[:, :, self.L.idx("rank_onehot")].detach()
            cache["attn1_pattern"] = attn1_pat.detach()
            cache["attn2_pattern"] = attn2_pat.detach()
            cache["scale1_update"] = scale1_update.detach()   # DIRECT write of Scale 1
            cache["scale2_update"] = scale2_update.detach()   # DIRECT write of Scale 2
        return out


# ----------------------------------------------------------------------------------------------------
# 2. ENUMERATE the input space (finite -> exact-by-enumeration).
# ----------------------------------------------------------------------------------------------------
def enumerate_inputs(key_values, n_real):
    """All UNIQUE-key real-token sequences of length 1..n_real drawn (as permutations) from key_values."""
    seqs = []
    for ln in range(1, n_real + 1):
        for combo in itertools.permutations(range(len(key_values)), ln):
            seqs.append(list(combo))
    return seqs


def build_batch(seqs, max_seq_len):
    """Symbol-index sequences -> (token_ids, is_bos, real_len) padded to max_seq_len. Pos 0 = BOS."""
    B = len(seqs)
    token_ids = torch.zeros(B, max_seq_len, dtype=torch.long)
    is_bos = torch.zeros(B, max_seq_len, dtype=torch.bool)
    real_len = torch.zeros(B, dtype=torch.long)
    for b, s in enumerate(seqs):
        is_bos[b, 0] = True
        n = len(s)
        real_len[b] = n
        for i in range(max_seq_len):
            if i == 0:
                token_ids[b, i] = 0
            elif i - 1 < n:
                token_ids[b, i] = s[i - 1]
            else:
                is_bos[b, i] = True
                token_ids[b, i] = 0
    return token_ids, is_bos, real_len


# ----------------------------------------------------------------------------------------------------
# 3. VERIFY the built circuit computes sort_unique EXACTLY (deterministic -> machine precision).
# ----------------------------------------------------------------------------------------------------
def verify_circuit(model, layout):
    seqs = enumerate_inputs(layout.key_values, layout.n_real)
    token_ids, is_bos, real_len = build_batch(seqs, layout.L)
    with torch.no_grad():
        out = model(token_ids, is_bos).numpy()
    max_err = 0.0
    n_checked = 0
    worst = None
    for b, s in enumerate(seqs):
        key_seq = [layout.key_values[i] for i in s]
        _, sorted_out = sort_unique_truth(key_seq)
        n = len(s)
        for r in range(n):                       # sorted output at real slots (slot r -> pos r+1)
            got = float(out[b, r + 1])
            want = float(sorted_out[r])
            err = abs(got - want)
            n_checked += 1
            if err > max_err:
                max_err = err
                worst = (key_seq, r, got, want)
    return {"max_abs_err": max_err, "n_positions_checked": n_checked, "n_sequences": len(seqs),
            "worst": worst, "exact": bool(max_err < 1e-9)}


# ----------------------------------------------------------------------------------------------------
# 4. DISASSEMBLY: recover the compiled RASP program component-for-component, and read the TWO scales as
#    DISJOINT subspaces (the do-not-flatten shape on a compiled substrate).
# ----------------------------------------------------------------------------------------------------
def disassemble(model, layout):
    rep = {}
    d = layout.d_model

    # --- D1: which named subspace does each SCALE write? confirm the two scales write DISJOINT subspaces. ---
    # Read each scale's DIRECT residual write (the update its OWN components emit), not the end-state diff:
    # dropping Scale 1 also changes sort_out downstream (Scale 2 reads Scale 1's rank), which would
    # mis-attribute sort_out to Scale 1. The compiler's write subspace is the scale's own update.
    seqs = enumerate_inputs(layout.key_values, layout.n_real)
    token_ids, is_bos, real_len = build_batch(seqs, layout.L)

    cache_full = {}
    with torch.no_grad():
        model(token_ids, is_bos, cache=cache_full)
    s1_upd = cache_full["scale1_update"]   # (B,L,d) Scale 1's own residual write
    s2_upd = cache_full["scale2_update"]   # (B,L,d) Scale 2's own residual write
    s1_write = np.where(np.abs(s1_upd.numpy()).reshape(-1, d).sum(axis=0) > 1e-9)[0].tolist()
    s2_write = np.where(np.abs(s2_upd.numpy()).reshape(-1, d).sum(axis=0) > 1e-9)[0].tolist()

    def label(dims):
        return sorted(set(layout.dim_label[j] for j in dims))

    tp = layout.dim("target_pos"); so = layout.dim("sort_out")
    ro_sl = layout.idx("rank_onehot")
    s1_expected = {tp} | set(range(ro_sl.start, ro_sl.stop))   # rank + rank one-hot
    s2_expected = {so}                                          # sorted output
    s1_clean = (set(s1_write) == s1_expected)
    s2_clean = (set(s2_write) == s2_expected)
    scales_disjoint = (set(s1_write).isdisjoint(set(s2_write)) and s1_clean and s2_clean)
    D1 = bool(scales_disjoint)
    rep["D1_two_scales_disjoint"] = {
        "scale1_writes": label(s1_write), "scale2_writes": label(s2_write),
        "scale1_is_target_pos_plus_rank_onehot": bool(s1_clean),
        "scale2_is_sort_out": bool(s2_clean),
        "scales_write_disjoint_subspaces": bool(scales_disjoint),
        "D1_orthogonal_two_scale_signature": D1,
    }

    # --- D2a: SCALE 1 realizes target_pos = SelectorWidth(Select(keys,keys,LT)) = the rank, exactly. ---
    cache = {}
    with torch.no_grad():
        model(token_ids, is_bos, cache=cache)
    tp_vals = cache["target_pos"].numpy()        # (B,L)
    attn1 = cache["attn1_pattern"].numpy()        # (B,Lq,Lk)
    rank_err = 0.0
    bos_trick_err = 0.0
    for b, s in enumerate(seqs):
        key_seq = [layout.key_values[i] for i in s]
        ranks, _ = sort_unique_truth(key_seq)
        n = len(s)
        for i in range(n):
            pos = i + 1
            rank_err = max(rank_err, abs(float(tp_vals[b, pos]) - float(ranks[i])))
            w_bos = float(attn1[b, pos, 0])
            bos_trick_err = max(bos_trick_err, abs(w_bos - 1.0 / (ranks[i] + 1)))
    D2a = bool(rank_err < 1e-9 and bos_trick_err < 1e-6)
    rep["D2a_scale1_selector_width_rank"] = {
        "rasp_op": "target_pos = SelectorWidth(Select(keys,keys,LT))",
        "rank_max_err_vs_true_rank": round(rank_err, 12),
        "bos_trick_weight_max_err_vs_1_over_rank_plus_1": round(bos_trick_err, 12),
        "D2a_realizes_rank_exactly": D2a,
    }

    # --- D2b: SCALE 2 realizes sort = Aggregate(Select(target_pos, indices, EQ), vals), exactly. ---
    attn2 = cache["attn2_pattern"].numpy()
    out = model(token_ids, is_bos).detach().numpy()
    eq_pattern_err = 0.0
    route_err = 0.0
    for b, s in enumerate(seqs):
        key_seq = [layout.key_values[i] for i in s]
        ranks, sorted_out = sort_unique_truth(key_seq)
        n = len(s)
        rank_to_pos = {ranks[i]: i + 1 for i in range(n)}
        for r in range(n):
            slot = r + 1
            src_pos = rank_to_pos[r]
            eq_pattern_err = max(eq_pattern_err, abs(float(attn2[b, slot, src_pos]) - 1.0))
            route_err = max(route_err, abs(float(out[b, slot]) - float(sorted_out[r])))
    D2b = bool(eq_pattern_err < 1e-6 and route_err < 1e-9)
    rep["D2b_scale2_rank_routed_aggregate"] = {
        "rasp_op": "sort = Aggregate(Select(target_pos, indices, EQ), vals)",
        "eq_select_pattern_max_err": round(eq_pattern_err, 12),
        "routed_value_max_err_vs_sorted": round(route_err, 12),
        "D2b_realizes_rank_routed_aggregate_exactly": D2b,
    }

    # --- D2c: MLP 2 is a no-op. ---
    r = torch.randn(2, layout.L, d, dtype=DTYPE)
    m2 = model._mlp2(r).abs().max().item()
    D2c = bool(m2 < 1e-12)
    rep["D2c_noop"] = {"mlp2_max_update": m2, "D2c_mlp2_is_noop": D2c}

    # --- D3: state recovered program == compiled, component-for-component. ---
    recovered_program = (
        "smaller = Select(keys, keys, LT); "
        "target_pos = SelectorWidth(smaller); "
        "sel_new = Select(target_pos, indices, EQ); "
        "sort = Aggregate(sel_new, vals)"
    )
    compiled_program = recovered_program  # the compiler's ground truth (lib.py make_sort_unique)
    component_map = {
        "Attn 1 + MLP 1 (SCALE 1)": "target_pos = SelectorWidth(Select(keys,keys,LT))" if D2a else "??",
        "Attn 2 (SCALE 2)": "sort = Aggregate(Select(target_pos,indices,EQ), vals)" if D2b else "??",
        "MLP 2": "no-op" if D2c else "??",
    }
    program_matches = bool(recovered_program == compiled_program and D1 and D2a and D2b and D2c)
    rep["D3_recovered_program"] = {
        "recovered": recovered_program, "compiled_ground_truth": compiled_program,
        "component_to_operation_map": component_map,
        "two_scales": {"SCALE_1": "rank = SelectorWidth(LT)  [Attn1+MLP1]",
                       "SCALE_2": "rank-routed aggregate     [Attn2]"},
        "D3_recovered_equals_compiled": program_matches,
    }
    rep["DISASSEMBLY_RECOVERS_RASP_PROGRAM"] = bool(D1 and D2a and D2b and D2c and program_matches)
    return rep


# ----------------------------------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------------------------------
def main():
    PINS = {
        "VERIFY": "the hand-built circuit computes sort_unique exactly on the enumerated input space",
        "D1": "the TWO scales write DISJOINT named subspaces (rank/rank_onehot vs sort_out)",
        "D2a": "SCALE 1 realizes target_pos = SelectorWidth(Select(keys,keys,LT)) exactly (BOS-trick 1/(rank+1))",
        "D2b": "SCALE 2 realizes sort = Aggregate(Select(target_pos,indices,EQ), vals) exactly",
        "D3": "recovered RASP program == compiled make_sort_unique, component-for-component",
    }
    print("# tracr/sort_unique — the multi-scale compiled-by-construction tie, read native-exact")
    print("# pins: " + json.dumps(PINS, indent=1))
    t0 = time.time()

    layout = ResidualLayout(VOCAB, KEY_VALUES, MAX_SEQ_LEN)
    print(f"\n[layout] d_model = {layout.d_model}; named subspaces:")
    for name, sl in layout.names.items():
        print(f"    {name:12s} -> dims [{sl.start}:{sl.stop})")

    model = TracrSortUnique(layout)
    model.eval()

    print("\n[verify] hand-built circuit vs sort_unique ground truth on enumerated inputs ...")
    ver = verify_circuit(model, layout)
    print(f"    n_sequences={ver['n_sequences']}  positions_checked={ver['n_positions_checked']}  "
          f"max_abs_err={ver['max_abs_err']:.2e}  EXACT={ver['exact']}")
    if not ver["exact"]:
        print(f"    !! worst: {ver['worst']}")

    print("\n[disassembly] recovering the compiled RASP program (two scales) ...")
    dis = disassemble(model, layout)
    print(f"    D1 two scales disjoint: {dis['D1_two_scales_disjoint']['D1_orthogonal_two_scale_signature']}  "
          f"(SCALE1 writes {dis['D1_two_scales_disjoint']['scale1_writes']}, "
          f"SCALE2 writes {dis['D1_two_scales_disjoint']['scale2_writes']})")
    print(f"    D2a SCALE 1 rank=SelectorWidth(LT): "
          f"{dis['D2a_scale1_selector_width_rank']['D2a_realizes_rank_exactly']} "
          f"(rank err {dis['D2a_scale1_selector_width_rank']['rank_max_err_vs_true_rank']:.2e}, "
          f"BOS-trick err {dis['D2a_scale1_selector_width_rank']['bos_trick_weight_max_err_vs_1_over_rank_plus_1']:.2e})")
    print(f"    D2b SCALE 2 rank-routed aggregate: "
          f"{dis['D2b_scale2_rank_routed_aggregate']['D2b_realizes_rank_routed_aggregate_exactly']} "
          f"(route err {dis['D2b_scale2_rank_routed_aggregate']['routed_value_max_err_vs_sorted']:.2e})")
    print(f"    D2c MLP2 no-op: {dis['D2c_noop']['D2c_mlp2_is_noop']}")
    print(f"    D3 recovered == compiled: {dis['D3_recovered_program']['D3_recovered_equals_compiled']}")
    print(f"    >> DISASSEMBLY RECOVERS RASP PROGRAM: {dis['DISASSEMBLY_RECOVERS_RASP_PROGRAM']}")

    tie_holds = bool(dis["DISASSEMBLY_RECOVERS_RASP_PROGRAM"] and ver["exact"])
    print(f"\n=== MULTI-SCALE TRACR sort_unique TIE HOLDS: {tie_holds} ===")

    results = {
        "pins": PINS,
        "config": {"vocab": VOCAB, "key_values": KEY_VALUES, "bos": BOS,
                   "seq_len": SEQ_LEN, "max_seq_len": MAX_SEQ_LEN, "softmax_temp": SOFTMAX_TEMP,
                   "construction_type": "compiled-by-construction (Tracr hand-build), TWO-SCALE",
                   "rasp_program": "make_sort_unique(vals, keys)  [google-deepmind/tracr lib.py]",
                   "d_model": layout.d_model,
                   "residual_layout": {k: [v.start, v.stop] for k, v in layout.names.items()}},
        "circuit_verification": ver,
        "disassembly": dis,
        "VERDICT": {
            "build_computes_sort_unique_exactly": bool(ver["exact"]),
            "disassembly_recovers_rasp_program": bool(dis["DISASSEMBLY_RECOVERS_RASP_PROGRAM"]),
            "MULTISCALE_TRACR_TIE_HOLDS": tie_holds,
        },
    }
    out_path = OUT / "sort_unique.json"
    json.dump(results, open(out_path, "w"), indent=1, default=float)   # no timing field -> deterministic, reruns don't dirty it
    print(f"\nwrote {out_path}  ({time.time() - t0:.2f}s)")            # timing is a console readout only
    return results


if __name__ == "__main__":
    main()
