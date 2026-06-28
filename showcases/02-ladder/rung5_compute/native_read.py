"""Rung 5 (compute) — REDO the projection read with the NATIVE exact readers (not field probes). Replaces the
lstsq/ridge "decode accuracy" with `readout_subspace`/`readout_rank` (EXACT between-class separation + readout
dimension, no trained probe), and reads mlp2's c_proj the native way with `neuron_decompose` (the --mlp-neurons
reader: exact per-neuron read/write, GATE-R residual->0). The two questions, native-exact:
  (1) SEPARATION of the value-at-each-rank in mlp2's hidden (readout_subspace between_frac + readout_rank).
      Does the EXACT reader agree the 2nd-smallest (rank1) is less separable than the 2nd-largest (rank3)?
  (2) HOW mlp2's selection projects: neuron_decompose on the (2nd-largest over 2nd-smallest) write — which neurons
      carry it, PR, and do those carriers ALSO suppress the 2nd-smallest (is a clean re-aim available in the write)?
READ-ONLY (no weights written).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import numpy as np                                                                # noqa: E402
import torch                                                                      # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import readout_subspace, readout_rank, neuron_decompose, participation_ratio, internal_gate_r  # noqa: E402
import task                                                                       # noqa: E402

m, cfg, spec = load_rung(task.RUNG)
POS = spec["read_pos"]; V = cfg.vocab_size; NC = spec["n_content"]

mlp2 = m.transformer.h[2].mlp
gamma = m.transformer.ln_f.weight.detach().double()
U = m.lm_head.weight.detach().double(); Um = U - U.mean(0)


def make(content): return [2, 3] + content + [0]


def cap(content):
    d = {}
    h0 = mlp2.c_fc.register_forward_pre_hook(lambda mod, a: d.__setitem__("cfc", a[0].detach()[0, POS].double()))   # c_fc input (post-ln_2)
    h1 = mlp2.c_proj.register_forward_pre_hook(lambda mod, a: d.__setitem__("k", a[0].detach()[0, POS].double()))   # post-GELU hidden
    h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, a: d.__setitem__("rf", a[0].detach()[0, POS].double()))
    with torch.no_grad():
        m(torch.tensor([make(content)]))
    h0.remove(); h1.remove(); h2.remove(); return d


rng = np.random.RandomState(7)
data = [list(rng.choice(V, NC, replace=False)) for _ in range(500)]
caps = [cap(c) for c in data]
K = np.array([cc["k"].numpy() for cc in caps])
srt = np.array([sorted(c) for c in data])

# ---- (1) NATIVE separation per rank: readout_subspace (exact between-class separation) + readout_rank ----
print("=== rung 5 NATIVE READ — readout_subspace (EXACT separation, no trained probe) of value-at-rank in mlp2's hidden ===\n")
print(f"  {'rank':<22} | {'between_frac (separation)':>26} | {'readout_rank':>13}")
print("  " + "-" * 66)
for rr in range(NC):
    rs = readout_subspace(K, srt[:, rr])
    tag = "  <- 2nd-SMALLEST" if rr == 1 else ("  <- 2nd-largest (the answer)" if rr == NC - 2 else "")
    print(f"  rank {rr} ({'smallest' if rr==0 else 'largest' if rr==NC-1 else 'mid'}){'':<6} | {rs['between_frac']:>26.3f} | {readout_rank(rs['sv']):>13}{tag}")
print("  [between_frac = between-class variance / total — the EXACT readability of that rank's value off the hidden]")

# ---- (2) NATIVE per-neuron read of mlp2's c_proj selection (neuron_decompose) ----
print("\n=== how the PROJECTION works — neuron_decompose on the (2nd-largest OVER 2nd-smallest) write, 6 inputs ===")
print("  [which neurons carry the selection write; do those carriers ALSO suppress the 2nd-smallest = clean re-aim?]")
cfc_w = mlp2.c_fc.weight.detach().double(); cfc_b = mlp2.c_fc.bias.detach().double()
cpj_w = mlp2.c_proj.weight.detach().double(); cpj_b = mlp2.c_proj.bias.detach().double()
agg_pr = []; agg_overlap = []
for i in range(6):
    cc = caps[i]; Xv = int(srt[i, NC - 2]); Yv = int(srt[i, 1])
    sig = float(cc["rf"].var(unbiased=False).add(1e-5).sqrt())
    wdir = (Um[Xv] - Um[Yv])                                            # the selection write: 2nd-largest over 2nd-smallest
    nd = neuron_decompose(cc["cfc"], cfc_w, cfc_b, mlp2.act, cpj_w, cpj_b, gamma, sig, wdir, wdir)
    contrib = nd["contrib"].numpy()
    okg, recon = internal_gate_r(nd["neurons_sum"], nd["bias_contrib"], nd["mlp_total_dla"])
    pr = participation_ratio(contrib)
    order = np.argsort(-np.abs(contrib)); cum = np.cumsum(np.abs(contrib)[order]); k90 = int(np.searchsorted(cum, 0.9 * cum[-1]) + 1)
    # do the SAME carriers, read for the 2nd-smallest write (Um[Yv]-Um[Xv]), suppress it? overlap of carrier sets:
    wdir2 = (Um[Yv] - Um[Xv])
    nd2 = neuron_decompose(cc["cfc"], cfc_w, cfc_b, mlp2.act, cpj_w, cpj_b, gamma, sig, wdir2, wdir2)
    c2 = nd2["contrib"].numpy(); order2 = np.argsort(-np.abs(c2)); k90b = int(np.searchsorted(np.cumsum(np.abs(c2)[order2]), 0.9 * np.cumsum(np.abs(c2)[order2])[-1]) + 1)
    overlap = len(set(order[:k90].tolist()) & set(order2[:k90b].tolist())) / max(k90, k90b)
    agg_pr.append(pr); agg_overlap.append(overlap)
    print(f"  in{i} (2nd-large {Xv}, 2nd-small {Yv}): mlp2 write {nd['mlp_total_dla']:+.2f} (GATE-R ok={okg}); PR {pr:.1f}/48; 90% in {k90} neurons; "
          f"carrier-overlap(large-write vs small-write) {overlap:.2f}")
print(f"\n  mean PR {np.mean(agg_pr):.1f}/48; mean carrier-overlap {np.mean(agg_overlap):.2f}")
print("  read: HIGH overlap -> the SAME neurons that write the 2nd-largest also gate the 2nd-smallest (a re-aim of those")
print("        rows could flip it); LOW overlap -> disjoint, the small-write lives in different (fuzzy) neurons.")
