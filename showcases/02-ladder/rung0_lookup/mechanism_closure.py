"""
mechanism_closure.py — frontier #3, CLOSE the generate-then-select account (steps 1-3). EXACT, no ablation.

The mechanism (read off the GATE-R-closed exact decomposition): mlp0 = candidate generator (writes BOTH succ(q) & T[q],
parity-blind); mlp1 + parity = selector (boosts succ for even, T for odd). This closes it to the integer:
  (1) CANDIDATE CONCENTRATION — mlp0 writes the 2 candidates {succ(q),T[q]} MORE than the other 6 tokens (a clean
      generator, not a smear), and quantify the parity-leak (where mlp0 isn't perfectly blind).
  (2) THE SELECTOR'S READ — the neurons that flip s-vs-t with parity are exactly the ones that READ the parity
      direction in mlp1's input (an exact correlation, no intervention): the gate->selector wire.
  (3) UNIVERSALITY — does generate-then-select hold across SEEDS (each with its own T), or is it this draw?
Native readers only (`neuron_decompose`, `dla_dir_through_lnf`); the saved seed-1 model + fresh-trained seeds.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # showcases/02-ladder -> _scaffold
import torch, torch.nn.functional as F, numpy as np, json                         # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel                              # noqa: E402
from _scaffold import load_rung, npd                                              # noqa: E402
from exact_atlas import neuron_decompose, dla_dir_through_lnf                       # noqa: E402
import task                                                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); K = 8; POS = 4
def make_cfg(): return GPT2Config(vocab_size=8, n_positions=5, n_embd=32, n_layer=2, n_head=4, n_inner=48,
                                  resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)

def train_seed(seed, steps=8000):
    torch.manual_seed(seed); np.random.seed(seed)
    T = list(np.random.permutation(K))
    def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
    pairs = [(a, q) for a in range(K) for q in range(K)]; np.random.shuffle(pairs); train = pairs[12:]
    rng = np.random.RandomState(7)
    mm = GPT2LMHeadModel(make_cfg()); opt = torch.optim.AdamW(mm.parameters(), lr=2e-3)
    for _ in range(steps):
        X = torch.zeros(256, 5, dtype=torch.long); Y = torch.zeros(256, dtype=torch.long)
        for b in range(256):
            a, q = train[rng.randint(len(train))]; X[b] = torch.tensor([a] + list(rng.randint(0, K, 3)) + [q]); Y[b] = ans(a, q)
        loss = F.cross_entropy(mm(X).logits[:, -1, :], Y); opt.zero_grad(); loss.backward(); opt.step()
    mm.eval(); return mm, T

def mechanism(m, T, label):
    def ans(a, q): return (q + 1) % K if a % 2 == 0 else T[q]
    gamma = m.transformer.ln_f.weight.detach().double(); U = m.lm_head.weight.detach().double()
    mlp1 = m.transformer.h[1].mlp
    cfc1_W = mlp1.c_fc.weight.detach().double(); cfc1_b = mlp1.c_fc.bias.detach().double()
    cpj1_W = mlp1.c_proj.weight.detach().double(); cpj1_b = mlp1.c_proj.bias.detach().double()
    def cap(a, q):
        c = {}
        h0 = m.transformer.h[0].mlp.register_forward_hook(lambda mod, ip, o: c.__setitem__("m0", o[0, POS].detach().double()))
        h1 = mlp1.c_fc.register_forward_pre_hook(lambda mod, ar: c.__setitem__("cfc1", ar[0][0, POS].detach().double()))
        h2 = m.transformer.ln_f.register_forward_pre_hook(lambda mod, ar: c.__setitem__("rf", ar[0][0, POS].detach().double()))
        with torch.no_grad():
            m(torch.tensor([[a, 0, 0, 0, q]]))
        h0.remove(); h1.remove(); h2.remove()
        sig = float((c["rf"] - c["rf"].mean()).pow(2).mean().add(1e-5).sqrt())
        return c["m0"], c["cfc1"], sig

    # (1) CANDIDATE CONCENTRATION: mlp0's contribution to all 8 tokens; are {s,t} the top-2? gap vs the other 6.
    conc_hits = 0; gaps = []; m0_par_dev = []; n_nondeg = 0
    cfc1_even = []; cfc1_odd = []
    flip_neuron = np.zeros(cfc1_W.shape[1]); act_flip = np.zeros(cfc1_W.shape[1]); read_par = None
    for q in range(K):
        s = (q + 1) % K; t = T[q]
        m0e, cfc1e, sige = cap(0, q); m0o, cfc1o, sigo = cap(1, q)
        cfc1_even.append(cfc1e.numpy()); cfc1_odd.append(cfc1o.numpy())
        # the READ-isolating quantity: each neuron's ACTIVATION flip with parity (independent of its write)
        ae = mlp1.act(cfc1e @ cfc1_W + cfc1_b).numpy(); ao = mlp1.act(cfc1o @ cfc1_W + cfc1_b).numpy()
        act_flip += (ae - ao)
        if s == t:
            continue
        n_nondeg += 1
        m0_all = np.array([dla_dir_through_lnf(m0e, gamma, sige, U[tt]) for tt in range(K)])      # mlp0 -> every token (even)
        top2 = set(np.argsort(-m0_all)[:2]); conc_hits += int({s, t} <= top2)
        gaps.append((m0_all[s] + m0_all[t]) / 2 - np.mean([m0_all[x] for x in range(K) if x not in (s, t)]))
        # parity-leak: mlp0's contribution to {s,t} even vs odd
        for tok, sE, sO in [(s, sige, sigo), (t, sige, sigo)]:
            m0_par_dev.append(abs(dla_dir_through_lnf(m0e, gamma, sige, U[tok]) - dla_dir_through_lnf(m0o, gamma, sigo, U[tok])))
        # (2) per-neuron mlp1 selection-flip toward (s - t)
        wdir = U[s] - U[t]
        nde = neuron_decompose(cfc1e, cfc1_W, cfc1_b, mlp1.act, cpj1_W, cpj1_b, gamma, sige, wdir, wdir)
        ndo = neuron_decompose(cfc1o, cfc1_W, cfc1_b, mlp1.act, cpj1_W, cpj1_b, gamma, sigo, wdir, wdir)
        flip_neuron += (nde["contrib"].numpy() - ndo["contrib"].numpy())                          # how much neuron j selects s-over-t for even vs odd

    # (2) the parity direction in mlp1's INPUT space (post-ln_2), and each neuron's read of it
    p = np.mean(cfc1_even, 0) - np.mean(cfc1_odd, 0)                                               # parity direction
    pn = p / (np.linalg.norm(p) + 1e-12)
    read_par = cfc1_W.numpy().T @ pn                                                               # neuron j reads parity by this much
    flip_neuron /= max(1, n_nondeg); act_flip /= K
    # are the selector neurons (big |flip|) the parity-readers (big |read_par|)?
    corr = float(np.corrcoef(np.abs(read_par), np.abs(flip_neuron))[0, 1])
    # READ-ISOLATED: does each neuron's ACTIVATION flip with parity track its read of the parity direction? (closes step 2)
    corr_act = float(np.corrcoef(read_par, act_flip)[0, 1])
    topflip = set(np.argsort(-np.abs(flip_neuron))[:8]); topread = set(np.argsort(-np.abs(read_par))[:8])
    overlap = len(topflip & topread)
    # parity signal/noise in mlp1 input (is parity cleanly linearly present?)
    within = np.mean([np.std(np.array(cfc1_even), 0), np.std(np.array(cfc1_odd), 0)])
    par_snr = float(np.linalg.norm(p) / (within * np.sqrt(len(p)) + 1e-12))

    # the component-grain mechanism metrics (the headline): mlp1's full-write selector flip + mlp0 parity-invariance
    sel_flip = []
    inv = []
    for q in range(K):
        s = (q + 1) % K; t = T[q]
        if s == t:
            continue
        m0e, cfc1e, sige = cap(0, q); m0o, cfc1o, sigo = cap(1, q)
        # mlp1 full write via neuron_decompose mlp_total_dla
        def m1(cfc, sig, tok): return neuron_decompose(cfc, cfc1_W, cfc1_b, mlp1.act, cpj1_W, cpj1_b, gamma, sig, U[tok], U[tok])["mlp_total_dla"]
        se = m1(cfc1e, sige, s) - m1(cfc1e, sige, t); so = m1(cfc1o, sigo, s) - m1(cfc1o, sigo, t)
        sel_flip.append((se - so) / 2)
        inv.append((abs(dla_dir_through_lnf(m0e, gamma, sige, U[s]) - dla_dir_through_lnf(m0o, gamma, sigo, U[s]))
                    + abs(dla_dir_through_lnf(m0e, gamma, sige, U[t]) - dla_dir_through_lnf(m0o, gamma, sigo, U[t]))) / 2)

    res = {"label": label, "T": [int(x) for x in T], "n_nondeg": n_nondeg,
           "concentration_top2_hits": f"{conc_hits}/{n_nondeg}", "mean_candidate_gap": round(float(np.mean(gaps)), 2),
           "mlp0_parity_invariance": round(float(np.mean(inv)), 2), "mlp1_selector_flip": round(float(np.mean(sel_flip)), 2),
           "parity_snr_in_mlp1_input": round(par_snr, 2),
           "selector_read_corr(|flip|,|read_parity|)": round(corr, 2),
           "selector_read_corr_ACTflip_vs_readparity": round(corr_act, 2), "topflip_topread_overlap": f"{overlap}/8",
           "mlp0_candidate_parity_leak": round(float(np.mean(m0_par_dev)), 2)}
    return res

print("=== frontier #3 closure: generate-then-select, EXACT (no ablation), across seeds ===\n")
results = []
# seed 1: the saved/closed model
m1, cfg, spec = load_rung(task.RUNG); m1.eval()
T1 = spec["table"]
results.append(mechanism(m1, T1, "seed1 (saved)"))
print(f"  trained seed1 (saved) done")
for sd in (11, 22, 33):
    mm, T = train_seed(sd); results.append(mechanism(mm, T, f"seed{sd} (fresh)"))
    print(f"  trained seed{sd} done")

print("\n" + "=" * 100)
print(f"{'model':>16} | {'concentr':>9} {'gap':>6} | {'m0 par-inv':>10} {'m1 flip':>8} | {'ACTflip~read':>12} {'flip∩read':>9}")
for r in results:
    print(f"  {r['label']:>14} | {r['concentration_top2_hits']:>9} {r['mean_candidate_gap']:>6} | "
          f"{r['mlp0_parity_invariance']:>10} {r['mlp1_selector_flip']:>8} | "
          f"{r['selector_read_corr_ACTflip_vs_readparity']:>12} {r['topflip_topread_overlap']:>9}")
print("\n  READ: concentr = #q where mlp0's top-2 contributions ARE {succ,T} (candidate generator); gap = how much")
print("  more mlp0 writes the 2 candidates than the other 6 tokens. m0 par-inv = mlp0 parity-invariance (small=blind).")
print("  m1 flip = mlp1 selector strength (large+=selects succ for even, T for odd). par-SNR = parity signal in mlp1's")
print("  input. sel-read r / flip∩read = do the SELECTOR neurons READ the parity direction (the gate->selector wire)?")
json.dump(results, open(os.path.join(HERE, "mechanism_closure.json"), "w"), indent=1)
print(f"\nwrote mechanism_closure.json")
