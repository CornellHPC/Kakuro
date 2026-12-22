#!/usr/bin/env python3
"""
predict_trsv.py — memory + cycle model for the 2D-cyclic triangular solve.

Per solve, PE(p, q) does, for every level m and chunk k:
    pack       zero len + 18 cycles per accumulator slot of a level-m row
               (@map scatter_store; was missing from the model until the first
               simulator run, which it then under-predicted by 8%)
    reduce     chain of S-1 PE hops toward the diagonal, ~C_HOP cycles per hop
               pipeline fill + len streaming cycles               (measured on
               the CS-3 by trsv/hopbench: 12.1 cycles/hop for the fadds chain)
    broadcast  router-forwarded multicast down the column, ~C_ROUTE per hop
               (pass-through hop measured at ~2.1 on the CS-3; the multicast that
               also delivers to each PE's ramp is not measured) + len streaming
    apply      18 cycles per local nonzero whose source is in the chunk + 46

The critical path per level is max over PEs; the model takes
  level_m = Q_max(m) * (C_HOP*(S-1) + 2*len + C_ROUTE*(S-1)) + 18*(nnz_m,max + slots_m,max) + 46
and sums over levels. Everything is sequential within a PE in v1 (no
chunk-level overlap), so this is an upper-ish estimate for the fabric part
and exact-ish for the local part.

Usage:
  python3 predict_trsv.py --K 6088637 --nnz 91467812 --levels 31 --leaves 400000 --S 755
  python3 predict_trsv.py --sweep-S --K 6088637 --nnz 91467812 --levels 31 --leaves 400000
"""
import argparse
import math

CYCLES_PER_NNZ = 18      # measured @map scatter-add cost on WSE-3 (this repo)
MAP_OVERHEAD = 46
# trsv/hopbench on the CS-3 (W=32; SDK 1.4.0 off-queue build and SDK 2.10
# cluster build agree to 0.01 cycles; all 84 configurations PASS): fadds chain with one
# fabric op per PE (the SpMV/trsv condition) 12.08 cycles per PE-processed hop, the
# same with no arithmetic (relay) or with a second concurrent op; pass-through router
# hop ~2.07 (1.7-2.1 depending on the k=1 baseline); ramp + CE forwarding ~10.
# Streaming through a PE: 1.1-1.6 cycles/wavelet with one op (build-dependent), ~1.9
# with two concurrent ops. The simulator gave 9.0 / 1.6-2.0: it
# under-estimates the PE-processed hop by ~34 % (and the @map loop by ~11 %).
C_HOP = 12.1             # fadds chain, per PE-processed hop (hardware)
C_ROUTE = 2.1            # router-only forwarding per hop (hardware)
CLOCK_HZ = 850e6


def predict_cycles(pl, c_hop=C_HOP, c_route=C_ROUTE):
    """From a Plan (exact per-level sizes)."""
    S = pl.S
    local = chain = bcast = stream = 0
    for m in range(pl.L):
        Qmax = int(pl.Q_mp[m].max())
        if Qmax == 0:
            continue
        lens = int(pl.n_mp_max[m])                       # nodes of this level per residue (max)
        chain += Qmax * c_hop * (S - 1)
        bcast += Qmax * c_route * (S - 1)
        stream += 2 * lens + Qmax * pl.CHUNK             # reduce + bcast streaming, zero-fill
        slots_m = int(getattr(pl, "slots_pe_lvl_max", [0] * pl.L)[m])   # pack scatter of this level's rows
        local += CYCLES_PER_NNZ * (int(pl.nnz_pe_lvl_max[m]) + slots_m) + MAP_OVERHEAD * Qmax
    total = int(local + chain + bcast + stream)
    return dict(total=total, local=int(local), chain=int(chain), bcast=int(bcast), stream=int(stream))


def predict_analytic(K, nnz, L, S, n_leaves=None, chunk=1024, c_hop=C_HOP, c_route=C_ROUTE,
                     imbalance=1.3):
    """Closed-form estimate without a matrix: levels assumed to shrink
    geometrically above the leaf level; nnz spread evenly over PEs with a
    load-imbalance factor."""
    if n_leaves is None:
        n_leaves = K // 15
    per_res = K / S                                   # nodes per residue
    leaf_res = n_leaves / S
    Q_leaf = math.ceil(leaf_res / chunk)
    Q_other = 1 if (per_res - leaf_res) / max(L - 1, 1) <= chunk else math.ceil(((per_res - leaf_res) / max(L - 1, 1)) / chunk)
    rounds = Q_leaf + (L - 1) * Q_other               # chunk rounds per solve
    chain = rounds * c_hop * (S - 1)
    bcast = rounds * c_route * (S - 1)
    stream = 2 * per_res + rounds * chunk
    local = CYCLES_PER_NNZ * imbalance * nnz / (S * S) + MAP_OVERHEAD * rounds
    total = local + chain + bcast + stream
    mem = (2 * imbalance * nnz / (S * S) * 4            # nz_slot, nz_pos
           + 2 * min(imbalance * nnz / (S * S), per_res) * 4   # red_pos, z
           + 2 * (K / (S * S) + L) * 4                  # x_local, y_local
           + 2 * chunk * 4 + 4 * (rounds + 2) * 4 + 2 * L * 4 + 800)
    return dict(total=int(total), local=int(local), chain=int(chain), bcast=int(bcast),
                stream=int(stream), rounds=rounds, mem_bytes=int(mem), nnz_per_pe=nnz / (S * S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--nnz", type=int, required=True)
    ap.add_argument("--levels", type=int, default=31)
    ap.add_argument("--leaves", type=int, default=None)
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--c-hop", type=float, default=C_HOP)
    ap.add_argument("--c-route", type=float, default=C_ROUTE)
    ap.add_argument("--sweep-S", action="store_true")
    args = ap.parse_args()
    Ss = [64, 96, 128, 192, 256, 320, 384, 512, 640, 755] if args.sweep_S else [args.S]
    print(f"K={args.K:,} nnz={args.nnz:,} L={args.levels} chunk={args.chunk} "
          f"c_hop={args.c_hop} c_route={args.c_route}")
    print(f"{'S':>5} {'PEs':>8} {'nnz/PE':>8} {'mem/PE KB':>10} {'rounds':>7} {'local':>9} {'chain':>9} "
          f"{'bcast':>8} {'stream':>8} {'total':>9} {'ms':>7}")
    for S in Ss:
        r = predict_analytic(args.K, args.nnz, args.levels, S, args.leaves, args.chunk,
                             args.c_hop, args.c_route)
        print(f"{S:>5} {S*S:>8,} {r['nnz_per_pe']:>8.0f} {r['mem_bytes']/1024:>10.1f} {r['rounds']:>7} "
              f"{r['local']:>9,} {r['chain']:>9,} {r['bcast']:>8,} {r['stream']:>8,} {r['total']:>9,} "
              f"{r['total']/CLOCK_HZ*1e3:>7.3f}")


if __name__ == "__main__":
    main()
