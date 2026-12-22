#!/usr/bin/env python3
"""
test_host.py — host-only validation of the 2D-cyclic triangular solve.

No Cerebras SDK needed. For each case it
  1. generates a GRG-like multi-tree DAG (or loads --file),
  2. builds the per-PE tables for an S x S grid,
  3. rebuilds A from the tables and checks it equals the original,
  4. runs the host emulator of the device algorithm (same tables, same
     chunk order) and compares y against the float64 reference solve,
  5. prints the per-PE memory footprint and the cycle model.

Usage:
  python3 test_host.py                      # default sweep of small cases
  python3 test_host.py --preset small --S 16 --chunk 256
  python3 test_host.py --K 50000 --S 32 --chunk 128 --no-emulate
  python3 test_host.py --file A.npz [--cutoffs c.npy] --S 64 --plan-only
"""
import argparse
import sys
import time
import numpy as np

from trsv_gen import generate_grg_dag, preset_sizes, reference_solve, load_adjacency
from trsv_partition import (plan_partition, build_buffers, reconstruct_A, emulate,
                            gather_y, describe, bytes_per_pe)
from predict_trsv import predict_cycles


def make_matrix(args, seed):
    if args.file:
        A, cut, _ = load_adjacency(args.file, args.cutoffs)
        info = dict(K=A.shape[0], nnz=A.nnz, levels=len(cut) - 1)
        return A, cut, info
    if args.K:
        n_leaves = max(2, args.K // 15)
        n_levels = args.levels
        n_mut = max(1, args.K - n_leaves - n_leaves // 4)
        b1 = 28.0
    else:
        n_leaves, n_levels, n_mut, b1 = preset_sizes(args.preset)
    A, cut, info = generate_grg_dag(n_leaves, n_levels, n_mut, b1=b1, seed=seed)
    return A, cut, info


def run_case(args, S, chunk, seed):
    t0 = time.perf_counter()
    A, cut, info = make_matrix(args, seed)
    t1 = time.perf_counter()
    print(f"\n=== S={S} CHUNK={chunk} seed={seed}: K={info['K']:,} nnz={info['nnz']:,} "
          f"levels={info['levels']}  (gen {t1-t0:.1f}s)")
    pl = plan_partition(A, cut, S, chunk)
    t2 = time.perf_counter()
    print(describe(pl))
    print(f"  plan {t2-t1:.1f}s")
    pred = predict_cycles(pl)
    print(f"  model: {pred['total']:,} cycles ≈ {pred['total']/850e3:.3f} ms @850MHz  "
          f"(local {pred['local']:,}, chain {pred['chain']:,}, bcast {pred['bcast']:,}, stream {pred['stream']:,})")
    if bytes_per_pe(pl) > 38_000:
        print("  WARNING: per-PE footprint exceeds the 38 KB budget (45 KB failed to link); use a larger S or smaller CHUNK")
    if args.plan_only:
        return True

    rng = np.random.default_rng(seed + 1)
    x = rng.random(pl.K).astype(np.float32)
    bufs = build_buffers(pl, x)
    t3 = time.perf_counter()
    ok = True
    if not args.no_reconstruct:
        A2 = reconstruct_A(pl, bufs)
        same = (A2 != A).nnz == 0 and A2.nnz == A.nnz
        print(f"  table->A reconstruction: {'OK' if same else 'MISMATCH'}  ({time.perf_counter()-t3:.1f}s)")
        ok &= same
    if not args.no_emulate:
        t4 = time.perf_counter()
        y_ref = reference_solve(A, cut, x)
        y_flat = emulate(pl, bufs)
        y_dev = gather_y(pl, y_flat)
        err = np.abs(y_dev - y_ref) / np.maximum(1.0, np.abs(y_ref))
        print(f"  emulate vs reference: max rel err {err.max():.2e}  "
              f"(|y| max {np.abs(y_ref).max():.3e}, {time.perf_counter()-t4:.1f}s)")
        good = err.max() < 1e-4
        print("  " + ("PASS" if good else "FAIL"))
        ok &= good
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, choices=["tiny", "small", "medium", "large", "chr21"])
    ap.add_argument("--K", type=int, default=None, help="approx node count for a custom size")
    ap.add_argument("--levels", type=int, default=12)
    ap.add_argument("--file", default=None, help="adjacency .npz instead of synthetic")
    ap.add_argument("--cutoffs", default=None)
    ap.add_argument("--S", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--no-emulate", action="store_true")
    ap.add_argument("--no-reconstruct", action="store_true")
    args = ap.parse_args()

    if args.preset is None and args.K is None and args.file is None:
        # default sweep: odd/even S, S=1, chunk smaller/larger than S, several seeds
        cases = [("tiny", 1, 64, 0), ("tiny", 2, 16, 1), ("tiny", 3, 8, 2), ("tiny", 4, 64, 3),
                 ("tiny", 7, 32, 4), ("tiny", 8, 256, 5), ("small", 16, 128, 6), ("small", 13, 64, 7)]
        all_ok = True
        for preset, S, chunk, seed in cases:
            args.preset = preset
            all_ok &= run_case(args, S, chunk, seed)
        print("\nALL PASS" if all_ok else "\nSOME FAILED")
        sys.exit(0 if all_ok else 1)
    if args.preset is None:
        args.preset = "small"
    S = args.S or 8
    chunk = args.chunk or 256
    ok = run_case(args, S, chunk, args.seed)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
