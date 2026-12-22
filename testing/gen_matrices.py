#!/usr/bin/env python3
"""
gen_matrices.py — Pre-generate the GRG-representative scaling matrices ONCE.

Writes .npz files that compile.py / run_test.py then load via --file, so every
experiment uses the exact same bytes: no on-the-fly regeneration (was 2x per run),
no cross-machine RNG risk, and — for strong scaling — the identical matrix across
all grids, guaranteed.

Usage:
  python3 gen_matrices.py                 # generate strong + all weak into $DATA/matrices
  python3 gen_matrices.py --which strong
  python3 gen_matrices.py --dir /some/dir
  python3 gen_matrices.py --list          # just print what would be generated

Matrices are GRG-representative (grg_gen: uniform rows + heavy-tailed columns),
98.94% sparse (density 0.0106), seed 42.
"""

import argparse
import os

import scipy.sparse as sp
from grg_gen import generate_grg_like

SPARSITY = 0.9894          # density ~0.0106
SEED = 42

# Strong scaling: one FIXED proxy, reused across all grids.
STRONG_ROWS, STRONG_COLS = 32000, 400000

# Weak scaling: constant per-PE tile; matrix scales with the grid.
# Representative tile (nnz/PE ~2056, close to the real full-wafer ~2990/PE), same
# 19.4:1 shape as the real tile. The largest (alpha=1.0) matrix is ~1.8B nnz
# (~15 GB, ~60-80 GB RAM to build) — fine on the 188 GB Neocortex node.
WEAK_TILE_C, WEAK_TILE_R = 1940, 100

ALPHAS = [0.25, 0.5, 0.75, 0.9, 1.0]


def grid(a):
    return round(755 * a), round(1170 * a)


def strong_spec():
    return [("grg_strong.npz", STRONG_ROWS, STRONG_COLS)]


def weak_specs():
    specs = []
    for a in ALPHAS:
        W, H = grid(a)
        specs.append((f"grg_weak_a{a}.npz", H * WEAK_TILE_R, W * WEAK_TILE_C))
    return specs


def gen_and_save(path, m, n, list_only):
    if list_only:
        approx = SPARSITY  # noqa: F841
        print(f"  {os.path.basename(path):22s} {m:>7} x {n:<9}  ~{int((1-SPARSITY)*m*n):>13,} nnz")
        return
    if os.path.exists(path):
        print(f"  [skip] exists: {path}")
        return
    A = generate_grg_like(m, n, density=1.0 - SPARSITY, seed=SEED)
    sp.save_npz(path, A)
    print(f"  [ok] {os.path.basename(path):22s} {m}x{n}  nnz={A.nnz:,}  "
          f"{os.path.getsize(path)/1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.environ.get("DATA", os.path.expanduser("~/kakuro/data")), "matrices"))
    ap.add_argument("--which", nargs="*", default=["strong", "weak"],
                    choices=["strong", "weak"])
    ap.add_argument("--list", action="store_true", help="print specs, don't generate")
    args = ap.parse_args()

    if not args.list:
        os.makedirs(args.dir, exist_ok=True)
    print(f"matrix dir: {args.dir}")
    if "strong" in args.which:
        print("strong proxy (fixed, reused across all grids):")
        for name, m, n in strong_spec():
            gen_and_save(os.path.join(args.dir, name), m, n, args.list)
    if "weak" in args.which:
        print(f"weak matrices (tile {WEAK_TILE_C}c x {WEAK_TILE_R}r per PE):")
        for name, m, n in weak_specs():
            gen_and_save(os.path.join(args.dir, name), m, n, args.list)
    print("done.")


if __name__ == "__main__":
    main()
