#!/usr/bin/env python3
"""
compile_trsv.py — remote-compile the 2D-cyclic triangular-solve kernel for the
Cerebras Wafer-Scale Cluster (SdkCompiler), sized from the actual matrix.

Builds (or loads) the level-ordered adjacency A, runs the partition planner for
an S x S grid to get the per-PE table sizes, compiles layout.csl with those as
compile-time params, and writes artifact_path.json for launch_trsv.py.

Usage (synthetic, deterministic from the seed so the worker regenerates it):
  python3 compile_trsv.py --S 64 --preset medium --seed 0
  python3 compile_trsv.py --S 755 --preset chr21 --chunk 1024
  python3 compile_trsv.py --S 32 --K 200000 --levels 14 --sim        # appliance simulator
  python3 compile_trsv.py --S 8 --preset tiny --local                # local cslc (SDK container, Perlmutter)
Real adjacency (.npz CSR of the GRG adjacency, any topological order):
  python3 compile_trsv.py --S 755 --file $DATA/chr21_adj.npz [--cutoffs $DATA/chr21_cut.npy]
"""
import argparse
import json
import os
import sys

from sdk_compile import compile_csl, compile_local
from trsv_gen import generate_grg_dag, preset_sizes, load_adjacency
from trsv_partition import plan_partition, describe, device_params, bytes_per_pe

WSE3_FABRIC_DIMS = "762,1172"   # real hardware MUST compile against the full wafer


def add_matrix_args(ap):
    ap.add_argument("--preset", default=None, choices=["tiny", "small", "medium", "large", "chr21"])
    ap.add_argument("--K", type=int, default=None, help="approx node count (custom synthetic)")
    ap.add_argument("--levels", type=int, default=14, help="levels for --K synthetic")
    ap.add_argument("--leaves", type=int, default=None, help="leaf count for --K synthetic")
    ap.add_argument("--b1", type=float, default=28.0)
    ap.add_argument("--file", default=None, help="adjacency .npz (scipy sparse)")
    ap.add_argument("--cutoffs", default=None, help=".npy level cutoffs matching --file order")
    ap.add_argument("--seed", type=int, default=0)


def build_matrix(cfg):
    """Deterministic matrix construction shared by compile and run."""
    if cfg.get("file"):
        A, cut, _ = load_adjacency(cfg["file"], cfg.get("cutoffs"))
        return A, cut
    if cfg.get("K"):
        n_leaves = cfg.get("leaves") or max(2, cfg["K"] // 15)
        n_mut = max(1, cfg["K"] - n_leaves - n_leaves // 4)
        A, cut, _ = generate_grg_dag(n_leaves, cfg["levels"], n_mut, b1=cfg["b1"], seed=cfg["seed"])
        return A, cut
    n_leaves, n_levels, n_mut, b1 = preset_sizes(cfg["preset"] or "small")
    A, cut, _ = generate_grg_dag(n_leaves, n_levels, n_mut, b1=b1, seed=cfg["seed"])
    return A, cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, required=True, help="grid side (S x S PEs, S <= 755)")
    ap.add_argument("--chunk", type=int, default=0,
                    help="nodes per reduce/broadcast chunk; 0 = auto: start at 1024 and halve "
                         "until the per-PE footprint fits the memory budget")
    ap.add_argument("--mem-budget", type=int, default=38_000,
                    help="bytes of PE memory the tables+buffers may use (memcpy + code take the rest of 48 KB)")
    ap.add_argument("--ts-levels", type=int, default=64, help="per-level timestamps recorded")
    ap.add_argument("--sim", action="store_true", help="compile for the simulator (tight fabric)")
    ap.add_argument("--local-hw", action="store_true",
                    help="local cslc ($CSLC) but compiled for the real wafer (762,1172), sim=false; "
                         "package with sdk_tools/package_artifact.py and launch on Neocortex (off-queue build)")
    ap.add_argument("--local", action="store_true",
                    help="compile with a local cslc ($CSLC, e.g. sdk_tools/cslc) instead of an appliance "
                         "job; implies --sim; run_trsv.sh then runs cs_python directly")
    ap.add_argument("--fabric-dims", default=None)
    ap.add_argument("--channels", type=int, default=1, help="memcpy I/O channels (1..16)")
    ap.add_argument("--name", default="out")
    add_matrix_args(ap)
    args = ap.parse_args()
    if args.local:
        args.sim = True
    if args.local_hw:
        args.local, args.sim = False, False

    cfg = dict(preset=args.preset, K=args.K, levels=args.levels, leaves=args.leaves, b1=args.b1,
               file=args.file, cutoffs=args.cutoffs, seed=args.seed)
    A, cut = build_matrix(cfg)
    if args.chunk > 0:
        pl = plan_partition(A, cut, args.S, args.chunk)
    else:
        # auto chunk: the two chunk buffers cost 8*CHUNK bytes and the homed x/y
        # tables ~8*CHUNK/S*chunks, so shrink CHUNK until the footprint fits
        chunk = 1024
        while True:
            pl = plan_partition(A, cut, args.S, chunk)
            if bytes_per_pe(pl, args.ts_levels) <= args.mem_budget or chunk <= 32:
                break
            chunk //= 2
        args.chunk = chunk
        print(f"auto chunk: CHUNK={chunk}")
    print(describe(pl))
    params = device_params(pl, args.ts_levels)

    n_pes = args.S * args.S
    for nm, L in (("nz_slot", pl.MAX_NNZ), ("red_pos", pl.MAX_SLOTS), ("x_local", pl.MAX_XY)):
        if L * n_pes >= 2 ** 31:
            print(f"ERROR: H2D buffer {nm}: {L} x {n_pes} elements >= 2^31; memcpy would overflow. "
                  f"Use a smaller grid or chunk.", file=sys.stderr)
            sys.exit(1)
    if bytes_per_pe(pl, args.ts_levels) > args.mem_budget:
        print(f"WARNING: per-PE footprint {bytes_per_pe(pl, args.ts_levels):,} B exceeds the {args.mem_budget:,} B "
              f"budget (45 KB failed to link on the tiny/S=8 case); increase --S or lower --chunk.", file=sys.stderr)

    if args.fabric_dims:
        fabric_dims = args.fabric_dims
    elif args.sim:
        fabric_dims = f"{args.S + 7},{args.S + 2}"
    else:
        fabric_dims = WSE3_FABRIC_DIMS

    plist = ",".join(f"{k}:{v}" for k, v in params.items())
    cslc_args = (f"--arch=wse3 --fabric-dims={fabric_dims} --fabric-offsets=4,1 "
                 f"--params={plist} --memcpy --channels {args.channels} -o {args.name}")
    print(f"target={'LOCAL SIMULATOR' if args.local else 'SIMULATOR' if args.sim else 'REAL HARDWARE'}"
          f"  cslc args: {cslc_args}")

    src_dir = os.path.dirname(os.path.abspath(__file__))
    if args.local or args.local_hw:
        artifact_path = compile_local(src_dir, "layout.csl", cslc_args, ".")
    else:
        print("Submitting compile job...")
        artifact_path = compile_csl(src_dir, "layout.csl", cslc_args, ".")
    with open("artifact_path.json", "w", encoding="utf-8") as f:
        json.dump(dict(artifact_path=artifact_path, name=args.name, sim=args.sim, local=args.local,
                       local_hw=args.local_hw, cslc_args=cslc_args,
                       fabric_dims=fabric_dims, channels=args.channels, S=args.S, chunk=args.chunk,
                       ts_levels=args.ts_levels, params=params, matrix=cfg,
                       K=pl.K, nnz=int(A.nnz), levels=pl.L), f, indent=2)
    print(f"Done. artifact_path = {artifact_path}")
    if args.local:
        print(f"Run `cs_python run_trsv_test.py --name {args.name}` to execute (local simulator).")
    else:
        print("Run `python3 launch_trsv.py` to execute.")


if __name__ == "__main__":
    main()
