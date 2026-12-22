#!/usr/bin/env python3
"""
compile_ab.py — Experiment 2b: compile the A/b memcpy benchmark sized from a
real or synthetic matrix, exactly like compile_trsv.py sizes the solve.

  python3 compile_ab.py --S 320 --preset chr21 --chunk 2048 --channels 8
  python3 compile_ab.py --S 755 --file ../chr1.merged.igd.final_A.npz \
          --cutoffs ../chr1.merged.igd.final_cutoffs.npy --chunk 2048 --channels 16
  python3 compile_ab.py --S 8 --preset tiny --channels 1 --sim
  python3 compile_ab.py --S 8 --preset tiny --channels 1 --local   # Perlmutter SDK container
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from compile_trsv import add_matrix_args, build_matrix, WSE3_FABRIC_DIMS   # noqa: E402
from trsv_partition import plan_partition, describe, device_params, bytes_per_pe   # noqa: E402
from sdk_compile import compile_csl, compile_local   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=0, help="0 = auto (halve from 1024 until <= 38 KB/PE)")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--width-west-buf", type=int, default=0)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--local", action="store_true", help="local cslc ($CSLC, Perlmutter container); implies --sim")
    ap.add_argument("--local-hw", action="store_true",
                    help="local cslc for the real wafer (off-queue build; package with sdk_tools/package_artifact.py)")
    ap.add_argument("--name", default="out_ab")
    add_matrix_args(ap)
    args = ap.parse_args()
    if args.local:
        args.sim = True
    if args.local_hw:
        args.local, args.sim = False, False
    assert 1 <= args.channels <= min(16, args.S)

    cfg = dict(preset=args.preset, K=args.K, levels=args.levels, leaves=args.leaves, b1=args.b1,
               file=args.file, cutoffs=args.cutoffs, seed=args.seed)
    A, cut = build_matrix(cfg)
    if args.chunk > 0:
        pl = plan_partition(A, cut, args.S, args.chunk)
    else:
        chunk = 1024
        while True:
            pl = plan_partition(A, cut, args.S, chunk)
            if bytes_per_pe(pl) <= 38_000 or chunk <= 32:
                break
            chunk //= 2
        args.chunk = chunk
        print(f"auto chunk: CHUNK={chunk}")
    print(describe(pl))
    p = device_params(pl)
    n_pes = args.S * args.S
    for nm, L in (("nz_slot", pl.MAX_NNZ), ("red_pos", pl.MAX_SLOTS), ("x_local", pl.MAX_XY)):
        assert L * n_pes < 2 ** 31, f"{nm}: {L} x {n_pes} elements exceeds the memcpy 2^31 limit"
    ox = 4 + args.width_west_buf
    dims = f"{ox + args.S + 3},{args.S + 2}" if args.sim else WSE3_FABRIC_DIMS
    cslc = (f"--arch=wse3 --fabric-dims={dims} --fabric-offsets={ox},1 "
            f"--params=S:{args.S},NLEVELS:{p['NLEVELS']},MAX_NNZ:{p['MAX_NNZ']},MAX_SLOTS:{p['MAX_SLOTS']},"
            f"MAX_CH:{p['MAX_CH']},MAX_XY:{p['MAX_XY']} --memcpy --channels {args.channels} "
            f"--width-west-buf={args.width_west_buf} -o {args.name}")
    print("cslc:", cslc)
    if args.local or args.local_hw:
        artifact = compile_local(HERE, "layout.csl", cslc, ".")
    else:
        artifact = compile_csl(HERE, "layout.csl", cslc, ".")
    with open("artifact_path.json", "w", encoding="utf-8") as f:
        json.dump(dict(artifact_path=artifact, name=args.name, sim=args.sim, local=args.local,
                       local_hw=args.local_hw, cslc_args=cslc, fabric_dims=dims, S=args.S, chunk=args.chunk,
                       channels=args.channels, params=p, matrix=cfg, K=pl.K, nnz=int(A.nnz),
                       bytes_per_pe=bytes_per_pe(pl)), f, indent=2)
    print("artifact:", artifact)


if __name__ == "__main__":
    main()
