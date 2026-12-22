#!/usr/bin/env python3
"""
compile_dld.py — compile the DLD sparse triangular solve (trsv/dld/) sized from the actual system.

Builds the system (dld_matrix.build_system: binary GRG, non-binary system on the GRG structure, or a
general factor), the class map, rounds and the per-PE plan; compiles layout.csl with the plan's sizes
as compile-time params; writes artifact_path.json (with every planning choice, so the worker rebuilds
the identical plan) for launch_dld.py / run_dld_test.py.

  python3 compile_dld.py --S 8 --preset tiny --local                     # Perlmutter SDK container (sim)
  python3 compile_dld.py --S 8 --preset tiny --val-seed 1 --local        # non-binary values
  python3 compile_dld.py --S 755 --file A.npz --cutoffs c.npy --local-hw # off-queue hardware build
Knobs: --chunk (0 = auto: 1024 halved until <= --mem-budget), --G (segment length, odd; default
odd ~sqrt(S)), --classes cyclic|tail [--tail-cap N], --rounds round|level.
"""
import argparse
import functools
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

from sdk_compile import compile_csl, compile_local                          # noqa: E402
from dld_matrix import build_system, add_matrix_args, matrix_cfg            # noqa: E402
from dld_plan import (classes_for, rounds_for, plan_dld, describe, device_params,   # noqa: E402
                      bytes_per_pe, default_G, ready_keys, defer_outputs, balance_sched, tail_range,
                      output_range)

WSE3_FABRIC_DIMS = "762,1172"


def add_plan_args(ap):
    ap.add_argument("--S", type=int, required=True, help="grid side (S x S PEs, S <= 755); with --aux: the number "
                    "of PE columns W, the classes are then W minus the auxiliary columns")
    ap.add_argument("--aux", type=int, default=0, help="g > 0: the auxiliary-column kernel (layout_aux.csl): every "
                    "(g + 1)-th PE column only joins row streams, so no PE runs three streams per row. The plan is "
                    "made for the S = W - (auxiliary columns) classes; a --schedule must be for that S")
    ap.add_argument("--chunk", type=int, default=0, help="rows per piece; 0 = auto (fit --mem-budget)")
    ap.add_argument("--G", type=int, default=0, help="two-phase segment length (odd); 0 = odd ~sqrt(S)")
    ap.add_argument("--classes", default="cyclic", choices=["cyclic", "tail", "near", "level", "levelcyc"],
                    help="level / levelcyc: the prior level-set mappings (Taylor & Olson; dld_plan.classes_for), with --rounds level")
    ap.add_argument("--near-rows", type=int, default=256, help="--classes near: levels below this many rows per class")
    ap.add_argument("--tail-level", type=int, default=None)
    ap.add_argument("--tail-cap", type=int, default=None)
    ap.add_argument("--rounds", default="round", choices=["round", "level"])
    ap.add_argument("--schedule", default=None,
                    help="npz with pi (int32[K]) and rnd (int32[K]) per row, e.g. from sched_study.py --write-schedule; "
                         "replaces --classes/--rounds. Copied into the build dir as schedule.npz (staged by launch_dld.py)")
    ap.add_argument("--mirror", action="store_true",
                    help="the fused operator G D G^T with the graph stored ONCE (kernel MIRROR, dld_mirror.py): plan the "
                         "UP system alone (b on the samples: --b-sources; the mutation rows as its outputs: --outputs; "
                         "--x-homes / --y-homes balanced), D from --fused-scale; the kernel runs DOWN on UP's tables "
                         "over perpendicular routes, and a sample's output lands on its input's PE (w_out)")
    ap.add_argument("--mem-budget", type=int, default=36_000)
    ap.add_argument("--ts", type=int, default=64, help="per-round time stamps recorded (max)")
    ap.add_argument("--row-order", default="index", choices=["index", "ready"],
                    help="rows inside a (class, round): by index, or earliest-ready first (host only)")
    ap.add_argument("--defer-outputs", action="store_true", help="rows without consumers fire in one final round")
    ap.add_argument("--b-sources", action="store_true",
                    help="b is zero on rows with inputs (GRG): x H2D carries only the source rows")
    ap.add_argument("--x-homes", default=None, choices=["legacy", "balanced"],
                    help="PE that holds each b~ value: legacy = r3 layout (cpos %% S, strided pack loop); balanced = "
                         "round-robin over the class's PE row (x_pos/x_seg tables, kernel XTAB=1): fewer x words per PE. "
                         "Default balanced (CS-3: kernel within 0.3 %% of legacy on three builds, +1.2 %% on chr1 "
                         "auxiliary rows; a solve's I/O 2.0-2.5x faster)")
    ap.add_argument("--aux-rows", type=int, default=0, choices=[0, 1], help="1 (with --aux g): the auxiliary layout "
                    "turned by 90 degrees (layout_auxt.csl): lanes run N-S and the auxiliary join PEs are extra PE "
                    "ROWS, so --S may exceed 755 (the wafer has 1,170 kernel rows): --S 783 --aux 28 keeps all 755 "
                    "classes on 755 x 783 PEs. Same PE program, tables and emulator")
    ap.add_argument("--trim", type=int, default=0, choices=[0, 1], help="1 (square kernel; built into --aux): role "
                    "and piece counts once in dld_init, no clearing at the start of a solve (kernel TRIM=1)")
    ap.add_argument("--qrole", type=int, default=0, choices=(0, 1),
                    help="square kernel: 1 = role-specific queue binding (each PE binds only its own role's colors: "
                         "the row reduce + column multicast on queues 2-4, 5-7 free for a perpendicular set); "
                         "several programs per memcpy column instead of one")
    ap.add_argument("--pca", type=int, default=0,
                    help="NPC > 0 (square kernel, --fused --same-homes): PCA on the wafer (kernel NPC; dld_pca, "
                         "pca_project, pca_store; run_pca.py): power iteration with the demeaning, the deflation "
                         "against up to NPC stored components and the normalization done on the PEs, through an "
                         "all-reduce on the solve's own routes")
    ap.add_argument("--align", default="0", help="aligned start: 'AX,AY' = cycles of launch stagger per PE column "
                    "(west to east) and per PE row (last row first) to compensate; take them from the "
                    "LAUNCH_STAGGER line any run prints. PE (x, y) waits AX * (width - 1 - x) + AY * y cycles after "
                    "its launch, so all PEs start together and the solve is timed from the aligned start (kernel "
                    "ALIGNX / ALIGN, in 1/16 cycles). A single number is AY only. 0 = off")
    ap.add_argument("--fifo-pad", action="store_true", help="every solve leaves the 32-word FIFO of a combining PE "
                    "(leader, diagonal) with its pointers where it found them: the PE pushes and pops the rest of a "
                    "multiple of 32 words after the end stamp (kernel FIFOPAD). Without it a PE that pushes T words "
                    "per solve starts solve k at k * T mod 32, and the solves of one build differ by a few cycles "
                    "per PE in a pattern that repeats (CS-3). The square kernel, plain solves")
    ap.add_argument("--go-start", type=int, default=0, help="N > 0 (square kernel, one solve per launch): the launch "
                    "only arms the PEs and the solve starts on one wavelet that PE (0, S - 1) sends N cycles after "
                    "its own launch, east along the last PE row and north up the PE columns (kernel GOSTART). An "
                    "instrument: it measures the launch's arrival per PE (CS-3: the same in every solve, "
                    "so it does NOT make a build's solves repeat; they differ for another reason) and lets the start "
                    "pattern be set on the wafer. N must exceed the launch's spread over the wafer plus the first "
                    "solve's set-up (16384 leaves 15 k cycles; the driver prints GO_START and fails a run whose "
                    "margin is too small). With --align the aligned wait counts from the wavelet (2.27,2.18)")
    ap.add_argument("--pt16", type=int, default=None, choices=[0, 1], help="default 1 on the square kernel (the "
                    "auxiliary kernels have no PT16: 0 there; CS-3"
                    ": square, fused, batch / iter and mirror builds all PASS): the index tables (per "
                    "piece: nz_seg, red_seg, len_row, len_col, need, need_d, loc_seg, x_seg, y_seg; per round: q_row, "
                    "q_col; per home: x_pos, y_pos) are u16 on the device (kernel PT16, 16-bit memcpy): 2 B less per "
                    "entry (chr1 500k at CHUNK 512: ~1.2 KB per PE). 0: i32 (the kernel before)")
    ap.add_argument("--rp16", type=int, default=None, choices=[0, 1], help="default: 1 on the square kernel for the wafer; 0 "
                    "on auxiliary kernels, and on --sim / --local builds with both home tables balanced (the SDK 2.10.1 "
                    "simulator mishandles that pair; the CS-3 does not). 1 (square kernel): the per-slot position "
                    "table red_pos is 16 bits wide (kernel RP16=1, 16-bit memcpy): 2 bytes less per accumulator slot "
                    "on every PE, no change in speed")
    ap.add_argument("--map2", type=int, default=0, choices=[0, 1], help="opt-in (default 0 = one nonzero per "
                    "callback, the final kernel). 1, square kernel, binary matrix, no --mirror: the apply takes two "
                    "nonzeros per @map callback (kernel MAP2; dld_plan._map2_tables pairs the table words and pads a "
                    "segment whose count is odd or where one slot holds more than half): 14 cycles per nonzero "
                    "instead of 15 and a dearer call in opbench, but NO gain in the solve on the CS-3 (chr21 44,132 "
                    "against 44,170 cycles: not adopted; no model covers it)")
    ap.add_argument("--packnz", type=int, default=1, choices=[1], help="always 1 (kept so older command lines run): "
                    "one table word per nonzero in byte offsets, slot*4 | (pos*4) << 16, and the @map callbacks index "
                    "[*]u8 views (Cerebras' suggestion, the only form): SDK 2.10 apply 17 -> 15 cycles "
                    "per nonzero (valued 19 -> 17), pack 11 -> 10, unpack 8 -> 7 (mapbench, simulator). A plan needs "
                    "4 x CHUNK and 4 x slots per PE below 65536; one that does not fit stops (no fallback)")
    ap.add_argument("--y-homes", default=None, choices=["legacy", "balanced"],
                    help="PE that captures each output: legacy = PE row cpos %% S; balanced = round-robin over the "
                         "class's PE column (tables only): fewer y words per PE, so a shorter y D2H. Default balanced "
                         "(chr21: 14 -> 4 words per PE, a solve's complete I/O 5.0 -> 2.1 ms on auxiliary rows)")
    ap.add_argument("--y-order", default=None, choices=["plan", "natural", "xhome"],
                    help="balanced y homes: which PE of its class's column takes which output. natural (the default "
                         "with --y-homes balanced) = the PE row rises with the row number, so ROW_MAJOR host arrays "
                         "(DevIO's default for such a plan: the faster read) unpack in row order as fast as COL_MAJOR "
                         "ones did; plan = round-robin in (chunk, position) order (older builds; the "
                         "one to use with COL_MAJOR arrays). xhome (--fused): the PE row of an output's home "
                         "rises with the PE row of the same sample's input home, for a caller that feeds outputs "
                         "back as inputs in one pass (DevIO.operator_map). Tables only: the same kernel and words "
                         "per PE")
    ap.add_argument("--y-slack", type=int, default=0,
                    help="--y-range: the output rows it moves to another class go this many rounds past their "
                         "latest input from another class (their new class is unrelated to their inputs')")
    ap.add_argument("--same-words", type=int, default=1,
                    help="--same-homes with the samples' inputs in fewer PE rows (fused_gate.py --same-lanes): words "
                         "per PE; the regions then cover only those rows (kernel YDST)")
    ap.add_argument("--same-homes", action="store_true",
                    help="--fused, with a schedule written by fused_gate.py --same-homes: the input and the output "
                         "of a sample have their homes on the SAME PE (PE row = the input's class, PE column = the "
                         "output's class, one word per PE), so the x region is the y region and the y array of one "
                         "application is the x array of the next: a caller that feeds outputs back needs no host "
                         "pass between two applications (DevIO.operator_map is the identity). f32 I/O")
    ap.add_argument("--x-cols", type=int, default=0,
                    help="balanced x homes: deal each class's b~ over the first K PE columns only (0 = all S): the "
                         "host copies b~ into K full columns (fewer padded words; square and auxiliary-column kernels, not --aux-rows)")
    ap.add_argument("--io16", default="none", choices=["none", "y", "x", "xy", "y24", "y21"],
                    help="half-precision host I/O (kernel IO16): y = the outputs leave as f16, x = b~ arrives as f16, "
                         "two values per 32-bit word of a transfer, so half the words on the link for that vector. "
                         "The solve stays in f32. Lossy: 11 significant bits (rounding up to 4.9e-4 relative), |value| < 65504 "
                         "(the driver scales a GRG right-hand side by a power of two to stay below it). Use y: on the "
                         "CS-3 the outputs came back within 4.9e-4 of pygrgl. x / xy also round b~, and that is "
                         "amplified where outputs cancel (0.19 relative on a random right-hand side) for 0.06 ms. "
                         "y24 / y21 = the outputs leave packed, the top 24 / 21 bits of each f32 (kernel array y_pack, "
                         "square kernel, ROW_MAJOR host arrays): 3 words per 4 values with an error of 2^-16 (1.5e-5), "
                         "or 2 words per 3 values with 2^-13 (1.2e-4, the bytes of f16 at a quarter of its error when "
                         "a PE holds a multiple of 3 values). No range limit and no scaling")
    ap.add_argument("--valp", type=int, default=0, choices=[0, 1],
                    help="1: a valued system keeps values only for its nonzeros that are not 1 (kernel VALUED = 2: the "
                         "unit nonzeros of each column chunk first, the others last with their values; needs "
                         "--packnz 1). For --fused with weights: only the entries between the two halves carry one "
                         "(chr1: at most 483 per PE against 2,901 nonzeros)")
    ap.add_argument("--batch", type=int, default=1,
                    help="B > 1: the kernel also exports dld_batch, B solves per launch for B right-hand sides sent in "
                         "one H2D and read back in one D2H (kernel NB; x_local / y_local hold B vectors). For small "
                         "transfers, where the fixed cost of a call counts: the fused operator's link pattern costs "
                         "0.55 ms per application one at a time and 0.33 with B = 4 (CS-3, 48 channels). Square "
                         "kernel, f32 I/O, one y region")
    ap.add_argument("--y-range", action="store_true",
                    help="few outputs (fewer than one word of them per PE, e.g. --fused: 400,000 on 755 x 755): move "
                         "the output rows into a contiguous range of classes (dld_plan.output_range), so that only "
                         "those PE columns hold output homes and the y read covers that range of full columns "
                         "(541 x 755 words = 1.63 MB instead of 2.28 MB). Rows change class without a swap: for a "
                         "schedule built from the rounds, not for a placer schedule tuned to its pieces")
    ap.add_argument("--y-tail", action="store_true",
                    help="two-region y read (dld_plan.tail_range): output rows change class (swaps that keep the "
                         "rounds) until only a contiguous range of PE columns needs the last word of the outputs; "
                         "the host reads L - 1 words from every PE and one word from that range (chr1: -4.8 %% of "
                         "the y bytes; pays for one solve at a time, not for queued ones). Square kernel, balanced "
                         "y homes")
    ap.add_argument("--balance-io", action="store_true",
                    help="swap the classes of rows without a neighbour in their own round so that no class holds "
                         "more b rows / output rows than an even split needs words for (dld_plan.balance_sched): "
                         "one word less of y per PE on chr21. Host only; the rounds, also a placer schedule's, stay")


def fast_defaults(args):
    """Options left unset take the values of the fastest build that the kernel and the other options allow (the
    builds of record): FIFO combine, clearing sends, two column buffers, the packed nonzero word,
    the 16-bit slot position table on the square kernel (on simulator builds not with both home tables balanced),
    the 16-bit index tables (PT16, every kernel) and balanced x / y homes. Pass a value
    to get anything else, e.g. --combine 0 --autozero 0 --colbuf 1 --rp16 0 (the packed byte-offset nonzero word
    is not optional)."""
    aux = int(getattr(args, "aux", 0) or 0)
    # balanced homes (CS-3): the I/O words per PE of io-opt's layout (chr21 y 14 -> 4, x 2 -> 1); kernel
    # against the r3 homes: chr21 square 49,551 / 49,602 (same session), chr21 aux rows 47,231 / 47,367, chr1 square
    # 131,399 / 130,979, chr1 aux rows 127,951 / 126,493 (+1.2 %, same compiler) = 0.002 ms against ~9 ms of I/O
    # saved per solve. --x-homes legacy --y-homes legacy for kernel-only cycle studies
    for nm in ("x_homes", "y_homes"):
        if hasattr(args, nm) and getattr(args, nm) is None:
            setattr(args, nm, "balanced")
    args.packnz = 1                                  # byte offsets, the only form
    if getattr(args, "rp16", None) is None:
        both = getattr(args, "x_homes", "legacy") == "balanced" and getattr(args, "y_homes", "legacy") == "balanced"
        # with both home tables balanced the SDK 2.10.1 simulator mishandles the 16-bit table, the CS-3 does not:
        # a build for the wafer (not --sim / --local) takes it (2 B per slot; chr1 500k needs it to link; CS-3
        # mirror and single solves: every check PASS)
        hw = not (getattr(args, "sim", False) or getattr(args, "local", False))
        args.rp16 = int(not aux and (not both or hw))
    # pt16: the square kernel's (the auxiliary kernels have no PT16 and keep 32-bit tables; a 1 there made the plan
    # count 2-byte tables the device does not have: chr21 aux rows 17,424 B reported for 18,308)
    for name, val in (("combine", 1), ("autozero", 1), ("colbuf", 2), ("pt16", int(not aux))):
        if hasattr(args, name) and getattr(args, name) is None:
            setattr(args, name, val)
    return args


def plan_cfg(args):
    fast_defaults(args)
    aux = int(getattr(args, "aux", 0) or 0)
    extra = {}
    if aux:
        from dld_plan import aux_cols
        W = args.S
        args.S = len(aux_cols(W, aux))            # classes = PE rows; everything below plans for them
        extra = dict(aux=aux, W=W)
    return dict(extra, S=args.S, chunk=args.chunk, G=args.G or default_G(args.S), classes=args.classes,
                tail_level=args.tail_level, tail_cap=args.tail_cap, rounds=args.rounds,
                near_rows=args.near_rows, mem_budget=args.mem_budget, ts=args.ts, row_order=args.row_order,
                defer_outputs=bool(args.defer_outputs), b_sources=bool(args.b_sources),
                x_homes=args.x_homes, y_homes=args.y_homes, schedule=getattr(args, "schedule", None),
                x_cols=int(getattr(args, "x_cols", 0) or 0), balance_io=bool(getattr(args, "balance_io", False)),
                io16={"none": 0, "y": 1, "x": 2, "xy": 3, "y24": 4, "y21": 8}[getattr(args, "io16", "none")],
                y_tail=bool(getattr(args, "y_tail", False)), y_range=bool(getattr(args, "y_range", False)),
                nb=max(1, int(getattr(args, "batch", 1) or 1)), valp=int(getattr(args, "valp", 0) or 0),
                y_order=(getattr(args, "y_order", None)
                         or ("natural" if args.y_homes == "balanced" else "plan")),
                same_homes=bool(getattr(args, "same_homes", False)),
                same_words=int(getattr(args, "same_words", 1) or 1),
                y_slack=int(getattr(args, "y_slack", 0) or 0),
                packnz=1, rp16=int(getattr(args, "rp16", 0)),
                pt16=int(getattr(args, "pt16", 0) or 0),
                map2=int(getattr(args, "map2", 0) or 0),
                mirror=bool(getattr(args, "mirror", False)))


def _md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def stage_schedule(pcfg):
    """Copy --schedule into the cwd (the build dir) as schedule.npz and record its md5, so the driver on the worker
    rebuilds the identical plan from the staged copy."""
    import shutil
    src = pcfg.get("schedule")
    if not src:
        return
    if os.path.abspath(src) != os.path.abspath("schedule.npz"):
        shutil.copyfile(src, "schedule.npz")
    pcfg["schedule"] = "schedule.npz"
    pcfg["schedule_md5"] = _md5("schedule.npz")
    d = np.load("schedule.npz", allow_pickle=False)
    pcfg["classes"] = "sched:" + (str(d["spec"]) if "spec" in d.files else "file")   # shows up in the RESULT line


def schedule_from_file(pcfg, K):
    """(pi, rnd, info) from pcfg['schedule']; checks the md5 recorded at compile time."""
    path = pcfg["schedule"]
    if pcfg.get("schedule_md5"):
        got = _md5(path)
        assert got == pcfg["schedule_md5"], f"schedule {path}: md5 {got} != compiled {pcfg['schedule_md5']}"
    d = np.load(path, allow_pickle=False)
    pi = d["pi"].astype(np.int64)
    rnd = d["rnd"].astype(np.int64)
    assert len(pi) == K and len(rnd) == K, f"schedule {path}: {len(pi)} rows, system has {K}"
    spec = str(d["spec"]) if "spec" in d.files else "?"
    return pi, rnd, dict(schedule=path, spec=spec)


def make_plan(mcfg, pcfg, log=print, verbose=True):
    """System + class map + rounds + plan, deterministic from the two config dicts.
    pcfg['chunk'] == 0 picks CHUNK (1024 halved until the footprint fits) and records it."""
    t0 = time.perf_counter()
    sysd = build_system(mcfg)
    from dld_plan import _rss_gb
    log(f"  system: {sysd['kind']}: K={sysd['K']:,} nnz={sysd['nnz']:,} heights={int(sysd['height'].max()) + 1} "
        f"({time.perf_counter() - t0:.1f}s, peak RSS {_rss_gb():.1f} GB)")
    if pcfg.get("schedule"):
        pi, rnd, cinfo = schedule_from_file(pcfg, sysd["K"])
        assert int(pi.max()) < pcfg["S"] and int(pi.min()) >= 0, "schedule classes outside [0, S)"
    else:
        pi, cinfo = classes_for(sysd["N"], sysd["height"], pcfg["S"], pcfg["classes"],
                                tail_level=pcfg.get("tail_level"), tail_cap=pcfg.get("tail_cap"),
                                near_rows=pcfg.get("near_rows", 256))
        rnd = rounds_for(sysd["N"], pi, sysd["height"], pcfg["rounds"])
    if pcfg.get("defer_outputs"):
        rnd, nout = defer_outputs(sysd["N"], rnd)
        log(f"  defer outputs: {nout:,} rows without consumers moved to the final round")
    log(f"  classes {pcfg['classes']} {cinfo}; rounds ({pcfg['rounds']}): {int(rnd.max()) + 1} "
        f"({time.perf_counter() - t0:.1f}s)")
    if pcfg.get("balance_io"):
        K_ = sysd["K"]
        if sysd.get("b_rows") is not None:
            bm = np.asarray(sysd["b_rows"], dtype=bool)
        elif pcfg.get("b_sources"):
            bm = np.diff(sysd["N"].indptr) == 0
        else:
            bm = np.ones(K_, dtype=bool)
        ym = sysd.get("y_rows") if sysd.get("y_rows") is not None else np.ones(K_, dtype=bool)
        # homes per word of a transfer: a PE holds one value per word, or two with half-precision I/O
        i16 = int(pcfg.get("io16", 0))
        pi, binfo = balance_sched(sysd["N"], pi, rnd, pcfg["S"], [bm, ym],
                                  homes=[(pcfg.get("x_cols") or pcfg["S"]) * (2 if i16 & 2 else 1),
                                         pcfg["S"] * (2 if i16 & 1 else 1)])
        log(f"  balance-io (b rows, output rows): {binfo} ({time.perf_counter() - t0:.1f}s)")
    y_range = x_range = xy_rows = None
    if pcfg.get("same_homes"):
        # the schedule (fused_gate.py --same-homes) already gave every output row a class of its own inside its
        # input's lane; here they are only checked and the homes follow from them
        assert sysd.get("fused") and not pcfg.get("y_tail") and not int(pcfg.get("io16", 0)), \
            "--same-homes: the fused system, f32 I/O, no --y-tail"
        ym_ = np.flatnonzero(sysd["y_rows"])
        pe_ = pi[ym_] * pcfg["S"] + pi[sysd["K"] - 1 - ym_]
        words_ = int(np.bincount(pe_).max())
        assert words_ == int(pcfg.get("same_words", 1) or 1), \
            f"--same-homes: {words_} samples on a PE, --same-words {pcfg.get('same_words', 1)}: the schedule is " \
            "not one of fused_gate.py --same-homes with that many words"
        y_range = x_range = (int(pi[ym_].min()), int(pi[ym_].max()) - int(pi[ym_].min()) + 1)
        lanes_ = pi[sysd["K"] - 1 - ym_]
        xy_rows = (int(lanes_.min()), int(lanes_.max()) - int(lanes_.min()) + 1) if words_ > 1 else None
        log(f"  same homes: {len(ym_):,} samples, {words_} per PE, in {y_range[1]} classes from {y_range[0]}"
            + (f", PE rows {xy_rows[0]}..{xy_rows[0] + xy_rows[1] - 1}" if xy_rows else "") + ": the x region "
            f"is the y region")
    elif pcfg.get("y_range"):
        assert pcfg.get("y_homes") == "balanced" and not pcfg.get("y_tail"), "--y-range: balanced y homes, no --y-tail"
        ym_ = sysd.get("y_rows") if sysd.get("y_rows") is not None else np.ones(sysd["K"], dtype=bool)
        pi, rnd, rinfo = output_range(sysd["N"], pi, rnd, pcfg["S"], ym_,
                                      per=(2 if int(pcfg.get("io16", 0)) & 1 else 1),
                                      row_slack=int(pcfg.get("y_slack", 0) or 0))
        assert rinfo is None or pcfg.get("y_range_cols") in (None, list(rinfo["range"])), \
            f"y range {rinfo['range']} is not the compile's {pcfg.get('y_range_cols')}"
        if rinfo:
            y_range = tuple(rinfo["range"])
            pcfg["y_range_cols"] = list(y_range)
            log(f"  y range: {rinfo['moves']:,} output rows moved ({rinfo['later']:,} of them one round later: rounds "
                f"{int(rnd.max()) + 1}); outputs in {y_range[1]} classes from {y_range[0]} "
                f"({time.perf_counter() - t0:.1f}s)")
        else:
            log("  y range: nothing to gain (the outputs fill every PE column), or a row cannot move: all columns")
    y_tail = None
    if pcfg.get("y_tail"):
        assert pcfg.get("y_homes") == "balanced", "--y-tail needs --y-homes balanced"
        ym_ = sysd.get("y_rows") if sysd.get("y_rows") is not None else np.ones(sysd["K"], dtype=bool)
        fixed = pcfg.get("y_tail_range")                 # the driver repeats the compile's range
        if fixed is not None or "y_tail_range" not in pcfg:
            pi, tinfo = tail_range(sysd["N"], pi, rnd, pcfg["S"], ym_, per=(2 if int(pcfg.get("io16", 0)) & 1 else 1),
                                   fixed=fixed, log=log)
            assert fixed is None or tinfo is not None, "y tail: the compile's range cannot be repeated"
            pcfg["y_tail_range"] = list(tinfo["range"]) if tinfo else None
            if tinfo:
                y_tail = tuple(tinfo["range"]) + (int(tinfo["L"]),)        # DevIO: only if the plan still has L words
                log(f"  y tail: {tinfo['moves']:,} swaps; y {tinfo['words_before'] * 4e-6:.2f} -> "
                    f"{tinfo['words'] * 4e-6:.2f} MB (last word from {y_tail[1]} PE columns from {y_tail[0]}) "
                    f"({time.perf_counter() - t0:.1f}s)")
            else:
                log("  y tail: nothing to gain, or the swaps do not exist: one y region")
    row_key = None
    if pcfg.get("row_order", "index") == "ready":
        row_key = ready_keys(sysd["N"], pi, rnd, sysd["height"], pcfg["S"])
        log(f"  row order: earliest-ready first ({time.perf_counter() - t0:.1f}s)")
    chunk = pcfg["chunk"]
    ts = min(pcfg.get("ts", 64), int(rnd.max()) + 1)
    kw = dict(valued=sysd["valued"], verbose=verbose, row_key=row_key, y_rows=sysd.get("y_rows"),
              b_sources=bool(pcfg.get("b_sources")), x_homes=pcfg.get("x_homes", "legacy"),
              y_homes=pcfg.get("y_homes", "legacy"), packnz=True,
              y_order=pcfg.get("y_order", "plan"),
              b_rows=sysd.get("b_rows"), x_cols=(pcfg.get("x_cols") or None), valp=bool(pcfg.get("valp", 0)))
    # two nonzeros per @map callback: the square kernel on a binary matrix whose table only the apply reads (the
    # mirror's gather stores to pk[pos]: its pairs would need two different positions; values: not built)
    kw["map2"] = bool(pcfg.get("map2", 0)) and not sysd["valued"] and not pcfg.get("mirror") and not pcfg.get("aux")
    if pcfg.get("mirror"):
        assert not sysd.get("fused") and pcfg.get("x_homes") == "balanced" and pcfg.get("y_homes") == "balanced" \
            and not pcfg.get("same_homes") and not int(pcfg.get("io16", 0)) \
            and not pcfg.get("y_range") and not pcfg.get("y_tail"), \
            "--mirror: the UP system (not --fused), balanced x and y homes, f32 I/O"
        # x homes in the fewest PE columns that keep the words per PE (x_cols "auto"): the outputs w_out sit at
        # the x homes, so this region is both directions' (chr21: 530 of 755 columns)
        kw.update(mirror=True, x_cols="auto")
    if pcfg.get("same_homes"):
        kw.update(x_homes="paired", y_homes="paired", y_order="plan", x_cols=None,
                  y_pair=sysd["K"] - 1 - np.arange(sysd["K"], dtype=np.int64))
    if kw["y_order"] == "xhome":
        assert sysd.get("fused"), "--y-order xhome: the fused system (an output's paired input is its sample)"
        _K2 = sysd["K"]                              # output row r <-> the sample's input row K - 1 - r
        kw["y_pair"] = _K2 - 1 - np.arange(_K2, dtype=np.int64)
    rp16 = bool(pcfg.get("rp16", 0))                # red_pos in 16 bits (kernel RP16): counted by bytes_per_pe
    pt16 = bool(pcfg.get("pt16", 0))                # index tables in 16 bits (kernel PT16): counted too
    io16 = int(pcfg.get("io16", 0))                 # half-precision I/O arrays (kernel IO16): counted too
    nb = max(1, int(pcfg.get("nb", 1) or 1))        # batched launch (kernel NB): counted by bytes_per_pe
    if chunk:
        pl = plan_dld(sysd["N"], pi, rnd, pcfg["S"], chunk, pcfg["G"], **kw)
        pl.rp16, pl.io16, pl.y_tail, pl.y_range, pl.NB, pl.x_range, pl.xy_rows = (rp16, io16, y_tail, y_range, nb, x_range, xy_rows)
        pl.pt16 = pt16
    else:
        chunk = 1024
        while True:
            pl = None                                   # free the previous attempt before re-planning
            pl = plan_dld(sysd["N"], pi, rnd, pcfg["S"], chunk, pcfg["G"], **kw)
            pl.rp16, pl.io16, pl.y_tail, pl.y_range, pl.NB, pl.x_range, pl.xy_rows = (rp16, io16, y_tail, y_range, nb, x_range, xy_rows)
            pl.pt16 = pt16
            if bytes_per_pe(pl, ts) <= pcfg["mem_budget"] or chunk <= 32:
                break
            log(f"  CHUNK={chunk}: {bytes_per_pe(pl, ts):,} B/PE > budget {pcfg['mem_budget']:,}: halving")
            chunk //= 2
        pcfg["chunk"] = chunk
    if pcfg.get("mirror"):
        # D at the y homes (the mutation rows UP leaves on the PEs): the kernel's m_val, for DOWN's coupling D y
        from dld_matrix import fused_scale_values
        Dm = fused_scale_values(sysd["K"], mcfg.get("fused_scale"))
        pl.mval_home = np.ones((pl.MAX_Y, pl.n_pes), dtype=np.float32)
        pl.mval_home[pl.y_local_idx, pl.y_pe] = Dm[pl.y_sel].astype(np.float32)
        pl.mval = bool((Dm[pl.y_sel] != 1.0).any())
        pl.mirror_D = Dm
        if not pl.mval:
            pl.mval_home = None
        log(f"  mirror: one table set; DOWN on UP's tables; coupling D on {len(pl.y_sel):,} rows "
            f"({'values' if pl.mval else 'all 1'}); samples per PE at most {pl.MAX_X}")
    log(f"  plan done ({time.perf_counter() - t0:.1f}s, peak RSS {_rss_gb():.1f} GB)")
    return sysd, pl, ts


def main():
    global print
    print = functools.partial(print, flush=True)     # stage logs survive an OOM kill
    ap = argparse.ArgumentParser()
    add_plan_args(ap)
    add_matrix_args(ap)
    ap.add_argument("--sim", action="store_true", help="appliance simulator (tight fabric)")
    ap.add_argument("--local", action="store_true", help="local cslc ($CSLC), simulator; implies --sim")
    ap.add_argument("--local-hw", action="store_true", help="local cslc for the real wafer (off-queue build)")
    ap.add_argument("--fabric-dims", default=None)
    ap.add_argument("--channels", type=int, default=0, help="memcpy I/O channels; 0 = min(16, S). The SDK's cslc takes 1..16; "
                    "the derived front end of streambench/mk_cslc_x.sh (CSLC=.../cslc_x, an unsupported experiment) "
                    "more: 32 and 48 ran on the CS-3 and raise the link rate, a 60-channel build did not finish "
                    "(CS-3)")
    ap.add_argument("--params-only", action="store_true", help="write artifact_path.json without submitting a compile")
    ap.add_argument("--name", default="out")
    ap.add_argument("--prof", type=int, default=0, help="per-PE event log entries (0 = compiled out)")
    ap.add_argument("--prof-words", type=int, default=2, choices=[1, 2], help="words per event-log entry: 2 (id | "
                    "piece, 32-bit clock), or 1 = compact (4 + 8 + 20 bits; kernel PROFW) for builds with little "
                    "free memory. The square kernel only")
    ap.add_argument("--combine", type=int, default=None, help="1 (default): leaders/diagonal take two streams through a FIFO")
    ap.add_argument("--colbuf", type=int, default=None, help="2 (default): second column receive buffer")
    ap.add_argument("--autozero", type=int, default=None, help="1 (default): stage-2 sends clear the buffer, pack skips the zero pass")
    args = ap.parse_args()
    if args.local:
        args.sim = True
    if args.local_hw:
        args.local, args.sim = False, False
    mcfg = matrix_cfg(args)
    pcfg = plan_cfg(args)                        # --aux: args.S becomes the number of classes = PE rows
    if args.channels <= 0:
        args.channels = min(16, args.S)          # cslc: no more channels than kernel rows
    bands = None
    if args.channels > 16:
        # derived front end (streambench/mk_cslc_x.sh): give it an even split of the kernel rows. The SDK's own rule
        # leaves the first band with the remainder (60 channels on 755 rows: 47 rows, then 59 bands of 12), and a
        # transfer takes as long as its busiest band.
        hk = args.S if not (args.aux and args.aux_rows) else None
        hk = hk if hk is not None else int(pcfg.get("W", args.S))
        q, r_ = divmod(hk, args.channels)
        bands = ",".join(str(q + (1 if i < r_ else 0)) for i in range(args.channels))
        os.environ["CSLC_BANDS"] = bands
    stage_schedule(pcfg)
    sysd, pl, ts = make_plan(mcfg, pcfg)             # byte offsets: a plan that does not fit stops (no fallback)
    print(describe(pl))
    params = device_params(pl, ts)
    params["PROF"] = args.prof
    if args.prof_words == 1:                    # only when asked for: other builds keep their parameter list
        assert args.prof > 0 and not args.aux, "--prof-words 1: with --prof, the square kernel"
        params["PROFW"] = 1
    params["IO16"] = int(pcfg.get("io16", 0))
    params["COLBUF"] = args.colbuf
    aux = int(pcfg.get("aux", 0))
    W = int(pcfg.get("W", args.S))
    tr = bool(args.aux_rows)
    assert not tr or aux, "--aux-rows needs --aux g"
    assert not (aux and int(getattr(args, "pt16", 0) or 0)), "--pt16 1: the square kernel only (the auxiliary " \
        "kernels hold 32-bit index tables)"
    if aux:
        # the auxiliary-column kernel: joins through a FIFO and clearing sends are built in (no COMBINE / AUTOZERO)
        del params["G"]
        params["W"] = W
        params["GA"] = aux
        assert args.colbuf in (1, 2)
    else:
        params["COMBINE"] = args.combine
        params["AUTOZERO"] = args.autozero
        params["TRIM"] = args.trim
        params["RP16"] = args.rp16
        params["PT16"] = int(getattr(args, "pt16", 0) or 0)
        if params["PT16"]:
            from dld_plan import check_pt16
            check_pt16(pl)
        params["NB"] = int(pcfg.get("nb", 1))
        params["MAX_VNZ"] = int(getattr(pl, "MAX_VNZ", 1))
        params["NPC"] = int(getattr(args, "pca", 0) or 0)
        params["QROLE"] = int(getattr(args, "qrole", 0) or 0)
        params["MIRROR"] = int(bool(pcfg.get("mirror")))
        params["MVAL"] = int(bool(getattr(pl, "mval", False)))
        if params["MIRROR"]:
            params["QROLE"] = 1                      # DOWN's queues 5-7 exist only with the role-specific binding
    assert not getattr(args, "pca", 0) or (not aux and (pcfg.get("same_homes") or pcfg.get("mirror"))
                                           and int(pcfg.get("io16", 0)) == 0), \
        "--pca: the square kernel built with --fused --same-homes (f32 I/O): a sample's input and output on one PE"
    assert not getattr(args, "pca", 0) or int(args.pca) + 4 <= int(pl.CHUNK), "--pca NPC: NPC + 4 <= CHUNK"
    assert int(pcfg.get("nb", 1)) == 1 or not (aux or pcfg.get("io16") or pcfg.get("y_tail")), \
        "--batch: the square kernel, f32 I/O, one y region"
    assert not (aux and args.rp16), "--rp16 is in the square kernel only"
    assert not (args.x_cols and tr), "--x-cols with --aux-rows: logical PE columns are physical PE rows there, " \
                                     "and a region of few PE rows uses few I/O channels (slow)"
    assert not args.x_cols or args.x_homes == "balanced", "--x-cols needs --x-homes balanced"
    assert not getattr(args, "same_homes", False) or (
        getattr(args, "fused", False) and args.x_homes == "balanced" and args.y_homes == "balanced"
        and not args.x_cols and getattr(args, "schedule", None)), \
        "--same-homes: with --fused --x-homes balanced --y-homes balanced, no --x-cols, and the schedule of " \
        "fused_gate.py --same-homes"
    assert not (args.y_tail and aux), "--y-tail: the square kernel only (it exports the tail symbols)"
    # SDK 2.10.1 simulator, S = 12: with BOTH home tables balanced an RP16 build fails in its second solve (the
    # first is correct); with either one alone, or without RP16, it passes. The SDK 1.4.0 simulator passes the
    # combination (3 of 3), as it passes the other cases that end the 2.10.1 simulator with consecutive
    # solves (sim_queue_repro.sh), and the CS-3 passes it (c21_fusedvp48, 264 solves): that simulator.
    # So it is refused for simulator builds only (DLD_ALLOW_RP16_BAL=1 builds it there too; check such a build on the
    # CS-3: SDK 1.4.0 is retired).
    assert not (getattr(args, "io16", "none") in ("y24", "y21") and (getattr(args, "y_tail", False) or getattr(args, "aux", 0)
                                                                     or getattr(args, "aux_rows", 0))), \
        "--io16 y24 / y21: the square kernel, without --y-tail"
    assert not (args.rp16 and args.x_homes == "balanced" and args.y_homes == "balanced" and (args.sim or args.local)) \
        or os.environ.get("DLD_ALLOW_RP16_BAL") == "1", \
        "--rp16 with --x-homes balanced AND --y-homes balanced fails in the SDK 2.10.1 simulator (second solve; the " \
        "CS-3 and the SDK 1.4.0 simulator pass it): DLD_ALLOW_RP16_BAL=1 to build it for a simulator"
    al = [float(v) for v in str(args.align).split(",")]
    ax, ay = (al[0], al[1]) if len(al) == 2 else (0.0, al[0])
    params["ALIGN"] = int(round(16 * ay))
    params["ALIGNX"] = int(round(16 * ax))
    assert (params["ALIGN"] + params["ALIGNX"]) * max(W, args.S) < 2 ** 21, "aligned start: a few thousand cycles"
    if getattr(args, "fifo_pad", False):
        assert not aux and not params.get("MIRROR") and not params.get("NPC"), \
            "--fifo-pad: the square kernel's plain solve (the pad sits at the end of dld_solve only)"
        params["FIFOPAD"] = 1
    go = int(getattr(args, "go_start", 0) or 0)
    if go:                                           # only then: a build without the flag gets today's arguments
        assert not aux and not params.get("MIRROR") and int(params.get("NB", 1)) == 1 and not params.get("NPC"), \
            "--go-start: the square kernel, one solve per launch (no --mirror, --batch or --pca): queue 7 is free there"
        assert 0 < go < 65536, "--go-start: cycles, below 65536"
        params["GOSTART"] = go
    n_pes = W * args.S
    for nm, L in (("nz_slot", pl.MAX_NNZ), ("red_pos", pl.MAX_SLOTS), ("y_local", pl.MAX_Y), ("need", pl.MAX_CH),
                  ("x_local", pl.MAX_X * int(pcfg.get("nb", 1)))):
        if L * n_pes >= 2 ** 31:
            sys.exit(f"ERROR: H2D buffer {nm}: {L} x {n_pes} elements >= 2^31")
    if bytes_per_pe(pl, ts) > pcfg["mem_budget"]:
        print(f"WARNING: per-PE footprint {bytes_per_pe(pl, ts):,} B exceeds the {pcfg['mem_budget']:,} B budget",
              file=sys.stderr)
    if args.fabric_dims:
        fabric_dims = args.fabric_dims
    elif args.sim:
        fabric_dims = f"{args.S + 7},{W + 2}" if tr else f"{W + 7},{args.S + 2}"
    else:
        fabric_dims = WSE3_FABRIC_DIMS
    plist = ",".join(f"{k}:{v}" for k, v in params.items())
    cslc_args = (f"--arch=wse3 --fabric-dims={fabric_dims} --fabric-offsets=4,1 "
                 f"--params={plist} --memcpy --channels {args.channels} -o {args.name}")
    print(f"target={'LOCAL SIMULATOR' if args.local else 'SIMULATOR' if args.sim else 'REAL HARDWARE'}"
          f"  cslc args: {cslc_args}")
    layout_file = ("layout_auxt.csl" if tr else "layout_aux.csl") if aux else "layout.csl"
    if args.params_only:
        artifact_path = None
    elif args.local or args.local_hw:
        artifact_path = compile_local(_HERE, layout_file, cslc_args, ".")
    else:
        artifact_path = compile_csl(_HERE, layout_file, cslc_args, ".")
    with open("artifact_path.json", "w", encoding="utf-8") as f:
        json.dump(dict(artifact_path=artifact_path, name=args.name, kernel="dld", sim=args.sim, local=args.local,
                       local_hw=args.local_hw, cslc_args=cslc_args, fabric_dims=fabric_dims,
                       channels=args.channels, bands=bands, cslc=os.environ.get("CSLC", "cslc"),
                       S=args.S, chunk=pcfg["chunk"], G=pcfg["G"], ts=ts,
                       params=params, matrix=mcfg, plan=pcfg, K=pl.K, nnz=sysd["nnz"], rounds=pl.NR,
                       kind=sysd["kind"], aux_init=bool(aux), init=bool(aux) or bool(args.trim), aux_rows=tr), f,
                  indent=2)                      # init: the kernel exports dld_init and wants it once per matrix
    print(f"Done. artifact_path = {artifact_path}")


if __name__ == "__main__":
    main()
