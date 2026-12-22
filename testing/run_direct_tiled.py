"""Run complete Gv or Gᵀw products with the packed streaming kernel."""

import argparse
from contextlib import closing, nullcontext
from itertools import islice
import json
import resource
import shutil
import time
from pathlib import Path

import numpy as np

from archive_direct_bands import PACKED_BAND_FORMATS, ZSTD_FORMAT, load_transcoded_archive, read_across_tiles, read_bands
from pack_direct_tile import Geometry, open_source, packed_bands
from prepare_direct_tiles import check_scan_source
from stream_buffers import x_band_groups


UNIFORM_MODES = ("uniform", "uniform-native-prefetch")
DECODE_MODE = "trim-native-decode-prefetch"
NATIVE_MODES = (DECODE_MODE, "trim-native", "trim-native-prefetch", "uniform-native-prefetch")
ZSTD_MODE = "trim-zstd-prefetch"
CROSS_TILE_MODE = "trim-cross-tile-prefetch"
PREFETCH_MODES = (CROSS_TILE_MODE, DECODE_MODE, "trim-prefetch", "trim-native-prefetch", "uniform-native-prefetch", ZSTD_MODE)
MODES = ("uniform", "trim", "trim-prefetch", *NATIVE_MODES, ZSTD_MODE, CROSS_TILE_MODE)


def check_codec_inputs(modes, source_format, alternate):
    if CROSS_TILE_MODE in modes and source_format not in PACKED_BAND_FORMATS:
        raise ValueError("cross-tile prefetch requires a primary packed-band archive")
    if ZSTD_MODE in modes and alternate is None and source_format != ZSTD_FORMAT:
        raise ValueError("a Zstandard run requires a primary Zstandard archive or --zstd-source")
    if alternate is not None and ZSTD_MODE not in modes:
        raise ValueError("--zstd-source requires a Zstandard run")


def add_product_inputs(p):
    for name in ("source", "scan", "inputs"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expected", type=Path, help="independent FP64 output for benchmarking")
    p.add_argument("--apply", action="store_true", help="return each new input product once, without an FP64 reference")


def check_product_inputs(p, args):
    if args.apply:
        if args.expected or not args.output or args.rounds != 1 or len(args.mode) != 1 or len(args.rhs_batches or []) > 1:
            p.error("--apply requires --output, one mode and one pass; omit --expected and choose at most one batch size")
    elif args.expected is None:
        p.error("benchmark mode requires --expected; use --apply for new inputs")


def run(args):
    from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

    now = time.perf_counter
    start = now()
    params = json.loads((args.name / "out.json").read_text())["params"]
    g = Geometry(*(int(params[key]) for key in
                   ("W", "H", "rows_per_PE", "cols_per_PE", "row_bits", "max_words", "max_nnz")))
    W, H, R, C = g.width, g.height, g.r, g.c
    m, n = int(params["num_rows"]), int(params["num_cols"])
    transpose = args.direction == "gtw"
    rows_per_tile, cols_per_tile = (n, m) if transpose else (m, n)
    inputs = np.atleast_2d(np.load(args.inputs, allow_pickle=False, mmap_mode="r"))
    expected = np.atleast_2d(np.load(args.expected, allow_pickle=False, mmap_mode="r")) if args.expected else None
    if args.input_sha256 is not None:
        from prepare_direct_tiles import sha256
        if sha256(args.inputs) != args.input_sha256:
            raise ValueError("staged input vectors differ from the usernode file")
    ingress = x_band_groups(W, H, int(params["x_bands"]))
    x = np.zeros(W * C, np.float32)
    y = np.empty(H * R, np.float32)
    landed = np.empty(W * H, np.uint32)
    copy = dict(order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT,
                streaming=False, nonblock=False)
    stream = dict(order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT,
                  streaming=True)
    x_id, y_id = (int(params[key]) for key in ("MEMCPYH2D_DATA_1_ID", "MEMCPYD2H_DATA_1_ID"))

    metadata = json.loads(args.source.read_text()) if args.source.suffix == ".json" else {}
    check_codec_inputs(args.mode, metadata.get("format"), args.zstd_source)
    archived = metadata if metadata.get("format") in PACKED_BAND_FORMATS else None
    if archived is not None and (archived["geometry"] != vars(g) or archived["direction"] != args.direction):
        raise ValueError("packed archive does not match the build")
    zstd_archive = None
    if args.zstd_source is not None:
        if archived is None:
            raise ValueError("a codec comparison requires a prepacked zlib archive")
        zstd_archive = load_transcoded_archive(args.source, archived, args.zstd_source)
    native_encoder = None
    if any(mode in NATIVE_MODES for mode in args.mode):
        if archived or args.native_library is None:
            raise ValueError("native modes require staged CSR and --native-library")
        from native_word_encoder import NativeEncoder
        native_encoder = NativeEncoder(args.native_library)
    decoded_source = None
    if DECODE_MODE in args.mode:
        from stage_binary_csr import StagedBinaryCSR
        decoded_source = StagedBinaryCSR(args.source, native_encoder.column_decoder(), manifest=metadata)
    with (nullcontext() if archived else open_source(args.source, manifest=metadata)) as source:
        del metadata
        if (any(mode in PREFETCH_MODES for mode in args.mode)
                and archived is None and not hasattr(source, "blocks_window")):
            raise ValueError("prefetch modes require staged CSR or a packed-band archive")
        rows, cols = archived["source_shape"] if archived else source.shape
        full_nnz = archived["stored_nnz"] if archived else source.nnz
        coverage = getattr(source, "coverage", (0, rows))
        if coverage != (0, rows):
            raise ValueError("staged source does not cover the complete input")
        report = json.loads(args.scan.read_text())
        source_crc = archived.get("source_member_crc32") if archived else source.source_member_crc32
        matched_crc = check_scan_source(source_crc, report, allow_unrecorded=True)
        if (not report["complete"] or report["observed_nnz"] != full_nnz
                or report["source_shape"] != [rows, cols]
                or report["tile_shape"] != [rows_per_tile, cols_per_tile]
                or report["grid_WH"] != [W, H]):
            raise ValueError("sizing scan disagrees with the source or compiled geometry")
        if archived:
            tile_rows = (rows + rows_per_tile - 1) // rows_per_tile
            tile_cols = (cols + cols_per_tile - 1) // cols_per_tile
            if len(archived["tiles"]) != tile_rows or any(len(row) != tile_cols for row in archived["tiles"]):
                raise ValueError("packed archive tile grid disagrees with the source")
        expected_nnz = report[args.direction]["tile_nnz"]
        nx, ny = (rows, cols) if transpose else (cols, rows)
        if inputs.ndim != 2 or not len(inputs) or inputs.shape[1] != nx:
            raise ValueError("input dimensions disagree with the source")
        if args.rhs_batches and max(args.rhs_batches) > len(inputs):
            raise ValueError("requested batch exceeds the number of independent input vectors")
        if args.apply and (inputs.dtype not in (np.float32, np.int8) or not np.isfinite(inputs).all()):
            raise ValueError("application inputs must be finite FP32 or int8 vectors")
        if expected is not None and (expected.shape != (len(inputs), ny) or expected.dtype != np.float64):
            raise ValueError("expected independently computed FP64 reference output")
        print("DIRECT_WORKER", json.dumps(dict(scratch_free_bytes=shutil.disk_usage(".").free,
              source_kind="prepacked" if archived else "csr",
              source_format=archived["format"] if archived else "csr",
              alternate_format=zstd_archive["format"] if zstd_archive else None, rows=rows, cols=cols,
              nnz=full_nnz, geometry=vars(g), x_bands=len(ingress), scan_source_crc32=matched_crc,
              mode_prefetch_depth=args.prefetch)), flush=True)
        if args.output:
            import sys
            sys.path.append(str(Path(__file__).resolve().parents[1] / "trsv"))
            from product_output import product_writer, save_products
        saved_products = np.empty((len(inputs), ny), np.float32) if args.output and not args.apply else None
        saved_rows = set()
        runtime = SdkRuntime(str(args.name), cmaddr=args.cmaddr, suppress_simfab_trace=True)
        runtime.load()
        runtime.run()
        runtime_started = now()
        a_id = runtime.get_id("a_words")
        armed = False

        def run_group(mode, rep, cases, batch_size, write=None):
            nonlocal armed
            prefetch = args.prefetch if mode in PREFETCH_MODES else 0
            uniform = mode in UNIFORM_MODES
            archive_path, archive = ((args.zstd_source, zstd_archive) if mode == ZSTD_MODE and zstd_archive is not None
                                     else (args.source, archived))
            before = now()
            outputs = np.zeros((len(cases), ny), np.float32)
            n_entries = 0
            pack_s = upload_s = barrier_s = vector_s = assembly_s = arm_s = 0.0
            a_bytes = landing_bytes = x_bytes = y_bytes = useful_x_bytes = useful_y_bytes = 0
            # Only host decoding crosses tile boundaries. The wafer changes tiles after
            # every pending vector result for the current rectangle has returned.
            reader = (closing(read_across_tiles(archive_path, archive, prefetch))
                      if mode == CROSS_TILE_MODE else nullcontext())
            with reader as prefetched_bands:
                for ir, r0 in enumerate(range(0, rows, rows_per_tile)):
                    r1 = min(r0 + rows_per_tile, rows)
                    for ic, c0 in enumerate(range(0, cols, cols_per_tile)):
                        c1 = min(c0 + cols_per_tile, cols)
                        read = now()
                        count = np.zeros((W, H), np.uint32)
                        covered = np.zeros((W, H), dtype=bool)
                        tile_entries = 0
                        if prefetched_bands is not None:
                            bands = islice(prefetched_bands, len(archive["tiles"][ir][ic]))
                        elif archived:
                            bands = read_bands(archive_path, archive, ir, ic, g.words + 1 if uniform else None, prefetch)
                        else:
                            bands = packed_bands(decoded_source if mode == DECODE_MODE else source, r0, r1, c0, c1,
                                                 args.direction, g, args.band_mib * 2**20, prefetch=prefetch,
                                                 encoder=native_encoder if mode in NATIVE_MODES else None)
                        for rx, ry, w, h, plane, nnz in bands:
                            if (plane.shape[1:] != (w, h)
                                    or not 1 <= len(plane) <= g.words + 1
                                    or not (0 <= rx < rx+w <= W and 0 <= ry < ry+h <= H)):
                                raise ValueError("packed band dimensions disagree with compile")
                            region = (slice(rx, rx+w), slice(ry, ry+h))
                            if covered[region].any():
                                raise ValueError("packed bands overlap")
                            covered[region] = True
                            count[region] = plane[0]
                            used_words = 1 + (int(plane[0].max()) + 1) // 2
                            if used_words > len(plane):
                                raise ValueError("packed archive omits device entries")
                            if not uniform:
                                plane = plane[:used_words]
                            issued = now()
                            runtime.memcpy_h2d(a_id, plane.ravel(), rx, ry, w, h, len(plane), **copy)
                            arrived = now()
                            pack_s += issued - read
                            upload_s += arrived - issued
                            a_bytes += plane.nbytes
                            tile_entries += nnz
                            read = arrived
                        if not covered.all() or tile_entries != expected_nnz[ir][ic]:
                            raise RuntimeError(f"tile ({ir}, {ic}) nnz differs from sizing scan")
                        n_entries += tile_entries
                        mark = now()
                        runtime.memcpy_d2h(landed, a_id, 0, 0, W, H, 1, **copy)
                        if not np.array_equal(landed, count.ravel()):
                            raise RuntimeError(f"tile ({ir}, {ic}) did not land")
                        barrier_s += now() - mark
                        landing_bytes += landed.nbytes
                        if not armed:
                            mark = now()
                            runtime.launch("arm", nonblock=False)
                            armed = True
                            arm_s += now() - mark
                        for case, output in zip(cases, outputs):
                            mark = now()
                            v = inputs[case, r0:r1] if transpose else inputs[case, c0:c1]
                            x[:len(v)] = v
                            x[len(v):] = 0
                            for lo, hi, row in ingress:
                                runtime.memcpy_h2d(x_id, x[lo*C:hi*C], lo, row, hi-lo, 1, C,
                                                   nonblock=True, **stream)
                            runtime.memcpy_d2h(y, y_id, W-1, 0, 1, H, R,
                                               nonblock=False, **stream)
                            vector_s += now() - mark
                            x_bytes += x.nbytes
                            y_bytes += y.nbytes
                            useful_x_bytes += len(v) * x.itemsize
                            mark = now()
                            dest = slice(c0, c1) if transpose else slice(r0, r1)
                            useful_y_bytes += (dest.stop - dest.start) * y.itemsize
                            output[dest] += y[:dest.stop-dest.start]
                            assembly_s += now() - mark
                    print(f"DIRECT_PROGRESS rep={rep} mode={mode} haplotypes={r1}/{rows}", flush=True)
            elapsed = now() - before
            if n_entries != full_nnz:
                raise RuntimeError("product did not cover the complete input")
            max_abs = 0.0
            deliver = (saved_products is not None and mode == args.mode[-1]
                       and (not args.rhs_batches or batch_size == args.rhs_batches[-1]))
            for case, output in zip(cases, outputs):
                if expected is None:
                    if not np.isfinite(output).all():
                        raise FloatingPointError(f"non-finite product for input {case}")
                else:
                    err = np.abs(output.astype(np.float64) - expected[case])
                    if not np.isfinite(err).all() or np.any(err > args.atol + args.rtol * np.abs(expected[case])):
                        idx = int(np.argmax(err))
                        raise RuntimeError(f"{mode} rep {rep} output {idx}: "
                                           f"got {output[idx]}, want {expected[case, idx]}")
                    max_abs = max(max_abs, float(err.max()))
                if deliver and case not in saved_rows:
                    saved_products[case] = output
                    saved_rows.add(case)
            record = dict(direction=args.direction, mode=mode,
                  rep=rep, nnz=n_entries, a_bytes=a_bytes, seconds=elapsed,
                  prefetch=prefetch,
                  landing_bytes=landing_bytes, x_bytes=x_bytes, y_bytes=y_bytes,
                  useful_x_bytes=useful_x_bytes, useful_y_bytes=useful_y_bytes,
                  pack_or_read_s=pack_s, prepacked=bool(archived), archive_format=archive["format"] if archive else None,
                  matrix_h2d_s=upload_s,
                  landing_s=barrier_s, arm_s=arm_s,
                  vectors_and_compute_s=vector_s, assembly_s=assembly_s,
                  worker_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  max_abs=max_abs)
            if args.apply:
                write(cases[0], outputs)
                del record["max_abs"]
                record.update(vectors=list(cases), requested_batch=batch_size, reference_checked=False)
                print("DIRECT_APPLY", json.dumps(record), flush=True)
            elif args.rhs_batches is None:
                record["vector"] = cases[0]
                print("DIRECT_PRODUCT", json.dumps(record), flush=True)
            else:
                record.update(vectors=list(cases), requested_batch=batch_size,
                              tiles_loaded=sum(map(len, expected_nnz)))
                print("DIRECT_RHS_GROUP", json.dumps(record), flush=True)
            return record

        try:
            if args.apply:
                size = args.rhs_batches[0] if args.rhs_batches else 1
                with product_writer(args.output, (len(inputs), ny), args.direction, mode=args.mode[0],
                                    rhs_batch=size, reference_checked=False) as write:
                    for first in range(0, len(inputs), size):
                        cases = range(first, min(first + size, len(inputs)))
                        run_group(args.mode[0], 0, cases, size, write)
            elif args.rhs_batches is None:
                timings = {mode: [] for mode in args.mode}
                for rep in range(args.rounds * len(inputs)):
                    modes = args.mode if rep % 2 == 0 else reversed(args.mode)
                    for mode in modes:
                        record = run_group(mode, rep, [rep % len(inputs)], 1)
                        timings[mode].append(record["seconds"])
                for mode, products in timings.items():
                    print("RESULT_DIRECT_FULL", json.dumps(dict(direction=args.direction, mode=mode,
                          rows=rows, cols=cols, nnz=full_nnz, samples=len(products),
                          median_s=float(np.median(products)), p95_s=float(np.percentile(products, 95)),
                          worker_load_s=runtime_started-start, verified=True)), flush=True)
            else:
                configs = [(mode, size) for mode in args.mode for size in args.rhs_batches]
                elapsed_by_config = {config: [] for config in configs}
                for rep in range(args.rounds):
                    for mode, size in (configs if rep % 2 == 0 else reversed(configs)):
                        groups = []
                        for first in range(0, len(inputs), size):
                            cases = range(first, min(first + size, len(inputs)))
                            groups.append(run_group(mode, rep, cases, size))
                        seconds = sum(group["seconds"] for group in groups)
                        elapsed_by_config[mode, size].append(seconds)
                        print("DIRECT_RHS_PASS", json.dumps(dict(direction=args.direction, mode=mode,
                              rep=rep, requested_batch=size, products=len(inputs), groups=len(groups),
                              seconds=seconds, amortized_s=seconds / len(inputs),
                              **{key: sum(group[key] for group in groups)
                                 for key in ("a_bytes", "landing_bytes", "tiles_loaded", "x_bytes", "y_bytes",
                                             "pack_or_read_s", "matrix_h2d_s", "landing_s", "arm_s",
                                             "vectors_and_compute_s", "assembly_s")})), flush=True)
                for (mode, size), seconds in elapsed_by_config.items():
                    median = float(np.median(seconds))
                    print("RESULT_DIRECT_RHS", json.dumps(dict(direction=args.direction, mode=mode,
                          requested_batch=size, products_per_pass=len(inputs), samples=len(seconds),
                          median_pass_s=median, median_amortized_s=median / len(inputs),
                          p95_pass_s=float(np.percentile(seconds, 95)),
                          worker_load_s=runtime_started-start, verified=True)), flush=True)
            if saved_products is not None:
                if len(saved_rows) != len(inputs):
                    raise RuntimeError("missing a product row")
                save_products(args.output, saved_products, args.direction, mode=args.mode[-1],
                              rhs_batch=args.rhs_batches[-1] if args.rhs_batches else 1, reference_checked=expected is not None)
        finally:
            runtime.stop()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", type=Path, default=Path("out"))
    p.add_argument("--cmaddr")
    p.add_argument("--output", type=Path, help="save FP32 product rows in input order as NPY")
    p.add_argument("--direction", choices=("gv", "gtw"), required=True)
    add_product_inputs(p)
    p.add_argument("--input-sha256", help="usernode fingerprint of staged application inputs")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--band-mib", type=int, default=256)
    p.add_argument("--prefetch", type=int, choices=range(1, 5), default=4,
                   help="read-ahead or packing depth in prefetch modes")
    p.add_argument("--atol", type=float, default=0)
    p.add_argument("--rtol", type=float, default=0)
    p.add_argument("--native-library", type=Path, help="compiled native_pack C library for native modes")
    p.add_argument("--zstd-source", type=Path, help="losslessly transcoded copy for the codec comparison")
    p.add_argument("--mode", nargs="+", choices=MODES, default=["trim"])
    p.add_argument("--rhs-batches", nargs="+", type=int, metavar="N",
                   help="compare independent inputs per tile upload, e.g. 1 3; report whole-pass throughput")
    args = p.parse_args()
    check_product_inputs(p, args)
    if args.rhs_batches and (min(args.rhs_batches) < 1 or len(set(args.rhs_batches)) != len(args.rhs_batches)):
        p.error("batch sizes must be distinct positive integers")
    if args.output and args.output.resolve() in {path.resolve() for path in (args.inputs, args.expected, args.source, args.scan, args.zstd_source, args.native_library) if path}:
        p.error("output would overwrite an input")
    if len(set(args.mode)) != len(args.mode):
        p.error("benchmark modes must be unique")
    if min(args.rounds, args.band_mib) < 1 or not all(np.isfinite(t) and t >= 0 for t in (args.atol, args.rtol)):
        p.error("invalid rounds, buffer size or tolerance")
    return args


if __name__ == "__main__":
    run(arguments())
