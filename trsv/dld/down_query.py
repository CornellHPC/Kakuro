"""Standalone genotype queries on a full-precision, resident GRG solve.

Build an archive in a personal directory. Directions name the sweep on the graph:
  python down_query.py --direction down --map red_map.npz --vectors v.npy --expected Gv.npy --out down.npz
  python launch_dld.py --down-queries down.npz --solves 12
  python down_query.py --direction up --map red_map.npz --vectors w.npy --expected Gtw.npy --out up.npz
  python launch_dld.py --up-queries up.npz --solves 12

For a new input omit --expected during preparation and run the launcher with
--query-apply --query-output products.npy. It computes each vector exactly once.

Input vectors are FP32 or int8, reference products are FP64 in original data order.
For a matched DOWN packing comparison, build io_native.so and use --query-pack paired.
Each input runs both packers on the same resident graph, with their order reversed on
alternating repetitions. Use --query-pack paired-compact to compare the two native index widths.
--query-transfer paired compares blocking copies with one queued SDK sequence per input.
--solves counts measured queries per configuration.
"""
import argparse
import ctypes
import hashlib
import json
import time

import numpy as np

import dld_io


def validate_vectors(v, ref, mut, hap, down):
    nin, nout = (len(mut), len(hap)) if down else (len(hap), len(mut))
    if v.ndim != 2 or v.dtype != np.float32 or v.shape[1] != nin or not min(len(v), nin, nout):
        raise ValueError("invalid input vector dimensions or dtype (FP32)")
    if not np.isfinite(v).all():
        raise ValueError("non-finite query input")
    if ref is not None:
        if ref.shape != (len(v), nout) or ref.dtype != np.float64:
            raise ValueError("invalid reference dimensions or dtype (FP64)")
        if not np.isfinite(ref).all():
            raise ValueError("non-finite query reference")


def prepare(mapping, vectors, expected, output, direction="down"):
    v = np.atleast_2d(np.load(vectors, mmap_mode="r", allow_pickle=False))
    ref = np.atleast_2d(np.load(expected, mmap_mode="r", allow_pickle=False)) if expected else None
    if v.dtype == np.int8:
        v = v.astype(np.float32)
    with np.load(mapping, allow_pickle=False) as z:
        mut, hap = z["mut_node_new"], z["sample_new_ids"]
    validate_vectors(v, ref, mut, hap, direction == "down")
    with open(output, "xb") as f:
        arrays = dict(vectors=v, mut_node_new=mut, sample_new_ids=hap, direction=direction)
        if ref is not None:
            arrays["expected"] = ref
        np.savez(f, **arrays)


def query_layout(plan, io, mut, hap, down):
    """Compose the biological selectors with DevIO's actual transfer maps (order, cropping, tails, aux)."""
    if (mut.dtype.kind != "i" or hap.dtype.kind not in "iu" or mut.ndim != 1 or hap.ndim != 1
            or np.any((mut < -1) | (mut >= plan.K)) or np.any((hap < 0) | (hap >= plan.K))
            or len(np.unique(hap)) != len(hap)):
        raise ValueError("invalid reduced-graph mutation or haplotype selectors")
    # Reserve the final lookup entry for the unmapped ID -1. In UP, NumPy
    # indexes the last element directly. Reflecting -1 in DOWN gives plan.K.
    rows = np.full(plan.K + 1, -1, dtype=np.int64)
    rows[io.x_rows] = io.x_dst
    if down:
        rows[-1] = io.x_words
        x = rows[np.subtract(plan.K - 1, mut, dtype=np.int64)]
    else:
        x = rows[hap]
    if np.any(x < 0):
        raise ValueError("input selector has no input home in this plan")

    rows.fill(-1)
    rows[io.y_rows] = io.y_src
    if down:
        y = rows[plan.K - 1 - hap.astype(np.int64, copy=False)]
    else:
        rows[-1] = io.y_words
        y = rows[mut]
    if np.any(y < 0):
        raise ValueError("output selector has no returned slot in this plan")
    return x, y


class GroupedPack:
    """Pre-group mutations once by physical input slot. Each thread owns disjoint contiguous output slots."""
    def __init__(self, slots, words, compact=False, use_buckets=True):
        slots = np.asarray(slots)
        if (slots.ndim != 1 or slots.dtype.kind != "i" or words < 0 or
                (slots.size and (slots.min() < 0 or slots.max() > words))):
            raise ValueError("invalid mutation slots (the final slot is reserved for unmapped mutations)")
        fits = max(len(slots), words) <= np.iinfo(np.int32).max
        if compact and not fits:
            raise ValueError("compact query layout exceeds the signed 32-bit index range")
        symbol = "io_sum_groups_i32_f32" if compact else "io_sum_groups_f32"
        self.sum_groups = getattr(dld_io._LIB, symbol, None)
        if self.sum_groups is None:
            raise ValueError("grouped query packing requires build_io_native.sh and io_native.so on the worker")
        p = ctypes.c_void_p
        self.sum_groups.argtypes = [p, p, ctypes.c_int64, p, p]
        self.sum_groups.restype = None
        self.offsets = np.zeros(words + 1, dtype=np.int32 if compact else np.int64)
        np.cumsum(np.bincount(slots, minlength=words + 1)[:words], out=self.offsets[1:])
        bucket = getattr(dld_io._LIB, "io_stable_buckets", None)
        if fits and use_buckets and bucket is not None:
            # Each successive mutation takes its slot's next free index. The last
            # bucket holds discarded mutations, beyond offsets[words].
            bucket.argtypes = [p, ctypes.c_int32, p, p]
            bucket.restype = None
            keys = np.ascontiguousarray(slots, dtype=np.int32)
            cursors = self.offsets.astype(np.int32, copy=True)
            indices = np.empty(len(slots), dtype=np.int32)
            bucket(keys.ctypes.data, len(keys), cursors.ctypes.data, indices.ctypes.data)
        else:
            indices = np.argsort(slots, kind="stable")
        self.indices = np.ascontiguousarray(indices, dtype=self.offsets.dtype)

    def pack(self, values, dest):
        if (values.shape != self.indices.shape or dest.shape != (len(self.offsets)-1,)
                or values.dtype != np.float32 or dest.dtype != np.float32 or not dest.flags.writeable
                or not values.flags.c_contiguous or not dest.flags.c_contiguous):
            raise ValueError("expected contiguous FP32 mutation weights and a writable FP32 device input buffer")
        self.sum_groups(dest.ctypes.data, self.offsets.ctypes.data, len(dest), values.ctypes.data,
                        self.indices.ctypes.data)


def run_queries(path, plan, io, repeats, rt, atol, rtol, barrier, worker_start, down, packing, output=None, apply_only=False, transfer="blocking"):
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder
    start = time.perf_counter()
    direction = "down" if down else "up"
    with np.load(path, allow_pickle=False) as z:
        if str(z["direction"] if "direction" in z else "down") != direction:
            raise ValueError("archive direction does not match the requested query")
        v = np.ascontiguousarray(z["vectors"])
        if not apply_only and "expected" not in z:
            raise ValueError("benchmark mode requires an FP64 reference; use --query-apply for new inputs")
        ref = None if apply_only else z["expected"]
        mut, hap = z["mut_node_new"], z["sample_new_ids"]
    validate_vectors(v, ref, mut, hap, down)
    if not np.all(np.isfinite([atol, rtol])) or min(atol, rtol) < 0 or (not apply_only and repeats < len(v)):
        raise ValueError("require finite nonnegative tolerances and at least one measured solve per input vector")
    if apply_only and (not output or repeats or transfer == "paired" or packing in ("paired", "paired-compact")):
        raise ValueError("--query-apply requires --query-output and one configuration; it processes each input once")
    if not down and packing != "bincount":
        raise ValueError("only DOWN combines several mutation weights at one graph node")
    slots, gather = query_layout(plan, io, mut, hap, down)
    mutations, haplotypes = len(mut), len(hap)
    unmapped = int(np.count_nonzero(mut == -1))
    selector_bytes = mut.nbytes + hap.nbytes
    del mut, hap
    xbuf = io.new_x()
    raw = np.zeros(io.y_words + 1, dtype=np.float32)
    got = np.empty(len(gather), dtype=np.float32)
    pairs = {"paired": ("bincount", "grouped"), "paired-compact": ("grouped", "compact")}
    packers = pairs.get(packing, (packing,))
    transfers = ("blocking", "queued") if transfer == "paired" else (transfer,)
    configurations = [(p, t) for p in packers for t in transfers]
    grouped = {}
    setup_times = {}
    for mode in packers:
        if mode in ("grouped", "compact"):
            grouped_start = time.perf_counter()
            grouped[mode] = GroupedPack(slots, io.x_words, compact=mode == "compact")
            setup_times[mode] = time.perf_counter() - grouped_start
    released_slots = 0
    if down and "bincount" not in packers:
        released_slots = slots.nbytes
        del slots  # Grouped packers own all indices needed by each subsequent query.
    x_id, y_id = rt.get_id(io.x_sym), rt.get_id(io.y_sym)
    mkw = dict(streaming=False, order=getattr(MemcpyOrder, io.memcpy_order), data_type=MemcpyDataType.MEMCPY_32BIT)
    prepared = time.perf_counter() - start
    print("QUERY_LAYOUT", json.dumps(dict(
        direction=direction, packing=packing, transfer=transfer, mutations=mutations, unmapped=unmapped,
        graph_input_nodes=len(io.x_rows), haplotypes=haplotypes, memcpy_order=io.memcpy_order,
        released_selector_bytes=selector_bytes, released_slot_bytes=released_slots,
        x_words=io.x_words, y_words=io.y_words, prepare_once_s=prepared,
        common_prepare_s=prepared-sum(setup_times.values()), grouped_prepare_s=setup_times.get("grouped", 0.0),
        compact_prepare_s=setup_times.get("compact", 0.0),
        vectors_sha256=hashlib.sha256(v).hexdigest(),
        expected_sha256=hashlib.sha256(np.ascontiguousarray(ref)).hexdigest() if ref is not None else None,
    )), flush=True)
    total_field = "mutation_to_haplotype_ms" if down else "haplotype_to_mutation_ms"

    def measure(mode, sequence, rhs):
        t0 = time.perf_counter()
        if mode in grouped:
            grouped[mode].pack(v[rhs], xbuf)
            send = xbuf
        elif down:
            send = np.bincount(slots, weights=v[rhs], minlength=io.x_words + 1)[:io.x_words].astype(np.float32)
        else:
            send = dld_io.par_scatter(xbuf, slots, v[rhs])
        t1 = time.perf_counter()
        queued = sequence == "queued"
        upload = rt.memcpy_h2d(x_id, send, *io.xr, io.xL, nonblock=queued, **mkw)
        barrier_s = barrier()  # Optional per-input landing check, inside the I/O interval.
        t2 = time.perf_counter()
        solve = rt.launch("dld_solve", nonblock=queued)
        t3 = time.perf_counter()
        reads = io.d2h_y(rt, raw[:io.y_words], y_id, mkw, nonblock=queued)
        issued = time.perf_counter()
        if queued:
            for handle in [upload, solve, *reads]:
                rt.task_wait(handle)
        t4 = time.perf_counter() if queued else issued
        dld_io.par_gather(raw, gather, got)
        t5 = time.perf_counter()
        row = dict(scatter_ms=(t1-t0)*1e3, gather_ms=(t5-t4)*1e3, resident_io_ms=(t4-t1)*1e3)
        if queued:
            row.update(queue_issue_ms=(issued-t1)*1e3, queue_wait_ms=(t4-issued)*1e3)
        else:
            row.update(x_call_ms=(t2-t1)*1e3, launch_ms=(t3-t2)*1e3, y_wait_ms=(t4-t3)*1e3)
        if barrier_s:
            row["upload_barrier_ms"] = barrier_s*1e3
        row[total_field] = (t5-t0)*1e3
        return row, t5

    if apply_only:
        from product_output import product_writer
        with product_writer(output, (len(v), len(gather)), direction, packing=packing, transfer=transfer, reference_checked=False) as write:
            for rhs in range(len(v)):
                row, finished = measure(packing, transfer, rhs)
                if not np.isfinite(got).all():
                    raise FloatingPointError(f"non-finite product for input {rhs}")
                write(rhs, got[None, :])
                print("QUERY_APPLY", json.dumps(dict(vector=rhs, direction=direction, packing=packing, transfer=transfer,
                      worker_to_result_s=finished-worker_start, **row)), flush=True)
        return

    saved_products = np.empty(ref.shape, np.float32) if output else None
    timings = {config: [] for config in configurations}
    for rep in range(repeats + 1):
        rhs = rep % len(v)
        order = configurations[::-1] if rep > 0 and rep % 2 == 0 else configurations
        for pos, (mode, sequence) in enumerate(order):
            row, finished = measure(mode, sequence, rhs)
            err = np.abs(got.astype(np.float64) - ref[rhs])
            if np.any(~np.isfinite(err)) or np.any(err > atol + rtol * np.abs(ref[rhs])):
                worst = np.argmax(err)
                raise ValueError(f"{mode} rep {rep} RHS {rhs}: output {worst} got {got[worst]} expected {ref[rhs,worst]}")
            print("QUERY_REP", json.dumps(dict(rep=rep, vector=rhs, packing=mode, transfer=sequence, position=pos,
                                                max_abs=float(err.max()), **row)), flush=True)
            if saved_products is not None and 1 <= rep <= len(v) and (mode, sequence) == configurations[-1]:
                saved_products[rhs] = got
            if rep:
                timings[mode, sequence].append(row)
            elif pos == 0:
                print(f"QUERY_FIRST,worker_prepare_to_first_s={finished-worker_start:.6f},packing={mode},transfer={sequence}", flush=True)
    if saved_products is not None:
        from product_output import save_products
        save_products(output, saved_products, direction, packing=packers[-1], transfer=transfers[-1], reference_checked=True)
    for (mode, sequence), rows in timings.items():
        print(f"RESULT_{direction.upper()}_QUERY," + ",".join(
            f"{key}_{stat}={np.percentile([r[key] for r in rows], q):.6f}"
            for key in ("resident_io_ms", total_field, "scatter_ms") for stat, q in (("median", 50), ("p95", 95))
        ) + f",packing={mode},transfer={sequence},solves={repeats},atol={atol},rtol={rtol},status=PASS", flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("map", "vectors", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--expected", help="independent FP64 products for benchmarking; omit for --query-apply")
    parser.add_argument("--direction", choices=["down", "up"], default="down")
    args = parser.parse_args()
    prepare(args.map, args.vectors, args.expected, args.out, args.direction)
