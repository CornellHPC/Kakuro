"""Measure retained table memory on Linux after PCA packs a real binary graph prefix.

Run each mode in a fresh process with identical arguments. The fingerprint reads
all upload buffers. The graph stays live on both sides, and neither case creates
a validation operator or an SDK session. RSS includes the resident Python heap.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from compare_plan_order import fingerprint, load_prefix
from dld_plan import build_buffers, plan_dld


def memory_kib():
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM"}:
            values[key] = int(value.split()[0])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("mode", choices=("original", "release"))
    parser.add_argument("--chromosome", type=int, required=True)
    parser.add_argument("--max-edges", type=int, default=4_000_000)
    parser.add_argument("--max-rows", type=int, default=1_800_000)
    args = parser.parse_args()
    graph, classes, rounds, cfg, outputs = load_prefix(args.build, args.max_edges, args.max_rows)
    plan = plan_dld(graph, classes, rounds, cfg["S"], cfg["chunk"], G=cfg["G"],
                    valued=False, y_rows=outputs, b_sources=True, x_homes="balanced",
                    y_homes="balanced", y_order="natural", x_cols="auto", packnz=True,
                    mirror=True)
    unique = {id(a): a.nbytes for table in (plan.nz_slot_tab, plan.nz_pos_tab) for a in table}
    before = memory_kib()
    start = time.perf_counter()
    if args.mode == "original":
        buffers = build_buffers(plan, np.zeros(plan.K, dtype=np.float32))
    else:
        buffers = build_buffers(plan, None, consume=True)
        buffers["x_local"] = (np.zeros(plan.MAX_X * plan.n_pes, dtype=np.float32), plan.MAX_X)
    pack_s = time.perf_counter() - start
    digest = hashlib.sha256()
    fingerprint(buffers, digest)
    packed_bytes = sum(array.nbytes for array, _ in buffers.values())
    if args.mode == "release":
        del buffers
    gc.collect()
    print(json.dumps(dict(chromosome=args.chromosome, rows=plan.K, edges=int(graph.nnz),
                          mode=args.mode, pack_s=pack_s, sha256=digest.hexdigest(),
                          table_bytes=sum(unique.values()), packed_bytes=packed_bytes,
                          before_pack=before, after_consumer=memory_kib())), flush=True)


if __name__ == "__main__":
    main()
