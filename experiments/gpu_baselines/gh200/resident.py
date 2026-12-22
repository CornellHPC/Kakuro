"""GH200 device-resident query timing with the same three signed inputs as the host trials."""

import os
import statistics
import sys
from contextlib import ExitStack
from pathlib import Path

import cupy as cp
import numpy as np

from benchmark import (
    QUERIES,
    digest,
    emit,
    load_ops,
    product,
    require_equal,
    sha256,
    signed_inputs,
    stats,
)
from mikado_pca import MikadoQuery

graph, filename, expected_hash = sys.argv[1:]
meta = QUERIES[graph]
path = Path(filename)
require_equal(sha256(path), expected_hash, "artifact")
require_equal(cp.cuda.runtime.getDeviceCount(), 1, "device count")
name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
if "GH200" not in name:
    raise ValueError(name)
emit(
    "source",
    graph=graph,
    artifact_sha256=expected_hash,
    job=os.environ["SLURM_JOB_ID"],
    device=name,
)
with ExitStack() as stack:
    (op,) = load_ops([path], [0], stack, False, np.float32)
    require_equal((op.num_samples, op.num_mutations), (meta["samples"], meta["mutations"]), "shape")
    if op.has_missing_data:
        raise ValueError("missing data")
    for direction in ["up", "down"]:
        host = signed_inputs(meta, direction)
        x = cp.empty(host.shape[1], cp.float32)
        y = cp.empty(op.num_mutations if direction == "up" else op.num_samples, cp.float32)
        run = MikadoQuery(cp, op, direction, x, y, dtype=np.float32)
        refs = np.array([product(op, cp.asarray(v), direction).get() for v in host], dtype="<f8")
        require_equal(digest(refs), meta[direction]["expected_float64_sha256"], "oracle")
        stream = cp.cuda.get_current_stream()
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        times = []
        # Stage the next vector before starting the CUDA event timer. Validate after it stops.
        for rep in range(-3, 30):
            i = rep % 3
            x.set(host[i])
            stream.synchronize()
            begin.record(stream)
            run.run()
            end.record(stream)
            end.synchronize()
            secs = cp.cuda.get_elapsed_time(begin, end) / 1000.0
            if not np.array_equal(y.get(), refs[i]):
                raise ValueError("mismatched product")
            if rep >= 0:
                times.append(secs)
        emit(
            "resident_query_event",
            direction=direction,
            seconds=times,
            median_s=statistics.median(times),
            round_summary=stats([statistics.mean(times[i : i + 3]) for i in range(0, 30, 3)]),
            exact=True,
            inputs=digest(host),
            expected=digest(refs),
        )
