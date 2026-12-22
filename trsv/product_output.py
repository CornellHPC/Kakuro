"""Deliver FP32 product rows to the caller and verify integrity independently of numerical validation."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_products(path, products, direction, **configuration):
    start = time.perf_counter()
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "products.npy"
        np.save(staged, products, allow_pickle=False)
        digest = file_digest(staged)
        os.replace(staged, path)
    print("PRODUCT_FILE", json.dumps(dict(direction=direction, shape=list(products.shape),
          sha256=digest, bytes=path.stat().st_size, write_and_hash_s=time.perf_counter()-start, **configuration)), flush=True)


@contextmanager
def product_writer(path, shape, direction, **configuration):
    """Publish a C-order FP32 NPY after all batches arrive in original input order."""
    path = Path(path)
    shape = tuple(shape)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("expected a nonempty two-dimensional product shape")
    dtype = np.dtype(np.float32)
    start = time.perf_counter()
    digest = hashlib.sha256()
    rows_written = 0
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "products.npy"
        with staged.open("wb") as stream:
            header = io.BytesIO()
            np.lib.format.write_array_header_1_0(header, dict(descr=dtype.str, fortran_order=False, shape=shape))
            prefix = header.getvalue()
            stream.write(prefix)
            digest.update(prefix)
            io_seconds = time.perf_counter() - start

            def write(first, rows):
                nonlocal rows_written, io_seconds
                mark = time.perf_counter()
                if (first != rows_written or rows.dtype != dtype or rows.ndim != 2
                        or rows.shape[1] != shape[1] or not 0 < len(rows) <= shape[0] - first):
                    raise ValueError("invalid output batch shape, type or position")
                block = memoryview(np.ascontiguousarray(rows)).cast("B")
                stream.write(block)
                digest.update(block)
                rows_written += len(rows)
                io_seconds += time.perf_counter() - mark

            yield write
            finish = time.perf_counter()
            if rows_written != shape[0]:
                raise ValueError(f"received {rows_written} of {shape[0]} product rows")
        os.replace(staged, path)
    print("PRODUCT_FILE", json.dumps(dict(direction=direction, shape=list(shape),
          sha256=digest.hexdigest(), bytes=path.stat().st_size,
          write_and_hash_s=io_seconds + (time.perf_counter() - finish), **configuration)), flush=True)


def download_products(launcher, response, remote_name, destination, direction, request_start,
                      session_start=None, session_ready=None):
    records = [json.loads(line.split(" ", 1)[1]) for line in response.splitlines()
               if line.startswith("PRODUCT_FILE ")]
    if len(records) != 1 or records[0]["direction"] != direction:
        raise ValueError("worker did not publish the requested product array")
    record = records[0]
    path = Path(destination).absolute()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / "products.npy"
        start = time.perf_counter()
        launcher.download_artifact(remote_name, str(partial))
        received = time.perf_counter()
        download_s = received - start
        if partial.stat().st_size != record["bytes"] or file_digest(partial) != record["sha256"]:
            raise ValueError("downloaded products differ from the worker output")
        array = np.load(partial, mmap_mode="r", allow_pickle=False)
        if array.dtype != np.float32 or array.ndim != 2 or list(array.shape) != record["shape"]:
            raise ValueError("unexpected product array type or dimensions")
        del array
        os.replace(partial, path)
    timings = {}
    if session_ready is not None and session_start is not None:
        timings = dict(session_open_s=session_ready-session_start,
                       session_start_to_download_s=received-session_start,
                       session_ready_to_download_s=received-session_ready)
    report = dict(direction=direction, bytes=record["bytes"], download_s=download_s,
                  request_start_to_download_s=received-request_start, launcher_to_file_s=time.perf_counter()-request_start,
                  path=str(path), sha256=record["sha256"], reference_checked=record.get("reference_checked", True), **timings)
    print("PRODUCT_DELIVERY", json.dumps(report), flush=True)
    return report
