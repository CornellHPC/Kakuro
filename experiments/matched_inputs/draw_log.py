#!/usr/bin/env python3
"""draw_log.py: run an UNMODIFIED driver and log every random draw and every vector it packs for the device.

    $CS_PYTHON draw_log.py <log file> <tree>/trsv/dld/run_pca.py --name out <driver args...>

Written to check input_digests.py: on the simulator, the drivers' own inputs, as they make them, must
equal the vectors input_digests.py recomputes from a build and a run command. Nothing in the driver changes:
np.random.default_rng returns a Generator subclass that hashes each draw, and DevIO.pack_x / pack_xb /
pack_x_full, dld_plan.pack_x and dld_plan.build_buffers are wrapped to hash the float32 vector they pack.
Lines (tab separated):
    GEN   <id> <seed> <file:line that made it>
    DRAW  <id> <method> <shape> <dtype> <sha256 of the raw output>
    PACK  <where> <length> <sha256 of the float32 vector>
"""
import hashlib
import os
import runpy
import sys

import numpy as np

LOG = open(sys.argv[1], "w", buffering=1)
DRIVER = os.path.abspath(sys.argv[2])
sys.argv = [DRIVER] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(DRIVER))


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _site(depth=2):
    f = sys._getframe(depth)
    return f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}"


_orig_rng = np.random.default_rng
_count = [0]


class _G(np.random.Generator):
    def _log(self, meth, r):
        a = np.asarray(r)
        LOG.write(f"DRAW\t{self._gid}\t{meth}\t{a.shape}\t{a.dtype}\t{_sha(a)}\t{_site(3)}\n")
        return r

    def random(self, *a, **k):
        return self._log("random", super().random(*a, **k))

    def standard_normal(self, *a, **k):
        return self._log("standard_normal", super().standard_normal(*a, **k))

    def integers(self, *a, **k):
        return self._log("integers", super().integers(*a, **k))

    def uniform(self, *a, **k):
        return self._log("uniform", super().uniform(*a, **k))


def default_rng(seed=None):
    g0 = _orig_rng(seed)
    g = _G(g0.bit_generator)
    g._gid = _count[0]
    _count[0] += 1
    LOG.write(f"GEN\t{g._gid}\t{seed if not isinstance(seed, np.random.Generator) else 'gen'}\t{_site()}\n")
    return g


np.random.default_rng = default_rng

import dld_io    # noqa: E402  (the driver's own modules, from its tree)
import dld_plan  # noqa: E402


def _wrap_method(cls, name, fn_sha):
    orig = getattr(cls, name)

    def w(self, *a, **k):
        for where, v in fn_sha(self, *a, **k):
            LOG.write(f"PACK\t{where}\t{len(v)}\t{_sha(v)}\t{_site()}\n")
        return orig(self, *a, **k)
    setattr(cls, name, w)


_wrap_method(dld_io.DevIO, "pack_x", lambda self, vals, out, *a, **k: [("io.pack_x", np.asarray(vals, dtype=np.float32))])
_wrap_method(dld_io.DevIO, "pack_xb", lambda self, vals, out, *a, **k:
             [("io.pack_xb", np.asarray(v, dtype=np.float32)) for v in vals])
_wrap_method(dld_io.DevIO, "pack_x_full", lambda self, bt, out, *a, **k:
             [("io.pack_x_full", np.asarray(bt, dtype=np.float32)[np.asarray(self.x_rows, dtype=np.int64)])])


def _wrap_fn(mod, name, fn_sha):
    orig = getattr(mod, name)

    def w(*a, **k):
        for where, v in fn_sha(*a, **k):
            LOG.write(f"PACK\t{where}\t{len(v)}\t{_sha(v)}\t{_site()}\n")
        return orig(*a, **k)
    setattr(mod, name, w)


def _rows(pl, bt):
    bt = np.asarray(bt, dtype=np.float32)
    src = getattr(pl, "src_rows", None)
    return bt if src is None else bt[np.asarray(src, dtype=np.int64)]


_wrap_fn(dld_plan, "pack_x", lambda pl, bt, *a, **k: [("plan.pack_x", _rows(pl, bt))])
_wrap_fn(dld_plan, "build_buffers", lambda pl, bt, *a, **k: [] if bt is None else [("plan.build_buffers", _rows(pl, bt))])

try:
    runpy.run_path(DRIVER, run_name="__main__")
finally:
    LOG.write("END\n")
    LOG.close()
