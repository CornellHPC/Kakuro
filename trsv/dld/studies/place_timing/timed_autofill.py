#!/usr/bin/env python3
"""timed_autofill.py — run dld_autofill.py unchanged and time every step it takes (measurement only).

Same arguments as dld_autofill.py. Every child process it starts (dld_place.py per rung and per collapse cut,
dld_collapse.py --study and per cut) and every lane-model scoring (lane_fit.predict, in this process) prints

  STEP <kind> <input> <seconds> s  at <since start> s  maxrss children <GB>  self <GB>

maxrss children is the largest child so far (Linux RUSAGE_CHILDREN), self is this process (lane scoring runs here).
"""
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DLD = os.path.abspath(os.path.join(HERE, "..", ".."))   # trsv/dld (the measured run had this file in trsv/dld itself)
sys.path.insert(0, DLD)
import dld_autofill as af  # noqa: E402

T0 = time.perf_counter()


def _gb(kb):
    return kb * 1024 / 1e9


def _line(kind, label, dt):
    c = _gb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    s = _gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f"STEP {kind:15s} {label:44s} {dt:9.1f} s  at {time.perf_counter() - T0:8.1f} s  "
          f"maxrss children {c:6.1f} GB  self {s:6.1f} GB", flush=True)


def _label(cmd):
    if not isinstance(cmd, (list, tuple)) or len(cmd) < 3:
        return "other", str(cmd)[:44]
    script = os.path.basename(str(cmd[2]))

    def opt(o):
        return os.path.basename(str(cmd[cmd.index(o) + 1])) if o in cmd else ""
    if script == "dld_place.py":
        return "place", opt("--file")
    if script == "dld_collapse.py":
        if "--study" in cmd:
            return "collapse_study", opt("--file")
        return "collapse_cut", f"{opt('--file')} cut {cmd[cmd.index('--cut') + 1]}"
    return script, opt("--file")


def _timed(fn):
    def wrapper(cmd, *a, **k):
        t = time.perf_counter()
        r = fn(cmd, *a, **k)
        kind, label = _label(cmd)
        _line(kind, label, time.perf_counter() - t)
        return r
    return wrapper


subprocess.call = _timed(subprocess.call)
subprocess.run = _timed(subprocess.run)
_lane_T = af.lane_T


def _timed_lane_T(A, cut, sched, chunk, rest):
    t = time.perf_counter()
    r = _lane_T(A, cut, sched, chunk, rest)
    _line("lane_score", f"{os.path.basename(A)} {os.path.basename(sched)}", time.perf_counter() - t)
    return r


af.lane_T = _timed_lane_T

if __name__ == "__main__":
    sys.argv[0] = os.path.join(DLD, "dld_autofill.py")
    rc = af.main()
    _line("total", "dld_autofill.py", time.perf_counter() - T0)
    sys.exit(rc)
