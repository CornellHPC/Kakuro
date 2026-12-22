#!/usr/bin/env python3
"""
fit_hop.py — per-hop fits for the hopbench sweep (pure numpy, no SDK).

Used by run_hop.py after a sweep, and standalone to re-fit a finished log:
  python3 fit_hop.py $LOGS/hop_<stamp>.log [--W 32]

It parses the `RESULT,` line (m<mode>k<k>n<n>=T ..., rn<n>=T) so any log can be
re-analysed offline with the current fit rules.
"""
import argparse
import re

import numpy as np

SEQ_NMAX = 8   # modes 2 and 4 only run n <= SEQ_NMAX (one-op issue deadlocks past the queue depths)


def per_hop(res, n, ks):
    """Half the slope of T(k) over k >= 4 (k=1 has no middle PE, k=2 is at the PE0 floor)."""
    big = [k for k in ks if k >= 4 and (k, n) in res]
    if len(big) < 2:
        return float("nan")
    b, _ = np.polyfit(np.array(big, dtype=np.float64),
                      np.array([res[(k, n)][0] for k in big], dtype=np.float64), 1)
    return b / 2.0


def print_fits(sweeps, router, ks, ns, W):
    """sweeps: {mode: {(k, n): (T_min, T_med)}}, router: {n: T_min}."""
    print("\n=== fits (min over reps; per-hop = half the k-slope over k >= 4) ===")
    print("PE0 floor: the echo timestamp runs in a task queued behind PE0's push-completion task, so round trips")
    print("shorter than ~90 cycles read as the floor (k = 1, and k = 2 in mode 0). Fits use k >= 4; the router")
    print("baseline is the mode-0 k=1 value extrapolated from its k >= 4 line, not the floored measurement.")


    def line_fit(res, n):
        """(slope per k, intercept) of T(k) over k >= 4, or None."""
        big = [k for k in ks if k >= 4 and (k, n) in res]
        if len(big) < 2:
            return None
        b, a = np.polyfit(np.array(big, dtype=np.float64),
                          np.array([res[(k, n)][0] for k in big], dtype=np.float64), 1)
        return b, a


    for n in ns:
        hop = {m: per_hop(sweeps[m], n, ks) for m in sweeps if (ks[0], n) in sweeps[m]}
        r = r_raw = float("nan")
        if router and 0 in sweeps and (ks[0], n) in sweeps[0]:
            fit0 = line_fit(sweeps[0], n)
            if fit0 is not None:
                t1 = fit0[1] + fit0[0] * 1.0                      # extrapolated mode-0 round trip at k = 1
                r = (router[n] - t1) / (2 * (W - 1) - 2)
            if (1, n) in sweeps[0]:
                r_raw = (router[n] - sweeps[0][(1, n)][0]) / (2 * (W - 1) - 2)
        parts = [f"n={n:>4}:"]
        for m, lab in ((4, "chain1"), (0, "chain2"), (2, "relay"), (3, "store&fwd")):
            if m in hop:
                parts.append(f"{lab} {hop[m]:6.2f}")
        parts.append(f"router {r:5.2f}")
        print("  ".join(parts) + "  cycles per hop")
        if 4 in hop:
            print(f"    SpMV/trsv chain hop, one op per PE        (mode 4)          : {hop[4]:6.2f}")
        print(f"    link + router transit                     (mode 1)          : {r:6.2f}"
              f"   (vs floored k=1 measurement: {r_raw:.2f})")
        if 2 in hop:
            print(f"    ramp down + CE forward + ramp up          (mode 2 - mode 1) : {hop[2] - r:6.2f}")
        if 4 in hop and 2 in hop:
            print(f"    fadds in the stream                       (mode 4 - mode 2) : {hop[4] - hop[2]:6.2f}")
        if 3 in hop and 2 in hop:
            extra = "" if n == 1 else f"   (includes ~{n} cut-through loss for n={n})"
            print(f"    array landing + task + re-issue           (mode 3 - mode 2) : {hop[3] - hop[2]:6.2f}{extra}")
        if 3 in hop and 2 not in hop:
            print(f"    store-and-forward hop                     (mode 3)          : {hop[3]:6.2f}")
        if 0 in hop and 4 in hop:
            print(f"    second concurrent fabric op on the PE     (mode 0 - mode 4) : {hop[0] - hop[4]:6.2f}")
        if 0 in hop and 4 not in hop:
            print(f"    chain hop, two ops per PE                 (mode 0)          : {hop[0]:6.2f}")

    # streaming cost per extra wavelet, measured where the PE0 floor does not reach
    if len(ns) >= 2:
        n0, n1 = ns[0], ns[-1]
        if router:
            print(f"streaming, one fabric op per PE (router path, far PE runs one fadds), n={n0}->{n1}: "
                  f"{(router[n1] - router[n0]) / (n1 - n0):.2f} cycles/wavelet")
        kmax = max(ks)
        if 0 in sweeps and (kmax, n1) in sweeps[0]:
            print(f"streaming, two concurrent fabric ops per PE (mode 0, k={kmax}), n={n0}->{n1}: "
                  f"{(sweeps[0][(kmax, n1)][0] - sweeps[0][(kmax, n0)][0]) / (n1 - n0):.2f} cycles/wavelet")
        n4 = [n for n in ns if n <= SEQ_NMAX]
        if 4 in sweeps and len(n4) >= 2 and (kmax, n4[-1]) in sweeps[4]:
            a_, b_ = n4[0], n4[-1]
            print(f"streaming, chain one op per PE (mode 4, k={kmax}), n={a_}->{b_}: "
                  f"{(sweeps[4][(kmax, b_)][0] - sweeps[4][(kmax, a_)][0]) / (b_ - a_):.2f} cycles/wavelet")
    if 0 in sweeps and (1, ns[0]) in sweeps[0]:
        print(f"round trip at k=1, n={ns[0]} (one far-end PE hop, 2 link hops): {sweeps[0][(1, ns[0])][0]} cycles "
              f"(at the PE0 floor)")


def parse_result(line):
    sweeps, router, ks, ns = {}, {}, set(), set()
    for tok in line.strip().split(",")[1:]:
        key, val = tok.split("=")
        m = re.fullmatch(r"m(\d+)k(\d+)n(\d+)", key)
        if m:
            mode, k, n = (int(x) for x in m.groups())
            sweeps.setdefault(mode, {})[(k, n)] = (int(val), int(val))
            ks.add(k); ns.add(n)
            continue
        m = re.fullmatch(r"rn(\d+)", key)
        if m:
            router[int(m.group(1))] = int(val)
            ns.add(int(m.group(1)))
    return sweeps, router, sorted(ks), sorted(ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--W", type=int, default=32)
    a = ap.parse_args()
    lines = [ln for ln in open(a.log, encoding="utf-8", errors="replace") if ln.startswith("RESULT,")]
    if not lines:
        raise SystemExit("no RESULT, line in " + a.log)
    sweeps, router, ks, ns = parse_result(lines[-1])
    print_fits(sweeps, router, ks, ns, a.W)


if __name__ == "__main__":
    main()
