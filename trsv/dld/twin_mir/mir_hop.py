#!/usr/bin/env python3
"""mir_hop.py <chip half log> <twin half log> [--res res.npz | --flat] [--pieces 0,1,2] [--dir] — the leader chain's time per
leader hop (G PEs) and the multicast's per PE, of short pieces, the chip's against the twin's (frame coordinates).

  leader hop  s2_done of the leader at distance 1 + k G minus s2_done of the leader at 1 + (k + 1) G of the same lane
              and side (the last word of a short piece passes one leader hop), hops with / without a die boundary
  multicast   col_done of the receiver at distance h minus col_done at distance h - 27, same column and side

One clock: every PE's own clock + its start (--res: o + end_up of a mir_run.py result, the DOWN half from the chip's
UP ends; --flat: the UP half, starts equal). The same starts are used for both logs, so twin - chip does not depend
on them; the absolute values do.
--dir: each of the two also by direction of travel (towards larger / smaller frame coordinate). A start field whose
slope is wrong along an axis shows as chip hops that differ by direction (2 x 27 x the slope error) while the twin's do
not; so does a hop that is not the same in both directions."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
import start_model as SM                                            # noqa: E402
from mir_prep import tr                                             # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


resp = arg("--res")
pieces = [int(v) for v in arg("--pieces", "0,1,2").split(",")]
down = "--up" not in sys.argv
bydir = "--dir" in sys.argv
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
S, G = Lc.S, Lc.G
n = S * S
off = np.zeros(n)
if resp:
    z = np.load(resp)
    off = tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S) if down else z["o"].astype(np.float64)
    off = off - off.min()
bx, by = SM.die_bounds(S)
if down:
    bx, by = by, bx                      # frame: columns are the chip's PE rows


def ev_time(L, e, piece):
    out = np.full(n, np.nan)
    m = (L.ids == e) & (L.pcs == piece)
    ent, pe = np.nonzero(m)
    out[pe] = L.t[ent, pe]
    return out + off


def ncross(b, u, v):
    lo, hi = min(u, v), max(u, v)
    return int(((b >= lo) & (b < hi)).sum())


for p in pieces:
    C, T = ev_time(Lc, E.S2_DONE, p).reshape(S, S), ev_time(Lt, E.S2_DONE, p).reshape(S, S)     # [px][py]
    rows = {(c, w): ([], []) for c in (0, 1) for w in (0, 1, -1)}
    for y in range(S):
        for inw in (1, -1):                       # px < py: towards larger px
            k = 0
            while True:
                near, far = y - inw * (1 + k * G), y - inw * (1 + (k + 1) * G)
                if far < 0 or far >= S:
                    break
                dc, dt = C[near, y] - C[far, y], T[near, y] - T[far, y]
                if np.isfinite(dc) and np.isfinite(dt):
                    c = min(1, ncross(bx, near, far))
                    for w in ((0, inw) if bydir else (0,)):
                        rows[(c, w)][0].append(dc)
                        rows[(c, w)][1].append(dt)
                k += 1
    for c, w in sorted(rows):
        a, b = np.array(rows[(c, w)][0]), np.array(rows[(c, w)][1])
        if len(a):
            print(f"piece {p} leader hop ({'a die boundary' if c else 'no boundary'}{', towards larger x' if w == 1 else ', towards smaller x' if w == -1 else ''}): n {len(a):6d}  chip median {np.median(a):6.1f} "
                  f"p25/75 {np.percentile(a, [25, 75]).round(1).tolist()}  twin median {np.median(b):6.1f} p25/75 "
                  f"{np.percentile(b, [25, 75]).round(1).tolist()}  twin - chip mean {np.mean(b - a):+5.1f} median {np.median(b - a):+5.1f}")
    C, T = ev_time(Lc, E.COL_DONE, p).reshape(S, S), ev_time(Lt, E.COL_DONE, p).reshape(S, S)
    rows = {(c, w): ([], []) for c in (0, 1) for w in (0, 1, -1)}
    for x in range(0, S, 3):
        for d in (1, -1):
            h = 1 + G
            while 0 <= x + d * h < S:
                a_, b_ = x + d * h, x + d * (h - G)
                dc, dt = C[x, a_] - C[x, b_], T[x, a_] - T[x, b_]
                if np.isfinite(dc) and np.isfinite(dt):
                    c = min(1, ncross(by, a_, b_))
                    for w in ((0, d) if bydir else (0,)):
                        rows[(c, w)][0].append(dc)
                        rows[(c, w)][1].append(dt)
                h += G
    for c, w in sorted(rows):
        a, b = np.array(rows[(c, w)][0]), np.array(rows[(c, w)][1])
        if len(a):
            print(f"piece {p} multicast, {G} PEs ({'a die boundary' if c else 'no boundary'}{', towards larger y' if w == 1 else ', towards smaller y' if w == -1 else ''}): n {len(a):6d}  chip median {np.median(a):6.1f} "
                  f"p25/75 {np.percentile(a, [25, 75]).round(1).tolist()}  twin median {np.median(b):6.1f} p25/75 "
                  f"{np.percentile(b, [25, 75]).round(1).tolist()}  twin - chip mean {np.mean(b - a):+5.1f} median {np.median(b - a):+5.1f}")
