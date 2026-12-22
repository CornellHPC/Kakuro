#!/usr/bin/env python3
"""mir_throttle.py <chip half log> <twin half log> <tables.npz> [--piece 9] [--edges 0,150,300,440,530,650,755]
— why a column's multicast of one piece is slow: a receiver that still passes its lane's reduce of the row piece of
the same number runs its receive beside one or two other ops, and the whole column receives at its rate. Per column
(frame coordinates), on each PE's own clock:

    D  = col_issue -> col_done (median over the column's receivers: they all see the stream's rate)
    O  = the largest s2_done(piece) - col_issue(piece) over the receivers (how long the last of them still passes
         its lane's reduce after the multicast begins; 0 if none does), and that receiver's distance from its lane's
         diagonal and whether it is a leader (three ops) or a member (two)

and the fit D = a + b O over the columns, chip and twin: a = the piece alone, b = 1 - (alone rate / throttled rate).
The same O with a different D is the engine's rates; a different O is the reduce before it."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


p = arg("--piece", 9, int)
edges = [int(v) for v in arg("--edges", "0,150,300,440,530,650,755").split(",")]
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
T = np.load(sys.argv[3], allow_pickle=True)
S, G = Lc.S, Lc.G
n = S * S
names = E.NAMES
x = np.arange(S)
dist = np.abs(x[:, None] - x[None, :])
leader = (dist > 0) & ((dist - 1) % G == 0)
W = T["len_col"][:, p].astype(np.float64).reshape(S, S)[x, x]


def ev_time(L, nm, piece):
    out = np.full(n, np.nan)
    m = (L.ids == names.index(nm)) & (L.pcs == piece)
    ent, pe = np.nonzero(m)
    out[pe] = L.t[ent, pe]
    return out.reshape(S, S)                                         # [x = column][y = lane]


res = {}
for nm, L in (("chip", Lc), ("twin", Lt)):
    ci, cd, sd = ev_time(L, "col_issue", p), ev_time(L, "col_done", p), ev_time(L, "s2_done", p)
    D = np.nanmedian(cd - ci, axis=1)
    ov = np.where(np.isfinite(sd - ci), sd - ci, -np.inf)
    ov[x, x] = -np.inf
    j = ov.argmax(axis=1)
    O = np.maximum(ov[x, j], 0.0)
    res[nm] = dict(D=D, O=O, dj=dist[x, j], lead=leader[x, j], nlate=(ov > 0).sum(axis=1))
bands = list(zip(edges[:-1], edges[1:]))
print(f"column piece {p}: bands of columns " + " ".join(f"[{a},{b})" for a, b in bands) + " | all")
bands.append((0, S))
for nm in ("chip", "twin"):
    r = res[nm]
    print(f"  {nm}: D mean        " + " ".join(f"{np.nanmean(r['D'][a:b]):8.0f}" for a, b in bands))
    print(f"  {nm}: O mean        " + " ".join(f"{np.nanmean(r['O'][a:b]):8.0f}" for a, b in bands))
    print(f"  {nm}: receivers still passing at col_issue " + " ".join(f"{np.mean(r['nlate'][a:b]):6.0f}" for a, b in bands)
          + f"; the last one: distance from its diagonal {np.mean(r['dj']):.0f}, a leader in {100 * np.mean(r['lead']):.0f} %")
    ok = np.isfinite(r["D"]) & (r["O"] > 0)
    A = np.stack([np.ones(ok.sum()), r["O"][ok]], axis=1)
    co, *_ = np.linalg.lstsq(A, r["D"][ok], rcond=None)
    rs = r["D"][ok] - A @ co
    print(f"  {nm}: D = {co[0]:.0f} + {co[1]:.3f} O over {int(ok.sum())} columns (rms {np.sqrt(np.mean(rs ** 2)):.0f}); words {W[ok].mean():.0f}: "
          f"alone {co[0] / W[ok].mean():.2f} cycles per word, throttled / alone = {1.0 / max(1e-9, 1.0 - co[1]):.2f}")
d = res["twin"]
c = res["chip"]
print("  twin - chip: D " + " ".join(f"{np.nanmean((d['D'] - c['D'])[a:b]):+8.0f}" for a, b in bands))
print("  twin - chip: O " + " ".join(f"{np.nanmean((d['O'] - c['O'])[a:b]):+8.0f}" for a, b in bands))
