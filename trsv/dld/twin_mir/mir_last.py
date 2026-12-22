#!/usr/bin/env python3
"""mir_last.py <chip half log> <twin half log> <tables.npz> <res.npz> [--piece 10] [--hop 2.35] [--split 530]
— what sets the end of a lane's reduce of one row piece (default: the last one of the DOWN half, the sample rows):
the lane's latest issuer, i.e. the PE whose s2_issue + travel to the diagonal is the largest (one clock: the PE's own
+ o + UP end of <res.npz>, the same for both logs; travel = --hop cycles per PE).

  1. per lane: the chip's latest issuer and the twin's (same PE?), their distance from the diagonal and work (the
     piece's red count = nonzeros the pack gathers), and for the chip's latest issuer twin - chip of col_done and
     apply_end of the column piece before, pack_start, pack_end, s2_issue; then the diagonal's s2_done
  2. the pack's duration (pack_start -> pack_end) of every PE by work: chip mean, twin - chip mean and percentiles.
     A cost that is linear in the work on average can still be wrong for the heaviest PEs, and those end the lane.
  3. the receive of the column piece before (col_issue -> col_done): cycles per word on the chip and twin - chip, for
     every PE and for the lanes' latest issuers (a multicast runs at the rate of its slowest receiver: a PE that
     still passes its lane's reduce runs three ops)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
from mir_prep import tr                                             # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


p = arg("--piece", 10, int)
hop = arg("--hop", 2.35, float)
split = arg("--split", 530, int)
up = "--up" in sys.argv
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
T = np.load(sys.argv[3], allow_pickle=True)
z = np.load(sys.argv[4])
S = Lc.S
n = S * S
off = z["o"].astype(np.float64) if up else tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S)
off = off - off.min()
names = E.NAMES


def ev_time(L, nm, piece):
    out = np.full(n, np.nan)
    m = (L.ids == names.index(nm)) & (L.pcs == piece)
    ent, pe = np.nonzero(m)
    out[pe] = L.t[ent, pe]
    return (out + off).reshape(S, S)                                 # [x][y], y = the lane


evs = (("col_issue", p - 1), ("col_done", p - 1), ("apply_end", p - 1), ("pack_start", p), ("pack_end", p), ("s2_issue", p),
       ("s2_done", p))
C = {e: ev_time(Lc, *e) for e in evs}
Tw = {e: ev_time(Lt, *e) for e in evs}
red = T["red_cnt"][:, p].astype(np.int64).reshape(S, S)
x = np.arange(S)
dist = np.abs(x[:, None] - x[None, :]).astype(np.float64)
Ac = np.where(np.isfinite(C[("s2_issue", p)]), C[("s2_issue", p)] + hop * dist, -np.inf)
At = np.where(np.isfinite(Tw[("s2_issue", p)]), Tw[("s2_issue", p)] + hop * dist, -np.inf)
Ac[x, x] = -np.inf
At[x, x] = -np.inf
ic, it = Ac.argmax(axis=0), At.argmax(axis=0)                        # per lane y
print(f"1. piece {p}: the lane's latest issuer (s2_issue + {hop} x distance), lanes < {split} | lanes >= {split}")
for nm, sel in ((f"lanes < {split}", x < split), (f"lanes >= {split}", x >= split)):
    y = x[sel]
    same = (ic[sel] == it[sel]).mean()
    print(f"  {nm}: {len(y)} lanes; the twin's latest issuer is the chip's in {100 * same:.0f} %; distance from the diagonal "
          f"chip {np.abs(ic[sel] - y).mean():.0f} twin {np.abs(it[sel] - y).mean():.0f}; side x > y: chip "
          f"{(ic[sel] > y).mean():.2f} twin {(it[sel] > y).mean():.2f}; work (red) chip {red[ic[sel], y].mean():.0f} twin "
          f"{red[it[sel], y].mean():.0f} (lane mean {red[:, y].mean():.0f}, max {red[:, y].max(axis=0).mean():.0f})")
    fin = np.isfinite(Ac.max(axis=0)[sel]) & np.isfinite(At.max(axis=0)[sel])
    print(f"     latest arrival at the diagonal (estimate): chip {Ac.max(axis=0)[sel][fin].mean():,.0f} twin {At.max(axis=0)[sel][fin].mean():,.0f} "
          f"(twin - chip {np.mean((At.max(axis=0)[sel] - Ac.max(axis=0)[sel])[fin]):+.0f}); the diagonal's s2_done: chip "
          f"{np.nanmean(C[('s2_done', p)][y, y]):,.0f} twin - chip {np.nanmean(Tw[('s2_done', p)][y, y] - C[('s2_done', p)][y, y]):+.0f}")
    for who, ii in (("the chip's latest issuer", ic[sel]), ("the twin's latest issuer", it[sel])):
        cells = []
        for e in evs[:-1]:
            dd = Tw[e][ii, y] - C[e][ii, y]
            cells.append(f"{e[0]}({e[1]}) {np.nanmean(dd):+.0f}")
        pk = (Tw[("pack_end", p)] - Tw[("pack_start", p)] - C[("pack_end", p)] + C[("pack_start", p)])[ii, y]
        ck = (C[("pack_end", p)] - C[("pack_start", p)])[ii, y]
        wt = (C[("pack_start", p)] - C[("apply_end", p - 1)])[ii, y]
        wtt = (Tw[("pack_start", p)] - Tw[("apply_end", p - 1)])[ii, y]
        print(f"     {who}: twin - chip: " + ", ".join(cells) + f"; pack duration chip {np.nanmean(ck):,.0f} twin - chip "
              f"{np.nanmean(pk):+.0f}; apply_end -> pack_start chip {np.nanmean(wt):.0f} twin {np.nanmean(wtt):.0f}")
print(f"2. piece {p}: pack_start -> pack_end of every PE by work (red count)")
dc = (C[("pack_end", p)] - C[("pack_start", p)]).ravel()
dt = (Tw[("pack_end", p)] - Tw[("pack_start", p)]).ravel()
r = red.ravel()
ok = np.isfinite(dc) & np.isfinite(dt)
qs = np.unique(np.percentile(r[ok], [0, 25, 50, 75, 90, 97, 99, 99.7, 99.95, 100]).astype(int))
for a, b in zip(qs[:-1], qs[1:]):
    q = ok & (r >= a) & ((r < b) if b != qs[-1] else (r <= b))
    if q.any():
        e = (dt - dc)[q]
        print(f"   work [{a:4d},{b:4d}{']' if b == qs[-1] else ')'}: n {int(q.sum()):7d}  chip {dc[q].mean():8.0f} cycles ({dc[q].mean() / max(r[q].mean(), 1):5.2f} "
              f"per unit)  twin - chip mean {e.mean():+7.1f}  p5/50/95 {np.percentile(e, [5, 50, 95]).round(0).tolist()}")
lc = T["len_col"][:, p - 1].astype(np.float64).reshape(S, S)
rc = (C[("col_done", p - 1)] - C[("col_issue", p - 1)])
rt = (Tw[("col_done", p - 1)] - Tw[("col_issue", p - 1)])
print(f"3. column piece {p - 1}: col_issue -> col_done")
for nm, sel in ((f"lanes < {split}", x < split), (f"lanes >= {split}", x >= split)):
    y = x[sel]
    a, b, w = rc[:, y], rt[:, y], lc[:, y]
    ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
    li = ic[sel]
    a2, b2, w2 = rc[li, y], rt[li, y], lc[li, y]
    ok2 = np.isfinite(a2) & np.isfinite(b2) & (w2 > 0)
    print(f"  {nm}: every PE: {w[ok].mean():.0f} words, chip {a[ok].mean():,.0f} cycles ({(a[ok] / w[ok]).mean():.2f} per word), twin - chip "
          f"{(b - a)[ok].mean():+.0f}; the lanes' latest issuers: chip {a2[ok2].mean():,.0f} ({(a2[ok2] / w2[ok2]).mean():.2f} per word), "
          f"twin - chip {(b2 - a2)[ok2].mean():+.0f}; col_issue twin - chip there "
          f"{np.nanmean((Tw[('col_issue', p - 1)] - C[('col_issue', p - 1)])[li, y]):+.0f}")
