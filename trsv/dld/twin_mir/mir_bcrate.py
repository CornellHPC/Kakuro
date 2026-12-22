#!/usr/bin/env python3
"""mir_bcrate.py <chip half log> <twin half log> <tables.npz> [--piece 9] [--edges 0,150,300,440,530,650,755]
— the multicast of one column piece by band of columns (frame coordinates): at the diagonal bc_issue -> bc_done and
the task code it runs meanwhile (root_apply_end -> the next pack_end = the pack of the next row piece, the sender's
CE is in task code); at the receivers col_issue -> col_done by distance from the diagonal (same side as most
receivers: both), chip cycles per word and twin - chip. A multicast runs at the rate of its sender while the sender's
CE runs task code, and no faster than its slowest receiver."""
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
S = Lc.S
n = S * S
names = E.NAMES


def ev_time(L, nm, piece):
    out = np.full(n, np.nan)
    m = (L.ids == names.index(nm)) & (L.pcs == piece)
    ent, pe = np.nonzero(m)
    out[pe] = L.t[ent, pe]
    return out.reshape(S, S)                                         # [x = column][y = lane], the PE's own clock


x = np.arange(S)
lc = T["len_col"][:, p].astype(np.float64).reshape(S, S)
red = T["red_cnt"].astype(np.int64).reshape(S, S, -1)
dur = {}
for nm, L in (("chip", Lc), ("twin", Lt)):
    bi, bd = ev_time(L, "bc_issue", p)[x, x], ev_time(L, "bc_done", p)[x, x]
    ra, pk0, pk = ev_time(L, "root_apply_end", p)[x, x], ev_time(L, "pack_start", p + 1)[x, x], ev_time(L, "pack_end", p + 1)[x, x]
    ci, cd = ev_time(L, "col_issue", p), ev_time(L, "col_done", p)
    dur[nm] = dict(bc=bd - bi, pack=pk - pk0, lead=pk0 - bi, tail=bd - pk, rcv=cd - ci)
dist = np.abs(x[:, None] - x[None, :])
print(f"column piece {p} (words: mean {lc[x, x].mean():.0f}); bands of columns " + " ".join(f"[{a},{b})" for a, b in zip(edges[:-1], edges[1:])))
rows = (("diagonal: bc_issue -> bc_done, chip", lambda a, b: np.nanmean(dur["chip"]["bc"][a:b])),
        ("   per word, chip", lambda a, b: np.nanmean(dur["chip"]["bc"][a:b] / lc[x, x][a:b])),
        ("   twin - chip", lambda a, b: np.nanmean((dur["twin"]["bc"] - dur["chip"]["bc"])[a:b])),
        (f"diagonal: pack of row piece {p + 1}, chip", lambda a, b: np.nanmean(dur["chip"]["pack"][a:b])),
        ("   twin - chip", lambda a, b: np.nanmean((dur["twin"]["pack"] - dur["chip"]["pack"])[a:b])),
        ("diagonal: bc_issue -> that pack_start, chip", lambda a, b: np.nanmean(dur["chip"]["lead"][a:b])),
        ("diagonal: that pack_end -> bc_done, chip", lambda a, b: np.nanmean(dur["chip"]["tail"][a:b])),
        ("   twin", lambda a, b: np.nanmean(dur["twin"]["tail"][a:b])),
        (f"diagonal: work of that pack (red[{p + 1}])", lambda a, b: red[x, x, p + 1][a:b].mean()))
for nm, f in rows:
    print(f"   {nm:44s} " + " ".join(f"{f(a, b):8.2f}" if "per word" in nm else f"{f(a, b):8.0f}" for a, b in zip(edges[:-1], edges[1:])))
for da, db in ((1, 28), (28, 150), (150, 350), (350, 755)):
    m = (dist >= da) & (dist < db)
    c = np.where(m, dur["chip"]["rcv"], np.nan)
    t = np.where(m, dur["twin"]["rcv"] - dur["chip"]["rcv"], np.nan)
    print(f"   receivers at distance [{da},{db}): chip per word  " + " ".join(f"{np.nanmean(c[a:b] / lc[a:b]):8.2f}" for a, b in zip(edges[:-1], edges[1:])))
    print(f"   {'':30s} twin - chip    " + " ".join(f"{np.nanmean(t[a:b]):8.0f}" for a, b in zip(edges[:-1], edges[1:])))
