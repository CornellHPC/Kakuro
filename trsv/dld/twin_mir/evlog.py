#!/usr/bin/env python3
"""evlog.py — reader for the whole-grid event log of a --prof build (prof_events.npz) + the roles of every PE.

Event ids (pe_program.csl ev()): 0 col issue, 1 col done, 2 apply end, 3 pack start, 4 pack end, 5 s1 issue,
6 s1 done, 7 s2 issue, 8 s2 done, 9 local solve end, 10 bc issue, 11 bc done, 12 root apply end, 13 task end.
A PE's log is the serial timeline of its main thread: every entry is written by task code. PE index = px * S + py
(px = PE column = column class, py = PE row = row class = lane).
"""
import json

import numpy as np

COL_ISSUE, COL_DONE, APPLY_END, PACK_START, PACK_END, S1_ISSUE, S1_DONE, S2_ISSUE, S2_DONE, LOC_END, BC_ISSUE, \
    BC_DONE, ROOT_APPLY_END, TASK_END = range(14)
NAMES = ["col_issue", "col_done", "apply_end", "pack_start", "pack_end", "s1_issue", "s1_done", "s2_issue", "s2_done",
         "loc_end", "bc_issue", "bc_done", "root_apply_end", "task_end"]
TASK_START = (COL_DONE, S1_DONE, S2_DONE, BC_DONE)


class EvLog:
    def __init__(self, path):
        z = np.load(path)
        pb = np.asarray(z["pb"], dtype=np.uint32)
        ts = np.asarray(z["ts"], dtype=np.uint32)
        self.S, self.G, self.PROF = int(z["S"]), int(z["G"]), int(z["PROF"])
        t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
        t01 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
        raw = pb[0::2]
        valid = (raw | pb[1::2]) != 0
        self.n_ev = valid.sum(axis=0)
        first_empty = np.where(valid.all(axis=0), valid.shape[0], np.argmin(valid, axis=0))
        assert (first_empty == self.n_ev).all(), "an event log with a gap"
        self.t = (pb[1::2] - t00[None, :]).astype(np.int32)       # cycles since the PE's own start stamp (slot 0)
        self.t[~valid] = -1
        self.ids = (raw >> 12).astype(np.int8)
        self.pcs = (raw & 0xFFF).astype(np.int16)
        self.ids[~valid] = -1
        self.pcs[~valid] = -1
        self.end = ((t01 - t00) & 0xFFFFFFFF).astype(np.int64)    # the PE's own total (slot 1 - slot 0)
        self.n = self.ids.shape[1]
        self.full = int((self.n_ev >= self.PROF).sum())           # PEs whose log filled up (later events dropped)
        self.len_row = np.asarray(z["len_row"]) if "len_row" in z.files else None
        self.len_col = np.asarray(z["len_col"]) if "len_col" in z.files else None


def roles(S, G, combine=True, autozero=True):
    """select_role() / set_pack_zero() of pe_program.csl for every PE (index px * S + py)."""
    n = S * S
    px, py = np.arange(n) // S, np.arange(n) % S
    root = px == py
    west = px < py                                   # the half the kernel calls "east side" in its comments: px < py
    d = np.abs(px - py)
    dmax = np.where(west, py, S - 1 - py)
    leader = (~root) & ((d - 1) % G == 0)
    seg_rx = (~root) & (d < dmax) & (d % G != 0)
    tx_has_in = np.where(leader, d + G <= dmax, seg_rx)
    has_s1 = leader & seg_rx
    far = leader & seg_rx & ~tx_has_in               # farthest leader: one pass (COMBINE)
    if combine:
        has_s1 = has_s1 & ~far
        tx_has_in = tx_has_in | far
    acc1_on, acc2_on = py > 0, py + 1 < S
    has_s1 = np.where(root, acc1_on & acc2_on, has_s1)
    pack_zero = np.ones(n, dtype=bool)
    if autozero:
        pack_zero = np.where(root, True, has_s1 if combine else False)
    # streams a PE's row thread runs per piece: member 1 op (send, with or without an input), combining leader /
    # diagonal 2 ops
    return dict(px=px, py=py, root=root, d=d, dmax=dmax, leader=leader, seg_rx=seg_rx, tx_has_in=tx_has_in,
                has_s1=has_s1, pack_zero=pack_zero, member=(~root) & (~leader), chain_start=(~root) & ~tx_has_in)


def load_tables(path):
    z = np.load(path)
    tabs = {k: z[k] for k in z.files if k != "params"}
    return tabs, json.loads(str(z["params"]))


class SimLog:
    """The twin's event log (twin.py --save-log): the same fields as EvLog."""
    def __init__(self, path):
        z = np.load(path)
        self.S, self.G = int(z["S"]), int(z["G"])
        self.ids = np.ascontiguousarray(z["ids"].T)             # [entry, pe]
        self.pcs = np.ascontiguousarray(z["pcs"].T)
        self.t = np.ascontiguousarray(z["t"].T)
        self.PROF = self.ids.shape[0]
        self.n_ev = z["n_ev"].astype(np.int64)
        self.end = z["end"].astype(np.int64)
        self.n = self.ids.shape[1]
        self.full = int((self.n_ev >= self.PROF).sum())
        self.len_row = self.len_col = None
        # twin_mir: entries that open a window of a merged log (the interval before them is not one launch's)
        self.skip = np.ascontiguousarray(z["skip"].T) if "skip" in z.files else None


def load(path):
    with np.load(path) as z:
        chip = "pb" in z.files
    return EvLog(path) if chip else SimLog(path)
