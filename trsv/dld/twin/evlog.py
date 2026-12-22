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
PHASE = 14                       # ev(14, phase): phase marker, not a task event (EvLog takes it out of the stream)


def mark_cost():
    """Cycles one phase marker's ev() costs on the chip ($EVLOG_MARK_COST: the windowed ev() of the merged kernel,
    opbench mode 49 on the CS-3). Required for a log with markers: no default, a guess would bias every path."""
    import os
    v = os.environ.get("EVLOG_MARK_COST")
    if v is None:
        raise SystemExit("evlog: a log with phase markers (ev(14, ...)): set EVLOG_MARK_COST to the chip's ev() cost "
                         "(opbench mode 49)")
    return float(v)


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
        self.n_raw = self.n_ev.copy()                              # entries written, phase markers included
        # phase markers (kernel ev(14, phase), final kernel: solve start / end, DOWN, PCA steps) are not task
        # events: kept apart (mk_t / mk_pc, [entry, pe], -1 = none) and taken out of the stream, so every reader
        # and the replay see the event sequence of the kernel before them
        mk = self.ids == PHASE
        self.n_mk = mk.sum(axis=0)
        self.mk_t = np.where(mk, self.t, -1)                       # raw stamps (before the shift below)
        self.mk_pc = np.where(mk, self.pcs, -1)
        if self.n_mk.any():
            # ... and in time: a marker after the PE's start stamp (ev(14, 8) right after it, ev(14, 15) right before
            # the end stamp) delays every later entry and the end by one ev(). Those cycles are taken out (MARK_COST
            # per marker, the chip's ev() cost: opbench mode 49), so the replay fits marker-free path costs, the
            # twin's --nolog removes only task events' ev(), and every reader sees one marker-free timeline.
            # ev(14, 0) of dld_batch is before the start stamp (t < 0): no shift.
            mc = mark_cost()
            live = mk & valid & (self.t >= 0)
            before = np.cumsum(live, axis=0) - live                # markers after the start, before this entry
            self.t = np.where(valid, self.t - np.rint(mc * before).astype(np.int32), -1).astype(np.int32)
            self.mk_shift = np.rint(mc * live.sum(axis=0)).astype(np.int64)   # cycles taken out of the PE's end
            self.end = self.end - self.mk_shift
            order = np.argsort(mk, axis=0, kind="stable")          # task events first, in their order
            self.ids = np.take_along_axis(self.ids, order, axis=0)
            self.pcs = np.take_along_axis(self.pcs, order, axis=0)
            self.t = np.take_along_axis(self.t, order, axis=0)
            self.n_ev = self.n_raw - self.n_mk
            tail = np.arange(self.ids.shape[0])[:, None] >= self.n_ev[None, :]
            self.ids[tail] = -1
            self.pcs[tail] = -1
            self.t[tail] = -1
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


def load(path):
    with np.load(path) as z:
        chip = "pb" in z.files
    return EvLog(path) if chip else SimLog(path)
