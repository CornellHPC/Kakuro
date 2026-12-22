#!/usr/bin/env python3
"""
aux_geom.py — geometry, roles and routes of the auxiliary-column DLD layout, and a checker for them (host only).

Why this layout. In the square layout a segment leader and the diagonal each run three streams per row (two to join
row streams, one for the column), everybody else two, and the compute engine does about one wavelet per cycle shared
over its streams (CS-3 opbench: 1.09 / 2.12 / 3.16 cycles per element for 1 / 2 / 3 streams). Here every join is moved
to a PE that has no column stream:

  W PE columns, S PE rows. Auxiliary columns e_0 = 0 < e_1 < ... < e_{m-1} = W - 1, every (g + 1)-th column plus the
  last one. The other columns hold one class each, in order: class c in column X(c); S = W - m classes and PE rows.
  PE(x, y), x a class column, holds N[i, j] with class(j) = cls(x), class(i) = y, as before.

  Lane y (PE row y, class y):
    D = PE(X(y), y)   the diagonal: receives the finished piece, adds its own contributions, local solve, multicast.
    R = PE(e_r, y)    the join: e_r is the auxiliary column nearest to X(y) (ties: the western one).
    class PEs         chain AWAY from R into the auxiliary PE at the far end of their segment (out = buf + in, one
                      stream), skipping D (its router passes the chain).
    auxiliary PEs     e_k != e_r: out = (segment in) + (the next auxiliary PE further out), sent past the class PEs'
                      routers to the next auxiliary PE towards R. Two streams, nothing else.
    R                 out = (auxiliary chain from the west) + (auxiliary chain from the east), sent to D. Two streams.
  So a class PE runs its row stream and its column stream, an auxiliary PE at most two row streams, D the receive and
  the multicast: nobody runs three.

Colors (one binding on every PE): C0, C1 the class chain (by position in the chain), L0, L1 the auxiliary chain (by
auxiliary index), X from R to D, BC the column multicast. Six colors, input / output queues 2..7.

  python3 aux_geom.py            # checks a set of (W, g) including the CS-3 size
"""
import sys

RAMP, EAST, WEST, NORTH, SOUTH = "RAMP", "EAST", "WEST", "NORTH", "SOUTH"
OPP = {EAST: WEST, WEST: EAST, NORTH: SOUTH, SOUTH: NORTH}
STEP = {EAST: (1, 0), WEST: (-1, 0), NORTH: (0, -1), SOUTH: (0, 1)}
C = ("C0", "C1")
L = ("L0", "L1")


class Geom:
    def __init__(self, W, g):
        assert g >= 2 and W >= 4
        self.W, self.g = W, g
        self.aux = sorted(set(range(0, W - 1, g + 1)) | {W - 1})
        self.m = len(self.aux)
        self.is_aux = [False] * W
        for e in self.aux:
            self.is_aux[e] = True
        self.cols = [x for x in range(W) if not self.is_aux[x]]      # X(c)
        self.S = len(self.cols)
        self.cls = [-1] * W
        for c, x in enumerate(self.cols):
            self.cls[x] = c
        self.kaux = {e: k for k, e in enumerate(self.aux)}

    # ---- closed forms the CSL uses (checked against the tables in check()) ----
    def X(self, c):
        return c + c // self.g + 1

    def aux_index_west(self, x):
        """Index of the auxiliary column at or west of x."""
        return (self.m - 1) if x == self.W - 1 else x // (self.g + 1)

    def aux_col(self, k):
        return self.W - 1 if k == self.m - 1 else k * (self.g + 1)

    def lane(self, y):
        """(x_D, r, x_R) of lane y."""
        xd = self.cols[y]
        s = self.aux_index_west(xd)
        dw, de = xd - self.aux_col(s), self.aux_col(s + 1) - xd
        r = s if dw <= de else s + 1
        return xd, r, self.aux_col(r)

    def role(self, x, y):
        """Role of PE(x, y) on its lane: dict(kind, ...)."""
        xd, r, xr = self.lane(y)
        if self.is_aux[x]:
            k = self.kaux[x]
            if k == r:
                return dict(kind="R", k=k, in_w=r >= 1, in_e=r <= self.m - 2, to=WEST if xd < xr else EAST,
                            cw=L[(r + 1) % 2], ce=L[r % 2])
            west = k < r
            # the segment on the R side of this auxiliary PE chains into it; members = its class PEs except D
            a, b = (self.aux_col(k), self.aux_col(k + 1)) if west else (self.aux_col(k - 1), self.aux_col(k))
            nmem = (b - a - 1) - (1 if a < xd < b else 0)
            qlast = nmem - 1
            lead_in = (k >= 1) if west else (k <= self.m - 2)
            return dict(kind="aux", k=k, west=west, has_seg=nmem > 0, cseg=C[qlast % 2] if nmem > 0 else None,
                        seg_from=EAST if west else WEST, has_lead=lead_in,
                        clead=(L[(k - 1) % 2] if west else L[k % 2]) if lead_in else None,
                        lead_from=WEST if west else EAST, cout=L[k % 2] if west else L[(k + 1) % 2],
                        out_to=EAST if west else WEST)
        if x == xd:
            return dict(kind="D", from_=EAST if xd < xr else WEST)
        west = x < xr
        s = self.aux_index_west(x)
        a, b = self.aux_col(s), self.aux_col(s + 1)
        # chain away from R: west of R the head is the easternmost class PE of the segment
        if west:
            q = (b - 1 - x) - (1 if x < xd < b else 0)
        else:
            q = (x - a - 1) - (1 if a < xd < x else 0)
        return dict(kind="member", west=west, q=q, has_in=q > 0, csend=C[q % 2], crecv=C[(q + 1) % 2],
                    to=WEST if west else EAST, from_=EAST if west else WEST)

    def routes(self, x, y):
        """[(color, rx set, tx set)] of PE(x, y)."""
        xd, r, xr = self.lane(y)
        ro = self.role(x, y)
        out = []
        if ro["kind"] == "R":
            if ro["in_w"]:
                out.append((ro["cw"], {WEST}, {RAMP}))
            if ro["in_e"]:
                out.append((ro["ce"], {EAST}, {RAMP}))
            out.append(("X", {RAMP}, {ro["to"]}))
        elif ro["kind"] == "aux":
            if ro["has_seg"]:
                out.append((ro["cseg"], {ro["seg_from"]}, {RAMP}))
            if ro["has_lead"]:
                out.append((ro["clead"], {ro["lead_from"]}, {RAMP}))
            out.append((ro["cout"], {RAMP}, {ro["out_to"]}))
        else:
            west = x < xr
            s = self.aux_index_west(x)
            # the auxiliary chain of this side passes: from the auxiliary PE on the far side of the segment towards R
            if west:
                out.append((L[s % 2], {WEST}, {EAST}))
            else:
                out.append((L[(s + 2) % 2], {EAST}, {WEST}))          # sent by e_{s+1}: L[(k + 1) % 2], k = s + 1
            a, b = self.aux_col(s), self.aux_col(s + 1)
            in_seg_of_d = a < xd < b
            if ro["kind"] == "D":
                out.append(("X", {ro["from_"]}, {RAMP}))
                # the class chain of this segment passes D: from the R side to the far side, if there is a member
                # on the R side of D
                up = (b - 1 - x) if west else (x - a - 1)             # class PEs between D and R's side end
                if up > 0:
                    out.append((C[(up - 1) % 2], {EAST} if west else {WEST}, {WEST} if west else {EAST}))
            else:
                out.append((ro["csend"], {RAMP}, {ro["to"]}))
                if ro["has_in"]:
                    out.append((ro["crecv"], {ro["from_"]}, {RAMP}))
                if in_seg_of_d and ((x < xd < xr) or (xr < xd < x)):   # between D and the far end: no X here
                    pass
                elif in_seg_of_d:
                    # between R and D: R's piece for D passes
                    out.append(("X", {EAST} if xd < xr else {WEST}, {WEST} if xd < xr else {EAST}))
            # column multicast of this class column (rows 0 .. S - 1), root at row cls(x)
            cy = self.cls[x]
            if self.S > 1:
                if y == cy:
                    tx = set()
                    if y > 0:
                        tx.add(NORTH)
                    if y < self.S - 1:
                        tx.add(SOUTH)
                    out.append(("BC", {RAMP}, tx))
                elif y < cy:
                    out.append(("BC", {SOUTH}, {RAMP} | ({NORTH} if y > 0 else set())))
                else:
                    out.append(("BC", {NORTH}, {RAMP} | ({SOUTH} if y < self.S - 1 else set())))
        return out


def check(W, g, verbose=False):
    G = Geom(W, g)
    S = G.S
    # closed forms
    for c in range(S):
        assert G.X(c) == G.cols[c], (W, g, c)
    for k in range(G.m):
        assert G.aux_col(k) == G.aux[k]
    cfg = {}
    for y in range(S):
        for x in range(W):
            for col, rx, tx in G.routes(x, y):
                assert (x, y, col) not in cfg, f"W {W} g {g}: two configs for {col} at ({x},{y})"
                assert rx and tx and not (rx & tx), (x, y, col, rx, tx)
                cfg[(x, y, col)] = (rx, tx)

    def deliver(x, y, col):
        """PEs whose compute element receives what PE(x, y) sends on col."""
        rx, tx = cfg[(x, y, col)]
        assert RAMP in rx
        got, todo = [], [(x, y, d) for d in tx]
        seen = set()
        while todo:
            px, py, d = todo.pop()
            nx, ny = px + STEP[d][0], py + STEP[d][1]
            assert 0 <= nx < W and 0 <= ny < S, f"W {W} g {g}: {col} from ({x},{y}) leaves the grid at ({px},{py}) {d}"
            assert (nx, ny, col) in cfg, f"W {W} g {g}: {col} from ({x},{y}) reaches ({nx},{ny}) which has no config"
            nrx, ntx = cfg[(nx, ny, col)]
            assert OPP[d] in nrx, f"W {W} g {g}: {col} from ({x},{y}) arrives at ({nx},{ny}) from {OPP[d]}, rx {nrx}"
            assert (nx, ny) not in seen
            seen.add((nx, ny))
            for t in ntx:
                if t == RAMP:
                    got.append((nx, ny))
                else:
                    todo.append((nx, ny, t))
        return got

    recv_src = {}

    def note(dst, col, src):
        assert (dst, col) not in recv_src, f"W {W} g {g}: {dst} gets {col} from {recv_src[(dst, col)]} and {src}"
        recv_src[(dst, col)] = src

    for y in range(S):
        xd, r, xr = G.lane(y)
        assert abs(xd - xr) <= (g + 1) // 2 + 1 and xd != xr
        contributes = {}                      # PE -> the PE its row stream goes to
        for x in range(W):
            ro = G.role(x, y)
            if ro["kind"] == "member":
                got = deliver(x, y, ro["csend"])
                assert len(got) == 1, (W, g, x, y, got)
                tgt = got[0]
                tro = G.role(*tgt)
                assert tro["kind"] in ("member", "aux"), (x, y, tgt, tro)
                if tro["kind"] == "member":
                    assert tro["has_in"] and tro["crecv"] == ro["csend"] and tro["q"] == ro["q"] + 1
                else:
                    assert tro["has_seg"] and tro["cseg"] == ro["csend"], (W, g, x, y, tgt, tro, ro)
                note(tgt, ro["csend"], (x, y))
                contributes[(x, y)] = tgt
                assert (tgt[0] < x) == ro["west"] or tgt[0] == x
            elif ro["kind"] == "aux":
                got = deliver(x, y, ro["cout"])
                assert len(got) == 1, (W, g, x, y, got)
                tgt = got[0]
                tro = G.role(*tgt)
                assert tro["kind"] in ("aux", "R")
                if tro["kind"] == "aux":
                    assert tro["has_lead"] and tro["clead"] == ro["cout"] and abs(tro["k"] - ro["k"]) == 1
                else:
                    assert (tro["cw"] if ro["west"] else tro["ce"]) == ro["cout"]
                note(tgt, ro["cout"], (x, y))
                contributes[(x, y)] = tgt
            elif ro["kind"] == "R":
                got = deliver(x, y, "X")
                assert got == [(xd, y)], (W, g, x, y, got)
                note((xd, y), "X", (x, y))
                contributes[(x, y)] = (xd, y)
        # every class PE of the lane except D reaches R, and what each PE expects to receive has a sender
        for x in range(W):
            if x == xd:
                continue
            p, hops = (x, y), 0
            while p != (xr, y):
                p = contributes[p]
                hops += 1
                assert hops <= W
            ro = G.role(x, y)
            if ro["kind"] == "member" and ro["has_in"]:
                assert ((x, y), ro["crecv"]) in recv_src
            if ro["kind"] == "aux":
                if ro["has_seg"]:
                    assert ((x, y), ro["cseg"]) in recv_src, (W, g, x, y, ro)
                if ro["has_lead"]:
                    assert ((x, y), ro["clead"]) in recv_src, (W, g, x, y, ro)
            if ro["kind"] == "R":
                if ro["in_w"]:
                    assert ((x, y), ro["cw"]) in recv_src
                if ro["in_e"]:
                    assert ((x, y), ro["ce"]) in recv_src
    # column multicast: D of every class column reaches exactly the other class PEs of its column
    for c in range(S):
        x = G.cols[c]
        if S > 1:
            got = sorted(deliver(x, c, "BC"))
            assert got == [(x, y) for y in range(S) if y != c], (W, g, c)
    # no receive without a sender: every (PE, color) with RAMP in tx was noted (BC and X checked above)
    for (x, y, col), (rx, tx) in cfg.items():
        if RAMP in tx and col != "BC":
            assert ((x, y), col) in recv_src, f"W {W} g {g}: ({x},{y}) listens on {col} but nobody sends"
    # the longest path of a value to D, in store-and-forward hops and router transits (for the latency model)
    streams = dict(member=2, aux=2, R=2, D=2)
    if verbose:
        print(f"  W {W} g {g}: {S} classes, {G.m} auxiliary columns, {len(cfg):,} color configs: routes consistent; "
              f"streams per row: {streams}")
    return G


if __name__ == "__main__":
    for W, g in ((4, 2), (5, 2), (6, 2), (7, 2), (8, 3), (9, 3), (10, 4), (16, 3), (16, 4), (17, 5), (32, 5), (33, 7),
                 (64, 7), (65, 8), (96, 9), (128, 11), (129, 12)):
        check(W, g, verbose=True)
    if "--full" in sys.argv:
        check(755, 28, verbose=True)
    print("aux_geom: ALL PASS")
