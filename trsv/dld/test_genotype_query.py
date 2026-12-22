"""Check standalone genotype queries end to end through the planner and solve emulator (no SDK)."""
import numpy as np
from scipy import sparse

import dld_io
from dld_matrix import down_system
from dld_plan import classes_for, rounds_for, plan_dld, build_buffers, emulate, aux_cols, aux_width, aux_expand
from dld_io import DevIO
from down_query import GroupedPack, query_layout


def physical_cube(plan, io, name, flat, length, columns):
    if columns is not None:
        flat = aux_expand(name, flat, length, plan.S, columns, io.W)
    cube = flat.reshape(length, io.W, plan.S)
    return cube.transpose(0, 2, 1) if io.turned else cube


def region(cube, rect, order):
    x, y, w, h = rect
    block = cube[:, x:x+w, y:y+h]
    return (block if order == "col" else block.transpose(2, 1, 0)).flatten()


def check(down, geometry, order, use_native):
    # Node 3 combines samples 0 and 1, node 4 carries sample 2, node 5 combines both. Mutation 3 is unmapped.
    parents = sparse.csr_matrix((np.ones(5), ([3, 3, 4, 5, 5], [0, 1, 2, 3, 4])), shape=(6, 6))
    mut = np.array([5, 3, 3, -1, 4])
    hap = np.array([2, 0, 1])
    genotype = np.array([[1, 0, 0, 0, 1], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]], dtype=np.float64)
    up = dict(N=parents, K=6, height=np.array([0, 0, 0, 1, 1, 2]), valued=False, kind="grg binary",
              y_rows=np.isin(np.arange(6), mut))
    system = down_system(up) if down else up
    N, h = system["N"], system["height"]
    S, chunk = 4, 16
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    plan = plan_dld(N, pi, rnd, S, chunk, valued=False, y_rows=system["y_rows"],
                    b_rows=system.get("b_rows", np.diff(N.indptr) == 0), x_homes="balanced", y_homes="balanced")
    W = S if geometry == "square" else aux_width(S, 2)
    columns = None if geometry == "square" else aux_cols(W, 2)
    io = DevIO(plan, W, columns, geometry == "turned", order=order, y_parts=2)
    late = DevIO(plan, W, columns, geometry == "turned", order=order, y_parts=2, prepare_output_orders=False)
    slots, gather = query_layout(plan, late, mut.astype(np.int16), hap.astype(np.uint64), down)
    assert "_device_outputs" not in vars(late) and "_natural_outputs" not in vars(late)
    for actual, expected in zip((slots, gather), query_layout(plan, io, mut, hap, down)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(late.y_rows_nat, io.y_rows_nat)
    np.testing.assert_array_equal(late.y_src_nat, io.y_src_nat)
    assert "_device_outputs" not in vars(late)
    np.testing.assert_array_equal(late.y_src_dev, io.y_src_dev)
    np.testing.assert_array_equal(late.y_rows_dev, io.y_rows_dev)
    vin = np.array([5, 8, -16, 9, -4] if down else [9, -5, 3], dtype=np.float32)
    inputs = [vin, np.zeros_like(vin), -vin]
    packers = [GroupedPack(slots, io.x_words)] if down and use_native else []
    if packers and hasattr(dld_io._LIB, "io_sum_groups_i32_f32"):
        packers.append(GroupedPack(slots, io.x_words, compact=True))
    xbuf = io.new_x()
    table_only = build_buffers(plan, None)
    assert "x_local" not in table_only
    for vector in inputs:
        b = np.zeros(plan.K, dtype=np.float32)
        if down:
            np.add.at(b, plan.K-1-mut[mut >= 0], vector[mut >= 0])
            packed = np.bincount(slots, weights=vector, minlength=io.x_words+1)[:io.x_words].astype(np.float32)
            for grouped in packers:
                grouped.pack(vector, xbuf)
                np.testing.assert_array_equal(xbuf, packed)
        else:
            b[hap] = vector
            dld_io.par_scatter(xbuf, slots, vector)
            packed = xbuf
        bufs = build_buffers(plan, b)
        xc = physical_cube(plan, io, "x_local", *bufs["x_local"], columns)
        np.testing.assert_array_equal(packed, region(xc, io.xr, order))
        # Leave every unused input slot poisoned. Copy only the homes the
        # real query transfer supplies, then solve from the matrix-only setup.
        poison = np.full((plan.MAX_X, plan.n_pes), np.nan, dtype=np.float32)
        poison[plan.x_idx[io.x_rows], plan.x_pe[io.x_rows]] = b[io.x_rows]
        from_tables = dict(table_only, x_local=(poison.ravel(), plan.MAX_X))
        np.testing.assert_array_equal(emulate(plan, from_tables), emulate(plan, bufs))
        y = emulate(plan, bufs)
        yc = physical_cube(plan, io, "y_local", y, plan.MAX_Y, columns)
        x0, y0, w, hh = io.yr
        parts = [region(yc, (x0+dx, y0, wp, hh), order) for dx, wp, _ in io.y_parts]
        raw = np.concatenate([*parts, np.zeros(1)])
        np.testing.assert_array_equal(raw[gather], (genotype if down else genotype.T) @ vector)


def check_native_grouping():
    rng = np.random.default_rng(2024)
    for size, words in ((0, 5), (2, 0), (12, 23), (125_000, 100_003)):
        slots = rng.integers(0, words + 1, size=size, dtype=np.int64)
        if size > 3:
            slots[:4] = 0
        original = GroupedPack(slots, words, use_buckets=False)
        for small in (False, True):
            packer = GroupedPack(slots, words, compact=small)
            np.testing.assert_array_equal(original.indices, packer.indices)
            np.testing.assert_array_equal(original.offsets, packer.offsets)
            for zero in (False, True):
                v = rng.standard_normal(size).astype(np.float32)
                if size > 3:
                    v[:4] = [2.0**70, 1, -2.0**70, 2]
                if zero:
                    v.fill(0)
                ref = np.bincount(slots, weights=v, minlength=words+1)[:words].astype(np.float32)
                out = np.full(words, np.nan, dtype=np.float32)
                packer.pack(v, out)
                np.testing.assert_array_equal(out.view(np.uint32), ref.view(np.uint32))
    for bad, words in ((np.array([-1]), 1), (np.array([2]), 1), (np.array([1]), 2**31)):
        with np.testing.assert_raises(ValueError):
            GroupedPack(bad, words, compact=True)


if __name__ == "__main__":
    native = dld_io.load_native()
    if native and hasattr(dld_io._LIB, "io_sum_groups_i32_f32"):
        check_native_grouping()
    for down in (True, False):
        for geometry in ("square", "aux", "turned"):
            for order in ("row", "col"):
                check(down, geometry, order, native)
    print(f"PASS: 36 standalone GRG products, 2 directions, 3 layouts, 2 orders, grouped native packing={native}")
