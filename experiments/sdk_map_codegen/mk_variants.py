"""mk_variants.py: write SpMV pe_program.csl variants of the @map scatter (kernel-only timing test).
Each packed variant packs rc[k] from row_indices/col_indices on the PE BEFORE start_timer, so the timed region is
the @map alone, exactly as in the base kernel. Host and driver unchanged."""
import re, sys, os

base = open(sys.argv[1]).read()
out = sys.argv[2]

PACK = """
var rc_indices = @zeros([max_nnz]u32);
fn pack_rc() void {
  const n: u16 = @as(u16, nnz_count[0]);
  var k: u16 = 0;
  while (k < n) : (k += 1) {
    const r: u32 = @bitcast(u32, row_indices[k]);
    const c: u32 = @bitcast(u32, col_indices[k]);
    rc_indices[k] = (r * SCALE) | ((c * SCALE) << 16);
  }
}
"""

LOCAL = """fn local_spmv() void {
  const n = nnz_count[0];
  if (n == 0) return;
  const rc_dsd = @get_dsd(mem1d_dsd, .{ .tensor_access = |k|{max_nnz} -> rc_indices[k] });
  @map(spmv_scatter, @set_dsd_length(rc_dsd, @as(u16, n)), &y_partial, &x_chunk);
}
"""

SCAT = {
    "pkelem": ("1", """fn spmv_scatter(rc: u32, y: [*]f32, x: [*]f32) void {
  y[@as(u16, rc & 0xffff)] += x[@as(u16, rc >> 16)];
}
"""),
    "pkbyte": ("4", """fn spmv_scatter(rc: u32, y: [*]f32, x: [*]f32) void {
  const yb = @ptrcast([*]u8, y);
  const xb = @ptrcast([*]u8, x);
  @ptrcast(*f32, &yb[@as(u16, rc & 0xffff)]).* +=
      @ptrcast(*f32, &xb[@as(u16, rc >> 16)]).*;
}
"""),
    "pkword": ("2", """fn spmv_scatter(rc: u32, y: [*]f32, x: [*]f32) void {
  const yw = @ptrcast([*]u16, y);
  const xw = @ptrcast([*]u16, x);
  @ptrcast(*f32, &yw[@as(u16, rc & 0xffff)]).* +=
      @ptrcast(*f32, &xw[@as(u16, rc >> 16)]).*;
}
"""),
}

for name, (scale, scat) in SCAT.items():
    s = base
    s, n1 = re.subn(r"fn spmv_scatter\(.*?\n}\n", lambda m: PACK.replace("SCALE", scale) + scat, s, count=1, flags=re.S)
    s, n2 = re.subn(r"fn local_spmv\(\) void \{.*?\n}\n", lambda m: LOCAL, s, count=1, flags=re.S)
    s, n3 = re.subn(r"fn spmv_compute\(\) void \{\n  start_timer\(\);", "fn spmv_compute() void {\n  pack_rc();\n  start_timer();", s, count=1)
    assert (n1, n2, n3) == (1, 1, 1), (name, n1, n2, n3)
    open(os.path.join(out, f"pe_{name}.csl"), "w").write(s)
    print("wrote", name)
