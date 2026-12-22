#!/bin/bash
# cohort_mac.sh <1M chr1 .grg> <out dir> <haplotypes...>: Mac (pygrgl) side of the cohort sweep (paper, eval-cohort:
# chr1 at 100k, 200k, 400k, 700k and 1M haplotypes; the smaller GRGs by subsetting).
# For each count n: the first n haplotypes of the 1M GRG (pygrgl.save_subset, direction UP, the sample nodes in
# their order: the nodes and mutations no kept sample reaches are dropped; 2 haplotypes per individual, n even)
#   -> <out>/chr1_c<n>.grg, then grg_to_adj.py (-> _A.npz, _cutoffs.npy, _meta.npz) and grg_rhs.py --check (our A's
#      float64 solve against pygrgl's own traversal at every node), as studies/g500k/convert_mac.sh.
# A subset is NOT the GRG a builder would make for that cohort (its hierarchy was chosen for 1M samples): the 400k
# subset is the control against the native 400k GRG (chr1.merged.igd.final.grg) for that difference.
# Logs <out>/logs/c<n>.log; a count with a DONE marker is skipped. One at a time (18 GB Mac).
set -u -o pipefail
SRC=$1; O=$2; shift 2
T=$(cd "$(dirname "$0")/../../.." && pwd)        # trsv/
mkdir -p "$O/logs"
for n in "$@"; do
  p=$O/chr1_c$n; L=$O/logs/c$n.log
  [[ -f $p.DONE ]] && { echo "c$n: done already"; continue; }
  t0=$(date +%s)
  { echo "c$n $(date -u +%FT%TZ) from $SRC"
    if [[ ! -f $p.grg ]]; then
      /usr/bin/time -l python3 -u - "$SRC" "$p.grg" "$n" <<'EOF' || exit 1
import sys, time
import pygrgl
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
t0 = time.perf_counter()
g = pygrgl.load_immutable_grg(src, True)        # a sample filter needs the up edges (twice the RAM, slower load)
print(f"loaded {src}: {g.num_samples:,} samples, {g.num_nodes:,} nodes, {g.num_edges:,} edges, "
      f"{g.num_mutations:,} mutations ({time.perf_counter() - t0:.0f} s)", flush=True)
assert n % 2 == 0 and n <= g.num_samples
s = list(g.get_sample_nodes())
assert s[:n] == list(range(n)), "sample nodes are not 0 .. n-1"
ok = pygrgl.save_subset(g, out, pygrgl.TraversalDirection.UP, s[:n], g.bp_range)
assert ok, "save_subset wrote nothing"
del g
h = pygrgl.load_immutable_grg(out)
print(f"subset {out}: {h.num_samples:,} samples, {h.num_nodes:,} nodes, {h.num_edges:,} edges, "
      f"{h.num_mutations:,} mutations ({time.perf_counter() - t0:.0f} s)")
assert h.num_samples == n
EOF
    fi
    /usr/bin/time -l python3 -u "$T/grg_to_adj.py" "$p.grg" --out "$p" &&
    /usr/bin/time -l python3 -u "$T/grg_rhs.py" "$p.grg" --prefix "$p" --check; } > "$L" 2>&1
  rc=$?
  [[ $rc == 0 ]] && touch "$p.DONE"
  echo "c$n exit $rc in $(( $(date +%s) - t0 )) s: $(grep -h '^subset\|PASS\|FAIL' "$L" | tr '\n' ' ' | cut -c1-240)"
done
