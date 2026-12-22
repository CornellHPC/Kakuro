#!/usr/bin/env bash
# Run inside the Cerebras SDK container from a fresh scratch directory.
set -euo pipefail
experiment=${1:-decoder}
case "$experiment" in decoder|--tile-reuse|--archive-native|--cross-tile) ;; *) echo "use decoder, --tile-reuse, --archive-native or --cross-tile" >&2; exit 2 ;; esac
repo=$(cd "$(dirname "$0")/../.." && pwd)
export CSLC=$(command -v cslc)
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
gcc -O3 -shared -fPIC "$repo/testing/native_pack.c" -o native.so
python - "$experiment" <<'PY'
from pathlib import Path
import json,sys
import numpy as np
from scipy import sparse
rng = np.random.default_rng(23)
a = (rng.random((13, 15)) < 0.28).astype(np.uint8)
sparse.save_npz('matrix.npz', sparse.csr_matrix(a), compressed=False)
# Same tile counts, different carriers in the first two haplotypes.
swapped = a.copy()
swapped[[0, 1]] = a[[1, 0]]
assert not np.array_equal(a, swapped)
sparse.save_npz('swapped.npz', sparse.csr_matrix(swapped), compressed=False)
sparse.save_npz('capacity.npz', sparse.csr_matrix(np.ones((8,8),dtype=np.uint8)))
counts = [[int(a[i:i+8,j:j+8].sum()) for j in range(0,15,8)] for i in range(0,13,8)]
scan = dict(complete=True, observed_nnz=int(a.sum()), source_shape=list(a.shape),
            tile_shape=[8,8], grid_WH=[4,3], gv=dict(tile_nnz=counts), gtw=dict(tile_nnz=counts))
Path('scan.json').write_text(json.dumps(scan))
for name, mat in [('gv',a),('gtw',a.T)]:
    v = rng.integers(-4,5,size=mat.shape[1],dtype=np.int8)
    other = -v if sys.argv[1] == 'decoder' else np.random.default_rng(91).integers(-7, 8, size=v.size, dtype=v.dtype)
    v = np.stack((v, np.zeros_like(v), other))
    np.save(name+'-input.npy',v)
    np.save(name+'-ref.npy',v.astype(np.float64)@mat.T)
PY
python "$repo/testing/stage_binary_csr.py" pack matrix.npz staged --byte-limit 1000000 --shard-width 8 --verify
compile_flags=(--W 4 --H 3 --file capacity.npz --packed --x-bands 2 --local)
if [[ -n ${CS_MEMCPY_IDS:-} ]]; then
    compile_flags+=(--memcpy-ids "$CS_MEMCPY_IDS")
fi
python "$repo/testing/compile.py" "${compile_flags[@]}"
python - <<'PY'
import json
from pathlib import Path
path = Path("scan.json")
scan = json.loads(path.read_text())
scan["source_member_crc32"] = json.loads(Path("staged/csr-index.json").read_text())["source_member_crc32"]
path.write_text(json.dumps(scan))
PY
if python "$repo/testing/run_direct_tiled.py" --direction gv --source swapped.npz --scan scan.json \
        --inputs gv-input.npy --mode trim --apply --output wrong.npy > wrong-source.log 2>&1; then
    echo "worker accepted a same-shape table from another scan" >&2
    exit 1
fi
grep -Fq 'original CSR member CRCs differ' wrong-source.log
test ! -e wrong.npy
for op in gv gtw; do
    if [[ "$experiment" == --cross-tile ]]; then
        codec=zlib
        if [[ "$op" == gtw ]]; then codec=zstd; fi
        python "$repo/testing/archive_direct_bands.py" --source staged/csr-index.json --scan scan.json \
            --build artifact_path.json --out "$op-archive" --direction "$op" --codec "$codec" --byte-limit 1000000
        python "$repo/testing/run_direct_tiled.py" --direction "$op" --source "$op-archive/bands.json" \
            --mode trim-prefetch trim-cross-tile-prefetch --prefetch 2 --rounds 2 --scan scan.json \
            --inputs "$op-input.npy" --expected "$op-ref.npy" --output "$op.npy" | tee "$op.log"
        python "$repo/testing/run_direct_tiled.py" --direction "$op" --source "$op-archive/bands.json" \
            --mode trim-cross-tile-prefetch --prefetch 2 --apply --rhs-batches 2 --scan scan.json \
            --inputs "$op-input.npy" --output "$op-apply.npy" | tee "$op-apply.log"
        python - "$op" <<'PYTHON'
import json, sys
from pathlib import Path
import numpy as np
op = sys.argv[1]
rows = [json.loads(s.split(" ", 1)[1]) for s in Path(op+".log").read_text().splitlines()
        if s.startswith("DIRECT_PRODUCT ")]
assert len(rows) == 12
for rep in range(6):
    control, trial = sorted((r for r in rows if r["rep"] == rep), key=lambda r: r["mode"], reverse=True)
    assert [control["mode"], trial["mode"]] == ["trim-prefetch", "trim-cross-tile-prefetch"]
    assert all(control[k] == trial[k] for k in ("archive_format", "vector", "nnz", "a_bytes", "landing_bytes", "x_bytes", "y_bytes"))
    assert control["vector"] == trial["vector"] == rep % 3
    assert control["max_abs"] == trial["max_abs"] == 0
np.testing.assert_array_equal(np.load(op+".npy"), np.load(op+"-ref.npy"))
assert Path(op+"-apply.npy").read_bytes() == Path(op+".npy").read_bytes()
groups = [json.loads(line.split(" ", 1)[1]) for line in Path(op+"-apply.log").read_text().splitlines()
          if line.startswith("DIRECT_APPLY ")]
assert [r["vectors"] for r in groups] == [[0, 1], [2]]
assert all(r["a_bytes"] == rows[0]["a_bytes"] and r["landing_bytes"] == rows[0]["landing_bytes"] for r in groups)
print("PASS cross-tile archive reads, matched replay and fresh batches:", op)
PYTHON
        continue
    fi
    if [[ "$experiment" == --archive-native ]]; then
        python "$repo/testing/archive_direct_bands.py" --source staged/csr-index.json --scan scan.json \
            --build artifact_path.json --out "$op-archive" --direction "$op" --codec zstd \
            --native-library ./native.so --byte-limit 1000000
        python "$repo/testing/run_direct_tiled.py" --direction "$op" --source "$op-archive/bands.json" \
            --mode trim-zstd-prefetch --scan scan.json --inputs "$op-input.npy" --apply --rhs-batches 2 \
            --output "$op.npy" | tee "$op.log"
        python - "$op" <<'PY'
import sys, numpy as np
op = sys.argv[1]
assert np.linalg.matrix_rank(np.load(op + '-input.npy')) == 2
np.testing.assert_array_equal(np.load(op + '.npy'), np.load(op + '-ref.npy'))
print("PASS native archive, independent signed and zero products:", op)
PY
        continue
    fi
    args=(--mode trim-native-prefetch trim-native-decode-prefetch)
    if [[ "$experiment" == --tile-reuse ]]; then
        args=(--mode trim-prefetch --rhs-batches 1 2 3 --rounds 2 --output "$op.npy")
    fi
    python "$repo/testing/run_direct_tiled.py" --direction "$op" --source staged/csr-index.json \
        --scan scan.json --inputs "$op-input.npy" --expected "$op-ref.npy" --native-library ./native.so \
        "${args[@]}" | tee "$op.log"
    if [[ "$experiment" == --tile-reuse ]]; then
        python "$repo/experiments/io_eval/audit_rhs.py" "$op.log"
        python - "$op" <<'PY'
import sys,numpy as np
op=sys.argv[1]
assert np.linalg.matrix_rank(np.load(op+'-input.npy')) == 2
np.testing.assert_array_equal(np.load(op+'.npy'),np.load(op+'-ref.npy'))
PY
    fi
done
