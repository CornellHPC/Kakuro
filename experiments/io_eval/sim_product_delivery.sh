#!/usr/bin/env bash
# From the Neocortex SDK environment: bash sim_product_delivery.sh <fresh personal directory>
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir "${1:?choose a new output directory}"
cd "$1"
root=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir direct down up
python - <<'PY'
import numpy as np
from scipy import sparse
# Child rows, parent columns. Variants 1 and 2 share a node; variant 3 is unmapped.
rows = [3, 3, 4, 5, 5]
cols = [0, 1, 2, 3, 4]
a = sparse.csr_matrix((np.ones(5), (rows, cols)), shape=(6, 6))
sparse.save_npz('A.npz', a)
np.save('cutoffs.npy', [0, 3, 5, 6])
mut, hap = np.array([5, 3, 3, -1, 4]), np.array([2, 0, 1])
np.save('outputs.npy', mut)
g = np.array([[1,0,0,0,1], [1,1,1,0,0], [1,1,1,0,0]], dtype=np.uint8)
sparse.save_npz('genotypes.npz', sparse.csr_matrix(g), compressed=False)
sparse.save_npz('capacity.npz', sparse.csr_matrix(np.ones((4,4),dtype=np.uint8)))
for graph, op, matrix, first, last in [
        ('down','gv',g,[5,8,-16,9,-4],[-2,4,9,7,8]),
        ('up','gtw',g.T,[9,-5,3],[-7,8,1])]:
    v = np.array([first, np.zeros(len(first)), last], dtype=np.float32)
    ref = v.astype(np.float64) @ matrix.T
    np.savez(graph+'.npz', vectors=v, expected=ref, mut_node_new=mut, sample_new_ids=hap, direction=graph)
    np.save(op+'-inputs.npy',v)
    np.save(op+'-expected.npy',ref)
PY
python "$repo/testing/stage_binary_csr.py" pack genotypes.npz staged --byte-limit 1000000 --shard-width 4 --verify
python - <<'PY'
from pathlib import Path
import hashlib,json
manifest = json.loads(Path("staged/csr-index.json").read_text())
scan = dict(source=str(Path("genotypes.npz").resolve()), complete=True, observed_nnz=8, source_shape=[3,5], tile_shape=[4,4],
            grid_WH=[2,2], source_member_crc32=manifest['source_member_crc32'])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for op in ('gv','gtw'):
    scan[op] = dict(tile_nnz=[[7,1]], reference=dict(input_sha256=digest(Path(op+'-inputs.npy')),
                                                     output_sha256=digest(Path(op+'-expected.npy'))))
Path("scan.json").write_text(json.dumps(scan))
PY
(
    cd direct
    python -u "$repo/testing/compile.py" --W 2 --H 2 --file "$root/capacity.npz" --packed --x-bands 2 --channels 1 --sim > compile.log 2>&1
    for op in gv gtw; do
        python -u "$repo/testing/launch_direct_tiled.py" --direction "$op" --mode trim-prefetch --rhs-batches 1 3 \
            --scan ../scan.json --source ../staged/csr-index.json --inputs "../$op-inputs.npy" --expected "../$op-expected.npy" \
            --output "$root/$op.npy" > "$op.log" 2>&1
        grep '^PRODUCT_DELIVERY ' "$op.log"
    done
)
for graph in down up; do
    (
        cd "$graph"
        extra=()
        if [[ "$graph" == down ]]; then extra=(--down); fi
        python -u "$repo/trsv/dld/compile_dld.py" --sim --S 4 --file "$root/A.npz" --cutoffs "$root/cutoffs.npy" \
            --outputs "$root/outputs.npy" --b-sources --chunk 32 "${extra[@]}" > compile.log 2>&1
        python -u "$repo/trsv/dld/launch_dld.py" --mem-gb 4 --solves 3 "--$graph-queries" "$root/$graph.npz" \
            --query-output "$root/$graph.npy" > worker.log 2>&1
        grep '^PRODUCT_DELIVERY ' worker.log
    )
done
python - <<'PY'
import numpy as np
for op, graph in [('gv','down'),('gtw','up')]:
    direct, query, ref = (np.load(name+'.npy') for name in (op,graph,op+'-expected'))
    assert direct.dtype == query.dtype == np.float32 and direct.shape == query.shape == ref.shape
    np.testing.assert_array_equal(direct, ref)
    np.testing.assert_array_equal(query, ref)
    print(f'PRODUCT_PARITY {op} {graph} shape={query.shape} exact=True')
PY

# Consume the Zstandard copy with only the zlib provenance manifest available.
(
    cd direct
    src="$repo/testing"
    python "$src/archive_direct_bands.py" --source ../staged/csr-index.json --scan ../scan.json \
        --build artifact_path.json --out zlib --direction gtw --byte-limit 1000000 > pack.log
    python "$src/transcode_direct_bands.py" zlib/bands.json zstd --byte-limit 1000000 > transcode.log
    mkdir provenance
    cp zlib/bands.json provenance/bands.json
    python -u "$src/launch_direct_tiled.py" --direction gtw --mode trim-zstd-prefetch \
        --source provenance/bands.json --zstd-source zstd/bands.json --scan ../scan.json \
        --inputs ../gtw-inputs.npy --expected ../gtw-expected.npy --output zstd.npy > zstd.log 2>&1
    python - <<'PY'
from pathlib import Path
import numpy as np
names=[line.split()[1] for line in Path('zstd.log').read_text().splitlines() if line.startswith('DIRECT_STAGE ')]
assert 'bands.json' in names and 'zstd-bands.json' in names
assert any(name.startswith('spmv-zstd-bands-') for name in names)
assert not any(name.startswith('spmv-bands-') for name in names)
np.testing.assert_array_equal(np.load('zstd.npy'), np.load('../gtw-expected.npy'))
print('ZSTD_DELIVERY_OK original_payloads=0 expected_outputs=15 exact=True')
PY
)

# Build the desired codec directly, then run with only that manifest and its parts.
(
    cd direct
    for op in gv gtw; do
        python "$repo/testing/archive_direct_bands.py" --source ../staged/csr-index.json --scan ../scan.json \
            --build artifact_path.json --out "direct-zstd-$op" --codec zstd --direction "$op" --byte-limit 1000000
        python -u "$repo/testing/launch_direct_tiled.py" --direction "$op" --mode trim-zstd-prefetch \
            --source "direct-zstd-$op/bands.json" --scan ../scan.json --inputs "../$op-inputs.npy" \
            --expected "../$op-expected.npy" --output "direct-zstd-$op.npy" > "direct-zstd-$op.log" 2>&1
        cmp "direct-zstd-$op.npy" "../$op.npy"
    done
    cmp direct-zstd-gtw/spmv-zstd-bands-0000.bin zstd/spmv-zstd-bands-0000.bin
    echo 'DIRECT_ZSTD_OK two directions, same products and transpose frames'
)
