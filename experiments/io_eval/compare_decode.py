"""Matched host-only measurements on two real tiles; pass the prior run directory and a rebuilt library."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "testing"))
from native_word_encoder import NativeEncoder
from pack_direct_tile import Geometry, packed_bands
from stage_binary_csr import StagedBinaryCSR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    report = json.loads((args.run / "scan1_parallel/scan.json").read_text())
    assert report["complete"] and report["observed_nnz"] == 65_107_933_981
    manifest = args.run / "encoded1_shards/csr-index.json"
    encoder = NativeEncoder(args.library)
    decoders = {"numpy": None, "native": encoder.column_decoder()}
    nr, nc = report["tile_shape"]
    rows, cols = report["source_shape"]
    ranked = sorted((v, i, j) for i, row in enumerate(report["gv"]["tile_nnz"])
                    for j, v in enumerate(row) if (j + 1) * nc <= cols)
    for direction in ("gtw", "gv"):
        params = json.loads((args.run / f"full1_{direction}/artifact_path.json").read_text())["params"]
        geometry = Geometry(*(int(params[k]) for k in
                            ("W", "H", "rows_per_PE", "cols_per_PE", "row_bits", "max_words", "max_nnz")))
        for category, (nnz, i, j) in (("median", ranked[len(ranked)//2]), ("maximum", ranked[-1])):
            signature = None
            for pair in range(args.pairs):
                for mode in (("numpy", "native") if pair % 2 == 0 else ("native", "numpy")):
                    source = StagedBinaryCSR(manifest, decoders[mode])
                    digest = hashlib.sha256()
                    check = 0.
                    entries = words = 0
                    start = time.perf_counter()
                    for x, y, w, h, planes, count in packed_bands(
                            source, i*nr, min(rows,(i+1)*nr), j*nc, (j+1)*nc, direction,
                            geometry, 256*2**20, prefetch=4, encoder=encoder):
                        before = time.perf_counter()
                        payload = memoryview(planes[:1 + (int(planes[0].max()) + 1)//2]).cast("B")
                        digest.update(payload)
                        words += len(payload)//4
                        entries += count
                        check += time.perf_counter() - before
                    total = time.perf_counter() - start
                    actual = (digest.hexdigest(), words, entries)
                    assert entries == nnz and (signature is None or signature == actual)
                    signature = actual
                    print(json.dumps(dict(direction=direction,category=category,tile=[i,j],pair=pair,
                        mode=mode,seconds=total,hash_seconds=check,words=words,nnz=nnz,
                        sha256=actual[0])), flush=True)


if __name__ == "__main__":
    main()
