"""Build exact diploid moments for the binary genotype table in bounded, even haplotype blocks.

The exported table represents an absent allele as zero. It has no separate missing-call
channel. This reference is specific to that representation until source missingness is known.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
import zipfile

import numpy as np

from prepare_gwas_inputs import hash_array, save_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "testing"))
from prepare_direct_tiles import BinaryCSR


def prepare(source, control, output, seed=0, max_entries=10000000, mib_per_s=None):
    if output.exists():
        raise FileExistsError(output)
    if max_entries < 1 or (mib_per_s is not None and mib_per_s <= 0):
        raise ValueError("block and bandwidth limits must be positive")
    with np.load(control, allow_pickle=False) as z:
        if z["direction"].item() != "up":
            raise ValueError("expected a matched UP control")
        mut, hap = z["mut_node_new"], z["sample_new_ids"]
        codes, expected = z["vectors"][0], z["expected"][0]
    start = perf_counter()
    with source.open("rb") as raw, zipfile.ZipFile(source) as archive:
        csr = BinaryCSR(raw, archive)
        h, m = csr.shape
        if (h % 2 or h < 6 or h > np.iinfo(np.int32).max//2 or len(mut) != m or len(hap) != h
                or codes.shape != (h,) or expected.shape != (m,) or not (codes.min() < 0 < codes.max())):
            raise ValueError("invalid diploid table dimensions or ordering control")
        y = np.random.default_rng(seed).standard_normal(h//2).astype(np.float32)
        weights = np.column_stack([np.repeat(y.astype(np.float64), 2), codes.astype(np.float64)])
        counts, homo = np.zeros(m, np.int32), np.zeros(m, np.int32)
        products = np.zeros((m, 2), np.float64)
        pairs = csr.indptr[::2]
        first = 0
        while first < h//2:
            last = min(h//2, max(first+1, int(np.searchsorted(pairs, pairs[first]+max_entries, side="right")-1)))
            extent = max(1, int(pairs[last]-pairs[first]))
            for row, block in csr.blocks(2*first, 2*last, extent):
                if row != 2*first or block.shape[0] != 2*(last-first):
                    raise ValueError("CSR reader split a diploid pair")
                dosage = block[::2] + block[1::2]
                homo += np.bincount(dosage.indices[dosage.data == 2], minlength=m).astype(np.int32)
                counts += np.bincount(block.indices, minlength=m).astype(np.int32)
                products += block.T @ weights[2*first:2*last]
            if mib_per_s:
                delay = csr.bytes_read / (mib_per_s * 2**20) - (perf_counter()-start)
                if delay > 0:
                    sleep(delay)
            first = last
        if not np.array_equal(products[:, 1], expected):
            raise ValueError("signed explicit product disagrees with the verified UP control")
        squares = counts + 2*homo
        cross = np.ascontiguousarray(products[:, 0])
        report = dict(source="binary CSR", missingness="absent entries treated as zero", individuals=h//2,
                      haplotypes=h, variants=m, nnz=csr.nnz, seed=seed, bytes_read=csr.bytes_read,
                      read_and_accumulate_s=perf_counter()-start, input_rate_cap_mib_s=mib_per_s,
                      crc={k: f"{archive.getinfo(k+'.npy').CRC:08x}" for k in csr.members},
                      phenotype_sha256=hash_array(y), control_sha256=hash_array(expected),
                      counts_sha256=hash_array(counts), squares_sha256=hash_array(squares), cross_sha256=hash_array(cross),
                      variants_with_homozygotes=int(np.count_nonzero(homo)))
    save_bundle(output, mut, hap, y, counts, squares, cross, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("verified_query", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--max-entries", default=10000000, type=int, help="target entries per block, rounded to person boundaries")
    p.add_argument("--mib-per-s", type=float, help="cap average input read rate on shared storage")
    a = p.parse_args()
    print("GWAS_TABLE_REFERENCE", json.dumps(prepare(a.source, a.verified_query, a.output, a.seed, a.max_entries, a.mib_per_s)))
