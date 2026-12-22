"""End-to-end original-genotype PCA audit on a small graph with shared variants."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np
from scipy import sparse

from check_pca_genotypes import check_components, original_products, prepare
from prepare_direct_tiles import sha256


class TestGenotypePca(unittest.TestCase):
    def test_contrasts_and_returned_coordinates(self):
        with TemporaryDirectory() as tmp:
            self.compare(Path(tmp))

    def compare(self, root):
        rng = np.random.default_rng(725)
        n, k = 64, 100
        base = (rng.random((n, k)) < rng.uniform(.01, .6, k)).astype(np.uint8)
        base[:, 0] = 1
        nodes = np.r_[np.arange(k), np.arange(20)]
        G = base[:, nodes]
        A = sparse.bmat([[sparse.csr_matrix((n, n)), None],
                         [sparse.csr_matrix(base.T), sparse.csr_matrix((k, k))]], format="csr")
        sparse.save_npz(root / "A.npz", A, compressed=False)
        sparse.save_npz(root / "G.npz", sparse.csr_matrix(G), compressed=False)
        selectors = dict(sample_new_ids=np.arange(n), mut_node_new=nodes + n)
        counts = np.r_[np.ones(n), base.sum(axis=0)]
        np.savez(root / "original_rhs.npz", **selectors, labels=["ones"], w=np.ones((1, n)), y_grg=counts[None])
        np.savez(root / "original_meta.npz", **selectors, level_sizes=[n, k])
        signed = rng.integers(-3, 4, (3, n), dtype=np.int8)
        signed[1] = 0
        np.save(root / "gtw_inputs.npy", signed)
        np.save(root / "gtw_fp64.npy", signed.astype(float) @ G)
        with zipfile.ZipFile(root / "G.npz") as z:
            crc = {s: f"{z.getinfo(s+'.npy').CRC:08x}" for s in ("data", "indices", "indptr")}
        ref = dict(input_sha256=sha256(root / "gtw_inputs.npy"), output_sha256=sha256(root / "gtw_fp64.npy"))
        scan = dict(complete=True, source_shape=list(G.shape), rows_scanned=n, cols_scanned=G.shape[1],
                    source=str(root / "G.npz"), source_member_crc32=crc, gtw=dict(reference=ref))
        (root / "scan.json").write_text(json.dumps(scan))
        oracle = root / "oracle.npz"
        prepare(root, root / "original", root / "prepared.npz")
        original_products(root / "A.npz", root / "prepared.npz", oracle)
        freq = G.mean(axis=0)
        weight = np.zeros_like(freq)
        keep = (freq > 0) & (freq < 1)
        weight[keep] = 1 / (2 * freq[keep] * (1 - freq[keep]))
        X = G - freq
        K = (X * weight) @ X.T
        with np.load(oracle) as o:
            a, b = o["pairs"].T
            np.testing.assert_allclose(o["products"], K[:, a] - K[:, b], rtol=1e-12, atol=1e-12)
        lam, vectors = np.linalg.eigh(K)
        rows = rng.permutation(n)
        pcs = root / "pcs.npz"
        np.savez(pcs, lam=lam[-5:], vec=vectors[rows, -5:], x_rows=rows)
        check_components(oracle, pcs, 1e-10)
        np.savez(pcs, lam=lam[-5:], vec=vectors[rows[::-1], -5:], x_rows=rows)
        with self.assertRaisesRegex(ValueError, "projected residual"):
            check_components(oracle, pcs, 1e-5)


if __name__ == "__main__":
    unittest.main()
