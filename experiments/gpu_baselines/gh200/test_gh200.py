"""CPU-only release checks. Run with python experiments/gpu_baselines/gh200/test_gh200.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import GRAPHS, QUERIES, make_start, signed_inputs, stats
from mikado_pca import matched_lanczos
from prepare import ARTIFACTS, prepare
from report import summarize
from verify import check_delivery


class ReleaseTests(unittest.TestCase):
    def test_matched_inputs(self):
        self.assertEqual(set(ARTIFACTS), GRAPHS.keys() | QUERIES.keys())
        for name, spec in GRAPHS.items():
            self.assertEqual(make_start(spec).dtype, np.float32)
            if name in QUERIES:
                self.assertEqual(QUERIES[name]["grg_sha256"], spec["grg_digests"]["file_sha256"])
        for spec in QUERIES.values():
            for direction in ("up", "down"):
                self.assertEqual(signed_inputs(spec, direction).shape[0], 3)

    def test_reject_wrong_input_before_cuda(self):
        with tempfile.TemporaryDirectory() as folder:
            for suffix in (".grg", ".grg_spmv"):
                src = Path(folder) / ("wrong" + suffix)
                src.write_bytes(b"not a matched graph")
                with self.assertRaisesRegex(ValueError, "expected"):
                    prepare("kgp_chr1", src, Path(folder) / "out.grg_spmv")

    def test_convergence_and_assembly(self):
        # Compare a small centered operator with a dense eigensolve.
        rng = np.random.default_rng(2024)
        g = rng.normal(size=(64, 50))
        k = g @ g.T
        p = np.eye(64) - np.ones((64, 64)) / 64
        x = rng.normal(size=64)
        lam, v, checks = matched_lanczos(np, lambda q: k @ q, x, k=4, interval=4, cap=60, tol=1e-9)
        np.testing.assert_allclose(lam, np.linalg.eigvalsh(p @ k @ p)[-4:][::-1], rtol=1e-9)
        self.assertLessEqual(checks[-1][1], 1e-9)
        self.assertLess(np.max(np.linalg.norm(p @ k @ p @ v - v * lam, axis=0) / lam), 1e-9)
        opts = {"k": 4, "fixed_steps": 16, "dtype": np.float32}
        a = k.astype(np.float32)
        _, _, _, z, basis = matched_lanczos(np, lambda q: a @ q, x, return_basis=True, **opts)
        _, out, history = matched_lanczos(np, lambda q: a @ q, x, assembly=np.float64, **opts)
        self.assertEqual(history[-1][0], 16)
        np.testing.assert_allclose(out.T, z.T @ basis.astype(float), rtol=1e-13, atol=1e-15)

    def test_fp64_verification(self):
        class Identity:
            def matmul(self, x, d, by_individual):
                return x

        # Columns of Q are centered orthonormal eigenvectors of P I P.
        q = np.linalg.qr(np.eye(31) - 1 / 31)[0][:, :30]
        spec = {"start_sha256": "fixture", "grg_digests": {"samples": 31}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pc.npz"
            lam = np.ones(30)
            lam[-1] = 2
            np.savez(path, vec=q.T, lam=lam, start="fixture")
            result = check_delivery(path, spec, Identity(), np.ones(31))
            self.assertEqual(result["components_passing"], 29)
            self.assertAlmostEqual(result["max_residual"], 0.5)

    def test_statistics_and_batch_integrity(self):
        self.assertAlmostEqual(stats(list(range(1, 11)))["sd_s"], np.std(np.arange(10), ddof=1))
        with self.assertRaises(ValueError):
            stats([1.0] * 9)
        source = {"record": "source", "artifact_sha256": "test", "graph": "fixture", "batch": "A"}
        with self.assertRaisesRegex(ValueError, "Unmatched batch"):
            summarize([source], [{**source, "batch": "B"}])
        with self.assertRaisesRegex(ValueError, "Incomplete trial"):
            summarize([source], [source])


if __name__ == "__main__":
    unittest.main()
