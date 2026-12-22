"""Exercise the full person-to-statistics host path, including fixed variants and odd CSR block limits."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse, stats

from check_gwas_products import GENOTYPES, PHENOTYPE
from prepare_gwas_table import prepare
from run_gwas_query import finish, prepare_request, verify


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        h = len(GENOTYPES)
        matrix = np.column_stack((GENOTYPES, np.zeros(h, np.uint8), np.ones(h, np.uint8)))
        m = matrix.shape[1]
        codes = np.arange(-3, 5, dtype=np.float32)
        sparse.save_npz(root / "matrix.npz", sparse.csr_matrix(matrix), compressed=False)
        np.savez(root / "control.npz", direction="up", mut_node_new=np.arange(m), sample_new_ids=np.arange(h),
                 vectors=codes[None, :], expected=(codes.astype(np.float64) @ matrix)[None, :])
        dosage = matrix[::2].astype(np.int32) + matrix[1::2]
        for size in (1, 5, 1000):
            bundle = root / str(size)
            prepare(root / "matrix.npz", root / "control.npz", bundle, max_entries=size)
            np.testing.assert_array_equal(np.load(bundle / "squares.npy"), (dosage**2).sum(axis=0))
            prepare_request(bundle, bundle / "up.npz")
            y = np.load(bundle / "phenotype.npy")
            with np.load(bundle / "up.npz", allow_pickle=False) as z:
                weights = z["vectors"]
            np.testing.assert_array_equal(weights[1], np.repeat(y, 2))
            np.testing.assert_array_equal(weights[0], np.ones(h))
            products = weights @ matrix
            result = finish(products, bundle)
            verify(result, products, bundle)
            single = products[-1:]
            reused = finish(single, bundle, y, reuse_counts=True)
            for col in result.dtype.names:
                np.testing.assert_array_equal(reused[col], result[col])
            assert verify(reused, single, bundle, y)["validation"] == "full"
            new_y = -y.astype(np.float64)
            np.save(bundle / "new.npy", new_y)
            returned_y = prepare_request(bundle, bundle / "single.npz", bundle / "new.npy", reuse_counts=True)
            with np.load(bundle / "single.npz", allow_pickle=False) as q:
                assert q["vectors"].shape == (1, h)
                novel_product = q["vectors"] @ matrix
            novel = finish(novel_product, bundle, returned_y, reuse_counts=True)
            assert verify(novel, novel_product, bundle, returned_y)["validation"].startswith("count-only")
            np.save(bundle / "new-cross.npy", new_y @ dosage)
            assert verify(novel, novel_product, bundle, returned_y, bundle / "new-cross.npy")["validation"] == "full"
            for i, x in enumerate(dosage.T):
                if x.max() == x.min():
                    assert all(np.isnan(result[k][i]) for k in result.dtype.names[1:])
                else:
                    ref = stats.linregress(x, y)
                    np.testing.assert_allclose([result[k][i] for k in ("BETA", "B0", "SE", "R2", "P")],
                                               [ref.slope, ref.intercept, ref.stderr, ref.rvalue**2, ref.pvalue],
                                               atol=1e-6, rtol=1e-6)
            # At this offset the four observed FP64 traits all round to one FP32 value.
            shifted = PHENOTYPE + 2**30
            assert np.unique(shifted.astype(np.float32)).size == 1
            np.save(bundle / "shifted.npy", shifted)
            y64 = prepare_request(bundle, bundle / "centered.npz", bundle / "shifted.npy", center_phenotype=True)
            np.testing.assert_array_equal(y64, shifted)
            with np.load(bundle / "centered.npz") as q:
                np.testing.assert_array_equal(q["vectors"][-1], np.repeat(shifted - shifted.mean(), 2))
                centered_rows = q["vectors"] @ matrix
            np.save(bundle / "shifted-cross.npy", shifted @ dosage)
            centered = finish(centered_rows, bundle, y64, center_phenotype=True)
            assert verify(centered, centered_rows, bundle, y64, bundle / "shifted-cross.npy",
                          center_phenotype=True)["validation"] == "full"
            for j, x in enumerate(dosage.T):
                if x.min() != x.max():
                    ref = stats.linregress(x, shifted)
                    np.testing.assert_allclose(centered["BETA"][j], ref.slope, atol=1e-13)
                    np.testing.assert_allclose(centered["B0"][j], ref.intercept, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(centered["P"][j], ref.pvalue, atol=1e-13)
            broken = np.load(bundle / "squares.npy")
            broken[0] += 2
            np.save(bundle / "squares.npy", broken)
            with np.testing.assert_raises_regex(ValueError, "dosage squares"):
                finish(single, bundle, y, reuse_counts=True)
        print("PASS: diploid pairing, squared dosages, five fit fields against SciPy, fixed columns, and three block sizes")


if __name__ == "__main__":
    main()
