"""Use the small sim_product_delivery.sh builds to apply fresh FP32 inputs with no staged answer.

Run in the Neocortex SDK environment:
  python experiments/io_eval/sim_new_inputs.py completed-fixture new-personal-directory
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import sparse


REPO = Path(__file__).resolve().parents[2]


def run_logged(run_dir, driver, args):
    with (run_dir / "worker.log").open("w") as log:
        subprocess.run([sys.executable, "-u", str(driver), *map(str, args)], cwd=run_dir,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return (run_dir / "worker.log").read_text().splitlines()


def records(lines, tag):
    return [json.loads(line[len(tag)+1:]) for line in lines if line.startswith(tag + " ")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fixture, out = args.fixture.resolve(), args.out.resolve()
    matrix = sparse.load_npz(fixture / "genotypes.npz").astype(np.float64)
    assert matrix.shape == (3, 5), "use the synthetic simulator fixture"
    out.mkdir()
    rng = np.random.default_rng(4381)
    reports = []
    for op, graph in (("gv", "down"), ("gtw", "up")):
        operator = matrix if op == "gv" else matrix.T
        vectors = rng.integers(-16, 17, size=(3, operator.shape[1])).astype(np.float32) / 8
        vectors[1] = 0
        assert np.linalg.matrix_rank(vectors) == 2
        input_file = out / (op + "-inputs.npy")
        np.save(input_file, vectors)
        reference = (operator @ vectors.T.astype(np.float64)).T
        digests = []
        for direction, build in ((op, "direct"), (graph, graph)):
            run_dir = out / direction
            run_dir.mkdir()
            cfg = json.loads((fixture / build / "artifact_path.json").read_text())
            assert cfg["sim"], "this reproduction uses simulator builds only"
            cfg["artifact_path"] = str((fixture / build / cfg["artifact_path"]).resolve(strict=True))
            (run_dir / "artifact_path.json").write_text(json.dumps(cfg))
            output = run_dir / "products.npy"
            if build == "direct":
                driver = REPO / "testing/launch_direct_tiled.py"
                flags = ["--apply", "--output", output, "--inputs", input_file, "--direction", op,
                         "--source", fixture/"staged/csr-index.json", "--scan", fixture/"scan.json",
                         "--mode", "trim-prefetch", "--rhs-batches", "2"]
                lines = run_logged(run_dir, driver, flags)
                assert [r["vectors"] for r in records(lines, "DIRECT_APPLY")] == [[0, 1], [2]]
                assert not any(l.startswith(("RESULT_DIRECT_", "DIRECT_VECTOR_HASHES ")) for l in lines)
            else:
                archive = run_dir / "inputs.npz"
                driver = REPO / "trsv/dld/launch_dld.py"
                subprocess.run([sys.executable, str(driver.with_name("down_query.py")), "--direction", graph,
                                "--vectors", str(input_file), "--map", str(fixture/(graph+".npz")),
                                "--out", str(archive)], check=True)
                with np.load(archive, allow_pickle=False) as z:
                    assert "expected" not in z.files
                flags = ["--query-apply", "--query-output", output, f"--{graph}-queries", archive, "--mem-gb", "4"]
                if graph == "down" and driver.with_name("io_native.so").is_file():
                    flags += ["--query-pack", "grouped"]
                lines = run_logged(run_dir, driver, flags)
                assert [r["vector"] for r in records(lines, "QUERY_APPLY")] == [0, 1, 2]
                init, = records(lines, "QUERY_INITIAL_INPUT")
                assert init["placeholder_bytes"] == 0 and init["per_query_bytes"] > 0
                assert not any(l.startswith(("RESULT_DOWN_QUERY,", "RESULT_UP_QUERY,", "QUERY_REP ")) for l in lines)
            delivery, = records(lines, "PRODUCT_DELIVERY")
            actual = np.load(output, allow_pickle=False)
            assert actual.dtype == np.float32 and actual.shape == reference.shape
            np.testing.assert_array_equal(actual, reference)
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            assert delivery["sha256"] == digest and delivery["reference_checked"] is False
            digests.append(digest)
            reports.append(dict(direction=direction, shape=list(actual.shape), file_sha256=digest,
                                reference_checked_on_worker=False, match_fp64_on_usernode=True))
        assert digests[0] == digests[1]
    (out/"results.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(f"Four new-input products matched independent FP64 answers in {out}")


if __name__ == "__main__":
    main()
