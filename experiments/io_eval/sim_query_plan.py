"""Inside the SDK image, compare two host planners on one compiled GRG per direction.

Build trsv/dld/io_native.so for the SDK's architecture first. Run
python experiments/io_eval/sim_query_plan.py NEW_DIRECTORY.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import sparse


def tree_inputs(root):
    leaves = 64
    descendants = list(np.eye(leaves, dtype=np.int32))
    level = list(range(leaves))
    cutoffs = [0, leaves]
    parent, child = [], []
    while len(level) > 1:
        next_level = []
        for left, right in zip(level[::2], level[1::2]):
            node = len(descendants)
            parent.extend((node, node))
            child.extend((left, right))
            descendants.append(descendants[left] + descendants[right])
            next_level.append(node)
        level = next_level
        cutoffs.append(len(descendants))
    nodes = len(descendants)
    edges = sparse.csr_matrix((np.ones(len(child)), (parent, child)), shape=(nodes, nodes))
    sparse.save_npz(root / "A.npz", edges)
    np.save(root / "cut.npy", cutoffs)
    mutations = np.r_[np.arange(0, nodes, 2), np.arange(leaves, nodes), 67, 67, -1].astype(np.int32)
    haplotypes = np.random.RandomState(1).permutation(leaves).astype(np.int32)
    np.save(root / "mut.npy", mutations)
    genotype = np.asarray(descendants)[mutations].T[haplotypes]
    genotype[:, mutations < 0] = 0
    return genotype, mutations, haplotypes


def run(root):
    dld = Path(__file__).resolve().parents[2] / "trsv/dld"
    root.mkdir()
    table, mut, hap = tree_inputs(root)
    rng = np.random.RandomState(13)
    for direction, matrix in (("down", table), ("up", table.T)):
        vectors = rng.randint(-8, 9, (3, matrix.shape[1])).astype(np.float32) / 4
        vectors[1].fill(0)
        expected = vectors.astype(np.float64) @ matrix.T
        work = root / direction
        work.mkdir()
        query = work / "query.npz"
        np.savez(query, mut_node_new=mut, sample_new_ids=hap, vectors=vectors, direction=direction)
        compile_args = [sys.executable, str(dld / "compile_dld.py"), "--local", "--S", "2", "--chunk", "16",
                        "--file", str(root / "A.npz"), "--cutoffs", str(root / "cut.npy"),
                        "--outputs", str(root / "mut.npy"), "--b-sources"]
        if direction == "down":
            compile_args.append("--down")
        env = dict(os.environ, DLD_PLAN_SLOTS="0", DLD_PLAN_BOUNDS="0", DLD_DOWN_CSR="0",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with (work / "compile.log").open("w") as f:
            subprocess.run(compile_args, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        for mode in ("control", "csr"):
            enabled = mode == "csr"
            env["DLD_PLAN_SLOTS"] = env["DLD_PLAN_BOUNDS"] = env["DLD_DOWN_CSR"] = str(int(enabled))
            filename = mode + ".npy"
            args = [sys.executable, str(dld / "run_dld_test.py"), "--name", "out", "--" + direction + "-queries",
                    str(query), "--query-apply", "--query-output", filename]
            if direction == "down":
                args.extend(["--query-pack", "grouped"])
            log = work / (mode + ".log")
            with log.open("w") as f:
                subprocess.run(args, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            text = log.read_text()
            if any((token in text) != enabled for token in ("CSR row slots:", "CSR chunk bounds:")):
                raise ValueError(f"{direction} {mode} did not exercise the requested planner")
            out = np.load(work / filename, allow_pickle=False)
            if out.dtype != np.float32 or out.shape != expected.shape:
                raise ValueError(f"{direction} {mode} returned unexpected dimensions or precision")
            np.testing.assert_array_equal(out, expected)
        print(f"{direction} {expected.shape} PASS, signed/zero/signed inputs match the dense FP64 reference", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    run(parser.parse_args().new_directory.resolve())
