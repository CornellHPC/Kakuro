"""Compare loading a level-ordered GRG through two DLD implementations in fresh processes.

The timed phase reads CSR, cutoffs and optional output selectors, and creates the
UP or DOWN system. DOWN also reports the time inside down_system. Ordered
fingerprints of the adjacency, heights, diagonal and selectors are outside the timer.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np


def one(module, matrix, cutoffs, outputs=None):
    sys.path.insert(0, str(module.parent))
    spec = importlib.util.spec_from_file_location("tested_dld_matrix", module)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    cfg = dict(file=str(matrix), cutoffs=str(cutoffs))
    phases = {}
    if outputs is not None:
        cfg.update(down=True, outputs=str(outputs))
        down = impl.down_system
        def timed_down(system):
            begin = perf_counter()
            result = down(system)
            phases["down_seconds"] = perf_counter() - begin
            return result
        impl.down_system = timed_down
    start = perf_counter()
    system = impl.build_system(cfg)
    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    A = system["N"]
    digest = hashlib.sha256()
    selectors = (system["b_rows"], system["y_rows"]) if outputs is not None else (system["cut"],)
    for a in (A.indptr, A.indices, A.data, system["height"], system["d"], *selectors):
        digest.update(a.dtype.str.encode())
        digest.update(str(a.shape).encode())
        digest.update(np.ascontiguousarray(a).view(np.uint8))
    print(json.dumps(dict(seconds=elapsed, peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024),
                          rows=system["K"], nnz=system["nnz"], valued=system["valued"],
                          kind=system["kind"], sha256=digest.hexdigest(), **phases)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("cutoffs", type=Path)
    p.add_argument("baseline", type=Path, help="dld_matrix.py from the baseline revision")
    root = Path(__file__).resolve().parent.parent.parent
    p.add_argument("--candidate", type=Path, default=root / "trsv/dld/dld_matrix.py")
    p.add_argument("--chromosome", type=int, required=True)
    p.add_argument("--sim-build", type=Path, help="run all pairs on one scheduled Neocortex CPU worker")
    p.add_argument("--memory-gib", type=int, default=20)
    p.add_argument("--down-outputs", type=Path, help="build a DOWN system with these mutation-node selectors")
    a = p.parse_args()
    if a.sim_build:
        from cerebras.sdk.client import SdkLauncher
        sys.path.insert(0, str(root / "trsv"))
        from launch_trsv import stage_big
        build = json.loads((a.sim_build / "artifact_path.json").read_text())
        if not build.get("sim") or a.memory_gib < 1:
            p.error("a simulator build and positive memory request are required")
        sources = [Path(__file__), root / "trsv/trsv_gen.py", a.matrix, a.cutoffs, a.baseline, a.candidate]
        if a.down_outputs:
            sources += [a.down_outputs, a.candidate.parent / "io_native.so"]
        if len({f.name for f in sources}) != len(sources):
            p.error("use distinct filenames for staged inputs and the two implementations")
        artifact = (a.sim_build / build["artifact_path"]).resolve(strict=True)
        with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                         resource_cpu=1000, resource_mem=a.memory_gib << 30) as launcher:
            joins = []
            for src in sources:
                join = stage_big(launcher, str(src.absolute()))
                if join:
                    joins.append(join)
            cmd = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "cs_python", Path(__file__).name,
                   a.matrix.name, a.cutoffs.name, a.baseline.name, "--candidate", a.candidate.name,
                   "--chromosome", str(a.chromosome)]
            if a.down_outputs:
                cmd.extend(("--down-outputs", a.down_outputs.name))
            response = launcher.run(" && ".join([*joins, shlex.join(cmd)]))
            print(response, flush=True)
        rows = [json.loads(line) for line in response.splitlines() if line.startswith('{"chromosome":')]
        if (len(rows) != 8 or {(r["pair"], r["mode"]) for r in rows} !=
                {(pair, mode) for pair in range(1, 5) for mode in ("old", "new")}
                or len({r["sha256"] for r in rows}) != 1):
            raise ValueError("incomplete or inconsistent worker trials")
        return
    signature = None
    for pair, modes in enumerate((("old","new"), ("new","old"), ("new","old"), ("old","new")), 1):
        for mode in modes:
            path = a.baseline if mode == "old" else a.candidate
            cmd = [sys.executable, __file__, "one", path.resolve(), a.matrix.resolve(), a.cutoffs.resolve()]
            if a.down_outputs:
                cmd.append(a.down_outputs.resolve())
            out = subprocess.check_output(cmd, text=True)
            result = json.loads(out)
            value = tuple(result[k] for k in ("rows", "nnz", "valued", "kind", "sha256"))
            if signature is not None and value != signature:
                raise ValueError("different level-ordered systems")
            signature = value
            print(json.dumps(dict(chromosome=a.chromosome, pair=pair, mode=mode, **result)), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        one(*map(Path, sys.argv[2:]))
    else:
        main()
