"""Measure the production I/O maps from a common host plan through usable genotype selectors.

Pass a previous down_query.py saved as baseline_query.py. The two methods use the
same graph, schedule, region ordering and biological input/output map.
"""
import argparse
from contextlib import redirect_stdout
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
DLD = HERE if (HERE / "dld_io.py").exists() else HERE.parents[1] / "trsv/dld"
sys.path.insert(0, str(DLD))


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def measure(cfg, plan, mut, hap, baseline, pair, mode):
    from dld_io import DevIO
    from dld_plan import aux_cols
    from down_query import query_layout

    eager = mode == "baseline"
    params = cfg["params"]
    width = int(params.get("W", plan.S))
    columns = aux_cols(width, params["GA"]) if params.get("GA") else None
    gc.collect()
    start = perf_counter()
    io = DevIO(plan, width, columns, bool(cfg.get("aux_rows")), channels=int(cfg["channels"]),
               prepare_output_orders=eager)
    layout_ready = perf_counter()
    slots, gather = (baseline if eager else query_layout)(plan, io, mut, hap, bool(cfg["matrix"]["down"]))
    complete = perf_counter()
    # Only the two optional orderings are counted; each owns its two arrays.
    extra = sum(arr.nbytes for key in ("_device_outputs", "_natural_outputs")
                for arr in vars(io).get(key, ()))
    return dict(pair=pair, mode=mode, graph_rows=int(plan.K), grid=int(plan.S),
                input_words=int(io.x_words), output_words=int(io.y_words), mutations=len(mut), haplotypes=len(hap),
                output_order_bytes=extra, io_setup_s=layout_ready-start, selector_s=complete-layout_ready,
                total_s=complete-start, slot_sha256=digest(slots), gather_sha256=digest(gather))


def worker(config, selectors, baseline_path, pairs):
    from compile_dld import make_plan, device_params
    from importlib.util import module_from_spec, spec_from_file_location

    cfg = json.loads(Path(config).read_text())
    spec = spec_from_file_location("baseline_query", baseline_path)
    baseline = module_from_spec(spec)
    spec.loader.exec_module(baseline)
    with np.load(selectors, allow_pickle=False) as z:
        mut, hap = z["mut_node_new"], z["sample_new_ids"]
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        system, plan, _ = make_plan(cfg["matrix"], cfg["plan"])
    del system
    for key, val in device_params(plan, int(cfg["params"]["MAX_TS"])).items():
        if int(val) != int(cfg["params"][key]):
            raise ValueError(f"compiled capacity differs for {key}")
    identity = None
    for pair in range(1, pairs + 1):
        for mode in (("baseline", "query") if pair % 2 else ("query", "baseline")):
            row = measure(cfg, plan, mut, hap, baseline.query_layout, pair, mode)
            fingerprint = row["slot_sha256"], row["gather_sha256"]
            if identity is not None and fingerprint != identity:
                raise ValueError("physical input or output mapping changed")
            identity = fingerprint
            print("QUERY_MAP_SETUP", json.dumps(row), flush=True)


def main():
    from compare_full_plan import run_on_plan_worker

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("baseline_query", type=Path)
    p.add_argument("--service", type=Path, help="SDK simulator artifact for a dedicated CPU worker")
    p.add_argument("--mem-gib", type=int)
    p.add_argument("--pairs", type=int, default=4)
    a = p.parse_args()
    if a.pairs < 1 or (a.service and not a.mem_gib):
        p.error("a positive pair count and a memory size for scheduled runs are required")
    build, query, baseline = (x.resolve(strict=True) for x in (a.build, a.query, a.baseline_query))
    if not a.service:
        os.chdir(build)
        worker(build / "artifact_path.json", query, baseline, a.pairs)
        return
    with tempfile.TemporaryDirectory() as td:
        sel = Path(td) / "selectors.npz"
        with np.load(query, allow_pickle=False) as z:
            np.savez(sel, mut_node_new=z["mut_node_new"], sample_new_ids=z["sample_new_ids"])
        files = [Path(__file__), DLD / "dld_io.py", DLD / "down_query.py", baseline, sel]
        response = run_on_plan_worker(build, a.service, a.mem_gib, files, [sel.name, baseline.name, str(a.pairs)])
        print(response, flush=True)
        if sum(line.startswith("QUERY_MAP_SETUP ") for line in response.splitlines()) != 2 * a.pairs:
            raise ValueError("incomplete scheduled comparison")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        main()
