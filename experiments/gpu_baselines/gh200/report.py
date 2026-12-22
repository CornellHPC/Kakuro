"""Join timed and independently verified PCA logs. Reject incomplete or unrelated batches."""

import argparse
import json
import math
import statistics
from pathlib import Path


def one(rows, key):
    matches = [r for r in rows if r["record"] == key]
    if len(matches) != 1:
        raise ValueError(f"Expected one {key} record")
    return matches[0]


def trials(rows, key):
    values = [r for r in rows if r["record"] == key]
    if [r["i"] for r in values] != list(range(10)):
        raise ValueError(f"Incomplete {key} sequence")
    return values


def summarize(timed, verification):
    first, second = (one(data, "source") for data in (timed, verification))
    for field in ["artifact_sha256", "graph", "batch"]:
        if first[field] != second[field]:
            raise ValueError("Unmatched " + field)
    times = trials(timed, "trial")
    accuracy = trials(verification, "independent_fp64")
    checks = one(verification, "accuracy")
    start = one(timed, "start")
    if any(not math.isfinite(r) or r < 0 for row in accuracy for r in row["residuals"]):
        raise ValueError("Invalid residual")
    counts = [sum(0 <= r <= 1e-6 for r in row["residuals"]) for row in accuracy]
    if any(len(row["residuals"]) != 30 for row in accuracy) or counts != checks["counts"]:
        raise ValueError("Invalid validation results")
    seconds = [r["seconds"] for r in times]
    if not all(math.isfinite(t) and t > 0 for t in seconds):
        raise ValueError("Invalid elapsed time")
    steps = [r["steps"] for r in times]
    if start["mode"] == "fixed" and set(steps) != {96}:
        raise ValueError("Unexpected step count")
    return {
        "graph": first["graph"],
        "start": start["sha256"],
        "mode": start["mode"],
        "trials": len(times),
        "steps": steps,
        "mean_s": statistics.mean(seconds),
        "sample_sd_s": statistics.stdev(seconds),
        "median_s": statistics.median(seconds),
        "first_s": one(timed, "first_call")["seconds"],
        "components_passing": counts,
        "worst": max(max(r["residuals"]) for r in accuracy),
        "all_30_pass_every_trial": min(counts) == 30,
        "energy_device_j_per_pca": one(timed, "nvml_device_energy")["joules_per_pca"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("timing", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    logs = [
        [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
        for path in (args.timing, args.validation)
    ]
    print(json.dumps(summarize(*logs), indent=2, allow_nan=False))
