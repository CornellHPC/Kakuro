"""Audit and summarize paired full direct SpMV results from a worker log."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def parse(log, report, direction):
    pairs = {}
    declared = {}
    for line in log.splitlines():
        tag, _, payload = line.partition(" ")
        if tag not in ("DIRECT_PRODUCT", "RESULT_DIRECT_FULL"):
            continue
        row = json.loads(payload)
        if row["direction"] != direction or row["nnz"] != report["observed_nnz"]:
            raise ValueError("Log direction or nonzero count does not match scan")
        mode = row["mode"]
        if tag == "RESULT_DIRECT_FULL":
            if (mode in declared or not row["verified"]
                    or [row["rows"], row["cols"]] != report["source_shape"]):
                raise ValueError(f"Invalid or duplicate summary for {mode}")
            declared[mode] = row
            continue
        key = (row["rep"], row["vector"])
        mode_rows = pairs.setdefault(mode, {})
        if key in mode_rows or row["max_abs"] != 0 or not 0 < row["seconds"] < float("inf"):
            raise ValueError(f"Invalid or duplicate product for {mode}: {key}")
        mode_rows[key] = row
    if not pairs or pairs.keys() != declared.keys():
        raise ValueError("Log has missing product rows or verified summaries")
    keys = next(iter(pairs.values())).keys()
    for mode, rows in pairs.items():
        if rows.keys() != keys or len(rows) != declared[mode]["samples"]:
            raise ValueError(f"Missing paired products in {mode}")
        elapsed = [row["seconds"] for row in rows.values()]
        summary = declared[mode]
        np.testing.assert_allclose([np.median(elapsed), np.percentile(elapsed, 95)],
                                   [summary["median_s"], summary["p95_s"]])
    return pairs, declared


def audit_launcher(log, report, direction, rounds, modes):
    """Check the staged inputs and alternating signed/zero/signed replay."""
    records = log.splitlines()

    def one_record(tag):
        values = [line[len(tag) + 1:] for line in records if line.startswith(tag + " ")]
        if len(values) != 1:
            raise ValueError(f"expected one {tag} record")
        return values[0]

    ref = report[direction]["reference"]
    if one_record("DIRECT_VECTOR_HASHES").split() != [ref["input_sha256"], ref["output_sha256"]]:
        raise ValueError("launcher vector or reference hash differs from the scan")
    worker = json.loads(one_record("DIRECT_WORKER"))
    if ([worker["rows"], worker["cols"]] != report["source_shape"]
            or worker["nnz"] != report["observed_nnz"]
            or [worker["geometry"]["width"], worker["geometry"]["height"]] != report["grid_WH"]):
        raise ValueError("worker matrix or grid differs from the scan")

    stages = {}
    samples = []
    for line in records:
        if line.startswith("DIRECT_STAGE "):
            name, size, elapsed = line.split()[1:]
            if name in stages or int(size) < 0 or not 0 <= float(elapsed) < math.inf:
                raise ValueError(f"invalid or duplicate stage record for {name}")
            stages[name] = int(size)
        elif line.startswith("DIRECT_PRODUCT "):
            sample = json.loads(line.partition(" ")[2])
            samples.append((sample["rep"], sample["vector"], sample["mode"]))
    expected = [(rep, rep % 3, mode) for rep in range(3 * rounds)
                for mode in (modes if rep % 2 == 0 else reversed(modes))]
    if samples != expected:
        raise ValueError("products do not match the full alternating signed/zero/signed schedule")

    count, unit, total = one_record("DIRECT_STAGING_FILES").split()
    if unit != "bytes" or len(stages) != int(count) or sum(stages.values()) != int(total):
        raise ValueError("staged file counts or sizes do not match the launcher total")
    stage_s = float(one_record("DIRECT_STAGE_SECONDS"))
    wall_s = float(one_record("DIRECT_LAUNCHER_WALL_SECONDS"))
    if not 0 < stage_s <= wall_s < math.inf:
        raise ValueError("invalid staging or launcher duration")
    return dict(staged_files=len(stages), staged_bytes=int(total), stage_s=stage_s, wall_s=wall_s)


def summarize(pairs, declared):
    stage_keys = ("pack_or_read_s", "matrix_h2d_s", "landing_s",
                  "vectors_and_compute_s", "assembly_s")
    byte_keys = ("a_bytes", "landing_bytes", "x_bytes", "y_bytes",
                 "useful_x_bytes", "useful_y_bytes")
    output = {}
    for mode, rows in pairs.items():
        s = declared[mode]
        output[mode] = dict(
            samples=s["samples"], median_s=s["median_s"], p95_s=s["p95_s"],
            first_s=next(row["seconds"] for key, row in rows.items() if key[0] == 0),
            max_abs_error=max(row["max_abs"] for row in rows.values()),
            max_rss_kib=max(row["worker_peak_rss_kib"] for row in rows.values()),
            stage_medians_s={key: np.median([r[key] for r in rows.values()]) for key in stage_keys},
            bytes_per_product={key: int(np.median([r[key] for r in rows.values()]))
                               for key in byte_keys if all(key in r for r in rows.values())},
        )
    for control, treatment, key in (
            ("uniform", "trim", "comparison"), ("trim", "trim-prefetch", "prefetch_comparison"),
            ("trim", "trim-native", "native_comparison"),
            ("uniform", "trim-native", "native_and_trim_comparison"),
            ("trim-native", "trim-native-prefetch", "native_prefetch_comparison"),
            ("uniform", "trim-native-prefetch", "native_prefetch_and_trim_comparison"),
            ("uniform-native-prefetch", "trim-native-prefetch", "matched_native_trim_comparison"),
            ("trim-prefetch", "trim-zstd-prefetch", "codec_comparison"),
            ("trim-prefetch", "trim-cross-tile-prefetch", "cross_tile_comparison")):
        if control not in pairs or treatment not in pairs:
            continue
        before, after = pairs[control], pairs[treatment]
        if key in ("codec_comparison", "cross_tile_comparison"):
            fields = (*byte_keys, "prefetch")
            if any(before[k][field] != after[k][field] for k in before for field in fields):
                raise ValueError(f"{key} changed transfer payloads or read-ahead depth")
        if key == "cross_tile_comparison" and any(not before[k].get("archive_format")
                or before[k]["archive_format"] != after[k].get("archive_format") for k in before):
            raise ValueError("cross-tile comparison requires the same archive format")
        output[key] = dict(
            median_paired_speedup=np.median([before[k]["seconds"]/after[k]["seconds"] for k in before]),
            treatment_faster=sum(before[k]["seconds"] > after[k]["seconds"] for k in before),
            pairs=len(before),
            matrix_payload_ratio=output[treatment]["bytes_per_product"]["a_bytes"] /
                                 output[control]["bytes_per_product"]["a_bytes"],
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("scan", type=Path)
    p.add_argument("direction", choices=("gv", "gtw"))
    p.add_argument("--rounds", type=int, help="audit a complete hardware launch with three vectors per round")
    p.add_argument("--modes", nargs=2, metavar=("CONTROL", "TREATMENT"),
                   help="ordered benchmark modes for --rounds")
    a = p.parse_args()
    if ((a.rounds is None) != (a.modes is None)
            or (a.rounds is not None and (a.rounds < 1 or a.modes[0] == a.modes[1]))):
        p.error("--rounds requires a positive count and two distinct --modes")
    report = json.loads(a.scan.read_text())
    if not report["complete"]:
        p.error("the scan must cover the full input")
    log = a.log.read_text()
    statistics = summarize(*parse(log, report, a.direction))
    if a.rounds is not None:
        statistics["launch"] = audit_launcher(log, report, a.direction, a.rounds, a.modes)
    print(json.dumps(statistics, indent=2))
