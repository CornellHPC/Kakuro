"""Audit a paired blocking/queued original-coordinate GRG replay with one fixed packer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(log, query):
    lines = log.read_text().splitlines()
    layout, = [json.loads(s.partition(" ")[2]) for s in lines if s.startswith("QUERY_LAYOUT ")]
    with np.load(query, allow_pickle=False) as archive:
        v = archive["vectors"]
        expected = archive["expected"]
        direction = archive["direction"].item() if "direction" in archive else "down"
    for array, key in ((v, "vectors_sha256"), (expected, "expected_sha256")):
        if hashlib.sha256(np.ascontiguousarray(array)).hexdigest() != layout[key]:
            raise ValueError(f"{key} differs from the checked query archive")
    if (direction != layout["direction"] or layout["transfer"] != "paired" or len(v) < 3
            or not any(np.all(row == 0) for row in v) or not any(np.any(row < 0) for row in v)):
        raise ValueError("expected paired signed/zero queries for this direction")
    total = "mutation_to_haplotype_ms" if direction == "down" else "haplotype_to_mutation_ms"
    prefix = f"RESULT_{direction.upper()}_QUERY,"
    results = [dict(kv.split("=", 1) for kv in s[len(prefix):].split(",")) for s in lines if s.startswith(prefix)]
    if len(results) != 2 or {r["transfer"] for r in results} != {"blocking", "queued"}:
        raise ValueError("expected two matched result summaries")
    repeats = int(results[0]["solves"])
    rows = [json.loads(s.partition(" ")[2]) for s in lines if s.startswith("QUERY_REP ")]
    if len(rows) != 2 * (1 + repeats) or repeats < len(v):
        raise ValueError("incomplete replay")
    elapsed = {"blocking": [], "queued": []}
    for rep in range(repeats + 1):
        order = ("queued", "blocking") if rep and rep % 2 == 0 else ("blocking", "queued")
        for pos, seq in enumerate(order):
            row = rows[2*rep + pos]
            if (row["rep"], row["vector"], row["position"], row["transfer"], row["packing"], row["max_abs"]) != (
                    rep, rep % len(v), pos, seq, layout["packing"], 0):
                raise ValueError(f"incorrect replay order, packer or returned product at repetition {rep}")
            phases = ("queue_issue_ms", "queue_wait_ms") if seq == "queued" else ("x_call_ms", "launch_ms", "y_wait_ms")
            if not all(np.isfinite(row[k]) and row[k] >= 0 for k in (*phases, "scatter_ms", "gather_ms")):
                raise ValueError("invalid timing interval")
            np.testing.assert_allclose(sum(row[k] for k in phases), row["resident_io_ms"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(row["scatter_ms"] + row["resident_io_ms"] + row["gather_ms"],
                                       row[total], rtol=0, atol=1e-6)
            if rep:
                elapsed[seq].append(row[total])
    for r in results:
        if r["status"] != "PASS" or int(r["solves"]) != repeats or r["packing"] != layout["packing"]:
            raise ValueError("mismatched summary")
        np.testing.assert_allclose(np.percentile(elapsed[r["transfer"]], [50, 95]),
                                   [float(r[total+"_median"]), float(r[total+"_p95"])], rtol=0, atol=1e-6)
    delta = np.subtract(elapsed["blocking"], elapsed["queued"])
    return dict(direction=direction, packing=layout["packing"], inputs=len(v), pairs=repeats,
                input_sha256=layout["vectors_sha256"], expected_sha256=layout["expected_sha256"],
                x_bytes=4*layout["x_words"], y_bytes=4*layout["y_words"],
                median_ms={k: float(np.median(t)) for k, t in elapsed.items()},
                p95_ms={k: float(np.percentile(t, 95)) for k, t in elapsed.items()},
                median_paired_ms_saved=float(np.median(delta)), queued_faster=int(np.sum(delta > 0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("query", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.log, args.query), indent=2))
