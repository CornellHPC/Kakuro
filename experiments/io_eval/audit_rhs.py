"""Verify a tile-reuse experiment against its size-one control and report throughput."""
import argparse
import json
from pathlib import Path
import statistics


def audit(log):
    passes, groups, summaries = [], [], []
    for line in Path(log).read_text().splitlines():
        tag, _, payload = line.partition(" ")
        for name, records in (("DIRECT_RHS_GROUP", groups), ("DIRECT_RHS_PASS", passes),
                              ("RESULT_DIRECT_RHS", summaries)):
            if tag == name:
                records.append(json.loads(payload))
    if not summaries or len({(s["direction"], s["mode"]) for s in summaries}) != 1:
        raise ValueError("expected one direction and archive mode per log")
    configs = [row["requested_batch"] for row in summaries]
    if 1 not in configs or len(configs) != len(set(configs)):
        raise ValueError("missing size-one control or duplicate summary")
    direction, mode = summaries[0]["direction"], summaries[0]["mode"]
    if any(row["direction"] != direction or row["mode"] != mode for row in groups + passes):
        raise ValueError("unexpected direction or archive mode")
    rounds, products = summaries[0]["samples"], summaries[0]["products_per_pass"]
    if rounds < 1 or products < max(configs):
        raise ValueError("invalid repetition counts")
    expected_order = [(rep, size) for rep in range(rounds)
                      for size in (configs if rep % 2 == 0 else reversed(configs))]
    if [(row["rep"], row["requested_batch"]) for row in passes] != expected_order:
        raise ValueError("incomplete or out-of-order comparison")
    elapsed = {size: [] for size in configs}
    seen_groups = 0
    for row in passes:
        size, rep = row["requested_batch"], row["rep"]
        current = groups[seen_groups:seen_groups+row["groups"]]
        seen_groups += row["groups"]
        cases = [list(range(i, min(i+size, products))) for i in range(0, products, size)]
        if ([g["vectors"] for g in current] != cases or row["products"] != products or
                any(g["requested_batch"] != size or g["rep"] != rep or g["max_abs"] != 0
                    for g in current)):
            raise ValueError("missing, reordered, or non-exact product")
        for key in ("a_bytes","tiles_loaded","landing_bytes","x_bytes","y_bytes","seconds"):
            if sum(g[key] for g in current) != row[key]:
                raise ValueError(f"incorrect {key} total")
        elapsed[size].append(row["seconds"])
    if seen_groups != len(groups):
        raise ValueError("unexpected trailing group")
    control = next(row for row in passes if row["requested_batch"] == 1)
    for row in passes:
        for key in ("tiles_loaded", "a_bytes", "landing_bytes"):
            if row[key] * products != control[key] * row["groups"]:
                raise ValueError(f"unexpected matrix traffic for {key}")
        if any(row[key] != control[key] for key in ("x_bytes","y_bytes")):
            raise ValueError("vector traffic changed between passes")
    base = statistics.median(elapsed[1])
    results = []
    for s in summaries:
        size = s["requested_batch"]
        med = statistics.median(elapsed[size])
        if (not s["verified"] or s["samples"] != rounds or s["products_per_pass"] != products
                or s["median_pass_s"] != med or s["median_amortized_s"] != med/products):
            raise ValueError("summary disagrees with measured passes")
        row = next(r for r in passes if r["requested_batch"] == size)
        results.append(dict(direction=s["direction"], mode=s["mode"], batch=size, products=products,
                            rounds=rounds, matrix_upload_bytes=row["a_bytes"], tile_loads=row["tiles_loaded"],
                            x_bytes=row["x_bytes"], y_bytes=row["y_bytes"], median_pass_s=med,
                            throughput_ratio=base/med))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        for result in audit(path):
            print(json.dumps(result))
