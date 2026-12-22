#!/usr/bin/env python3
"""
rebase_paths.py — after copying off-queue builds to the Neocortex usernode, point every
artifact_path.json's matrix file/cutoffs at the usernode copies (launch_trsv.py / launch_ab.py
stage those files to the worker, so they must exist where the launch runs).

  python3 rebase_paths.py <offq dir> --from <repo path where built> --to <repo path where launched> \
      [--map chr1.merged.igd.final=<data dir>/chr1.merged.igd.final]

--map NAME=PREFIX rewrites any path whose basename starts with NAME to PREFIX + suffix, applied
before --from/--to (e.g. a matrix that lives outside the repo copy).
Prints every rewrite and fails if a rewritten file does not exist.
"""
import argparse
import glob
import json
import os


def rebase(p, a, maps):
    if not p:
        return p
    base = os.path.basename(p)
    for name, prefix in maps:
        if base.startswith(name):
            return prefix + base[len(name):]
    if p.startswith(a.src):
        return a.dst + p[len(a.src):]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("offq")
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--to", dest="dst", required=True)
    ap.add_argument("--map", action="append", default=[], help="NAME=PREFIX")
    a = ap.parse_args()
    maps = [tuple(m.split("=", 1)) for m in a.map]
    bad = 0
    for f in sorted(glob.glob(os.path.join(a.offq, "*", "artifact_path.json"))):
        with open(f, encoding="utf-8") as fh:
            meta = json.load(fh)
        m = meta.get("matrix") or {}
        changed = False
        for key in ("file", "cutoffs", "outputs"):
            old = m.get(key)
            new = rebase(old, a, maps)
            if new != old:
                m[key] = new
                changed = True
                print(f"{os.path.basename(os.path.dirname(f))}: {key} {old} -> {new}")
            if new and not os.path.exists(new):
                print(f"  MISSING on this host: {new}")
                bad += 1
        if changed:
            meta["matrix"] = m
            with open(f, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
    if bad:
        raise SystemExit(f"{bad} referenced file(s) missing")
    print("paths ok")


if __name__ == "__main__":
    main()
