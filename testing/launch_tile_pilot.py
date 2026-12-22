"""Launch the two-tile hardware pilot from its own artifact directory."""
import argparse
import json
import shlex
import time
from pathlib import Path

from cerebras.sdk.client import SdkLauncher

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--direction", choices=["gv", "gtw"], required=True)
ap.add_argument("--tiles", nargs=2, type=Path, required=True)
ap.add_argument("--reference", type=Path, required=True)
ap.add_argument("--rounds", type=int, default=6)
ap.add_argument("--probe-source", help="Worker checks readability of the original PSC file")
args = ap.parse_args()
here = Path(__file__).resolve().parent
meta = json.loads(Path("artifact_path.json").read_text())
files = [here/"run_tile_pilot.py", here/"stream_buffers.py", *args.tiles, args.reference]
if len(set(p.name for p in files)) != len(files):
    raise ValueError("staged filenames must be distinct")
cmd = ["cs_python", "run_tile_pilot.py", "--direction", args.direction, "--tiles",
       *[tile.name for tile in args.tiles], "--reference", args.reference.name,
       "--rounds", str(args.rounds), "--cmaddr", "%CMADDR%"]
if args.probe_source:
    cmd.extend(["--probe-source", args.probe_source])
start = time.perf_counter()
with SdkLauncher(meta["artifact_path"], simulator=False, disable_version_check=True) as launcher:
    for path in files:
        before = time.perf_counter()
        launcher.stage(str(path.resolve()))
        print("PILOT_STAGE", path.name, path.stat().st_size, time.perf_counter()-before, flush=True)
    response = launcher.run(" ".join(shlex.quote(x) for x in cmd))
    print(response, flush=True)
if "RESULT_TILE_PILOT" not in response or '"verified": true' not in response:
    raise RuntimeError("worker did not return a verified pilot result")
print("PILOT_LAUNCHER_WALL_SECONDS", time.perf_counter()-start)
