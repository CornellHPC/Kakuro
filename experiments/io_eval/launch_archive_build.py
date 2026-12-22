"""Time both preparation methods on the same scheduled Neocortex CPU worker.

Stage a binary CSR archive, sizing scan and hardware tile parameters. Validate
the decoded device inputs against the staged historical archive outside the timed
build. The two new methods must also produce byte-identical archives on the worker.
"""
import argparse
import json
from pathlib import Path
import shlex
import sys

from cerebras.sdk.client import SdkLauncher

from compare_archive_build import signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "scan", "build", "original_zstd", "sim_build"):
        p.add_argument(key, type=Path)
    p.add_argument("--direction", required=True, choices=("gv", "gtw"))
    p.add_argument("--byte-limit", type=int, required=True, help="maximum payload size for each output archive")
    p.add_argument("--min-temp-free-bytes", required=True, type=int)
    p.add_argument("--mem-gib", type=int, default=8)
    p.add_argument("--comparison", choices=("writers", "packers"), default="writers",
                   help="compare direct and two-step compression, or native and NumPy one-pass packing")
    p.add_argument("--native-library", type=Path, help="worker-compatible native_pack library for the packer comparison")
    a = p.parse_args()
    if (a.comparison == "packers") != bool(a.native_library):
        p.error("--comparison packers requires --native-library, used only by that comparison")
    order = ["direct-native", "direct"] if a.native_library else ["direct", "two-step"]
    reserve = a.byte_limit if a.native_library else 2 * a.byte_limit
    if a.byte_limit <= 0 or a.min_temp_free_bytes < reserve or a.mem_gib < 1:
        p.error("the scratch reserve must cover the maximum concurrent output archives")
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "trsv"))
    from launch_trsv import stage_big
    sim = json.loads((a.sim_build / "artifact_path.json").read_text())
    if not sim.get("sim"):
        p.error("a simulator-service artifact is required")
    artifact = (a.sim_build / sim["artifact_path"]).resolve(strict=True)
    original, metadata = signature(a.original_zstd)
    source = json.loads(a.source.read_text())
    if (metadata["direction"] != a.direction or metadata["format"] != "spmv-packed-bands-zstd-v1"
            or metadata["source_member_crc32"] != source["source_member_crc32"]):
        p.error("the archived comparison must match the input and direction")
    print("EXPECTED_ARCHIVE", json.dumps(dict(sha256=original, bytes=metadata["stored_bytes"])), flush=True)
    files = [Path(__file__).with_name("compare_archive_build.py"),
             *[root / "testing" / f for f in ("prepare_direct_tiles.py", "archive_direct_bands.py",
               "transcode_direct_bands.py", "stage_binary_csr.py", "pack_direct_tile.py", "stream_buffers.py")],
             a.source, a.scan, a.build]
    names = sorted({b["file"] for b in source["blocks"]})
    if any(name != Path(name).name for name in names):
        p.error("CSR parts must have flat filenames")
    files.extend(a.source.parent / name for name in names)
    parts = sorted({b["part"] for row in metadata["tiles"] for tile in row for b in tile})
    if any(name != Path(name).name for name in parts):
        p.error("reference parts must have flat filenames")
    files.extend([a.original_zstd / "bands.json", *(a.original_zstd / name for name in parts)])
    if a.native_library:
        files.extend([root / "testing/native_word_encoder.py", a.native_library])
    if len({f.name for f in files}) != len(files) or not all(f.is_file() for f in files):
        p.error("staged files must exist and have unique filenames")
    cmd = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "TMPDIR=.", "cs_python",
           "compare_archive_build.py", a.source.name, a.scan.name, a.build.name, "--direction", a.direction,
           "--byte-limit", str(a.byte_limit), "--band-mib", "256", "--min-temp-free-bytes",
           str(a.min_temp_free_bytes), "--reference-archive", ".", "--expected-signature", original,
           "--order", *order]
    if a.native_library:
        cmd.extend(["--native-library", a.native_library.name])
    with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                     resource_cpu=1000, resource_mem=a.mem_gib << 30) as launcher:
        joins = []
        for path in files:
            join = stage_big(launcher, str(path.absolute()))
            if join:
                joins.append(join)
        response = launcher.run(" && ".join([*joins, shlex.join(cmd)]))
    print(response, flush=True)
    trials = [json.loads(s[len("ARCHIVE_BUILD "):]) for s in response.splitlines() if s.startswith("ARCHIVE_BUILD ")]
    if ([r["mode"] for r in trials] != order
            or any(r["reference_sha256"] != original or not r["device_layout_sha256"] for r in trials)
            or len({(r["sha256"], r["device_layout_sha256"]) for r in trials}) != 1):
        raise ValueError("missing trial or incorrect result archive")


if __name__ == "__main__":
    main()
