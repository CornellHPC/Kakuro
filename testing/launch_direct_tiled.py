"""Stage a bounded, lossless archive and launch a full direct product on CS-3."""

import argparse
import json
import shlex
import tempfile
import sys
import uuid
import time
from pathlib import Path

import numpy as np

from archive_direct_bands import PACKED_BAND_FORMATS, geometry, load_transcoded_archive
from prepare_direct_tiles import check_scan_source, sha256
from run_direct_tiled import MODES, NATIVE_MODES, ZSTD_MODE, add_product_inputs, check_codec_inputs, check_product_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_product_inputs(p)
    p.add_argument("--direction", required=True, choices=("gv", "gtw"))
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--band-mib", type=int, default=256)
    p.add_argument("--prefetch", type=int, choices=range(1, 5), default=4,
                   help="read-ahead or packing depth in prefetch modes")
    p.add_argument("--native-library", type=Path, help="compiled native_pack C library for native modes")
    p.add_argument("--zstd-source", type=Path, help="losslessly transcoded copy for the codec comparison")
    p.add_argument("--mode", nargs="+", choices=MODES, default=["trim"])
    p.add_argument("--preflight", action="store_true", help="verify inputs and stage list without allocating a CS-3")
    p.add_argument("--rhs-batches", nargs="+", type=int, metavar="N",
                   help="compare independent inputs per tile upload, e.g. 1 3")
    p.add_argument("--output", type=Path, help="download FP32 product rows to this NPY file")
    args = p.parse_args()
    if not args.preflight:
        from cerebras.sdk.client import SdkLauncher
    request_start = time.perf_counter()
    check_product_inputs(p, args)
    if args.output:
        if (not args.output.parent.is_dir() or args.output.is_dir() or args.output.resolve() in
                {path.resolve() for path in (args.source, args.scan, args.inputs, args.expected, args.zstd_source, args.native_library) if path}):
            p.error("choose an output file in an existing directory distinct from the inputs")
    if args.apply or args.rhs_batches:
        vectors = np.atleast_2d(np.load(args.inputs, mmap_mode="r", allow_pickle=False))
    if args.rhs_batches:
        if min(args.rhs_batches) < 1 or max(args.rhs_batches) > len(vectors) or len(set(args.rhs_batches)) != len(args.rhs_batches):
            p.error("batch sizes must be distinct and between one and the number of inputs")
    if min(args.rounds, args.band_mib) < 1 or len(args.mode) != len(set(args.mode)):
        p.error("require positive rounds and band size, and distinct modes")
    use_native = any(mode in NATIVE_MODES for mode in args.mode)
    source = json.loads(args.source.read_text())
    check_codec_inputs(args.mode, source["format"], args.zstd_source)
    scan = json.loads(args.scan.read_text())
    check_scan_source(source.get("source_member_crc32"), scan)
    if source["source_shape"] != scan["source_shape"]:
        raise ValueError("archive and scan disagree")
    if source["stored_nnz"] != scan["observed_nnz"] or not scan["complete"]:
        raise ValueError("archive and scan must cover all source entries")
    if args.apply:
        width = source["source_shape"][1 if args.direction == "gv" else 0]
        if vectors.ndim != 2 or not len(vectors) or vectors.shape[1] != width or vectors.dtype not in (np.int8, np.float32):
            p.error("application inputs must be one or more FP32 or int8 vectors of the required length")
        if not all(np.isfinite(row).all() for row in vectors):
            p.error("application inputs must be finite")
        input_digest = sha256(args.inputs)
        print("DIRECT_INPUT_SHA256", input_digest, flush=True)
    else:
        reference = scan[args.direction]["reference"]
        for path, key in ((args.inputs, "input_sha256"), (args.expected, "output_sha256")):
            if sha256(path) != reference[key]:
                raise ValueError(f"{path.name} differs from the recorded FP64 experiment")
        print(f"DIRECT_VECTOR_HASHES {reference['input_sha256']} {reference['output_sha256']}", flush=True)
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "trsv"))
    from launch_trsv import stage_big

    files = [here / name for name in ("run_direct_tiled.py", "pack_direct_tile.py",
             "prepare_direct_tiles.py", "stage_binary_csr.py", "stream_buffers.py", "archive_direct_bands.py")]
    files.extend((args.source, args.scan, args.inputs))
    if args.expected:
        files.append(args.expected)
    if use_native:
        if args.native_library is None or not source["format"].startswith("binary-csr-"):
            raise ValueError("native modes require staged CSR and --native-library")
        files.extend((here / "native_word_encoder.py", args.native_library))
    # The original manifest authenticates a transcode. Its zlib parts are only
    # consumed when at least one selected mode actually reads the zlib archive.
    sources = [(args.source, source)] if args.zstd_source is None or any(mode != ZSTD_MODE for mode in args.mode) else []
    stage_names = {}
    if args.zstd_source is not None:
        sources.append((args.zstd_source, load_transcoded_archive(args.source, source, args.zstd_source)))
        files.append(args.zstd_source)
        if args.zstd_source.name == args.source.name:
            stage_names[args.zstd_source] = "zstd-bands.json"
    for path, manifest in sources:
        if manifest["format"] in PACKED_BAND_FORMATS:
            parts = sorted({band["part"] for row in manifest["tiles"] for tile in row for band in tile})
        elif manifest["format"] in ("binary-csr-gaps-v1", "binary-csr-column-shards-v1"):
            parts = sorted({record["file"] for record in manifest["blocks"]})
        else:
            raise ValueError("unrecognized source archive format")
        if any(name != Path(name).name for name in parts):
            raise ValueError("archive part names must be basenames")
        files.extend(path.parent / part for part in parts)
    if args.output:
        import product_output
        files.append(Path(product_output.__file__))
        if args.output.resolve() in {f.resolve() for f in files}:
            p.error("output would overwrite a staged input")
        remote_output = f"products-{uuid.uuid4().hex}.npy"
    if len({stage_names.get(f, f.name) for f in files}) != len(files):
        raise ValueError("staged filenames must be unique")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"missing staged file: {path}")
    nbytes = sum(f.stat().st_size for f in files)
    cmd = ["cs_python", "run_direct_tiled.py",
           "--direction", args.direction, "--source", args.source.name,
           "--scan", args.scan.name, "--inputs", args.inputs.name,
           "--rounds", str(args.rounds),
           "--band-mib", str(args.band_mib), "--prefetch", str(args.prefetch),
           "--mode", *args.mode]
    if args.apply:
        cmd.extend(["--apply", "--input-sha256", input_digest])
    else:
        cmd.extend(["--expected", args.expected.name])
    if args.output:
        cmd.extend(["--output", remote_output])
    if args.rhs_batches:
        cmd.extend(["--rhs-batches", *map(str, args.rhs_batches)])
    if use_native:
        cmd.extend(("--native-library", args.native_library.name))
    if args.zstd_source is not None:
        cmd.extend(("--zstd-source", stage_names.get(args.zstd_source, args.zstd_source.name)))
    build = json.loads(Path("artifact_path.json").read_text())
    artifact = Path(build["artifact_path"])
    sim = build.get("sim", False)
    if not sim:
        cmd.extend(["--cmaddr", "%CMADDR%"])
    if args.output and args.output.resolve() in {artifact.resolve(), Path("artifact_path.json").resolve()}:
        p.error("output would overwrite the compiled artifact")
    if not artifact.is_file():
        raise FileNotFoundError(f"missing hardware artifact: {artifact}")
    params = build.get("params")
    if params is None:
        # Older compile.py builds recorded the same values only in the compiler command.
        flag, = [arg for arg in shlex.split(build["cslc_args"]) if arg.startswith("--params=")]
        params = dict(item.split(":", 1) for item in flag[len("--params="):].split(","))
    if "max_words" not in params:
        raise ValueError("full tiled products require a packed streaming build")
    grid = [int(params[key]) for key in ("W", "H")]
    compiled_tile = [int(params[key]) for key in ("num_rows", "num_cols")]
    expected_tile = scan["tile_shape"] if args.direction == "gv" else scan["tile_shape"][::-1]
    if grid != scan["grid_WH"] or compiled_tile != expected_tile:
        raise ValueError("hardware artifact and capacity scan have different geometry")
    if source["format"] in PACKED_BAND_FORMATS:
        if source["direction"] != args.direction or source["geometry"] != vars(geometry(params)):
            raise ValueError("packed archive and hardware artifact have different geometry or direction")
    if args.preflight:
        print(f"DIRECT_PREFLIGHT_OK {args.direction} files={len(files)} bytes={nbytes} artifact={artifact.name}",
              flush=True)
        return
    begin = time.perf_counter()
    print(f"DIRECT_STAGING_FILES {len(files)} bytes {nbytes}", flush=True)
    open_start = time.perf_counter()
    with SdkLauncher(build["artifact_path"], simulator=sim, disable_version_check=True) as launcher:
        stage_start = time.perf_counter()
        reassemble = []
        for f in files:
            mark = time.perf_counter()
            name = stage_names.get(f, f.name)
            if name == f.name:
                join = stage_big(launcher, f.absolute())
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    alias = Path(tmp) / name
                    alias.symlink_to(f.resolve())
                    join = stage_big(launcher, alias)
            if join:
                reassemble.append(join)
            print("DIRECT_STAGE", name, f.stat().st_size, time.perf_counter()-mark, flush=True)
        print("DIRECT_STAGE_SECONDS", time.perf_counter()-stage_start, flush=True)
        response = launcher.run(" && ".join([*reassemble, shlex.join(cmd)]))
        print(response, flush=True)
        if args.apply:
            groups = [json.loads(line.split(" ", 1)[1]) for line in response.splitlines() if line.startswith("DIRECT_APPLY ")]
            returned = [i for group in groups for i in group["vectors"]]
            if (returned != list(range(len(vectors))) or any(group["direction"] != args.direction
                    or group["mode"] != args.mode[0] or group["reference_checked"] for group in groups)):
                raise RuntimeError("missing or mismatched application product rows")
        else:
            marker = "RESULT_DIRECT_RHS " if args.rhs_batches else "RESULT_DIRECT_FULL "
            required = {(mode, size) for mode in args.mode for size in (args.rhs_batches or [None])}
            verified = []
            for line in response.splitlines():
                if line.startswith(marker):
                    row = json.loads(line[len(marker):])
                    if row["verified"] and row["direction"] == args.direction:
                        verified.append((row["mode"], row.get("requested_batch")))
            if set(verified) != required or len(verified) != len(required):
                raise RuntimeError("missing or duplicated verified full product results")
        if args.output:
            product_output.download_products(launcher, response, remote_output, args.output, args.direction, request_start,
                                             session_start=open_start, session_ready=stage_start)
    print("DIRECT_LAUNCHER_WALL_SECONDS", time.perf_counter()-begin, flush=True)


if __name__ == "__main__":
    main()
