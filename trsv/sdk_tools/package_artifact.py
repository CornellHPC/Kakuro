#!/usr/bin/env python3
"""
package_artifact.py — turn a local cslc output (compiled for the full wafer with --local-hw)
into an appliance-style artifact, so it can be launched on Neocortex without a compile job.

  python3 package_artifact.py --work <dir with out/ and artifact_path.json> --src <CSL source dir>

Writes <work>/cs_<sha>.tar.gz with the same layout as an SdkCompiler artifact:
  cs_<sha>/.csl_bin_name      the output name (default "out")
  cs_<sha>/compile_command.sh the cslc command line (from artifact_path.json "cslc_args" if present)
  cs_<sha>/csl/...            every .csl under --src (relative paths kept)
  cs_<sha>/<name>/...         the compiler output (<name> = the build's output name, e.g. out, out_ab)
and rewrites <work>/artifact_path.json to point at it with sim=false, local=false, offqueue=true.
Copy the tarball and artifact_path.json to a directory on the usernode and run launch_*.py there.
<sha> = sha256 over the CSL sources, the compile command and out/out.json.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile


def cslc_version(env=None):
    """The SDK of the local cslc that built out/: read from the $CSLC wrapper (the usernode's apptainer wrappers name
    the .sif, e.g. sdk-cbcore-2.10.1-...; cslc has no --version), else from the Perlmutter image tar."""
    import re
    env = os.environ if env is None else env
    for text in (_read(env.get("CSLC", "")), env.get("CS_IMAGE_TAR", "")):
        m = re.search(r"sdk-(?:cbcore-)?(\d+\.\d+(?:\.\d+)?)", text or "")
        if m:
            return f"SDK {m.group(1)}"
    return "SDK unknown (set CSLC to the wrapper used)"


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(4096)
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="dir holding the compile output and artifact_path.json")
    ap.add_argument("--src", required=True, help="CSL source dir (layout.csl and modules)")
    ap.add_argument("--name", default=None, help="compile output name (default: from artifact_path.json)")
    ap.add_argument("--no-recurse", action="store_true",
                    help="only the .csl files directly in --src (e.g. trsv/, whose subdirs hold other kernels)")
    a = ap.parse_args()

    work = os.path.abspath(a.work)
    meta_path = os.path.join(work, "artifact_path.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    name = a.name or meta.get("name", "out")
    out_dir = os.path.join(work, name)
    assert os.path.isfile(os.path.join(out_dir, "out.json")), f"{out_dir}/out.json missing: compile first"
    dims = meta.get("fabric_dims")
    if dims and dims != "762,1172":
        raise SystemExit(f"fabric_dims={dims}: hardware artifacts must be compiled for 762,1172 (--local-hw)")

    srcs = []
    for root, dirs, files in os.walk(a.src):
        for fn in sorted(files):
            if fn.endswith(".csl"):
                srcs.append(os.path.relpath(os.path.join(root, fn), a.src))
        if a.no_recurse:
            dirs[:] = []
    srcs.sort()
    cmd = meta.get("cslc_args", "")
    h = hashlib.sha256()
    for rel in srcs:
        h.update(rel.encode())
        with open(os.path.join(a.src, rel), "rb") as f:
            h.update(f.read())
    h.update(cmd.encode())
    with open(os.path.join(out_dir, "out.json"), "rb") as f:
        h.update(f.read())
    tag = "cs_" + h.hexdigest()

    tgz = os.path.join(work, tag + ".tar.gz")
    archive_text = {
        ".csl_bin_name": name,
        "compile_command.sh": f"cslc csl/layout.csl {cmd}\n",
    }
    source_dirs = {parent.as_posix() for rel in srcs for parent in Path(rel).parents
                   if parent != Path(".")}
    # Stream the compiler output into the archive to avoid duplicating the PE binaries.
    with tempfile.TemporaryDirectory(dir=work, prefix=f".{tag}-") as temporary:
        staged_tgz = os.path.join(temporary, os.path.basename(tgz))
        with tarfile.open(staged_tgz, mode="w:gz", dereference=True) as t:
            for directory in (tag, f"{tag}/csl", *(f"{tag}/csl/{d}" for d in sorted(source_dirs))):
                member = tarfile.TarInfo(directory)
                member.type = tarfile.DIRTYPE
                member.mode = 0o755
                t.addfile(member)
            for rel in srcs:
                t.add(os.path.join(a.src, rel), arcname=f"{tag}/csl/{rel}")
            for filename, content in archive_text.items():
                data = content.encode()
                member = tarfile.TarInfo(f"{tag}/{filename}")
                member.size = len(data)
                t.addfile(member, io.BytesIO(data))
            t.add(out_dir, arcname=f"{tag}/{name}")
        os.replace(staged_tgz, tgz)

    meta.update(artifact_path="./" + os.path.basename(tgz), sim=False, local=False, offqueue=True,
                offqueue_note=f"built with the local SDK container cslc ({cslc_version()}) "
                              "and packaged by package_artifact.py", cslc_version=cslc_version())
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"artifact: {tgz} ({os.path.getsize(tgz):,} B, {len(srcs)} CSL sources); "
          f"artifact_path.json updated (sim=false)")


if __name__ == "__main__":
    main()
