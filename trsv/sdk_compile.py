#!/usr/bin/env python3
"""
sdk_compile.py — one place for the compile call used by every kernel in trsv/
(and experiments/spmv_compare). Two back ends:

* compile_csl(...)   — appliance mode (Neocortex): remote SdkCompiler job.
  SdkCompiler() asks the Wafer-Scale Cluster management node for 24 cores and
  64 GiB by default; the SDK docs recommend requesting less when compile jobs
  queue behind other work, so the default here is 8 cores / 16 GiB. Override
  with CSL_COMPILE_CPU (millicores) / CSL_COMPILE_MEM (bytes). (Note: a job
  that stays QUEUED with an empty queue usually means the coordinator node is
  in `error` — `csctl get nodes` — not a resource problem.)
* compile_local(...) — a local `cslc` (SDK container, e.g. Perlmutter via
  sdk_tools/cslc, or a Singularity/Apptainer SDK install). Env `CSLC` names
  the executable (default `cslc` on PATH). Run it from the kernel directory:
  the podman wrapper only mounts $PWD.

Both print the compile wall time and return the artifact path that the
launch side consumes (appliance: artifact tarball; local: the -o output dir).
"""
import os
import shlex
import subprocess
import time

DEFAULT_CPU = 8_000          # millicores
DEFAULT_MEM = 16 << 30       # bytes


def compile_resources(cpu=None, mem=None):
    cpu = int(os.environ.get("CSL_COMPILE_CPU", cpu if cpu is not None else DEFAULT_CPU))
    mem = int(os.environ.get("CSL_COMPILE_MEM", mem if mem is not None else DEFAULT_MEM))
    return cpu, mem


def compile_csl(src_dir, layout, cslc_args, out=".", cpu=None, mem=None):
    """Appliance mode: submit one compile job; print wall time; return the artifact path."""
    from cerebras.sdk.client import SdkCompiler      # appliance client; absent on a plain SDK host
    cpu, mem = compile_resources(cpu, mem)
    print(f"compile job: {cpu/1000:g} cores, {mem/(1<<30):g} GiB requested on the management node",
          flush=True)
    t = time.perf_counter()
    with SdkCompiler(disable_version_check=True, resource_cpu=cpu, resource_mem=mem) as c:
        art = c.compile(src_dir, layout, cslc_args, out)
    print(f"compile job done in {time.perf_counter() - t:.0f}s -> {art}", flush=True)
    return art


def output_name(cslc_args, default="out"):
    toks = shlex.split(cslc_args)
    for i, tok in enumerate(toks):
        if tok == "-o" and i + 1 < len(toks):
            return toks[i + 1]
        if tok.startswith("-o") and len(tok) > 2:
            return tok[2:]
    return default


def compile_local(src_dir, layout, cslc_args, out="."):
    """Local cslc (SDK container): run it in `out`; return the absolute output directory."""
    cslc = os.environ.get("CSLC", "cslc")
    cmd = [cslc, os.path.join(src_dir, layout)] + shlex.split(cslc_args)
    print("local cslc:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    t = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=out)
    art = os.path.abspath(os.path.join(out, output_name(cslc_args)))
    print(f"local compile done in {time.perf_counter() - t:.0f}s -> {art}", flush=True)
    return art
