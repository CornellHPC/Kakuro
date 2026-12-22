# sdk_tools: building outside the appliance, packaging, and the SDK 1.4.0 container

Helpers around the Cerebras SDK that every kernel directory shares. The compile call itself is `trsv/sdk_compile.py`.

## Build and package (SDK 2.10)

A hardware build can be compiled with a local `cslc` (the SDK container) instead of an appliance compile job, then
packaged so that the appliance launches it like its own artifact. `trsv/dld/hw_io.sh`, `trsv/dld/hw_pca.sh`,
`trsv/opbench/hw_op.sh` and `trsv/streambench/hw_link.sh` do this for every run of record.

| File | Does |
|---|---|
| `package_artifact.py` | Turns a local `cslc` output (full wafer, `--local-hw`) into an appliance-style `cs_<sha>.tar.gz` and points `artifact_path.json` at it |
| `compile_from_json.py` | Compiles and packages a build from a parameters-only `artifact_path.json` (`--params-only`), for matrices that live on another machine |
| `build_offqueue.sh` | One off-queue hardware build of any kernel: local `cslc` for the full wafer, then `package_artifact.py` |
| `offqueue_all.sh` | A list of off-queue builds, one work directory each |
| `rebase_paths.py` | Rewrites the matrix paths in `artifact_path.json` files after copying builds to the machine that launches them |
| `elf_alloc_cmp.py` | Compares the loadable ELF sections of two `cslc` outputs (the check that appliance and container builds hold the same code) |

Hardware builds target the full wafer: `--fabric-dims=762,1172 --fabric-offsets=4,1`.

## SDK 1.4.0 container on Perlmutter (podman-hpc)

Only the `spmv-hypersparse` comparison (`experiments/spmv_compare/`) needs SDK 1.4.0. Every other result is SDK 2.10.

| File | Does |
|---|---|
| `env.sh` | `source` it once per terminal: sets `CSLC`, `CS_PYTHON`, `CS_MOUNT` and `HS_REF`. Needs `ALLOW_SDK14=1` and `CS_IMAGE_TAR` (the SDK 1.4.0 image tarball) |
| `cslc`, `cs_python` | Run the container's compiler and Python. They mount the repo root (or `$CS_MOUNT`), so inputs must live under it |
| `sim_batch.sh` | Runs a simulator command on a compute node (Slurm), loading the image there first |

```bash
export ALLOW_SDK14=1 CS_IMAGE_TAR=/path/to/cbcore-sdk-1.4.0.tar.gz
podman-hpc load -i $CS_IMAGE_TAR          # once per terminal
source trsv/sdk_tools/env.sh
cd experiments/spmv_compare && ./fetch_sdk_examples.sh $HS_REF && ./run_compare.sh 8 8 3000 48000 0.9995 grg --local
```

CSL in this repo stays valid under both SDKs: `.fabric_color` is kept on fabric DSDs (required in 1.x, a warning in
2.10), and 2.10-only features (`anyopaque`, packed structs, implicit integer widening) are not used.
