# Kakuro: Sparse Triangular Solves on the Genotype Representation Graph at Wafer Scale

Our paper introduces Kakuro, a wafer-scale design for Genotype Representation Graph (GRG) traversal on the Cerebras CS-3 (WSE-3, 755 × 755 PEs). Kakuro stores the compressed graph in the distributed SRAM of the wafer and solves it with a static, barrier-free schedule of row reductions and column broadcasts. On graphs with up to one million haplotypes and on the public 1000 Genomes panel, it computes 30 principal components 11.5 to 18.3× faster than FP32 Lanczos on a single NVIDIA GH200.

The name comes from Kakuro, the Japanese "cross sums" puzzle in which numbers are summed along the rows and columns of a grid. That is exactly how the solver works on the wafer's 2D mesh, through row reductions and column broadcasts.

Kakuro builds on the genotype representation graph ([DeHaas et al., 2025](https://doi.org/10.1038/s43588-024-00739-9)) and on Mikado ([Li et al., 2026, Preprint](https://doi.org/10.64898/2026.09.10.750583), [GitHub](https://github.com/CornellHPC/Mikado)), which expresses GRG traversal as sparse linear algebra.

This repository contains the CSL kernels and host tools:

- **Triangular Solves**, the upward product Gᵀw and the downward product Gv as sparse triangular solves (`trsv/dld/`).
- **PCA Operator**, G D Gᵀ in one launch, with the graph stored once.
- **Lanczos PCA**, 30 principal components with the whole iteration on the wafer.
- **General SpTRSV**, the same kernel applied to lower-triangular factors with values.
- **Binary SpMV** on the materialized genotype matrix (`cerebras/`, `testing/`, `spmv_stream2/`), compared against Cerebras' `spmv-hypersparse`.
- **Performance Models**, a lane model that chooses each build and a PE-level model scored against sealed predictions.
- **Host-Link Analysis**, latency bounds and a host-link model.

## Citation

To cite our work or to know more about our methods, please cite and refer to [our arXiv preprint](https://arxiv.org/abs/2612.36239):

```
@misc{kakuro2026,
  title  = {Sparse Triangular Solves on the Genotype Representation Graph at Wafer Scale},
  author = {Margarian, Arman and Zhou, Jefferson and Sun, Zenchang and Li, Yifan and Sun, Qingyao and Burchard, Luk and Zhao, Max Xiaohang and Guidi, Giulia},
  year   = {2026},
  eprint = {2612.36239},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url    = {https://arxiv.org/abs/2612.36239}
}
```

## Requirements

- Python 3.11+ with numpy and scipy (`requirements.txt`)
- pygrgl, to read `.grg` files
- zstandard (Python), only for the `trim-zstd-prefetch` mode of the materialized products
- Cerebras SDK 2.10 (`cslc` and the fabric simulator), for builds and simulator runs
- A CS-3 in appliance mode with the `cerebras_appliance` / `cerebras_sdk` 2.10.0 client, for hardware runs
- Cerebras SDK 1.4.0, only for the `spmv-hypersparse` comparison

The host-only parts (planning, models, host tests) need neither the SDK nor a CS-3.

The input graphs are not in this repository. [`REPRODUCE.md`](REPRODUCE.md) §1 describes the simulated cohorts, the 1000 Genomes graphs and the SuiteSparse matrices.

## Relevant File Tree

```
Kakuro
├── trsv
│   ├── dld                   # The solver (details in trsv/dld/README.md)
│   │   ├── compile_dld.py    # Plan and build
│   │   ├── launch_dld.py     # Launch
│   │   ├── run_dld_test.py   # Driver for the solve
│   │   ├── run_mirror.py     # Driver for the operator
│   │   ├── run_pca.py        # Driver for PCA
│   │   ├── dld_io.py         # I/O layer
│   │   ├── dld_place.py      # Placement
│   │   ├── dld_autofill.py   # Build search
│   │   ├── lane_fit.py       # Lane model
│   │   ├── bound_study.py    # Latency bounds
│   │   ├── test_*_host.py    # Host tests
│   │   ├── twin, twin_mir    # PE-level model (frozen constants, sealed predictions, scoring)
│   │   └── studies           # Result tables of the final campaign, analysis scripts
│   ├── grg_*.py              # GRG conversion (to_adj, rhs, reduce, export)
│   └── *bench                # Microbenchmarks (hop, op, io, stream, ab)
├── cerebras, testing         # Binary SpMV kernel and its host pipeline (testing/README.md)
├── spmv_stream, spmv_stream2 # Streaming SpMV for matrices larger than the wafer's memory
├── experiments
│   ├── spmv_compare          # Kakuro against Cerebras' spmv-hypersparse
│   ├── io_eval               # Materialized-matrix products, query and PCA host baselines
│   ├── io_roofline           # Host-link model
│   ├── matched_inputs        # Identical inputs for the CS-3, CPU and GPU runs
│   ├── gpu_baselines         # GPU baselines: a100 (Perlmutter, RESULTS.md), gh200 (DeltaAI)
│   └── sdk_map_codegen       # The @map code generation study
├── docs                      # Design (docs/design: solver, placement, proofs, schedule, bounds) and host-link write-ups
├── RESULTS.md                # The CS-3 numbers with the file each comes from
├── REPRODUCE.md              # Steps to reproduce them
├── requirements.txt          # Python dependencies
└── LICENSE                   # MIT License
```

The `trsv/` directory also holds the v1 2D-cyclic solver and SDK helpers. In `trsv/dld/studies/`, `first10/` contains the statistics of record. [`LAYOUT.md`](LAYOUT.md) maps every directory.

## Input Data

The `.grg` files and everything made from them are not in this repository (REPRODUCE §1 lists the graphs and where to download them). Keep them
in one directory of your choice, `$DATA`, best outside the checkout. Every tool takes paths or file prefixes, so
nothing has to sit at a fixed place:

- Reading a `.grg` needs `pygrgl` (`grg_to_adj.py`, `grg_rhs.py`); every later step needs only numpy and scipy.
- `launch_dld.py` copies the build's matrix, schedule and weights from the machine it runs on to the CS-3 worker, so
  the files only have to be readable there.
- For simulator runs, `$DATA` must be visible inside the SDK container (bind it into the container).

What each step writes, for a graph `$G = $DATA/<name>` (`<name>.grg` is the input):

| Step | Writes |
|---|---|
| `trsv/grg_to_adj.py $G.grg --out $G` | `$G_A.npz`, `_cutoffs.npy`, `_meta.npz`: the GRG adjacency in level order |
| `trsv/grg_rhs.py $G.grg --prefix $G --check` | `$G_rhs.npz`: real right-hand sides and a pygrgl reference (checks only) |
| `trsv/grg_reduce.py --prefix $G --fill 8,16,32,64,128 --out $DATA/auto/red` | `red<F>_{A.npz,cutoffs.npy,outputs.npy,rhs.npz,map.npz}`: the exact reduction ladder |
| `trsv/dld/dld_autofill.py --base $DATA/auto/red ...` | `sched.npz` and, for a collapsed choice, `autofill_F<F>_c<c>_{A.npz,cutoffs.npy}` (its `CHOICE` line names the matrix `$M`) |
| `trsv/dld/mut_counts.py $M $R <dir>` | `counts.npy`: mutations per row of `$M`, from the rung's `$R_map.npz` (`$R = $DATA/auto/red<F>`) |
| `trsv/dld/dld_pca.py weights ... --counts counts.npy --out std.npy` | `std.npy`: the standardized weights D_kk = 1/[2p(1−p)] |

`counts.npy` (the `D = counts` operator) or `std.npy` (`D = std`, the standardized PCA) goes to the operator and PCA
builds as `--fused-scale`. The full commands are in REPRODUCE §2 (build) and §5 (weights).

## Build and Run

The host checks need no SDK and take minutes. Run them from the root of the checkout.

```bash
export REPO=$PWD
cd $REPO/trsv && python3 test_host.py
cd $REPO/trsv/dld && for t in test_*_host.py test_genotype_query.py; do python3 $t || echo "FAIL $t"; done
cd $REPO/testing && python3 test_stream_host.py
```

Every build, simulator run and hardware run is described step by step in [`REPRODUCE.md`](REPRODUCE.md). In short:

- Plan and build a solver with `trsv/dld/compile_dld.py`.
- Launch it with `trsv/dld/launch_dld.py`, or through one of the drivers (`run_dld_test.py` for the solve, `run_mirror.py` for the operator, `run_pca.py` for PCA).
- Check the host-side logic without an SDK or a CS-3 using `trsv/dld/test_*_host.py`.

The SpMV pipeline has its own instructions in [`testing/README.md`](testing/README.md).

## Results

CS-3 numbers are in [`RESULTS.md`](RESULTS.md), each with the file it comes from.

**Baselines:** The [GH200 scripts](experiments/gpu_baselines/gh200/) reproduce the PCA and single-product benchmarks on DeltaAI. See [REPRODUCE.md §10](REPRODUCE.md#10-gpu-and-cpu-baselines) for setup and commands. The A100 baselines and their results are in [`experiments/gpu_baselines/`](experiments/gpu_baselines/RESULTS.md).

**Kernel Versions:** The solve, operator and PCA results come from the final solver and PCA kernels. With default flags, the kernel sources in this tree build the same ELFs as those runs ([`trsv/dld/twin/frozen/`](trsv/dld/twin/frozen/README.md)); the one kernel option beyond them is `--map2 1` (opt-in, not adopted). The rungs `base`, `merge` and `pk` of the ablation ladder use the element-index kernel in `trsv/dld/ablation_element_index/` (RESULTS §1).

## License

Kakuro is released under the MIT License (see [`LICENSE`](LICENSE)). The vendored Cerebras example code in `experiments/spmv_compare/hypersparse_wse3/` remains under the Apache License 2.0, as its file headers state.

## Contact

For questions, please open an issue or write to Giulia Guidi (gg434@cornell.edu).

## Acknowledgments

This material is based on work supported by the National Science Foundation under Grant IIS-2435801. This work used Neocortex at the Pittsburgh Supercomputing Center (PSC) and DeltaAI at the National Center for Supercomputing Applications (NCSA) through allocation CIS251351 from the Advanced Cyberinfrastructure Coordination Ecosystem: Services & Support (ACCESS) program, which is supported by U.S. National Science Foundation grants #2138259, #2138286, #2138307, #2137603, and #2138296. This research used resources from the National Energy Research Scientific Computing Center, a DOE Office of Science user facility supported by the Office of Science of the U.S. Department of Energy under Contract No. DE-AC02-05CH11231, using NERSC award ASCR-ERCAP0030076.
