# Element-index kernel (ablation rungs `base`, `merge`, `pk`)

The DLD kernel in `trsv/dld/` reads its `@map` index tables as byte offsets only. The first three rungs of the
ablation ladder (`RESULTS.md` §1) use the kernel whose tables hold element indices, so that the step from `pk` to
`bo` is the byte-offset change alone. These files build that kernel. Its `compile_dld.py` takes `--byteoff 0` (the
default) and `--packnz 0 | 1`. Their code is the code of the rungs' builds; only comments differ.

| File | What |
|---|---|
| `pe_program.csl`, `layout.csl` | The kernel and its layout, element-index tables (`PACKNZ` 0 or 1) |
| `pe_program_aux.csl`, `layout_aux.csl`, `layout_auxt.csl` | The auxiliary-column and auxiliary-row variants of the same kernel (no ladder rung uses them) |
| `compile_dld.py`, `dld_plan.py` | The build and the tables in element indices |
| `run_dld_test.py` | The driver for these builds |

Every other file of a build or launch comes from `trsv/dld/`. There, `dld_io.py` and `launch_dld.py` only add
options these builds do not use, and `hw_io.sh` differs only in where it writes.

## Build and run

The files replace their namesakes in a copy of `trsv/`:

```bash
cp -r trsv $WORK/trsv_ei
cp trsv/dld/ablation_element_index/*.py trsv/dld/ablation_element_index/*.csl $WORK/trsv_ei/dld/
cd $WORK/trsv_ei/dld
CSLC=... IO_BUILD_ONLY=1 bash hw_io.sh abl21_base <unreduced matrix prefix> - - "<rung flags>"
```

The flags and the matrix of each rung are in `REPRODUCE.md` ("Ablation Ladder"). Launch from the same directory:

```bash
IO_LAUNCH_ONLY=1 IO_SOLVES=12 IO_MODES=bar IO_ARGS="--save-times --launch-gap-ms 1" bash hw_io.sh abl21_base x x - ""
```
