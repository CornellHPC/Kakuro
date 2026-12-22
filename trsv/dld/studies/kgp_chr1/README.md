# 1kGP chr1 (1000 Genomes high coverage, 3,202 individuals) on the CS-3

Input: `1kGP_high_coverage_Illumina.chr1.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg`, the 1000 Genomes
high-coverage panel as a GRG (400 MB, 9,789,561 nodes, 95,697,894 edges, 6,404 haplotypes, 5,759,060 mutations).
The other 21 chromosomes of the panel run the same way (`runs_2026-12-14/`, `runs_2026-12-15/`).

The pipeline is the one every graph follows (`REPRODUCE.md` §2 build, §3 single solve, §5 weights, §6 PCA). The
tool picks fill 128, cut 4, λ 0.5, CHUNK 1024 (`autofill_F128_c4`). This graph differs from the others in two ways:

```bash
# the collapsed matrix keeps the rung's rows, so its outputs file is the rung's
ln -s <data>/kgp_chr1_red128_outputs.npy <data>/auto/autofill_F128_c4_outputs.npy
# float64 Lanczos on the host: how large a basis the wafer's Lanczos needs (the spectrum is flat: 319 vectors, --pca 320)
python3 lz_steps.py <data>/kgp_chr1_red128 <outputs.npy> std.npy ref_std.npz 1000
```

`tstart.sh <session> <log> <command...>` runs a command in a detached tmux session, tee'd to a log.

Recorded results (first 10 trials in `RESULTS.md` / `first10/`):

- `runs_2026-12-14/`: the 22 UP builds (`t10_kgsq_stats.*`, `t10_kgsq_blocks.txt`), the first runs of the 22 UP and 11 DOWN
  builds (`kgp_blocks_22.txt`), and the DOWN builds of 11 chromosomes (`kgp_dn_blocks_11b.txt`).
- `runs_2026-12-15/`: DOWN reruns with the pack timed on the host (`dnp_kg_*`) and the 1000G chr21 query jobs (`dnp_qkg21_blocks.txt`).
