### PCA, 30 components: per run = one complete eigen-solve (s; all runs: mean ± 95 % half-width (median; SD; min–max); first run; runs 1.. mean)

| job | method | n | pass | steps (min–max) | time per run | first run | later runs mean ± 95 % | program load s | tables s | start |
|---|---|---|---|---|---|---|---|---|---|---|
| pa2_1m1_std | power | 10 | 10/10 | 3216–3872 | 2.3373 ± 0.0769 (2.3622; 0.1076; 2.2041–2.5318) | 2.2894 | 2.3426 ± 0.0866 | 145.9 | 1.162 | driver rng |
| pa2_1m1_std | lanczos | 10 | 10/10 | 96–96 | 0.0956 ± 0.0048 (0.0930; 0.0067; 0.0901–0.1103) | 0.1103 | 0.0940 ± 0.0035 | 145.9 | 1.162 | driver rng |
| pfs_1m1_std | power | 10 | 10/10 | 3216–3872 | 2.3338 ± 0.0784 (2.3605; 0.1096; 2.1902–2.5309) | 2.2775 | 2.3400 ± 0.0879 | 144.9 | 1.153 | driver rng |
| pfs_1m1_std | lanczos | 10 | 10/10 | 96–96 | 0.0952 ± 0.0053 (0.0926; 0.0074; 0.0899–0.1146) | 0.0992 | 0.0947 ± 0.0060 | 144.9 | 1.153 | seed=2024 sha256=3ca8b6ccbab971682e1fef797726bbfadddbbfe912c6333c57cf0d18419390bf |

### Lanczos run, by part (s per run, all runs: mean ± 95 % half-width)

| job | n | start | step launches | history reads (steps on the wafer + read) | host tridiagonal | Ritz vectors | total | wafer cycles (replay) |
|---|---|---|---|---|---|---|---|---|
| pa2_1m1_std | 10 | 0.0102 ± 0.0001 | 0.00008 ± 0.00001 | 0.0526 ± 0.0001 | 0.0018 ± 0.0002 | 0.0310 ± 0.0047 | 0.0956 ± 0.0048 | 39,122,910 ± 111808 |
| pfs_1m1_std | 10 | 0.0102 ± 0.0001 | 0.00007 ± 0.00000 | 0.0526 ± 0.0000 | 0.0017 ± 0.0001 | 0.0306 ± 0.0053 | 0.0952 ± 0.0053 | 39,093,300 ± 33639 |

