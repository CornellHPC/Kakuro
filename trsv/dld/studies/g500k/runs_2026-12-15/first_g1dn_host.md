| job | host loops | threads (timed on) | x MB (useful) | pack, one at a time ms | pack ms per useful MB | link, one at a time ms | link, 8 queued ms / solve | complete, one ms | complete, queued ms | kernel cycles (median) | status | trials per sequence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1_chr1f_dn | native | 16 (outputs) | 50.16 (48.97) | 4.836 | 0.099 | 9.156 | 5.962 | 14.183 | 10.916 | 178,464 | PASS | 12 (10 warm) |
| g1_chr2_dn | native | 16 (outputs) | 50.16 (48.25) | 4.737 | 0.098 | 9.343 | 6.284 | 14.340 | 11.101 | 173,204 | PASS | 12 (10 warm) |
| g1_chr3_dn | native | 16 (outputs) | 43.32 (39.79) | 4.667 | 0.117 | 6.785 | 4.660 | 11.767 | 9.642 | 142,469 | PASS | 12 (10 warm) |
| g1_chr4_dn | native | 16 (outputs) | 41.04 (38.61) | 3.728 | 0.097 | 7.591 | 5.221 | 11.475 | 9.075 | 152,193 | PASS | 12 (10 warm) |
| g1_chr5_dn | numpy | 8 (outputs) | 41.04 (36.74) | 8.948 | 0.244 | 6.373 | 4.359 | 16.483 | 14.239 | 133,610 | PASS | summary line only |
| g1_chr6_dn | native | 16 (outputs) | 36.48 (34.77) | 3.902 | 0.112 | 5.650 | 3.839 | 9.808 | 7.903 | 128,270 | PASS | 12 (10 warm) |
| g1_chr7_dn | native | 16 (outputs) | 34.20 (32.74) | 3.608 | 0.110 | 6.217 | 4.223 | 10.090 | 8.086 | 125,280 | PASS | 12 (10 warm) |
| g1_chr8_dn | native | 16 (outputs) | 31.92 (29.82) | 3.482 | 0.117 | 5.758 | 4.006 | 9.545 | 7.726 | 126,598 | PASS | 12 (10 warm) |
| g1_chr9_dn | native | 16 (outputs) | 29.64 (27.41) | 3.174 | 0.116 | 5.178 | 3.554 | 8.639 | 7.014 | 112,499 | PASS | 12 (10 warm) |
| g1_chr10_dn | native | 16 (outputs) | 29.64 (28.40) | 3.140 | 0.111 | 5.271 | 3.551 | 8.734 | 6.939 | 117,569 | PASS | 12 (10 warm) |
| g1_chr11_dn | native | 16 (outputs) | 29.64 (27.77) | 3.234 | 0.116 | 5.259 | 3.678 | 8.817 | 7.075 | 110,216 | PASS | 12 (10 warm) |
| g1_chr12_dn | native | 16 (outputs) | 29.64 (28.12) | 3.281 | 0.117 | 5.268 | 3.648 | 8.834 | 7.022 | 114,303 | PASS | 12 (10 warm) |
| g1_chr13_dn | native | 16 (outputs) | 22.80 (20.80) | 2.326 | 0.112 | 3.963 | 2.738 | 6.475 | 5.202 | 93,583 | PASS | 12 (10 warm) |
| g1_chr14_dn | native | 16 (outputs) | 20.52 (19.24) | 2.240 | 0.116 | 3.909 | 2.703 | 6.439 | 5.124 | 100,990 | PASS | 12 (10 warm) |
| g1_chr15_dn | native | 16 (outputs) | 20.52 (18.40) | 2.157 | 0.117 | 3.747 | 2.562 | 6.096 | 4.816 | 104,947 | PASS | 12 (10 warm) |
| g1_chr16_dn | native | 16 (outputs) | 20.52 (18.92) | 2.024 | 0.107 | 3.878 | 2.651 | 6.225 | 4.799 | 94,160 | PASS | 12 (10 warm) |
| g1_chr17_dn | native | 16 (outputs) | 20.52 (18.29) | 2.119 | 0.116 | 3.819 | 2.632 | 6.247 | 4.913 | 92,866 | PASS | 12 (10 warm) |
| g1_chr18_dn | native | 16 (outputs) | 20.52 (17.55) | 1.878 | 0.107 | 3.474 | 2.284 | 5.673 | 4.391 | 89,260 | PASS | 12 (10 warm) |
| g1_chr19_dn | native | 32 (outputs) | 15.96 (13.46) | 0.924 | 0.069 | 3.218 | 2.013 | 4.366 | 3.047 | 86,446 | PASS | 12 (10 warm) |
| g1_chr20_dn | native | 16 (outputs) | 15.96 (14.44) | 1.552 | 0.108 | 3.218 | 2.035 | 5.099 | 3.736 | 81,268 | PASS | 12 (10 warm) |
| g1_chr21_dn | native | 16 (outputs) | 11.40 (8.80) | 1.012 | 0.115 | 2.442 | 1.414 | 3.747 | 2.519 | 65,580 | PASS | 12 (10 warm) |
| g1_chr22_dn | native | 16 (outputs) | 11.40 (8.73) | 0.993 | 0.114 | 2.526 | 1.447 | 3.822 | 2.560 | 68,312 | PASS | 12 (10 warm) |

pack ms per useful MB by host loops and threads: native 16 threads: 0.097-0.117 (n = 20); native 32 threads: 0.069-0.069 (n = 1); numpy 8 threads: 0.244-0.244 (n = 1)
