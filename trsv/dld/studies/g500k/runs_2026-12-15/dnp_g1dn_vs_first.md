| chr | first launch: host loops, threads (timed on outputs); trials | pack ms first → dnp (threads, timed on pack) | link one at a time ms first → dnp | complete one at a time ms first → dnp | complete 8 queued ms / solve first → dnp | kernel cycles first → dnp |
|---|---|---|---|---|---|---|
| chr1 | native, 16; 12 (10 warm) | 4.836 → 2.956 (32) | 9.156 → 9.305 | 14.183 → 12.449 | 10.916 → 9.095 | 178,464 → 178,396 (-0.04 %) |
| chr2 | native, 16; 12 (10 warm) | 4.737 → 2.843 (32) | 9.343 → 9.044 | 14.340 → 12.067 | 11.101 → 8.836 | 173,204 → 172,991 (-0.12 %) |
| chr3 | native, 16; 12 (10 warm) | 4.667 → 2.779 (32) | 6.785 → 7.996 | 11.767 → 11.017 | 9.642 → 8.337 | 142,469 → 142,614 (+0.10 %) |
| chr4 | native, 16; 12 (10 warm) | 3.728 → 2.258 (32) | 7.591 → 7.521 | 11.475 → 10.004 | 9.075 → 7.494 | 152,193 → 152,264 (+0.05 %) |
| chr5 | numpy, 8; summary line only | 8.948 → 2.493 (32) | 6.373 → 7.442 | 16.483 → 10.170 | 14.239 → 7.865 | 133,610 → 133,486 (-0.09 %) |
| chr6 | native, 16; 12 (10 warm) | 3.902 → 2.362 (32) | 5.650 → 5.650 | 9.808 → 8.251 | 7.903 → 6.415 | 128,270 → 128,366 (+0.07 %) |
| chr7 | native, 16; 12 (10 warm) | 3.608 → 2.217 (32) | 6.217 → 6.160 | 10.090 → 8.621 | 8.086 → 6.589 | 125,280 → 125,108 (-0.14 %) |
| chr8 | native, 16; 12 (10 warm) | 3.482 → 2.120 (32) | 5.758 → 5.661 | 9.545 → 8.009 | 7.726 → 6.289 | 126,598 → 126,596 (-0.00 %) |
| chr9 | native, 16; 12 (10 warm) | 3.174 → 1.898 (32) | 5.178 → 5.156 | 8.639 → 7.274 | 7.014 → 5.772 | 112,499 → 112,562 (+0.06 %) |
| chr10 | native, 16; 12 (10 warm) | 3.140 → 1.923 (32) | 5.271 → 4.767 | 8.734 → 6.903 | 6.939 → 5.409 | 117,569 → 117,543 (-0.02 %) |
| chr11 | native, 16; 12 (10 warm) | 3.234 → 1.930 (32) | 5.259 → 5.385 | 8.817 → 7.552 | 7.075 → 5.817 | 110,216 → 110,154 (-0.06 %) |
| chr12 | native, 16; 12 (10 warm) | 3.281 → 2.007 (32) | 5.268 → 5.601 | 8.834 → 7.811 | 7.022 → 5.921 | 114,303 → 114,244 (-0.05 %) |
| chr13 | native, 16; 12 (10 warm) | 2.326 → 2.399 (16) | 3.963 → 4.168 | 6.475 → 6.865 | 5.202 → 5.438 | 93,583 → 93,492 (-0.10 %) |
| chr14 | native, 16; 12 (10 warm) | 2.240 → 1.314 (32) | 3.909 → 3.697 | 6.439 → 5.212 | 5.124 → 3.953 | 100,990 → 100,744 (-0.24 %) |
| chr15 | native, 16; 12 (10 warm) | 2.157 → 1.263 (32) | 3.747 → 3.865 | 6.096 → 5.365 | 4.816 → 4.094 | 104,947 → 104,924 (-0.02 %) |
| chr16 | native, 16; 12 (10 warm) | 2.024 → 2.051 (16) | 3.878 → 3.827 | 6.225 → 6.219 | 4.799 → 4.891 | 94,160 → 94,104 (-0.06 %) |
| chr17 | native, 16; 12 (10 warm) | 2.119 → 1.276 (32) | 3.819 → 3.512 | 6.247 → 4.993 | 4.913 → 3.818 | 92,866 → 92,884 (+0.02 %) |
| chr18 | native, 16; 12 (10 warm) | 1.878 → 1.892 (16) | 3.474 → 3.804 | 5.673 → 5.981 | 4.391 → 4.693 | 89,260 → 89,232 (-0.03 %) |
| chr19 | native, 32; 12 (10 warm) | 0.924 → 0.972 (32) | 3.218 → 2.969 | 4.366 → 4.168 | 3.047 → 2.945 | 86,446 → 86,448 (+0.00 %) |
| chr20 | native, 16; 12 (10 warm) | 1.552 → 1.609 (16) | 3.218 → 3.104 | 5.099 → 5.045 | 3.736 → 3.758 | 81,268 → 81,297 (+0.04 %) |
| chr21 | native, 16; 12 (10 warm) | 1.012 → 0.654 (32) | 2.442 → 2.440 | 3.747 → 3.325 | 2.519 → 2.139 | 65,580 → 65,590 (+0.02 %) |
| chr22 | native, 16; 12 (10 warm) | 0.993 → 0.985 (16) | 2.526 → 2.319 | 3.822 → 3.596 | 2.560 → 2.279 | 68,312 → 68,311 (-0.00 %) |

SUMMARY 21 native-before (chr5 apart): pack 0.59-1.05 (median 0.61); link one 0.90-1.18 (median 0.99); complete one 0.79-1.06 (median 0.88); queued 0.77-1.07 (median 0.83); link queued 0.81-1.14 (median 1.00)
  native 16 -> 16 (5): link one 0.92-1.09 (median 0.99), link queued 0.81-1.12 (median 1.01)
  native 16 -> 32 (15): link one 0.90-1.18 (median 1.00), link queued 0.91-1.14 (median 1.00)
per chr ms deltas (dnp - first): pack, link one, unpack+rest = complete - pack - link:
  chr1: pack -1.880 link +0.149 complete -1.734 other -0.003
  chr2: pack -1.894 link -0.299 complete -2.273 other -0.080
  chr3: pack -1.888 link +1.211 complete -0.750 other -0.073
  chr4: pack -1.470 link -0.070 complete -1.471 other +0.069
  chr5: pack -6.455 link +1.069 complete -6.313 other -0.927
  chr6: pack -1.540 link +0.000 complete -1.557 other -0.017
  chr7: pack -1.391 link -0.057 complete -1.469 other -0.021
  chr8: pack -1.362 link -0.097 complete -1.536 other -0.077
  chr9: pack -1.276 link -0.022 complete -1.365 other -0.067
  chr10: pack -1.217 link -0.504 complete -1.831 other -0.110
  chr11: pack -1.304 link +0.126 complete -1.265 other -0.087
  chr12: pack -1.274 link +0.333 complete -1.023 other -0.082
  chr13: pack +0.073 link +0.205 complete +0.390 other +0.112
  chr14: pack -0.926 link -0.212 complete -1.227 other -0.089
  chr15: pack -0.894 link +0.118 complete -0.731 other +0.045
  chr16: pack +0.027 link -0.051 complete -0.006 other +0.018
  chr17: pack -0.843 link -0.307 complete -1.254 other -0.104
  chr18: pack +0.014 link +0.330 complete +0.308 other -0.036
  chr19: pack +0.048 link -0.249 complete -0.198 other +0.003
  chr20: pack +0.057 link -0.114 complete -0.054 other +0.003
  chr21: pack -0.358 link -0.002 complete -0.422 other -0.062
  chr22: pack -0.008 link -0.207 complete -0.226 other -0.011
SUMMARY all 22, dnp / first: pack 0.28-1.05 (median 0.61); link one 0.90-1.18 (median 0.99); complete one 0.62-1.06 (median 0.87); queued 0.55-1.07 (median 0.83); cycles -0.24 … +0.10 % (mean abs 0.06 %)
  first native 16 -> dnp 16 threads (5: chr13,chr16,chr18,chr20,chr22): pack 0.99-1.04 (median 1.01), complete one 0.94-1.06 (median 1.00), queued 0.89-1.07 (median 1.02)
  first native 16 -> dnp 32 threads (15: chr1,chr2,chr3,chr4,chr6,chr7,chr8,chr9,chr10,chr11,chr12,chr14,chr15,chr17,chr21): pack 0.59-0.65 (median 0.61), complete one 0.79-0.94 (median 0.85), queued 0.77-0.86 (median 0.82)
  first native 32 -> dnp 32 threads (1: chr19): pack 1.05-1.05 (median 1.05), complete one 0.95-0.95 (median 0.95), queued 0.97-0.97 (median 0.97)
  first numpy 8 -> dnp 32 threads (1: chr5): pack 0.28-0.28 (median 0.28), complete one 0.62-0.62 (median 0.62), queued 0.55-0.55 (median 0.55)
dnp complete one at a time: 3.33-12.45 (median 7.09) queued: 2.14-9.10 (median 5.61)
first complete one at a time: 3.75-16.48 (median 8.69) queued: 2.52-14.24 (median 6.98)
dnp pack ms/useful MB 16: 0.11-0.12 (median 0.11) 32: 0.06-0.07 (median 0.07)
first pack ms/useful MB native 16: 0.10-0.12 (median 0.11)
chr1 first 14.183 10.916 16 (outputs) dnp 12.449 9.095 32 (pack)
chr21 first 3.747 2.519 16 (outputs) dnp 3.325 2.139 32 (pack)
