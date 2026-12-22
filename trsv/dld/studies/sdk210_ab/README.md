# Placer constant sets A/B (SDK 2.10 refit)

The placer `dld_place.py` has two constant sets: `--consts sdk14` (fitted on SDK 1.4.0 builds) and `--consts sdk210`
(refitted on SDK 2.10 runs). The study places chr21 (F64 cut 9, λ 2) and chr1 (F128 cut 10, λ 4) with each set,
scores each schedule (and the production one) with `lane_fit.py predict --build sdk210`, then builds both placements
with the container `cslc` and runs one CS-3 job each (12 timed solves behind a barrier, `--save-times`).

Lane model (sdk210) at equal λ: chr21 old 51,424 (= production, chip 52,031) / new 51,812; chr1 old 129,262
(= production, chip 130,500) / new 129,694. Decision rule (set before the runs): |new / old − 1| < 1 %: equal, keep the sdk210 default; new faster by ≥ 1 %
on both: keep sdk210; new slower by ≥ 1 % on either: an open question.

`ab_read.py [hw dir]` reads the jobs' logs and prints, per genome, the median over the 12 timed solves of the
max-over-PEs solve cycles for both placements, with the rule's verdict.
