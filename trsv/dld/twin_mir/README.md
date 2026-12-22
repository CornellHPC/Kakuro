# twin_mir — T_op of the stored-once (MIRROR) operator from the twin

`dld_solve` of a `compile_dld.py --mirror` build = the UP solve, then DOWN on UP's tables (transposed dataflow,
perpendicular routes, `--qrole`). The twin runs it as **two passes of the square-solve engine**:

1. UP: the square solve; a PE's end is its `ev(14, 1)` (down_begin).
2. DOWN in the transposed frame (PE index `py * S + px`): `select_role_down` is `select_role` with px and py
   swapped and the ev ids / order are UP's, so DOWN is a square solve on transposed tables
   (`mir_prep.py`: lengths, counts and `need_d` backwards), every PE started at its own UP end.

T_op = max over PEs of (UP end + DOWN duration), as the driver's `get_total()`.

Everything here is a copy of `trsv/dld/twin/` plus the mirror changes; nothing in `trsv/dld/twin/` is edited.
Work files (tables, half logs, costs, `run_*.log`, `res_*.npz`) go in one directory per build (`$W` below).

| file | what |
|---|---|
| `twin_logic.h` | `Tab.mode` (0 square, 1 UP half, 2 DOWN with the source's up_restore rule, 3 DOWN with the rule both chips show), features `bz`, `bzlen`, `role`; DOWN's leading task_end segment and its finish |
| `twin_replay.c/.py` | replay of a half's log through the logic (`mode`), seam flags of merged logs (`skip`), mismatch positions |
| `twin_sim.c`, `twin.py` | the engine = the main twin's with `multi` + `start_frac` / `fin_frac` (marker ev()s in a half's first / last segment), `mode`, die boundaries swapped for the transposed frame |
| `mir_prep.py` | tables of the two passes; the profiled log split into halves; `chip_halves.npz`; T1 from the log |
| `mir_run.py` | the two passes, T_op, per-half comparison with the chip (`--dn-from-chip --skip-up`: DOWN alone from the chip's UP ends) |
| `mir_pca.py` | PCA / Lanczos launch totals from the twin's T_op through `../twin/pca/pca_model.py` |
| `mir_abs.py` | T_op per PE on its own clock, twin - chip maps; where the maximum sits |
| `mir_band.py`, `mir_last.py`, `mir_bcrate.py`, `mir_xhome.py`, `mir_throttle.py` | the DOWN half's last piece: diagonal events by class band, the lane's latest issuer, the multicast's rate by class, events by lane group |
| `mir_hop.py` | leader hop and multicast travel of short pieces, chip against twin, by axis and direction |
| `mir_bz.py` | the zeroing at down_begin / up_restore by role (chip log) |
| `mir_diag.py`, `mir_ev.py`, `mir_piece.py`, `mir_look.py`, `mir_lane.py`, `mir_pe.py`, `mir_colbusy.py` | where a half differs from the chip: by PE row / column, by piece, one lane, one column, one PE |

## Commands (16 threads, one run at a time)

```bash
B=<stored-once build dir, logged> ; W=<work dir>
python3 dump_tables.py $B --out $W/twin_tables.npz                       # host plan (chr21 156 s, chr1 627 s)
python3 mir_prep.py $W/twin_tables.npz --out $W --log $B/prof_op_0.npz   # halves, chip_halves.npz, T1 / T1L
python3 twin_replay.py $W/up_log.npz $W/up_tables.npz --out $W/costs_up.npz   # 0 mismatches is the bar
python3 twin_replay.py $W/dn_log.npz $W/dn_tables.npz --out $W/costs_dn.npz
C="--costs-up $W/costs_up.npz --costs-dn $W/costs_dn.npz --start <start.npz: the main twin's start_model fit of the build>"
# chr21. chr1: --t1 1113,630, logged --set ev_log=44,ev_sim=44,multi=1; no log --set ev_log=48,multi=1 --nolog --chip-total 277239
# columns of the table: --set multi=0 (the engine without `multi`); candidate set --set multi=1,use_cls=2,bc_free=40,ks_bp=0.74
# kgp1 (held out): chr21's costs and start, --align 41,34 --nolog, in kgp1's own work dir
python3 mir_run.py $W $C --t1 1108,471 --set multi=1 --threads 16 --tag log_v4 --out $W/res_log_v4.npz
python3 mir_run.py $W $C --t1 1108,471 --set multi=1 --threads 16 --nolog --chip-total 95671 --tag nolog_v4 --out $W/res_nolog_v4.npz
python3 mir_run.py $W $C --t1 1108,471 --set multi=1 --threads 16 --events --save-up-log $W/twin_up_full_v4e.npz \
    --save-dn-log $W/twin_dn_full_v4e.npz --tag log_v4e --out $W/res_log_v4e.npz          # the twin's events saved
python3 mir_run.py $W $C --t1 1108,471 --set multi=1 --threads 16 --dn-from-chip --skip-up \
    --save-dn-log $W/twin_dn_alone_v4e.npz --tag dnchip_v4e --out $W/res_dnchip_v4e.npz    # DOWN alone from the chip's UP ends
python3 mir_abs.py $W $W/res_log_v4.npz
python3 mir_last.py $W/dn_log.npz $W/twin_dn_full_v4e.npz $W/dn_tables.npz $W/res_log_v4e.npz
python3 mir_bcrate.py $W/dn_log.npz $W/twin_dn_full_v4e.npz $W/dn_tables.npz --piece 9
python3 mir_pca.py --t-op chr21=96273,chr1=<twin> --t-op-log chr21=105285,chr1=305607 --t-op-held kgp1=101381
```

## Results (engine = the main twin's with `multi=1` unless stated; costs fitted on each build's own profiled log)

Logic: chr21 0 mismatches on all 570,025 PEs in both halves; chr1 mismatches only at the window splices of its log.

| build (chip: launches, median) | chip | twin `multi=1` | % | `multi=0` | candidate set |
|---|---|---|---|---|---|
| chr21 logged, c21_mirp (3) | 104,955 | 105,285 | +0.31 | 105,518 (+0.54) | 105,792 (+0.80) |
| – UP end (max over PEs) | 53,657 | 53,427 | −0.43 | +0.11 | −0.65 |
| – DOWN (max over PEs) | 58,378 | 59,057 | +1.16 | +1.13 | +1.94 |
| chr21 no log, c21_mirt (3) | 95,657 | 96,273 | +0.64 | 96,519 (+0.90) | 97,040 (+1.45) |
| chr1 logged, c1_mirp (7) | 308,491 | 305,607 | −0.93 | – | 304,228 (−1.38; UP −0.24, DOWN −2.63) |
| – UP end / DOWN (spliced timeline 150,249 / 159,154) | | 149,461 / 156,758 | −0.52 / −1.51 | | |
| chr1 no log, c1_mirt (3), ev() 48 | 277,136 | 277,194 | +0.02 | – | – |
| chr1 no log, ev() 44 | 277,136 | 281,351 | +1.52 | – | – |
| kgp1 (held out, ALIGN 0, no operator launch; chr21's costs) | 98,621–99,551 implied | 102,035 (101,381 without the corner PE's launch offset) | +2.5…+3.5 (+1.8…+2.8) | | |

candidate set = `multi=1,use_cls=2,bc_free=40,ks_bp=0.74` (the main twin's, not frozen).

PCA / Lanczos launch totals through `pca_model.py` with the twin's T_op (a, b of R(nf) = a + b nf from the OTHER
genome's single-step launches; d, F_u measured): chr21 no log +0.24…+0.85 %, chr21 logged −0.41…+0.35 %, chr1 logged
−0.36…−0.88 %, chr1 no log −0.45…+0.11 % (ev 48; about +1.0…+1.5 % at ev 44); 20 launches / runs, |err| mean 0.41 %,
max 0.88 %. With the chip's own T_op the decomposition is within 0.44 % (no log) / 0.64 % (logged). kgp1 (6 runs /
launches): +2.1…+2.6 % (T_op 102,035), +1.6…+2.1 % (101,381).

What the numbers rest on:

- **chr21 within 1 % through cancellation.** UP ends early (−0.43 %), DOWN runs long (+1.16 %). Per PE the T_op error
  is bimodal by class: +350…+500 cycles for classes below ~470, −170…−270 from 530 on (`mir_abs.py`); the chip's
  maximum is at (1, 749) where the twin is −263, the twin's at (712, 36) where it is +648. A class's last DOWN piece
  is fed by the far side's columns, so UP's end error by class (−350 for low classes, −170 for high ones) lands on
  the opposite classes of DOWN, on top of DOWN's own error.
- **DOWN's error is all in its last piece** (the sample rows; `mir_band.py`, `mir_last.py`, `mir_bcrate.py`): up to the
  diagonal's multicast of piece 9 the twin is within ±150 cycles of the chip; then the receive of that piece (1,021
  words, the receivers still pass their lane's reduce) takes 3.2 cycles per word on the chip and 4 % more in the twin
  (+122 cycles), +330…+410 in the columns of classes 650–755, which feed the latest issuers of the lanes below 530
  (+507 there); the pack that follows (17.5 cycles per nonzero) is exact. chr1's DOWN is early instead, −1.6 %,
  uniform over the wafer. Two signs: not one constant; it is the engine's sharing of a CE between streams and task
  code, calibrated on UP where the long pieces come first and have slack.
- **ev() of the chr1 logged build: 44–48 cycles**, against chr21's 37: three segments that hold one ev() and constant
  work are 7, 10–11 and 11–12 cycles longer in c1_mirp than in c21_mirp (window code). The unlogged chr1 prediction
  moves 0.37 % per cycle of it (+1.5 % at 44, 0.0 % at 48): its 1 % verdict depends on that choice. The twin's step
  from logged to unlogged is short of the chip's at either value (chr1 24,256 / 28,413 against 30,901; chr21 9,012
  against 9,261).
- Hop latency by axis (measured on neighbours, `mir_hop.py`): 2.15 cycles per hop east-west, 2.0 north-south, die
  boundary +17.5; pass 2 swaps them. By direction the chip differs by ≤ 0.1 cycle per PE (not modelled).
- Assumed: no contention between the halves (two passes); the square build's start field with T1 from the mirror log
  (chr21 1108 / 471, chr1 1113 / 630; no log: less 25 + ev); the up_restore rule both chips show (members zero two
  CHUNK buffers, ≈ 620 cycles chr21 / 475 chr1 inside every application) also for kgp1's older kernel; kgp1 from an
  aligned start, with chr21's cost model, its unaligned launches through F_u (34,855 UP segments on paths the chr21
  log never showed).
