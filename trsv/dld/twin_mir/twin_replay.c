// twin_replay.c — replay the main thread of every PE against the chip's event log (twin.py: replay()).
// For every PE: run the kernel's task logic (twin_logic.h) task by task, in the order the log holds; the events the
// logic emits must be the log's events, one for one (id and piece). Each pair of consecutive events is a segment:
// its measured duration, its features and the stream ops in flight go to the output arrays (PEs px*S+py with
// pe % stride == phase), for the cost fit.
//   gcc -O2 -shared -fPIC -o libtwin_replay.so twin_replay.c
#include <stdint.h>
#include <stdlib.h>
#include "twin_logic.h"

typedef struct {
  int64_t n_seg;            // segments written
  int64_t n_seg_all;        // segments of all PEs
  int64_t n_mismatch;       // PEs whose log does not match the logic
  int64_t n_unfinished;     // PEs not finished at the end of their log
  int32_t mm_pe[16], mm_i[16], mm_want_ev[16], mm_want_pc[16], mm_got_ev[16], mm_got_pc[16], mm_task[16];
} ReplayOut;

int replay(int S, int G, int MAXCH, int NR, int XC, int PROF,
           const int32_t *len_row, const int32_t *len_col, const int32_t *need, const int32_t *red, const int32_t *xc,
           const int32_t *nz, const int32_t *yc, const int32_t *loc, const int32_t *q_row, const int32_t *q_col,
           const int16_t *n_row, const int16_t *n_col, int mode, int bzw, const uint8_t *skip, int32_t *mm_at,
           const int8_t *ids, const int16_t *pcs, const int32_t *tt, const int32_t *n_ev, const int32_t *end,
           int stride, int phase, int64_t cap,
           uint8_t *o_pair, int32_t *o_dur, uint8_t *o_flags, int32_t *o_pe, int16_t *o_piece, int32_t *o_t0,
           uint16_t *o_feat, ReplayOut *R) {
  Tab T = { S, G, MAXCH, NR, NR, XC, len_row, len_col, need, red, xc, nz, yc, loc, q_row, q_col, mode, bzw };
  int n = S * S;
  memset(R, 0, sizeof(*R));
  Ctx C;
  C.T = &T;
  for (int pe = 0; pe < n; pe++) {
    PE P;
    int px = pe / S, py = pe % S;
    pe_role(&P, px, py, S, G);
    P.n_row = n_row[pe];
    P.n_col = n_col[pe];
    pe_begin(&P, &T, pe);
    C.p = &P;
    C.pe = pe;
    const int8_t *id = ids + (int64_t)pe * PROF;
    const int16_t *pc = pcs + (int64_t)pe * PROF;
    const int32_t *t = tt + (int64_t)pe * PROF;
    int ne = n_ev[pe];
    int i = 0, prev_ev = EV_START, fl = 0, bad = 0;
    int32_t prev_t = 0;
    int keep = (pe % stride) == phase;
    if (mm_at) mm_at[pe] = -1;
    int task = TASK_PROGRESS;
    for (;;) {
      run_task(&C, task);
      for (int k = 0; k < C.nseg && !bad; k++) {
        Seg *s = &C.seg[k];
        int32_t tc;
        int sk = 0;                        // the segment ends at a window seam of a merged log: not for the fit
        if (s->ev == EV_FINISH) {
          tc = end[pe];
        } else {
          // a log that ends at the finish (the mirror kernel's reader drops what follows ev(14, 15))
          if (i >= ne && P.finished && s->ev == EV_TASK_END && k == C.nseg - 1) break;
          if (skip) sk = skip[(int64_t)pe * PROF + (i < ne ? i : 0)];
          if (i >= ne || id[i] != (int8_t)s->ev || pc[i] != (int16_t)(s->piece & 0xFFF)) {
            if (R->n_mismatch < 16) {
              int m = (int)R->n_mismatch;
              R->mm_pe[m] = pe; R->mm_i[m] = i; R->mm_want_ev[m] = s->ev; R->mm_want_pc[m] = s->piece;
              R->mm_got_ev[m] = i < ne ? id[i] : -1; R->mm_got_pc[m] = i < ne ? pc[i] : -1; R->mm_task[m] = task;
            }
            R->n_mismatch++;
            if (mm_at) mm_at[pe] = i;
            bad = 1;
            break;
          }
          tc = t[i];
          i++;
        }
        if (s->ev == EV_COL_DONE) fl &= ~1;
        else if (s->ev == EV_S1_DONE) fl &= ~2;
        else if (s->ev == EV_S2_DONE) fl &= ~4;
        else if (s->ev == EV_BC_DONE) fl &= ~8;
        R->n_seg_all++;
        if (keep && !sk && R->n_seg < cap) {
          int64_t q = R->n_seg++;
          o_pair[q] = (uint8_t)(prev_ev * 16 + s->ev);
          o_dur[q] = tc - prev_t;
          o_flags[q] = (uint8_t)fl;
          o_pe[q] = pe;
          o_piece[q] = s->piece;
          o_t0[q] = prev_t;
          memcpy(o_feat + q * NFEAT, s->f, sizeof(s->f));
        }
        if (s->act == ACT_ISSUE_COL) fl |= 1;
        else if (s->act == ACT_ISSUE_COMBINE) fl |= 6;
        else if (s->act == ACT_ISSUE_S2) fl |= 4;
        else if (s->act == ACT_ISSUE_BC) fl |= 8;
        prev_ev = s->ev;
        prev_t = tc;
      }
      if (bad || i >= ne) break;
      int e = id[i];
      if (e == EV_COL_DONE) task = TASK_COL_DONE;
      else if (e == EV_S1_DONE) task = TASK_S1_DONE;
      else if (e == EV_S2_DONE) task = TASK_S2_DONE;
      else if (e == EV_BC_DONE) task = TASK_BC_DONE;
      else {
        if (R->n_mismatch < 16) {
          int m = (int)R->n_mismatch;
          R->mm_pe[m] = pe; R->mm_i[m] = i; R->mm_want_ev[m] = -2; R->mm_want_pc[m] = 0;
          R->mm_got_ev[m] = e; R->mm_got_pc[m] = pc[i]; R->mm_task[m] = -1;
        }
        R->n_mismatch++;
        if (mm_at) mm_at[pe] = i;
        bad = 1;
        break;
      }
    }
    if (!bad && !P.finished) R->n_unfinished++;
  }
  return 0;
}

int twin_nfeat(void) { return NFEAT; }
