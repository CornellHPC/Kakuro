// twin_logic.h — the main thread of one DLD PE (trsv/dld/pe_program.csl: schedule(), the completion tasks) as plain C:
// the same state machine, emitting the kernel's ev() points instead of running the work. Square kernel,
// COMBINE = 1, COLBUF = 2, AUTOZERO = 1, TRIM = 0, XTAB = 1, no batch (twin_replay.py checks the build).
//
// twin_mir copy: the stored-once operator (MIRROR = 1), one half at a time (Tab.mode):
//   0  the square solve (as trsv/dld/twin)
//   1  the UP half of a mirror build: the same code; the PE's end is its ev(14, 1) (down_begin) instead of stamp(1)
//   2  the DOWN half, in the TRANSPOSED frame (PE index py * S + px, tables by mir_prep.py: the chunks backwards,
//      the two classes swapped, need from need_d). The kernel's DOWN is UP's state machine with select_role_down
//      (= select_role with px and py swapped), red_len / rcv_len / pack_ready on the swapped tables and the same
//      ev() ids in the same order, so the logic below runs it unchanged. What differs:
//        - the half starts at ev(14, 1) inside the task that found UP complete: down_begin's tail (two CHUNK
//          buffers zeroed where UP's role zeroed at its packs and DOWN's does not: F_BZ / F_BZLEN), that task's
//          ev(13), then the progress task: a leading TASK_END segment
//        - no round stamps (ts_r = NR)
//        - the end: up_restore (ev(14, 2); two buffers zeroed where DOWN's role zeroed at its packs and UP's does
//          not), ev(14, 15), stamp(1): one FINISH segment with F_BZ / F_BZLEN
//        - both segments run a select_role: F_ROLE (its branches)
//   3  as 2, for the kernel of the builds c21_mirp / c21_mirt / c1_mirt: up_restore zeroes
//      the two buffers on every PE whose UP role does not zero at its packs (the chip's log: 805 cycles from
//      ev(14, 2) to ev(14, 15) on the members, 183 on the combining leaders; mir_bz.py)
//
// A task is run to its end at once: every branch depends only on the PE's own counters, which only its own tasks
// change, and tasks do not interleave. The result is a list of segments, one per ev() point: the event, the op the
// kernel issues right after it, and what the code did since the event before (features: which term of each
// condition ended it, loop iterations, the work counts). A segment's cost is a linear function of its features
// (fitted on the chip's own log by twin.py, per pair of events).
#ifndef TWIN_LOGIC_H
#define TWIN_LOGIC_H
#include <stdint.h>
#include <string.h>

enum { EV_COL_ISSUE = 0, EV_COL_DONE, EV_APPLY_END, EV_PACK_START, EV_PACK_END, EV_S1_ISSUE, EV_S1_DONE, EV_S2_ISSUE,
       EV_S2_DONE, EV_LOC_END, EV_BC_ISSUE, EV_BC_DONE, EV_ROOT_APPLY_END, EV_TASK_END,
       EV_START = 14,       // pseudo: stamp(0), the PE's start
       EV_FINISH = 15,      // pseudo: stamp(1), the PE's end
       NEV = 16 };
enum { ACT_NONE = 0, ACT_ISSUE_COL, ACT_ISSUE_S2, ACT_ISSUE_COMBINE, ACT_ISSUE_BC, ACT_FINISH };
enum { TASK_PROGRESS = 0, TASK_COL_DONE, TASK_S1_DONE, TASK_S2_DONE, TASK_BC_DONE };

// features of a segment (counts since the event before)
enum { F_ICOL1 = 0, F_ICOL2, F_ICOL3, F_ICOLP,          // issue_col(): the term that ended the condition / passed
       F_ISTG1, F_ISTG2, F_ISTG3, F_ISTGP,              // issue_stages()
       F_PACK1, F_PACK2, F_PACK3, F_PACK4, F_PACKP,     // the pack loop's condition
       F_TS1, F_TS2, F_TS3, F_TSIT,                     // the round-stamp loop
       F_FIN1, F_FIN2, F_FIN3, F_FIN4, F_FIN5,          // the finish condition
       F_SFIN,                                          // schedule() on a finished PE
       F_BCPEND,                                        // the diagonal found its multicast busy
       F_NZ, F_HASNZ, F_Y,                              // apply_chunk
       F_RED, F_HASRED, F_X, F_ZLEN, F_ZERO,            // pack_chunk
       F_LOC, F_HASLOC,                                 // local_solve
       F_S1FIN,                                         // pack loop on a PE without stage 1 (s1_fin = n_pack)
       F_ISTGL,                                         // issue_stages() called from inside the pack loop
       F_XBLK,                                          // pack of a piece below XC (the block that adds b~ runs)
       F_S2K,                                           // the op(s) issued after the s2_issue stamp: 0 member with an
                                                        // input, 1 plain send, 2 the FIFO pair, 3 one input into buf
       F_SROOT,                                         // ... on the diagonal
       F_HASTS,                                         // the round-stamp loop ran at least once
       F_HASY,                                          // apply_chunk stored outputs (its loop ran)
       F_BZ, F_BZLEN,                                   // mode 2: the buffers zeroed at the half's start / end (words)
       F_ROLE,                                          // mode 2, the same two segments: 0 member, 1 leader with one
                                                        // op, 2 combining leader, 3 diagonal (select_role's branches)
       NFEAT };

typedef struct {
  uint8_t root, leader, has_s1, tx_has_in, s2_kind, pack_zero, side, seg_rx;
  uint8_t col_busy, s1_busy, s2_busy, bc_busy, bc_pending, finished;
  int16_t d, dmax;
  int16_t n_row, n_col, n_pack, s2_next, s1_fin, c_row, c_col, col_applied, bc_done_n, bc_pending_c, ts_r;
  int32_t ts_row_end, ts_col_end;
  uint8_t bz_start, bz_end, dn_first;         // mode 2
} PE;

typedef struct {
  int S, G, MAXCH, NR, MAXTS, XC;
  const int32_t *len_row, *len_col, *need, *red, *xc, *nz, *yc, *loc;      // [n * MAXCH]
  const int32_t *q_row, *q_col;                                           // [n * NR]
  int mode, bzw;                           // the half (see the top); words zeroed at a half's boundary (2 CHUNK)
} Tab;

typedef struct {
  uint8_t ev, act;
  int16_t piece;
  uint16_t f[NFEAT];
} Seg;

#define MAXSEG 96
typedef struct {
  PE *p;
  const Tab *T;
  int pe;
  int nseg;
  Seg seg[MAXSEG];
  uint16_t f[NFEAT];
} Ctx;

static inline void emit(Ctx *c, int ev, int piece, int act) {
  Seg *s = &c->seg[c->nseg++];
  s->ev = (uint8_t)ev;
  s->act = (uint8_t)act;
  s->piece = (int16_t)piece;
  memcpy(s->f, c->f, sizeof(c->f));
  memset(c->f, 0, sizeof(c->f));
}

static void pe_role(PE *p, int px, int py, int S, int G) {
  memset(p, 0, sizeof(*p));
  p->root = (px == py);
  if (p->root) {
    int a1 = py > 0, a2 = py + 1 < S;
    p->has_s1 = a1 && a2;
    p->s2_kind = 1;
    if (!a1 && !a2) p->s2_kind = 2;
    p->side = (a1 && !a2) ? 0 : 1;            // the single input of an edge diagonal: 0 west half, 1 east half
    p->pack_zero = 1;
    return;
  }
  p->s2_kind = 0;
  int d, dmax;
  if (px < py) { d = py - px; dmax = py; p->side = 0; }
  else { d = px - py; dmax = S - 1 - py; p->side = 1; }
  p->d = (int16_t)d;
  p->dmax = (int16_t)dmax;
  p->leader = ((d - 1) % G) == 0;
  p->seg_rx = (d < dmax) && ((d % G) != 0);
  if (p->leader) {
    p->tx_has_in = (d + G <= dmax);
    p->has_s1 = p->seg_rx;
    if (p->seg_rx && !p->tx_has_in) {         // farthest leader: one pass (COMBINE)
      p->tx_has_in = 1;
      p->has_s1 = 0;
    }
  } else {
    p->tx_has_in = p->seg_rx;
  }
  p->pack_zero = p->has_s1;                   // AUTOZERO with COMBINE
}

static inline int pe_role_class(const PE *p) {
  return p->root ? 3 : (p->leader ? (p->has_s1 ? 2 : 1) : 0);
}

static void pe_begin(PE *p, const Tab *T, int pe) {
  p->n_pack = p->s2_next = p->s1_fin = p->c_row = p->c_col = p->col_applied = p->bc_done_n = 0;
  p->s1_busy = p->s2_busy = p->col_busy = p->bc_busy = p->bc_pending = p->finished = 0;
  p->ts_r = 0;
  p->ts_row_end = T->q_row[(int64_t)pe * T->NR];
  p->ts_col_end = T->q_col[(int64_t)pe * T->NR];
  p->bz_start = p->bz_end = p->dn_first = 0;
  if (T->mode >= 2) {
    // transposed frame: this PE is the chip's (pe % S, pe / S); its UP role is pe_role with the two swapped
    PE u;
    pe_role(&u, pe % T->S, pe / T->S, T->S, T->G);
    p->bz_start = u.pack_zero && !p->pack_zero;       // down_begin: if (!pack_zero and up_pz) zero buf0, buf1
    p->bz_end = !u.pack_zero && (p->pack_zero || T->mode == 3);   // up_restore: if (!pack_zero and dn_pz) ...
                                                      // (mode 3: if (!pack_zero))
    p->dn_first = 1;
    p->ts_r = (int16_t)T->NR;                         // down_begin: ts_r = NR (no round stamps in DOWN)
  }
}

#define TB(name, c) (T->name[(int64_t)c_->pe * T->MAXCH + (c)])

static void issue_col(Ctx *c_) {
  PE *p = c_->p;
  if (p->root) { c_->f[F_ICOL1]++; return; }
  if (p->col_busy) { c_->f[F_ICOL2]++; return; }
  if (!(p->c_col < p->n_col)) { c_->f[F_ICOL3]++; return; }
  c_->f[F_ICOLP]++;
  p->col_busy = 1;
  emit(c_, EV_COL_ISSUE, p->c_col, ACT_ISSUE_COL);
}

static void issue_stages(Ctx *c_, int inloop) {
  PE *p = c_->p;
  if (inloop) c_->f[F_ISTGL]++;
  if (p->s2_busy) { c_->f[F_ISTG1]++; return; }
  if (p->s1_busy) { c_->f[F_ISTG2]++; return; }
  if (!(p->s2_next < p->n_pack)) { c_->f[F_ISTG3]++; return; }
  c_->f[F_ISTGP]++;
  if (p->has_s1) {
    p->s1_busy = p->s2_busy = 1;
    emit(c_, EV_S1_ISSUE, p->s2_next, ACT_NONE);
    emit(c_, EV_S2_ISSUE, p->s2_next, ACT_ISSUE_COMBINE);
    c_->f[F_S2K] = 2;
  } else {
    p->s2_busy = 1;
    emit(c_, EV_S2_ISSUE, p->s2_next, ACT_ISSUE_S2);
    c_->f[F_S2K] = p->root ? 3 : (p->tx_has_in ? 0 : 1);
  }
  c_->f[F_SROOT] = p->root;
  p->s2_next++;
}

static void issue_bcast(Ctx *c_, int c) {
  PE *p = c_->p;
  p->bc_busy = 1;
  emit(c_, EV_BC_ISSUE, c, ACT_ISSUE_BC);
}

static void apply_feat(Ctx *c_, int cc) {
  const Tab *T = c_->T;
  int nz = TB(nz, cc), y = TB(yc, cc);
  c_->f[F_NZ] += (uint16_t)nz;
  c_->f[F_HASNZ] += nz > 0;
  c_->f[F_Y] += (uint16_t)y;
  c_->f[F_HASY] += y > 0;
}

static void schedule(Ctx *c_) {
  PE *p = c_->p;
  const Tab *T = c_->T;
  if (p->finished) { c_->f[F_SFIN]++; return; }
  issue_col(c_);
  issue_stages(c_, 0);
  for (;;) {
    if (!(p->n_pack < p->n_row)) { c_->f[F_PACK1]++; break; }
    if (!(p->n_pack < p->c_row + 2)) { c_->f[F_PACK2]++; break; }
    if (!(p->col_applied >= TB(need, p->n_pack))) { c_->f[F_PACK3]++; break; }
    if (p->root && !(p->bc_done_n + 2 > p->n_pack)) { c_->f[F_PACK4]++; break; }
    c_->f[F_PACKP]++;
    emit(c_, EV_PACK_START, p->n_pack, ACT_NONE);
    int red = TB(red, p->n_pack), x = TB(xc, p->n_pack);
    c_->f[F_RED] += (uint16_t)red;
    c_->f[F_HASRED] += red > 0;
    c_->f[F_X] += (uint16_t)x;
    if (p->n_pack < T->XC) c_->f[F_XBLK]++;
    if (p->pack_zero) {
      c_->f[F_ZERO]++;
      c_->f[F_ZLEN] += (uint16_t)TB(len_row, p->n_pack);
    }
    emit(c_, EV_PACK_END, p->n_pack, ACT_NONE);
    p->n_pack++;
    if (!p->has_s1) { p->s1_fin = p->n_pack; c_->f[F_S1FIN]++; }
    issue_stages(c_, 1);
  }
  for (;;) {
    if (!(p->ts_r < T->NR)) { c_->f[F_TS1]++; break; }
    if (!(p->c_row >= p->ts_row_end)) { c_->f[F_TS2]++; break; }
    if (!(p->col_applied >= p->ts_col_end)) { c_->f[F_TS3]++; break; }
    c_->f[F_TSIT]++;
    c_->f[F_HASTS] = 1;
    p->ts_r++;
    if (p->ts_r < T->NR) {
      p->ts_row_end += T->q_row[(int64_t)c_->pe * T->NR + p->ts_r];
      p->ts_col_end += T->q_col[(int64_t)c_->pe * T->NR + p->ts_r];
    }
  }
  if (p->c_row != p->n_row) { c_->f[F_FIN1]++; return; }
  if (p->col_applied != p->n_col) { c_->f[F_FIN2]++; return; }
  if (p->bc_busy) { c_->f[F_FIN3]++; return; }
  if (p->bc_pending) { c_->f[F_FIN4]++; return; }
  if (p->ts_r < T->NR) { c_->f[F_FIN5]++; return; }
  p->finished = 1;
  if (T->mode >= 2) {
    if (p->bz_end) { c_->f[F_BZ] = 1; c_->f[F_BZLEN] = (uint16_t)T->bzw; }
    c_->f[F_ROLE] = pe_role_class(p);
  }
  emit(c_, EV_FINISH, 0, ACT_FINISH);
}

// Runs one task. seg[0] is the task's first ev() (its start), except for TASK_PROGRESS, which has none.
static void run_task(Ctx *c_, int task) {
  PE *p = c_->p;
  const Tab *T = c_->T;
  c_->nseg = 0;
  memset(c_->f, 0, sizeof(c_->f));
  switch (task) {
  case TASK_PROGRESS:
    if (T->mode >= 2 && p->dn_first) {        // the tail of down_begin and the ev(13) of the task that called it
      p->dn_first = 0;
      if (p->bz_start) { c_->f[F_BZ] = 1; c_->f[F_BZLEN] = (uint16_t)T->bzw; }
      c_->f[F_ROLE] = pe_role_class(p);
      emit(c_, EV_TASK_END, 0, ACT_NONE);
    }
    schedule(c_);
    break;
  case TASK_COL_DONE: {
    int cc = p->c_col;
    emit(c_, EV_COL_DONE, cc, ACT_NONE);
    p->c_col++;
    p->col_busy = 0;
    issue_col(c_);
    apply_feat(c_, cc);
    emit(c_, EV_APPLY_END, cc, ACT_NONE);
    p->col_applied++;
    schedule(c_);
    break;
  }
  case TASK_S1_DONE:
    emit(c_, EV_S1_DONE, p->s1_fin, ACT_NONE);
    p->s1_busy = 0;
    p->s1_fin++;
    schedule(c_);
    break;
  case TASK_S2_DONE: {
    int c = p->c_row;
    emit(c_, EV_S2_DONE, c, ACT_NONE);
    if (p->root) {
      int lc = TB(loc, c);
      c_->f[F_LOC] += (uint16_t)lc;
      c_->f[F_HASLOC] += lc > 0;
      emit(c_, EV_LOC_END, c, ACT_NONE);
      if (T->S > 1) {
        if (p->bc_busy) {
          p->bc_pending = 1;
          p->bc_pending_c = (int16_t)c;
          c_->f[F_BCPEND]++;
        } else {
          issue_bcast(c_, c);
        }
      } else {
        p->bc_done_n++;
      }
      apply_feat(c_, c);
      emit(c_, EV_ROOT_APPLY_END, c, ACT_NONE);
      p->col_applied++;
    }
    p->c_row++;
    p->s2_busy = 0;
    schedule(c_);
    break;
  }
  case TASK_BC_DONE:
    emit(c_, EV_BC_DONE, p->bc_done_n, ACT_NONE);
    p->bc_busy = 0;
    p->bc_done_n++;
    if (p->bc_pending) {
      p->bc_pending = 0;
      issue_bcast(c_, p->bc_pending_c);
    }
    schedule(c_);
    break;
  }
  emit(c_, EV_TASK_END, 0, ACT_NONE);
}
#endif
