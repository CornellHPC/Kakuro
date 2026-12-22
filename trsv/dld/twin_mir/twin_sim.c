// twin_sim.c — word-level twin of the DLD square kernel on the WSE-3 (closed loop). Driver: twin.py.
//   main thread   the kernel's task logic (twin_logic.h); a segment between two ev() points costs what the chip's
//                 own log gave for its code path (twin_replay.py), less the ev() cost for a build without the log
//   CE            one op-word per tick, round robin over the ops that can move (input word there, output space);
//                 the tick is d_idle[n] cycles, d_busy[n] while task code runs, and every word then costs the
//                 task kappa[n] cycles (n = ops that can move; opbench modes 40-45 on the CS-3)
//   row streams   a FIFO channel per sender: latency, capacity (member -> next member / leader -> next leader past
//                 G - 1 routers / leader -> diagonal); the 32-word FIFO between a combining PE's two ops
//   multicast     per column and side a line of cells (one word each, one cell per cycle, `hop` cells per PE); a
//                 word leaves a receiver's cell only when that receiver's ramp queue takes its copy (atomic fan-out)
// One cycle = events (serial), multicast lines (threads over columns), engines (threads over PE rows: an engine
// touches only its own row's channels). Every result is the same for any number of threads.
//   gcc -O3 -march=native -fopenmp -shared -fPIC -o libtwin_sim.so twin_sim.c -lm
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "twin_logic.h"

typedef struct {
  double d_idle[4], d_busy[4], kappa[4];   // by the number of ops that can move (1..3)
  double ev_log, ev_sim, ev_head;          // ev() in the logged build, in the simulated build, its part before the stamp
  double g_sw;                             // task_end stamp -> first stamp of the next (queued) task, logged build
  double w_idle;                           // an op's last word -> first stamp of its task on an idle CE, logged build
  double i_off;                            // stamp of an issue ev -> the op can move, logged build
  double hb;                               // the CE is in the task this long before its first stamp
  double hop;                              // multicast: cells per PE
  int lat_adj;                             // CE -> next CE word latency (cycles), adjacent PEs
  int lat_hop_x100;                        // leader chain: extra latency per router passed, in 1/100 cycle
  int bc_off;                              // multicast: cells before the first receiver's (ramps)
  int cap_extra;                           // channel capacity = latency + cap_extra words
  int q_in;                                // ramp queue of a multicast receiver
  int fifo_cap;
  int prio[5];                             // rank of the tasks when several are pending (lower first), by TASK_*
  int fifo;                                // 1: pending tasks run in the order their ops ended instead
  int threads;
  int64_t t_max;
  double d1_plain, d1b_plain;              // one op that can move, a plain send or receive (no add of a stream):
                                           // cycles per word, CE not in task code / in task code
  int cap0, cap_hop_x100;                  // cap0 >= 0: channel capacity = cap0 + routers * cap_hop words instead
  int lat_back;                            // a word taken at the receiver frees the sender's space this many cycles
                                           // later (adjacent PEs; + the leader chain's per-router latency)
  int col_plain;                           // 1: a lone column receive runs at the plain rates (d1_plain / d1b_plain)
  int use_cls;                             // 1: the sharing while task code runs depends on the kind of code:
  double db_cls[16], kp_cls[16];           // [4 * class + n]: class 0 @map scatter-add (apply, local solve),
  double d1b_cls[4], k1p_cls[4];           // 1 @map scatter-store (pack), 2 scalar code (the rest, task switches),
                                           // 3 the pack's zeroing @fmovs (PEs that zero at their packs);
                                           // d1b / k1p: a lone plain send
  int mc_cap_x100;                         // multicast: words a column holds per PE passed (1/100); 0: one per cell
  int eng;                                 // 1: the sharing rule of opbench modes 40-53 (CS-3):
  double a_busy, a_send, c2_busy, c3_busy; //   task code: a round serves each op that can move once; its first word
                                           //   costs a (a plain send a_send: the main thread's slice + the word),
                                           //   the second c2, the third and fourth c3
  double s_idle, p_own, p_own_send, burst; //   no task code: one op-word per s_idle cycles for the CE, and each op at
                                           //   most a word per p_own (a plain send p_own_send) with `burst` cycles
                                           //   of credit kept while it could not move
  double kap_m, kap_c, kap_c3;             //   the task code loses kap_m / kap_c / kap_c3 for the first / second /
                                           //   third op-word of a round
  double ds_sh, k_send;                    // eng 2: a plain send (the multicast, a segment's far end) has no fabric
                                           //   input and does not share with the receive ops (opbench modes 55, 58,
                                           //   CS-3: diagonal FIFO pair 2151 -> 2178 cycles with a send of
                                           //   the same 1024 words beside it, the send 1227 -> 1336; send + column
                                           //   receive: both at their lone rates). Its own clock: d1_plain alone,
                                           //   ds_sh while receive ops move, d1b_plain in task code; the task code
                                           //   loses k_send per word
  int die_x100, die_cap;                   // a link that crosses a die boundary (twin_set_die) is die_x100 / 100
                                           //   cycles longer each way, in a row and in a column (chip logs: both
                                           //   sides of every column's diagonal see 2 x 17.5 at 4 rows, 2 cycles per
                                           //   PE elsewhere); die_cap: words a row link holds more per crossing
  double a_cls[4], c2_cls[4], c3_cls[4];   // eng >= 1 with use_cls: a_busy / c2_busy / c3_busy by the kind of task
  double km_cls[4], kc_cls[4], kc3_cls[4]; //   code that runs (0 @map add: apply, local solve; 1 @map store: pack;
  double as_cls[4], ks_cls[4];             //   2 scalar code, ev(), task switches; 3 the pack of a PE that zeroes at
                                           //   its packs, with use_cls >= 2), kap_m / kap_c / kap_c3, a_send / k_send
  double share;                            // a leader's link runs over the G - 1 row links of the segment next to
                                           //   it, and a link carries one wavelet per cycle: a leader's word is
                                           //   `share` cycles later for every member word on those links per cycle
                                           //   (the members' recent rate). 0: off
  double ks_bp, bc_free;                   // the multicast's words against the diagonal's own task code: the first
                                           //   bc_free words of a piece cost it nothing more (they leave at once in
                                           //   every sample, so the path's floor has them), a word that had to wait
                                           //   for room costs ks_bp x the send's loss
  double multi;                            // 1: a PE serves a further op in the same cycle while its clock
                                           //   (next_tick) is not past it. With one op-word per cycle the costs under
                                           //   one cycle (c2, c3) lost their carry: three ops in task code ran at
                                           //   3.75 cycles per round for 1.78 + 0.74 + 0.62 = 3.14 (and 3.2 for 3.02)
  double start_frac, fin_frac;             // twin_mir: ev() calls inside the first segment after the start / the
                                           //   segment that ends at the finish (< 0: the square kernel's: ev_head /
                                           //   ev_log and 1 - that). A half of a mirror build has marker ev()s there
} Par;

typedef struct {
  int nd, nw;
  const int32_t *di, *wi;                  // feature indices: path key (2 bits each) / work terms
  int npath;
  const uint8_t *ppair;
  const uint64_t *pkey;
  const double *pbase;
  const double *coef;                      // [256 * nw]
  const double *add;                       // [256 * (1 + nd)] additive model of a pair's bases, for unseen paths
} Model;

typedef struct {
  int64_t cycles, words[4], unseen, events, cell_moves, deadlock, n_finished;
  double t_end_max;
  int64_t unseen_pair[256];
} SimOut;

enum { OP_COL = 0, OP_S1, OP_S2, OP_BC };
enum { K_NONE = 0, K_MEMBER, K_START, K_LEAD_COMBINE, K_ROOT_COMBINE, K_ROOT_SINGLE };

typedef struct { uint8_t ev, act, nts, pad; int16_t piece; float cost; } CSeg;   // nts: round stamps in the segment

// the kernel's per-round stamps (stamp(2 + ts_r) in schedule()): round_t[pe * g_round_max + r] = end of round r on the
// PE's own clock, taken at the end of the segment that holds the stamp (the stamp itself is 10-30 cycles earlier)
static float *g_round_t = NULL;
static int g_round_max = 0;
void twin_set_rounds(float *buf, int maxts) { g_round_t = buf; g_round_max = maxts; }

// die boundaries of the wafer in kernel coordinates: bx[i] lies between the PE columns bx[i] and bx[i] + 1, by[i]
// between the PE rows by[i] and by[i] + 1
static int g_nbx = 0, g_nby = 0, g_bx[64], g_by[64];
void twin_set_die(const int *bx, int nbx, const int *by, int nby) {
  g_nbx = nbx < 64 ? nbx : 64;
  g_nby = nby < 64 ? nby : 64;
  for (int i = 0; i < g_nbx; i++) g_bx[i] = bx[i];
  for (int i = 0; i < g_nby; i++) g_by[i] = by[i];
}
static inline int die_cross(const int *b, int nb, int u, int v) {
  int lo = u < v ? u : v, hi = u < v ? v : u, k = 0;
  for (int i = 0; i < nb; i++) k += (b[i] >= lo && b[i] < hi);
  return k;
}
#define CSEGMAX 28

typedef struct {
  PE L;
  double next_tick, seg_end, busy_from, busy_until, t_q, o;
  double own_next[4];                      // eng 1: each op's own earliest next word
  double out_tick;                         // eng 2: the send-only op's clock
  uint8_t rmask;                           // eng 1: ops served in the current round
  int32_t rem[4];
  int32_t in_seg, in_lead, dst;            // producer PEs of my inputs, consumer PE of my output
  uint8_t act[4], rr, fifo_n, rq, s2k;
  uint8_t in_task, task_sched, npq, prev_ev;
  uint8_t ts_done;                         // round stamps taken
  int32_t put0, put1;                      // my last two words onto my row link (cycle)
  int32_t bc_n;                            // words of the current multicast sent
  uint8_t pq[4];                           // pending tasks, oldest first
  int8_t seg_i, seg_n;
  CSeg seg[CSEGMAX];
} P_;

typedef struct {
  uint32_t sent, rcvd, vis;
  int32_t lat, cap, mask, lat_back;
  int32_t nmid, step, last_ts;             // a leader's link: PEs passed, PE index step towards the receiver
  float frac;
  int32_t *times, *ttimes;
} Chan;

typedef struct { int32_t lo, hi, n, J, x, dir, last; uint8_t *occ; int32_t *tap_h; uint8_t *capc; } Side;

typedef struct { int32_t pe, next; uint8_t type, arg; } Node;
enum { E_SEG = 0, E_TASK, E_LIVE };

typedef struct { double time; int32_t pe; } Push;
typedef struct { int64_t words[4], moves; int did, npush, cap; Push *push; char pad[64]; } TL;

#define CQ (1 << 17)

typedef struct {
  int S, n, WPR;
  uint64_t Minv;
  Tab T;
  Par par;
  Model M;
  P_ *P;
  Chan *ch;
  Side *side;
  uint64_t *abits;       // engines that may move: bit px of row py's WPR words
  uint64_t *sbits;       // sides with words in their cells
  int32_t *cq_head;
  Node *node;
  int32_t node_free, node_cap;
  int32_t *hval;
  int hmask;
  int64_t t;
  SimOut *out;
  int PROF;
  int8_t *l_ids;
  int16_t *l_pcs;
  int32_t *l_t;
  int32_t *l_n;
  double *end_t;
  double dE;
} Sim;

static inline uint64_t hmix(uint64_t pr, uint64_t key) {
  uint64_t h = key * 0x9E3779B97F4A7C15ULL ^ (pr * 0xC2B2AE3D27D4EB4FULL);
  return h ^ (h >> 29);
}

static void model_build(Sim *s) {
  int cap = 1024;
  while (cap < 4 * s->M.npath) cap <<= 1;
  s->hmask = cap - 1;
  s->hval = (int32_t *)malloc(cap * sizeof(int32_t));
  for (int i = 0; i < cap; i++) s->hval[i] = -1;
  for (int i = 0; i < s->M.npath; i++) {
    uint64_t h = hmix(s->M.ppair[i], s->M.pkey[i]) & s->hmask;
    while (s->hval[h] >= 0) h = (h + 1) & s->hmask;
    s->hval[h] = i;
  }
}

static double seg_cost(Sim *s, int prev_ev, const Seg *g) {
  const Model *M = &s->M;
  int pr = prev_ev * 16 + g->ev;
  uint64_t key = 0;
  for (int j = 0; j < M->nd; j++) key |= (uint64_t)(g->f[M->di[j]] & 3) << (2 * j);
  double b = NAN;
  uint64_t h = hmix(pr, key) & s->hmask;
  while (s->hval[h] >= 0) {
    int i = s->hval[h];
    if (M->ppair[i] == pr && M->pkey[i] == key) { b = M->pbase[i]; break; }
    h = (h + 1) & s->hmask;
  }
  if (isnan(b)) {
    const double *a = M->add + (size_t)pr * (1 + M->nd);
    b = a[0];
    if (isnan(b)) b = 150.0;
    else for (int j = 0; j < M->nd; j++) b += a[1 + j] * (g->f[M->di[j]] & 3);
    s->out->unseen++;
    s->out->unseen_pair[pr]++;
  }
  for (int j = 0; j < M->nw; j++) b += M->coef[pr * M->nw + j] * g->f[M->wi[j]];
  // the simulated build's ev(): one whole ev() lies between two stamps, less at the start / end stamps
  double frac = 1.0, hf = s->par.ev_head / s->par.ev_log;
  if (prev_ev == EV_START) frac = s->par.start_frac >= 0.0 ? s->par.start_frac : hf;
  else if (prev_ev == EV_FINISH) frac = hf;
  else if (g->ev == EV_FINISH) frac = s->par.fin_frac >= 0.0 ? s->par.fin_frac : 1.0 - hf;
  b -= s->dE * frac;
  return b < 1.0 ? 1.0 : b;
}

static inline void cq_push(Sim *s, double time, int pe, int type, int arg) {
  int64_t tc = (int64_t)ceil(time - 1e-9);
  if (tc <= s->t) tc = s->t + 1;
  int32_t i = s->node_free;
  if (i < 0) { fprintf(stderr, "twin: event pool exhausted\n"); abort(); }
  s->node_free = s->node[i].next;
  s->node[i].pe = pe;
  s->node[i].type = (uint8_t)type;
  s->node[i].arg = (uint8_t)arg;
  int b = (int)(tc & (CQ - 1));
  s->node[i].next = s->cq_head[b];
  s->cq_head[b] = i;
}

static inline int px_of(const Sim *s, int pe) { return (int)(((uint64_t)pe * s->Minv) >> 40); }
static inline void wake_xy(Sim *s, int px, int py) { s->abits[(size_t)py * s->WPR + (px >> 6)] |= 1ULL << (px & 63); }
static inline void wake_pe(Sim *s, int pe) {
  int px = px_of(s, pe);
  wake_xy(s, px, pe - px * s->S);
}
static inline void wake_xy_atomic(Sim *s, int px, int py) {
  __atomic_fetch_or(&s->abits[(size_t)py * s->WPR + (px >> 6)], 1ULL << (px & 63), __ATOMIC_RELAXED);
}

static inline void logev(Sim *s, int pe, int ev, int piece, double time) {
  s->out->events++;
  if (s->l_ids && ev < EV_START) {
    int k = s->l_n[pe];
    if (k < s->PROF) {
      int64_t q = (int64_t)pe * s->PROF + k;
      s->l_ids[q] = (int8_t)ev;
      s->l_pcs[q] = (int16_t)piece;
      s->l_t[q] = (int32_t)lround(time - s->P[pe].o);
      s->l_n[pe] = k + 1;
    }
  }
}

// start the task `task` on PE pe with its first stamp at t0 (TASK_PROGRESS: t0 is the start stamp)
static void task_start(Sim *s, int pe, int task, double t0) {
  P_ *p = &s->P[pe];
  Ctx C;
  C.p = &p->L;
  C.T = &s->T;
  C.pe = pe;
  run_task(&C, task);
  if (C.nseg > CSEGMAX) { fprintf(stderr, "twin: %d segments in a task\n", C.nseg); abort(); }
  int prev = EV_START;
  int k0 = 0;
  if (task != TASK_PROGRESS) {
    logev(s, pe, C.seg[0].ev, C.seg[0].piece, t0);
    prev = C.seg[0].ev;
    k0 = 1;
  }
  for (int k = k0; k < C.nseg; k++) {
    CSeg *c = &p->seg[k - k0];
    c->ev = C.seg[k].ev;
    c->act = C.seg[k].act;
    c->piece = C.seg[k].piece;
    c->nts = (uint8_t)(C.seg[k].f[F_TSIT] > 255 ? 255 : C.seg[k].f[F_TSIT]);
    c->cost = (float)seg_cost(s, prev, &C.seg[k]);
    prev = C.seg[k].ev;
  }
  p->seg_n = (int8_t)(C.nseg - k0);
  p->seg_i = 0;
  p->in_task = 1;
  p->task_sched = 0;
  p->busy_until = -1.0;
  p->seg_end = t0 + p->seg[0].cost;
  cq_push(s, p->seg_end, pe, E_SEG, 0);
}

static inline int task_of_op(int op) {
  return op == OP_COL ? TASK_COL_DONE : op == OP_S1 ? TASK_S1_DONE : op == OP_S2 ? TASK_S2_DONE : TASK_BC_DONE;
}

// an op moved its last word at `time`. tl: the calling thread's list of pushes (engines), 0 in the serial phase
static void op_done(Sim *s, TL *tl, int pe, int op, double time) {
  P_ *p = &s->P[pe];
  p->pq[p->npq++] = (uint8_t)task_of_op(op);
  if (p->in_task || p->task_sched) return;         // taken at the end of the running task
  // the CE is idle, or in the tail of a task that found nothing pending: the task's first stamp
  double hf = s->par.ev_head / s->par.ev_log;
  double t1 = time + s->par.w_idle - s->dE * hf;
  if (t1 < p->t_q) t1 = p->t_q;                    // not before a queued task would have stamped
  double hb = s->par.hb - s->dE * hf;
  p->task_sched = 1;
  p->busy_from = t1 - (hb > 0.0 ? hb : 0.0);
  p->seg_end = t1;
  if (tl) {
    if (tl->npush == tl->cap) {
      tl->cap *= 2;
      tl->push = (Push *)realloc(tl->push, (size_t)tl->cap * sizeof(Push));
    }
    tl->push[tl->npush].time = t1;
    tl->push[tl->npush++].pe = pe;
  } else {
    cq_push(s, t1, pe, E_TASK, 0);
  }
}

static inline int next_pending(Sim *s, P_ *p) {
  int bi = 0;
  if (!s->par.fifo)
    for (int k = 1; k < p->npq; k++)
      if (s->par.prio[p->pq[k]] < s->par.prio[p->pq[bi]]) bi = k;
  int task = p->pq[bi];
  for (int k = bi; k + 1 < p->npq; k++) p->pq[k] = p->pq[k + 1];
  p->npq--;
  return task;
}

static void seg_end(Sim *s, int pe) {
  P_ *p = &s->P[pe];
  if (p->seg_end > (double)s->t + 1e-9) {          // dilated by the streams since it was scheduled
    cq_push(s, p->seg_end, pe, E_SEG, 0);
    return;
  }
  CSeg *c = &p->seg[p->seg_i];
  double ts = p->seg_end;
  double hf = s->par.ev_head / s->par.ev_log;
  for (int i = 0; i < c->nts; i++) {
    if (g_round_t && p->ts_done < g_round_max) g_round_t[(int64_t)pe * g_round_max + p->ts_done] = (float)(ts - p->o);
    p->ts_done++;
  }
  if (c->ev == EV_FINISH) {
    s->end_t[pe] = ts - p->o;
    s->out->n_finished++;
    if (ts > s->out->t_end_max) s->out->t_end_max = ts;
  } else {
    logev(s, pe, c->ev, c->piece, ts);
  }
  p->prev_ev = c->ev;
  if (c->act >= ACT_ISSUE_COL && c->act <= ACT_ISSUE_BC) {
    double live = ts + s->par.i_off - s->dE * (1.0 - hf);
    // the piece of the op: kept in rem as -(piece + 1) until it is live
    if (c->act == ACT_ISSUE_COMBINE) {
      p->rem[OP_S1] = p->rem[OP_S2] = -(c->piece + 1);
      cq_push(s, live, pe, E_LIVE, OP_S1);
      cq_push(s, live, pe, E_LIVE, OP_S2);
    } else {
      int op = c->act == ACT_ISSUE_COL ? OP_COL : c->act == ACT_ISSUE_S2 ? OP_S2 : OP_BC;
      p->rem[op] = -(c->piece + 1);
      cq_push(s, live, pe, E_LIVE, op);
    }
  }
  p->seg_i++;
  if (p->seg_i < p->seg_n) {
    p->seg_end = ts + p->seg[p->seg_i].cost;
    cq_push(s, p->seg_end, pe, E_SEG, 0);
    return;
  }
  // the task is over (its last stamp was task_end)
  double gsw = s->par.g_sw - s->dE;
  if (gsw < 2.0) gsw = 2.0;
  double hb = s->par.hb - s->dE * hf;
  if (hb < 0.0) hb = 0.0;
  p->in_task = 0;
  p->t_q = ts + gsw;
  if (p->npq) {
    p->task_sched = 1;
    p->busy_from = ts;
    p->seg_end = ts + gsw;                         // the next task's first stamp
    cq_push(s, p->seg_end, pe, E_TASK, 0);
  } else {
    double tb = gsw - hb;
    p->busy_until = ts + (tb > 1.0 ? tb : 1.0);
  }
}

static void task_fire(Sim *s, int pe) {
  P_ *p = &s->P[pe];
  if (p->seg_end > (double)s->t + 1e-9) {          // dilated by the streams since it was scheduled
    cq_push(s, p->seg_end, pe, E_TASK, 0);
    return;
  }
  task_start(s, pe, next_pending(s, p), p->seg_end);
}

// debug trace of the stream engine (env TWIN_TRACE = "<file>:<t0>:<t1>:<pe>,<pe>,..."): one line per op-word moved
static FILE *g_tr_f = NULL;
static int g_tr_pe[16], g_tr_n = 0;
static int64_t g_tr_t0 = 0, g_tr_t1 = 0;

static inline int chan_avail(const Chan *c, int64_t t) {
  return c->sent != c->rcvd && (int64_t)c->times[c->rcvd & c->mask] + c->lat <= t;
}
// space as the sender sees it: a take frees its slot lat_back cycles later
static inline int chan_space_t(Chan *c, int64_t t) {
  while (c->vis != c->rcvd && (int64_t)c->ttimes[c->vis & c->mask] + c->lat_back <= t) c->vis++;
  return (int32_t)(c->sent - c->vis) < c->cap;
}
#define chan_space(c) chan_space_t((c), s->t)

static inline int bc_space(Sim *s, int px) {
  Side *a = &s->side[2 * px], *b = &s->side[2 * px + 1];
  return (a->J == 0 || a->occ[0] < a->capc[0]) && (b->J == 0 || b->occ[0] < b->capc[0]);
}

static inline int op_ready(Sim *s, int pe, int px, P_ *p, int op) {
  switch (op) {
  case OP_COL: return p->rq > 0;
  case OP_BC: return bc_space(s, px);
  case OP_S1: return p->fifo_n < s->par.fifo_cap && chan_avail(&s->ch[p->in_seg], s->t);
  default:
    switch (p->s2k) {
    case K_MEMBER: return chan_space(&s->ch[pe]) && chan_avail(&s->ch[p->in_seg], s->t);
    case K_START: return chan_space(&s->ch[pe]);
    case K_LEAD_COMBINE: return p->fifo_n > 0 && chan_space(&s->ch[pe]) && chan_avail(&s->ch[p->in_lead], s->t);
    case K_ROOT_COMBINE: return p->fifo_n > 0 && chan_avail(&s->ch[p->in_lead], s->t);
    case K_ROOT_SINGLE: return chan_avail(&s->ch[p->in_lead], s->t);
    }
  }
  return 0;
}

static inline void chan_take(Sim *s, int src) {
  Chan *c = &s->ch[src];
  c->ttimes[c->rcvd & c->mask] = (int32_t)s->t;
  c->rcvd++;
  wake_pe(s, src);
}
static inline void chan_put(Sim *s, int src, int dst) {
  Chan *c = &s->ch[src];
  int32_t ts = (int32_t)s->t;
  P_ *ps = &s->P[src];
  ps->put0 = ps->put1;
  ps->put1 = ts;
  if (c->nmid && s->par.share > 0.0) {
    // the links under this one: every member between the two leaders sends on one of them (same PE row: the
    // same thread steps them, in PE column order)
    double x = 0.0;
    for (int j = 1; j <= c->nmid; j++) {
      const P_ *q = &s->P[src + j * c->step];
      int32_t g = q->put1 - q->put0;
      if (g > 0 && ts - q->put1 <= 2 * g + 2) x += 1.0 / (double)g;
    }
    double e = s->par.share * x + (double)c->frac;
    int ei = (int)e;
    c->frac = (float)(e - ei);
    ts += ei;
    if (ts < c->last_ts) ts = c->last_ts;          // words keep their order
    c->last_ts = ts;
  }
  c->times[c->sent & c->mask] = ts;
  c->sent++;
  wake_pe(s, dst);
}

static inline void op_move(Sim *s, int pe, int px, P_ *p, int op) {
  switch (op) {
  case OP_COL: p->rq--; break;
  case OP_BC:
    for (int k = 0; k < 2; k++) {
      Side *a = &s->side[2 * px + k];
      if (a->J == 0) continue;
      a->occ[0]++;
      if (a->n == 0) {
        a->lo = a->hi = 0;
        __atomic_fetch_or(&s->sbits[(2 * px + k) >> 6], 1ULL << ((2 * px + k) & 63), __ATOMIC_RELAXED);
      } else a->lo = 0;
      a->n++;
    }
    break;
  case OP_S1: chan_take(s, p->in_seg); p->fifo_n++; break;
  default:
    switch (p->s2k) {
    case K_MEMBER: chan_take(s, p->in_seg); chan_put(s, pe, p->dst); break;
    case K_START: chan_put(s, pe, p->dst); break;
    case K_LEAD_COMBINE: chan_take(s, p->in_lead); p->fifo_n--; chan_put(s, pe, p->dst); break;
    case K_ROOT_COMBINE: chan_take(s, p->in_lead); p->fifo_n--; break;
    case K_ROOT_SINGLE: chan_take(s, p->in_lead); break;
    }
  }
}

// one engine step of PE (px, py) at cycle s->t; returns 0 when the engine can sleep
static inline int engine(Sim *s, TL *tl, int px, int py) {
  int pe = px * s->S + py;
  P_ *p = &s->P[pe];
  int64_t t = s->t;
  if (!(p->act[0] | p->act[1] | p->act[2] | p->act[3])) return 0;
  const int eng = s->par.eng;
  int sop = -1, stay = 0;
  int cls = 2;                                     // the kind of task code that runs
  const int ucls = eng && s->par.use_cls;
  if (ucls && p->in_task && p->seg_i < p->seg_n) {
    int e = p->seg[p->seg_i].ev;
    if (e == EV_APPLY_END || e == EV_ROOT_APPLY_END || e == EV_LOC_END) cls = 0;
    else if (e == EV_PACK_END) cls = (s->par.use_cls >= 2 && p->L.pack_zero) ? 3 : 1;
  }
  if (eng >= 2) {                                  // the send-only op: not in the receive ops' rounds
    if (p->act[OP_BC]) sop = OP_BC;
    else if (p->act[OP_S2] && p->s2k == K_START) sop = OP_S2;
    if (sop >= 0) {
      if (p->out_tick > (double)t) stay = 1;
      else if (op_ready(s, pe, px, p, sop)) {
        op_move(s, pe, px, p, sop);
        tl->words[sop]++;
        int in_code = p->in_task || (p->task_sched && (double)t >= p->busy_from);
        int busy = in_code || (double)t < p->busy_until;
        int shared = p->next_tick > (double)t - 1.5 && (p->act[OP_COL] | p->act[OP_S1] | (sop != OP_S2 && p->act[OP_S2]));
        double d = busy ? (ucls ? s->par.as_cls[cls] : s->par.d1b_plain) : (shared ? s->par.ds_sh : s->par.d1_plain);
        double ks = ucls ? s->par.ks_cls[cls] : s->par.k_send;
        if (sop == OP_BC) {
          if ((double)p->bc_n < s->par.bc_free) ks = 0.0;
          else if ((double)t >= p->out_tick + 1.0) ks *= s->par.ks_bp;
          p->bc_n++;
        }
        if (in_code) p->seg_end += ks;
        else if (busy) { p->busy_until += ks; p->t_q += ks; }
        if (g_tr_f && t >= g_tr_t0 && t <= g_tr_t1)
          for (int i = 0; i < g_tr_n; i++)
            if (g_tr_pe[i] == pe) {
#pragma omp critical(trace)
              fprintf(g_tr_f, "%d %lld %d %d %d %d %.4f %d\n", pe, (long long)t, sop, 0, in_code, busy, d, p->rem[sop]);
            }
        p->out_tick = (p->out_tick > (double)t - 1.0 ? p->out_tick : (double)t) + d;
        stay = 1;
        if (--p->rem[sop] == 0) {
          p->act[sop] = 0;
          if (sop == OP_BC) p->bc_n = 0;
          op_done(s, tl, pe, sop, (double)t);
          sop = -1;
        }
      }
    }
  }
  int rep = 0;
again:
  if (p->next_tick > (double)t) return 1;
  int rdy[4], nr = 0, held = 0;
  for (int k = 1; k <= 4; k++) {
    int op = (p->rr + k) & 3;
    if (op == sop) continue;
    if (!(p->act[op] && op_ready(s, pe, px, p, op))) continue;
    if (eng && p->own_next[op] > (double)t) { held = 1; continue; }
    rdy[nr++] = op;
  }
  if (nr == 0) {
    if (held || stay || rep) return 1;
    // stay awake only for words (and freed slots) that are on their way
    if (p->act[OP_S2] && p->s2k != K_ROOT_COMBINE && p->s2k != K_ROOT_SINGLE && s->ch[pe].vis != s->ch[pe].rcvd) return 1;
    if (p->act[OP_S1] && s->ch[p->in_seg].sent != s->ch[p->in_seg].rcvd) return 1;
    if (p->act[OP_S2]) {
      if (p->s2k == K_MEMBER && s->ch[p->in_seg].sent != s->ch[p->in_seg].rcvd && chan_space(&s->ch[pe])) return 1;
      if ((p->s2k == K_LEAD_COMBINE || p->s2k == K_ROOT_COMBINE || p->s2k == K_ROOT_SINGLE) &&
          s->ch[p->in_lead].sent != s->ch[p->in_lead].rcvd &&
          (p->s2k == K_ROOT_SINGLE || p->fifo_n > 0) && (p->s2k != K_LEAD_COMBINE || chan_space(&s->ch[pe])))
        return 1;
    }
    if (p->act[OP_BC]) return 1;                 // the first cell frees within a cycle or two
    return 0;
  }
  int op = rdy[0];
  p->rr = (uint8_t)op;
  op_move(s, pe, px, p, op);
  tl->words[op]++;
  int in_code = p->in_task || (p->task_sched && (double)t >= p->busy_from);
  int busy = in_code || (double)t < p->busy_until;
  int ni = nr > 3 ? 3 : nr;
  int plain = ni == 1 && ((op == OP_COL && s->par.col_plain) || op == OP_BC || (op == OP_S2 && p->s2k == K_START));
  double d, kap;
  if (eng) {
    int send = op == OP_BC || (op == OP_S2 && p->s2k == K_START);
    double po = send ? s->par.p_own_send : s->par.p_own;
    double lo = (double)t - s->par.burst;
    p->own_next[op] = (p->own_next[op] > lo ? p->own_next[op] : lo) + po;
    if (busy) {
      if (p->rmask & (1u << op)) p->rmask = 0;     // the op comes round again: a new round
      if (!p->rmask) {                             // the main thread's slice + the word
        d = send ? (ucls ? s->par.as_cls[cls] : s->par.a_send) : (ucls ? s->par.a_cls[cls] : s->par.a_busy);
        kap = ucls ? s->par.km_cls[cls] : s->par.kap_m;
      } else if (p->rmask & (p->rmask - 1)) {
        d = ucls ? s->par.c3_cls[cls] : s->par.c3_busy;
        kap = ucls ? s->par.kc3_cls[cls] : s->par.kap_c3;
      } else {
        d = ucls ? s->par.c2_cls[cls] : s->par.c2_busy;
        kap = ucls ? s->par.kc_cls[cls] : s->par.kap_c;
      }
      p->rmask |= (uint8_t)(1u << op);
    } else {
      d = s->par.s_idle;
      kap = 0.0;
      p->rmask = (uint8_t)(1u << op);
    }
  } else if (s->par.use_cls) {
    cls = 2;
    if (p->in_task && p->seg_i < p->seg_n) {
      int e = p->seg[p->seg_i].ev;
      if (e == EV_APPLY_END || e == EV_ROOT_APPLY_END || e == EV_LOC_END) cls = 0;
      else if (e == EV_PACK_END) cls = p->L.pack_zero ? 3 : 1;
    }
    d = busy ? (plain ? s->par.d1b_cls[cls] : s->par.db_cls[4 * cls + ni]) : (plain ? s->par.d1_plain : s->par.d_idle[ni]);
    kap = plain ? s->par.k1p_cls[cls] : s->par.kp_cls[4 * cls + ni];
  } else {
    d = busy ? s->par.d_busy[ni] : s->par.d_idle[ni];
    if (plain) d = busy ? s->par.d1b_plain : s->par.d1_plain;
    kap = s->par.kappa[ni];
  }
  if (in_code) p->seg_end += kap;
  else if (busy) { p->busy_until += kap; p->t_q += kap; }
  if (g_tr_f && t >= g_tr_t0 && t <= g_tr_t1)
    for (int i = 0; i < g_tr_n; i++)
      if (g_tr_pe[i] == pe) {
#pragma omp critical(trace)
        fprintf(g_tr_f, "%d %lld %d %d %d %d %.4f %d\n", pe, (long long)t, op, nr, in_code, busy, d, p->rem[op]);
      }
  p->next_tick = (p->next_tick > (double)t - 1.0 ? p->next_tick : (double)t) + d;
  if (--p->rem[op] == 0) {
    p->act[op] = 0;
    op_done(s, tl, pe, op, (double)t);
  }
  if (s->par.multi > 0.0 && ++rep < 3 && p->next_tick <= (double)t) goto again;
  return 1;
}

static inline void side_step(Sim *s, TL *tl, int si) {
  Side *a = &s->side[si];
  uint8_t *occ = a->occ;
  const int32_t *tap_h = a->tap_h;
  const uint8_t *capc = a->capc;
  int last = a->last;
  int x = a->x, dir = a->dir, S = s->S;
  int q_in = s->par.q_in;
  int64_t moves = 0;
  for (int c = a->hi; c >= a->lo; c--) {
    if (!occ[c]) continue;
    int h = tap_h[c];
    if (h) {
      int py = x + dir * h;
      P_ *p = &s->P[x * S + py];
      if (p->rq >= q_in) continue;
      if (c == last) {
        occ[c]--;
        a->n--;
      } else {
        if (occ[c + 1] >= capc[c + 1]) continue;
        occ[c]--;
        occ[c + 1]++;
      }
      p->rq++;
      wake_xy_atomic(s, x, py);
      moves++;
    } else {
      if (occ[c + 1] >= capc[c + 1]) continue;
      occ[c]--;
      occ[c + 1]++;
      moves++;
    }
  }
  tl->moves += moves;
  if (a->n == 0) {
    __atomic_fetch_and(&s->sbits[si >> 6], ~(1ULL << (si & 63)), __ATOMIC_RELAXED);
    return;
  }
  if (a->hi < last && occ[a->hi + 1]) a->hi++;
  while (a->hi > a->lo && !occ[a->hi]) a->hi--;
  while (a->lo < a->hi && !occ[a->lo]) a->lo++;
}

int twin_sim(int S, int G, int MAXCH, int NR, int XC,
             const int32_t *len_row, const int32_t *len_col, const int32_t *need, const int32_t *red, const int32_t *xc,
             const int32_t *nz, const int32_t *yc, const int32_t *loc, const int32_t *q_row, const int32_t *q_col,
             const int16_t *n_row, const int16_t *n_col, int mode, int bzw, const double *o, const Par *par,
             const Model *M,
             int PROF, int8_t *l_ids, int16_t *l_pcs, int32_t *l_t, int32_t *l_n, double *end_t, SimOut *out) {
  Sim *s = (Sim *)calloc(1, sizeof(Sim));
  int n = S * S;
  s->S = S;
  s->n = n;
  s->WPR = (S + 63) / 64;
  s->Minv = ((1ULL << 40) + (uint64_t)S - 1) / (uint64_t)S;
  s->T = (Tab){ S, G, MAXCH, NR, NR, XC, len_row, len_col, need, red, xc, nz, yc, loc, q_row, q_col, mode, bzw };
  s->par = *par;
  s->M = *M;
  s->out = out;
  s->PROF = PROF;
  s->l_ids = l_ids; s->l_pcs = l_pcs; s->l_t = l_t; s->l_n = l_n; s->end_t = end_t;
  s->dE = par->ev_log - par->ev_sim;
  {
    const char *tr = getenv("TWIN_TRACE");
    g_tr_f = NULL; g_tr_n = 0;
    if (tr && *tr) {
      char file[512]; long long a0, a1; int off = 0;
      if (sscanf(tr, "%511[^:]:%lld:%lld:%n", file, &a0, &a1, &off) >= 3 && off > 0) {
        g_tr_t0 = a0; g_tr_t1 = a1;
        const char *q = tr + off;
        while (*q && g_tr_n < 16) { g_tr_pe[g_tr_n++] = (int)strtol(q, (char **)&q, 10); if (*q == ',') q++; }
        g_tr_f = fopen(file, "w");
      }
    }
  }
  memset(out, 0, sizeof(*out));
  model_build(s);
  s->P = (P_ *)calloc(n, sizeof(P_));
  s->ch = (Chan *)calloc(n, sizeof(Chan));
  s->abits = (uint64_t *)calloc((size_t)S * s->WPR + 1, 8);
  s->sbits = (uint64_t *)calloc((2 * S + 63) / 64 + 1, 8);
  s->cq_head = (int32_t *)malloc(CQ * sizeof(int32_t));
  for (int i = 0; i < CQ; i++) s->cq_head[i] = -1;
  s->node_cap = 8 * n + 1024;
  s->node = (Node *)malloc((size_t)s->node_cap * sizeof(Node));
  for (int i = 0; i < s->node_cap; i++) s->node[i].next = i + 1;
  s->node[s->node_cap - 1].next = -1;
  s->node_free = 0;
  int nt = par->threads > 0 ? par->threads : 1;
#ifndef _OPENMP
  nt = 1;
#endif
  TL *tls = (TL *)calloc(nt, sizeof(TL));
  for (int k = 0; k < nt; k++) {
    tls[k].cap = 4096;
    tls[k].push = (Push *)malloc((size_t)tls[k].cap * sizeof(Push));
  }
  // multicast cells, per side of a column: the receiver at distance h taps the cell bc_off + round(h * hop) + the
  // die boundaries between the diagonal and it (die_x100 / 100 cells each)
  // words per cell: one, or (mc_cap_x100 > 0) the cells of hop h (after the tap of h - 1) share
  // round(h * cap) - round((h - 1) * cap) words; the cells before the first tap keep one word each
  int32_t *tapc = (int32_t *)calloc(S + 2, sizeof(int32_t));
  s->side = (Side *)calloc(2 * S, sizeof(Side));
  for (int x = 0; x < S; x++) {
    for (int k = 0; k < 2; k++) {
      Side *a = &s->side[2 * x + k];
      a->x = x;
      a->dir = k == 0 ? -1 : 1;                 // PE index px*S+py: north = smaller py
      a->J = k == 0 ? x : S - 1 - x;
      tapc[0] = 0;
      for (int h = 1; h <= a->J; h++)
        tapc[h] = par->bc_off + (int)floor(h * par->hop + 0.5)
                  + (die_cross(g_by, g_nby, x, x + a->dir * h) * par->die_x100 + 50) / 100;
      int ncell = (a->J ? tapc[a->J] : par->bc_off) + 2;
      a->last = a->J ? tapc[a->J] : 0;
      a->occ = (uint8_t *)calloc(ncell + 66, 1);
      a->tap_h = (int32_t *)calloc(ncell + 66, sizeof(int32_t));
      a->capc = (uint8_t *)malloc(ncell + 66);
      memset(a->capc, 1, ncell + 66);
      for (int h = 1; h <= a->J; h++) a->tap_h[tapc[h]] = h;
      if (par->mc_cap_x100 > 0)
        for (int h = 2; h <= a->J; h++) {
          int c0 = tapc[h - 1] + 1, c1 = tapc[h], nc = c1 - c0 + 1;
          int w = (h * par->mc_cap_x100 + 50) / 100 - ((h - 1) * par->mc_cap_x100 + 50) / 100;
          if (w < nc) w = nc;
          for (int c = c0; c <= c1; c++) a->capc[c] = (uint8_t)(w / nc + (c - c0 < w % nc ? 1 : 0));
        }
    }
  }
  free(tapc);
  // PEs: roles, wiring
  double t_first = 1e300;
  for (int pe = 0; pe < n; pe++) {
    P_ *p = &s->P[pe];
    int px = pe / S, py = pe % S;
    pe_role(&p->L, px, py, S, G);
    p->L.n_row = n_row[pe];
    p->L.n_col = n_col[pe];
    pe_begin(&p->L, &s->T, pe);
    p->o = o[pe];
    if (p->o < t_first) t_first = p->o;
    p->in_seg = p->in_lead = p->dst = -1;
    Chan *c = &s->ch[pe];
    if (p->L.root) {
      int w = py > 0 ? (px - 1) * S + py : -1, e = py + 1 < S ? (px + 1) * S + py : -1;
      if (p->L.has_s1) { p->s2k = K_ROOT_COMBINE; p->in_seg = w; p->in_lead = e; }
      else { p->s2k = K_ROOT_SINGLE; p->in_lead = w >= 0 ? w : e; }
    } else {
      int inw = px < py ? 1 : -1;               // towards the diagonal, in PE columns
      int d = p->L.d;
      int lat = par->lat_adj;
      if (p->L.leader) {
        if (d == 1) p->dst = (px + inw) * S + py;
        else { p->dst = (px + inw * G) * S + py; lat += ((G - 1) * par->lat_hop_x100 + 50) / 100; }
        if (d + G <= p->L.dmax) p->in_lead = (px - inw * G) * S + py;
      } else {
        p->dst = (px + inw) * S + py;
      }
      if (p->L.seg_rx) p->in_seg = (px - inw) * S + py;
      if (p->L.leader && p->L.has_s1) p->s2k = K_LEAD_COMBINE;
      else if (p->L.tx_has_in) p->s2k = K_MEMBER;         // a member, or the farthest leader (segment in)
      else p->s2k = K_START;
      int ndie = die_cross(g_bx, g_nbx, px, p->dst / S);          // die boundaries the link crosses
      lat += (ndie * par->die_x100 + 50) / 100;
      c->lat = lat;
      c->cap = lat + par->cap_extra;
      if (par->cap0 >= 0) {
        int hops = (p->L.leader && d != 1) ? G : 1;
        c->cap = par->cap0 + (hops * par->cap_hop_x100 + 50) / 100 + ndie * par->die_cap;
      }
      int m = 16;
      while (m < c->cap + 1) m <<= 1;
      c->mask = m - 1;
      c->times = (int32_t *)malloc((size_t)m * sizeof(int32_t));
      c->ttimes = (int32_t *)malloc((size_t)m * sizeof(int32_t));
      c->vis = 0;
      c->lat_back = par->lat_back + (lat - par->lat_adj);
      c->nmid = (p->L.leader && d != 1) ? G - 1 : 0;
      c->step = inw * S;
      c->last_ts = INT32_MIN / 2;
      c->frac = 0.0f;
    }
    p->prev_ev = EV_START;
    p->put0 = p->put1 = INT32_MIN / 4;
    p->busy_until = -1.0;
    p->t_q = -1e300;
  }
  // every PE starts at its own offset
  s->t = (int64_t)floor(t_first) - 1;
  for (int pe = 0; pe < n; pe++) {
    P_ *p = &s->P[pe];
    p->task_sched = 1;
    p->busy_from = -1e300;
    cq_push(s, p->o, pe, E_TASK, 2);
  }
  int nsb = (2 * S + 63) / 64;
  int WPR = s->WPR;
  int64_t idle_run = 0;
  for (;;) {
    s->t++;
    int64_t t = s->t;
    if (t > par->t_max) { out->deadlock = 2; break; }
    int did = 0;
    // 1. timed events
    int b = (int)(t & (CQ - 1));
    int32_t i = s->cq_head[b];
    s->cq_head[b] = -1;
    while (i >= 0) {
      Node nd = s->node[i];
      s->node[i].next = s->node_free;
      s->node_free = i;
      i = nd.next;
      did = 1;
      P_ *p = &s->P[nd.pe];
      if (nd.type == E_SEG) seg_end(s, nd.pe);
      else if (nd.type == E_TASK) {
        if (nd.arg == 2) task_start(s, nd.pe, TASK_PROGRESS, p->o);     // the start stamp
        else task_fire(s, nd.pe);
      } else {
        int op = nd.arg;
        int piece = -p->rem[op] - 1;
        int64_t q = (int64_t)nd.pe * MAXCH + piece;
        p->rem[op] = op == OP_COL ? len_col[q] : len_row[q];
        if (p->rem[op] <= 0) { op_done(s, 0, nd.pe, op, (double)t); continue; }
        p->act[op] = 1;
        if (p->next_tick < (double)t) p->next_tick = (double)t;
        wake_pe(s, nd.pe);
      }
    }
    // 2. multicast lines, 3. engines
#pragma omp parallel num_threads(nt)
    {
#ifdef _OPENMP
      TL *tl = &tls[omp_get_thread_num()];
#else
      TL *tl = &tls[0];
#endif
#pragma omp for schedule(dynamic, 1)
      for (int w = 0; w < nsb; w++) {
        uint64_t m = __atomic_load_n(&s->sbits[w], __ATOMIC_RELAXED);
        while (m) {
          int k = __builtin_ctzll(m);
          m &= m - 1;
          side_step(s, tl, w * 64 + k);
          tl->did = 1;
        }
      }
#pragma omp for schedule(dynamic, 4)
      for (int py = 0; py < S; py++) {
        uint64_t *row = s->abits + (size_t)py * WPR;
        for (int w = 0; w < WPR; w++) {
          uint64_t m = row[w];
          while (m) {
            int k = __builtin_ctzll(m);
            m &= m - 1;
            if (!engine(s, tl, w * 64 + k, py)) row[w] &= ~(1ULL << k);
            else tl->did = 1;
          }
        }
      }
    }
    for (int k = 0; k < nt; k++) {
      TL *tl = &tls[k];
      for (int j = 0; j < tl->npush; j++) cq_push(s, tl->push[j].time, tl->push[j].pe, E_TASK, 0);
      tl->npush = 0;
      did |= tl->did;
      tl->did = 0;
    }
    if (out->n_finished == n) break;
    if (!did) {
      if (++idle_run > CQ + 16) { out->deadlock = 1; break; }
    } else idle_run = 0;
  }
  out->cycles = s->t;
  for (int k = 0; k < nt; k++) {
    for (int j = 0; j < 4; j++) out->words[j] += tls[k].words[j];
    out->cell_moves += tls[k].moves;
    free(tls[k].push);
  }
  free(tls);
  if (g_tr_f) { fclose(g_tr_f); g_tr_f = NULL; }
  for (int pe = 0; pe < n; pe++) { free(s->ch[pe].times); free(s->ch[pe].ttimes); }
  for (int k = 0; k < 2 * S; k++) { free(s->side[k].occ); free(s->side[k].tap_h); free(s->side[k].capc); }
  free(s->side); free(s->node); free(s->cq_head); free(s->abits); free(s->sbits);
  free(s->ch); free(s->P); free(s->hval); free(s);
  return 0;
}

int twin_sim_nfeat(void) { return NFEAT; }
int twin_sim_par_size(void) { return (int)sizeof(Par); }
