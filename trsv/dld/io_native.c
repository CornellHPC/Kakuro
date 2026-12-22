/* io_native.c — threaded gather / scatter for the per-solve host I/O (dld_io.py).
 *
 *   cc -O3 -shared -fPIC -pthread -o io_native.so io_native.c        (build_io_native.sh; the usernode's gcc)
 *
 * Why: on the CS-3 worker the host permutation of a solve's vectors costs as much as the link (numpy, 1.65 M
 * outputs: 1.5 ms in row order, and 8 Python threads gained nothing there). These loops are the same permutation on
 * a persistent pthread pool; ctypes releases the GIL around the call. dld_io.py falls back to numpy without the .so.
 *
 *   io_threads(n)                         size of the pool (1 = the caller's thread only)
 *   io_gather_f32(src, idx, n, out, s)    out[i] = src[idx[i]] * s
 *   io_scatter_f32(dst, idx, n, v)        dst[idx[i]] = v[i]
 *   io_gather_h2f(src16, idx, n, out, s)  out[i] = float(half src16[idx[i]]) * s       (half-precision outputs)
 *   io_scatter_f2h(dst16, idx, n, v)      dst16[idx[i]] = half(v[i]), round to nearest even (as numpy and @fs2h)
 *   io_permute_f32(dst, didx, n, v, sidx) dst[didx[i]] = v[sidx[i]]; with didx ascending every thread writes its own
 *   io_permute_f2h(dst16, didx, n, v, sidx)   stretch of dst (a plain scatter from 16 threads into interleaved
 *                                         addresses was 4x slower per value than a gather: 1.65 M values, 0.55 ms)
 * idx is int64; scatter indices must not repeat (each slot belongs to one thread's writes only by value, not range:
 * distinct indices never collide).
 */
#include <pthread.h>
#include <stdint.h>
#include <string.h>

/* Transpose the structure of a validated square CSR graph without edge values.
 * Use the destination pointers as write cursors and restore them afterwards.
 * Visiting source rows in order preserves the order of SciPy's transpose. */
void io_pca_unit_transpose(int32_t n, const int32_t *ptr, const int32_t *col,
                           int32_t *out_ptr, int32_t *out_col) {
  memset(out_ptr, 0, ((size_t)n + 1) * sizeof(*out_ptr));
  for (int32_t e = 0; e < ptr[n]; ++e) ++out_ptr[col[e] + 1];
  for (int32_t i = 0; i < n; ++i) out_ptr[i + 1] += out_ptr[i];
  for (int32_t i = 0; i < n; ++i)
    for (int32_t e = ptr[i]; e < ptr[i + 1]; ++e) out_col[out_ptr[col[e]]++] = i;
  for (int32_t i = n; i > 0; --i) out_ptr[i] = out_ptr[i - 1];
  out_ptr[0] = 0;
}

/* FP64 host verification. Each independent RHS accumulates unit-weight edges
 * in stored order. The reverse solve uses the CSR rows of the transpose. */
void io_pca_unit_solve(int32_t n, const int32_t *ptr, const int32_t *col,
                       double *x, int32_t width, int32_t reverse) {
  const int32_t first = reverse ? n - 1 : 0, stop = reverse ? -1 : n;
  const int32_t step = reverse ? -1 : 1;
  for (int32_t i = first; i != stop; i += step) {
    if (width == 1) {
      double sum = 0.0;
      for (int32_t e = ptr[i]; e < ptr[i + 1]; ++e) sum += x[col[e]];
      x[i] += sum;
    } else {
      double sums[4] = {0};
      for (int32_t e = ptr[i]; e < ptr[i + 1]; ++e) {
        const double *src = x + (int64_t)col[e] * 4;
        for (int lane = 0; lane < 4; ++lane) sums[lane] += src[lane];
      }
      for (int lane = 0; lane < 4; ++lane) x[(int64_t)i * 4 + lane] += sums[lane];
    }
  }
}

/* For an UP edge r -> c, the DOWN CSR stores (k-1-c, k-1-r) with the same
 * value. Visiting UP rows backwards fills every DOWN row in sorted order.
 * At that point all predecessors of DOWN node k-1-r have already set its
 * height. Propagate it to every successor while copying the edge. */
int io_down_graph(int32_t k, int32_t nnz,
                  const int32_t *ptr, const int32_t *col, const double *val,
                  int32_t *out_ptr, int32_t *out_col, double *out_val,
                  int32_t *cursor, int64_t *height) {
  if (ptr[0] != 0 || ptr[k] != nnz) return -1;
  for (int32_t r = 0; r < k; ++r) {
    if (ptr[r + 1] < ptr[r] || ptr[r + 1] > nnz) return -1;
    for (int32_t e = ptr[r]; e < ptr[r + 1]; ++e) {
      int32_t c = col[e];
      if (c < 0 || c >= r) return -1;
      ++out_ptr[k - c];
    }
  }
  for (int32_t i = 0; i < k; ++i) {
    out_ptr[i + 1] += out_ptr[i];
    cursor[i] = out_ptr[i];
  }
  for (int32_t r = k - 1; r >= 0; --r) {
    int32_t src = k - 1 - r;
    int64_t next_height = height[src] + 1;
    for (int32_t e = ptr[r]; e < ptr[r + 1]; ++e) {
      int32_t dst = k - 1 - col[e];
      int32_t pos = cursor[dst]++;
      out_col[pos] = src;
      out_val[pos] = val[e];
      if (height[dst] < next_height) height[dst] = next_height;
    }
  }
  return 0;
}

/* cursor holds prefix offsets from the histogram of these keys. Each edge
 * advances only its own bin, preserving the source order within that bin. */
void io_stable_buckets(const int32_t *keys, int32_t n, int32_t *cursor, int32_t *order) {
  for (int32_t i = 0; i < n; ++i) {
    order[cursor[keys[i]]++] = i;
  }
}

/* The planner filters CSR edges without changing their row order. For any PE,
 * equal destination rows therefore occur consecutively in that PE's subsequence.
 * Their row chunk is fixed. Count one slot per (PE, row), then assign slots in
 * ascending row order inside each (PE, chunk) range. */
void io_count_row_slots(const int32_t *rows, const int32_t *pes, const int32_t *chunks,
                        int32_t n, int32_t nchunks, int32_t *last_row, int32_t *counts) {
  for (int32_t i = 0; i < n; ++i) {
    int32_t p = pes[i], r = rows[i];
    if (last_row[p] != r) {
      last_row[p] = r;
      ++counts[p * nchunks + chunks[i]];
    }
  }
}

void io_assign_row_slots(const int32_t *rows, const int32_t *pes, const int32_t *chunks,
                         int32_t n, int32_t nchunks, int32_t *last_row, int32_t *last_slot,
                         int32_t *cursor, const int32_t *pe_start, int32_t *nodes, int32_t *edge_slot) {
  for (int32_t i = 0; i < n; ++i) {
    int32_t p = pes[i], r = rows[i];
    if (last_row[p] != r) {
      int32_t slot = cursor[p * nchunks + chunks[i]]++;
      nodes[pe_start[p] + slot] = r;
      last_slot[p] = slot;
      last_row[p] = r;
    }
    edge_slot[i] = last_slot[p];
  }
}

/* Dependencies of row chunks in the forward solve and of column chunks in the
 * reversed (mirror) traversal. Both extrema use exactly the same edge list. */
void io_chunk_bounds(const int32_t *pes, const int32_t *rows, const int32_t *cols,
                     int32_t n, int32_t nchunks, int32_t *forward, int32_t *reverse) {
  for (int32_t e = 0; e < n; ++e) {
    int32_t base = pes[e] * nchunks, r = rows[e], c = cols[e];
    if (c + 1 > forward[base + r]) forward[base + r] = c + 1;
    if (reverse && r < reverse[base + c]) reverse[base + c] = r;
  }
}

#define MAXT 64

static inline uint16_t f2h(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u, ex = (x >> 23) & 0xffu, m = x & 0x7fffffu;
  if (ex == 0xffu) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));       /* inf, nan */
  int32_t e = (int32_t)ex - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);                                /* overflow -> inf */
  if (e <= 0) {                                                                  /* subnormal half or zero */
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - e), h = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1u))) h++;
    return (uint16_t)(sign | h);
  }
  uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;                        /* a carry into the exponent is right */
  return (uint16_t)(sign | h);
}

static inline float h2f(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, x;
  if (e == 0) {
    if (m == 0) x = sign;
    else {
      uint32_t s = 0;
      while (!(m & 0x400u)) { m <<= 1; s++; }
      x = sign | ((113u - s) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
  else x = sign | ((e + 112u) << 23) | (m << 13);
  float f;
  memcpy(&f, &x, 4);
  return f;
}

/* half -> float through a table (256 KB, built when the library loads): the bit-twiddling h2f above cost 0.4 ms
 * more than a plain f32 gather on 1.65 M outputs (CS-3 worker, 16 threads: 0.52-0.71 ms against 0.14 ms), which
 * was more than the wire time the half-precision outputs saved */
static float h2f_tab[65536];
__attribute__((constructor)) static void h2f_init(void) {
  for (uint32_t i = 0; i < 65536u; i++) h2f_tab[i] = h2f((uint16_t)i);
}

/* ... and on x86-64 with F16C (the CS-3 worker: EPYC 9354P) eight halves at a time through VCVTPH2PS: no table
 * in the cache next to the y array. The table stays for the tail of a stretch and for other CPUs. */
#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#define HAVE_F16C_PATH 1
static int use_f16c = 0;
/* F16C = CPUID.1:ECX bit 29 (gcc 8 on the usernode has no __builtin_cpu_supports("f16c")); "avx2" also says the OS
 * saves the YMM registers */
static int cpu_f16c(void) {
  unsigned int a, b, c, d;
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2") || !__get_cpuid(1, &a, &b, &c, &d)) return 0;
  return (c >> 29) & 1;
}
__attribute__((constructor)) static void f16c_init(void) { use_f16c = cpu_f16c(); }
__attribute__((target("avx,f16c,sse4.1")))
static void gather_h2f_f16c(const uint16_t *s, const int64_t *idx, float *o, int64_t a, int64_t b, float c) {
  int64_t i = a;
  const __m256 vc = _mm256_set1_ps(c);
  for (; i + 8 <= b; i += 8) {
    /* the eight halves are put together in two integer registers: through a small array (also what gcc 8 makes of
     * _mm_set_epi16) eight narrow stores are followed by one wide load, which cannot be forwarded and stalls */
    const uint64_t lo = (uint64_t)s[idx[i]] | ((uint64_t)s[idx[i + 1]] << 16) | ((uint64_t)s[idx[i + 2]] << 32)
                        | ((uint64_t)s[idx[i + 3]] << 48);
    const uint64_t hi = (uint64_t)s[idx[i + 4]] | ((uint64_t)s[idx[i + 5]] << 16) | ((uint64_t)s[idx[i + 6]] << 32)
                        | ((uint64_t)s[idx[i + 7]] << 48);
    const __m128i h = _mm_insert_epi64(_mm_cvtsi64_si128((long long)lo), (long long)hi, 1);
    _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_cvtph_ps(h), vc));
  }
  for (; i < b; i++) o[i] = h2f_tab[s[idx[i]]] * c;
}
#else
#define HAVE_F16C_PATH 0
#endif
/* 1 if the half -> float gather uses F16C on this CPU; io_f16c(0 / 1) switches it (for a comparison) */
int io_f16c(int on) {
#if HAVE_F16C_PATH
  if (on == 0) use_f16c = 0;
  else if (on == 1) use_f16c = cpu_f16c();
  return use_f16c;
#else
  (void)on;
  return 0;
#endif
}

/* packed outputs (kernel IO16 bit 2 / 3): idx[i] = 4 * (half-word index of the value's group) + position in the group.
 * y24: groups of 2 values in 3 half-words; y21: groups of 3 values in 4 half-words. The dropped low bits come back
 * as their midpoint (a value whose kept bits are all zero stays zero). */
/* one or two unaligned loads per value and no branch (a first version with three half-word loads and a branch took
 * twice the time of the f16 gather on the worker: 0.70 ms for 1.65 M values in row order against 0.32) */
static inline float unpack24(const uint16_t *q, int pos) {
  uint32_t w, b;
  float f;
  const uint32_t m = (uint32_t)0 - (uint32_t)pos;      /* all ones for the second value of the pair: no branch */
  memcpy(&w, q + pos, 4);                      /* pos 0: q0 | q1 << 16;  pos 1: q1 | q2 << 16 */
  b = ((((w & 0xffu) << 24) | ((w >> 16) << 8)) & m) | (((w << 16) | ((w >> 16) & 0xff00u)) & ~m);
  b |= (uint32_t)(b != 0) << 7;
  memcpy(&f, &b, 4);
  return f;
}
static inline float unpack21(const uint16_t *q, int pos) {
  uint64_t g;
  uint32_t b;
  float f;
  memcpy(&g, q, 8);                            /* the group's four half-words */
  b = ((uint32_t)((g >> (16 * pos)) & 0xffffu) << 16) | ((uint32_t)((g >> (58 - 5 * pos)) & 31u) << 11);
  b |= (uint32_t)(b != 0) << 10;
  memcpy(&f, &b, 4);
  return f;
}

/* Software prefetch in the packed decode. A gather into ascending row order reads the device array
 * out of order (chr1: at the rate of a random gather, 2.6 ms for y24 against 0.6 in device order), and an AVX2
 * gather does not overlap its misses as independent scalar loads do. The indices are known, so the loop asks for
 * the groups pf_dist values ahead. Usernode, 9.2 M values in random order, 32 threads: y24 2.53 -> 1.35 ms, y21
 * 1.59 -> 1.00 (the plain f32 gather: 1.54); band-local order 0.81 -> 0.59 and 0.70 -> 0.50; device order
 * unchanged. 0 = off (io_prefetch). */
static int pf_dist = 32;
int io_prefetch(int dist) {
  if (dist >= 0) pf_dist = dist;
  return pf_dist;
}

/* the same four values at a time with AVX2 (the worker: EPYC 9354P): one gather of the words (y24) or of the whole
 * groups (y21), then shifts. Usernode (EPYC, 1 thread, device order, per value): f32 gather 0.55 ns, y24 0.95
 * (scalar 1.90), y21 0.83 (scalar 1.40); chr1's 9.2 M values on 16 threads 0.95 / 0.87 ms (scalar 2.07 / 1.60). */
#if HAVE_F16C_PATH
static int use_avx2 = 0;
__attribute__((constructor)) static void avx2_init(void) { __builtin_cpu_init(); use_avx2 = __builtin_cpu_supports("avx2") != 0; }
__attribute__((target("avx2")))
static void gather_p24_avx2(const uint16_t *s, const int64_t *idx, float *o, int64_t a, int64_t b, float c) {
  int64_t i = a;
  const __m256i three = _mm256_set1_epi64x(3);
  const __m256i lows = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
  const __m128 vc = _mm_set1_ps(c);
  for (; i + 4 <= b; i += 4) {
    const __m256i code = _mm256_loadu_si256((const __m256i *)(idx + i));
    const __m256i pos = _mm256_and_si256(code, three);
    const __m256i off = _mm256_add_epi64(_mm256_srli_epi64(code, 2), pos);        /* half-word index of the word */
    if (pf_dist && i + pf_dist + 4 <= b) {
      const int64_t *n = idx + i + pf_dist;
      __builtin_prefetch((const char *)s + 2 * (n[0] >> 2)); __builtin_prefetch((const char *)s + 2 * (n[1] >> 2));
      __builtin_prefetch((const char *)s + 2 * (n[2] >> 2)); __builtin_prefetch((const char *)s + 2 * (n[3] >> 2));
    }
    const __m128i w = _mm256_i64gather_epi32((const int *)s, off, 2);
    const __m128i p32 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(pos, lows));
    const __m128i m = _mm_sub_epi32(_mm_setzero_si128(), p32);                    /* ones for the second of a pair */
    const __m128i hi = _mm_srli_epi32(w, 16);
    const __m128i fa = _mm_or_si128(_mm_slli_epi32(w, 16), _mm_and_si128(hi, _mm_set1_epi32(0xff00)));
    const __m128i fb = _mm_or_si128(_mm_slli_epi32(_mm_and_si128(w, _mm_set1_epi32(0xff)), 24), _mm_slli_epi32(hi, 8));
    __m128i bits = _mm_or_si128(_mm_and_si128(fb, m), _mm_andnot_si128(m, fa));
    bits = _mm_or_si128(bits, _mm_andnot_si128(_mm_cmpeq_epi32(bits, _mm_setzero_si128()), _mm_set1_epi32(0x80)));
    _mm_storeu_ps(o + i, _mm_mul_ps(_mm_castsi128_ps(bits), vc));
  }
  for (; i < b; i++) o[i] = unpack24(s + (idx[i] >> 2), (int)(idx[i] & 3)) * c;
}
__attribute__((target("avx2")))
static void gather_p21_avx2(const uint16_t *s, const int64_t *idx, float *o, int64_t a, int64_t b, float c) {
  int64_t i = a;
  const __m256i three = _mm256_set1_epi64x(3);
  const __m256i lows = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
  const __m128 vc = _mm_set1_ps(c);
  for (; i + 4 <= b; i += 4) {
    const __m256i code = _mm256_loadu_si256((const __m256i *)(idx + i));
    const __m256i pos = _mm256_and_si256(code, three);
    if (pf_dist && i + pf_dist + 4 <= b) {
      const int64_t *n = idx + i + pf_dist;
      __builtin_prefetch((const char *)s + 2 * (n[0] >> 2)); __builtin_prefetch((const char *)s + 2 * (n[1] >> 2));
      __builtin_prefetch((const char *)s + 2 * (n[2] >> 2)); __builtin_prefetch((const char *)s + 2 * (n[3] >> 2));
    }
    const __m256i g = _mm256_i64gather_epi64((const long long *)s, _mm256_srli_epi64(code, 2), 2);   /* the groups */
    const __m256i hi = _mm256_and_si256(_mm256_srlv_epi64(g, _mm256_slli_epi64(pos, 4)), _mm256_set1_epi64x(0xffff));
    const __m256i sh = _mm256_sub_epi64(_mm256_set1_epi64x(58), _mm256_add_epi64(_mm256_slli_epi64(pos, 2), pos));
    const __m256i ext = _mm256_and_si256(_mm256_srlv_epi64(g, sh), _mm256_set1_epi64x(31));
    const __m256i b64 = _mm256_or_si256(_mm256_slli_epi64(hi, 16), _mm256_slli_epi64(ext, 11));
    __m128i bits = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(b64, lows));
    bits = _mm_or_si128(bits, _mm_andnot_si128(_mm_cmpeq_epi32(bits, _mm_setzero_si128()), _mm_set1_epi32(0x400)));
    _mm_storeu_ps(o + i, _mm_mul_ps(_mm_castsi128_ps(bits), vc));
  }
  for (; i < b; i++) o[i] = unpack21(s + (idx[i] >> 2), (int)(idx[i] & 3)) * c;
}
#endif
/* 1 if the packed decode uses AVX2 on this CPU; io_simd(0 / 1) switches it (for a comparison) */
int io_simd(int on) {
#if HAVE_F16C_PATH
  if (on == 0) use_avx2 = 0;
  else if (on == 1) use_avx2 = __builtin_cpu_supports("avx2") != 0;
  return use_avx2;
#else
  (void)on;
  return 0;
#endif
}

typedef struct { int kind; const void *src; void *dst; const void *idx; int64_t n; float scale;
                 const void *sidx; int64_t kk, step; } task_t;

static void work(const task_t *t, int64_t a, int64_t b) {
  const int64_t *idx = t->idx;
  int64_t i;
  switch (t->kind) {
    case 0: { const float *s = t->src; float *o = t->dst; float c = t->scale;
              /* no prefetch here: the loads of this loop are independent and already overlap (measured: a prefetch
               * 8-32 ahead made the random gather 20 % slower on one thread and changed nothing on 32) */
              if (c == 1.0f) for (i = a; i < b; i++) o[i] = s[idx[i]];
              else for (i = a; i < b; i++) o[i] = s[idx[i]] * c;
              break; }
    case 1: { const float *v = t->src; float *d = t->dst;
              for (i = a; i < b; i++) d[idx[i]] = v[i];
              break; }
    case 2: { const uint16_t *s = t->src; float *o = t->dst; float c = t->scale;
#if HAVE_F16C_PATH
              if (use_f16c) { gather_h2f_f16c(s, idx, o, a, b, c); break; }
#endif
              if (c == 1.0f) for (i = a; i < b; i++) o[i] = h2f_tab[s[idx[i]]];
              else for (i = a; i < b; i++) o[i] = h2f_tab[s[idx[i]]] * c;
              break; }
    case 6: { const uint16_t *s = t->src; float *o = t->dst; float c = t->scale;
#if HAVE_F16C_PATH
              if (use_avx2) { gather_p24_avx2(s, idx, o, a, b, c); break; }
#endif
              for (i = a; i < b; i++) {
                if (pf_dist && i + pf_dist < b) __builtin_prefetch((const char *)s + 2 * (idx[i + pf_dist] >> 2));
                o[i] = unpack24(s + (idx[i] >> 2), (int)(idx[i] & 3)) * c;
              }
              break; }
    case 7: { const uint16_t *s = t->src; float *o = t->dst; float c = t->scale;
#if HAVE_F16C_PATH
              if (use_avx2) { gather_p21_avx2(s, idx, o, a, b, c); break; }
#endif
              for (i = a; i < b; i++) {
                if (pf_dist && i + pf_dist < b) __builtin_prefetch((const char *)s + 2 * (idx[i + pf_dist] >> 2));
                o[i] = unpack21(s + (idx[i] >> 2), (int)(idx[i] & 3)) * c;
              }
              break; }
    case 3: { const float *v = t->src; uint16_t *d = t->dst;
              for (i = a; i < b; i++) d[idx[i]] = f2h(v[i]);
              break; }
    case 4: { const float *v = t->src; float *d = t->dst; const int64_t *si = t->sidx;
              for (i = a; i < b; i++) d[idx[i]] = v[si[i]];
              break; }
    case 5: { const float *v = t->src; uint16_t *d = t->dst; const int64_t *si = t->sidx;
              for (i = a; i < b; i++) d[idx[i]] = f2h(v[si[i]]);
              break; }
    case 9: { /* One group per device word. Stable mutation order preserves bincount's double sums. */
              const float *values = t->src;
              const int64_t *indices = t->sidx;
              float *out = t->dst;
              for (i = a; i < b; i++) {
                double sum = 0.0;
                for (int64_t j = idx[i]; j < idx[i + 1]; j++) sum += values[indices[j]];
                out[i] = (float)sum;
              }
              break; }
    case 10: { const float *values = t->src;
              const int32_t *offsets = t->idx, *indices = t->sidx;
              float *out = t->dst;
              for (i = a; i < b; i++) {
                double sum = 0.0;
                for (int32_t j = offsets[i]; j < offsets[i + 1]; j++) sum += values[indices[j]];
                out[i] = (float)sum;
              }
              break; }
    case 8: { /* kk vectors at once (the Lanczos Ritz read): out[q][i] = src[idx[i] + q * step]. Each
               * sample's kk words are read once (a few cache lines) instead of kk strided passes over the array */
              const float *s = t->src; float *const *o = (float *const *)t->dst; int64_t kk = t->kk, st = t->step;
              for (i = a; i < b; i++) {
                const float *p = s + idx[i];
                for (int64_t q = 0; q < kk; q++) o[q][i] = p[q * st];
              }
              break; }
  }
}

static pthread_t th[MAXT];
static int nth = 1, started = 0;                  /* threads in use (incl. the caller), workers created */
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv_go = PTHREAD_COND_INITIALIZER, cv_done = PTHREAD_COND_INITIALIZER;
static task_t cur;
static long gen = 0;
static int cur_nt = 1, pending = 0;

static void *loop(void *arg) {
  int id = (int)(intptr_t)arg;                    /* 1 .. MAXT-1 */
  long seen = 0;
  for (;;) {
    pthread_mutex_lock(&mu);
    while (gen == seen) pthread_cond_wait(&cv_go, &mu);
    seen = gen;
    task_t t = cur;
    int nt = cur_nt;
    pthread_mutex_unlock(&mu);
    if (id < nt) {
      work(&t, t.n * id / nt, t.n * (id + 1) / nt);
      pthread_mutex_lock(&mu);
      if (--pending == 0) pthread_cond_signal(&cv_done);
      pthread_mutex_unlock(&mu);
    }
  }
  return 0;
}

int io_threads(int n) {
  if (n < 1) n = 1;
  if (n > MAXT) n = MAXT;
  pthread_mutex_lock(&mu);
  while (started < n - 1) {
    if (pthread_create(&th[started + 1], 0, loop, (void *)(intptr_t)(started + 1))) break;
    started++;
  }
  nth = started + 1 < n ? started + 1 : n;
  pthread_mutex_unlock(&mu);
  return nth;
}

static void run3(int kind, const void *src, void *dst, const void *idx, int64_t n, float scale,
                 const void *sidx, int64_t kk, int64_t step) {
  task_t t = { kind, src, dst, idx, n, scale, sidx, kk, step };
  int nt = nth;
  if (n < 100000 || nt <= 1) { work(&t, 0, n); return; }
  pthread_mutex_lock(&mu);
  cur = t; cur_nt = nt; pending = nt - 1; gen++;
  pthread_cond_broadcast(&cv_go);
  pthread_mutex_unlock(&mu);
  work(&t, 0, n / nt);                            /* the caller takes the first part */
  pthread_mutex_lock(&mu);
  while (pending) pthread_cond_wait(&cv_done, &mu);
  pthread_mutex_unlock(&mu);
}

static void run2(int kind, const void *src, void *dst, const void *idx, int64_t n, float scale,
                 const void *sidx) {
  run3(kind, src, dst, idx, n, scale, sidx, 0, 0);
}

static void run(int kind, const void *src, void *dst, const int64_t *idx, int64_t n, float scale) {
  run2(kind, src, dst, idx, n, scale, 0);
}

void io_sum_groups_f32(float *dst, const int64_t *offsets, int64_t words, const float *values, const int64_t *indices) {
  run2(9, values, dst, offsets, words, 1.0f, indices);
}

void io_sum_groups_i32_f32(float *dst, const int32_t *offsets, int64_t words, const float *values, const int32_t *indices) {
  run2(10, values, dst, offsets, words, 1.0f, indices);
}

void io_gather_cols_f32(const float *src, const int64_t *idx, int64_t n, float **outs, int64_t kk, int64_t step) {
  run3(8, src, (void *)outs, idx, n, 1.0f, 0, kk, step);
}

void io_permute_f32(float *dst, const int64_t *didx, int64_t n, const float *v, const int64_t *sidx) { run2(4, v, dst, didx, n, 1.0f, sidx); }
void io_permute_f2h(uint16_t *dst, const int64_t *didx, int64_t n, const float *v, const int64_t *sidx) { run2(5, v, dst, didx, n, 1.0f, sidx); }
void io_gather_f32(const float *src, const int64_t *idx, int64_t n, float *out, float scale) { run(0, src, out, idx, n, scale); }
void io_scatter_f32(float *dst, const int64_t *idx, int64_t n, const float *v) { run(1, v, dst, idx, n, 1.0f); }
void io_gather_h2f(const uint16_t *src, const int64_t *idx, int64_t n, float *out, float scale) { run(2, src, out, idx, n, scale); }
void io_gather_p24(const uint16_t *src, const int64_t *idx, int64_t n, float *out, float scale) { run(6, src, out, idx, n, scale); }
void io_gather_p21(const uint16_t *src, const int64_t *idx, int64_t n, float *out, float scale) { run(7, src, out, idx, n, scale); }
void io_scatter_f2h(uint16_t *dst, const int64_t *idx, int64_t n, const float *v) { run(3, v, dst, idx, n, 1.0f); }

/* ---- diagnostics of the link's fixed cost per call (run_dld_test.py, DLD_PROBE=1) -----------------------
 * io_wake_probe: a helper thread sleeps in read() on a pipe; the caller idles gap_us (sleeping too), stamps, writes a
 * byte, and the helper stamps as soon as it runs: out[i] = microseconds from the write to the helper running. With
 * gap 0 the helper's core is still awake; with a gap both cores have been idle, and the figure contains the exit from
 * whatever sleep state the core entered.
 * io_spin_start / io_spin_stop: n threads that do nothing but spin, so that the cores they are on are never idle. */
#include <time.h>
#include <unistd.h>
static int wp_a[2], wp_b[2];
static struct timespec wp_t1;
static void *wp_fn(void *a) {
  char c;
  (void)a;
  for (;;) {
    if (read(wp_a[0], &c, 1) != 1) break;
    clock_gettime(CLOCK_MONOTONIC, &wp_t1);
    if (c == 'q') break;
    if (write(wp_b[1], &c, 1) != 1) break;
  }
  return 0;
}
int io_wake_probe(int reps, int gap_us, double *out) {
  pthread_t t;
  char c = 'x';
  struct timespec t0, g;
  if (gap_us >= 1000000) gap_us = 999999;
  if (pipe(wp_a) || pipe(wp_b)) return -1;
  if (pthread_create(&t, 0, wp_fn, 0)) return -1;
  for (int i = 0; i < reps; i++) {
    if (gap_us > 0) { g.tv_sec = 0; g.tv_nsec = (long)gap_us * 1000; nanosleep(&g, 0); }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (write(wp_a[1], &c, 1) != 1) return -1;
    if (read(wp_b[0], &c, 1) != 1) return -1;
    out[i] = (wp_t1.tv_sec - t0.tv_sec) * 1e6 + (wp_t1.tv_nsec - t0.tv_nsec) * 1e-3;
  }
  c = 'q';
  if (write(wp_a[1], &c, 1) != 1) return -1;
  pthread_join(t, 0);
  close(wp_a[0]); close(wp_a[1]); close(wp_b[0]); close(wp_b[1]);
  return reps;
}
static volatile int spin_on = 0;
static pthread_t spin_t[256];
static int spin_n = 0;
static void *spin_fn(void *a) {
  (void)a;
  while (spin_on) {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  return 0;
}
int io_spin_start(int n) {
  if (spin_n) return spin_n;
  if (n > 256) n = 256;
  spin_on = 1;
  for (spin_n = 0; spin_n < n; spin_n++)
    if (pthread_create(&spin_t[spin_n], 0, spin_fn, 0)) break;
  return spin_n;
}
void io_spin_stop(void) {
  spin_on = 0;
  for (int i = 0; i < spin_n; i++) pthread_join(spin_t[i], 0);
  spin_n = 0;
}
