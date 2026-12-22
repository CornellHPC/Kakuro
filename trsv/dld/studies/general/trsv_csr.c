/* trsv_csr.c — serial forward substitution L x = b on a sorted CSR lower-triangular factor whose diagonal is the last
   entry of each row. The plain one-thread CPU reference of cpu.py (cc -O3; built into $GEN_WORK, not into the repo). */
#include <stdint.h>

void trsv_csr_f64(int64_t n, const int32_t *ptr, const int32_t *idx, const double *val, const double *b, double *x) {
    for (int64_t i = 0; i < n; i++) {
        double s = b[i];
        int32_t e = ptr[i + 1] - 1;
        for (int32_t k = ptr[i]; k < e; k++) s -= val[k] * x[idx[k]];
        x[i] = s / val[e];
    }
}

void trsv_csr_f32(int64_t n, const int32_t *ptr, const int32_t *idx, const float *val, const float *b, float *x) {
    for (int64_t i = 0; i < n; i++) {
        float s = b[i];
        int32_t e = ptr[i + 1] - 1;
        for (int32_t k = ptr[i]; k < e; k++) s -= val[k] * x[idx[k]];
        x[i] = s / val[e];
    }
}
