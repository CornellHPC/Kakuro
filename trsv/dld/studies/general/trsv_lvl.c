/* trsv_lvl.c — level-scheduled forward substitution L x = b with OpenMP on a sorted CSR lower-triangular factor whose
   diagonal is the last entry of each row (base_pm.py: the parallel CPU baseline; a plain level schedule, not a tuned
   library). trsv_levels: level of a row = 1 + the largest level among the rows it reads (0 if it reads none).
   gcc -O3 -march=native -fopenmp. */
#include <stdint.h>

int32_t trsv_levels(int64_t n, const int32_t *ptr, const int32_t *idx, int32_t *lvl) {
    int32_t m = 0;
    for (int64_t i = 0; i < n; i++) {
        int32_t l = 0, e = ptr[i + 1] - 1;
        for (int32_t k = ptr[i]; k < e; k++) {
            int32_t t = lvl[idx[k]] + 1;
            if (t > l) l = t;
        }
        lvl[i] = l;
        if (l + 1 > m) m = l + 1;
    }
    return m;
}

/* rows[lptr[l] .. lptr[l + 1]) = the rows of level l; one parallel region, one barrier per level */
void trsv_lvl_f64(const int32_t *ptr, const int32_t *idx, const double *val, const double *b, double *x,
                  int32_t nlev, const int64_t *lptr, const int32_t *rows, int32_t threads) {
    #pragma omp parallel num_threads(threads)
    for (int32_t l = 0; l < nlev; l++) {
        #pragma omp for schedule(static)
        for (int64_t q = lptr[l]; q < lptr[l + 1]; q++) {
            int32_t i = rows[q], e = ptr[i + 1] - 1;
            double s = b[i];
            for (int32_t k = ptr[i]; k < e; k++) s -= val[k] * x[idx[k]];
            x[i] = s / val[e];
        }
    }
}

void trsv_lvl_f32(const int32_t *ptr, const int32_t *idx, const float *val, const float *b, float *x,
                  int32_t nlev, const int64_t *lptr, const int32_t *rows, int32_t threads) {
    #pragma omp parallel num_threads(threads)
    for (int32_t l = 0; l < nlev; l++) {
        #pragma omp for schedule(static)
        for (int64_t q = lptr[l]; q < lptr[l + 1]; q++) {
            int32_t i = rows[q], e = ptr[i + 1] - 1;
            float s = b[i];
            for (int32_t k = ptr[i]; k < e; k++) s -= val[k] * x[idx[k]];
            x[i] = s / val[e];
        }
    }
}
