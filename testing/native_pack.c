#include <stdint.h>

static int put(uint32_t *out, int64_t ws, int64_t ps, int pe, uint32_t capacity, uint32_t entry) {
    uint32_t *count = out + pe * ps;
    uint32_t position = *count;
    if (position >= capacity) return 1;
    uint32_t *word = out + (1 + (position >> 1)) * ws + pe * ps;
    *word |= entry << ((position & 1) * 16);
    *count = position + 1;
    return 0;
}

/* CSC in the forward case, CSR in the transpose case. */
int format_strip(uint32_t *out, int64_t ws, int64_t ps,
                 const int32_t *ptr, const int32_t *indices, int n_outer,
                 int transpose, int row_bits, int mutation_step, int n_pe,
                 int max_nnz, int words, int32_t *prev, int32_t *nnz) {
    uint32_t capacity = 2 * words;
    uint32_t mask = (1u << row_bits) - 1;
    uint32_t gap_max = (1u << (16-row_bits)) - 1;
    uint32_t escape = (gap_max << row_bits) | mask;
    for (int outer = 0; outer < n_outer; ++outer) {
        for (int32_t k = ptr[outer]; k < ptr[outer+1]; ++k) {
            int inner = indices[k];
            int mut = transpose ? inner : outer;
            int pe = mut / mutation_step;
            int x = transpose ? outer : mut % mutation_step;
            int y = transpose ? mut % mutation_step : inner;
            if (pe >= n_pe || pe < 0 || y < 0 || y >= (int)mask || x < prev[pe]) return 2;
            if (++nnz[pe] > max_nnz) return 3;
            uint32_t gap = x - prev[pe];
            while (gap > gap_max) {
                if (put(out, ws, ps, pe, capacity, escape)) return 4;
                gap -= gap_max;
            }
            if (put(out, ws, ps, pe, capacity, (gap << row_bits) | y)) return 5;
            prev[pe] = x;
        }
    }
    return 0;
}

/* Decode sorted column gaps directly into CSR indices. Excess values in the
   archive are little-endian uint32 and may start at an unaligned address. */
int decode_columns(const int64_t *row_ptr, int rows, const uint8_t *gaps,
                   const uint8_t *excess, int64_t excess_count, int cols,
                   int32_t *indices) {
    int64_t escape = 0;
    for (int row = 0; row < rows; ++row) {
        uint64_t column = 0;
        for (int64_t k = row_ptr[row]; k < row_ptr[row + 1]; ++k) {
            column += gaps[k];
            if (gaps[k] == 255) {
                if (escape == excess_count) return 1;
                const uint8_t *p = excess + 4 * escape++;
                column += (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                          ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            }
            if (column >= (uint64_t)cols) return 2;
            indices[k] = (int32_t)column;
        }
    }
    return escape == excess_count ? 0 : 1;
}
