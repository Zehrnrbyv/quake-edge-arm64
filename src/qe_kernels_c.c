#include "qe_kernels.h"

#define QE_SHIFT 20

static inline int8_t requantize_relu(int32_t acc, int32_t mult)
{
    if (acc <= 0)
        return 0;
    int64_t prod = (int64_t)acc * (int64_t)mult + (1LL << (QE_SHIFT - 1));
    int32_t rq = (int32_t)(prod >> QE_SHIFT);
    return (int8_t)(rq > 127 ? 127 : rq);
}

/* Pure scalar C baseline (disable tree-vectorization to measure scalar ISA vs SIMD) */
__attribute__((optimize("no-tree-vectorize")))
void qe_qgemv_relu_i8_scalar_c(const int8_t *patch, const int8_t *weights,
                               const int32_t *bias, int8_t *out,
                               int c_out, int d_len, int32_t mult)
{
    for (int oc = 0; oc < c_out; oc++) {
        const int8_t *w_row = weights + oc * d_len;
        int32_t acc = bias[oc];
        for (int j = 0; j < d_len; j++) {
            acc += (int32_t)w_row[j] * (int32_t)patch[j];
        }
        out[oc] = requantize_relu(acc, mult);
    }
}

/* Compiler-optimized C (-O2 with GCC auto-vectorizer enabled) */
void qe_qgemv_relu_i8_opt_c(const int8_t *patch, const int8_t *weights,
                            const int32_t *bias, int8_t *out,
                            int c_out, int d_len, int32_t mult)
{
    for (int oc = 0; oc < c_out; oc++) {
        const int8_t *w_row = weights + oc * d_len;
        int32_t acc = bias[oc];
        for (int j = 0; j < d_len; j++) {
            acc += (int32_t)w_row[j] * (int32_t)patch[j];
        }
        out[oc] = requantize_relu(acc, mult);
    }
}

int32_t qe_dot_i8_c(const int8_t *a, const int8_t *b, int len)
{
    int32_t acc = 0;
    for (int i = 0; i < len; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}
