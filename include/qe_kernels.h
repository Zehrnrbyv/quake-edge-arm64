#ifndef QE_KERNELS_H
#define QE_KERNELS_H

#include <stdint.h>

/*
 * Performance-critical INT8 linear-algebra kernels for 1D-CNN inference.
 *
 * Portable C reference kernels live in src/qe_kernels_c.c.
 * Hand-tuned ARM64 NEON & ARMv8.2-A SDOT assembly kernels live in asm/qe_kernels_neon.S.
 */

typedef void (*qe_qgemv_relu_fn)(
    const int8_t  *patch,    /* [d_len] contiguous input slice (multiple of 16) */
    const int8_t  *weights,  /* [c_out * d_len] row-major INT8 weights          */
    const int32_t *bias,     /* [c_out] INT32 biases                            */
    int8_t        *out,      /* [c_out] quantized post-ReLU INT8 output [0..127]*/
    int            c_out,    /* number of output channels (16 or 32)            */
    int            d_len,    /* dot-product length (32, 80, or 160)             */
    int32_t        mult      /* fixed-point requantization multiplier (Q20)     */
);

/* Portable scalar C baseline (compiled without auto-vectorization) */
void qe_qgemv_relu_i8_scalar_c(const int8_t *patch, const int8_t *weights,
                               const int32_t *bias, int8_t *out,
                               int c_out, int d_len, int32_t mult);

/* Compiler-optimized C (-O2 with GCC auto-vectorizer) */
void qe_qgemv_relu_i8_opt_c(const int8_t *patch, const int8_t *weights,
                            const int32_t *bias, int8_t *out,
                            int c_out, int d_len, int32_t mult);

/* Portable INT8 dot product in C (final Dense layer) */
int32_t qe_dot_i8_c(const int8_t *a, const int8_t *b, int len);

#if defined(__aarch64__)
/* Hand-tuned ARMv8.0 NEON SIMD assembly (smull + sadalp, 4-row tiled) */
void qe_qgemv_relu_i8_neon_asm(const int8_t *patch, const int8_t *weights,
                               const int32_t *bias, int8_t *out,
                               int c_out, int d_len, int32_t mult);

/* Hand-tuned ARMv8.2-A hardware SDOT assembly (4-row tiled, 32B unrolled) */
void qe_qgemv_relu_i8_sdot_asm(const int8_t *patch, const int8_t *weights,
                               const int32_t *bias, int8_t *out,
                               int c_out, int d_len, int32_t mult);

/* Hand-tuned ARMv8.2-A hardware SDOT dot product */
int32_t qe_dot_i8_sdot_asm(const int8_t *a, const int8_t *b, int len);
#endif

#endif /* QE_KERNELS_H */
