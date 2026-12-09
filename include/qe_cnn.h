#ifndef QE_CNN_H
#define QE_CNN_H

#include <stdint.h>
#include "qe_kernels.h"

#define QE_CNN_PRE   100   /* 1.00 s pre-trigger @ 100 Hz  */
#define QE_CNN_POST  156   /* 1.56 s post-trigger @ 100 Hz */
#define QE_CNN_WIN   (QE_CNN_PRE + QE_CNN_POST) /* 256 samples */
#define QE_CNN_CH    4     /* [hp_Z, hp_N, hp_E, L1_env]   */

/* Total INT8 multiply-accumulate operations per 256-sample inference */
#define QE_CNN_TOTAL_MACS (128*16*32 + 64*32*80 + 32*32*160 + 2*32)

typedef enum {
    QE_BACKEND_SCALAR_C = 0,
    QE_BACKEND_OPT_C    = 1,
    QE_BACKEND_NEON_ASM = 2,
    QE_BACKEND_SDOT_ASM = 3
} qe_backend_t;

const char *qe_backend_name(qe_backend_t backend);

/* Soft-saturating RMS normalization (Soft-AGC) + INT8 quantization. */
void qe_cnn_quantize_window(const float hp_win[QE_CNN_WIN][3],
                            int8_t out_q[QE_CNN_WIN][QE_CNN_CH]);

/* Integer-only 1D-CNN forward pass (zero malloc, static/stack scratch buffers). */
float qe_cnn_infer_custom(const int8_t x_q[QE_CNN_WIN][QE_CNN_CH],
                          int32_t logits_out[2],
                          qe_qgemv_relu_fn kernel_fn,
                          int use_asm_dot);

float qe_cnn_infer(const int8_t x_q[QE_CNN_WIN][QE_CNN_CH],
                   int32_t logits_out[2],
                   qe_backend_t backend);

#endif /* QE_CNN_H */
