#include "qe_cnn.h"
#include "qe_weights.h"

#include <math.h>
#include <string.h>

const char *qe_backend_name(qe_backend_t backend)
{
    switch (backend) {
    case QE_BACKEND_SCALAR_C: return "Scalar C (-fno-tree-vectorize)";
    case QE_BACKEND_OPT_C:    return "GCC -O2 C (auto-vectorized)";
    case QE_BACKEND_NEON_ASM: return "ARMv8.0 NEON ASM (smull+sadalp)";
    case QE_BACKEND_SDOT_ASM: return "ARMv8.2 SDOT ASM (4-row tiled)";
    default:                  return "Unknown";
    }
}

void qe_cnn_quantize_window(const float hp_win[QE_CNN_WIN][3],
                            int8_t out_q[QE_CNN_WIN][QE_CNN_CH])
{
    double sum_sq = 0.0;
    for (int i = 0; i < QE_CNN_WIN; i++) {
        for (int c = 0; c < 3; c++) {
            double v = (double)hp_win[i][c];
            sum_sq += v * v;
        }
    }
    float rms = (float)sqrt(sum_sq / (double)(QE_CNN_WIN * 3));
    float s = 2.5f * rms;
    if (s < 1e-8f)
        s = 1e-8f;
    float s2 = s * s;

    for (int i = 0; i < QE_CNN_WIN; i++) {
        float norm[3];
        float l1 = 0.0f;
        for (int c = 0; c < 3; c++) {
            float x = hp_win[i][c];
            float y = x / sqrtf(x * x + s2);
            norm[c] = y;
            l1 += fabsf(y);
        }
        float env = l1 * 0.57735027f;
        if (env > 1.0f)
            env = 1.0f;

        float feat[4] = { norm[0], norm[1], norm[2], env };
        for (int c = 0; c < 4; c++) {
            int q = (int)lrintf(feat[c] * 127.0f);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_q[i][c] = (int8_t)q;
        }
    }
}

static void conv1d_layer_i8(const int8_t *x_in, int l_in, int c_in,
                            const int8_t *weights, const int32_t *bias,
                            int c_out, int ksz, int stride, int pad,
                            int32_t mult, int8_t *x_pad_buf, int8_t *out,
                            qe_qgemv_relu_fn kernel_fn)
{
    const int l_pad = l_in + 2 * pad;
    const int d_len = ksz * c_in;
    const int l_out = (l_pad - ksz) / stride + 1;

    memset(x_pad_buf, 0, (size_t)pad * c_in);
    memcpy(x_pad_buf + pad * c_in, x_in, (size_t)l_in * c_in);
    memset(x_pad_buf + (pad + l_in) * c_in, 0, (size_t)pad * c_in);

    for (int t = 0; t < l_out; t++) {
        const int8_t *patch = x_pad_buf + (t * stride) * c_in;
        kernel_fn(patch, weights, bias, out + t * c_out, c_out, d_len, mult);
    }
}

static void maxpool2_1d_i8(const int8_t *in, int l_in, int ch, int8_t *out)
{
    const int l_out = l_in / 2;
    for (int t = 0; t < l_out; t++) {
        const int8_t *a = in + (2 * t) * ch;
        const int8_t *b = in + (2 * t + 1) * ch;
        int8_t *dst = out + t * ch;
        for (int c = 0; c < ch; c++) {
            dst[c] = a[c] >= b[c] ? a[c] : b[c];
        }
    }
}

float qe_cnn_infer_custom(const int8_t x_q[QE_CNN_WIN][QE_CNN_CH],
                          int32_t logits_out[2],
                          qe_qgemv_relu_fn kernel_fn,
                          int use_asm_dot)
{
    int8_t pad_buf[36 * 32] __attribute__((aligned(16)));
    int8_t buf_a[128 * 16]  __attribute__((aligned(16)));
    int8_t buf_b[64 * 32]   __attribute__((aligned(16)));
    int8_t gap[32]          __attribute__((aligned(16)));

    /* Layer 1: Conv1 (256x4 -> 128x16) + MaxPool(2) -> 64x16 */
    conv1d_layer_i8(&x_q[0][0], 256, 4, qe_conv1_w, qe_conv1_b,
                    16, 8, 2, 3, QE_CONV1_MULT, pad_buf, buf_a, kernel_fn);
    maxpool2_1d_i8(buf_a, 128, 16, buf_b);

    /* Layer 2: Conv2 (64x16 -> 64x32) + MaxPool(2) -> 32x32 */
    conv1d_layer_i8(buf_b, 64, 16, qe_conv2_w, qe_conv2_b,
                    32, 5, 1, 2, QE_CONV2_MULT, pad_buf, buf_b, kernel_fn);
    maxpool2_1d_i8(buf_b, 64, 32, buf_a);

    /* Layer 3: Conv3 (32x32 -> 32x32) */
    conv1d_layer_i8(buf_a, 32, 32, qe_conv3_w, qe_conv3_b,
                    32, 5, 1, 2, QE_CONV3_MULT, pad_buf, buf_b, kernel_fn);

    /* Global Average Pooling over 32 steps */
    for (int c = 0; c < 32; c++) {
        int32_t sum = 0;
        for (int t = 0; t < 32; t++) {
            sum += (int32_t)buf_b[t * 32 + c];
        }
        gap[c] = (int8_t)((sum + 16) >> 5);
    }

    int32_t l0, l1;
#if defined(__aarch64__)
    if (use_asm_dot) {
        l0 = qe_fc_b[0] + qe_dot_i8_sdot_asm(gap, &qe_fc_w[0], 32);
        l1 = qe_fc_b[1] + qe_dot_i8_sdot_asm(gap, &qe_fc_w[32], 32);
    } else
#endif
    {
        (void)use_asm_dot;
        l0 = qe_fc_b[0] + qe_dot_i8_c(gap, &qe_fc_w[0], 32);
        l1 = qe_fc_b[1] + qe_dot_i8_c(gap, &qe_fc_w[32], 32);
    }

    if (logits_out) {
        logits_out[0] = l0;
        logits_out[1] = l1;
    }

    float diff = (float)(l1 - l0) * QE_LOGIT_SCALE;
    if (diff > 30.0f) return 1.0f;
    if (diff < -30.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-diff));
}

float qe_cnn_infer(const int8_t x_q[QE_CNN_WIN][QE_CNN_CH],
                   int32_t logits_out[2],
                   qe_backend_t backend)
{
    switch (backend) {
    case QE_BACKEND_SCALAR_C:
        return qe_cnn_infer_custom(x_q, logits_out, qe_qgemv_relu_i8_scalar_c, 0);
    case QE_BACKEND_OPT_C:
        return qe_cnn_infer_custom(x_q, logits_out, qe_qgemv_relu_i8_opt_c, 0);
#if defined(__aarch64__)
    case QE_BACKEND_NEON_ASM:
        return qe_cnn_infer_custom(x_q, logits_out, qe_qgemv_relu_i8_neon_asm, 1);
    case QE_BACKEND_SDOT_ASM:
        return qe_cnn_infer_custom(x_q, logits_out, qe_qgemv_relu_i8_sdot_asm, 1);
#endif
    default:
        return qe_cnn_infer_custom(x_q, logits_out, qe_qgemv_relu_i8_opt_c, 0);
    }
}
