/*
 * Bit-exact verification suite for ALL backends:
 *   1) Portable Scalar C
 *   2) GCC -O2 Auto-Vectorized C
 *   3) Hand-Tuned ARMv8.0 NEON ASM (smull + sadalp)
 *   4) Hand-Tuned ARMv8.2-A SDOT ASM (4-row register tiled)
 *
 * Tests both Python-exported golden CNN vectors AND randomized edge-case kernel tests
 * (including extreme -128..+127 values and all d_len = 32, 80, 160 shapes).
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

#include "qe_cnn.h"
#include "qe_kernels.h"
#include "../tests/golden_cnn.h"

#if defined(__aarch64__)
static uint32_t lcg_state = 0x12345678u;
static int8_t rand_i8(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (int8_t)((int32_t)(lcg_state >> 24) - 128);
}
#endif

static int test_kernel_stress(void)
{
#if !defined(__aarch64__)
    return 0;
#else
    const int d_lens[3]  = { 32, 80, 160 };
    const int c_outs[3]  = { 16, 32,  32 };
    const int32_t mults[3] = { 11234, 4871, 2945 };

    int8_t  patch[160]      __attribute__((aligned(16)));
    int8_t  weights[32*160] __attribute__((aligned(16)));
    int32_t bias[32]        __attribute__((aligned(16)));
    int8_t  out_c[32], out_neon[32], out_sdot[32];

    for (int s = 0; s < 3; s++) {
        int d_len = d_lens[s], c_out = c_outs[s];
        for (int trial = 0; trial < 20; trial++) {
            for (int j = 0; j < d_len; j++)
                patch[j] = (trial == 0) ? -128 : rand_i8();
            for (int i = 0; i < c_out * d_len; i++)
                weights[i] = (trial == 0) ? -128 : rand_i8();
            for (int oc = 0; oc < c_out; oc++)
                bias[oc] = (int32_t)rand_i8() * 500;

            qe_qgemv_relu_i8_scalar_c(patch, weights, bias, out_c, c_out, d_len, mults[s]);
            qe_qgemv_relu_i8_neon_asm(patch, weights, bias, out_neon, c_out, d_len, mults[s]);
            qe_qgemv_relu_i8_sdot_asm(patch, weights, bias, out_sdot, c_out, d_len, mults[s]);

            if (memcmp(out_c, out_neon, (size_t)c_out) != 0 ||
                memcmp(out_c, out_sdot, (size_t)c_out) != 0) {
                fprintf(stderr, "STRESS FAIL: shape=(%d,%d) trial=%d\n", c_out, d_len, trial);
                return 1;
            }
        }
    }
    printf("Kernel stress tests (60 random & -128 extreme trials across d=32,80,160): PASS\n");
    return 0;
#endif
}

int main(void)
{
    int failures = 0;
#if defined(__aarch64__)
    const qe_backend_t backends[] = {
        QE_BACKEND_SCALAR_C, QE_BACKEND_OPT_C, QE_BACKEND_NEON_ASM, QE_BACKEND_SDOT_ASM
    };
    const int n_backends = 4;
#else
    const qe_backend_t backends[] = { QE_BACKEND_SCALAR_C, QE_BACKEND_OPT_C };
    const int n_backends = 2;
#endif

    printf("=== quake-edge Bit-Exact Verification Suite ===\n");
    failures += test_kernel_stress();

    for (int b = 0; b < n_backends; b++) {
        printf("\nBackend: %s\n", qe_backend_name(backends[b]));
        for (int i = 0; i < QE_NUM_GOLDEN; i++) {
            int8_t x_q[QE_CNN_WIN][QE_CNN_CH] __attribute__((aligned(16)));
            memcpy(x_q, &qe_golden_inputs[i * QE_CNN_WIN * QE_CNN_CH], sizeof(x_q));

            int32_t logits[2] = {0, 0};
            float prob = qe_cnn_infer(x_q, logits, backends[b]);

            int32_t exp0 = qe_golden_logits[i * 2 + 0];
            int32_t exp1 = qe_golden_logits[i * 2 + 1];
            int ok = (logits[0] == exp0 && logits[1] == exp1);
            printf("  [%d] expected=[%6d, %6d] | got=[%6d, %6d] | prob=%5.1f%% -> %s\n",
                   i, exp0, exp1, logits[0], logits[1], (double)(prob * 100.0f),
                   ok ? "PASS" : "FAIL");
            if (!ok) failures++;
        }
    }

    printf("\nResult: %s\n", failures == 0 ? "ALL BIT-EXACT TESTS PASSED!" : "FAILURES DETECTED");
    return failures == 0 ? 0 : 1;
}
