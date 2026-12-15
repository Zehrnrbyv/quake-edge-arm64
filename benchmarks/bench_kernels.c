/*
 * Benchmark suite comparing all 4 INT8 1D-CNN execution backends on AArch64 (QEMU):
 *   1. Scalar C          (gcc -O2 -fno-tree-vectorize)
 *   2. Compiler Opt C    (gcc -O2 auto-vectorized)
 *   3. ARMv8.0 NEON ASM  (hand-tuned smull + sadalp, 4-row register tiled)
 *   4. ARMv8.2 SDOT ASM  (hand-tuned sdot, 4-row register tiled + 32B unrolled)
 *
 * Also measures isolated Conv3 kernel latency (32 x 160 = 5,120 MACs/call)
 * and prints CSV_CNN / CSV_KERNEL summary lines for chart generation.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "qe_cnn.h"
#include "qe_kernels.h"
#include "qe_weights.h"
#include "../tests/golden_cnn.h"

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static double bench_full_cnn(const int8_t x_q[QE_CNN_WIN][QE_CNN_CH],
                             qe_backend_t backend, int iters, int32_t out_logits[2])
{
    for (int i = 0; i < 50; i++)
        (void)qe_cnn_infer(x_q, out_logits, backend);

    volatile int32_t sink = 0;
    double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        (void)qe_cnn_infer(x_q, out_logits, backend);
        sink += out_logits[0];
    }
    double elapsed = now_us() - t0;
    (void)sink;
    return elapsed / (double)iters;
}

static double bench_kernel_isolated(qe_qgemv_relu_fn fn, int c_out, int d_len, int iters)
{
    int8_t  patch[160]      __attribute__((aligned(16)));
    int8_t  weights[32*160] __attribute__((aligned(16)));
    int32_t bias[32]        __attribute__((aligned(16)));
    int8_t  out[32]         __attribute__((aligned(16)));

    memset(patch, 37, sizeof(patch));
    memset(weights, -19, sizeof(weights));
    memset(bias, 0, sizeof(bias));

    for (int i = 0; i < 200; i++)
        fn(patch, weights, bias, out, c_out, d_len, QE_CONV3_MULT);

    volatile int8_t sink = 0;
    double t0 = now_us();
    for (int i = 0; i < iters; i++) {
        fn(patch, weights, bias, out, c_out, d_len, QE_CONV3_MULT);
        sink ^= out[0];
    }
    double elapsed = now_us() - t0;
    (void)sink;
    return elapsed / (double)iters;
}

static double bench_kernel_layer(qe_qgemv_relu_fn fn, int c_out, int d_len,
                                 int calls_per_infer, int infers)
{
    int8_t  patch[160]      __attribute__((aligned(16)));
    int8_t  weights[32*160] __attribute__((aligned(16)));
    int32_t bias[32]        __attribute__((aligned(16)));
    int8_t  out[32]         __attribute__((aligned(16)));

    memset(patch, 37, sizeof(patch));
    memset(weights, -19, sizeof(weights));
    memset(bias, 0, sizeof(bias));

    for (int i = 0; i < 200; i++)
        fn(patch, weights, bias, out, c_out, d_len, QE_CONV3_MULT);

    volatile int8_t sink = 0;
    double t0 = now_us();
    for (int it = 0; it < infers; it++) {
        for (int c = 0; c < calls_per_infer; c++) {
            fn(patch, weights, bias, out, c_out, d_len, QE_CONV3_MULT);
            sink ^= out[0];
        }
    }
    double elapsed = now_us() - t0;
    (void)sink;
    return elapsed / (double)infers;
}

static void bench_hotspot_profile(double total_opt_c_us, int infers)
{
    double t_c1 = bench_kernel_layer(qe_qgemv_relu_i8_opt_c, 16,  32, 128, infers);
    double t_c2 = bench_kernel_layer(qe_qgemv_relu_i8_opt_c, 32,  80,  64, infers);
    double t_c3 = bench_kernel_layer(qe_qgemv_relu_i8_opt_c, 32, 160,  32, infers);
    double t_gemv = t_c1 + t_c2 + t_c3;
    double t_other = total_opt_c_us - t_gemv;
    if (t_other < 0.0)
        t_other = 0.0;
    double denom = (t_gemv > total_opt_c_us) ? t_gemv : total_opt_c_us;

    printf("\nHotspot Profiling Breakdown (GCC -O2 C Baseline, N=%d infers)\n", infers);
    printf("--------------------------------------------------------------------------------\n");
    printf("%-38s | %9s | %7s\n", "Stage / Kernel", "us / infer", "Share");
    printf("--------------------------------------------------------------------------------\n");
    printf("%-38s | %9.2f | %6.1f%%\n", "Conv1 GEMV+ReLU+Q20 (128 x 16x32)",  t_c1,    100.0 * t_c1 / denom);
    printf("%-38s | %9.2f | %6.1f%%\n", "Conv2 GEMV+ReLU+Q20 ( 64 x 32x80)",  t_c2,    100.0 * t_c2 / denom);
    printf("%-38s | %9.2f | %6.1f%%\n", "Conv3 GEMV+ReLU+Q20 ( 32 x 32x160)", t_c3,    100.0 * t_c3 / denom);
    printf("--------------------------------------------------------------------------------\n");
    printf("%-38s | %9.2f | %6.1f%%\n", "Total GEMV+ReLU+Q20 Hot Kernel",      t_gemv,  100.0 * t_gemv / denom);
    printf("%-38s | %9.2f | %6.1f%%\n", "Other (Pad/Memcpy/Pool/GAP/Dense)",   t_other, 100.0 * t_other / denom);
    printf("CSV_PROFILE,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
           t_c1, t_c2, t_c3, t_gemv, t_other, denom);
}

int main(void)
{
    int8_t x_q[QE_CNN_WIN][QE_CNN_CH] __attribute__((aligned(16)));
    memcpy(x_q, &qe_golden_inputs[2 * QE_CNN_WIN * QE_CNN_CH], sizeof(x_q));

    const int cnn_iters = 1500;
    const qe_backend_t backends[] = {
        QE_BACKEND_SCALAR_C,
        QE_BACKEND_OPT_C,
#if defined(__aarch64__)
        QE_BACKEND_NEON_ASM,
        QE_BACKEND_SDOT_ASM
#endif
    };
    const int n_b = (int)(sizeof(backends) / sizeof(backends[0]));

    double times_us[4] = {0};
    int32_t ref_logits[2] = {0, 0};

    printf("================================================================================\n");
    printf("quake-edge INT8 1D-CNN Benchmark on AArch64 (QEMU) | %d MACs/infer | N=%d\n",
           QE_CNN_TOTAL_MACS, cnn_iters);
    printf("================================================================================\n");
    printf("%-34s | %9s | %11s | %9s | %s\n",
           "Backend", "Latency", "Throughput", "Speedup", "Bit-Exact");
    printf("--------------------------------------------------------------------------------\n");

    for (int b = 0; b < n_b; b++) {
        int32_t logits[2] = {0, 0};
        times_us[b] = bench_full_cnn(x_q, backends[b], cnn_iters, logits);
        if (b == 0) {
            ref_logits[0] = logits[0];
            ref_logits[1] = logits[1];
        }
        int exact = (logits[0] == ref_logits[0] && logits[1] == ref_logits[1]);
        double mops = (2.0 * QE_CNN_TOTAL_MACS) / times_us[b];
        double sp = times_us[0] / times_us[b];
        printf("%-34s | %6.1f us | %6.1f MOPS | %7.2fx  | %s\n",
               qe_backend_name(backends[b]), times_us[b], mops, sp,
               exact ? "YES (0 diff)" : "MISMATCH!");
    }
    printf("--------------------------------------------------------------------------------\n");
    if (n_b == 4) {
        printf("SDOT ASM vs GCC -O2 C speedup: %.2fx | SDOT ASM vs Scalar C: %.2fx\n",
               times_us[1] / times_us[3], times_us[0] / times_us[3]);
    }

    const qe_qgemv_relu_fn kfns[] = {
        qe_qgemv_relu_i8_scalar_c,
        qe_qgemv_relu_i8_opt_c,
#if defined(__aarch64__)
        qe_qgemv_relu_i8_neon_asm,
        qe_qgemv_relu_i8_sdot_asm
#endif
    };
    const int k_iters = 80000;
    double k_us[4] = {0};
    printf("\nIsolated Hot Kernel: Conv3 GEMV+ReLU+Q20 (32 out x 160 dot = 5,120 MACs, N=%d)\n", k_iters);
    printf("--------------------------------------------------------------------------------\n");
    for (int b = 0; b < n_b; b++) {
        k_us[b] = bench_kernel_isolated(kfns[b], 32, 160, k_iters);
        printf("%-34s | %6.3f us/call | %7.2fx vs Scalar\n",
               qe_backend_name(backends[b]), k_us[b], k_us[0] / k_us[b]);
    }
    printf("================================================================================\n");
    if (n_b == 4) {
        printf("CSV_CNN,%.2f,%.2f,%.2f,%.2f\n", times_us[0], times_us[1], times_us[2], times_us[3]);
        printf("CSV_KERNEL,%.4f,%.4f,%.4f,%.4f\n", k_us[0], k_us[1], k_us[2], k_us[3]);
    }
    bench_hotspot_profile(times_us[1], cnn_iters);
    printf("================================================================================\n");
    return 0;
}
