/*
 * quake-edge: two-stage embedded earthquake early-warning detector.
 *
 * Stage 1 (every sample @ 100 Hz): streaming IIR high-pass + recursive STA/LTA trigger.
 * Stage 2 (upon trigger + 1.56 s): zero-allocation INT8 1D-CNN classifies the 2.56 s
 *   3-axis ring-buffer window to confirm real P-waves and reject impulsive false alarms.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "qe_io.h"
#include "qe_stalta.h"
#include "qe_cnn.h"

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <recording.qew> [ratios.f32] [--scalar|--opt|--neon|--sdot]\n", argv[0]);
        return 2;
    }

    qe_backend_t backend =
#if defined(__aarch64__)
        QE_BACKEND_SDOT_ASM;
#else
        QE_BACKEND_OPT_C;
#endif
    const char *rec_path = argv[1];
    const char *dump_path = NULL;
    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--scalar") == 0)      backend = QE_BACKEND_SCALAR_C;
        else if (strcmp(argv[a], "--opt") == 0)    backend = QE_BACKEND_OPT_C;
        else if (strcmp(argv[a], "--neon") == 0)   backend = QE_BACKEND_NEON_ASM;
        else if (strcmp(argv[a], "--sdot") == 0)   backend = QE_BACKEND_SDOT_ASM;
        else                                       dump_path = argv[a];
    }

    qe_record rec;
    if (qe_record_load(rec_path, &rec) != 0)
        return 1;
    printf("======================================================================\n");
    printf("quake-edge | %s (%u Hz, %.1f s) | %s\n",
           rec_path, rec.fs, (double)rec.npts / rec.fs, qe_backend_name(backend));
    printf("======================================================================\n");

    FILE *dump = dump_path ? fopen(dump_path, "wb") : NULL;

    qe_stalta det;
    qe_stalta_init(&det, (float)rec.fs, 0.5f, 10.0f, 4.0f, 1.5f);

    /* Fixed 3 KB circular ring buffer for high-pass filtered 3-axis samples */
    float ring[QE_CNN_WIN][3];
    memset(ring, 0, sizeof(ring));
    uint32_t ring_pos = 0;

    int pending = 0;
    uint32_t countdown = 0;
    uint32_t trig_sample = 0;
    float trig_ratio = 0.0f;

    int total_triggers = 0;
    int confirmed_alerts = 0;
    int rejected_alarms = 0;

    for (uint32_t i = 0; i < rec.npts; i++) {
        int ev = 0;
        float hp[3];
        float r = qe_stalta_step(&det, &rec.data[i * 3], hp, &ev);
        if (dump) fwrite(&r, sizeof r, 1, dump);

        ring[ring_pos][0] = hp[0];
        ring[ring_pos][1] = hp[1];
        ring[ring_pos][2] = hp[2];
        ring_pos = (ring_pos + 1) % QE_CNN_WIN;

        if (ev > 0 && !pending && i >= QE_CNN_PRE) {
            pending = 1;
            countdown = QE_CNN_POST - 1;
            trig_sample = i;
            trig_ratio = r;
            total_triggers++;
        } else if (pending) {
            if (countdown > 0) {
                countdown--;
            } else {
                /* Unwrap circular ring buffer: oldest..newest = [trig - 100 .. trig + 155] */
                float win[QE_CNN_WIN][3];
                for (int k = 0; k < QE_CNN_WIN; k++) {
                    uint32_t idx = (ring_pos + (uint32_t)k) % QE_CNN_WIN;
                    win[k][0] = ring[idx][0];
                    win[k][1] = ring[idx][1];
                    win[k][2] = ring[idx][2];
                }

                int8_t x_q[QE_CNN_WIN][QE_CNN_CH] __attribute__((aligned(16)));
                int32_t logits[2];

                double t0_us = now_us();
                qe_cnn_quantize_window(win, x_q);
                float prob = qe_cnn_infer(x_q, logits, backend);
                double dt_us = now_us() - t0_us;

                double t_trig = rec.t0 + (double)trig_sample / rec.fs;
                double t_conf = rec.t0 + (double)i / rec.fs;
                int is_quake = (logits[1] > logits[0]);

                if (is_quake) {
                    confirmed_alerts++;
                    printf("[ALERT]    trig=%+6.2fs -> confirmed=%+6.2fs | STA/LTA=%5.2f | "
                           "CNN P-prob=%5.1f%% | infer=%.0f us -> EARTHQUAKE P-WAVE!\n",
                           t_trig, t_conf, (double)trig_ratio, (double)(prob * 100.0f), dt_us);
                } else {
                    rejected_alarms++;
                    printf("[REJECTED] trig=%+6.2fs -> checked  =%+6.2fs | STA/LTA=%5.2f | "
                           "CNN P-prob=%5.1f%% | infer=%.0f us -> False alarm suppressed\n",
                           t_trig, t_conf, (double)trig_ratio, (double)(prob * 100.0f), dt_us);
                }
                pending = 0;
            }
        }
    }

    printf("----------------------------------------------------------------------\n");
    printf("Summary: %d STA/LTA triggers -> %d confirmed earthquake alerts, %d false alarms rejected\n",
           total_triggers, confirmed_alerts, rejected_alarms);

    if (dump) fclose(dump);
    qe_record_free(&rec);
    return 0;
}
