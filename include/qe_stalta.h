#ifndef QE_STALTA_H
#define QE_STALTA_H

#include <stdint.h>

/*
 * Streaming recursive STA/LTA trigger (classic seismology detector).
 *
 * Per sample:
 *   1. High-pass each axis (1st-order IIR) to remove gravity / DC offset.
 *   2. Characteristic function  cf = z^2 + n^2 + e^2   (signal energy).
 *   3. sta += (cf - sta) / Nsta      short-term average  (~0.5 s)
 *      lta += (cf - lta) / Nlta      long-term average   (~10 s)
 *   4. Trigger when sta/lta > on_ratio (after LTA warm-up).
 *
 * Fixed memory, no allocation: suitable for a microcontroller.
 */
typedef struct {
    /* configuration */
    float c_sta, c_lta;      /* 1/Nsta, 1/Nlta                     */
    float hp_a;              /* high-pass coefficient              */
    float on_ratio, off_ratio;
    uint32_t warmup;         /* samples before trigger is allowed  */
    /* state */
    float prev_x[3], prev_y[3];
    float sta, lta;
    uint32_t n;
    int triggered;
} qe_stalta;

void qe_stalta_init(qe_stalta *s, float fs, float sta_s, float lta_s,
                    float on_ratio, float off_ratio);

/* Feed one 3-axis sample (g). Writes high-pass filtered sample into hp_out (if non-NULL)
 * and returns the current STA/LTA ratio.
 * *event is set to +1 on trigger ON, -1 on trigger OFF, 0 otherwise. */
float qe_stalta_step(qe_stalta *s, const float xyz[3], float hp_out[3], int *event);

#endif
