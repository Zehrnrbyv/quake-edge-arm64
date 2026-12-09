#include "qe_stalta.h"

#include <math.h>
#include <string.h>

void qe_stalta_init(qe_stalta *s, float fs, float sta_s, float lta_s,
                    float on_ratio, float off_ratio)
{
    memset(s, 0, sizeof(*s));
    s->c_sta = 1.0f / (sta_s * fs);
    s->c_lta = 1.0f / (lta_s * fs);
    /* 1st-order high-pass, corner ~0.5 Hz:  y[n] = a*(y[n-1] + x[n] - x[n-1]) */
    const float fc = 0.5f;
    const float rc = 1.0f / (2.0f * (float)M_PI * fc);
    s->hp_a = rc / (rc + 1.0f / fs);
    s->on_ratio = on_ratio;
    s->off_ratio = off_ratio;
    s->warmup = (uint32_t)(lta_s * fs);
}

float qe_stalta_step(qe_stalta *s, const float xyz[3], float hp_out[3], int *event)
{
    float cf = 0.0f;
    for (int k = 0; k < 3; k++) {
        float y = s->hp_a * (s->prev_y[k] + xyz[k] - s->prev_x[k]);
        s->prev_x[k] = xyz[k];
        s->prev_y[k] = y;
        if (hp_out) hp_out[k] = y;
        cf += y * y;
    }

    if (s->n == 0) {
        s->sta = s->lta = cf;
    } else {
        s->sta += (cf - s->sta) * s->c_sta;
        s->lta += (cf - s->lta) * s->c_lta;
    }
    s->n++;

    float ratio = (s->n > s->warmup && s->lta > 0.0f) ? s->sta / s->lta : 0.0f;

    *event = 0;
    if (!s->triggered && ratio > s->on_ratio) {
        s->triggered = 1;
        *event = +1;
    } else if (s->triggered && ratio < s->off_ratio) {
        s->triggered = 0;
        *event = -1;
    }
    return ratio;
}
