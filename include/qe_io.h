#ifndef QE_IO_H
#define QE_IO_H

#include <stdint.h>

/* A 3-component acceleration recording (units: g), interleaved Z,N,E. */
typedef struct {
    uint32_t fs;      /* sampling rate [Hz]                         */
    uint32_t nch;     /* channels (3)                               */
    uint32_t npts;    /* samples per channel                        */
    float    t0;      /* start time relative to event origin [s]    */
    float   *data;    /* npts * nch values                          */
} qe_record;

/* Returns 0 on success. Caller frees with qe_record_free(). */
int  qe_record_load(const char *path, qe_record *rec);
void qe_record_free(qe_record *rec);

#endif
