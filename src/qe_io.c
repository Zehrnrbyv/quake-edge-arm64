#include "qe_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int qe_record_load(const char *path, qe_record *rec)
{
    memset(rec, 0, sizeof(*rec));
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }

    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "QEW1", 4) != 0) {
        fprintf(stderr, "%s: not a QEW1 file\n", path);
        fclose(f);
        return -1;
    }
    /* Header fields are little-endian; AArch64 Linux is little-endian too. */
    if (fread(&rec->fs, 4, 1, f) != 1 || fread(&rec->nch, 4, 1, f) != 1 ||
        fread(&rec->npts, 4, 1, f) != 1 || fread(&rec->t0, 4, 1, f) != 1 ||
        rec->nch != 3 || rec->fs == 0) {
        fprintf(stderr, "%s: bad header\n", path);
        fclose(f);
        return -1;
    }

    size_t n = (size_t)rec->npts * rec->nch;
    rec->data = malloc(n * sizeof(float));   /* host-side loader only */
    if (!rec->data || fread(rec->data, sizeof(float), n, f) != n) {
        fprintf(stderr, "%s: truncated data\n", path);
        qe_record_free(rec);
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

void qe_record_free(qe_record *rec)
{
    free(rec->data);
    rec->data = NULL;
}
