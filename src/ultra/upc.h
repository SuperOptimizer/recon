#pragma once
#include <stddef.h>
#include <stdint.h>
/* frames of one projection container: n frames of H x W float32 (lossy: the unbiased cell values; lossless: exact), dataset order */
typedef struct {
    float *f;
    int n, H, W, Hfull;   /* H: rows held (a band), Hfull: the frame's */
    float step;
    uint16_t *q;          /* upc_read_q of a pband container: the cells instead of f (f nullptr), value = cell[q]; free q and cell */
    float *cell;
    int ncell;
    int plain;            /* cell[i] = i: the cells are the values */
} upc_frames;
/* decode frames 0 .. upto-1 (upto <= 0: all) of a container in memory / on disk, all rows (r1 <= r0) or rows [r0, r1).
   0 ok, -1 corrupt or unreadable. Caller frees F->f. */
int upc_decode(const uint8_t *c, size_t n, upc_frames *F, int upto, int r0, int r1);
int upc_read(const char *path, upc_frames *F, int upto, int r0, int r1);
/* as upc_read, but a pband container (recon's PBC1) is held as its u16 cells and their table (F->q, F->cell: half the memory of f32,
   the same values); any other container as f32 (F->f). 0 / -1 */
int upc_read_q(const char *path, upc_frames *F, int upto, int r0, int r1);
/* 1 if the container at path (or its .pbd twin) is a pband container, 0 if another kind, -1 unreadable (reads its first 4 bytes) */
int upc_is_pband(const char *path);
/* text header value of key ("kind", "step", "source", ...). 0 / -1 */
int upc_field(const uint8_t *c, size_t n, const char *key, char *out, size_t cap);
/* the stored HDF5 skeleton (for frame files) or the whole file (for masters and other non-detector files); caller frees */
uint8_t *upc_skeleton(const uint8_t *c, size_t n, size_t *len);
/* the header CRC: the text header's last line "hcrc <8 hex>" (UPC_HCRC_LINE bytes with its newline), CRC-32 of the text before it and of
   the bytes from the skeleton length through the stream length (offset ps: the stream's first byte). upc_hcrc: 1 verified, 0 absent (a
   container from before 2026-12-04), -1 mismatch or corrupt layout. upc_decode refuses -1. */
enum { UPC_HCRC_LINE = 14 };
int upc_hcrc(const uint8_t *c, size_t n);
uint32_t upc_hcrc_of(const uint8_t *c, size_t tl, size_t ps);
