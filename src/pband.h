#pragma once
#include <stddef.h>
#include <stdint.h>
/* pband: recon's projection codec. One stream = one group of n frames of one detector part (a source file), cut into independent
   bands of B rows: a box decodes only the bands its rows reach, at a cost proportional to them.

   Pixels are cells q (u16): indices into a table of the values they decode to (the stored pcodec cells, or the cells of a
   noise-bounded quantiser of the raw frames). Per band, frame 0 is predicted by MED over the band's causal neighbours; frames >= 1 by
   a least-squares linear predictor over 12 causal taps (W N NW NE WW NN of the frame, C W E N S of frame - 1, C of frame - 2; frame 1
   uses frame 0 for frame - 2) plus a constant, weights fitted per band (x 1/4096, stored). Rows above the band are never used.
   Residuals map to 56 tokens (zigzag below 32 directly, then exponent + next bit, the remaining low bits raw) coded with 4-way
   interleaved rANS (32-bit states, 12-bit frequencies), one static table per context shared by all frames of the band; the context is
   the bit length of (|r_NW| + 2 |r_N| + |r_NE| + |r_NN|) / 2 (16 contexts; the rows above only, so a row's tokens decode before its
   pixels, the four lanes independent).

   Stream (little-endian): "PBD2" | u32 H, W, n, B, ncell | f32 step, gain, offset, rvar (informative) | f32 cell[ncell] |
   u64 off[nband + 1] (band payloads, from the payload start) | u32 crc[nband] (CRC-32 of each payload) | u32 CRC-32 of the header so
   far | payloads. Band payload: i32 w[13] | u16 freq[16][56] | u32 rans bytes | rANS bytes | raw extra bits, LSB first. */
typedef struct { float step, gain, offset, rvar; } pb_model;
/* q: n frames of H x W cells (< ncell). Returns a malloc'd stream and its length in *len; nullptr on failure */
uint8_t *pb_encode(const uint16_t *q, int n, int H, int W, int B, const float *cell, int ncell, const pb_model *m, size_t *len);
/* the stream's shape; 0 ok, -1 not a valid header */
int pb_info(const uint8_t *s, size_t len, int *H, int *W, int *n, int *B);
/* frames 0 .. upto-1 (upto <= 0: all), rows [r0, r1) (r1 <= r0: all) into f32 (the cells' values; upto x (r1 - r0) x W) and / or q
   (cells); either may be nullptr. Only the bands the rows reach are decoded. 0 ok, -1 corrupt (CRC, bounds) */
int pb_decode(const uint8_t *s, size_t len, int upto, int r0, int r1, float *f32, uint16_t *q);
