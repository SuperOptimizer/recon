#pragma once
#include "acq.h"
#include "upc.h"
/* DLS I12 grid scans (NXtomo): each scan a full static turn, a master NNNNNN.nxs (motors, image keys, angles) and pco1-NNNNNN.hdf (darks,
   flats and projections of one series, plain 16-bit frames). Several lateral positions of one height make the parts of an acquisition, as
   HA and TA do for BM18; a directory holds one height (tools/dls/fetch.py: the masters, scan.json, and the detector files, whole or with
   the rows wanted at their places, their frames' offsets in pco1-NNNNNN.idx).
   The frames are handed out mirrored left to right, so that the outermost position is the leftmost part and the rotation axis lies near the
   right edge of the last one, as in BM18's half acquisition. On the stitched detector U = W - 1 - u that is the same object turned by half a
   turn (cos (a + pi) = - cos a), which the angles take up: nothing is mirrored in the volume. */
int nx_has(const char *dir);                 /* 1: a directory of NXtomo masters */
int nx_open(const char *dir, acq *A);        /* 0 ok */
/* a block of frames is "FILE.hdf@FIRST+COUNT" (acq_file gives it): 1 if path is one */
int nx_is(const char *path);
/* as upc_read, or with cells != 0 as upc_read_q: rows the beam does not reach repeat the nearest lit row; pixels that saturate in the flats
   (dust and scratches on the scintillator) are bridged along the row between their good neighbours, in every kind of frame alike */
int nx_read(const char *path, upc_frames *F, int upto, int r0, int r1, int cells);
