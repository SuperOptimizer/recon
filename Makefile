# recon: one binary, built by microc's mcc. No configure step.
#   make            build/recon
#   make check      build/recon test
#   make MCC=/path/to/mcc B=/some/build/dir
MCC  ?= $(HOME)/.local/mcc/mcc
# ultra's sources recon needs, carried in src/ultra (from ultra a3fe4c9, 2026-12-10; ultra is deprecated): projection codec, container
# reader, HDF5 reader, worker count, zarr, json, http; src/third_party/volcomp.h for zarr.c
USRC := pcodec h5 upc threads zarr json http
# mcudahw beside mcc: <mcc dir>/cuda
CUDA ?= $(dir $(MCC))cuda
# microc's own C library, linked static; third-party libraries (zstd, zlib, curl) are mcc's own (<mcc dir>/linux-x64/ext)
LIBC ?= -static
B    ?= build
# no revision pin: recon builds with the latest microc
ifeq ($(wildcard $(CUDA)/include/mcuda_device.h),)
$(error no mcudahw at $(CUDA): MCC must be an install with the hostfs layout (mcc, cuda/, linux-x64/ext, VERSION))
endif
# full fast math everywhere, host and device; the code is written to be correct under it
FPFLAGS := -ffast-math
CFLAGS := $(LIBC) -std=c23 -O3 -march=native $(FPFLAGS) -g -pthread -D_GNU_SOURCE -MMD -Isrc -Isrc/ultra \
          -DMCC_REV='"$(shell cat $(dir $(MCC))VERSION 2>/dev/null || echo unknown)"' -isystem $(CUDA)/include
CUFLAGS := $(LIBC) -O3 $(FPFLAGS) -D_GNU_SOURCE -MMD -Isrc -isystem $(CUDA)/include -include $(CUDA)/include/mcuda_device.h \
          --cuda-arch=1200a --cuda-fast-math
LIBS   := -L$(CUDA)/lib64 -lcudart -lcurl -lzstd -lblosc -lz -lm -lpthread
OBJ    := $(patsubst src/%.c,$(B)/%.o,$(wildcard src/*.c)) $(patsubst src/%.cu,$(B)/%.cu.o,$(wildcard src/*.cu)) $(USRC:%=$(B)/ultra_%.o)

$(B)/recon: $(OBJ)
	$(MCC) $(LIBC) -o $@ $(OBJ) $(LIBS)
$(B)/%.o: src/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/ultra_%.o: src/ultra/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/%.cu.o: src/%.cu | $(B)
	$(MCC) $(CUFLAGS) -c $< -o $@
$(B):
	mkdir -p $(B)
check: $(B)/recon
	$(B)/recon test
clean:
	rm -rf $(B)
.PHONY: check clean
-include $(OBJ:.o=.d)
