# recon: one binary, built by microc's mcc. No configure step.
#   make            build/recon
#   make check      build/recon test
#   make MCC=/path/to/mcc B=/some/build/dir
# On Windows (mcc.exe, which make on Windows is part of: mcc.exe make) the output directory is out, not build: a Windows
# directory cannot hold the file BUILD and a directory build. The program is out/recon.exe there.
MCC  ?= $(HOME)/.local/mcc/mcc
WIN  := $(filter %.exe,$(MCC) $(wildcard $(MCC).exe))
ifneq ($(WIN),)
override MCC := $(subst \,/,$(firstword $(WIN)))
endif
X    := $(if $(WIN),.exe)
BDEF := $(if $(WIN),out,build)
# ultra's sources recon needs, carried in src/ultra (from ultra a3fe4c9, 2026-12-10; ultra is deprecated): projection codec, container
# reader, HDF5 reader, worker count, zarr, json, http; src/third_party/volcomp.h for zarr.c
USRC := pcodec h5 upc threads zarr json http
# mcudahw beside mcc: <mcc dir>/cuda
CUDA ?= $(dir $(MCC))cuda
# microc's own C library, linked static; third-party libraries (zstd, zlib, curl) are mcc's own (<mcc dir>/linux-x64/ext)
LIBC ?= -static
B    ?= $(BDEF)
# no revision pin: recon builds with the latest microc
ifeq ($(wildcard $(CUDA)/include/mcuda_device.h),)
$(error no mcudahw at $(CUDA): MCC must be an install with the hostfs layout (mcc, cuda/, linux-x64/ext, VERSION))
endif
# the card: 1200a Blackwell, 890 Ada, 860 Ampere (as MCC's --cuda-arch)
GPU  ?= 1200a
# full fast math everywhere, host and device; the code is written to be correct under it
FPFLAGS := -ffast-math
CFLAGS := $(LIBC) -std=c23 -O3 -march=native $(FPFLAGS) -g -pthread -D_GNU_SOURCE -MMD -Isrc -Isrc/ultra \
          -DMCC_REV='"$(shell cat $(dir $(MCC))VERSION 2>/dev/null || echo unknown)"' -isystem $(CUDA)/include
CUFLAGS := $(LIBC) -O3 $(FPFLAGS) -D_GNU_SOURCE -MMD -Isrc -isystem $(CUDA)/include -include $(CUDA)/include/mcuda_device.h \
          --cuda-arch=$(GPU) --cuda-fast-math
LIBS   := -L$(CUDA)/lib64 -lcudart -lcurl -lzstd -lblosc -lz -lm -lpthread
# (the sources sorted: the link order is wildcard's, which follows the locale)
OBJ    := $(patsubst src/%.c,$(B)/%.o,$(sort $(wildcard src/*.c))) $(patsubst src/%.cu,$(B)/%.cu.o,$(sort $(wildcard src/*.cu))) $(USRC:%=$(B)/ultra_%.o)

# With microbuild on PATH, in ~/.local/bin or, on Windows, beside mcc.exe (github.com/SuperOptimizer/microbuild; or MB=path)
# and B its default, the program comes from BUILD (the same commands and bytes, cached by content); MB=, another B, or no
# microbuild: the rules below.
MB ?= $(firstword $(if $(WIN),$(wildcard $(dir $(MCC))microbuild.exe)) $(shell command -v microbuild 2>/dev/null) $(wildcard $(HOME)/.local/bin/microbuild$(X)))
ifneq ($(and $(strip $(MB)),$(filter $(BDEF),$(B))),)
$(B)/recon$(X): mb ;
mb:
	@MCC='$(MCC)' CUDA='$(CUDA)' GPU='$(GPU)' LIBC='$(LIBC)' $(MB) $(if $(findstring s,$(firstword -$(MAKEFLAGS))),-s) $(patsubst -j,,$(filter -j%,$(MAKEFLAGS))) :recon
.PHONY: mb
else
$(B)/recon$(X): $(OBJ)
	$(MCC) $(LIBC) -o $@ $(OBJ) $(LIBS)
$(B)/%.o: src/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/ultra_%.o: src/ultra/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/%.cu.o: src/%.cu | $(B)
	$(MCC) $(CUFLAGS) -c $< -o $@
$(B):
	mkdir -p $(B)
endif
check: $(B)/recon$(X)
	$(B)/recon$(X) test
clean:
	rm -rf $(B)
.PHONY: check clean
-include $(OBJ:.o=.d)
