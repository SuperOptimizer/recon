# recon for microbuild (github.com/SuperOptimizer/microbuild): the Makefile's commands, so the same bytes; the Makefile
# shims to it when microbuild is installed.   microbuild  (build/recon)   microbuild test :check
# on Windows (the install has an mcc.exe) the output goes to out/: a Windows directory cannot hold both BUILD and build
MCC = env("MCC", env("HOME") + "/.local/mcc/" + ("mcc.exe" if exists(env("HOME") + "/.local/mcc/mcc.exe") else "mcc"))
WIN = exists(dir(MCC) + "mcc.exe")
workspace(out = "out" if WIN else "build")
CUDA = env("CUDA", dir(MCC) + "cuda")
LIBC = words(env("LIBC", "-static"))
FP = ["-ffast-math"]
MCC_REV = readfile(dir(MCC) + "VERSION", "unknown")
CFLAGS = LIBC + ["-std=c23", "-O3", "-march=native"] + FP + ["-g", "-pthread", "-D_GNU_SOURCE", "-MMD", "-Isrc", "-Isrc/ultra",
         "-DMCC_REV=\"" + MCC_REV + "\"", "-isystem", CUDA + "/include"]
CUFLAGS = LIBC + ["-O3"] + FP + ["-D_GNU_SOURCE", "-MMD", "-Isrc", "-isystem", CUDA + "/include", "-include", CUDA + "/include/mcuda_device.h",
          "--cuda-arch=" + env("GPU", "1200a"), "--cuda-fast-math"]
LIBS = ["-L" + CUDA + "/lib64", "-lcudart", "-lcurl", "-lzstd", "-lblosc", "-lz", "-lm", "-lpthread"]
CC1 = ["$cc", "$copts", "-c", "$src", "-o", "$out"]

objects(name = "c", cc = MCC, srcs = glob(["src/*.c"]), copts = CFLAGS, flat = True, compile = CC1)
objects(name = "cu", cc = MCC, srcs = glob(["src/*.cu"]), copts = CUFLAGS, flat = True, obj_name = "%s.cu.o", compile = CC1)
objects(name = "ultra", cc = MCC, srcs = ["src/ultra/pcodec.c", "src/ultra/h5.c", "src/ultra/upc.c", "src/ultra/threads.c", "src/ultra/zarr.c",
        "src/ultra/json.c", "src/ultra/http.c"], copts = CFLAGS, flat = True, obj_name = "ultra_%s.o", compile = CC1)
c_binary(name = "recon", cc = MCC, objs = [":c", ":cu", ":ultra"], copts = LIBC, linkopts = LIBS)
filegroup(name = "default", srcs = [":recon"])
test(name = "check", cmd = [":recon", "test"])
