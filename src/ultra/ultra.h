#pragma once
/* What the sources in src/ultra (from ultra a3fe4c9) need of ultra's ultra.h: linkage, worker threads, the test and command registries.
   ultra is deprecated; recon carries these sources itself. */
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#ifdef __cplusplus
#define ULTRA_C extern "C"
#else
#define ULTRA_C
#endif
struct json;

#define ULTRA_SKIP 77
ULTRA_C int ultra_threads(void);   /* worker threads: affinity mask and cgroup CPU quota, not the host's CPU count (threads.c) */
/* pthread_create, or a message naming what (the caller) and abort (threads.c) */
ULTRA_C void ultra_spawn(pthread_t *t, void *(*fn)(void *), void *arg, const char *what);
enum { ULTRA_LOADERS_MAX = 16 };
ULTRA_C int ultra_loaders(int cfg_loaders, const char *who);
typedef struct { const char *name; int (*fn)(void); } ultra_test;
typedef struct { const char *name; int (*fn)(int, char **); const char *help; } ultra_cmd;
#define ULTRA_TEST(n) \
    __attribute__((used, section("ultra_tests"))) static const ultra_test ultra_test_##n = {#n, test_##n}
#define ULTRA_CMD(n, f, h) \
    __attribute__((used, section("ultra_cmds"))) static const ultra_cmd ultra_cmd_##n = {#n, f, h}
