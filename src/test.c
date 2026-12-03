#include "recon.h"
#include <stdio.h>
#include <string.h>

extern const recon_test __start_recon_tests[], __stop_recon_tests[];
/* the tests of the ultra sources recon links (pcodec, ...): same entry layout (ultra.h ultra_test) */
extern const recon_test __start_ultra_tests[] __attribute__((weak)), __stop_ultra_tests[] __attribute__((weak));

static int run_tests(int argc, char **argv)
{
    if (argc > 2) {
        fprintf(stderr, "usage: recon test [name]\n");
        return 2;
    }
    const char *name = argc == 2 ? argv[1] : nullptr;
    int ran = 0, failed = 0, skipped = 0;
    const recon_test *sec[2][2] = {{__start_ultra_tests, __stop_ultra_tests}, {__start_recon_tests, __stop_recon_tests}};
    for (int k = 0; k < 2; k++)
    for (const recon_test *t = sec[k][0]; t && t < sec[k][1]; t++) {
        if (name && strcmp(t->name, name)) continue;
        const double t0 = now_s();
        const int bad = t->fn();
        printf("%s %s (%.2f s)\n", bad == RECON_SKIP ? "SKIP" : bad ? "FAIL" : "PASS", t->name, now_s() - t0);
        fflush(stdout);
        ran++;
        skipped += bad == RECON_SKIP;
        failed += bad != 0 && bad != RECON_SKIP;
    }
    if (!ran) {
        fprintf(stderr, "recon test: no such test\n");
        return 2;
    }
    printf("%d run, %d failed, %d skipped\n", ran, failed, skipped);
    return failed != 0;
}
RECON_CMD(test, run_tests, "run all tests or one: test [name]");
