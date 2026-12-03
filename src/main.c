#include "recon.h"
#include <stdio.h>
#include <string.h>

extern const recon_cmd __start_recon_cmds[], __stop_recon_cmds[];

int main(int argc, char **argv)
{
    fp_flush_denormals();   /* before any thread exists: every thread inherits it */
    /* out of memory: the kernel must kill this process first, never the session it was started from */
    FILE *oom = fopen("/proc/self/oom_score_adj", "w");
    if (oom) fputs("1000", oom), fclose(oom);
    if (argc < 2) goto usage;
    for (const recon_cmd *c = __start_recon_cmds; c < __stop_recon_cmds; c++)
        if (!strcmp(c->name, argv[1])) return c->fn(argc - 1, argv + 1);
    fprintf(stderr, "recon: unknown subcommand '%s'\n", argv[1]);
usage:
    fprintf(stderr, "usage: recon <subcommand> [--key value ...]\n");
    for (const recon_cmd *c = __start_recon_cmds; c < __stop_recon_cmds; c++) fprintf(stderr, "  %-10s %s\n", c->name, c->help);
    return 2;
}
