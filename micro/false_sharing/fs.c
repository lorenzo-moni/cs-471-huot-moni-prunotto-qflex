/*
 * False-sharing micro-benchmark to validate the WormCache coherence-miss counters.
 *
 * Each thread is pinned to one vCPU and increments its own bin of a histogram (loops forever).
 *   layout 0: all bins in one 64 B line   -> false sharing
 *   layout 1: one 64 B line per bin       -> padded, no sharing
 *
 * Usage: fs <0=shared|1=padded> <cpu> <cpu> ...
 * With --double-cores, only vCPUs 0-3 are simulated by WormCache: pin the threads there.
 * Build: gcc -O2 -static -pthread -o fs fs.c
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXT 8
struct padded_bin { volatile long v; char pad[64 - sizeof(long)]; };
static volatile long hist_shared[MAXT] __attribute__((aligned(64))); /* 8 x 8 B = exactly one line */
static struct padded_bin hist_padded[MAXT] __attribute__((aligned(64))); /* one line per bin */

struct arg { int cpu, bin, padded; };

static void *worker(void *p) {
    struct arg *a = p;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(a->cpu, &s);
    
    if (pthread_setaffinity_np(pthread_self(), sizeof s, &s)) { 
        perror("affinity"); exit(1); 
    }

    volatile long *bin = a->padded ? &hist_padded[a->bin].v : &hist_shared[a->bin];
    
    /* plain load + store: no atomics, no fences */
    while(1) {
        (*bin)++;
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc - 2 > MAXT || (strcmp(argv[1], "0") && strcmp(argv[1], "1"))) {
        fprintf(stderr, "usage: %s <0=shared|1=padded> <cpu>...  (use vCPUs 0-3: 4-7 are not simulated)\n", argv[0]);
        return 1;
    }

    int padded = atoi(argv[1]), n = argc - 2;
    pthread_t t[MAXT]; struct arg a[MAXT];

    for (int i = 0; i < n; i++) {
        a[i] = (struct arg){ atoi(argv[i + 2]), i, padded };
        pthread_create(&t[i], NULL, worker, &a[i]);
    }

    /* never returns */
    for (int i = 0; i < n; i++) pthread_join(t[i], NULL); 
    return 0;
}
