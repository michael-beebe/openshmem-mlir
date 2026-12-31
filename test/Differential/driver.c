#include "diff.h"
#include <stdio.h>
#include <stdlib.h>
#define DUMP(NAME, T, F)                                                       \
  void dump_##NAME(const char *name, const T *a, long n) {                     \
    for (long i = 0; i < n; i++)                                               \
      printf("pe%d %s[%03ld] = " F "\n", shmem_my_pe(), name, i, a[i]);        \
    fflush(stdout); /* keep what was printed if a later step hangs */          \
  }
DUMP(short, short, "%d")
DUMP(int, int, "%d")
DUMP(long, long, "%ld")
DUMP(ulong, unsigned long, "%#lx")

static long *xa;
static long xn;
void exchange_array(long *a, long n) { xa = a; xn = n; }
void exchange(void) {
  shmem_barrier_all();
  for (long i = 0; i < xn; i++) xa[i] += 1000;
  shmem_barrier_all();
}
void shmem_long_min(long *t, long v, int pe) {
  long old = shmem_long_atomic_fetch(t, pe);
  while (v < old) {
    long seen = shmem_long_atomic_compare_swap(t, old, v, pe);
    if (seen == old) break;
    old = seen;
  }
}
void shmem_ulong_bor(unsigned long *t, unsigned long v, int pe) {
  shmem_ulong_atomic_or(t, v, pe);
}
int main(void) {
  shmem_init();
  /* One file per PE: a shared stdout can interleave within a line. */
  const char *out = getenv("DIFF_OUT");
  if (out) {
    char path[4096];
    snprintf(path, sizeof path, "%s.pe%d", out, shmem_my_pe());
    if (!freopen(path, "w", stdout)) shmem_global_exit(2);
  }
  kernel();
  shmem_barrier_all();
  shmem_finalize();
  return 0;
}
