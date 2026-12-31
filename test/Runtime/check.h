/* Shared by the multi-PE runtime tests: count mismatches on every PE and exit
 * nonzero if any PE saw one. */
#ifndef RUNTIME_CHECK_H
#define RUNTIME_CHECK_H
#include <shmem.h>
#include <stdio.h>
static int check_bad;
#define CHECK_EQ(what, idx, got, want)                                         \
  do {                                                                         \
    long g_ = (long)(got), w_ = (long)(want);                                  \
    if (g_ != w_) {                                                            \
      check_bad = 1;                                                           \
      fprintf(stderr, "PE %d: %s[%ld] = %ld, want %ld\n", shmem_my_pe(), what, \
              (long)(idx), g_, w_);                                            \
    }                                                                          \
  } while (0)
static int check_finish(void) {
  static int in, out;
  in = check_bad;
  shmem_barrier_all();
  shmem_int_max_reduce(SHMEM_TEAM_WORLD, &out, &in, 1);
  int r = out;
  shmem_finalize();
  return r;
}
#endif
