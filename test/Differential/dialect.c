// DIFF: ANY | --openshmem-message-aggregation='min-size=1 enable-get=true'
// DIFF: ANY | --openshmem-remote-update-combining
// DIFF: ANY | --openshmem-sync-minimization
// DIFF: ANY | --openshmem-inline-comm-helpers
/* The dialect-level passes and the lowering itself. The arrays are read back
 * whole, so bytes written into a gap between two messages show up. */
#include "diff.h"
enum { N = 32 };
static long a[N], b[N], c[N];
static unsigned long flags[4];
static unsigned int uin[2], umax[2], umin[2];
static int in[2], imax[2], out[4];

static void spin(int depth, long *p) { if (depth > 0) { p[depth]++; spin(depth - 1, p); } }
static void one(long *dst, const long *src, int pe) { shmem_long_get(dst, src, 1, pe); }

void kernel(void) {
  int me = shmem_my_pe(), np = shmem_n_pes(), pe = (me + 1) % np;
  for (int i = 0; i < N; i++) { a[i] = 100 * (me + 1) + i; b[i] = c[i] = -7; }
  shmem_barrier_all();
  shmem_putmem(&b[0], &a[0], 16, pe);     /* [0,2) + [2,4): contiguous */
  shmem_putmem(&b[2], &a[2], 16, pe);
  shmem_putmem(&b[8], &a[8], 16, pe);     /* [8,10) + [12,14): a gap */
  shmem_putmem(&b[12], &a[12], 16, pe);
  shmem_getmem(&c[0], &a[0], 8, pe);
  shmem_getmem(&c[1], &a[1], 8, pe);
  shmem_getmem(&c[5], &a[5], 8, pe);
  shmem_barrier_all();
  one(&c[20], &a[3], pe);
  spin(5, &c[24]);
  dump_long("b", b, N);
  dump_long("c", c, N);

  shmem_ulong_atomic_or(&flags[0], 1, pe);
  shmem_ulong_atomic_or(&flags[1], 4, pe);
  shmem_ulong_atomic_or(&flags[0], 2, pe);
  shmem_ulong_atomic_set(&flags[2], 1, pe);
  shmem_fence();
  shmem_ulong_atomic_set(&flags[2], 5, pe);
  shmem_fence();
  shmem_ulong_atomic_set(&flags[2], 1, pe);
  shmem_quiet();
  shmem_quiet();
  shmem_barrier_all();
  shmem_barrier_all();
  dump_ulong("flags", flags, 4);

  /* 1 and UINT_MAX: as int the maximum is 1. */
  uin[0] = me ? 4294967295u : 1u; uin[1] = 7u;
  in[0] = me ? -1 : 1; in[1] = -me;
  shmem_barrier_all();
  shmem_uint_max_reduce(SHMEM_TEAM_WORLD, umax, uin, 2);
  shmem_uint_min_reduce(SHMEM_TEAM_WORLD, umin, uin, 2);
  shmem_int_max_reduce(SHMEM_TEAM_WORLD, imax, in, 2);
  shmem_barrier_all();
  dump_int("umax", (int *)umax, 2);
  dump_int("umin", (int *)umin, 2);
  dump_int("imax", imax, 2);
  shmem_uint_or_reduce(SHMEM_TEAM_WORLD, umax, uin, 2);
  dump_int("uor", (int *)umax, 2);

  out[0] = shmem_ctx_int_g(SHMEM_CTX_DEFAULT, &in[0], pe);
  out[1] = shmem_int_g(&in[1], pe);
  dump_int("g", out, 4);
}
