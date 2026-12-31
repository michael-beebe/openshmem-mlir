// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk
/* Fixed-size block transfers: contiguous and gathered sources, `<` and `<=`,
 * empty loops. */
#include "diff.h"
enum { B = 4, N = 40 };
static long from[N], to[N], got[N], scattered[N * 2];

static void put_lt(int lo, int hi, int pe) { for (int i = lo; i < hi; i++) shmem_long_put(&to[B * i], &from[B * i], B, pe); }
static void put_le(int lo, int hi, int pe) { for (int i = lo; i <= hi; i++) shmem_long_put(&to[B * i], &from[B * i], B, pe); }
static void get_lt(int lo, int hi, int pe) { for (int i = lo; i < hi; i++) shmem_long_get(&got[B * i], &from[B * i], B, pe); }
static void gather_lt(int lo, int hi, int pe) { for (int i = lo; i < hi; i++) shmem_long_put(&to[B * i], &scattered[7 * i + 1], B, pe); }
static void gather_le(int lo, int hi, int pe) { for (int i = lo; i <= hi; i++) shmem_long_put(&to[B * i], &scattered[7 * i + 1], B, pe); }
/* Each block is read before the get that fills it. */
static long read_ahead(int n, int pe) {
  long s = 0;
  for (int i = 0; i < n; i++) { s = 3 * s + got[B * i + B]; shmem_long_get(&got[B * i], &from[B * i], B, pe); }
  return s;
}
static void fill(void) {
  int me = shmem_my_pe();
  for (int i = 0; i < N; i++) { from[i] = 100 * me + i; to[i] = got[i] = -7; }
  for (int i = 0; i < 2 * N; i++) scattered[i] = 5000 * (me + 1) + i;
  shmem_barrier_all();
}
#define RUN(CALL, A) fill(); CALL; shmem_barrier_all(); dump_long(#CALL, A, N)
void kernel(void) {
  int pe = (shmem_my_pe() + 1) % shmem_n_pes();
  RUN(put_lt(1, 6, pe), to);    RUN(put_lt(3, 3, pe), to);    RUN(put_lt(5, 2, pe), to);
  RUN(put_le(1, 6, pe), to);    RUN(put_le(3, 3, pe), to);    RUN(put_le(3, 2, pe), to);  RUN(put_le(5, 1, pe), to);
  RUN(get_lt(1, 6, pe), got);   RUN(get_lt(4, 4, pe), got);   RUN(get_lt(5, 2, pe), got);
  RUN(gather_lt(1, 6, pe), to); RUN(gather_lt(4, 4, pe), to); RUN(gather_lt(5, 2, pe), to);
  RUN(gather_le(1, 6, pe), to); RUN(gather_le(4, 3, pe), to); RUN(gather_le(5, 1, pe), to);
  static long s;
  fill(); s = read_ahead(8, pe); dump_long("ahead", &s, 1); dump_long("ahead-got", got, N);
}
