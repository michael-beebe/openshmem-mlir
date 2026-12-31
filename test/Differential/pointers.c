// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk=assume-noalias=true
// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk='assume-noalias=true prove-independence=true nonblocking-gather=true'
/* The loop shapes of scalar-to-bulk.c and blocks.c through pointer parameters
 * that really do address different arrays, plus synchronization hidden in a
 * function the compiler sees only a declaration of. */
#include "diff.h"
enum { B = 4, N = 40 };

static void get_lt(long *out, long *in, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
static void get_reversed_lt(long *out, long *in, int lo, int hi, int base, int pe) {
  for (int i = lo; i < hi; i++) { long v; shmem_long_get(&v, &in[base - i], 1, pe); out[i] = v; }
}
static void get_reversed_le(long *out, long *in, int lo, int hi, int base, int pe) {
  for (int i = lo; i <= hi; i++) { long v; shmem_long_get(&v, &in[base - i], 1, pe); out[i] = v; }
}
static void get_strided(long *out, long *in, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i += 2) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
static void put_strided(long *to, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i += 2) { long v = 50 + i; shmem_long_put(&to[i], &v, 1, pe); }
}
static void get_block_lt(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) shmem_long_get(&to[B * i], &from[B * i], B, pe);
}
static void put_reuse(long *out, long *to, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) { long s = 3 * i; shmem_long_put(&to[i], &s, 1, pe); out[i] = s; }
}
static void put_block_lt(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) shmem_long_put(&to[B * i], &from[B * i], B, pe);
}
static void put_block_le(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) shmem_long_put(&to[B * i], &from[B * i], B, pe);
}
static void put_gather_le(long *to, long *from, int lo, int hi, int pe) {
  for (int i = lo; i <= hi; i++) shmem_long_put(&to[B * i], &from[5 * i + 1], B, pe);
}
static void get_exchange(long *out, long *in, int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; exchange(); }
}

static long in[N], out[N];
static void fill(void) {
  for (int i = 0; i < N; i++) { in[i] = 100 * (shmem_my_pe() + 1) + i; out[i] = -7; }
  shmem_barrier_all();
}
#define RUN(NAME, CALL) fill(); CALL; shmem_barrier_all(); dump_long(NAME "-out", out, N); dump_long(NAME "-in", in, N)
void kernel(void) {
  int pe = (shmem_my_pe() + 1) % shmem_n_pes();
  RUN("get", get_lt(out, in, 1, 9, pe));
  RUN("get-empty", get_lt(out, in, 9, 1, pe));
  RUN("reversed", get_reversed_lt(out, in, 2, 9, 20, pe));
  RUN("reversed-le", get_reversed_le(out, in, 0, N - 1, N - 1, pe));
  RUN("strided", get_strided(out, in, 1, 12, pe));
  RUN("put-strided", put_strided(out, 1, 14, pe));
  RUN("get-block", get_block_lt(out, in, 1, 6, pe));
  RUN("put-reuse", put_reuse(out, in, 2, 9, pe));
  RUN("block-lt", put_block_lt(out, in, 1, 6, pe));
  RUN("block-le", put_block_le(out, in, 1, 6, pe));
  RUN("gather", put_gather_le(out, in, 1, 6, pe));
  exchange_array(in, N);
  RUN("exchange", get_exchange(out, in, 0, 5, pe));
  RUN("block-empty-le", put_block_le(out, in, 3, 2, pe));
  RUN("gather-empty", put_gather_le(out, in, 4, 3, pe));
  RUN("block-empty-lt", put_block_lt(out, in, 5, 2, pe));
  RUN("get-block-empty", get_block_lt(out, in, 5, 2, pe));
}
