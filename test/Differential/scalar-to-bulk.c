// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk
// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk=assume-noalias=true
// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk=nonblocking-gather=true
// DIFF: shmem_agg_buf | --openshmem-scalar-to-bulk=prove-independence=true
/* Bounds, strides, empty loops, and a put whose source scalar is reused. */
#include "diff.h"
enum { N = 24 };
static short src[N], dst[N], out[N], rev[N];
static int isrc[N], iout[N];
static unsigned long usum;

static void fill(void) {
  int me = shmem_my_pe();
  for (int i = 0; i < N; i++) {
    src[i] = (short)(100 * me + i);
    dst[i] = out[i] = rev[i] = -7;
    isrc[i] = 100000 * (me + 1) + i;
    iout[i] = -7;
  }
  shmem_barrier_all();
}
static void gets(int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) { short v; shmem_short_get(&v, &src[i], 1, pe); out[i] = v; }
  for (int i = lo; i <= hi; i++) { int v; shmem_int_get(&v, &isrc[i + 1], 1, pe); iout[i] = v; }
}
static void reversed(int lo, int hi, int base, int pe) {
  for (int i = lo; i < hi; i++) { short v; shmem_short_get(&v, &src[base - i], 1, pe); rev[i] = v; }
}
static void puts_reuse(int lo, int hi, int pe) {
  for (int i = lo; i < hi; i++) {
    short s = (short)(3 * i);
    shmem_short_put(&dst[i + 1], &s, 1, pe);
    out[i] = s;       /* the scalar is read after the put */
    s = (short)(s + 1);
    usum += (unsigned long)s;
  }
}
static void strided(int lo, int hi, int pe) {
  for (int i = lo; i < hi; i += 2) { short v; shmem_short_get(&v, &src[i], 1, pe); rev[i] = v; }
}
static void block_cyclic(int lo, int hi, int len, int np) {
  for (int i = lo; i < hi; i++) {
    int pe = i / len, loc = i % len;
    short v;
    shmem_short_get(&v, &src[loc], 1, pe);
    if (i < N) out[i] = v;
  }
}
void kernel(void) {
  int np = shmem_n_pes(), pe = (shmem_my_pe() + 1) % np;
  fill(); gets(2, 9, pe);       dump_short("out", out, N); dump_int("iout", iout, N);
  fill(); gets(5, 5, pe);       dump_short("out", out, N); dump_int("iout", iout, N);
  fill(); gets(9, 2, pe);       dump_short("out", out, N); dump_int("iout", iout, N);
  fill(); reversed(1, 8, 20, pe); dump_short("rev", rev, N);
  fill(); reversed(3, 3, 20, pe); dump_short("rev", rev, N);
  fill(); puts_reuse(2, 10, pe); shmem_barrier_all(); dump_short("dst", dst, N); dump_short("out", out, N);
  fill(); puts_reuse(4, 4, pe);  shmem_barrier_all(); dump_short("dst", dst, N);
  fill(); strided(1, 12, pe);   dump_short("rev", rev, N);
  fill(); block_cyclic(0, 5 * np, 5, np); dump_short("out", out, N);
  dump_ulong("usum", &usum, 1);
}
