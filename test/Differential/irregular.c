// DIFF: shmem_ie_mirror | --openshmem-inspector-executor
// DIFF: shmem_ie_mirror | --openshmem-inspector-executor=max-mirror-bytes=64
// DIFF: shmem_ie_cache | --openshmem-inspector-executor='pack=true assume-noalias=true'
// DIFF: shmemx_ie_exchange | --openshmem-inspector-executor='bucket=true collective=true assume-noalias=true'
/* Irregular gathers from a global table, a heap table, and bases that differ
 * between PEs; empty loops; a block length larger than the table. */
#include "diff.h"
enum { N = 32, L = 8 };
static long table[L], idx[N], out[N];

static void global_table(long n, long len) {
  for (long i = 0; i < n; i++) {
    long g = idx[i], pe = g / len, loc = g % len, v;
    shmem_long_get(&v, &table[loc], 1, (int)pe);
    out[i] = v;
  }
}
static long any_table(const long *remote, long n, long len) {
  long total = 0;
  for (long i = 0; i < n; i++) {
    long g = idx[i], pe = g / len, loc = g % len, v;
    shmem_long_get(&v, &remote[loc], 1, (int)pe);
    out[i] = v;
    total += v;
  }
  return total;
}
static void fill(long len, long used) {
  int me = shmem_my_pe(), np = shmem_n_pes();
  for (int i = 0; i < N; i++) {
    long k = (7L * i + me) % (np * used);
    idx[i] = (k / used) * len + k % used;
    out[i] = -7;
  }
  for (int i = 0; i < L; i++) table[i] = 1000 * (me + 1) + i;
  shmem_barrier_all();
}
void kernel(void) {
  int me = shmem_my_pe();
  static long total;
  long *heap = shmem_malloc(2 * N * sizeof(long));
  for (int i = 0; i < 2 * N; i++) heap[i] = 7000 * (me + 1) + i;
  fill(L, L);    global_table(N, L);    dump_long("global", out, N);
  fill(L, L);    global_table(0, L);    dump_long("empty", out, N);
  fill(L, L);    global_table(-3, L);   dump_long("negative", out, N);
  fill(100, L);  global_table(N, 100);  dump_long("longblock", out, N);
  fill(L, L);    total = any_table(heap, N, L);          dump_long("heap", out, N);  dump_long("t", &total, 1);
  fill(L, L);    total = any_table(heap + me, N, L);     dump_long("skewed", out, N); dump_long("t", &total, 1);
  fill(L, L);    total = any_table(table, N, L);         dump_long("g", out, N);
  fill(L, L);    total = any_table(heap, 0, L);          dump_long("none", out, N);
}
