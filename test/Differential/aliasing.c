// DIFF: !shmem_agg_buf | --openshmem-scalar-to-bulk
// DIFF: !shmem_agg_buf | --openshmem-scalar-to-bulk=prove-independence=true
// DIFF: !shmem_ie | --openshmem-inspector-executor
// DIFF: !shmem_ie | --openshmem-inspector-executor=pack=true
// DIFF: !shmemx_ie | --openshmem-inspector-executor='bucket=true collective=true'
/* The same array passed as two parameters: each iteration reads what the one
 * before it wrote, or changes it through a helper or a call to another file. */
#include "diff.h"
enum { N = 16 };
static long a[N + 1], idx[N];
static long next_value(long *p) { return ++*p; }

static void chain(long *out, long *remote, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &remote[i], 1, pe); out[i + 1] = v + 1; }
}
static void indirect(long *out, long *remote, const long *index, long n, long len, long me) {
  for (long i = 0; i < n; i++) {
    long g = index[i], pe = g / len, loc = g % len, v;
    shmem_long_get(&v, &remote[loc], 1, (int)((pe + me) % shmem_n_pes()));
    out[loc + 1] = v + 1;
  }
}
static void with_exchange(long *out, long *remote, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &remote[i], 1, pe); out[i] = v; exchange(); }
}
static void with_helper(long *out, long *remote, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &remote[3], 1, pe); out[i] = v; next_value(&remote[3]); }
}
static void fill(void) {
  for (int i = 0; i < N; i++) { a[i] = 10 * i; idx[i] = i; }
  a[N] = -7;
  shmem_barrier_all();
}
void kernel(void) {
  int me = shmem_my_pe();
  static long out[N];
  fill(); chain(a, a, N, me);                 dump_long("chain", a, N + 1);
  fill(); indirect(a, a, idx, N, N, me);      dump_long("indirect", a, N + 1);
  exchange_array(a, N);
  fill(); with_exchange(out, a, 6, (me + 1) % shmem_n_pes()); dump_long("exch", out, N);
  fill(); with_helper(out, a, 6, me);         dump_long("helper", out, N);
}
