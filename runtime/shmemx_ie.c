/* shmemx_ie.c — runtime support for the compiler's destination-bucketed
 * inspector-executor gather (--openshmem-inspector-executor=bucket=true).
 *
 * The pass rewrites an irregular gather loop  v_i = remote[f(i)] on PE g(i)  into
 *   h = shmemx_ie_begin(n)
 *   for i: shmemx_ie_add(h, i-lo, <byte offset of the element in the table>, pe)   (inspector)
 *   shmemx_ie_exchange(h, <local base of the table>, <element size>)            (collective)
 *   r = shmemx_ie_result(h)
 *   for i: v_i = r[i-lo] ...                                                     (executor)
 *   shmemx_ie_end(h)
 *
 * The exchange is the classic bulk-synchronous request/reply aggregation of the
 * CHAOS/PARTI runtimes and of BALE's exstack: requests are bucketed by owner PE,
 * each PE sends ONE bulk put of offsets per destination, owners serve the
 * requests from local memory and send ONE bulk put of replies back. Message count
 * per PE drops from n (one get per request) to about 2(P-1) puts plus two small
 * collectives, and no element is fetched that was not requested.
 *
 * It is COLLECTIVE: every PE must call shmemx_ie_exchange the same number of
 * times (the pass applies it only under the programmer's collective=true
 * assertion). The table must not be written during the loop (the pass checks).
 *
 * Offsets are relative to each PE's own `base`, so serving a request from the
 * owner's `base` is right only when every PE passed the SAME symmetric address.
 * collective=true does not promise that (`table + shmem_my_pe()` is legal), so
 * the exchange checks it with one small reduction. When the bases do not
 * correspond, or a buffer cannot be sized or allocated on any PE, ALL PEs take
 * the direct path together: one get per request, addressed by the requester,
 * exactly as the original loop did.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr */
#endif
#include <dlfcn.h>
#include <shmem.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <sys/time.h>
static double ie_now(void){struct timeval t;gettimeofday(&t,0);return t.tv_sec+t.tv_usec*1e-6;}

typedef struct {
  int64_t n;
  int64_t *off;   /* byte offset of request k in the owner's table */
  int32_t *pe;    /* owner PE of request k */
  char *res;      /* n * esz results, request order */
} ie_handle;

/* Unrecoverable local failure: end the job on every PE, so that no peer is left
 * waiting in a collective this PE will never reach. */
static void ie_die(const char *what) {
  fprintf(stderr, "shmemx_ie: PE %d: %s\n", shmem_my_pe(), what);
  shmem_global_exit(1);
  abort();
}

/* *out = a * b; returns 0 if the product does not fit in size_t. */
static int ie_mul(size_t a, size_t b, size_t *out) {
  return !__builtin_mul_overflow(a, b, out);
}

static void *ie_alloc(int64_t n, size_t esz) {
  size_t bytes;
  if (!ie_mul((size_t)(n > 0 ? n : 1), esz, &bytes)) ie_die("request count overflows size_t");
  void *p = malloc(bytes);
  if (!p) ie_die("out of memory for the request buffers");
  return p;
}

void *shmemx_ie_begin(int64_t n) {
  ie_handle *h = (ie_handle *)calloc(1, sizeof(ie_handle));
  if (!h) ie_die("out of memory for the request handle");
  h->n = n > 0 ? n : 0;
  h->off = (int64_t *)ie_alloc(h->n, sizeof(int64_t));
  h->pe = (int32_t *)ie_alloc(h->n, sizeof(int32_t));
  h->res = NULL;
  return h;
}

void shmemx_ie_add(void *hv, int64_t k, int64_t off, int32_t pe) {
  ie_handle *h = (ie_handle *)hv;
  h->off[k] = off;
  h->pe[k] = pe;
}

void *shmemx_ie_result(void *hv) { return ((ie_handle *)hv)->res; }

void shmemx_ie_end(void *hv) {
  ie_handle *h = (ie_handle *)hv;
  free(h->off); free(h->pe); free(h->res); free(h);
}

/* Where `p` lives, in terms every PE can compare: an offset from a symmetric heap
 * allocation, or from the load address of this executable (symmetric globals).
 * The two are kept apart because their distance can differ between PEs (ASLR).
 * Returns 0 if `p` belongs to some other loaded image and cannot be compared. */
static int ie_locate(const void *p, const void *heap_anchor, long *kind, long *off) {
  static char image_anchor;
  Dl_info here, info;
  if (dladdr(p, &info) && info.dli_fbase) {
    *kind = 1;
    *off = (long)((const char *)p - (const char *)info.dli_fbase);
    return dladdr(&image_anchor, &here) && here.dli_fbase == info.dli_fbase;
  }
  *kind = 0;
  *off = (long)((const char *)p - (const char *)heap_anchor);
  return 1;
}

/* Collective max over all PEs of v[0..n), n <= IE_VOTE, in place. */
#define IE_VOTE 5
static long ie_psync[SHMEM_REDUCE_SYNC_SIZE];
static void ie_max_all(long *v, int n) {
  enum { W = IE_VOTE / 2 + 1 };
  static long pwrk[W > SHMEM_REDUCE_MIN_WRKDATA_SIZE ? W : SHMEM_REDUCE_MIN_WRKDATA_SIZE];
  static long in[IE_VOTE], out[IE_VOTE];
  for (int i = 0; i < n; i++) in[i] = v[i];
  shmem_barrier_all();
  shmem_long_max_to_all(out, in, n, 0, 0, shmem_n_pes(), pwrk, ie_psync);
  shmem_barrier_all();
  for (int i = 0; i < n; i++) v[i] = out[i];
}

/* The per-element fallback: each requester addresses the owner's memory itself. */
static void ie_direct(ie_handle *h, const char *base, size_t esz) {
  for (int64_t k = 0; k < h->n; k++)
    shmem_getmem_nbi(&h->res[(size_t)k * esz], base + h->off[k], esz, h->pe[k]);
  shmem_quiet();
  shmem_barrier_all();
}

void shmemx_ie_exchange(void *hv, const void *base, int64_t esz) {
  ie_handle *h = (ie_handle *)hv;
  const int np = shmem_n_pes(), me = shmem_my_pe();
  const int64_t n = h->n;
  static long psync_a2a[SHMEM_ALLTOALL_SYNC_SIZE];
  static int init = 0;
  if (!init) {
    for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++) ie_psync[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_ALLTOALL_SYNC_SIZE; i++) psync_a2a[i] = SHMEM_SYNC_VALUE;
    init = 1;
  }
  h->res = (char *)ie_alloc(n, (size_t)esz);

  double t0 = ie_now();
  /* 1. bucket: per-destination counts and each request's slot in its bucket */
  int64_t *cnt = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)np);   /* symmetric */
  int64_t *rcnt = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)np);  /* symmetric */
  int64_t *slot = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n ? n : 1));
  int64_t *sreq = NULL, *rreq = NULL;
  char *rrep = NULL, *srep = NULL;

  /* Agree that the bucketed exchange is usable: every PE has its buffers, and the
   * bases correspond (max(x) == -max(-x) means x is the same on every PE). */
  long kind = 0, off = 0;
  int ok = cnt && rcnt && slot && ie_locate(base, cnt, &kind, &off);
  long v[IE_VOTE] = {!ok, kind, -kind, off, -off};
  ie_max_all(v, 5);
  if (v[0] || v[1] != -v[2] || v[3] != -v[4]) {
    if (getenv("SHMEMX_IE_PROFILE") && me == 0) fprintf(stderr, "ie-prof direct path: %s\n", v[0] ? "allocation failed" : "bases do not correspond");
    ie_direct(h, (const char *)base, (size_t)esz);
    goto done;
  }

  for (int p = 0; p < np; p++) cnt[p] = 0;
  for (int64_t k = 0; k < n; k++) slot[k] = cnt[h->pe[k]]++;

  double t1 = ie_now();
  /* 2. per-pair maximum bucket size M (fixed-stride receive slots), and
   *    every PE learns how many requests it will receive from each sender */
  long gmax = 0;
  for (int p = 0; p < np; p++) if (cnt[p] > gmax) gmax = cnt[p];
  ie_max_all(&gmax, 1);
  const int64_t M = gmax > 0 ? gmax : 1;
  shmem_alltoall64(rcnt, cnt, 1, 0, 0, np, psync_a2a);
  shmem_barrier_all();

  double t2 = ie_now();
  /* 3. bucketed requests: one bulk put of offsets per destination. M is global, so
   *    one skewed sender sizes every PE's buffers: the sizes are the same on all
   *    PEs, but an allocation can still fail on only some of them. */
  size_t slots, reqBytes, repBytes;
  ok = ie_mul((size_t)np, (size_t)M, &slots) && ie_mul(slots, sizeof(int64_t), &reqBytes) &&
       ie_mul(slots, (size_t)esz, &repBytes) && slots <= INT64_MAX && repBytes <= INT64_MAX;
  if (ok) {   /* same decision on every PE, as shmem_malloc is collective */
    sreq = (int64_t *)shmem_malloc(reqBytes);   /* registered source */
    rreq = (int64_t *)shmem_malloc(reqBytes);   /* symmetric */
    rrep = (char *)shmem_malloc(repBytes);      /* symmetric */
    srep = (char *)shmem_malloc(repBytes);      /* registered source */
    ok = sreq && rreq && rrep && srep;
  }
  long fail = !ok;
  ie_max_all(&fail, 1);
  if (fail) {
    if (getenv("SHMEMX_IE_PROFILE") && me == 0) fprintf(stderr, "ie-prof direct path: exchange buffers for M=%ld unavailable\n", (long)M);
    ie_direct(h, (const char *)base, (size_t)esz);
    goto done;
  }
  for (int64_t k = 0; k < n; k++) sreq[(int64_t)h->pe[k] * M + slot[k]] = h->off[k];
  double t2a = ie_now();
  for (int i = 1; i <= np; i++) {               /* staggered destinations */
    int p = (me + i) % np;
    if (cnt[p]) shmem_putmem(&rreq[(int64_t)me * M], &sreq[(int64_t)p * M],
                             sizeof(int64_t) * (size_t)cnt[p], p);
  }
  double t2b = ie_now();
  shmem_barrier_all();                          /* includes quiet */
  if (getenv("SHMEMX_IE_PROFILE") && (me == 0 || me == np - 1)) fprintf(stderr, "ie-prof-req pe=%d malloc+scatter=%.4f puts=%.4f barrier=%.4f\n", me, t2a - t2, t2b - t2a, ie_now() - t2b);

  double t3 = ie_now();
  /* 4. owners serve every received request from local memory and send ONE bulk
   *    reply per requester */
  const char *tb = (const char *)base;
  for (int s = 0; s < np; s++)
    for (int64_t j = 0; j < rcnt[s]; j++)
      memcpy(&srep[((int64_t)s * M + j) * esz], tb + rreq[(int64_t)s * M + j], (size_t)esz);
  for (int i = 1; i <= np; i++) {
    int s = (me + i) % np;
    if (rcnt[s]) shmem_putmem(&rrep[(int64_t)me * M * esz], &srep[(int64_t)s * M * esz],
                              (size_t)(rcnt[s] * esz), s);
  }
  shmem_barrier_all();

  double t4 = ie_now();
  /* 5. results back into request order */
  for (int64_t k = 0; k < n; k++)
    memcpy(&h->res[k * esz], &rrep[((int64_t)h->pe[k] * M + slot[k]) * esz], (size_t)esz);

  double t5 = ie_now();
  shmem_barrier_all();                          /* nobody frees early */
  if (getenv("SHMEMX_IE_PROFILE") && me == 0) fprintf(stderr, "ie-prof np=%d M=%ld bucket=%.4f collect=%.4f req=%.4f serve+rep=%.4f gather=%.4f\n", np, (long)M, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4);
done:                                           /* every path ends in a barrier: nobody frees early */
  /* shmem_free is collective, so every PE frees the same list even if some of its
   * own allocations failed (freeing NULL still takes part in the barrier). */
  shmem_free(rrep); shmem_free(rreq); shmem_free(srep); shmem_free(sreq);
  shmem_free(rcnt); shmem_free(cnt);
  free(slot);
}
