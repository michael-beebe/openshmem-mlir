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
 */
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

void *shmemx_ie_begin(int64_t n) {
  ie_handle *h = (ie_handle *)calloc(1, sizeof(ie_handle));
  h->n = n > 0 ? n : 0;
  h->off = (int64_t *)malloc(sizeof(int64_t) * (size_t)(h->n ? h->n : 1));
  h->pe = (int32_t *)malloc(sizeof(int32_t) * (size_t)(h->n ? h->n : 1));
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

void shmemx_ie_exchange(void *hv, const void *base, int64_t esz) {
  ie_handle *h = (ie_handle *)hv;
  const int np = shmem_n_pes(), me = shmem_my_pe();
  const int64_t n = h->n;

  double t0 = ie_now();
  /* 1. bucket: per-destination counts and each request's slot in its bucket */
  int64_t *cnt = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)np);   /* symmetric */
  int64_t *rcnt = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)np);  /* symmetric */
  int64_t *slot = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n ? n : 1));
  for (int p = 0; p < np; p++) cnt[p] = 0;
  for (int64_t k = 0; k < n; k++) slot[k] = cnt[h->pe[k]]++;

  double t1 = ie_now();
  /* 2. per-pair maximum bucket size M (fixed-stride receive slots), and
   *    every PE learns how many requests it will receive from each sender */
  static long pwrk[SHMEM_REDUCE_MIN_WRKDATA_SIZE];
  static long psync[SHMEM_REDUCE_SYNC_SIZE];
  static long psync_a2a[SHMEM_ALLTOALL_SYNC_SIZE];
  static long mymax, gmax;
  static int init = 0;
  if (!init) {
    for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; i++) psync[i] = SHMEM_SYNC_VALUE;
    for (int i = 0; i < SHMEM_ALLTOALL_SYNC_SIZE; i++) psync_a2a[i] = SHMEM_SYNC_VALUE;
    init = 1;
  }
  mymax = 0;
  for (int p = 0; p < np; p++) if (cnt[p] > mymax) mymax = cnt[p];
  shmem_barrier_all();
  shmem_long_max_to_all(&gmax, &mymax, 1, 0, 0, np, pwrk, psync);
  const int64_t M = gmax > 0 ? gmax : 1;
  shmem_barrier_all();
  shmem_alltoall64(rcnt, cnt, 1, 0, 0, np, psync_a2a);
  shmem_barrier_all();

  double t2 = ie_now();
  /* 3. bucketed requests: one bulk put of offsets per destination */
  int64_t *sreq = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)(np * M)); /* registered source */
  for (int64_t k = 0; k < n; k++) sreq[(int64_t)h->pe[k] * M + slot[k]] = h->off[k];
  int64_t *rreq = (int64_t *)shmem_malloc(sizeof(int64_t) * (size_t)(np * M)); /* symmetric */
  char *rrep = (char *)shmem_malloc((size_t)(np * M * esz));                   /* symmetric */
  char *srep = (char *)shmem_malloc((size_t)(np * M * esz));                    /* registered source */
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
  h->res = (char *)malloc((size_t)((n ? n : 1) * esz));
  for (int64_t k = 0; k < n; k++)
    memcpy(&h->res[k * esz], &rrep[((int64_t)h->pe[k] * M + slot[k]) * esz], (size_t)esz);

  double t5 = ie_now();
  shmem_barrier_all();                          /* nobody frees early */
  if (getenv("SHMEMX_IE_PROFILE") && me == 0) fprintf(stderr, "ie-prof np=%d M=%ld bucket=%.4f collect=%.4f req=%.4f serve+rep=%.4f gather=%.4f\n", np, (long)M, t1-t0, t2-t1, t3-t2, t4-t3, t5-t4);
  shmem_free(rrep); shmem_free(rreq); shmem_free(rcnt); shmem_free(cnt);
  shmem_free(srep); shmem_free(sreq); free(slot);
}
