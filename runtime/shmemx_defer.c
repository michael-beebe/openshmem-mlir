/* shmemx_defer.c: runtime for --openshmem-defer-updates.
 *
 * The pass replaces a non-fetching commutative remote update (min / max / or / and / xor / add
 * on a 64-bit word in the symmetric heap) inside an epoch that closes with quiet + barrier_all
 * by shmemx_defer_<op>(target, value, pe), brackets the epoch with shmemx_defer_begin() and
 * shmemx_defer_flush(). Every flush round ends with a quiet and a barrier_all, so with the
 * pass's elide-sync option (the default) the epoch's own quiet + barrier_all are dropped.
 *
 * Design: a bounded superstep runtime. Updates for a remote owner are appended to a 16 KB chunk for that owner; full chunks are
 * streamed (putmem_nbi) into a fixed 1 MB slot that the owner reserves for this sender. When a
 * slot fills, the sender starts a collective round: everyone streams what fits, publishes
 * per-sender counts, quiets, agrees by max-reduction whether anyone still has data, applies the
 * records it received with plain loads and stores, and barriers. flush() runs rounds until no
 * PE has data left, so every PE joins the same number of rounds. Updates whose owner is the
 * calling PE are applied at once.
 *
 * Records name the target by its word offset from the slot area (the symmetric heap layout is
 * identical on every PE). A symmetric GLOBAL is named by its offset from a global of this file
 * instead, because the distance between the heap and the executable can differ between PEs (ASLR);
 * see sxd_off. With SXD_COMPACT (default) a record is one 8-byte word when it can be:
 * an OR of a single bit (sent as the bit index) or an operand that fits in 32 signed bits, with
 * the offset in 28 signed bits; otherwise two words (offset + op, then the 64-bit operand).
 * With SXD_COMPACT=0 every record is two words (16 bytes).
 * Compile to LLVM bitcode and link it with the transformed module: the entry points are
 * always_inline, so each deferred update becomes an inline append (an out-of-line call per
 * update measurably slows update-heavy loops). Built as an ordinary object they are plain
 * functions. */
#define SXD_ENTRY __attribute__((always_inline)) void
#ifndef _GNU_SOURCE
#define _GNU_SOURCE   /* dladdr */
#endif
#include <dlfcn.h>
#include <shmem.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef SXD_COMPACT
#define SXD_COMPACT 1
#endif
#ifndef SXD_CHUNK
#define SXD_CHUNK 2048   /* words per chunk (16 KB) */
#endif
#ifndef SXD_SLOT
#define SXD_SLOT 131072  /* words per (sender, receiver) slot (1 MB) */
#endif
enum { SXD_MIN = 0, SXD_MAX = 1, SXD_OR = 2, SXD_AND = 3, SXD_XOR = 4, SXD_ADD = 5, SXD_ORBIT = 6 };
/* word 0: bit 0 = compact; bits 1-3 = op.
 *   compact: bits 4-35 = 32-bit operand (bit index for ORBIT), bits 36-63 = signed word offset
 *   full:    bits 4-63 = signed word offset; word 1 = operand */

typedef struct sxd_chunk { struct sxd_chunk *next; long n; int64_t pv; int pvok; uint64_t w[SXD_CHUNK]; } sxd_chunk_t;

static uint64_t *sxd_slot = NULL;    /* symmetric: npes slots, slot j receives from PE j */
static long *sxd_slotn;              /* symmetric: words PE j put into my slot this round */
static long *sxd_unf, *sxd_gunf, *sxd_pwrk, *sxd_psync;   /* symmetric, for the reduction */
static long *sxd_used;               /* words I have put into each owner's slot */
static sxd_chunk_t **sxd_cur, *sxd_free = NULL, *sxd_busy = NULL;
static int sxd_me, sxd_np;
/* Direct path (SXD_DIRECT): for an owner whose symmetric heap is load/store reachable (shmem_ptr,
 * i.e. same node), records are written straight into my slot in its slot area and the count straight
 * into its slotn[me]: no staging chunk, no put, no copy. The round's collective orders these stores
 * before the owner reads them. Per-owner delta reference for short pair records, reset each round. */
#ifndef SXD_DIRECT
#define SXD_DIRECT 1
#endif
static uint64_t **sxd_lptr; static long **sxd_lcnt;
static int64_t *sxd_lpv; static char *sxd_lpvok;
#ifdef SXD_STATS   /* diagnostics: how many records were compact, and the offset range */
#include <stdio.h>
static long sxd_ncompact, sxd_nfull; static int64_t sxd_offmin = INT64_MAX, sxd_offmax = INT64_MIN;
static void sxd_report(void) {
  fprintf(stderr, "SXD_STATS pe=%d compact=%ld full=%ld offw=[%lld,%lld] slot=%p\n", sxd_me, sxd_ncompact,
          sxd_nfull, (long long) sxd_offmin, (long long) sxd_offmax, (void *) sxd_slot);
}
#define SXD_STAT(c) do { if (c) ++sxd_ncompact; else ++sxd_nfull; if (offw < sxd_offmin) sxd_offmin = offw; if (offw > sxd_offmax) sxd_offmax = offw; } while (0)
#else
#define SXD_STAT(c) do { } while (0)
#endif

static inline void sxd_apply(int64_t *t, uint64_t v, unsigned op) {
  switch (op) {
  case SXD_MIN:   if ((int64_t) v < *t) *t = (int64_t) v; break;
  case SXD_MAX:   if ((int64_t) v > *t) *t = (int64_t) v; break;
  case SXD_OR:    *(uint64_t *) t |= v; break;
  case SXD_AND:   *(uint64_t *) t &= v; break;
  case SXD_XOR:   *(uint64_t *) t ^= v; break;
  case SXD_ORBIT: *(uint64_t *) t |= (uint64_t) 1 << v; break;
  default:        *(uint64_t *) t += v; break;
  }
}

#ifndef SXD_PF
#define SXD_PF 16        /* apply-side prefetch distance in records (0 = off) */
#endif
/* Target encoding. Heap targets: word offset from the slot area. Globals: word offset from
 * sxd_image, plus SXD_IMG so the receiver can tell them apart (such an offset never fits a compact
 * record, so it always travels in the full form). When the heap and the executable are equally far
 * apart on every PE (sxd_uniform), one offset serves for both. [sxd_hlo, sxd_hhi) is the range
 * already known to be heap; the heap is contiguous, so it only ever grows. */
#define SXD_IMG ((int64_t) 1 << 57)
static int64_t sxd_image;
static int sxd_uniform;
static char *sxd_hlo, *sxd_hhi;

static __attribute__((noinline)) int64_t sxd_off_slow(void *t) {
  Dl_info a, b;
  if (dladdr(t, &a) && a.dli_fbase) {
    if (!dladdr(&sxd_image, &b) || a.dli_fbase != b.dli_fbase) {
      static const char m[] = "shmemx_defer: update target is a global of another shared object\n";
      (void) !write(2, m, sizeof m - 1);
      shmem_global_exit(1);
    }
    return (((char *) t - (char *) &sxd_image) >> 3) + SXD_IMG;
  }
  if ((char *) t < sxd_hlo) sxd_hlo = t;
  if ((char *) t + 8 > sxd_hhi) sxd_hhi = (char *) t + 8;
  return ((char *) t - (char *) sxd_slot) >> 3;
}
static inline __attribute__((always_inline)) int64_t sxd_off(void *t) {
  if (sxd_uniform || ((char *) t >= sxd_hlo && (char *) t < sxd_hhi)) return ((char *) t - (char *) sxd_slot) >> 3;
  return sxd_off_slow(t);
}
static inline int64_t *sxd_addr(int64_t *base, int64_t off) {
  return off >= SXD_IMG / 2 ? &sxd_image + (off - SXD_IMG) : base + off;
}

/* Derived pair records. A pair site k says: "update B's target index is update A's target index
 * shifted right by shift_k", with A and B in symmetric arrays baseA_k / baseB_k. The bases are the
 * SENDER's: PEs may register different ones (A + shmem_my_pe()), so each round the sender
 * publishes its site table to every owner it wrote to, and the owner decodes with that. One record per edge then carries both:
 *   word 0: bit0=1, op bits 1-3 = 7 (PAIR), bit 4 = short form, bit 5 site, bits 6-11 bit index of
 *           B's value (B is an OR of a single bit), then
 *     long form  (16 B): bits 12-63 A's index;           word 1 = A's operand
 *     short form (8 B):  bits 12-39 A's index (28 bits); bits 40-63 A's operand minus the previous
 *                        pair operand in the same chunk (24 bits signed)
 * The first pair record of every chunk is long form, so a short record's reference value is always
 * from its own chunk; the receiver decodes each slot sequentially. SXD_PAIR8=0 disables the short
 * form.                                                                                   */
#define SXD_PAIR 7
#define SXD_MAXPAIR 2
#ifndef SXD_PAIR8
#define SXD_PAIR8 1
#endif
enum { SXD_SA, SXD_SB, SXD_SSHIFT, SXD_SOP, SXD_SWORDS };   /* one site: base A, base B, shift, op of A */
#define SXD_SITES (SXD_MAXPAIR * SXD_SWORDS)
static int64_t sxd_site[SXD_SITES];   /* mine, as I registered them */
static int sxd_nsite;
static int64_t *sxd_rsite;            /* symmetric: row j is PE j's table for this round */
static int64_t **sxd_lsite;           /* direct path: my row in each reachable owner's sxd_rsite */
#define SXD_ISPAIR(w) (((w) & 1) && (((w) >> 1) & 7) == SXD_PAIR)
#define SXD_LEN(w) (SXD_ISPAIR(w) ? (((w) & 16) ? 1 : 2) : (((w) & 1) ? 1 : 2))
#define SXD_PIDX(w) (((w) & 16) ? (((w) >> 12) & (((uint64_t) 1 << 28) - 1)) : ((w) >> 12))
/* `site` is the site table of the PE that sent record w. */
static inline int64_t *sxd_target(int64_t *base, const int64_t *site, uint64_t w) {
  if (SXD_ISPAIR(w)) return sxd_addr(base, site[((w >> 5) & 1) * SXD_SWORDS + SXD_SA] + (int64_t) SXD_PIDX(w));
  return (w & 1) ? base + ((int64_t) w >> 36) : sxd_addr(base, (int64_t) w >> 4);
}

/* Sender-side suppression of dominated duplicates (SXD_DEDUP = log2 entries, 0 = off). Within one
 * epoch, a pair update (A = min/max on baseA[i], B = OR of one bit derived from i) is dropped when the
 * same (owner, site, i) was already sent with an operand at least as good: min and max are
 * idempotent and monotone, and B is identical, so the dropped update cannot change the result.
 * Entries are tagged with the epoch number, so nothing carries across the epoch's closing sync
 * (the program may rewrite the targets between epochs). Only MIN and MAX pair sites use it.  */
#ifndef SXD_DEDUP
#define SXD_DEDUP 0       /* measured: a net loss (extra random access, few duplicates per sender) */
#endif
#if SXD_DEDUP
typedef struct { uint64_t key, epoch; int64_t val; } sxd_dd_t;   /* key = pe:31 | site:1 | index:32 */
static sxd_dd_t *sxd_dd;
static uint64_t sxd_epoch = 1;
#endif

#ifdef SXD_PROF   /* per-PE breakdown of the collective rounds, printed at exit */
#include <stdio.h>
#include <time.h>
static double sxd_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double sxd_tp[5]; static long sxd_nr, sxd_nr_mid, sxd_wrecv;
static void sxd_prof_report(void) {
  int nl = 0; for (int d = 0; d < sxd_np; ++d) nl += sxd_lptr[d] != NULL;
  fprintf(stderr, "SXD_PROF direct=%d pe=%d rounds=%ld midrounds=%ld put=%.4f quiet=%.4f reduce=%.4f apply=%.4f barrier=%.4f recvwords=%ld\n",
          nl, sxd_me, sxd_nr, sxd_nr_mid, sxd_tp[0], sxd_tp[1], sxd_tp[2], sxd_tp[3], sxd_tp[4], sxd_wrecv);
}
#define SXD_T0() double _t = sxd_now(), _u
#define SXD_LAP(i) do { _u = sxd_now(); sxd_tp[i] += _u - _t; _t = _u; } while (0)
#else
#define SXD_T0() do { } while (0)
#define SXD_LAP(i) do { } while (0)
#endif

/* Collective, once per epoch; allocates on the first call. */
void shmemx_defer_begin(void) {
  if (sxd_slot) return;
  sxd_me = shmem_my_pe(); sxd_np = shmem_n_pes();
  sxd_slot = shmem_malloc((size_t) sxd_np * SXD_SLOT * sizeof(uint64_t));
  sxd_slotn = shmem_malloc(sxd_np * sizeof(long));
  sxd_unf = shmem_malloc(2 * sizeof(long)); sxd_gunf = sxd_unf + 1;
  sxd_pwrk = shmem_malloc(SHMEM_REDUCE_MIN_WRKDATA_SIZE * sizeof(long));
  sxd_psync = shmem_malloc(SHMEM_REDUCE_SYNC_SIZE * sizeof(long));
  sxd_rsite = shmem_calloc((size_t) sxd_np * SXD_SITES, sizeof(int64_t));
  sxd_used = calloc(sxd_np, sizeof(long));
  sxd_cur = calloc(sxd_np, sizeof(*sxd_cur));
  sxd_lptr = calloc(sxd_np, sizeof(*sxd_lptr)); sxd_lcnt = calloc(sxd_np, sizeof(*sxd_lcnt));
  sxd_lsite = calloc(sxd_np, sizeof(*sxd_lsite));
  sxd_lpv = calloc(sxd_np, sizeof(int64_t)); sxd_lpvok = calloc(sxd_np, 1);
  if (!sxd_slot || !sxd_slotn || !sxd_unf || !sxd_pwrk || !sxd_psync || !sxd_rsite || !sxd_used ||
      !sxd_cur || !sxd_lptr || !sxd_lcnt || !sxd_lsite || !sxd_lpv || !sxd_lpvok) {
    static const char m[] = "shmemx_defer: allocation failed\n"; (void) !write(2, m, sizeof m - 1);
    shmem_global_exit(1);
  }
  for (int i = 0; i < SHMEM_REDUCE_SYNC_SIZE; ++i) sxd_psync[i] = SHMEM_SYNC_VALUE;
  memset(sxd_slotn, 0, sxd_np * sizeof(long));
  sxd_hlo = (char *) sxd_slot; sxd_hhi = (char *) (sxd_slot + (size_t) sxd_np * SXD_SLOT);
  /* Is the executable equally far from the heap on every PE? (max(x) == -max(-x)) */
  long dist = (long) ((char *) &sxd_image - (char *) sxd_slot);
  shmem_barrier_all();
  *sxd_unf = dist;
  shmem_long_max_to_all(sxd_gunf, sxd_unf, 1, 0, 0, sxd_np, sxd_pwrk, sxd_psync);
  long dmax = *sxd_gunf;
  shmem_barrier_all();
  *sxd_unf = -dist;
  shmem_long_max_to_all(sxd_gunf, sxd_unf, 1, 0, 0, sxd_np, sxd_pwrk, sxd_psync);
  sxd_uniform = dmax == -*sxd_gunf;
  for (int d = 0; SXD_DIRECT && d < sxd_np; ++d) {
    if (d == sxd_me) continue;
    uint64_t *lp = shmem_ptr(&sxd_slot[(size_t) sxd_me * SXD_SLOT], d);
    long *lc = shmem_ptr(&sxd_slotn[sxd_me], d);
    int64_t *ls = shmem_ptr(&sxd_rsite[(size_t) sxd_me * SXD_SITES], d);
    if (lp && lc && ls) { sxd_lptr[d] = lp; sxd_lcnt[d] = lc; sxd_lsite[d] = ls; }
  }
#if SXD_DEDUP
  sxd_dd = calloc((size_t) 1 << SXD_DEDUP, sizeof(sxd_dd_t));
#endif
#ifdef SXD_STATS
  if (sxd_me == 0 || sxd_me == sxd_np - 1) atexit(sxd_report);
#endif
#ifdef SXD_PROF
  atexit(sxd_prof_report);
#endif
  shmem_barrier_all();
}

static sxd_chunk_t *sxd_get(void) {
  sxd_chunk_t *c = sxd_free;
  if (c) sxd_free = c->next; else c = malloc(sizeof *c);
  c->n = 0; c->next = NULL; c->pvok = 0; return c;
}

static inline void sxd_put(int pe, sxd_chunk_t *c) {
  shmem_putmem_nbi(&sxd_slot[(size_t) sxd_me * SXD_SLOT + sxd_used[pe]], c->w,
                   c->n * sizeof(uint64_t), pe);
  sxd_used[pe] += c->n; c->next = sxd_busy; sxd_busy = c; sxd_cur[pe] = NULL;
}

/* One superstep (collective). Returns nonzero while some PE still holds records. */
static long sxd_round(long unf) {
  sxd_chunk_t *c, *nx;
  SXD_T0();
#ifdef SXD_PROF
  ++sxd_nr; if (unf) ++sxd_nr_mid;
#endif
  for (int j = 0; j < sxd_np; ++j) {
    int d = (sxd_me + 1 + j) % sxd_np;
    if (sxd_lptr[d]) {
      if (sxd_used[d]) *sxd_lcnt[d] = sxd_used[d];
      if (sxd_used[d] && sxd_nsite) memcpy(sxd_lsite[d], sxd_site, sizeof sxd_site);
      continue;
    }
    c = sxd_cur[d];
    if (c && c->n) { if (sxd_used[d] + c->n <= SXD_SLOT) sxd_put(d, c); else unf = 1; }
    if (sxd_used[d]) shmem_long_p(&sxd_slotn[sxd_me], sxd_used[d], d);
    if (sxd_used[d] && sxd_nsite) shmem_putmem(&sxd_rsite[(size_t) sxd_me * SXD_SITES], sxd_site, sizeof sxd_site, d);
  }
  SXD_LAP(0);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);   /* direct-path stores before the collective */
  shmem_quiet();
  SXD_LAP(1);
  *sxd_unf = unf;
  shmem_long_max_to_all(sxd_gunf, sxd_unf, 1, 0, 0, sxd_np, sxd_pwrk, sxd_psync);
  SXD_LAP(2);
  int64_t *base = (int64_t *) sxd_slot;
  for (int j = 0; j < sxd_np; ++j) {
    const uint64_t *s = &sxd_slot[(size_t) j * SXD_SLOT];
    const int64_t *site = &sxd_rsite[(size_t) j * SXD_SITES];
    long n = sxd_slotn[j], p = 0;
#ifdef SXD_PROF
    sxd_wrecv += n;
#endif
    int64_t pv = 0;   /* running pair operand for short-form records */
    /* The updates commute, so their order is free: prefetch the target SXD_PF records ahead
     * (the targets are random words of large arrays, so the apply is otherwise DRAM-latency
     * bound). p walks the same variable-length record stream ahead of k. */
    for (int d = 0; d < SXD_PF && p < n; ++d) { __builtin_prefetch(sxd_target(base, site, s[p]), 1); p += SXD_LEN(s[p]); }
    for (long k = 0; k < n; ) {
      if (SXD_PF && p < n) { __builtin_prefetch(sxd_target(base, site, s[p]), 1); p += SXD_LEN(s[p]); }
      uint64_t w = s[k];
      if (SXD_ISPAIR(w)) {
        const int64_t *ps = &site[((w >> 5) & 1) * SXD_SWORDS]; int64_t ia = (int64_t) SXD_PIDX(w);
        if (w & 16) { pv += (int64_t) w >> 40; k += 1; } else { pv = (int64_t) s[k + 1]; k += 2; }
        sxd_apply(sxd_addr(base, ps[SXD_SA] + ia), (uint64_t) pv, (unsigned) ps[SXD_SOP]);
        *(uint64_t *) sxd_addr(base, ps[SXD_SB] + (ia >> ps[SXD_SSHIFT])) |= (uint64_t) 1 << ((w >> 6) & 63);
        continue;
      }
      if (w & 1) { sxd_apply(base + ((int64_t) w >> 36), (uint64_t) (int64_t) (int32_t) (w >> 4), (w >> 1) & 7); k += 1; }
      else { sxd_apply(sxd_addr(base, (int64_t) w >> 4), s[k + 1], (w >> 1) & 7); k += 2; }
    }
    sxd_slotn[j] = 0;
  }
  for (c = sxd_busy; c; c = nx) { nx = c->next; c->next = sxd_free; sxd_free = c; }
  sxd_busy = NULL;
  memset(sxd_used, 0, sxd_np * sizeof(long));
  memset(sxd_lpvok, 0, sxd_np);
  SXD_LAP(3);
  shmem_barrier_all();
  SXD_LAP(4);
  return *sxd_gunf;
}

/* Collective, at the end of the epoch (before its quiet + barrier_all). */
void shmemx_defer_flush(void) {
  while (sxd_round(0)) ;
#if SXD_DEDUP
  ++sxd_epoch;   /* invalidates every dedup entry: targets may change between epochs */
#endif
}

static inline __attribute__((always_inline)) void sxd_push(void *target, uint64_t v, int pe, unsigned op) {
  if (pe == sxd_me) { sxd_apply((int64_t *) target, v, op); return; }
  int64_t offw = sxd_off(target);
  if (sxd_lptr[pe]) {   /* direct path: same encoding, written into the owner's slot */
    if (sxd_used[pe] + 2 > SXD_SLOT) sxd_round(1);
    uint64_t *w = sxd_lptr[pe]; long n = sxd_used[pe];
    int fit = offw >= -((int64_t) 1 << 27) && offw < ((int64_t) 1 << 27);
    if (SXD_COMPACT && fit && op == SXD_OR && v && !(v & (v - 1)))
      w[n++] = ((uint64_t) offw << 36) | ((uint64_t) __builtin_ctzll(v) << 4) | (SXD_ORBIT << 1) | 1;
    else if (SXD_COMPACT && fit && (int64_t) (int32_t) v == (int64_t) v)
      w[n++] = ((uint64_t) offw << 36) | ((uint64_t) (uint32_t) v << 4) | (op << 1) | 1;
    else { w[n] = ((uint64_t) offw << 4) | (op << 1); w[n + 1] = v; n += 2; }
    sxd_used[pe] = n;
    return;
  }
  sxd_chunk_t *c = sxd_cur[pe];
  if (!c) c = sxd_cur[pe] = sxd_get();
  int fits = offw >= -((int64_t) 1 << 27) && offw < ((int64_t) 1 << 27);
  if (SXD_COMPACT && fits && op == SXD_OR && v && !(v & (v - 1))) {
    c->w[c->n++] = ((uint64_t) offw << 36) | ((uint64_t) __builtin_ctzll(v) << 4) | (SXD_ORBIT << 1) | 1; SXD_STAT(1);
  } else if (SXD_COMPACT && fits && (int64_t) (int32_t) v == (int64_t) v) {
    c->w[c->n++] = ((uint64_t) offw << 36) | ((uint64_t) (uint32_t) v << 4) | (op << 1) | 1; SXD_STAT(1);
  } else {
    c->w[c->n] = ((uint64_t) offw << 4) | (op << 1); c->w[c->n + 1] = v; c->n += 2; SXD_STAT(0);
  }
  if (c->n > SXD_CHUNK - 2) {   /* no room for another two-word record: ship it */
    if (sxd_used[pe] + c->n > SXD_SLOT) sxd_round(1);
    if (sxd_used[pe] + c->n <= SXD_SLOT) sxd_put(pe, c);
  }
}

SXD_ENTRY shmemx_defer_min_i64(long *t, long v, int pe) { sxd_push(t, (uint64_t) v, pe, SXD_MIN); }
SXD_ENTRY shmemx_defer_max_i64(long *t, long v, int pe) { sxd_push(t, (uint64_t) v, pe, SXD_MAX); }
SXD_ENTRY shmemx_defer_or_u64(unsigned long *t, unsigned long v, int pe) { sxd_push(t, v, pe, SXD_OR); }
SXD_ENTRY shmemx_defer_and_u64(unsigned long *t, unsigned long v, int pe) { sxd_push(t, v, pe, SXD_AND); }
SXD_ENTRY shmemx_defer_xor_u64(unsigned long *t, unsigned long v, int pe) { sxd_push(t, v, pe, SXD_XOR); }
SXD_ENTRY shmemx_defer_add_i64(long *t, long v, int pe) { sxd_push(t, (uint64_t) v, pe, SXD_ADD); }

/* Fused pair: two updates to the same owner from one iteration, one append (a fusing pass
 * would emit this when it proves both PE operands equal). Encodes each as in sxd_push. */
static inline __attribute__((always_inline)) uint64_t sxd_enc1(void *target, uint64_t v, unsigned op, int *ok) {
  int64_t offw = sxd_off(target);
  int fits = offw >= -((int64_t) 1 << 27) && offw < ((int64_t) 1 << 27);
  if (fits && op == SXD_OR && v && !(v & (v - 1)))
    return ((uint64_t) offw << 36) | ((uint64_t) __builtin_ctzll(v) << 4) | (SXD_ORBIT << 1) | 1;
  if (fits && (int64_t) (int32_t) v == (int64_t) v)
    return ((uint64_t) offw << 36) | ((uint64_t) (uint32_t) v << 4) | (op << 1) | 1;
  *ok = 0; return 0;
}
SXD_ENTRY shmemx_defer_pair_min_or(long *t1, long v1, unsigned long *t2, unsigned long v2, int pe) {
  if (pe == sxd_me) { sxd_apply(t1, (uint64_t) v1, SXD_MIN); sxd_apply((int64_t *) t2, v2, SXD_OR); return; }
  int ok = 1;
  uint64_t a = sxd_enc1(t1, (uint64_t) v1, SXD_MIN, &ok), b = sxd_enc1(t2, v2, SXD_OR, &ok);
  if (!ok || !SXD_COMPACT) { sxd_push(t1, (uint64_t) v1, pe, SXD_MIN); sxd_push(t2, v2, pe, SXD_OR); return; }
  sxd_chunk_t *c = sxd_cur[pe];
  if (!c) c = sxd_cur[pe] = sxd_get();
  c->w[c->n] = a; c->w[c->n + 1] = b; c->n += 2;
  if (c->n > SXD_CHUNK - 2) {
    if (sxd_used[pe] + c->n > SXD_SLOT) sxd_round(1);
    if (sxd_used[pe] + c->n <= SXD_SLOT) sxd_put(pe, c);
  }
}

/* Pair site registration: A = op on baseA[i], B = OR of a single bit on baseB[i >> shift]. */
void shmemx_defer_pair_site(int k, void *baseA, void *baseB, int shift, int opA) {
  int64_t *s = &sxd_site[k * SXD_SWORDS];
  s[SXD_SA] = sxd_off(baseA); s[SXD_SB] = sxd_off(baseB); s[SXD_SSHIFT] = shift; s[SXD_SOP] = opA;
  if (k >= sxd_nsite) sxd_nsite = k + 1;
}
/* One iteration's two updates to the same owner: A (*tA op= vA) and B (*tB |= vB), where
 * tB == baseB + ((tA - baseA) >> shift). Falls back to two records if vB is not a single bit, or if
 * the owner could not derive exactly tA and tB from the record. */
static inline __attribute__((always_inline)) void sxd_pair(int k, void *tA, uint64_t vA, void *tB, uint64_t vB, int pe) {
  const int64_t *site = &sxd_site[k * SXD_SWORDS]; const unsigned opA = (unsigned) site[SXD_SOP];
  if (pe == sxd_me) { sxd_apply((int64_t *) tA, vA, opA); *(uint64_t *) tB |= vB; return; }
  uint64_t ia = (uint64_t) (sxd_off(tA) - site[SXD_SA]);   /* huge if tA is below baseA */
  if (!vB || (vB & (vB - 1)) || ia >= (uint64_t) 1 << 52 ||
      sxd_off(tB) != site[SXD_SB] + (int64_t) (ia >> site[SXD_SSHIFT])) {
    sxd_push(tA, vA, pe, opA); sxd_push(tB, vB, pe, SXD_OR); return;
  }
#if SXD_DEDUP
  if (opA <= SXD_MAX && ia < ((uint64_t) 1 << 32)) {
    uint64_t key = ((uint64_t) pe << 33) | ((uint64_t) k << 32) | ia;   /* injective */
    uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> (64 - SXD_DEDUP);
    sxd_dd_t *e = &sxd_dd[h];
    if (e->key == key && e->epoch == sxd_epoch &&
        (opA == SXD_MIN ? e->val <= (int64_t) vA : e->val >= (int64_t) vA)) return;
    e->key = key; e->epoch = sxd_epoch; e->val = (int64_t) vA;
  }
#endif
  if (sxd_lptr[pe]) {   /* direct path */
    if (sxd_used[pe] + 2 > SXD_SLOT) sxd_round(1);
    uint64_t *w = sxd_lptr[pe]; long n = sxd_used[pe];
    uint64_t hdr = ((uint64_t) __builtin_ctzll(vB) << 6) | ((uint64_t) k << 5) | (SXD_PAIR << 1) | 1;
    int64_t d = (int64_t) vA - sxd_lpv[pe];
    if (SXD_PAIR8 && sxd_lpvok[pe] && ia < ((uint64_t) 1 << 28) && d >= -((int64_t) 1 << 23) && d < ((int64_t) 1 << 23)) {
      w[n] = ((uint64_t) d << 40) | (ia << 12) | 16 | hdr; n += 1;
    } else {
      w[n] = (ia << 12) | hdr; w[n + 1] = vA; n += 2; sxd_lpvok[pe] = 1;
    }
    sxd_lpv[pe] = (int64_t) vA; sxd_used[pe] = n;
    return;
  }
  sxd_chunk_t *c = sxd_cur[pe];
  if (!c) c = sxd_cur[pe] = sxd_get();
  long n = c->n;
  uint64_t hdr = ((uint64_t) __builtin_ctzll(vB) << 6) | ((uint64_t) k << 5) | (SXD_PAIR << 1) | 1;
  int64_t d = (int64_t) vA - c->pv;
  if (SXD_PAIR8 && c->pvok && ia < ((uint64_t) 1 << 28) && d >= -((int64_t) 1 << 23) && d < ((int64_t) 1 << 23)) {
    c->w[n] = ((uint64_t) d << 40) | (ia << 12) | 16 | hdr; n += 1;
  } else {
    c->w[n] = (ia << 12) | hdr; c->w[n + 1] = vA; n += 2; c->pvok = 1;
  }
  c->pv = (int64_t) vA;
  c->n = n;
  if (n > SXD_CHUNK - 2) {
    if (sxd_used[pe] + n > SXD_SLOT) sxd_round(1);
    if (sxd_used[pe] + c->n <= SXD_SLOT) sxd_put(pe, c);
  }
}
SXD_ENTRY shmemx_defer_pair_min_or_k(int k, long *tA, long vA, unsigned long *tB, unsigned long vB, int pe) {
  sxd_pair(k, tA, (uint64_t) vA, tB, vB, pe);
}
/* Entry points the pass emits for a derived pair (A on a signed or unsigned 64-bit word). */
void shmemx_defer_pair_site_i64(int k, long *baseA, unsigned long *baseB, int shift, int opA) {
  shmemx_defer_pair_site(k, baseA, baseB, shift, opA);
}
void shmemx_defer_pair_site_u64(int k, unsigned long *baseA, unsigned long *baseB, int shift, int opA) {
  shmemx_defer_pair_site(k, baseA, baseB, shift, opA);
}
SXD_ENTRY shmemx_defer_pair_i64(int k, long *tA, long vA, unsigned long *tB, unsigned long vB, int pe) {
  sxd_pair(k, tA, (uint64_t) vA, tB, vB, pe);
}
SXD_ENTRY shmemx_defer_pair_u64(int k, unsigned long *tA, unsigned long vA, unsigned long *tB, unsigned long vB, int pe) {
  sxd_pair(k, tA, vA, tB, vB, pe);
}
