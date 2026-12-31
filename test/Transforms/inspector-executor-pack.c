// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem '--openshmem-inspector-executor=pack=true assume-noalias=true' --allow-unregistered-dialect | FileCheck %s

/* Inspector-executor, PACK method (--openshmem-inspector-executor=pack=true).
 *
 * Same irregular gather as inspector-executor-bulk.c (data-dependent owner PE, index[i] is a
 * per-iteration load), but exercises the PACK fetch method: a split-phase
 * gather of exactly the accessed element per request. The pass clones the loop
 * into an ISSUE pass whose blocking get becomes a non-blocking get into a local
 * cache, adds one openshmem.quiet, and rewrites the original loop (the EXECUTOR)
 * to read the cache. No whole-table mirror (that is the Bulk method); Pack fetches
 * only the touched elements and is layout-agnostic.
 */
#include <shmem.h>

void run_pack_gather(long *restrict out, long *restrict remote,
                const long *restrict index, long n, long local_len) {
  for (long i = 0; i < n; i++) {
    long g = index[i];
    long pe = g / local_len;       /* data-dependent owner PE */
    long loc = g % local_len;
    long v;
    shmem_long_get(&v, &remote[loc], 1, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_pack_gather
 *   A cache buffer, an issue loop holding ONE non-blocking get, a quiet, then the
 *   executor loop (no blocking openshmem.get anywhere), bracketed by stack_save/
 *   stack_restore.
 * CHECK: cir.stack_save
 * CHECK: cir.alloca {{.*}}"shmem_ie_cache"
 * CHECK: openshmem.get_nbi
 * CHECK: openshmem.quiet
 * CHECK-NOT: openshmem.get(
 * CHECK: cir.stack_restore
 */
