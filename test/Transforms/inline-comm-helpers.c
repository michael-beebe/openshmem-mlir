// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers --allow-unregistered-dialect | FileCheck %s

/* --openshmem-inline-comm-helpers: communication-aware inlining.
 *
 * Mirrors SSCA1's structure: a small, static (internal), void-returning helper
 * that wraps exactly ONE OpenSHMEM get and returns its result through a pointer,
 * called once per iteration of a loop.
 *
 * BEFORE: the loop body contains `cir.call @fetch_one`; the
 *   `openshmem.get` lives inside @fetch_one, isolated behind the call boundary.
 * AFTER: @fetch_one is inlined, so `openshmem.get` appears directly
 *   inside @run_inline_test's loop body and there is no `cir.call @fetch_one`.
 */
#include <shmem.h>

/* One OpenSHMEM op, wrapped — exactly like fetch_from_seq() in util.h. */
static void fetch_one(short *dst, short *base, int idx, int pe) {
  int local = idx;
  shmem_short_get(dst, &base[local], 1, pe);
}

void run_inline_test(short *out, short *remote, int n, int pe) {
  for (int i = 0; i < n; i++) {
    short v;
    fetch_one(&v, remote, i, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_inline_test
 *   After inlining, the get must be inside run_inline_test and the call gone:
 * CHECK: openshmem.get
 * CHECK-NOT: cir.call @fetch_one
 */
