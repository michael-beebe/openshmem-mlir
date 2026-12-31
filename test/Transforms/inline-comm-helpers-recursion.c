// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inline-comm-helpers --allow-unregistered-dialect | FileCheck %s

/* Recursive helpers: inlining one always exposes another call to it, so the pass
 * must leave them alone to terminate. A helper that returns early cannot be
 * spliced into its caller either.
 */
#include <shmem.h>

static void self(long *d, long *s, int n) {
  if (n > 0) { shmem_long_get(&d[n], &s[n], 1, 0); self(d, s, n - 1); }
}
static void pong(long *d, long *s, int n);
static void ping(long *d, long *s, int n) { shmem_long_get(d, s, 1, 0); if (n) pong(d, s, n - 1); }
static void pong(long *d, long *s, int n) { shmem_long_get(d, s, 1, 1); if (n) ping(d, s, n - 1); }
static void leaf(long *d, long *s) { shmem_long_get(d, s, 1, 0); }
static void outer(long *d, long *s) { leaf(d, s); leaf(d + 1, s); }
static int early(long *d, long *s, int n) { if (n) return 1; shmem_long_get(d, s, 1, 0); return 0; }

void caller(long *d, long *s) { self(d, s, 3); ping(d, s, 3); outer(d, s); early(d, s, 1); }

/* CHECK-LABEL: cir.func {{.*}}@outer(
 * CHECK-NOT: cir.call
 * CHECK-COUNT-2: openshmem.get
 * CHECK-NOT: cir.call
 * CHECK-LABEL: cir.func {{.*}}@caller(
 * CHECK: cir.call @self
 * CHECK: cir.call @ping
 * CHECK: cir.call @early
 */
