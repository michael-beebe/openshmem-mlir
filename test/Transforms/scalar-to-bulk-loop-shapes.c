// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-scalar-to-bulk=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* The trip count is computed from the bounds, so the loop must really visit
 * lo, lo+1, ..., last. Each function also has to keep what it does unproven.
 */
#include <shmem.h>
void exchange(void);

/* `<` with a negative stride: the smallest index is base - (hi - 1). */
void reversed_lt(long *out, long *in, int lo, int hi, int base, int pe) {
  for (int i = lo; i < hi; i++) { long v; shmem_long_get(&v, &in[base - i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@reversed_lt
 * CHECK: %[[ONE:.*]] = cir.const #cir.int<1>
 * CHECK-NEXT: %[[HI:.*]] = cir.load
 * CHECK: %[[LAST:.*]] = cir.binop(sub, %[[HI]], %[[ONE]])
 * CHECK: cir.binop(sub, %{{.*}}, %[[LAST]])
 * CHECK: "shmem_agg_buf"
 */

/* `<=`: hi itself is the last index. */
void reversed_le(long *out, long *in, int lo, int hi, int base, int pe) {
  for (int i = lo; i <= hi; i++) { long v; shmem_long_get(&v, &in[base - i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@reversed_le
 * CHECK: %[[HI2:.*]] = cir.load
 * CHECK: cir.binop(sub, %{{.*}}, %[[HI2]])
 * CHECK: "shmem_agg_buf"
 */

void add_one(long *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i = 1 + i) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@add_one
 * CHECK: "shmem_agg_buf"
 */

void step_two(long *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i += 2) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@step_two
 * CHECK-NOT: "shmem_agg_buf"
 */
void step_doubles(long *out, long *in, int n, int pe) {
  for (int i = 1; i < n; i *= 2) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@step_doubles
 * CHECK-NOT: "shmem_agg_buf"
 */
void step_also_moves_bound(long *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i++, n--) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; }
}
/* CHECK-LABEL: cir.func {{.*}}@step_also_moves_bound
 * CHECK-NOT: "shmem_agg_buf"
 */
void body_moves_iv(long *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; int *p = &i; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; *p += 1; }
}
/* CHECK-LABEL: cir.func {{.*}}@body_moves_iv
 * CHECK-NOT: "shmem_agg_buf"
 */

/* exchange() is only declared: it may well contain a barrier. */
void external_call(long *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = v; exchange(); }
}
/* CHECK-LABEL: cir.func {{.*}}@external_call
 * CHECK-NOT: "shmem_agg_buf"
 */
double sqrt(double);
void known_call(double *out, long *in, int n, int pe) {
  for (int i = 0; i < n; i++) { long v; shmem_long_get(&v, &in[i], 1, pe); out[i] = sqrt((double)v); }
}
/* CHECK-LABEL: cir.func {{.*}}@known_call
 * CHECK: "shmem_agg_buf"
 */
