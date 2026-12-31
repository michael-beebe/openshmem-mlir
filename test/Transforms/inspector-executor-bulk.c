// RUN: %cir_stage | shmem-mlir-opt --convert-cir-to-openshmem --openshmem-inspector-executor=assume-noalias=true --allow-unregistered-dialect | FileCheck %s

/* Inspector-executor, Bulk method: irregular gather.
 *
 * Like scalar-to-bulk-pe-stripmine.c (strip-mine PE = n/local_len, local = n%local_len) EXCEPT the
 * global index n is NOT affine in the loop IV -- it is a data-dependent load
 * `index[i]`. So the owner PE is a *different, data-dependent PE every
 * iteration*. scalar-to-bulk CORRECTLY DECLINES this (matchAffine on n fails):
 * you cannot coalesce into one bulk get per PE range when the PEs are unknown
 * until you read `index`.
 *
 * This is the bale `indexgather` / Arkouda gather pattern. The inspector-
 * executor transform handles it: an inspector pass computes (pe,offset) for all
 * i and buckets by PE, one batched transfer per remote PE, an executor reads
 * back from the local buffer -- preserving bit-identical results because the
 * gather is read-only (`remote`/`index` unwritten in the loop).
 *
 * The default Bulk method mirrors every PE's block with one bulk get per PE
 * and rewrites the per-element get into a local mirror load. The original loop
 * touches only the elements `index` names, so Bulk must know how much of the
 * table is there to read: `table` is a global array of 8. The pointer version
 * falls back to Pack.
 */
#include <shmem.h>
static long table[8];

void run_index_gather(long *restrict out, const long *restrict index, long n,
                      long local_len) {
  for (long i = 0; i < n; i++) {
    long g = index[i];             /* data-dependent global index */
    long pe = g / local_len;       /* => different PE every iteration */
    long local = g % local_len;
    long v;
    shmem_long_get(&v, &table[local], 1, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_index_gather
 *   The mirror is used only if the loop is not empty and np * L fits; the block
 *   read from each PE is min(L, 8) elements.
 * CHECK: %[[NP:.*]] = openshmem.n_pes
 * CHECK: %[[HI:.*]] = cir.load
 * CHECK: cir.cmp(lt, %{{.*}}, %[[HI]])
 * CHECK: cir.cmp(gt
 * CHECK: cir.cmp(le
 * CHECK: cir.select
 * CHECK-NEXT: %[[USE:.*]] = cir.select
 * CHECK-NEXT: cir.if %[[USE]] {
 * CHECK-NEXT: %[[TOK:.*]] = cir.stack_save
 * CHECK: %[[TOTAL:.*]] = cir.binop(mul, {{.*}}) : !s64i
 * CHECK-NEXT: cir.alloca {{.*}}%[[TOTAL]] : !s64i, ["shmem_ie_mirror"]
 * CHECK-NEXT: %[[EXT:.*]] = cir.const #cir.int<8>
 * CHECK: %[[BLK:.*]] = cir.select if %{{.*}} then %{{.*}} else %[[EXT]]
 * CHECK: cir.for
 * CHECK: %[[N:.*]] = builtin.unrealized_conversion_cast %[[BLK]] : !s64i to index
 * CHECK: openshmem.get({{.*}}, %[[N]], {{.*}})
 * CHECK: cir.for
 * CHECK-NOT: openshmem.get
 * CHECK: cir.stack_restore %[[TOK]]
 *   Otherwise the original loop, with its one-element get.
 * CHECK-NEXT: } else {
 * CHECK: cir.for
 * CHECK: openshmem.get
 */

void run_unknown_extent(long *restrict out, long *restrict remote,
                        const long *restrict index, long n, long local_len) {
  for (long i = 0; i < n; i++) {
    long g = index[i];
    long pe = g / local_len;
    long local = g % local_len;
    long v;
    shmem_long_get(&v, &remote[local], 1, pe);
    out[i] = v;
  }
}

/* CHECK-LABEL: cir.func {{.*}}@run_unknown_extent
 * CHECK-NOT: "shmem_ie_mirror"
 * CHECK: "shmem_ie_cache"
 */
