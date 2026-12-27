#include <shmem.h>
#include <stdio.h>

static int slot = -1;

int main(void) {
  shmem_init();
  int me = shmem_my_pe();
  int npes = shmem_n_pes();
  if (npes == 2) {
    int value = 42;
    int reply = -2;
    int observed = -3;
    shmem_barrier_all();
    if (me == 0)
      shmem_int_put(&slot, &value, 1, 1);

    shmem_barrier_all();
    if (me == 1) {
      observed = slot;
      slot = 43;
    }

    shmem_barrier_all();
    if (me == 0) {
      shmem_int_get(&reply, &slot, 1, 1);
      printf("PE %d: reply = %d\n", me, reply);
    } else {
      printf("PE %d: observed = %d\n", me, observed);
    }
  }

  shmem_finalize();
  return npes != 2;
}
