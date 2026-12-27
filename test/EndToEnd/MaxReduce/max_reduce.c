#include <limits.h>
#include <shmem.h>
#include <stdio.h>

static int signed_in;
static int signed_out = -2;
static unsigned int unsigned_in;
static unsigned int unsigned_out = 0;

int main(void) {
  shmem_init();
  int me = shmem_my_pe();
  int npes = shmem_n_pes();

  signed_in = me == 0 ? -1 : 1;
  unsigned_in = me == 0 ? UINT_MAX : 1;
  int signed_rc =
      shmem_int_max_reduce(SHMEM_TEAM_WORLD, &signed_out, &signed_in, 1);
  int unsigned_rc =
      shmem_uint_max_reduce(SHMEM_TEAM_WORLD, &unsigned_out, &unsigned_in, 1);

  printf("PE %d: signed = %d (rc = %d), unsigned = %u (rc = %d)\n", me,
         signed_out, signed_rc, unsigned_out, unsigned_rc);
  shmem_finalize();
  return npes != 2;
}
