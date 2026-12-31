/* Shared by the differential tests. Each test defines kernel(), which fills its
 * data, runs the loops under test and dumps every array it owns, guard elements
 * included. driver.c (always compiled natively) provides the rest. */
#ifndef DIFF_H
#define DIFF_H
#include <shmem.h>
void kernel(void);
void dump_short(const char *name, const short *a, long n);
void dump_int(const char *name, const int *a, long n);
void dump_long(const char *name, const long *a, long n);
void dump_ulong(const char *name, const unsigned long *a, long n);
/* External on purpose: the compiler sees only the declaration, and the call site
 * does not show what it touches. exchange() adds 1000 to every element of the
 * array named by exchange_array(), between two barriers. */
void exchange_array(long *a, long n);
void exchange(void);
void shmem_long_min(long *t, long v, int pe);
void shmem_ulong_bor(unsigned long *t, unsigned long v, int pe);
#endif
