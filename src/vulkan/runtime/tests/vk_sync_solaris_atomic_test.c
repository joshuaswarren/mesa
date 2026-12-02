/* SPDX-License-Identifier: MIT */

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* Exercise the native Solaris fallback when compiler atomics are absent. */
#undef USE_GCC_ATOMIC_BUILTINS
#define __sun 1
#include "util/u_atomic.h"

enum queue_mode {
   IMMEDIATE,
   THREADED,
};

static uint32_t deferred_count = 1;
static enum queue_mode mode = IMMEDIATE;
static unsigned releases, acquires, wide_loads, wide_stores;
static _Alignas(8) uint64_t timeline = UINT64_C(0x12345678abcdef01);

uint64_t
atomic_or_64_nv(volatile uint64_t *v, uint64_t mask)
{
   if (v != &timeline || mask != 0)
      abort();
   wide_loads++;
   return *v;
}

uint64_t
atomic_swap_64(volatile uint64_t *v, uint64_t value)
{
   if (v != &timeline || releases != 3 || value != 0)
      abort();
   wide_stores++;
   uint64_t old = *v;
   *v = value;
   return old;
}

void
membar_exit(void)
{
   /* The first release must precede the mode store, and the second must
    * see that store while the count still belongs to the old owner.
    */
   if (deferred_count != (releases < 2) || mode != (releases == 0 ? IMMEDIATE : THREADED))
      abort();
   releases++;
}

void
membar_consumer(void)
{
   /* Make a mode hoisted ahead of the count's barrier observable. */
   if (acquires++ == 0)
      mode = THREADED;
}

int
main(void)
{
   if (p_atomic_read_relaxed(&deferred_count) != 1 || acquires != 0)
      return 1;

   p_atomic_set(&mode, THREADED);
   p_atomic_set(&deferred_count, 0);
   if (releases != 2 || deferred_count != 0)
      return 1;

   mode = IMMEDIATE;
   const bool has_deferred = p_atomic_read(&deferred_count) > 0;
   const enum queue_mode current_mode = p_atomic_read(&mode);
   if (has_deferred || current_mode != THREADED || acquires != 2)
      return 1;

   if (p_atomic_read_u64(&timeline) != UINT64_C(0x12345678abcdef01) ||
       wide_loads != 1 || acquires != 3)
      return 1;

   p_atomic_set_u64(&timeline, 0);
   return wide_stores != 1 || timeline != 0;
}
