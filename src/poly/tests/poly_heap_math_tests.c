/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "../poly_heap_math.h"

int
main(void)
{
   assert(poly_heap_allocation_fits(0, 64, 64));
   assert(poly_heap_allocation_fits(48, 16, 64));
   assert(!poly_heap_allocation_fits(49, 16, 64));
   assert(!poly_heap_allocation_fits(0, 65, 64));

   /* Validate each atomic allocation from its returned offset. A later
    * allocation may advance the shared bottom without invalidating an
    * earlier exact-fit result. */
   assert(poly_heap_allocation_fits(0, 32, 64));
   assert(poly_heap_allocation_fits(32, 32, 64));

   assert(poly_heap_next_bottom(16, 47, 64) == 64);
   assert(poly_heap_next_bottom(16, 49, 64) == POLY_HEAP_EXHAUSTED);
   assert(poly_heap_next_bottom(0, UINT32_MAX, UINT32_MAX) == POLY_HEAP_EXHAUSTED);
   assert(poly_heap_next_bottom(16, UINT64_MAX, 64) == POLY_HEAP_EXHAUSTED);
   assert(poly_heap_next_bottom(POLY_HEAP_EXHAUSTED, 0, UINT32_MAX) == POLY_HEAP_EXHAUSTED);

   puts("poly_heap_math_tests: PASS");
   return 0;
}
