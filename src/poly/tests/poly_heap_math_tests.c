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

   uint32_t units;
   assert(poly_heap_size_units(0, 0, &units) && units == 0);
   assert(poly_heap_size_units(47, 3, &units) && units == 3);
   assert(!poly_heap_size_units(49, 3, &units));
   assert(!poly_heap_size_units(UINT64_MAX, 4, &units));

   uint32_t max_units = UINT32_MAX / POLY_HEAP_UNIT_B;
   assert(!poly_heap_size_units(UINT32_MAX, max_units, &units));
   assert(poly_heap_size_units(UINT32_MAX - 15, max_units, &units));
   assert(units == max_units);

   assert(poly_heap_allocation_fits(max_units, 0, max_units));
   assert(!poly_heap_allocation_fits(max_units + 1, 0, max_units));
   assert(!poly_heap_allocation_fits(max_units, 1, max_units));

   puts("poly_heap_math_tests: PASS");
   return 0;
}
