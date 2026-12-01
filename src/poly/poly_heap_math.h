/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

static inline bool
poly_heap_allocation_fits(uint32_t offset, uint32_t size,
                          uint32_t heap_size)
{
   return size <= heap_size && offset <= heap_size - size;
}

/* The cursor counts aligned units to leave room for in-flight reservations
 * after the first overflow. Only allocations at or above the large quantum
 * enter the admission counter, which counts their rounded-down demand.
 */
#define POLY_HEAP_UNIT_B 16u
#define POLY_HEAP_LARGE_QUANTUM (256u * 1024u / POLY_HEAP_UNIT_B)

static inline bool
poly_heap_size_units(uint64_t bytes, uint32_t capacity, uint32_t *units)
{
   if (bytes > UINT32_MAX)
      return false;

   *units = (bytes + POLY_HEAP_UNIT_B - 1) / POLY_HEAP_UNIT_B;
   return *units <= capacity;
}
