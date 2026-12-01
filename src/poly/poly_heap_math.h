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

/* The cursor advances in 16-byte units. An unaligned sentinel latches a
 * failed reservation until the GPU resets this pass's heap. */
#define POLY_HEAP_EXHAUSTED 0xffffffffu

static inline uint32_t
poly_heap_next_bottom(uint32_t bottom, uint64_t bytes, uint32_t capacity)
{
   if (bytes > capacity || bottom == POLY_HEAP_EXHAUSTED)
      return POLY_HEAP_EXHAUSTED;
   uint64_t aligned = (bytes + 15) & ~(uint64_t)15;
   if (aligned > capacity || bottom > capacity - aligned)
      return POLY_HEAP_EXHAUSTED;
   return bottom + (uint32_t)aligned;
}
