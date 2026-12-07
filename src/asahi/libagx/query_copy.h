/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2024 Valve Corporation
 * Copyright 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "query.h"

#ifdef __OPENCL_VERSION__
#include "compiler/libcl/libcl_vk.h"
#else
#include <stdbool.h>
#include "vulkan/vulkan_core.h"
#endif

static inline uint32_t
libagx_load_query_u32(GLOBAL volatile uint32_t *ptr)
{
#ifdef __OPENCL_VERSION__
   return *ptr;
#else
   return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#endif
}

static inline uint64_t
libagx_load_query_u64(GLOBAL volatile uint64_t *ptr)
{
#ifdef __OPENCL_VERSION__
   return *ptr;
#else
   /* A plain volatile 64-bit load tears across two 32-bit loads on i686.
    * Query report buffers are 8-byte aligned, so hint alignment to keep the
    * atomic load lock-free on 32-bit x86 (where alignof(uint64_t) == 4). */
   typedef uint64_t libagx_aligned_u64 __attribute__((aligned(8)));
   return __atomic_load_n((volatile libagx_aligned_u64 *)ptr, __ATOMIC_ACQUIRE);
#endif
}

/* Availability of one query: a 32-bit word, or with availability_shift 1 a
 * 64-bit slot that the kernel may fill with the retirement timestamp of the
 * render that ended the query. Any nonzero bit of the slot means available.
 */
static inline bool
libagx_query_available(GLOBAL volatile uint32_t *availability,
                       uint32_t availability_shift, uint32_t query)
{
   uint32_t word = query << availability_shift;
   uint32_t value = libagx_load_query_u32(&availability[word]);
   if (availability_shift)
      value |= libagx_load_query_u32(&availability[word + 1]);
   return value != 0;
}

/* Shared with the host tests. One invocation owns a complete query tuple,
 * including its single availability slot. Keep loads volatile: WAIT must
 * reload availability, and results must be read after observing availability.
 * The caller must order the producer before launching a waiting consumer.
 */
static inline void
libagx_copy_query_g17p_result(GLOBAL volatile uint32_t *availability,
                              GLOBAL volatile uint64_t *results,
                              GLOBAL uint16_t *oq_index, uint64_t dst_addr,
                              uint64_t dst_stride, uint32_t first_query,
                              uint32_t flags, uint16_t reports_per_query,
                              uint32_t availability_shift, uint32_t invocation)
{
   uint32_t query = first_query + invocation;
   uint32_t index = oq_index ? oq_index[query] : query;
   GLOBAL volatile uint64_t *report =
      (oq_index && index == LIBAGX_QUERY_INDEX_UNUSED)
         ? 0
         : results + (uint64_t)index * reports_per_query;
   uint64_t dst = dst_addr + (uint64_t)invocation * dst_stride;

   bool available;
   do {
      available = availability
                     ? libagx_query_available(availability,
                                              availability_shift, query)
                     : (report != 0 &&
                        libagx_load_query_u64(&report[0]) != UINT64_MAX);
   } while (!available && (flags & VK_QUERY_RESULT_WAIT_BIT));

   if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
      for (unsigned i = 0; i < reports_per_query; ++i) {
         uint64_t value = report ? libagx_load_query_u64(&report[i]) : 0;
         if (flags & VK_QUERY_RESULT_64_BIT)
            ((GLOBAL uint64_t *)dst)[i] = value;
         else
            ((GLOBAL uint32_t *)dst)[i] = value;
      }
   }

   if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
      if (flags & VK_QUERY_RESULT_64_BIT)
         ((GLOBAL uint64_t *)dst)[reports_per_query] = available;
      else
         ((GLOBAL uint32_t *)dst)[reports_per_query] = available;
   }
}

/* The recorder knows the memory layout for single-counter pools. Poll only
 * on the launch path that orders the producer before the waiting consumer. */
static inline void
libagx_copy_single_query(GLOBAL volatile uint32_t *availability,
                         GLOBAL volatile uint64_t *results,
                         GLOBAL uint16_t *oq_index, uint64_t dst_addr,
                         uint64_t dst_stride, uint32_t first_query,
                         uint32_t flags, uint32_t invocation, bool poll,
                         enum libagx_query_layout layout)
{
   const uint32_t query = first_query + invocation;
   const uint64_t dst = dst_addr + (uint64_t)invocation * dst_stride;
   uint64_t value;
   bool available;

   if (layout == LIBAGX_QUERY_LAYOUT_SENTINEL) {
      do {
         value = libagx_load_query_u64(&results[query]);
         available = value != LIBAGX_QUERY_UNAVAILABLE;
      } while (poll && !available && (flags & VK_QUERY_RESULT_WAIT_BIT));
   } else {
      do {
         available = libagx_query_available(
            availability, layout == LIBAGX_QUERY_LAYOUT_INDEXED_STAMP, query);
      } while (poll && !available && (flags & VK_QUERY_RESULT_WAIT_BIT));

      value = 0;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         uint32_t index = layout == LIBAGX_QUERY_LAYOUT_LINEAR
                            ? query : oq_index[query];
         if (layout == LIBAGX_QUERY_LAYOUT_LINEAR ||
             index != LIBAGX_QUERY_INDEX_UNUSED)
            value = libagx_load_query_u64(&results[index]);
      }
   }

   if (flags & VK_QUERY_RESULT_64_BIT) {
      GLOBAL uint64_t *out = (GLOBAL uint64_t *)dst;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
         out[0] = value;
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         out[1] = available;
   } else {
      GLOBAL uint32_t *out = (GLOBAL uint32_t *)dst;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
         out[0] = value;
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         out[1] = available;
   }
}
