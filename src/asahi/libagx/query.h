/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2024 Valve Corporation
 * Copyright 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

#pragma once

#ifndef __OPENCL_VERSION__
#include <stdbool.h>
#endif

struct libagx_xfb_counter_copy {
   DEVICE(uint32_t) dest[4];
   DEVICE(uint32_t) src[4];
};

/* What libagx_write_u32s does with an entry. */
enum libagx_imm_write_kind {
   /* *address = value. */
   LIBAGX_IMM_WRITE_STORE = 0,

   /* Reset a poly_heap descriptor at address. On exhaustion, first raise the
    * device status word at the byte offset in value relative to address to
    * the exhausted slot's size in MiB (atomic max, at least 1). */
   LIBAGX_IMM_WRITE_HEAP_RESET = 1,
};

struct libagx_imm_write {
   DEVICE(uint32_t) address;
   uint32_t value;
   /* enum libagx_imm_write_kind. It also keeps the element 16 bytes on i386,
    * which aligns uint64_t to 4 bytes in structs. */
   uint32_t kind;
};
static_assert(sizeof(struct libagx_imm_write) == 16,
              "struct libagx_imm_write must match the device layout");

/* One timestamp libagx_copy_timestamps copies into another query. */
struct libagx_timestamp_copy {
   DEVICE(uint64_t) dest;
   DEVICE(uint64_t) src;
};
static_assert(sizeof(struct libagx_timestamp_copy) == 16,
              "struct libagx_timestamp_copy must match the device layout");

#define LIBAGX_QUERY_UNAVAILABLE (uint64_t)((int64_t)-1)

#define LIBAGX_QUERY_INDEX_UNUSED ((uint16_t)0xffff)

enum libagx_query_layout {
   LIBAGX_QUERY_LAYOUT_GENERAL,
   LIBAGX_QUERY_LAYOUT_SENTINEL,
   LIBAGX_QUERY_LAYOUT_LINEAR,
   LIBAGX_QUERY_LAYOUT_INDEXED,
   LIBAGX_QUERY_LAYOUT_INDEXED_STAMP,
};

static inline enum libagx_query_layout
libagx_query_layout_variant(uint16_t reports, bool separate_availability,
                            bool indexed, uint16_t availability_shift)
{
   if (reports != 1)
      return LIBAGX_QUERY_LAYOUT_GENERAL;
   if (!separate_availability)
      return indexed ? LIBAGX_QUERY_LAYOUT_GENERAL : LIBAGX_QUERY_LAYOUT_SENTINEL;
   if (availability_shift == 0)
      return indexed ? LIBAGX_QUERY_LAYOUT_INDEXED : LIBAGX_QUERY_LAYOUT_LINEAR;
   if (availability_shift == 1 && indexed)
      return LIBAGX_QUERY_LAYOUT_INDEXED_STAMP;
   return LIBAGX_QUERY_LAYOUT_GENERAL;
}

static inline GLOBAL uint64_t *
libagx_query_report(GLOBAL uint64_t *results, GLOBAL uint16_t *oq_index,
                    uint32_t reports_per_query, uint32_t query)
{
   /* For occlusion queries, results[] points to the device global heap. We
    * need to remap indices according to the query pool's allocation.
    */
   uint32_t result_index = oq_index ? oq_index[query] : query;
   if (oq_index && result_index == LIBAGX_QUERY_INDEX_UNUSED)
      return 0;

   return results + (result_index * reports_per_query);
}

static inline void
libagx_reset_query_result(GLOBAL uint32_t *availability, GLOBAL uint64_t *results,
                          GLOBAL uint16_t *oq_index, uint32_t query,
                          uint16_t reports_per_query, int set_available,
                          uint16_t availability_shift,
                          enum libagx_query_layout layout)
{
   if (layout != LIBAGX_QUERY_LAYOUT_GENERAL) {
      reports_per_query = 1;
      availability_shift = layout == LIBAGX_QUERY_LAYOUT_INDEXED_STAMP;
   }

   const bool separate = layout == LIBAGX_QUERY_LAYOUT_GENERAL
                            ? availability != 0
                            : layout != LIBAGX_QUERY_LAYOUT_SENTINEL;
   uint64_t value = 0;
   if (separate) {
      uint32_t word = query << availability_shift;
      availability[word] = set_available;
      if (availability_shift)
         availability[word + 1] = 0;
   } else {
      value = set_available ? 0 : LIBAGX_QUERY_UNAVAILABLE;
   }

   GLOBAL uint64_t *report;
   if (layout == LIBAGX_QUERY_LAYOUT_SENTINEL ||
       layout == LIBAGX_QUERY_LAYOUT_LINEAR) {
      report = results + query;
   } else if (layout == LIBAGX_QUERY_LAYOUT_GENERAL) {
      report = libagx_query_report(results, oq_index, reports_per_query, query);
   } else {
      uint32_t index = oq_index[query];
      report = index == LIBAGX_QUERY_INDEX_UNUSED ? 0 : results + index;
   }

   if (report) {
      for (unsigned j = 0; j < reports_per_query; ++j)
         report[j] = value;
   }
}
