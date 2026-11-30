/*
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2024 Valve Corporation
 * Copyright 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

#pragma once

struct libagx_xfb_counter_copy {
   DEVICE(uint32_t) dest[4];
   DEVICE(uint32_t) src[4];
};

/* What libagx_write_u32s does with an entry. */
enum libagx_imm_write_kind {
   /* *address = value. */
   LIBAGX_IMM_WRITE_STORE = 0,

   /* address is a poly_heap's bottom: free the heap (bottom = 0). The heap's
    * allocators bump bottom before they check the allocation fits
    * (poly_heap_alloc_offs(), poly_heap_try_alloc_offs()), so bottom > size
    * (the next word) means one ran past the heap since the last reset; the
    * uint32_t value bytes after address is then set to 1 first.
    *
    * shortcut: failed requests summing past 4 GiB in one pass wrap bottom and
    * go unreported; the aborting allocators still report through printf. */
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
