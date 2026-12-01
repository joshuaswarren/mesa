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

   /* Reset a poly_heap descriptor at address. On exhaustion, first set the
    * device status word at the byte offset in value relative to address. */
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
