/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_M5_AS_METADATA_H
#define LIBAGX_M5_AS_METADATA_H

#ifndef VULKAN
#include <stdint.h>
#endif

#define LIBAGX_M5_AS_EMPTY_IMAGE_BYTES 192u
#define LIBAGX_M5_AS_METADATA_BYTES    16u

/* Driver metadata immediately after the native image. The retained span
 * starts after the reserved native image and metadata, at an 8-byte-aligned
 * offset from the Vulkan AS base. A zero length means no retained IR/plan.
 */
struct libagx_m5_as_metadata {
   uint64_t retained_offset;
   uint64_t retained_bytes;
};

#endif
