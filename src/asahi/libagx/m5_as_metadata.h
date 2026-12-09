/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef LIBAGX_M5_AS_METADATA_H
#define LIBAGX_M5_AS_METADATA_H

#ifndef VULKAN
#include "compiler/libcl/libcl.h"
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

/* An image starts at its structure's Vulkan address rounded up to this
 * alignment. Applications reference a bottom-level structure by the Vulkan
 * address, which may be only 256-byte aligned.
 */
#define LIBAGX_M5_AS_IMAGE_ALIGN 1024u
/* The mask must be 64-bit: `ul` is only 32-bit in a 32-bit C build (the FEX
 * guest driver), where it would clear the top half of the address. GLSL and
 * OpenCL C have a 64-bit `ul` and no 32-bit long.
 */
#if defined(__SIZEOF_LONG__) && __SIZEOF_LONG__ < 8
#define LIBAGX_M5_AS_IMAGE_MASK (LIBAGX_M5_AS_IMAGE_ALIGN - 1ull)
#else
#define LIBAGX_M5_AS_IMAGE_MASK (LIBAGX_M5_AS_IMAGE_ALIGN - 1ul)
#endif
#define LIBAGX_M5_AS_IMAGE_ADDRESS(reference)                                  \
   (((reference) + LIBAGX_M5_AS_IMAGE_MASK) & ~LIBAGX_M5_AS_IMAGE_MASK)

/* Word 11 of an instance record is the bottom-level image that traversal
 * enters. Word 13 is the byte offset from the record to its 64-byte transform
 * entry: the object-to-world matrix, the SBT word at 48 and, at 56, the
 * application's reference, which serialization reports as the instance's
 * bottom-level handle.
 */
#define LIBAGX_M5_AS_INSTANCE_IMAGE_WORD     11u
#define LIBAGX_M5_AS_INSTANCE_TRANSFORM_WORD 13u
#define LIBAGX_M5_AS_TRANSFORM_REFERENCE_B   56u

#ifndef VULKAN
static inline GLOBAL uint64_t *
libagx_m5_as_instance_reference(GLOBAL uint64_t *record)
{
   return (GLOBAL uint64_t *)((GLOBAL uint8_t *)record +
                              record[LIBAGX_M5_AS_INSTANCE_TRANSFORM_WORD] +
                              LIBAGX_M5_AS_TRANSFORM_REFERENCE_B);
}

/* Points an instance at the bottom-level structure the application
 * references. Returns its image address, which keys the structure's ID.
 */
static inline uint64_t
libagx_m5_as_relink_instance(GLOBAL uint64_t *record, uint64_t reference)
{
   uint64_t image = LIBAGX_M5_AS_IMAGE_ADDRESS(reference);
   *libagx_m5_as_instance_reference(record) = reference;
   record[LIBAGX_M5_AS_INSTANCE_IMAGE_WORD] = image;
   return image;
}
#endif

#endif
