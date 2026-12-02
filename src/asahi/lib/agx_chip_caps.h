/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "agx_chip.h"

/*
 * Non-ISA hardware and firmware-ABI capabilities, one bit per feature that
 * cannot be derived directly from the instruction set (AGX2, AGX3B, AGX3C,
 * AGX3D) or command-stream generation (HAL200, HAL300).
 *
 * ISA-level and HAL-level behavior belongs directly on the predicates in
 * agx_chip.h (agx_chip_is_agx2(), agx_chip_native_agx3(), agx_chip_g17_m5(),
 * agx_chip_is_agx3_single_die()). Hardware defects stay in enum agx_chip_quirk.
 */
enum agx_chip_cap {
   /* 3D sparse image residency (sliced 64 KiB tiles) is qualified on this chip. */
   AGX_CAP_SPARSE_RESIDENCY_3D = 1u << 0,

   /* VK_EXT_descriptor_buffer is hardware-qualified on this chip. */
   AGX_CAP_DESCRIPTOR_BUFFER = 1u << 1,

   /* Gen9 2D depth compression and compressed DRM_FORMAT_MOD_APPLE_INTERCHANGE
    * scanout (in both Gallium and Borealis) are enabled on this chip. Private
    * Gen9 colour compression is gated separately by
    * agx_chip_gen9_color_compression(). */
   AGX_CAP_GEN9_2D_COMPRESSION = 1u << 2,

   /* Sparse resource binding, aliased residency, 2D sparse images, sparse
    * buffers, and shaderResourceResidency are qualified on this chip.
    * Qualified on AGX2, G17P, and M5; off on G15, G16, and G18G (no SSTT
    * flush record or sparse texture ISA). */
   AGX_CAP_SPARSE_BINDING = 1u << 3,

   /* The render-submit ABI validates that packed ZLS depth_dimensions match
    * the render command's (width_px - 1) | ((height_px - 1) << 16) whenever
    * a depth or stencil attachment is bound, so render bounds must be at
    * least the ZLS surface dimensions even for sub-rectangle render areas. */
   AGX_CAP_ZLS_FULL_RENDER_BOUNDS = 1u << 4,

   /* The render ABI supports the native1130 mixed-format single-sample
    * fragment epilog encoding (skipping empty-mask targets and encoding
    * per-format partial channel masks natively). Verified on G18G. */
   AGX_CAP_NATIVE_MIXED_EPILOG = 1u << 5,

   /* HAL200/Gen9 lossless colour and depth/stencil compression in Borealis. */
   AGX_CAP_HAL200_LOSSLESS_COMPRESSION = 1u << 6,

   /* HAL200/Gen9 lossless 2x/4x MSAA colour compression in Borealis. */
   AGX_CAP_HAL200_MSAA_COLOR_COMPRESSION = 1u << 7,

   /* The private single-sample colour subset of HAL200/Gen9 lossless
    * compression in Borealis. */
   AGX_CAP_HAL200_COLOR_2D_COMPRESSION = 1u << 8,

   /* Large buffer-to-buffer copies (>= 32 MiB, >= 64 MiB combined working set)
    * benefit from writing the destination through a linear RGBA32_UINT PBE
    * storage texel buffer instead of batched compute stores without serializing
    * across queued copies. Measured on G17C and G17G; G17P serializes queued
    * PBE copies. */
   AGX_CAP_PBE_QUEUED_BUFFER_COPY = 1u << 9,
};

/* What the admitted AGX2 chips (G13G, G13X, G14G, G14X) share. */
#define AGX_CAPS_AGX2                                                          \
   (AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |                     \
    AGX_CAP_DESCRIPTOR_BUFFER)

/* What the five native AGX3 chips (G15G, G15S, G15C, G16G, G17P) share. */
#define AGX_CAPS_NATIVE (AGX_CAP_DESCRIPTOR_BUFFER)

#define AGX_CAPS_G17P                                                          \
   (AGX_CAPS_NATIVE | AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |   \
    AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_HAL200_LOSSLESS_COMPRESSION |        \
    AGX_CAP_HAL200_MSAA_COLOR_COMPRESSION)

/* What the single-die M5 parts (G17G, G17S, G17C) share. */
#define AGX_CAPS_M5                                                            \
   (AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |                     \
    AGX_CAP_DESCRIPTOR_BUFFER)

/* G17D partitions AGX_CAPS_M5 into measured capabilities (enabled) and
 * unmeasured exclusions (kept off until measured on J775D). */
#define AGX_CAPS_G17D_MEASURED (AGX_CAP_SPARSE_BINDING)

#define AGX_CAPS_G17D_EXCLUDED                                                 \
   (AGX_CAP_SPARSE_RESIDENCY_3D | AGX_CAP_DESCRIPTOR_BUFFER)

#define AGX_CAPS_G17D AGX_CAPS_G17D_MEASURED

/*
 * One row per chip of AGX_CHIPS, in the same order: chip, capabilities.
 */
#define AGX_CHIP_CAPS(X, ...)                                                  \
   X(G13G, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G13X, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G14G, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G14X, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G15P, 0, __VA_ARGS__)                                                     \
   X(G15G, AGX_CAPS_NATIVE | AGX_CAP_HAL200_COLOR_2D_COMPRESSION, __VA_ARGS__) \
   X(G15S, AGX_CAPS_NATIVE, __VA_ARGS__)                                       \
   X(G15C, AGX_CAPS_NATIVE, __VA_ARGS__)                                       \
   X(G15D, 0, __VA_ARGS__)                                                     \
   X(G16P, 0, __VA_ARGS__)                                                     \
   X(G16G,                                                                     \
     AGX_CAPS_NATIVE | AGX_CAP_HAL200_LOSSLESS_COMPRESSION |                   \
        AGX_CAP_HAL200_MSAA_COLOR_COMPRESSION,                                 \
     __VA_ARGS__)                                                              \
   X(G16S, 0, __VA_ARGS__)                                                     \
   X(G16C, 0, __VA_ARGS__)                                                     \
   X(G17P, AGX_CAPS_G17P, __VA_ARGS__)                                         \
   X(G17A, 0, __VA_ARGS__)                                                     \
   X(G17G, AGX_CAPS_M5 | AGX_CAP_PBE_QUEUED_BUFFER_COPY, __VA_ARGS__)          \
   X(G17S, AGX_CAPS_M5, __VA_ARGS__)                                           \
   X(G17C, AGX_CAPS_M5 | AGX_CAP_PBE_QUEUED_BUFFER_COPY, __VA_ARGS__)          \
   X(G17D, AGX_CAPS_G17D, __VA_ARGS__)                                         \
   X(G18G, AGX_CAP_ZLS_FULL_RENDER_BOUNDS | AGX_CAP_NATIVE_MIXED_EPILOG,       \
     __VA_ARGS__)

/* Like agx_chip_has_record(), a test of the table expands to comparisons, so
 * the precompiled OpenCL kernels can call it and the C units run the same
 * expression. */
#define AGX_CHIP_CAP_ROW_TEST(row, caps, chip, cap)                            \
   | (((chip) == AGX_CHIP_##row) & (((caps) & (cap)) != 0))

/* Whether a chip has a capability (one enum agx_chip_cap bit). Unknown chips
 * and values outside the enum have none. */
static inline bool
agx_chip_has_cap(enum agx_chip chip, unsigned cap)
{
   return false AGX_CHIP_CAPS(AGX_CHIP_CAP_ROW_TEST, chip, cap);
}
