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

   /* Gen9 2D depth compression is enabled on this chip. Private Gen9 colour
    * compression is gated separately by agx_chip_gen9_color_compression(), and
    * compressed DRM_FORMAT_MOD_APPLE_INTERCHANGE scanout is gated by
    * AGX_CAP_GEN9_INTERCHANGE. */
   AGX_CAP_GEN9_2D_COMPRESSION = 1u << 2,

   /* Sparse resource binding, aliased residency, 2D sparse images, sparse
    * buffers, and shaderResourceResidency are qualified on this chip.
    * Qualified on AGX2, G15S, G16G, G17P, and M5; off on other G15/G16
    * parts and G18G until qualified. */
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

   /* Large buffer-to-buffer copies (>= 32 MiB, >= 64 MiB combined working set)
    * benefit from writing the destination through a linear RGBA32_UINT PBE
    * storage texel buffer instead of batched compute stores without serializing
    * across queued copies. Measured on G15G, G15S, G16G, G17P (M4 Pro), G17C,
    * G17G and G17S. The 5-core A18 Pro (G17P) serializes queued PBE copies, so
    * Borealis also requires 8 active GPU cores (hk_pbe_queued_buffer_copy()). */
   AGX_CAP_PBE_QUEUED_BUFFER_COPY = 1u << 6,

   /* The vertex state can carry 128 API output components and their
    * fixed-function UVS words. */
   AGX_CAP_VARYING_OUTPUT_128 = 1u << 7,

   /* Compressed DRM_FORMAT_MOD_APPLE_INTERCHANGE 2D scanout (in both Gallium
    * and Borealis) is enabled on this chip. */
   AGX_CAP_GEN9_INTERCHANGE = 1u << 8,

   /* Consecutive indirect compute dispatches within one CDM stream may batch
    * their 1-thread grid helpers before emitting a single barrier/flush and
    * the mode-2 indirect launches (hk_flush_pending_indirect()). Qualified on
    * G17P, G16G, and G15S; other chips stay on per-dispatch indirect launches until
    * verified on hardware. */
   AGX_CAP_CDM_BATCHED_INDIRECT = 1u << 9,

   /* Pure compute-stream SSBO dependencies (no VA aliasing, no prior image
    * writes, no open graphics/transfer/AS work) stay coherent under the weak
    * 0x60000160 CDM ordering record while deferring strong visibility flushes
    * to image, texel-buffer, indirect, transfer, meta, VA-alias, and
    * stream-end consumers. Hardware-verified on G17P, G16G, G15S, and G17G;
    * other chips emit a strong flush immediately until qualified. */
   AGX_CAP_CDM_PURE_SSBO_WEAK = 1u << 10,
};

/* What the admitted AGX2 chips (G13G, G13X, G14G, G14X) share. */
#define AGX_CAPS_AGX2                                                          \
   (AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |                     \
    AGX_CAP_DESCRIPTOR_BUFFER)

/* What the five native AGX3B chips (G15G, G15S, G15C, G16G, G17P) share. */
#define AGX_CAPS_NATIVE (AGX_CAP_DESCRIPTOR_BUFFER)

#define AGX_CAPS_G17P                                                          \
   (AGX_CAPS_NATIVE | AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |   \
    AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_GEN9_INTERCHANGE |                   \
    AGX_CAP_VARYING_OUTPUT_128 | AGX_CAP_CDM_BATCHED_INDIRECT |                \
    AGX_CAP_PBE_QUEUED_BUFFER_COPY | AGX_CAP_CDM_PURE_SSBO_WEAK)

/* What the M5 parts (G17G, G17S, G17C, G17D) share. */
#define AGX_CAPS_M5                                                            \
   (AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |                     \
    AGX_CAP_DESCRIPTOR_BUFFER | AGX_CAP_VARYING_OUTPUT_128)

/*
 * One row per chip of AGX_CHIPS, in the same order: chip, capabilities.
 */
#define AGX_CHIP_CAPS(X, ...)                                                  \
   X(G13G, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G13X, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G14G, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G14X, AGX_CAPS_AGX2, __VA_ARGS__)                                         \
   X(G15P, 0, __VA_ARGS__)                                                     \
   X(G15G,                                                                     \
     AGX_CAPS_NATIVE | AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |  \
        AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_GEN9_INTERCHANGE |               \
        AGX_CAP_VARYING_OUTPUT_128 | AGX_CAP_PBE_QUEUED_BUFFER_COPY,           \
     __VA_ARGS__)                                                              \
   X(G15S,                                                                     \
     AGX_CAPS_NATIVE | AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |  \
        AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_GEN9_INTERCHANGE |               \
        AGX_CAP_VARYING_OUTPUT_128 | AGX_CAP_PBE_QUEUED_BUFFER_COPY |          \
        AGX_CAP_CDM_BATCHED_INDIRECT | AGX_CAP_CDM_PURE_SSBO_WEAK,             \
     __VA_ARGS__)                                                              \
   X(G15C, AGX_CAPS_NATIVE, __VA_ARGS__)                                       \
   X(G15D, 0, __VA_ARGS__)                                                     \
   X(G16P, 0, __VA_ARGS__)                                                     \
   X(G16G,                                                                     \
     AGX_CAPS_NATIVE | AGX_CAP_SPARSE_BINDING | AGX_CAP_SPARSE_RESIDENCY_3D |  \
        AGX_CAP_GEN9_2D_COMPRESSION | AGX_CAP_GEN9_INTERCHANGE |               \
        AGX_CAP_VARYING_OUTPUT_128 | AGX_CAP_PBE_QUEUED_BUFFER_COPY |          \
        AGX_CAP_CDM_BATCHED_INDIRECT | AGX_CAP_CDM_PURE_SSBO_WEAK,             \
     __VA_ARGS__)                                                              \
   X(G16S, 0, __VA_ARGS__)                                                     \
   X(G16C, 0, __VA_ARGS__)                                                     \
   X(G17P, AGX_CAPS_G17P, __VA_ARGS__)                                         \
   X(G17A, 0, __VA_ARGS__)                                                     \
   X(G17G,                                                                     \
     AGX_CAPS_M5 | AGX_CAP_PBE_QUEUED_BUFFER_COPY |                            \
        AGX_CAP_CDM_PURE_SSBO_WEAK,                                            \
     __VA_ARGS__)                                                              \
   X(G17S, AGX_CAPS_M5 | AGX_CAP_PBE_QUEUED_BUFFER_COPY, __VA_ARGS__)          \
   X(G17C, AGX_CAPS_M5 | AGX_CAP_PBE_QUEUED_BUFFER_COPY, __VA_ARGS__)          \
   X(G17D, AGX_CAPS_M5, __VA_ARGS__)                                           \
   X(G18G,                                                                     \
     AGX_CAP_ZLS_FULL_RENDER_BOUNDS | AGX_CAP_NATIVE_MIXED_EPILOG |            \
        AGX_CAP_VARYING_OUTPUT_128 | AGX_CAP_PBE_QUEUED_BUFFER_COPY,           \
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

/* API counts include position. The expanded UVS layout also reserves space
 * for the default Layer varying, PointSize, the packed layer/viewport word,
 * and eight clip distances. Fragment coefficients have their own bound. */
static inline unsigned
agx_chip_max_vgt_output_components(enum agx_chip chip)
{
   return agx_chip_has_cap(chip, AGX_CAP_VARYING_OUTPUT_128) ? 128 : 116;
}

static inline unsigned
agx_chip_max_uvs_user_words(enum agx_chip chip)
{
   return agx_chip_has_cap(chip, AGX_CAP_VARYING_OUTPUT_128) ? 125 : 124;
}

static inline unsigned
agx_chip_max_uvs_words(enum agx_chip chip)
{
   return agx_chip_has_cap(chip, AGX_CAP_VARYING_OUTPUT_128) ? 139 : 128;
}
