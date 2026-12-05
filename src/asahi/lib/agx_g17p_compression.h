/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "drm-uapi/drm_fourcc.h"
#include "util/format/u_formats.h"
#include "agx_chip_caps.h"

#include <stdbool.h>
#include <stdint.h>

/* Colour formats whose G17P images Gallium may allocate losslessly
 * compressed.
 *
 * These are the pipe formats of Honeykrisp's G17P colour policy
 * (hk_g17p_compression_color_format()) plus the X variants GL renders to.
 * An X variant has the same AIL channel class, type and tilebuffer format as
 * its A variant, so its PBE and texture descriptors differ only in swizzle,
 * and compression is a property of the channel class. The compressed packets
 * themselves are the shared Gen9 ones (agx_pbe_agx3_core.c), pinned against
 * native bytes by test-hk-native-descriptor.c.
 *
 * Every format here has a tilebuffer footprint of at most 8 bytes per
 * sample, and none has a different store class (R11G11B10 and RGB9E5 are
 * stored as R32_UINT words). At 1x, with at most seven other render targets
 * of at most 16 bytes, a G17P tilebuffer (120 bytes per sample) never spills
 * one of these; test-tilebuffer.cpp checks both properties at 1x. At 2x/4x
 * MSAA, wide MRT framebuffers (such as 5x RGBA16F at 4x) can exceed the
 * tilebuffer byte budget and spill, so Gallium pre-decompresses spilling
 * private targets via agx_decompress() in agx_set_framebuffer_state() rather
 * than relying on AGX2-only in-place decompression.
 */
static inline bool
agx_g17p_compression_color_format(enum pipe_format format)
{
   switch (format) {
   /* 1 byte */
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
   /* 2 bytes */
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
   /* 4 bytes */
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_SNORM:
   case PIPE_FORMAT_R8G8B8X8_UINT:
   case PIPE_FORMAT_R8G8B8X8_SINT:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10X2_UNORM:
   case PIPE_FORMAT_B10G10R10X2_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   /* 8 bytes */
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_UINT:
   case PIPE_FORMAT_R16G16B16X16_SINT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:
      return true;
   default:
      return false;
   }
}

/* 16-byte RGBA32 colour formats that G17P may allocate losslessly compressed
 * on single-sample, single-layer 2D images (including mip chains).
 *
 * Kept separate from agx_g17p_compression_color_format() because a wide MRT
 * framebuffer (e.g. eight 16-byte targets = 128 bytes > G17P's 120-byte
 * tilebuffer sample budget) spills the tail attachment; Gallium handles that
 * by pre-decompressing spilling private targets via agx_decompress() in
 * agx_set_framebuffer_state(). Multisample 16-byte targets stay uncompressed.
 */
static inline bool
agx_g17p_compression_color_format_16b(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32X32_FLOAT:
   case PIPE_FORMAT_R32G32B32X32_UINT:
   case PIPE_FORMAT_R32G32B32X32_SINT:
      return true;
   default:
      return false;
   }
}

/* Whether a chip enables compressed 2D Interchange
 * (DRM_FORMAT_MOD_APPLE_INTERCHANGE) via AGX_CAP_GEN9_INTERCHANGE, shared
 * between Gallium and Borealis so they cannot drift apart (private Gen9 colour
 * compression is gated separately by agx_chip_gen9_color_compression(), and
 * Gen9 2D depth compression by AGX_CAP_GEN9_2D_COMPRESSION). Which modifiers
 * the display accepts comes from the display's own modifier list.
 */
static inline bool
agx_chip_supports_interchange(enum agx_chip chip)
{
   return agx_chip_has_cap(chip, AGX_CAP_GEN9_INTERCHANGE);
}

/* The plain 32-bit 8-bit and 10-bit RGB/RGBA formats an Interchange image
 * may have (4-byte texels matching ail_initialize_interchange()). */
static inline bool
agx_interchange_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10X2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10X2_UNORM:
      return true;
   default:
      return false;
   }
}

/* The one rule for advertising and choosing Interchange: GPU capability
 * plus format. Modifier queries and agx_interchange_allowed() share it, so
 * other chips and formats see the modifier list they always did. */
static inline bool
agx_interchange_modifier_supported(enum agx_chip chip, enum pipe_format format)
{
   return agx_chip_supports_interchange(chip) &&
          agx_interchange_format(format);
}

static inline bool
agx_dmabuf_modifier_supported(enum agx_chip chip, bool nocompress,
                              uint64_t modifier, enum pipe_format format)
{
   if (modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE)
      return !nocompress && agx_interchange_modifier_supported(chip, format);

   return modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED ||
          modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED ||
          modifier == DRM_FORMAT_MOD_LINEAR;
}
