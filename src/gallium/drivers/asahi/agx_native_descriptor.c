/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_native_descriptor.h"

#include "asahi/genxml/agx_pack.h"
#include "asahi/lib/agx_pbe_agx3_core.h"

#include <string.h>

bool
agx_gallium_classify_standard_border(const uint32_t color[4], bool integer,
                                     enum agx_border_colour *out)
{
   if (!color || !out)
      return false;

   bool rgb_zero = true, rgba_one = true;
   for (unsigned i = 0; i < 4; ++i) {
      union {
         uint32_t u;
         float f;
      } value = {.u = color[i]};
      const bool zero = integer ? color[i] == 0 : value.f == 0.0f;
      const bool one = integer ? color[i] == 1 : value.f == 1.0f;
      rgb_zero &= i == 3 || zero;
      rgba_one &= one;
   }

   union {
      uint32_t u;
      float f;
   } alpha = {.u = color[3]};
   const bool alpha_zero = integer ? color[3] == 0 : alpha.f == 0.0f;
   const bool alpha_one = integer ? color[3] == 1 : alpha.f == 1.0f;

   if (rgb_zero && alpha_zero) {
      *out = AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   } else if (rgb_zero && alpha_one) {
      *out = AGX_BORDER_COLOUR_OPAQUE_BLACK;
   } else if (rgba_one) {
      *out = AGX_BORDER_COLOUR_OPAQUE_WHITE;
   } else {
      return false;
   }

   return true;
}

bool
agx_gallium_g17p_sampler_handle(enum agx_chip chip, unsigned api_sampler,
                                uint16_t *native_handle)
{
   if (!agx_chip_agx3_path(chip) ||
       api_sampler >= AGX_GALLIUM_G17P_API_SAMPLERS || !native_handle)
      return false;

   *native_handle = api_sampler + 1;
   return true;
}

bool
agx_gallium_g17p_custom_border_handle(enum agx_chip chip, unsigned api_sampler,
                                      uint16_t *native_handle)
{
   if (!agx_chip_agx3_path(chip) ||
       api_sampler >= AGX_GALLIUM_G17P_API_SAMPLERS || !native_handle)
      return false;

   *native_handle = AGX_GALLIUM_G17P_CUSTOM_BORDER_BASE + api_sampler;
   return true;
}

static bool
agx2_pbe_valid(const struct AGX_PBE *legacy)
{
   return (uint32_t)legacy->dimension <= 0xfu &&
          (uint32_t)legacy->layout <= 0x3u &&
          (uint32_t)legacy->channels <= 0x7fu &&
          (uint32_t)legacy->type <= 0x7u &&
          (uint32_t)legacy->swizzle_r <= 0x3u &&
          (uint32_t)legacy->swizzle_g <= 0x3u &&
          (uint32_t)legacy->swizzle_b <= 0x3u &&
          (uint32_t)legacy->swizzle_a <= 0x3u &&
          legacy->width >= 1u && legacy->width <= 0x4000u &&
          legacy->height >= 1u && legacy->height <= 0x4000u &&
          (uint32_t)legacy->samples <= 0x1u &&
          (uint32_t)legacy->mode <= 0x3u &&
          !(legacy->buffer & 0xfu) &&
          (legacy->buffer >> 4) < (UINT64_C(1) << 36) &&
          legacy->level <= 0xfu &&
          legacy->levels >= 1u && legacy->levels <= 0x10u &&
          legacy->layers >= 1u && legacy->layers <= 0x4000u &&
          legacy->stride < 0x200000u &&
          !(legacy->acceleration_buffer & 0xfu) &&
          legacy->depth_linear >= 1u && legacy->depth_linear <= 0x800u &&
          !(legacy->layer_stride_linear & 0x7fu) &&
          legacy->layer_stride_linear < UINT64_C(0x400000000) &&
          !(legacy->level_offset_sw & 0x7fu) &&
          (legacy->level_offset_sw >> 7) < UINT64_C(0x8000000) &&
          legacy->aligned_width_msaa_sw < 0x8000u &&
          legacy->sample_count_log2_sw < 0x4u &&
          legacy->tile_width_sw >= 1u && legacy->tile_width_sw <= 0x8000u &&
          (legacy->tile_width_sw & (legacy->tile_width_sw - 1u)) == 0 &&
          legacy->tile_height_sw >= 1u && legacy->tile_height_sw <= 0x8000u &&
          (legacy->tile_height_sw & (legacy->tile_height_sw - 1u)) == 0 &&
          !(legacy->layer_stride_sw & 0x7fu) &&
          (legacy->layer_stride_sw >> 7) < UINT64_C(0x8000000);
}

/* Keep Gallium's narrower pre-refactor native PBE admission gate intact so
 * consolidating texture/sampler/G18G packing into asahi/lib introduces no
 * Gallium PBE behavior changes (widening Gallium's gate to match Borealis is
 * left to its own hardware-verified follow-up). */
bool
agx_gallium_pack_native_pbe(enum agx_descriptor_generation generation,
                            struct agx_gallium_pbe_descriptor *out,
                            const struct AGX_PBE *legacy)
{
   const unsigned descriptor_size = agx_gallium_pbe_descriptor_size(generation);

   if (!out || !descriptor_size)
      return false;

   memset(out, 0, descriptor_size);
   if (!legacy || !agx_gallium_native_pbe_supported(generation))
      return false;

   if (agx_gallium_descriptor_generation_is_agx2(generation)) {
      if (!agx2_pbe_valid(legacy))
         return false;
      AGX_PBE_pack(out->opaque, legacy);
      return true;
   }

   const uint32_t agx3_generation =
      generation == AGX_DESCRIPTOR_GENERATION_9  ? AGX_PBE_AGX3_GENERATION_9
      : generation == AGX_DESCRIPTOR_GENERATION_10 ? AGX_PBE_AGX3_GENERATION_10
                                                   : 0;
   if (!agx3_generation)
      return false;

   const bool gen9 = agx3_generation == AGX_PBE_AGX3_GENERATION_9;
   /* G18G takes agx_gallium_pack_g18_native_pbe(): Gen10 here is M5. */
   const bool gen10 = agx3_generation == AGX_PBE_AGX3_GENERATION_10;
   const uint32_t max_dimension = gen9 ? 16384u : 32768u;
   const bool gen10_layered =
      agx3_generation == AGX_PBE_AGX3_GENERATION_10 &&
      (legacy->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY ||
       legacy->dimension == AGX_TEXTURE_DIMENSION_3D);
   const bool array =
      (gen9 && legacy->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY) ||
      (gen10_layered && legacy->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY);
   const bool array_multisample =
      gen9 && legacy->dimension == AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED;
   const bool three_d =
      (gen9 && legacy->dimension == AGX_TEXTURE_DIMENSION_3D) ||
      (gen10_layered && legacy->dimension == AGX_TEXTURE_DIMENSION_3D);
   const bool layered = array || array_multisample || three_d;
   const bool multisample =
      legacy->dimension == AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED ||
      array_multisample;
   const bool compressed_2d =
      legacy->compressed && (gen9 || gen10) &&
      legacy->dimension == AGX_TEXTURE_DIMENSION_2D &&
      (legacy->layout == AGX_LAYOUT_GPU ||
       legacy->layout == AGX_LAYOUT_INTERCHANGE) && !multisample;
   const bool compressed_2d_ms =
      legacy->compressed && (gen9 || gen10) &&
      legacy->dimension == AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED &&
      legacy->layout == AGX_LAYOUT_GPU;
   const bool compressed_layered =
      legacy->compressed && gen9 && (array || three_d) &&
      legacy->layout == AGX_LAYOUT_GPU &&
      legacy->level == 0 && legacy->levels == 1 && !legacy->unk_mipmapped;
   const bool strided = legacy->layout == AGX_LAYOUT_LINEAR ||
                        legacy->layout == AGX_LAYOUT_INTERCHANGE;

   if ((!layered && !multisample &&
        legacy->dimension != AGX_TEXTURE_DIMENSION_2D) ||
       !legacy->width || legacy->width > max_dimension ||
       !legacy->height || legacy->height > max_dimension ||
       (uint32_t)legacy->channels > 0x7fu ||
       (uint32_t)legacy->type > 5u ||
       (uint32_t)legacy->swizzle_r > 3u ||
       (uint32_t)legacy->swizzle_g > 3u ||
       (uint32_t)legacy->swizzle_b > 3u ||
       (uint32_t)legacy->swizzle_a > 3u ||
       (strided &&
        (legacy->level != 0 || legacy->levels != 1 ||
         legacy->unk_mipmapped || legacy->page_aligned_layers)) ||
       (legacy->level == 0 && legacy->levels == 1 && legacy->unk_mipmapped) ||
       (legacy->layout == AGX_LAYOUT_INTERCHANGE &&
        (!gen9 || layered || multisample || !legacy->compressed)) ||
       (legacy->layout != AGX_LAYOUT_LINEAR &&
        legacy->layout != AGX_LAYOUT_TWIDDLED &&
        legacy->layout != AGX_LAYOUT_GPU &&
        legacy->layout != AGX_LAYOUT_INTERCHANGE) ||
       legacy->unk_52 || legacy->rotate_90 || legacy->flip_vertical ||
       (multisample ? (legacy->samples != AGX_SAMPLE_COUNT_2 &&
                       legacy->samples != AGX_SAMPLE_COUNT_4)
                    : legacy->samples != AGX_SAMPLE_COUNT_2) ||
       (legacy->compressed && !compressed_2d && !compressed_2d_ms &&
        !compressed_layered) ||
       legacy->mode != AGX_IMAGE_MODE_NORMAL ||
       (!layered && legacy->layers != 1) ||
       (multisample && (legacy->layout == AGX_LAYOUT_LINEAR ||
                        legacy->level != 0 || legacy->levels != 1 ||
                        legacy->unk_mipmapped ||
                        ((gen9 || gen10) && legacy->compressed &&
                         !compressed_2d_ms))) ||
       (!gen9 && (legacy->level != 0 || legacy->levels != 1 ||
                  legacy->unk_mipmapped)) ||
       (!(gen9 || gen10) && legacy->srgb) ||
       (legacy->extended != legacy->compressed) ||
       (strided
           ? legacy->stride < 12 || legacy->stride > UINT32_MAX - 4
           : legacy->stride != 0) ||
       (!legacy->compressed && legacy->acceleration_buffer) ||
       legacy->depth_linear != 1 || legacy->layer_stride_linear ||
       legacy->level_offset_sw || legacy->aligned_width_msaa_sw ||
       legacy->sample_count_log2_sw || legacy->tile_width_sw != 1 ||
       legacy->tile_height_sw != 1 || legacy->layer_stride_sw ||
       legacy->buffer_offset_sw)
      return false;

   const struct agx_pbe_agx3_2d_fields fields = {
      .layout = legacy->layout,
      .channels = legacy->channels,
      .type = legacy->type,
      .swizzle_r = legacy->swizzle_r,
      .swizzle_g = legacy->swizzle_g,
      .swizzle_b = legacy->swizzle_b,
      .swizzle_a = legacy->swizzle_a,
      .width = legacy->width,
      .height = legacy->height,
      .buffer = legacy->buffer,
      .compressed = legacy->compressed,
      .acceleration_buffer = legacy->acceleration_buffer,
      .stride_B = strided ? legacy->stride + 4 : 0,
      .page_aligned_layers =
         (legacy->compressed && !layered) ? false : legacy->page_aligned_layers,
      .srgb = legacy->srgb,
   };

   struct agx_pbe_agx3_descriptor packed;
   const unsigned samples = legacy->samples == AGX_SAMPLE_COUNT_4 ? 4u : 2u;
   const bool valid =
      multisample
         ? (array_multisample
               ? agx_pbe_agx3_2d_array_multisample_pack(
                    agx3_generation, &fields, legacy->layers, samples, &packed)
               : agx_pbe_agx3_2d_multisample_pack(agx3_generation, &fields,
                                                  samples, &packed))
      : layered
         ? (array ? agx_pbe_agx3_2d_array_mip_pack(
                       agx3_generation, &fields, legacy->layers, legacy->level,
                       legacy->levels, &packed)
                  : agx_pbe_agx3_3d_mip_pack(agx3_generation, &fields,
                                             legacy->layers, legacy->level,
                                             legacy->levels, &packed))
      : gen9 ? agx_pbe_agx3_2d_mip_pack(agx3_generation, &fields, legacy->level,
                                        legacy->levels, &packed)
             : agx_pbe_agx3_2d_pack(agx3_generation, &fields, &packed);
   if (!valid)
      return false;

   static_assert(sizeof(packed.bytes) == AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE,
                 "the AGX3 PBE descriptor is the AGX3 descriptor stride");
   memcpy(out->opaque, packed.bytes, sizeof(packed.bytes));
   return true;
}
