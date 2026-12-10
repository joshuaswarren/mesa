/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_sampler.h"

#include <math.h>

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_image.h"
#include "hk_native_sampler.h"
#include "hk_physical_device.h"

#include "vk_format.h"
#include "vk_sampler.h"

#include "util/u_atomic.h"

#include "asahi/genxml/agx_pack.h"

static inline uint32_t
translate_address_mode(VkSamplerAddressMode addr_mode)
{
#define MODE(VK, AGX_) [VK_SAMPLER_ADDRESS_MODE_##VK] = AGX_WRAP_##AGX_
   static const uint8_t translate[] = {
      MODE(REPEAT, REPEAT),
      MODE(MIRRORED_REPEAT, MIRRORED_REPEAT),
      MODE(CLAMP_TO_EDGE, CLAMP_TO_EDGE),
      MODE(CLAMP_TO_BORDER, CLAMP_TO_BORDER),
      MODE(MIRROR_CLAMP_TO_EDGE, MIRRORED_CLAMP_TO_EDGE),
   };
#undef MODE

   assert(addr_mode < ARRAY_SIZE(translate));
   return translate[addr_mode];
}

static uint32_t
translate_texsamp_compare_op(VkCompareOp op)
{
#define OP(VK, AGX_) [VK_COMPARE_OP_##VK] = AGX_COMPARE_FUNC_##AGX_
   static const uint8_t translate[] = {
      OP(NEVER, NEVER),
      OP(LESS, LESS),
      OP(EQUAL, EQUAL),
      OP(LESS_OR_EQUAL, LEQUAL),
      OP(GREATER, GREATER),
      OP(NOT_EQUAL, NOT_EQUAL),
      OP(GREATER_OR_EQUAL, GEQUAL),
      OP(ALWAYS, ALWAYS),
   };
#undef OP

   assert(op < ARRAY_SIZE(translate));
   return translate[op];
}

static enum agx_filter
translate_filter(VkFilter filter)
{
   static_assert((enum agx_filter)VK_FILTER_NEAREST == AGX_FILTER_NEAREST);
   static_assert((enum agx_filter)VK_FILTER_LINEAR == AGX_FILTER_LINEAR);

   return (enum agx_filter)filter;
}

static enum agx_mip_filter
translate_mipfilter(VkSamplerMipmapMode mode)
{
   switch (mode) {
   case VK_SAMPLER_MIPMAP_MODE_NEAREST:
      return AGX_MIP_FILTER_NEAREST;

   case VK_SAMPLER_MIPMAP_MODE_LINEAR:
      return AGX_MIP_FILTER_LINEAR;

   default:
      UNREACHABLE("Invalid filter");
   }
}

static bool
uses_border(const VkSamplerCreateInfo *info)
{
   return info->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
          info->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
}

static enum agx_border_colour
is_border_color_custom(VkBorderColor color, bool workaround_rgba4,
                       bool int_border_custom)
{
   switch (color) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      /* We may need to workaround RGBA4 UNORM issues with opaque black. This
       * only affects float opaque black, there are no pure integer RGBA4
       * formats to worry about.
       */
      return workaround_rgba4;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
      /* Native scaled views sample a normalized twin and rescale in the
       * shader; hardware opaque white would rescale to the format maximum
       * instead of integer 1
       * (pipeline.*.sampler.*.a2r10g10b10_uscaled_pack32.*clamp_to_border*),
       * so emulate integer borders like custom borders.
       */
      return int_border_custom;

   case VK_BORDER_COLOR_INT_CUSTOM_EXT:
   case VK_BORDER_COLOR_FLOAT_CUSTOM_EXT:
      return true;

   default:
      return false;
   }
}

/* Translate an American VkBorderColor into a Canadian agx_border_colour */
static enum agx_border_colour
translate_border_color(VkBorderColor color, bool custom_to_1,
                       bool workaround_rgba4, bool int_border_custom)
{
   if (is_border_color_custom(color, workaround_rgba4, int_border_custom)) {
      return custom_to_1 ? AGX_BORDER_COLOUR_OPAQUE_WHITE
                         : AGX_BORDER_COLOUR_TRANSPARENT_BLACK;
   }

   switch (color) {
   case VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK:
   case VK_BORDER_COLOR_INT_TRANSPARENT_BLACK:
      return AGX_BORDER_COLOUR_TRANSPARENT_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      return AGX_BORDER_COLOUR_OPAQUE_BLACK;

   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      return AGX_BORDER_COLOUR_OPAQUE_WHITE;

   default:
      UNREACHABLE("invalid");
   }
}

static enum hk_sampler_reduction_mode
translate_reduction_mode(VkSamplerReductionMode mode)
{
   switch (mode) {
   case VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE:
      return HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;
   case VK_SAMPLER_REDUCTION_MODE_MIN:
      return HK_SAMPLER_REDUCTION_MINIMUM;
   case VK_SAMPLER_REDUCTION_MODE_MAX:
      return HK_SAMPLER_REDUCTION_MAXIMUM;
   default:
      return (enum hk_sampler_reduction_mode)~0u;
   }
}

static uint32_t
translate_max_anisotropy(bool enable, float max_anisotropy)
{
   if (!enable)
      return 1;
   if (!isfinite(max_anisotropy) || max_anisotropy > 16.0f)
      return 0;
   if (max_anisotropy <= 1.0f)
      return 1;
   return util_next_power_of_two((unsigned)max_anisotropy);
}

static bool
pack_sampler(const struct hk_physical_device *pdev,
             const struct VkSamplerCreateInfo *info, bool custom_to_1,
             bool workaround_rgba4, bool int_border_custom,
             VkSamplerReductionMode reduction_mode,
             struct hk_native_sampler_descriptor *out)
{
   const struct hk_native_sampler_state state = {
      .minimum_lod = info->minLod,
      .maximum_lod = info->maxLod,
      .lod_bias = info->mipLodBias,
      .maximum_anisotropy =
         translate_max_anisotropy(info->anisotropyEnable, info->maxAnisotropy),
      .magnify = translate_filter(info->magFilter),
      .minify = translate_filter(info->minFilter),
      .mip_filter =
         (info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
          info->minLod == 0.0f && info->maxLod == 0.0f &&
          info->mipLodBias == 0.0f)
            ? AGX_MIP_FILTER_NONE
            : translate_mipfilter(info->mipmapMode),
      .wrap_s = translate_address_mode(info->addressModeU),
      .wrap_t = translate_address_mode(info->addressModeV),
      .wrap_r = translate_address_mode(info->addressModeW),
      .compare_func = info->compareEnable
                         ? translate_texsamp_compare_op(info->compareOp)
                         : AGX_COMPARE_FUNC_LEQUAL,
      .border_colour =
         uses_border(info)
            ? translate_border_color(info->borderColor, custom_to_1,
                                     workaround_rgba4, int_border_custom)
            : AGX_BORDER_COLOUR_TRANSPARENT_BLACK,
      .reduction_mode = translate_reduction_mode(reduction_mode),
      .pixel_coordinates = info->unnormalizedCoordinates,
      .compare_enable = info->compareEnable,
      .seamful_cube_maps =
         info->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT,
   };

   /* A point sampler reads one texel, so min and max reduce to that texel. */
   struct hk_native_sampler_state point_state = state;
   if (info->magFilter == VK_FILTER_NEAREST &&
       info->minFilter == VK_FILTER_NEAREST &&
       info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST &&
       !info->anisotropyEnable && !info->compareEnable)
      point_state.reduction_mode = HK_SAMPLER_REDUCTION_WEIGHTED_AVERAGE;

   return hk_pack_native_sampler(pdev->dev.chip, out, &point_state);
}

/* hk_pack_native_sampler() only reports success, so print the full sampler
 * state when the chip's packer refuses one. */
static VkResult
hk_sampler_pack_error(struct hk_device *dev, const VkSamplerCreateInfo *info,
                      VkSamplerReductionMode reduction, const char *which)
{
   return vk_errorf(
      dev, VK_ERROR_FEATURE_NOT_PRESENT,
      "%s cannot pack a sampler (%s): mag=%u min=%u mip=%u wrap=%u/%u/%u "
      "aniso=%u/%f lod=%f..%f bias=%f compare=%u/%u border=%u reduction=%u "
      "unnorm=%u flags=0x%x",
      agx_chip_name(dev->dev.chip), which, info->magFilter, info->minFilter,
      info->mipmapMode, info->addressModeU, info->addressModeV,
      info->addressModeW, info->anisotropyEnable, info->maxAnisotropy,
      info->minLod, info->maxLod, info->mipLodBias, info->compareEnable,
      info->compareOp, info->borderColor, reduction,
      info->unnormalizedCoordinates, info->flags);
}

/* A heap sampler at its captured index when the sampler replays
 * (VK_EXT_descriptor_buffer), else shared or new. */
static VkResult
hk_sampler_add(struct hk_device *dev, const struct hk_sampler_capture *replay,
               bool capture, unsigned plane, bool unbiased,
               const struct hk_native_sampler_descriptor *desc,
               struct hk_rc_sampler **out)
{
   if (replay) {
      const uint16_t index =
         unbiased ? replay->unbiased[plane] : replay->hw[plane];
      if (!index)
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      return hk_sampler_heap_add_at(dev, desc, index - 1, out);
   }
   if (capture)
      return hk_sampler_heap_add_capture(dev, desc, out);
   return hk_sampler_heap_add(dev, desc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateSampler(VkDevice device,
                 const VkSamplerCreateInfo *info /* pCreateInfo */,
                 const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!info || !pSampler)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_sampler *sampler;
   VkResult result;

   VkSamplerCreateInfo d3d_info;
   const float api_mip_lod_bias = info->mipLodBias;
   const bool d3d_nearest_mip =
      hk_physical_device_instance(pdev)->drirc.misc.d3d_nearest_mip &&
      info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST;
   if (d3d_nearest_mip) {
      d3d_info = *info;
      d3d_info.mipLodBias += HK_D3D_NEAREST_MIP_BIAS;
      info = &d3d_info;
   }

   sampler = vk_sampler_create(&dev->vk, info, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   const VkSamplerReductionMode reduction_mode = sampler->vk.reduction_mode;

   const VkOpaqueCaptureDescriptorDataCreateInfoEXT *replay_info =
      (info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)
         ? vk_find_struct_const(info->pNext,
                                OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT)
         : NULL;
   struct hk_sampler_capture replay_data;
   if (replay_info) {
      if (!replay_info->opaqueCaptureDescriptorData) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      }
      memcpy(&replay_data, replay_info->opaqueCaptureDescriptorData,
             sizeof(replay_data));
   }
   const struct hk_sampler_capture *replay = replay_info ? &replay_data : NULL;
   const bool capture =
      info->flags & VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;

   sampler->min_filter = info->minFilter;
   sampler->mag_filter = info->magFilter;
   sampler->mip_lod_bias = info->mipLodBias;
   /* With nearest-mip filtering and zero API bias, hk_d3d_nearest_mip's +1/64
    * moves explicit level 0 to +1/64. Under any sampler [minLod, maxLod] and
    * view minLod clamp, both clamp either to the same value or into [0, 1/64],
    * which always selects mip level 0. When magnification and minification
    * share one isotropic, non-comparison, normalized, weighted-average filter
    * without YCbCr conversion, sampling at 0 and +1/64 is identical. */
   sampler->d3d_nearest_mip_noop_at_zero =
      d3d_nearest_mip && api_mip_lod_bias == 0.0f &&
      info->magFilter == info->minFilter &&
      !info->anisotropyEnable &&
      !info->compareEnable &&
      !info->unnormalizedCoordinates &&
      sampler->vk.ycbcr_conversion == NULL &&
      sampler->vk.reduction_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
   if (sampler->vk.ycbcr_conversion) {
      sampler->ycbcr = sampler->vk.ycbcr_conversion->state;
      /* Packed 4:2:2 views on native AGX3 and M5 are backed by plain RGBA word
       * textures (see hk_image_view.c) and lowered via lower_ycbcr_explicit() /
       * lower_packed_ycbcr_center(), since nir_vk_lower_ycbcr_tex() skips
       * packed formats. Keep this internal lowering flag enabled regardless of
       * advertised CHROMA_RECONSTRUCTION_EXPLICIT format features.
       */
      if (agx_chip_has_packed_ycbcr(dev->dev.chip) &&
          hk_packed_ycbcr_bits(sampler->ycbcr.format))
         sampler->ycbcr.force_explicit_reconstruction = true;
      /* Explicit nearest chroma maps luma (i,j) to (i/2,j/2), independent
       * of chroma location. Linear reconstruction retains the offset. */
      if (sampler->ycbcr.force_explicit_reconstruction &&
          sampler->ycbcr.chroma_filter == VK_FILTER_NEAREST)
         sampler->ycbcr.chroma_reconstruction = false;
   }

   /* Hardware probe on M4 Pro (G16S/G17P) confirms native
    * AGX_BORDER_COLOUR_OPAQUE_BLACK still returns (1,0,0,0) on R4G4B4A4_UNORM
    * and (0,0,1,0) on B4G4R4A4_UNORM, so workaround_rgba4 stays required.
    * Native INT_OPAQUE_BLACK/WHITE returns exact integer borders on all
    * UINT/SINT formats, so int_border_custom is only needed when scaled image
    * formats are sampleable. */
   bool workaround_rgba4 = dev->vk.enabled_features.customBorderColors ||
                           agx_chip_native_agx3(dev->dev.chip);
   bool int_border_custom = pdev->scaled_sampling;
   bool custom_border =
      uses_border(info) &&
      is_border_color_custom(info->borderColor, workaround_rgba4,
                             int_border_custom);

   /* Shaders compiled from now on emulate the border colour, and shaders
    * compiled before switch to their emulating twins when bound or drawn
    * with. Publish before the sampler can reach a descriptor. */
   if (custom_border && !HK_PERF(dev, NOBORDER) &&
       !p_atomic_read(&pdev->border_emulation) &&
       p_atomic_cmpxchg(&pdev->border_emulation, 0, 1) == 0)
      hk_border_emulation_remember(pdev);

   /* Sanity check the noborder setting. There's no way to recover from it being
    * wrong but at least we can make noise to lint for errors in the driconf.
    */
   static bool warned_custom_border = false;
   if (HK_PERF(dev, NOBORDER) && custom_border && !warned_custom_border) {
      fprintf(stderr, "custom border colour used, but emulation is disabled\n");
      fprintf(stderr, "border %u\n", info->borderColor);
      fprintf(stderr, "unnorm %X\n", info->unnormalizedCoordinates);
      fprintf(stderr, "compare %X\n", info->compareEnable);
      fprintf(stderr, "value: %X, %X, %X, %X\n",
              sampler->vk.border_color_value.uint32[0],
              sampler->vk.border_color_value.uint32[1],
              sampler->vk.border_color_value.uint32[2],
              sampler->vk.border_color_value.uint32[3]);
      fprintf(stderr, "wraps: %X, %X, %X\n", info->addressModeU,
              info->addressModeV, info->addressModeW);
      warned_custom_border = true;
   }

   struct hk_native_sampler_descriptor samp;
   if (!pack_sampler(pdev, info, true, workaround_rgba4, int_border_custom,
                     reduction_mode, &samp)) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return hk_sampler_pack_error(dev, info, reduction_mode, "base plane");
   }

   /* Gen4 has no bias field, so shaders fetch it from the descriptor set.
    * G17P explicit-bias samples use the separate full-precision software
    * field, to avoid losing precision when the two biases cancel. */
   sampler->lod_bias_fp16 =
      agx_chip_sampler_generation(pdev->dev.chip) ==
            AGX_SAMPLER_GENERATION_GEN4
         ? _mesa_float_to_half(info->mipLodBias)
         : _mesa_float_to_half(0.0f);

   result = hk_sampler_add(dev, replay, capture, sampler->plane_count, false,
                           &samp, &sampler->planes[sampler->plane_count].hw);
   if (result != VK_SUCCESS) {
      hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
      return result;
   }

   sampler->plane_count++;

   /* In order to support CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT, we
    * need multiple sampler planes: at minimum we will need one for luminance
    * (the default), and one for chroma.  Each sampler plane needs its own
    * sampler table entry.  However, sampler table entries are very rare on
    * G13, and each plane would burn one of those. So we make sure to allocate
    * only the minimum amount that we actually need (i.e., either 1 or 2), and
    * then just copy the last sampler plane out as far as we need to fill the
    * number of image planes.
    */
   /* Packed conversion fetches raw words; chroma filtering runs in the
    * shader and does not consume a second sampler/descriptor plane. */
   if (sampler->vk.ycbcr_conversion &&
       !(agx_chip_has_packed_ycbcr(dev->dev.chip) &&
         hk_packed_ycbcr_bits(sampler->ycbcr.format))) {
      assert(!uses_border(info) &&
             "consequence of VUID-VkSamplerCreateInfo-addressModeU-01646");

      const VkFilter chroma_filter =
         sampler->vk.ycbcr_conversion->state.chroma_filter;
      if (info->magFilter != chroma_filter ||
          info->minFilter != chroma_filter) {
         VkSamplerCreateInfo plane2_info = *info;
         plane2_info.magFilter = chroma_filter;
         plane2_info.minFilter = chroma_filter;

         if (!pack_sampler(pdev, &plane2_info, false, workaround_rgba4,
                          int_border_custom, reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return hk_sampler_pack_error(dev, &plane2_info, reduction_mode,
                                         "chroma plane");
         }
         result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                                 false, &samp,
                                 &sampler->planes[sampler->plane_count].hw);

         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler),
                              pAllocator);
            return result;
         }

         sampler->plane_count++;
      }
   } else if (custom_border) {
      /* If the sampler uses custom border colours, we need both clamp-to-1
       * and clamp-to-0 variants. We treat these as planes.
       */
      if (!pack_sampler(pdev, info, false, workaround_rgba4, int_border_custom,
                        reduction_mode, &samp)) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return hk_sampler_pack_error(dev, info, reduction_mode,
                                      "custom border clamp-to-0 plane");
      }
      result = hk_sampler_add(dev, replay, capture, sampler->plane_count,
                              false, &samp,
                              &sampler->planes[sampler->plane_count].hw);

      if (result != VK_SUCCESS) {
         hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
         return result;
      }

      sampler->plane_count++;

      /* We also need to record the border.
       *
       * If there is a border colour component mapping, we need to swizzle with
       * it. Otherwise, we can assume there's nothing to do.
       */
      VkClearColorValue bc = sampler->vk.border_color_value;

      const VkSamplerBorderColorComponentMappingCreateInfoEXT *swiz_info =
         vk_find_struct_const(
            info->pNext,
            SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT);

      /* Descriptor generation 9 applies the image view's component mapping
       * to the border when the descriptor is written or sampled (see
       * hk_border_swizzle_word()), and the mapping given here must match
       * the view's, so swizzling here as well would apply it twice. */
      if (swiz_info &&
          !agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip)) {
         const bool is_int = vk_border_color_is_int(info->borderColor);
         bc = vk_swizzle_color_value(bc, swiz_info->components, is_int);
      }

      sampler->custom_border = bc;
      sampler->has_border = true;
      sampler->border_is_int = vk_border_color_is_int(info->borderColor);
   }

   if (agx_chip_sampler_has_lod_bias(pdev->dev.chip) &&
       info->mipLodBias != 0.0f) {
      VkSamplerCreateInfo unbiased_info = *info;
      unbiased_info.mipLodBias = 0.0f;

      for (unsigned plane = 0; plane < sampler->plane_count; ++plane) {
         if (plane && sampler->vk.ycbcr_conversion) {
            unbiased_info.minFilter = unbiased_info.magFilter =
               sampler->vk.ycbcr_conversion->state.chroma_filter;
         }

         if (!pack_sampler(pdev, &unbiased_info, plane == 0,
                           workaround_rgba4, int_border_custom,
                           reduction_mode, &samp)) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return hk_sampler_pack_error(dev, &unbiased_info, reduction_mode,
                                         "unbiased plane");
         }

         result = hk_sampler_add(dev, replay, capture, plane, true, &samp,
                                 &sampler->planes[plane].unbiased);
         if (result != VK_SUCCESS) {
            hk_DestroySampler(device, hk_sampler_to_handle(sampler), pAllocator);
            return result;
         }
      }
   }

   *pSampler = hk_sampler_to_handle(sampler);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroySampler(VkDevice device, VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_sampler, sampler, _sampler);

   if (!sampler)
      return;

   for (uint8_t plane = 0; plane < sampler->plane_count; plane++) {
      hk_sampler_heap_remove(dev, sampler->planes[plane].hw);
      if (sampler->planes[plane].unbiased)
         hk_sampler_heap_remove(dev, sampler->planes[plane].unbiased);
   }

   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSamplerOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!pInfo || !pData)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   VK_FROM_HANDLE(hk_sampler, sampler, pInfo->sampler);
   if (!sampler)
      return vk_error(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   struct hk_sampler_capture capture = {0};
   for (unsigned p = 0; p < sampler->plane_count; ++p) {
      if (sampler->planes[p].hw)
         capture.hw[p] = sampler->planes[p].hw->index + 1;
      if (sampler->planes[p].unbiased)
         capture.unbiased[p] = sampler->planes[p].unbiased->index + 1;
   }
   memcpy(pData, &capture, sizeof(capture));
   return VK_SUCCESS;
}
