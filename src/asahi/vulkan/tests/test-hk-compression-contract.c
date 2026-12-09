/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#undef NDEBUG
#include <assert.h>
#include <stdlib.h>

#include "asahi/lib/agx_chip_caps.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "vk_alloc.h"
#include "hk_g17p_compression.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_native_descriptor.h"
#include "hk_physical_device.h"

static bool
format_list_has_interchange(struct hk_physical_device *pdev, VkFormat format,
                            VkFormatFeatureFlags2 *features_out)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkDrmFormatModifierPropertiesEXT mods1[8];
   VkDrmFormatModifierPropertiesListEXT list1 = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mods1),
      .pDrmFormatModifierProperties = mods1,
   };
   VkDrmFormatModifierProperties2EXT mods2[8];
   VkDrmFormatModifierPropertiesList2EXT list2 = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
      .pNext = &list1,
      .drmFormatModifierCount = ARRAY_SIZE(mods2),
      .pDrmFormatModifierProperties = mods2,
   };
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &list2,
   };
   hk_GetPhysicalDeviceFormatProperties2(handle, format, &props);
   assert(list1.drmFormatModifierCount == list2.drmFormatModifierCount);

   bool found = false;
   for (uint32_t i = 0; i < list2.drmFormatModifierCount; ++i) {
      assert(mods1[i].drmFormatModifier == mods2[i].drmFormatModifier);
      assert(mods1[i].drmFormatModifierPlaneCount ==
             mods2[i].drmFormatModifierPlaneCount);
      if (mods2[i].drmFormatModifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE) {
         assert(!found);
         assert(mods2[i].drmFormatModifierPlaneCount == 1);
         found = true;
         if (features_out)
            *features_out = mods2[i].drmFormatModifierTilingFeatures;
      }
   }
   return found;
}

static void
check_interchange_modifiers(struct hk_physical_device *pdev)
{
   static const VkFormat supported[] = {
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
   };
   static const VkFormat unsupported[] = {
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_A2R10G10B10_UINT_PACK32,
      VK_FORMAT_A2B10G10R10_UINT_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_D32_SFLOAT,
   };

   const bool want_ix =
      agx_chip_has_cap(pdev->dev.chip, AGX_CAP_GEN9_INTERCHANGE) &&
      !(pdev->dev.debug & AGX_DBG_NOCOMPRESS) &&
      !agx_compute_only(&pdev->dev);
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);

   for (unsigned i = 0; i < ARRAY_SIZE(supported); ++i) {
      assert(hk_interchange_format(&pdev->dev, supported[i]) == want_ix);

      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_interchange(pdev, supported[i], &feats) ==
             want_ix);
      if (want_ix) {
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT);
         assert(!(feats & (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
      }

      VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkPhysicalDeviceImageFormatInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &mod_info,
         .format = supported[i],
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImageFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      VkResult res =
         hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props);
      if (want_ix) {
         assert(res == VK_SUCCESS);
         assert(props.imageFormatProperties.maxMipLevels == 1);
         assert(props.imageFormatProperties.maxArrayLayers == 1);
         assert(props.imageFormatProperties.sampleCounts ==
                VK_SAMPLE_COUNT_1_BIT);
      } else {
         assert(res == VK_ERROR_FORMAT_NOT_SUPPORTED);
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(unsupported); ++i) {
      assert(!hk_interchange_format(&pdev->dev, unsupported[i]));
      assert(!format_list_has_interchange(pdev, unsupported[i], NULL));

      VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      };
      VkPhysicalDeviceImageFormatInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &mod_info,
         .format = unsupported[i],
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImageFormatProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      };
      assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
             VK_ERROR_FORMAT_NOT_SUPPORTED);
   }
}

static bool
query_feedback_disables_color_compression(struct hk_physical_device *pdev)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   const VkImageUsageFlags base_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;

   VkHostImageCopyDevicePerformanceQueryEXT plain_hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &plain_hic,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = base_usage,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);

   VkHostImageCopyDevicePerformanceQueryEXT feedback_hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   props.pNext = &feedback_hic;
   info.usage = base_usage | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);

   /* Colour images with ATTACHMENT_FEEDBACK_LOOP_BIT_EXT always stay plain. */
   assert(feedback_hic.identicalMemoryLayout == VK_TRUE);
   assert(feedback_hic.optimalDeviceAccess == VK_TRUE);

   return !plain_hic.identicalMemoryLayout &&
          feedback_hic.identicalMemoryLayout;
}

static void
check_r11g11b10_eot_class(const struct agx_device *dev)
{
   const bool own_class = agx_chip_native_agx3(dev->chip);
   assert(hk_eot_r11g11b10_own_class(dev) == own_class);

   const enum pipe_format pbe =
      hk_eot_pbe_format(dev, PIPE_FORMAT_R11G11B10_FLOAT);
   const enum pipe_format key =
      hk_eot_key_format(dev, PIPE_FORMAT_R11G11B10_FLOAT);
   if (own_class) {
      assert(pbe == PIPE_FORMAT_R11G11B10_FLOAT);
      assert(key == PIPE_FORMAT_R10G10B10A2_UNORM);
   } else if (agx_chip_g17_m5(dev->chip)) {
      assert(pbe == PIPE_FORMAT_R11G11B10_FLOAT);
      assert(key == PIPE_FORMAT_R11G11B10_FLOAT);
   } else {
      assert(pbe == PIPE_FORMAT_R32_UINT);
      assert(key == PIPE_FORMAT_R11G11B10_FLOAT);
   }
}

static bool
query_hic_detects_compression(struct hk_physical_device *pdev, VkFormat format,
                              VkImageCreateFlags flags,
                              VkImageUsageFlags usage)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkHostImageCopyDevicePerformanceQueryEXT hic = {
      .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_COPY_DEVICE_PERFORMANCE_QUERY_EXT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &hic,
   };
   VkPhysicalDeviceImageFormatInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .flags = flags,
      .format = format,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage | VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(handle, &info, &props) ==
          VK_SUCCESS);
   assert(hic.identicalMemoryLayout == hic.optimalDeviceAccess);
   return !hic.identicalMemoryLayout;
}

static bool
format_list_has_modifier(struct hk_physical_device *pdev, VkFormat format,
                         uint64_t modifier,
                         VkFormatFeatureFlags2 *features_out)
{
   VkPhysicalDevice handle = hk_physical_device_to_handle(pdev);
   VkDrmFormatModifierProperties2EXT mods[8];
   VkDrmFormatModifierPropertiesList2EXT list = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mods),
      .pDrmFormatModifierProperties = mods,
   };
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &list,
   };
   hk_GetPhysicalDeviceFormatProperties2(handle, format, &props);
   for (uint32_t i = 0; i < list.drmFormatModifierCount; ++i) {
      if (mods[i].drmFormatModifier == modifier) {
         if (features_out)
            *features_out = mods[i].drmFormatModifierTilingFeatures;
         return true;
      }
   }
   return false;
}

static void
check_hal200_format_and_modifier_contracts(struct hk_physical_device *pdev)
{
   const enum agx_chip chip = pdev->dev.chip;
   const bool nocompress = (pdev->dev.debug & AGX_DBG_NOCOMPRESS) != 0;
   const bool gen9 = !nocompress && agx_chip_native_agx3(chip);
   const bool m5 = !nocompress && agx_chip_g17_m5(chip);
   const VkImageUsageFlags color_rt =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageUsageFlags depth_rt =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

   /* 16-byte rgba32f colour compresses on native AGX3B/Gen9 and on
    * single-layer 2D M5 (hk_m5_color_compression_eligible); its cube form
    * compresses on Gen9 alone (M5 rejects 16B cube-compat). 1-8B
    * cube-compatible colour compresses on Gen9 and M5. */
   assert(query_hic_detects_compression(pdev, VK_FORMAT_R32G32B32A32_SFLOAT, 0,
                                        color_rt) == (gen9 || m5));
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_R32G32B32A32_SFLOAT,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, color_rt) == gen9);
   assert(query_hic_detects_compression(
             pdev, VK_FORMAT_R8G8B8A8_UNORM,
             VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, color_rt) ==
          (gen9 || m5));

   assert(query_hic_detects_compression(pdev, VK_FORMAT_R8G8B8A8_UNORM, 0,
                                        VK_IMAGE_USAGE_SAMPLED_BIT) ==
          (gen9 || m5));

   /* Single-sample depth (d32f, d32s8) compresses across Gen9 and M5. */
   assert(query_hic_detects_compression(pdev, VK_FORMAT_D32_SFLOAT, 0,
                                        depth_rt) == (gen9 || m5));
   assert(query_hic_detects_compression(pdev, VK_FORMAT_D32_SFLOAT_S8_UINT, 0,
                                        depth_rt) == (gen9 || m5));

   /* DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED advertisement and feature
    * stripping follow hk_chip_shared_compression_supported() across HAL200
    * (G16G/G17P) and M5. On M5, Gen10 compressed storage PBE retains
    * non-atomic storage features for hk_m5_shared_storage_compression_format()
    * while stripping storage on unsupported/atomic formats and all non-M5
    * chips. */
   const bool want_shared =
      !nocompress && hk_chip_shared_compression_supported(chip);
   const bool want_m5_storage =
      want_shared && hk_chip_supports_compressed_storage_pbe(chip);
   const VkFormatFeatureFlags2 storage_feats =
      VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
      VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   static const VkFormat m5_shared_storage_formats[] = {
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
      VK_FORMAT_R16G16B16A16_SFLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(m5_shared_storage_formats); ++i) {
      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_modifier(pdev, m5_shared_storage_formats[i],
                                      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                      &feats) == want_shared);
      if (want_shared) {
         assert(feats & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT);
         assert(feats & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);
         assert(!(feats & (VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
         if (want_m5_storage)
            assert((feats & storage_feats) == storage_feats);
         else
            assert(!(feats & storage_feats));
      }
   }
   static const VkFormat non_storage_shared_formats[] = {
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,
      VK_FORMAT_R32_SFLOAT,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R8G8B8A8_SNORM,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(non_storage_shared_formats); ++i) {
      VkFormatFeatureFlags2 feats = 0;
      assert(format_list_has_modifier(pdev, non_storage_shared_formats[i],
                                      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                      &feats) == want_shared);
      if (want_shared) {
         assert(!(feats & (storage_feats |
                           VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT |
                           VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT)));
      }
   }
   assert(!format_list_has_modifier(pdev, VK_FORMAT_R32G32B32A32_SFLOAT,
                                    DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
                                    NULL));
}

static void
check_m5_layered_storage_compression(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   const bool expect_m5 = hk_chip_supports_compressed_storage_pbe(dev->dev.chip);

   /* 512x512 and 128x128 6-face B10G11R11_UFLOAT_PACK32 storage cubemaps
    * (single-level, page-aligned layers) compress on M5 and stay plain on
    * HAL200/non-M5 parts. */
   const uint32_t cube_sizes[] = { 512, 128 };
   for (unsigned i = 0; i < ARRAY_SIZE(cube_sizes); ++i) {
      VkImageCreateInfo cube = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT |
                  VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
         .extent = { cube_sizes[i], cube_sizes[i], 1 },
         .mipLevels = 1,
         .arrayLayers = 6,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage image = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &cube, NULL, &image) == VK_SUCCESS);
      struct hk_image *hk_img = hk_image_from_handle(image);
      const struct ail_layout *layout = &hk_img->planes[0].layout;
      assert(layout->compressed == expect_m5);
      if (expect_m5) {
         assert(layout->page_aligned_layers);
         assert(!layout->writeable_image);
         assert(layout->compression_layer_stride_B > 0);
         /* Verify single-face 2D EOT PBE packs cleanly for every face. */
         hk_img->planes[0].addr = UINT64_C(0x4000100000);
         for (unsigned face = 0; face < 6; ++face) {
            struct hk_native_pbe_descriptor eot = {0};
            assert(hk_image_pack_eot_pbe(dev, hk_img, 0, face, &eot));
         }
         /* Verify 2D-array and 3D Gen10 compressed storage PBE descriptors
          * pack cleanly for this layout. */
         struct AGX_PBE pbe = {
            AGX_PBE_header,
            .dimension = agx_chip_m5_layer_operand(dev->dev.chip)
                            ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                            : AGX_TEXTURE_DIMENSION_3D,
            .layout = AGX_LAYOUT_GPU,
            .channels = AGX_CHANNELS_R11G11B10,
            .type = AGX_TEXTURE_TYPE_FLOAT,
            .swizzle_r = AGX_CHANNEL_R,
            .swizzle_g = AGX_CHANNEL_G,
            .swizzle_b = AGX_CHANNEL_B,
            .swizzle_a = AGX_CHANNEL_A,
            .width = layout->width_px,
            .height = layout->height_px,
            .layers = 6,
            .levels = 1,
            .level = 0,
            .buffer = UINT64_C(0x4000100000),
            .page_aligned_layers = layout->page_aligned_layers,
            .compressed = true,
            .extended = true,
            .acceleration_buffer =
               UINT64_C(0x4000100000) + layout->metadata_offset_B,
         };
         struct hk_native_pbe_descriptor packed = {0};
         assert(hk_pack_native_pbe(agx_chip_descriptor_generation(dev->dev.chip),
                                   &packed, &pbe));
      }
      hk_DestroyImage(device, image, NULL);
   }

   /* Negative contracts for layered M5 storage compression:
    *  1. mipLevels > 1 with arrayLayers > 1 (Gen10 3D PBE is single-level only)
    *  2. arrayLayers > HK_M5_STORE_MAX_SLICES (2048)
    *  3. 16-byte formats (R32G32B32A32_SFLOAT)
    *  4. Sub-page layers (< AIL_PAGESIZE, where 2D array uses compact 2 KiB stride) */
   VkImageCreateInfo neg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      .extent = { 128, 128, 1 },
      .mipLevels = 2,
      .arrayLayers = 6,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage image = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   neg.flags = 0;
   neg.mipLevels = 1;
   neg.arrayLayers = HK_M5_STORE_MAX_SLICES + 1;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   neg.arrayLayers = 6;
   neg.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   neg.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
   neg.extent = (VkExtent3D){ 32, 32, 1 }; /* 4096 B < 16384 B AIL_PAGESIZE */
   assert(hk_CreateImage(device, &neg, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   /* M5 R32_SFLOAT storage image compression must turn off whenever any
    * sparseImageFloat32Atomic* feature is enabled (hk_float_image_atomics()). */
   VkImageCreateInfo r32f = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_SFLOAT,
      .extent = { 128, 128, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(hk_CreateImage(device, &r32f, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed == expect_m5);
   hk_DestroyImage(device, image, NULL);

   for (unsigned mode = 0; mode < 3; ++mode) {
      dev->vk.enabled_features.sparseImageFloat32Atomics = (mode == 0);
      dev->vk.enabled_features.sparseImageFloat32AtomicAdd = (mode == 1);
      dev->vk.enabled_features.sparseImageFloat32AtomicMinMax = (mode == 2);
      assert(hk_CreateImage(device, &r32f, NULL, &image) == VK_SUCCESS);
      assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
      hk_DestroyImage(device, image, NULL);
   }
   dev->vk.enabled_features.sparseImageFloat32Atomics = false;
   dev->vk.enabled_features.sparseImageFloat32AtomicAdd = false;
   dev->vk.enabled_features.sparseImageFloat32AtomicMinMax = false;

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_m5_shared_storage_creation(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   const bool m5_storage = hk_chip_supports_compressed_storage_pbe(pdev->dev.chip);
   const uint64_t comp_mod = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
   const uint64_t mod_pair[] = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
   };

   VkPhysicalDeviceImageDrmFormatModifierInfoEXT query_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = comp_mod,
   };
   VkPhysicalDeviceExternalImageFormatInfo query_external = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .pNext = &query_mod,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkPhysicalDeviceImageFormatInfo2 query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &query_external,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   assert((hk_GetPhysicalDeviceImageFormatProperties2(
              hk_physical_device_to_handle(pdev), &query, &props) ==
           VK_SUCCESS) == m5_storage);

   /* Atomic-capable and non-whitelisted formats remain rejected for shared
    * compressed storage even on M5. */
   query.format = VK_FORMAT_R32_UINT;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_ERROR_FORMAT_NOT_SUPPORTED);
   query.format = VK_FORMAT_R8_UNORM;
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_ERROR_FORMAT_NOT_SUPPORTED);

   VkImageDrmFormatModifierListCreateInfoEXT list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = ARRAY_SIZE(mod_pair),
      .pDrmFormatModifiers = mod_pair,
   };
   VkExternalMemoryImageCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &list,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &external,
      .flags = VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = {2560, 1440, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
   };
   VkImage image = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   struct hk_image *hk_img = hk_image_from_handle(image);
   assert(hk_img->vk.drm_format_mod ==
          (m5_storage ? DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED
                      : DRM_FORMAT_MOD_APPLE_GPU_TILED));
   assert(hk_img->planes[0].layout.compressed == m5_storage);
   assert(hk_img->planes[0].layout.writeable_image == !m5_storage);

   if (m5_storage) {
      /* Verify exporter (storage swapchain) and importer (compositor sampled +
       * render target + feedback loop) derive the exact same compressed layout
       * and metadata offset. */
      const struct ail_layout exp_layout = hk_img->planes[0].layout;
      const uint64_t exp_pitch = ail_get_wsi_stride_B(&exp_layout, 0);

      VkSubresourceLayout imp_plane = {.rowPitch = exp_pitch};
      VkImageDrmFormatModifierExplicitCreateInfoEXT import_mod = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = comp_mod,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &imp_plane,
      };
      VkExternalMemoryImageCreateInfo import_ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &import_mod,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      VkImageCreateInfo import_info = info;
      import_info.pNext = &import_ext;
      import_info.flags = 0;
      import_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                          VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
      VkImage imported = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &import_info, NULL, &imported) == VK_SUCCESS);
      const struct ail_layout imp_layout =
         hk_image_from_handle(imported)->planes[0].layout;
      assert(imp_layout.compressed);
      assert(!imp_layout.writeable_image);
      assert(imp_layout.size_B == exp_layout.size_B);
      assert(imp_layout.metadata_offset_B == exp_layout.metadata_offset_B);
      assert(ail_get_wsi_stride_B(&imp_layout, 0) == exp_pitch);
      hk_DestroyImage(device, imported, NULL);

      /* Atomic-capable format with only the compressed modifier must be rejected. */
      VkImageDrmFormatModifierListCreateInfoEXT comp_only = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
         .drmFormatModifierCount = 1,
         .pDrmFormatModifiers = &comp_mod,
      };
      VkExternalMemoryImageCreateInfo atomic_ext = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .pNext = &comp_only,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      };
      VkImageCreateInfo atomic_info = info;
      atomic_info.pNext = &atomic_ext;
      atomic_info.format = VK_FORMAT_R32_UINT;
      VkImage rejected = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &atomic_info, NULL, &rejected) ==
             VK_ERROR_UNKNOWN);
   }
   hk_DestroyImage(device, image, NULL);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

static void
check_image_creation(struct hk_physical_device *pdev)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_instance instance = {0};
   assert(dev);
   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev.chip = pdev->dev.chip;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice device = hk_device_to_handle(dev);

   VkImageStencilUsageCreateInfo stencil = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
      .stencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
   };
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &stencil,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
   };
   VkImage image;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   assert(!hk_image_from_handle(image)->planes[1].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   const bool expect_msaa_color = agx_chip_native_agx3(pdev->dev.chip);
   VkImageCreateInfo msaa_color = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_2_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          expect_msaa_color);
   hk_DestroyImage(device, image, NULL);
   msaa_color.samples = VK_SAMPLE_COUNT_4_BIT;
   msaa_color.arrayLayers = 4;
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed ==
          expect_msaa_color);
   hk_DestroyImage(device, image, NULL);
   msaa_color.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   assert(hk_CreateImage(device, &msaa_color, NULL, &image) == VK_SUCCESS);
   assert(!hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   const uint64_t modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
   VkImageDrmFormatModifierListCreateInfoEXT list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &modifier,
   };
   VkExternalMemoryImageCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &list,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   info.pNext = &external;
   info.format = VK_FORMAT_R8G8B8A8_UNORM;
   info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   info.extent = (VkExtent3D){8, 8, 1};
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_ERROR_UNKNOWN);
   info.extent = (VkExtent3D){64, 64, 1};
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   hk_DestroyImage(device, image, NULL);
   info.usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_ERROR_UNKNOWN);

   VkPhysicalDeviceImageDrmFormatModifierInfoEXT query_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .drmFormatModifier = modifier,
   };
   VkPhysicalDeviceExternalImageFormatInfo query_external = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .pNext = &query_mod,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkPhysicalDeviceImageFormatInfo2 query = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &query_external,
      .format = info.format,
      .type = info.imageType,
      .tiling = info.tiling,
      .usage = info.usage,
   };
   VkExternalImageFormatProperties external_props = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &external_props,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(pdev), &query, &props) ==
          VK_SUCCESS);
   assert(external_props.externalMemoryProperties.externalMemoryFeatures &
          VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);

   VkSubresourceLayout layout = {.rowPitch = 64 * 4};
   VkImageDrmFormatModifierExplicitCreateInfoEXT import = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = modifier,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = &layout,
   };
   external.pNext = &import;
   assert(hk_CreateImage(device, &info, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);
   layout.rowPitch += 64;
   assert(hk_CreateImage(device, &info, NULL, &image) ==
          VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

   /* VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT keeps Gen9 compression enabled
    * (metadata is initialized to solid zero on transition out of the layout). */
   VkImageCreateInfo zi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
   };
   assert(hk_CreateImage(device, &zi, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   zi.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   zi.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
              VK_IMAGE_USAGE_SAMPLED_BIT |
              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
              VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   assert(hk_CreateImage(device, &zi, NULL, &image) == VK_SUCCESS);
   assert(hk_image_from_handle(image)->planes[0].layout.compressed);
   assert(hk_image_from_handle(image)->planes[1].layout.compressed);
   hk_DestroyImage(device, image, NULL);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   pdev->vk.instance = NULL;
   free(dev);
}

int
main(void)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   assert(pdev);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferDepthSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferStencilSampleCounts = 1 | 2 | 4;

   /* Native AGX3B/Gen9 (G15G/G15S/G15C/G16G/G17P) and every M5 SKU compress
    * normal 2D colour render targets and drop compression when
    * ATTACHMENT_FEEDBACK_LOOP_BIT_EXT is present. G18G keeps 2D colour render
    * targets plain in both queries. */
   const struct {
      enum agx_chip chip;
      bool expect_feedback_disables;
   } cases[] = {
      { AGX_CHIP_G15G, true },
      { AGX_CHIP_G15S, true },
      { AGX_CHIP_G15C, true },
      { AGX_CHIP_G16G, true },
      { AGX_CHIP_G17P, true },
      { AGX_CHIP_G17G, true },
      { AGX_CHIP_G17S, true },
      { AGX_CHIP_G17C, true },
      { AGX_CHIP_G17D, true },
      { AGX_CHIP_G18G, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      pdev->dev.chip = cases[i].chip;
      pdev->dev.debug = 0;
      assert(query_feedback_disables_color_compression(pdev) ==
             cases[i].expect_feedback_disables);
      check_interchange_modifiers(pdev);
      check_r11g11b10_eot_class(&pdev->dev);
      if (agx_chip_native_agx3(pdev->dev.chip))
         check_image_creation(pdev);
      if (hk_chip_shared_compression_supported(pdev->dev.chip)) {
         check_m5_layered_storage_compression(pdev);
         check_m5_shared_storage_creation(pdev);
      }
      check_hal200_format_and_modifier_contracts(pdev);
   }

   /* Disabling compression disables the contract query, shared modifier, and
    * Interchange on HAL200 and M5 alike. */
   const enum agx_chip nocompress_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(nocompress_chips); ++i) {
      pdev->dev.chip = nocompress_chips[i];
      pdev->dev.debug = AGX_DBG_NOCOMPRESS;
      assert(!query_feedback_disables_color_compression(pdev));
      check_interchange_modifiers(pdev);
      check_hal200_format_and_modifier_contracts(pdev);
   }

   /* Compute-only devices refuse all compressed allocations and compressed DRM
    * format modifiers across AGX2, AGX3, M5, and G18G. */
   const enum agx_chip compute_only_chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compute_only_chips); ++i) {
      pdev->dev.chip = compute_only_chips[i];
      pdev->dev.debug = 0;
      pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_ONLY;
      assert(!query_feedback_disables_color_compression(pdev));
      assert(!hk_can_compress_format(&pdev->dev, VK_FORMAT_R8G8B8A8_UNORM));
      assert(!hk_can_compress_format(&pdev->dev, VK_FORMAT_D32_SFLOAT));
      check_interchange_modifiers(pdev);

      struct hk_instance instance = {0};
      vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
      instance.vk.base.client_visible = true;
      list_inithead(&instance.vk.debug_utils.callbacks);
      list_inithead(&instance.vk.debug_report.callbacks);
      pdev->vk.instance = &instance.vk;
      struct hk_device *dev = calloc(1, sizeof(*dev));
      assert(dev);
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->dev = pdev->dev;
      vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
      VkDevice device = hk_device_to_handle(dev);

      const VkSampleCountFlagBits sample_cases[] = {
         VK_SAMPLE_COUNT_1_BIT,
         VK_SAMPLE_COUNT_2_BIT,
         VK_SAMPLE_COUNT_4_BIT,
         VK_SAMPLE_COUNT_8_BIT,
      };
      const VkFormat format_cases[] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R16G16B16A16_SFLOAT,
         VK_FORMAT_R32G32B32A32_SFLOAT,
         VK_FORMAT_D32_SFLOAT,
         VK_FORMAT_D32_SFLOAT_S8_UINT,
      };
      for (unsigned f = 0; f < ARRAY_SIZE(format_cases); ++f) {
         const bool ds = vk_format_is_depth_or_stencil(format_cases[f]);
         for (unsigned s = 0; s < ARRAY_SIZE(sample_cases); ++s) {
            if (sample_cases[s] == VK_SAMPLE_COUNT_8_BIT &&
                !agx_chip_g17_m5(dev->dev.chip))
               continue;
            VkImageCreateInfo info = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
               .imageType = VK_IMAGE_TYPE_2D,
               .format = format_cases[f],
               .extent = { 64, 64, 1 },
               .mipLevels = 1,
               .arrayLayers = 1,
               .samples = sample_cases[s],
               .tiling = VK_IMAGE_TILING_OPTIMAL,
               .usage = (ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                            : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                        VK_IMAGE_USAGE_SAMPLED_BIT,
            };
            VkImage img = VK_NULL_HANDLE;
            assert(hk_CreateImage(device, &info, NULL, &img) == VK_SUCCESS);
            struct hk_image *himg = hk_image_from_handle(img);
            for (unsigned p = 0; p < himg->plane_count; ++p)
               assert(!himg->planes[p].layout.compressed);
            hk_DestroyImage(device, img, NULL);
         }
      }

      /* Explicit compressed DRM modifier import/creation is refused. */
      VkSubresourceLayout mod_layout = { .rowPitch = 64 * 4 };
      VkImageDrmFormatModifierExplicitCreateInfoEXT mod_explicit = {
         .sType =
            VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
         .drmFormatModifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
         .drmFormatModifierPlaneCount = 1,
         .pPlaneLayouts = &mod_layout,
      };
      VkImageCreateInfo mod_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = &mod_explicit,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64, 64, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      };
      VkImage rejected = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &mod_info, NULL, &rejected) ==
             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

      mod_explicit.drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE;
      assert(hk_CreateImage(device, &mod_info, NULL, &rejected) ==
             VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);

      vk_object_base_finish(&dev->vk.base);
      vk_object_base_finish(&instance.vk.base);
      pdev->vk.instance = NULL;
      free(dev);
   }
   pdev->dev.params.features = 0;

   free(pdev);
   return 0;
}
