/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Import of AVD AX03 frames (10-bit 4:2:0, DRM_FORMAT_MOD_APPLE_INTERCHANGE).
 *
 * The texture unit cannot sample AX03. An AX03 image is an import that the
 * driver decodes: its memory binding holds the compressed payload and
 * metadata of each plane, and the image planes the views and descriptors see
 * are linear R16 (luma) and R16G16 (CbCr) shadows the driver owns. The shadow
 * holds P010 samples (code << 6). A queue family acquire of the image from
 * VK_QUEUE_FAMILY_FOREIGN_EXT or VK_QUEUE_FAMILY_EXTERNAL records the decode
 * (libagx/ax03.cl) as the barrier's layout transition. Nothing else decodes:
 * the exporter releases the frame, the importer acquires it.
 *
 * A sub-block whose metadata byte is zero has no payload and the decode
 * writes nothing for it: those shadow samples keep the previous decode of
 * this image, or zero in a fresh shadow (AGX_BO_ZERO_ON_REUSE).
 *
 * Plane geometry follows the exporter (libva interchange_layout()): for a
 * plane of w x h units, tile 32 (luma, 10 bits) or 16 (CbCr pairs, 20 bits),
 *    cols = ceil(w / tile), rows = ceil(h / tile)
 *    data = align128(cols * rows * slot), slot 1280 or 640 bytes
 *    meta = align128(pow2(cols) * pow2(rows) * meta), 32 or 8 bytes a tile
 * with the metadata right after the data, at the plane's DRM offset. The DRM
 * row pitch is nominal and not used.
 *
 * Supported import form: a sampled 2D image with external dma-buf memory
 * (VkExternalMemoryImageCreateInfo with DMA_BUF), the Interchange modifier
 * either explicit (VkImageDrmFormatModifierExplicitCreateInfoEXT with the
 * exporter's plane offsets, what zink and most importers use) or as a list
 * of just that modifier. The list form takes the packed layout, CbCr right
 * after the luma plane's data and metadata. A producer with padded planes must use
 * the explicit form. Interchange among other list entries is never chosen. The memory
 * bound to the image must be imported from a dma-buf
 * (VkImportMemoryFdInfoKHR with DMA_BUF); binding any other memory fails.
 */

#include <inttypes.h>
#include "asahi/lib/agx_chip_caps.h"
#include "drm-uapi/drm_fourcc.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "agx_bo.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_layout_core.h"
#include "layout.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "vk_format.h"
#include "vk_log.h"

#define HK_AX03_USAGE                                                          \
   (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)

#define HK_AX03_FLAGS                                                          \
   (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |  \
    VK_IMAGE_CREATE_ALIAS_BIT)

#define HK_AX03_MAX_DIM 16384

bool
hk_ax03_format(const struct agx_device *dev, VkFormat format)
{
   if (!dev->libagx_programs ||
       !dev->libagx_programs[LIBAGX_AX03_DECODE_Y] ||
       !dev->libagx_programs[LIBAGX_AX03_DECODE_UV])
      return false;

   switch (format) {
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16:
      return true;
   default:
      return false;
   }
}

VkFormatFeatureFlags2
hk_ax03_features(VkFormatFeatureFlags2 optimal)
{
   /* Sampling and copies out of the shadow; nothing writes the image. */
   return optimal & (VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                     VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                     VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                     VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
                     VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_BIT |
                     VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_CHROMA_RECONSTRUCTION_EXPLICIT_FORCEABLE_BIT);
}

bool
hk_ax03_supported(const struct agx_device *dev, VkFormat format,
                  VkImageType type, VkImageCreateFlags flags,
                  VkImageUsageFlags usage)
{
   return hk_ax03_format(dev, format) && type == VK_IMAGE_TYPE_2D &&
          !(usage & ~HK_AX03_USAGE) && usage &&
          !(flags & ~HK_AX03_FLAGS);
}

static void
hk_ax03_plane_geometry(struct hk_ax03_plane *g, uint32_t w, uint32_t h,
                       bool uv)
{
   const unsigned tile = uv ? 16 : 32;

   g->enabled = true;
   g->uv = uv;
   g->out_w = w;
   g->out_h = h;
   g->cols = DIV_ROUND_UP(w, tile);
   g->rows = DIV_ROUND_UP(h, tile);
   g->meta_cols = util_next_power_of_two(g->cols);
   g->meta_rows = util_next_power_of_two(g->rows);
   g->data_size_B =
      align64((uint64_t)g->cols * g->rows * (uv ? 640 : 1280), 128);
   g->meta_size_B =
      align64((uint64_t)g->meta_cols * g->meta_rows * (uv ? 8 : 32), 128);
   g->src_addr = 0;
}

VkResult
hk_ax03_image_init(struct hk_device *dev, struct hk_image *image,
                   const VkImageCreateInfo *info,
                   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_info)
{
   const VkExternalMemoryImageCreateInfo *ext =
      vk_find_struct_const(info->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);

   /* Imports only: the driver cannot produce AX03. The plane layout comes
    * from the exporter's plane offsets (explicit create info), or, for a
    * modifier list of just Interchange, is the packed layout. */
   if (!ext ||
       !(ext->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) ||
       !hk_ax03_supported(&dev->dev, info->format, info->imageType,
                          info->flags, info->usage) ||
       info->mipLevels != 1 || info->arrayLayers != 1 ||
       info->samples != VK_SAMPLE_COUNT_1_BIT || info->extent.depth != 1 ||
       info->extent.width < 1 || info->extent.height < 1 ||
       info->extent.width > HK_AX03_MAX_DIM ||
       info->extent.height > HK_AX03_MAX_DIM)
      return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                       "AX03 modifier on an ineligible image");

   const struct vk_format_ycbcr_info *ycbcr =
      vk_format_get_ycbcr_info(info->format);

   image->ax03 = true;

   for (uint8_t p = 0; p < image->plane_count; p++) {
      struct hk_image_plane *plane = &image->planes[p];
      const VkFormat format = ycbcr ? ycbcr->planes[p].format : info->format;
      const unsigned wscale =
         ycbcr ? ycbcr->planes[p].denominator_scales[0] : 1;
      const unsigned hscale =
         ycbcr ? ycbcr->planes[p].denominator_scales[1] : 1;
      /* Round up like the exporter: chroma covers an odd luma edge. A
       * standalone R16G16 plane (zink's lowered import) already carries
       * the rounded-up chroma size as its extent.
       */
      const uint32_t w = DIV_ROUND_UP(info->extent.width, wscale);
      const uint32_t h = DIV_ROUND_UP(info->extent.height, hscale);
      if (!w || !h)
         return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                          "AX03 plane %u is empty", p);

      /* The CbCr plane: plane 1 of the 2-plane format, or an R16G16 image.
       * Not by component count: X6R10 (plane 0 of the 2-plane format)
       * counts its padding as a component.
       */
      const bool uv = ycbcr ? p == 1 : info->format == VK_FORMAT_R16G16_UNORM;
      hk_ax03_plane_geometry(&plane->ax03, w, h, uv);
      /* The row pitch is nominal (not used); the list form reports 0 */
      plane->ax03.pitch_B =
         explicit_info ? explicit_info->pPlaneLayouts[p].rowPitch : 0;

      plane->layout = (struct ail_layout){
         .policy = ail_layout_policy_for_descriptor_generation(
            agx_chip_descriptor_generation(dev->dev.chip)),
         .tiling = AIL_TILING_LINEAR,
         .format = hk_format_to_pipe_format(format),
         .width_px = w,
         .height_px = h,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .writeable_image = true,
      };
      ail_make_miptree(&plane->layout);

      const uint64_t size_B = hk_ax03_plane_size_B(plane);
      const uint64_t offset_B =
         explicit_info ? explicit_info->pPlaneLayouts[p].offset
         : p ? image->planes[p - 1].offset_B +
                  hk_ax03_plane_size_B(&image->planes[p - 1])
             : 0;
      uint64_t end_B;
      if (!hk_image_explicit_plane_range(offset_B, size_B, &end_B))
         return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                          "invalid AX03 plane %u range at 0x%" PRIx64, p,
                          offset_B);
      plane->offset_B = offset_B;

      for (uint8_t prior = 0; prior < p; prior++) {
         if (hk_image_plane_ranges_overlap(
                offset_B, size_B, image->planes[prior].offset_B,
                hk_ax03_plane_size_B(&image->planes[prior])))
            return vk_errorf(dev, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT,
                             "AX03 plane %u overlaps plane %u", p, prior);
      }
   }

   return VK_SUCCESS;
}

VkResult
hk_ax03_image_create_shadow(struct hk_device *dev, struct hk_image *image)
{
   uint64_t size_B = 0;
   uint64_t offsets_B[3];
   for (uint8_t p = 0; p < image->plane_count; p++) {
      offsets_B[p] = size_B;
      size_B += align64(image->planes[p].layout.size_B, AIL_PAGESIZE);
   }

   image->ax03_shadow = agx_bo_create(&dev->dev, size_B, AIL_PAGESIZE,
                                      AGX_BO_ZERO_ON_REUSE, "AX03 shadow");
   if (!image->ax03_shadow)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "AX03 shadow allocation failed");

   for (uint8_t p = 0; p < image->plane_count; p++)
      image->planes[p].addr = image->ax03_shadow->va->addr + offsets_B[p];

   return VK_SUCCESS;
}

void
hk_ax03_image_finish(struct hk_device *dev, struct hk_image *image)
{
   if (image->ax03_shadow) {
      agx_bo_unreference(&dev->dev, image->ax03_shadow);
      image->ax03_shadow = NULL;
   }
}

bool
hk_ax03_plane_bind(struct hk_image_plane *plane, struct hk_device_memory *mem,
                   uint64_t memory_offset_B)
{
   /* Only memory imported from a dma-buf holds an exporter's frame; an
    * ordinary allocation would be decoded as garbage. */
   if (mem->vk.import_handle_type !=
       VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return false;

   /* The payload and metadata must lie inside the memory object, which may
    * be smaller than its BO. plane->addr stays on the shadow. */
   const uint64_t mem_size_B =
      mem->vk.size ? MIN2(mem->bo->size, mem->vk.size) : mem->bo->size;
   uint64_t src_addr, bo_offset_B;
   if (!hk_image_plane_binding(hk_device_memory_addr(mem), mem_size_B,
                               memory_offset_B, plane->offset_B,
                               hk_ax03_plane_size_B(plane), &src_addr,
                               &bo_offset_B))
      return false;

   plane->ax03.src_addr = src_addr;
   plane->mem = mem;
   plane->bo_offset_B = bo_offset_B;
   plane->rem = mem_size_B - bo_offset_B;
   if (!p_atomic_read(&mem->has_image_binding)) {
      p_atomic_set(&mem->has_image_binding, true);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
   }
   return true;
}

bool
hk_ax03_barrier_acquires(const struct hk_cmd_buffer *cmd,
                         const VkImageMemoryBarrier2 *bar)
{
   VK_FROM_HANDLE(hk_image, image, bar->image);
   return image->ax03 &&
          (bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT ||
           bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL) &&
          bar->dstQueueFamilyIndex == cmd->vk.pool->queue_family_index;
}

void
hk_ax03_record_decode(struct hk_cmd_buffer *cmd, struct hk_image *image)
{
   for (uint8_t p = 0; p < image->plane_count; p++) {
      const struct hk_image_plane *plane = &image->planes[p];
      const struct hk_ax03_plane *g = &plane->ax03;

      /* Acquiring unbound memory is invalid usage; leave the shadow. */
      if (!g->src_addr) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_UNKNOWN);
         return;
      }

      const uint32_t slot_B = g->uv ? 640 : 1280;
      const uint32_t tiles = g->cols * g->rows;
      const uint32_t data_words = (uint32_t)((uint64_t)tiles * slot_B / 4);
      const uint32_t meta_words = (uint32_t)(g->meta_size_B / 4);
      const uint64_t data = g->src_addr;
      const uint64_t meta = g->src_addr + g->data_size_B;
      const uint32_t stride_B = ail_get_linear_stride_B(&plane->layout, 0);

      if (g->uv) {
         libagx_ax03_decode_uv(cmd, agx_1d(tiles * 8), AGX_BARRIER_ALL, data,
                               meta, plane->addr, data_words, meta_words,
                               stride_B, g->cols, g->rows, g->meta_cols,
                               g->meta_rows, g->out_w, g->out_h);
      } else {
         libagx_ax03_decode_y(cmd, agx_1d(tiles * 32), AGX_BARRIER_ALL, data,
                              meta, plane->addr, data_words, meta_words,
                              stride_B, g->cols, g->rows, g->meta_cols,
                              g->meta_rows, g->out_w, g->out_h);
      }
   }
}
