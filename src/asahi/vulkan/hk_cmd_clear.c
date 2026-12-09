/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "util/format/u_formats.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vulkan/vulkan_core.h"
#include "hk_cmd_buffer.h"
#include "hk_frame_anatomy.h"
#include "layout.h"

#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"

/* libagx_fill_uint4() and libagx_fast_clear() index body/metadata arrays with
 * 32-bit unsigned offsets. Check whether all layers of a dispatch fit in
 * uint32_t without wrapping so oversized clears can split across 64-bit base
 * addresses. */
static bool
hk_stride_span_fits_u32(uint64_t elem_count, uint64_t layer_stride,
                        uint32_t layer_count)
{
   if (elem_count == 0 || layer_count == 0)
      return true;
   if (elem_count - 1 > UINT32_MAX)
      return false;
   if (layer_count == 1)
      return true;
   if (layer_stride > UINT32_MAX)
      return false;

   const uint64_t max_layer_offset = UINT32_MAX - (elem_count - 1);
   return layer_stride == 0 ||
          (uint64_t)(layer_count - 1) <= max_layer_offset / layer_stride;
}

static void
hk_clear_image_planes(struct hk_cmd_buffer *cmd, struct hk_image *image,
                      enum pipe_format view_format, const uint32_t *clear_value,
                      const VkImageSubresourceRange *range, bool whole_3d,
                      bool compressed_only)
{
   const uint32_t level_count =
      vk_image_subresource_level_count(&image->vk, range);

   bool z = (range->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT);
   bool s = (range->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);

   unsigned first_plane = (s && !z) ? 1 : 0;
   unsigned last_plane = s ? 1 : 0;

   if (image->plane_count == 1) {
      first_plane = 0;
      last_plane = 0;
   }

   const enum agx_barrier barrier =
      agx_chip_elide_app_dispatch_barrier(hk_cmd_buffer_device(cmd)->dev.chip)
         ? AGX_BARRIER_OVERLAP
         : AGX_BARRIER_ALL;

   for (unsigned plane = first_plane; plane <= last_plane; ++plane) {
      struct ail_layout *layout = &image->planes[plane].layout;
      if (compressed_only && !layout->compressed)
         continue;
      perf_debug(cmd, "Image clear (%scompressed)",
                 layout->compressed ? "" : "un");
      if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy)) {
         hk_frame_anatomy_note(
            hk_cmd_buffer_device(cmd),
            "image clear %ux%ux%u %s samples=%u levels=%u plane=%u "
            "compressed=%u usage=0x%x empty_pass=%u",
            image->vk.extent.width, image->vk.extent.height,
            image->vk.array_layers, util_format_short_name(layout->format),
            layout->sample_count_sa, level_count, plane, layout->compressed,
            (unsigned)image->vk.usage, cmd->sync.kind_override != 0);
      }

      for (uint32_t l = 0; l < level_count; l++) {
         const uint32_t level = range->baseMipLevel + l;
         if (compressed_only &&
             !ail_is_level_logically_compressed(layout, level))
            continue;

         const VkExtent3D level_extent =
            vk_image_mip_level_extent(&image->vk, level);

         uint32_t base_array_layer, layer_count;
         if (image->vk.image_type == VK_IMAGE_TYPE_3D && whole_3d) {
            base_array_layer = 0;
            layer_count = level_extent.depth;
         } else {
            base_array_layer = range->baseArrayLayer;
            layer_count = vk_image_subresource_layer_count(&image->vk, range);
         }

         enum pipe_format format = view_format ? view_format : layout->format;

         /* G17P stores optimal three-component images in four-component
          * allocations. Attachment clears arrive with the logical view
          * format, but the memory fill must use the physical format just as
          * M1/M2's render clear does through the image view. */
         if (view_format != PIPE_FORMAT_NONE &&
             hk_padded_image_format(view_format) == layout->format)
            format = layout->format;
         bool stencil = format == PIPE_FORMAT_S8_UINT;

         if (stencil) {
            format = PIPE_FORMAT_R8_UINT;
         } else if (format == PIPE_FORMAT_Z16_UNORM) {
            format = PIPE_FORMAT_R16_UNORM;
         } else if (format == PIPE_FORMAT_Z32_FLOAT) {
            format = PIPE_FORMAT_R32_FLOAT;
         }

         const uint32_t *source = &clear_value[stencil ? 1 : 0];

         /* A scaled format has no numeric type the Vulkan clear union names,
          * and CTS fills the integer members for it (its tcu channel class is
          * an integer one).  u_format packs a scaled format through its float
          * entry point, because the format is not pure-integer, so reinterpret
          * the supplied integers as the float values they stand for.  Without
          * this an unsigned clear of 178 packs float 2.5e-43 and the image
          * clears to zero. */
         float scaled_value[4];
         if (hk_scaled_texture_format(format) != PIPE_FORMAT_NONE) {
            const struct util_format_description *desc =
               util_format_description(format);
            const int chan = util_format_get_first_non_void_channel(format);
            const bool is_signed =
               chan >= 0 && desc->channel[chan].type == UTIL_FORMAT_TYPE_SIGNED;

            for (unsigned i = 0; i < 4; ++i) {
               scaled_value[i] = is_signed ? (float)(int32_t)source[i]
                                           : (float)source[i];
            }
            source = (const uint32_t *)scaled_value;
         }

         unsigned blocksize_B = util_format_get_blocksize(format);
         assert(util_is_power_of_two_nonzero(blocksize_B) && blocksize_B <= 16);
         uint64_t size = ail_get_level_size_B(layout, level);
         if (size == 0 || layer_count == 0)
            continue;
         uint64_t size_uint4 = DIV_ROUND_UP(size, 16);

         uint32_t c[4] = {0};
         if (!compressed_only) {
            util_format_pack_rgba(format, c, source, 1);

            /* Splat out to 128-bit */
            uint8_t *bytes = (uint8_t *)c;
            for (unsigned i = 1; i < 16; ++i) {
               bytes[i] = bytes[i % blocksize_B];
            }
         }

         uint64_t address =
            image->planes[plane].addr +
            ail_get_layer_level_B(layout, base_array_layer, level);

         assert((layout->layer_stride_B % 16) == 0 && "aligned");
         const uint64_t layer_stride_uint4_64 = layout->layer_stride_B / 16;

         if (ail_is_level_logically_compressed(layout, level)) {
            assert((layout->compression_layer_stride_B % 16) == 0 && "aligned");
            const uint64_t meta_layer_stride_tl_64 =
               layout->compression_layer_stride_B / 8;

            uint64_t meta_addr =
               image->planes[plane].addr + layout->metadata_offset_B +
               ((uint64_t)base_array_layer *
                layout->compression_layer_stride_B) +
               layout->level_offsets_compressed_B[level];

            uint32_t word = (uint32_t)ail_tile_mode_solid(format);
            const uint32_t meta_w = ail_metadata_width_tl(layout, level);
            const uint32_t meta_h = ail_metadata_height_tl(layout, level);
            const uint64_t meta_level_tl =
               (uint64_t)util_next_power_of_two(meta_w) *
               util_next_power_of_two(meta_h);
            struct ail_tile tilesize = layout->tilesize_el[level];
            const uint32_t meta_tile_h_log2 =
               util_logbase2(ail_metadata_tile(layout).height_el);
            const uint32_t blocksize_log2 = util_logbase2(blocksize_B);
            const uint32_t samples_log2 = util_logbase2(layout->sample_count_sa);

            if (hk_stride_span_fits_u32(size_uint4, layer_stride_uint4_64,
                                        layer_count) &&
                hk_stride_span_fits_u32(meta_level_tl, meta_layer_stride_tl_64,
                                        layer_count)) {
               const uint32_t layer_stride_uint4 =
                  layer_stride_uint4_64 <= UINT32_MAX
                     ? (uint32_t)layer_stride_uint4_64
                     : 0;
               const uint32_t meta_layer_stride_tl =
                  meta_layer_stride_tl_64 <= UINT32_MAX
                     ? (uint32_t)meta_layer_stride_tl_64
                     : 0;
               struct agx_grid grid = agx_3d(meta_w, meta_h, layer_count);
               libagx_fast_clear(cmd, grid, barrier, meta_addr, address,
                                 meta_w, meta_h, tilesize.width_el,
                                 tilesize.height_el, meta_layer_stride_tl,
                                 layer_stride_uint4, meta_tile_h_log2,
                                 blocksize_log2, samples_log2, c[0], c[1], c[2],
                                 c[3], word);
            } else {
               for (uint32_t layer = 0; layer < layer_count; ++layer) {
                  const uint64_t layer_meta_addr =
                     meta_addr +
                     (uint64_t)layer * layout->compression_layer_stride_B;
                  const uint64_t layer_addr =
                     address + (uint64_t)layer * layout->layer_stride_B;
                  struct agx_grid grid = agx_3d(meta_w, meta_h, 1);
                  libagx_fast_clear(cmd, grid, barrier, layer_meta_addr,
                                    layer_addr, meta_w, meta_h,
                                    tilesize.width_el, tilesize.height_el, 0, 0,
                                    meta_tile_h_log2, blocksize_log2,
                                    samples_log2, c[0], c[1], c[2], c[3], word);
               }
            }
         } else if (size_uint4 <= UINT32_MAX &&
                    hk_stride_span_fits_u32(size_uint4, layer_stride_uint4_64,
                                            layer_count)) {
            const uint32_t layer_stride_uint4 =
               layer_stride_uint4_64 <= UINT32_MAX
                  ? (uint32_t)layer_stride_uint4_64
                  : 0;
            libagx_fill_uint4(cmd, agx_2d((uint32_t)size_uint4, layer_count),
                              barrier, address, layer_stride_uint4,
                              c[0], c[1], c[2], c[3]);
         } else {
            for (uint32_t layer = 0; layer < layer_count; ++layer) {
               uint64_t chunk_addr =
                  address + (uint64_t)layer * layout->layer_stride_B;
               uint64_t remaining = size_uint4;
               while (remaining > 0) {
                  const uint32_t chunk =
                     (uint32_t)MIN2(remaining, (uint64_t)UINT32_MAX);
                  libagx_fill_uint4(cmd, agx_2d(chunk, 1), barrier,
                                    chunk_addr, 0, c[0], c[1], c[2], c[3]);
                  chunk_addr += (uint64_t)chunk * 16;
                  remaining -= chunk;
               }
            }
         }
      }
   }
}

void
hk_clear_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
               enum pipe_format view_format, const uint32_t *clear_value,
               const VkImageSubresourceRange *range, bool whole_3d)
{
   hk_clear_image_planes(cmd, image, view_format, clear_value, range, whole_3d,
                         false);
}

void
hk_init_zero_compressed_image(struct hk_cmd_buffer *cmd, struct hk_image *image,
                              const VkImageSubresourceRange *range)
{
   const uint32_t zero[4] = {0};
   hk_clear_image_planes(cmd, image, PIPE_FORMAT_NONE, zero, range, true, true);
}

static void
hk_xfer_clearcolorimage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, image, _image);

   for (uint32_t r = 0; r < rangeCount; r++) {
      hk_clear_image(cmd, image, PIPE_FORMAT_NONE, pColor->uint32, &pRanges[r],
                     true /* whole 3D */);
   }
}

static void
hk_xfer_cleardepthstencilimage(VkCommandBuffer commandBuffer, VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_image, image, _image);

   for (uint32_t r = 0; r < rangeCount; r++) {
      uint32_t colour[4] = {fui(pDepthStencil->depth), pDepthStencil->stencil};
      hk_clear_image(cmd, image, PIPE_FORMAT_NONE, colour, &pRanges[r],
                     true /* whole 3D */);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor, uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);

   const VkClearValue value = {.color = *pColor};
   if (hk_defer_clear(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, &value,
                      rangeCount, pRanges))
      return;

   if (unlikely(hk_cmd_buffer_device(cmd)->frame_anatomy)) {
      hk_frame_anatomy_note(
         hk_cmd_buffer_device(cmd),
         "clear not deferred: %ux%u %s ranges=%u levels=%u layers=%u usage=0x%x compressed=%u",
         image->vk.extent.width, image->vk.extent.height,
         util_format_short_name(hk_format_to_pipe_format(image->vk.format)),
         rangeCount, image->vk.mip_levels, image->vk.array_layers,
         (unsigned)image->vk.usage, image->planes[0].layout.compressed);
   }

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false, hk_image_att_bloom(&image->vk));
   hk_xfer_clearcolorimage(commandBuffer, _image, imageLayout, pColor, rangeCount, pRanges);
   hk_sync_xfer_end(cmd);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer, VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   hk_copy_pending_drain(cmd);
   VK_FROM_HANDLE(hk_image, image, _image);

   const VkClearValue value = {.depthStencil = *pDepthStencil};
   if (rangeCount == 1 &&
       hk_defer_clear(cmd, image, pRanges[0].aspectMask, &value, rangeCount,
                      pRanges))
      return;

   /* Transfer stage: the streams recorded here belong to the transfer
    * class for every recorded dependency. */
   uint64_t lo, hi;
   hk_image_va_range(image, &lo, &hi);
   hk_sync_xfer_begin_dst_bloom(cmd, lo, hi, false, hk_image_att_bloom(&image->vk));
   hk_xfer_cleardepthstencilimage(commandBuffer, _image, imageLayout, pDepthStencil, rangeCount, pRanges);
   hk_sync_xfer_end(cmd);
}
