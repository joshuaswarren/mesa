/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_device.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_meta.h"

static unsigned precomp_dispatches;
static unsigned agx2_compute_dispatches;
static unsigned agx2_bind_gfx_calls;
static unsigned vk_meta_copy_image_gfx_calls;
static unsigned vk_meta_copy_buf2img_gfx_calls;
static unsigned vk_meta_resolve_calls;
static unsigned vk_meta_blit_calls;
static uint32_t last_copy_image_blocksize_B;
static enum agx_barrier last_copy_image_barrier;
static unsigned last_copy_image_idx;
static struct agx_grid last_copy_image_grid;
static struct libagx_copy_image_args last_copy_image_args;
static unsigned copy_image_dispatches;
static enum agx_barrier last_copy_uint4_barrier;
static unsigned copy_uint4_dispatches;

struct recorded_fill_dispatch {
   struct agx_grid grid;
   enum agx_barrier barrier;
   struct libagx_fill_uint4_args args;
};

struct recorded_fast_clear_dispatch {
   struct agx_grid grid;
   enum agx_barrier barrier;
   struct libagx_fast_clear_args args;
};

static struct recorded_fill_dispatch fill_dispatches[64];
static unsigned fill_dispatch_count;
static struct recorded_fast_clear_dispatch fast_clear_dispatches[64];
static unsigned fast_clear_dispatch_count;

uint64_t __wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                                      VkObjectType obj_type,
                                      const void *key_data, size_t key_size);
VkResult __wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          const VkImageViewCreateInfo *info,
                                          VkImageView *image_view_out);

void __wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                                enum agx_barrier barrier, unsigned idx,
                                void *data, size_t data_size);
void __wrap_vk_meta_copy_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyImageInfo2 *info,
   const struct vk_meta_copy_image_properties *src_props,
   const struct vk_meta_copy_image_properties *dst_props,
   VkPipelineBindPoint bind_point);
void __wrap_vk_meta_copy_buffer_to_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyBufferToImageInfo2 *info,
   const struct vk_meta_copy_image_properties *img_props,
   VkPipelineBindPoint bind_point);
void __wrap_vk_meta_resolve_image2(struct vk_command_buffer *cmd,
                                   struct vk_meta_device *meta,
                                   const VkResolveImageInfo2 *resolve);
void __wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                                struct vk_meta_device *meta,
                                const VkBlitImageInfo2 *blit);
void __wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                          struct vk_meta_device *meta,
                                          uint64_t src_addr, uint64_t dst_addr,
                                          uint64_t size);
VkResult __wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out);

void
__wrap_hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                           enum agx_barrier barrier, unsigned idx,
                           void *data, size_t data_size)
{
   (void)cmd;
   precomp_dispatches++;
   if (data && data_size == sizeof(struct libagx_copy_image_args)) {
      const struct libagx_copy_image_args *args = data;
      last_copy_image_blocksize_B = args->blocksize_B;
      last_copy_image_barrier = barrier;
      last_copy_image_idx = idx;
      last_copy_image_grid = grid;
      last_copy_image_args = *args;
      copy_image_dispatches++;
   } else if (idx == LIBAGX_COPY_UINT4) {
      last_copy_uint4_barrier = barrier;
      copy_uint4_dispatches++;
   } else if (idx == LIBAGX_FILL_UINT4 && data &&
              data_size == sizeof(struct libagx_fill_uint4_args)) {
      if (fill_dispatch_count < ARRAY_SIZE(fill_dispatches)) {
         fill_dispatches[fill_dispatch_count].grid = grid;
         fill_dispatches[fill_dispatch_count].barrier = barrier;
         memcpy(&fill_dispatches[fill_dispatch_count].args, data, data_size);
      }
      fill_dispatch_count++;
   } else if (data && data_size == sizeof(struct libagx_fast_clear_args)) {
      if (fast_clear_dispatch_count < ARRAY_SIZE(fast_clear_dispatches)) {
         fast_clear_dispatches[fast_clear_dispatch_count].grid = grid;
         fast_clear_dispatches[fast_clear_dispatch_count].barrier = barrier;
         memcpy(&fast_clear_dispatches[fast_clear_dispatch_count].args, data,
                data_size);
      }
      fast_clear_dispatch_count++;
   }
}

void
__wrap_vk_meta_copy_image(struct vk_command_buffer *cmd,
                          struct vk_meta_device *meta,
                          const VkCopyImageInfo2 *info,
                          const struct vk_meta_copy_image_properties *src_props,
                          const struct vk_meta_copy_image_properties *dst_props,
                          VkPipelineBindPoint bind_point)
{
   (void)cmd;
   (void)meta;
   (void)info;
   (void)src_props;
   (void)dst_props;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      vk_meta_copy_image_gfx_calls++;
}

void
__wrap_vk_meta_copy_buffer_to_image(
   struct vk_command_buffer *cmd, struct vk_meta_device *meta,
   const VkCopyBufferToImageInfo2 *info,
   const struct vk_meta_copy_image_properties *img_props,
   VkPipelineBindPoint bind_point)
{
   (void)cmd;
   (void)meta;
   (void)info;
   (void)img_props;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      vk_meta_copy_buf2img_gfx_calls++;
}

void
__wrap_vk_meta_resolve_image2(struct vk_command_buffer *cmd,
                              struct vk_meta_device *meta,
                              const VkResolveImageInfo2 *resolve)
{
   (void)cmd;
   (void)meta;
   (void)resolve;
   vk_meta_resolve_calls++;
}

void
__wrap_vk_meta_blit_image2(struct vk_command_buffer *cmd,
                           struct vk_meta_device *meta,
                           const VkBlitImageInfo2 *blit)
{
   (void)cmd;
   (void)meta;
   (void)blit;
   vk_meta_blit_calls++;
}

void
__wrap_vk_meta_copy_buffer_addresses(struct vk_command_buffer *cmd,
                                     struct vk_meta_device *meta,
                                     uint64_t src_addr, uint64_t dst_addr,
                                     uint64_t size)
{
   (void)cmd;
   (void)meta;
   (void)src_addr;
   (void)dst_addr;
   (void)size;
   precomp_dispatches++;
}

VkResult
__wrap_vk_meta_get_pipeline_layout(
   struct vk_device *device, struct vk_meta_device *meta,
   const VkDescriptorSetLayoutCreateInfo *desc_info,
   const VkPushConstantRange *push_range, const void *key_data,
   size_t key_size, VkPipelineLayout *layout_out)
{
   (void)device;
   (void)meta;
   (void)desc_info;
   (void)push_range;
   (void)key_data;
   (void)key_size;
   *layout_out = (VkPipelineLayout)(uintptr_t)1;
   return VK_SUCCESS;
}

uint64_t
__wrap_vk_meta_lookup_object(struct vk_meta_device *meta,
                             VkObjectType obj_type,
                             const void *key_data, size_t key_size)
{
   (void)meta;
   (void)obj_type;
   (void)key_data;
   (void)key_size;
   return 1;
}

VkResult
__wrap_vk_meta_create_image_view(struct vk_command_buffer *cmd,
                                 struct vk_meta_device *meta,
                                 const VkImageViewCreateInfo *info,
                                 VkImageView *image_view_out)
{
   (void)cmd;
   (void)meta;
   (void)info;
   *image_view_out = (VkImageView)(uintptr_t)1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                       VkPipeline pipeline)
{
   (void)cmd;
   (void)pipeline;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      agx2_bind_gfx_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_descriptor_set(VkCommandBuffer cmd,
                             VkPipelineBindPoint bind_point,
                             VkPipelineLayout layout, uint32_t set,
                             uint32_t write_count,
                             const VkWriteDescriptorSet *writes)
{
   (void)cmd;
   (void)layout;
   (void)set;
   (void)write_count;
   (void)writes;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS)
      agx2_bind_gfx_calls++;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout,
                        VkShaderStageFlags stages, uint32_t offset,
                        uint32_t size, const void *values)
{
   (void)cmd;
   (void)layout;
   (void)stages;
   (void)offset;
   (void)size;
   (void)values;
}

static VKAPI_ATTR void VKAPI_CALL
stub_cmd_dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
   (void)cmd;
   (void)x;
   (void)y;
   (void)z;
   agx2_compute_dispatches++;
}

static void
reset_counters(void)
{
   precomp_dispatches = 0;
   agx2_compute_dispatches = 0;
   agx2_bind_gfx_calls = 0;
   vk_meta_copy_image_gfx_calls = 0;
   vk_meta_copy_buf2img_gfx_calls = 0;
   vk_meta_resolve_calls = 0;
   vk_meta_blit_calls = 0;
   last_copy_image_blocksize_B = 0;
   last_copy_image_barrier = AGX_BARRIER_NONE;
   last_copy_image_idx = 0;
   memset(&last_copy_image_grid, 0, sizeof(last_copy_image_grid));
   memset(&last_copy_image_args, 0, sizeof(last_copy_image_args));
   copy_image_dispatches = 0;
   last_copy_uint4_barrier = AGX_BARRIER_NONE;
   copy_uint4_dispatches = 0;
   fill_dispatch_count = 0;
   fast_clear_dispatch_count = 0;
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_cmd_pool *pool,
         struct hk_device *dev)
{
   memset(cmd, 0, sizeof(*cmd));
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &pool->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.record_result = VK_SUCCESS;
   list_inithead(&cmd->control_streams);
}

static struct hk_image *
create_bound_image(struct hk_device *dev, VkFormat format,
                   VkSampleCountFlagBits samples, uint32_t width,
                   uint32_t height, uint64_t fake_va)
{
   const bool ds = vk_format_is_depth_or_stencil(format);
   VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { width, height, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = (ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                   : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(hk_device_to_handle(dev), &info, NULL, &handle) ==
          VK_SUCCESS);
   struct hk_image *img = hk_image_from_handle(handle);
   for (unsigned p = 0; p < img->plane_count; ++p) {
      assert(!img->planes[p].layout.compressed);
      img->planes[p].addr = fake_va + (uint64_t)p * 0x1000000ull;
   }
   return img;
}

static void
test_chip(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_ONLY;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
   const VkSampleCountFlags sc =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT |
      (agx_chip_g17_m5(chip) ? VK_SAMPLE_COUNT_8_BIT : 0);
   pdev->vk.properties.framebufferColorSampleCounts = sc;
   pdev->vk.properties.framebufferDepthSampleCounts = sc;
   pdev->vk.properties.framebufferStencilSampleCounts = sc;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.dispatch_table.CmdBindPipeline = stub_cmd_bind_pipeline;
   dev->vk.dispatch_table.CmdPushDescriptorSet = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushDescriptorSetKHR = stub_cmd_push_descriptor_set;
   dev->vk.dispatch_table.CmdPushConstants = stub_cmd_push_constants;
   dev->vk.dispatch_table.CmdDispatch = stub_cmd_dispatch;
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   /* 1. Single-sample buffer-to-image upload stays on compute (never gfx). */
   struct hk_buffer src_buf = {0};
   vk_object_base_init(&dev->vk, &src_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   src_buf.vk.size = 64 * 64 * 4;
   src_buf.vk.device_address = 0x10000000ull;

   struct hk_image *img_1x =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                         64, 64, 0x20000000ull);
   VkBufferImageCopy2 b2i_region = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .imageExtent = { 64, 64, 1 },
   };
   VkCopyBufferToImageInfo2 b2i_info = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&src_buf),
      .dstImage = hk_image_to_handle(img_1x),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &b2i_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_info);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(vk_meta_copy_buf2img_gfx_calls == 0);
   assert(agx2_bind_gfx_calls == 0);
   if (agx_chip_agx3_path(chip))
      assert(precomp_dispatches >= 1);
   else
      assert(agx2_compute_dispatches >= 1);

   /* 2. Multisample image copies (including wide formats > 16 B/px and 8x on
    * M5) use compute and never attempt a graphics render pass. Test partial
    * rects so libagx_copy_image exercises raw_block_size_B directly. */
   const struct {
      VkFormat format;
      VkSampleCountFlagBits samples;
      VkImageAspectFlags aspect;
      uint32_t expected_block_B;
   } copy_cases[] = {
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_2_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 8 },
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 16 },
      { VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_2_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 32 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 64 },
      { VK_FORMAT_R32G32B32A32_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, 128 },
      { VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT, 16 },
      { VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT, 32 },
      { VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_4_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 4 },
      { VK_FORMAT_D32_SFLOAT_S8_UINT, VK_SAMPLE_COUNT_8_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 8 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(copy_cases); ++i) {
      if (copy_cases[i].samples == VK_SAMPLE_COUNT_8_BIT &&
          !agx_chip_g17_m5(chip))
         continue;

      struct hk_image *src_ms = create_bound_image(
         dev, copy_cases[i].format, copy_cases[i].samples, 32, 32,
         0x30000000ull);
      struct hk_image *dst_ms = create_bound_image(
         dev, copy_cases[i].format, copy_cases[i].samples, 32, 32,
         0x40000000ull);

      /* Partial copy (16x16 out of 32x32) exercises per-element raw copy. */
      VkImageCopy2 region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {
            .aspectMask = copy_cases[i].aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .srcOffset = { 4, 4, 0 },
         .dstSubresource = {
            .aspectMask = copy_cases[i].aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .dstOffset = { 8, 8, 0 },
         .extent = { 16, 16, 1 },
      };
      VkCopyImageInfo2 copy_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = hk_image_to_handle(src_ms),
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = hk_image_to_handle(dst_ms),
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &region,
      };

      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_bind_gfx_calls == 0);
      if (agx_chip_agx3_path(chip)) {
         assert(precomp_dispatches >= 1);
         assert(last_copy_image_blocksize_B == copy_cases[i].expected_block_B);
         assert(last_copy_image_barrier == AGX_BARRIER_OVERLAP);
      } else {
         assert(agx2_compute_dispatches >= 1);
      }

      /* Whole-slice copy also uses compute (libagx_copy_uint4 on AGX3). */
      region.srcOffset = (VkOffset3D){ 0, 0, 0 };
      region.dstOffset = (VkOffset3D){ 0, 0, 0 };
      region.extent = (VkExtent3D){ 32, 32, 1 };
      reset_counters();
      init_cmd(cmd, pool, dev);
      hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &copy_info);
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(vk_meta_copy_image_gfx_calls == 0);
      assert(agx2_bind_gfx_calls == 0);
      if (agx_chip_agx3_path(chip)) {
         assert(precomp_dispatches >= 1 || agx2_compute_dispatches >= 1);
         if (copy_uint4_dispatches > 0)
            assert(last_copy_uint4_barrier == AGX_BARRIER_OVERLAP);
      } else {
         assert(agx2_compute_dispatches >= 1);
      }

      hk_DestroyImage(device, hk_image_to_handle(src_ms), NULL);
      hk_DestroyImage(device, hk_image_to_handle(dst_ms), NULL);
   }

   /* 3. Resolve: compute-safe UNORM8x4 resolve works on native AGX3; formats
    * or chips that would require a graphics render pass fail closed without
    * entering VK_PIPELINE_BIND_POINT_GRAPHICS. */
   struct hk_image *ms4_unorm =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT,
                         32, 32, 0x50000000ull);
   struct hk_image *res_unorm =
      create_bound_image(dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
                         32, 32, 0x52000000ull);
   VkImageResolve2 res_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = { 32, 32, 1 },
   };
   VkResolveImageInfo2 res_info = {
      .sType = VK_STRUCTURE_TYPE_RESOLVE_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(ms4_unorm),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(res_unorm),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &res_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(vk_meta_resolve_calls == 0);
   if (agx_chip_native_agx3(chip)) {
      assert(cmd->vk.record_result == VK_SUCCESS);
      assert(precomp_dispatches == 1);
   } else {
      assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      assert(precomp_dispatches == 0);
   }

   /* Non-raw resolve (RGBA16F) always fails closed on compute-only. */
   struct hk_image *ms4_f16 =
      create_bound_image(dev, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_SAMPLE_COUNT_4_BIT, 32, 32, 0x54000000ull);
   struct hk_image *res_f16 =
      create_bound_image(dev, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_SAMPLE_COUNT_1_BIT, 32, 32, 0x56000000ull);
   res_info.srcImage = hk_image_to_handle(ms4_f16);
   res_info.dstImage = hk_image_to_handle(res_f16);
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdResolveImage2(hk_cmd_buffer_to_handle(cmd), &res_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_resolve_calls == 0);

   /* 4. Compressed-layout fallback refusal: even if a compressed multisampled
    * layout reaches copy/upload on a compute-only device, it must fail closed
    * instead of emitting a graphics render pass. */
   ms4_f16->planes[0].layout.compressed = true;
   VkImageCopy2 comp_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .extent = { 32, 32, 1 },
   };
   VkCopyImageInfo2 comp_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(ms4_f16),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(ms4_f16),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &comp_region,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &comp_copy);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_copy_image_gfx_calls == 0);

   /* Compressed buffer upload into a multisampled image also fails closed. */
   b2i_info.dstImage = hk_image_to_handle(ms4_f16);
   b2i_region.imageExtent = (VkExtent3D){ 32, 32, 1 };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_copy_buf2img_gfx_calls == 0);

   /* 5. Graphics-only blit fallback fails closed on compute-only. */
   VkImageBlit2 blit_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .srcOffsets = { { 0, 0, 0 }, { 32, 32, 1 } },
      .dstSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .dstOffsets = { { 0, 0, 0 }, { 16, 16, 1 } },
   };
   VkBlitImageInfo2 blit_info = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = hk_image_to_handle(res_f16),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = hk_image_to_handle(res_f16),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &blit_region,
      .filter = VK_FILTER_LINEAR,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdBlitImage2(hk_cmd_buffer_to_handle(cmd), &blit_info);
   assert(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
   assert(vk_meta_blit_calls == 0);

   hk_DestroyImage(device, hk_image_to_handle(img_1x), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_unorm), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_unorm), NULL);
   hk_DestroyImage(device, hk_image_to_handle(ms4_f16), NULL);
   hk_DestroyImage(device, hk_image_to_handle(res_f16), NULL);
   vk_object_base_finish(&src_buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_large_image_clears_and_host_copies(enum agx_chip chip,
                                        enum agx_barrier expected_clear_barrier,
                                        bool run_host_copies)
{
   const uint64_t gib4 = UINT64_C(4) * 1024 * 1024 * 1024;
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->dev.chip = chip;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = &pool->vk;

   /* 1. Uncompressed 16384x16384x1 RGBA32F clear (4 GiB single level):
    * hk_clear_image() must preserve the 64-bit level size instead of
    * truncating 4 GiB to 0 in uint32_t. */
   struct hk_image clear_img = {0};
   clear_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   clear_img.vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
   clear_img.vk.image_type = VK_IMAGE_TYPE_2D;
   clear_img.vk.extent = (VkExtent3D){16384, 16384, 1};
   clear_img.vk.mip_levels = 1;
   clear_img.vk.array_layers = 1;
   clear_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   clear_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   clear_img.plane_count = 1;
   clear_img.planes[0].addr = UINT64_C(0x1000000000);
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   assert(ail_get_level_size_B(&clear_img.planes[0].layout, 0) == gib4);

   const uint32_t clear_color[4] = {0x3f800000u, 0x40000000u, 0x40400000u,
                                    0x40800000u};
   VkImageSubresourceRange range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };

   assert(expected_clear_barrier ==
          (agx_chip_elide_app_dispatch_barrier(dev->dev.chip)
              ? AGX_BARRIER_OVERLAP
              : AGX_BARRIER_ALL));

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fill_dispatch_count == 1);
   assert(fill_dispatches[0].barrier == expected_clear_barrier);
   assert(fill_dispatches[0].grid.count[0] == (uint32_t)(gib4 / 16));
   assert(fill_dispatches[0].grid.count[1] == 1);
   assert(fill_dispatches[0].args.address == clear_img.planes[0].addr);
   assert(fill_dispatches[0].args.layer_stride_uint4 == (uint32_t)(gib4 / 16));

   /* 2. Uncompressed 16384x16384x20 RGBA32F array clear (80 GiB total):
    * exceeds libagx_fill_uint4's 32-bit uint4 index span (64 GiB), so
    * hk_clear_image() must split dispatches per layer with 64-bit addresses. */
   clear_img.vk.array_layers = 20;
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 20,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   range.layerCount = 20;

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fill_dispatch_count == 20);
   for (unsigned l = 0; l < 20; ++l) {
      assert(fill_dispatches[l].barrier == expected_clear_barrier);
      assert(fill_dispatches[l].grid.count[0] == (uint32_t)(gib4 / 16));
      assert(fill_dispatches[l].grid.count[1] == 1);
      assert(fill_dispatches[l].args.address ==
             clear_img.planes[0].addr + (uint64_t)l * gib4);
      assert(fill_dispatches[l].args.layer_stride_uint4 == 0);
   }

   /* 2b. Synthetic single-layer clear with exactly 2^32 uint4s (64 GiB):
    * final element index is UINT32_MAX, so hk_stride_span_fits_u32() is true,
    * yet size_uint4 itself overflows uint32_t and would dispatch grid.x == 0
    * if passed to the unsplit path. Must split into UINT32_MAX + 1 chunks. */
   struct hk_image boundary_img = clear_img;
   boundary_img.vk.array_layers = 1;
   boundary_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&boundary_img.planes[0].layout);
   boundary_img.planes[0].layout.size_B = UINT64_C(1) << 36;
   boundary_img.planes[0].layout.layer_stride_B = UINT64_C(1) << 36;
   boundary_img.planes[0].layout.level_offsets_B[0] = 0;
   boundary_img.planes[0].layout.level_offsets_B[1] = UINT64_C(1) << 36;
   assert(ail_get_level_size_B(&boundary_img.planes[0].layout, 0) ==
          (UINT64_C(1) << 36));
   VkImageSubresourceRange boundary_range = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .baseMipLevel = 0,
      .levelCount = 1,
      .baseArrayLayer = 0,
      .layerCount = 1,
   };
   reset_counters();
   hk_clear_image(cmd, &boundary_img, PIPE_FORMAT_NONE, clear_color,
                  &boundary_range, true);
   assert(fill_dispatch_count == 2);
   assert(fill_dispatches[0].grid.count[0] == UINT32_MAX);
   assert(fill_dispatches[0].grid.count[1] == 1);
   assert(fill_dispatches[0].args.address == boundary_img.planes[0].addr);
   assert(fill_dispatches[0].args.layer_stride_uint4 == 0);
   assert(fill_dispatches[1].grid.count[0] == 1);
   assert(fill_dispatches[1].grid.count[1] == 1);
   assert(fill_dispatches[1].args.address ==
          boundary_img.planes[0].addr + (uint64_t)UINT32_MAX * 16);
   assert(fill_dispatches[1].args.layer_stride_uint4 == 0);

   /* 3. Compressed 20-layer array clear past 64 GiB body span:
    * libagx_fast_clear indexes body in 32-bit uint4 units, so hk_clear_image()
    * must split per-layer with 64-bit body and metadata addresses. */
   clear_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 20,
      .levels = 1,
      .sample_count_sa = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&clear_img.planes[0].layout);
   assert(ail_is_level_logically_compressed(&clear_img.planes[0].layout, 0));

   reset_counters();
   hk_clear_image(cmd, &clear_img, PIPE_FORMAT_NONE, clear_color, &range, true);
   assert(fast_clear_dispatch_count == 20);
   for (unsigned l = 0; l < 20; ++l) {
      assert(fast_clear_dispatches[l].barrier == expected_clear_barrier);
      assert(fast_clear_dispatches[l].grid.count[2] == 1);
      assert(fast_clear_dispatches[l].args.body ==
             clear_img.planes[0].addr +
                (uint64_t)l * clear_img.planes[0].layout.layer_stride_B);
      assert(fast_clear_dispatches[l].args.meta ==
             clear_img.planes[0].addr +
                clear_img.planes[0].layout.metadata_offset_B +
                (uint64_t)l *
                   clear_img.planes[0].layout.compression_layer_stride_B);
      assert(fast_clear_dispatches[l].args.body_layer_stride_uint4 == 0);
      assert(fast_clear_dispatches[l].args.meta_layer_stride_tl == 0);
   }

   /* 3b. Single-layer compressed 4x MSAA 16384x16384 RGBA32F clear (16 GiB):
    * body size exceeds 4 GiB so libagx_fast_clear must widen twiddled *
    * blocksize_B to 64-bit before dividing by sizeof(uint4), while still
    * fitting in one batched dispatch (size_uint4 = 1 GiB <= UINT32_MAX). */
   struct hk_image msaa_comp_img = clear_img;
   msaa_comp_img.vk.array_layers = 1;
   msaa_comp_img.vk.samples = VK_SAMPLE_COUNT_4_BIT;
   msaa_comp_img.planes[0].layout = (struct ail_layout){
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 4,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&msaa_comp_img.planes[0].layout);
   assert(ail_is_level_logically_compressed(&msaa_comp_img.planes[0].layout, 0));
   assert(ail_get_level_size_B(&msaa_comp_img.planes[0].layout, 0) == 4 * gib4);
   reset_counters();
   hk_clear_image(cmd, &msaa_comp_img, PIPE_FORMAT_NONE, clear_color,
                  &boundary_range, true);
   assert(fast_clear_dispatch_count == 1);
   assert(fast_clear_dispatches[0].barrier == expected_clear_barrier);
   assert(fast_clear_dispatches[0].grid.count[0] ==
          ail_metadata_width_tl(&msaa_comp_img.planes[0].layout, 0));
   assert(fast_clear_dispatches[0].grid.count[1] ==
          ail_metadata_height_tl(&msaa_comp_img.planes[0].layout, 0));
   assert(fast_clear_dispatches[0].grid.count[2] == 1);
   assert(fast_clear_dispatches[0].args.body == msaa_comp_img.planes[0].addr);
   assert(fast_clear_dispatches[0].args.meta ==
          msaa_comp_img.planes[0].addr +
             msaa_comp_img.planes[0].layout.metadata_offset_B);
   assert(fast_clear_dispatches[0].args.body_layer_stride_uint4 ==
          (uint32_t)(msaa_comp_img.planes[0].layout.layer_stride_B / 16));

   /* 4. Host image copies across 4 GiB layer strides using sparse anonymous
    * mappings (only the few touched pages fault in). A 32-bit process cannot
    * map 8 GiB, so those builds stop here.
    */
   if (!run_host_copies || sizeof(void *) < 8)
      goto done;

   const size_t map_size = (size_t)(2 * gib4);
   uint8_t *host_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   uint8_t *img_a_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   uint8_t *img_b_buf = mmap(NULL, map_size, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
   assert(host_buf != MAP_FAILED && img_a_buf != MAP_FAILED &&
          img_b_buf != MAP_FAILED);

   struct hk_device_memory mem_a = {.copy_map = img_a_buf};
   struct hk_device_memory mem_b = {.copy_map = img_b_buf};
   struct hk_image img_a = {0};
   struct hk_image img_b = {0};
   const VkDevice vk_dev = hk_device_to_handle(dev);

   const uint32_t pix0[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   const uint32_t pix1[4] = {0xaaaaaaaau, 0xbbbbbbbbu, 0xccccccccu, 0xddddddddu};
   const uint32_t zero_pix[4] = {0, 0, 0, 0};

   /* 4a. Linear 2-layer 16384x16384 RGBA32F (layer_stride_B == 4 GiB) with
    * memoryRowLength = 16384, memoryImageHeight = 16384 (host layer stride ==
    * 4 GiB) and imageOffset.y = 16383 (row offset near 4 GiB). */
   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool tiled = (pass == 1);
      memset(&img_a, 0, sizeof(img_a));
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.vk.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      img_a.vk.image_type = VK_IMAGE_TYPE_2D;
      img_a.vk.extent = (VkExtent3D){16384, 16384, 1};
      img_a.vk.mip_levels = 1;
      img_a.vk.array_layers = 2;
      img_a.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      img_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      img_a.plane_count = 1;
      img_a.planes[0].mem = &mem_a;
      img_a.planes[0].layout = (struct ail_layout){
         .width_px = 16384,
         .height_px = 16384,
         .depth_px = 2,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = tiled ? AIL_TILING_GPU : AIL_TILING_LINEAR,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      };
      ail_make_miptree(&img_a.planes[0].layout);
      assert(img_a.planes[0].layout.layer_stride_B == gib4);

      img_b = img_a;
      img_b.planes[0].mem = &mem_b;

      const uint32_t off_x = tiled ? 3 : 5;
      const uint32_t off_y = tiled ? 7 : 16383;
      const uint64_t elem_off_0 =
         tiled ? ail_get_tiled_element_B(&img_a.planes[0].layout, 0, off_x,
                                         off_y, 0)
               : ail_get_linear_pixel_B(&img_a.planes[0].layout, 0, off_x,
                                        off_y, 0);
      const uint64_t elem_off_1 =
         tiled ? ail_get_tiled_element_B(&img_a.planes[0].layout, 0, off_x,
                                         off_y, 1)
               : ail_get_linear_pixel_B(&img_a.planes[0].layout, 0, off_x,
                                        off_y, 1);
      assert(elem_off_1 == elem_off_0 + gib4);

      memcpy(host_buf, pix0, sizeof(pix0));
      memcpy(host_buf + gib4, pix1, sizeof(pix1));
      memcpy(img_a_buf + elem_off_0, zero_pix, sizeof(zero_pix));
      memcpy(img_a_buf + elem_off_1, zero_pix, sizeof(zero_pix));
      memcpy(img_b_buf + elem_off_0, zero_pix, sizeof(zero_pix));
      memcpy(img_b_buf + elem_off_1, zero_pix, sizeof(zero_pix));

      VkMemoryToImageCopyEXT m2i_region = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = 16384,
         .memoryImageHeight = 16384,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 2,
         },
         .imageOffset = {(int32_t)off_x, (int32_t)off_y, 0},
         .imageExtent = {1, 1, 1},
      };
      VkCopyMemoryToImageInfoEXT m2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
         .dstImage = hk_image_to_handle(&img_a),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &m2i_region,
      };
      assert(hk_CopyMemoryToImageEXT(vk_dev, &m2i_info) == VK_SUCCESS);
      assert(memcmp(img_a_buf + elem_off_0, pix0, sizeof(pix0)) == 0);
      assert(memcmp(img_a_buf + elem_off_1, pix1, sizeof(pix1)) == 0);

      VkImageCopy2 i2i_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = m2i_region.imageSubresource,
         .srcOffset = m2i_region.imageOffset,
         .dstSubresource = m2i_region.imageSubresource,
         .dstOffset = m2i_region.imageOffset,
         .extent = {1, 1, 1},
      };
      VkCopyImageToImageInfoEXT i2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO_EXT,
         .srcImage = hk_image_to_handle(&img_a),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .dstImage = hk_image_to_handle(&img_b),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &i2i_region,
      };
      assert(hk_CopyImageToImageEXT(vk_dev, &i2i_info) == VK_SUCCESS);
      assert(memcmp(img_b_buf + elem_off_0, pix0, sizeof(pix0)) == 0);
      assert(memcmp(img_b_buf + elem_off_1, pix1, sizeof(pix1)) == 0);

      memcpy(host_buf, zero_pix, sizeof(zero_pix));
      memcpy(host_buf + gib4, zero_pix, sizeof(zero_pix));
      VkImageToMemoryCopyEXT i2m_region = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = 16384,
         .memoryImageHeight = 16384,
         .imageSubresource = m2i_region.imageSubresource,
         .imageOffset = m2i_region.imageOffset,
         .imageExtent = {1, 1, 1},
      };
      VkCopyImageToMemoryInfoEXT i2m_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
         .srcImage = hk_image_to_handle(&img_b),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &i2m_region,
      };
      assert(hk_CopyImageToMemoryEXT(vk_dev, &i2m_info) == VK_SUCCESS);
      assert(memcmp(host_buf, pix0, sizeof(pix0)) == 0);
      assert(memcmp(host_buf + gib4, pix1, sizeof(pix1)) == 0);
   }

   /* 4b. Full-row-span > 4 GiB tiled 32bpp host copy:
    * 16384x16384 R8G8B8A8 with memoryRowLength = 1048576 (4 MiB pitch) and
    * extent = {64, 1025, 1} crosses the 4 GiB row-offset boundary at y = 1024.
    * Exercises both full-tile ail_tile_32bpp/ail_detile_32bpp and partial-tile
    * memcpy_small paths without 32-bit (y0 - sy) * linear_pitch_B wraparound. */
   {
      struct hk_image r8_img = {0};
      r8_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      r8_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      r8_img.vk.image_type = VK_IMAGE_TYPE_2D;
      r8_img.vk.extent = (VkExtent3D){16384, 16384, 1};
      r8_img.vk.mip_levels = 1;
      r8_img.vk.array_layers = 1;
      r8_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
      r8_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      r8_img.plane_count = 1;
      r8_img.planes[0].layout = (struct ail_layout){
         .width_px = 16384,
         .height_px = 16384,
         .depth_px = 1,
         .levels = 1,
         .sample_count_sa = 1,
         .tiling = AIL_TILING_GPU,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      };
      ail_make_miptree(&r8_img.planes[0].layout);
      assert(r8_img.planes[0].layout.size_B <= map_size);
      r8_img.planes[0].mem = &mem_a;

      const uint32_t row_len_px = 1048576u; /* 4 MiB linear_pitch_B */
      const uint64_t pitch_B = (uint64_t)row_len_px * 4;
      const uint32_t px_row0 = 0x11223344u;
      const uint32_t px_row1024 = 0xaabbccddu;
      const uint32_t px_zero = 0u;
      memcpy(host_buf, &px_row0, sizeof(px_row0));
      memcpy(host_buf + pitch_B * 1024, &px_row1024, sizeof(px_row1024));

      VkMemoryToImageCopyEXT span_m2i = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = row_len_px,
         .memoryImageHeight = 1025,
         .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .imageOffset = {0, 0, 0},
         .imageExtent = {64, 1025, 1},
      };
      VkCopyMemoryToImageInfoEXT span_m2i_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT,
         .dstImage = hk_image_to_handle(&r8_img),
         .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &span_m2i,
      };
      assert(hk_CopyMemoryToImageEXT(vk_dev, &span_m2i_info) == VK_SUCCESS);

      memcpy(host_buf, &px_zero, sizeof(px_zero));
      memcpy(host_buf + pitch_B * 1024, &px_zero, sizeof(px_zero));

      VkImageToMemoryCopyEXT span_i2m = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT,
         .pHostPointer = host_buf,
         .memoryRowLength = row_len_px,
         .memoryImageHeight = 1025,
         .imageSubresource = span_m2i.imageSubresource,
         .imageOffset = {0, 0, 0},
         .imageExtent = {64, 1025, 1},
      };
      VkCopyImageToMemoryInfoEXT span_i2m_info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT,
         .srcImage = hk_image_to_handle(&r8_img),
         .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .regionCount = 1,
         .pRegions = &span_i2m,
      };
      assert(hk_CopyImageToMemoryEXT(vk_dev, &span_i2m_info) == VK_SUCCESS);

      uint32_t got0 = 0, got1024 = 0;
      memcpy(&got0, host_buf, sizeof(got0));
      memcpy(&got1024, host_buf + pitch_B * 1024, sizeof(got1024));
      assert(got0 == px_row0);
      assert(got1024 == px_row1024);
   }

   munmap(host_buf, map_size);
   munmap(img_a_buf, map_size);
   munmap(img_b_buf, map_size);
done:
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_zero_init_compressed_transition(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferDepthSampleCounts = 1 | 2 | 4;
   pdev->vk.properties.framebufferStencilSampleCounts = 1 | 2 | 4;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   VkDevice device = hk_device_to_handle(dev);

   /* 256x256 mipmapped RGBA8 image in ZERO_INITIALIZED_EXT: levels 0..4
    * (256..16) are compressed, levels 5..8 (8..1) are uncompressed. */
   VkImageCreateInfo color_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 256, 256, 1 },
      .mipLevels = 9,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
   };
   VkImage color_handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &color_info, NULL, &color_handle) ==
          VK_SUCCESS);
   struct hk_image *color = hk_image_from_handle(color_handle);
   assert(color->planes[0].layout.compressed);
   color->planes[0].addr = 0x40000000ull;

   unsigned compressed_levels = 0;
   for (uint32_t l = 0; l < 9; ++l) {
      if (ail_is_level_logically_compressed(&color->planes[0].layout, l))
         compressed_levels++;
   }
   assert(compressed_levels == 5);

   VkImageMemoryBarrier2 bar = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = color_handle,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .baseMipLevel = 0,
         .levelCount = VK_REMAINING_MIP_LEVELS,
         .baseArrayLayer = 0,
         .layerCount = VK_REMAINING_ARRAY_LAYERS,
      },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &bar,
   };

   init_cmd(cmd, pool, dev);
   reset_counters();
   uint8_t dst_kinds = 0;
   const bool needs_init = brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds);
   if (agx_chip_g17_m5(chip)) {
      /* M5 decodes zeroed compression metadata as zero directly. */
      assert(!needs_init);
   } else {
      /* AGX2 and Gen9 initialize only the compressed levels to solid zero. */
      assert(needs_init);
      assert(dst_kinds != 0);
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == compressed_levels);
      assert(fill_dispatch_count == 0);
      const uint32_t expected_mode =
         (uint32_t)ail_tile_mode_solid(PIPE_FORMAT_R8G8B8A8_UNORM);
      for (unsigned l = 0; l < compressed_levels; ++l) {
         assert(fast_clear_dispatches[l].args.a == 0);
         assert(fast_clear_dispatches[l].args.b == 0);
         assert(fast_clear_dispatches[l].args.c == 0);
         assert(fast_clear_dispatches[l].args.d == 0);
         assert(fast_clear_dispatches[l].args.solid_mode == expected_mode);
         assert(fast_clear_dispatches[l].grid.count[0] ==
                ail_metadata_width_tl(&color->planes[0].layout, l));
         assert(fast_clear_dispatches[l].grid.count[1] ==
                ail_metadata_height_tl(&color->planes[0].layout, l));
      }

      /* The image read as zero before the transition, so every later
       * command waits for the initialization, as if the barrier had named
       * ALL_COMMANDS: the CTS samples the image in a fragment shader after
       * a barrier whose only destination stage is the compute shader
       * (memory.zero_initialize_device_memory.image_transition.
       * *_sampled_shader_frag_*). */
      VkImageMemoryBarrier2 all = bar;
      all.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      uint8_t all_src = 0, all_dst = 0;
      brl_sync_image_barrier_kinds(&all, hk_sync_image_class(cmd), &all_src,
                                   &all_dst);
      bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      assert(dst_kinds == all_dst);
      assert(dst_kinds & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG));
      assert(dst_kinds & HK_SYNC_XFER);
      brl_discard_init_record(cmd, &dep, dst_kinds);
      bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

      /* Transitions covering only uncompressed tail mips skip init. */
      bar.subresourceRange.baseMipLevel = 5;
      bar.subresourceRange.levelCount = 4;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));

      /* Discarding to UNDEFINED or staying in ZERO_INITIALIZED_EXT skips init. */
      bar.subresourceRange.baseMipLevel = 0;
      bar.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
      bar.newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      bar.newLayout = VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT;
      assert(!brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
   }
   hk_DestroyImage(device, color_handle, NULL);

   /* Combined D32_SFLOAT_S8_UINT: per-aspect and combined transitions init
    * only the targeted compressed planes. */
   if (!agx_chip_g17_m5(chip)) {
      VkImageCreateInfo ds_info = color_info;
      ds_info.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
      ds_info.extent = (VkExtent3D){ 64, 64, 1 };
      ds_info.mipLevels = 1;
      ds_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkImage ds_handle = VK_NULL_HANDLE;
      assert(hk_CreateImage(device, &ds_info, NULL, &ds_handle) == VK_SUCCESS);
      struct hk_image *ds = hk_image_from_handle(ds_handle);
      assert(ds->plane_count == 2);
      assert(ds->planes[0].layout.compressed);
      ds->planes[0].addr = 0x50000000ull;
      ds->planes[1].addr = 0x51000000ull;

      bar.image = ds_handle;
      bar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      bar.subresourceRange.baseMipLevel = 0;
      bar.subresourceRange.levelCount = 1;

      /* Depth-only barrier touches plane 0 only. */
      bar.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
      reset_counters();
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == 1);
      assert(fill_dispatch_count == 0);
      assert(fast_clear_dispatches[0].args.solid_mode ==
             (uint32_t)ail_tile_mode_solid(PIPE_FORMAT_R32_FLOAT));

      /* Combined depth+stencil barrier touches every compressed plane. */
      bar.subresourceRange.aspectMask =
         VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      const unsigned expected_planes =
         (ds->planes[0].layout.compressed ? 1u : 0u) +
         (ds->planes[1].layout.compressed ? 1u : 0u);
      reset_counters();
      assert(brl_discard_init_prepare(cmd, &dep, 0, &dst_kinds));
      brl_discard_init_record(cmd, &dep, dst_kinds);
      assert(fast_clear_dispatch_count == expected_planes);
      assert(fill_dispatch_count == 0);

      hk_DestroyImage(device, ds_handle, NULL);
   }

   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

static void
test_copy_image_3d_dispatch(enum agx_chip chip)
{
   struct hk_instance instance = {0};
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_pool *pool = calloc(1, sizeof(*pool));
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(pdev && dev && pool && cmd);

   vk_object_base_init(NULL, &instance.vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &instance.vk;
   pdev->dev.chip = chip;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.maxComputeWorkGroupCount[0] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[1] = 65535;
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;
   pdev->vk.properties.framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   pdev->vk.properties.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT;

   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->dev = pdev->dev;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   vk_object_base_init(&dev->vk, &pool->vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   assert(hk_device_init_meta(dev) == VK_SUCCESS);
   VkDevice device = hk_device_to_handle(dev);

   /* 1. Multi-slice BC7 (16 B/block) 2D-array B2I collapses to one 3D dispatch
    *    with exact 64-bit slice strides and aligned width variant > 0. */
   VkImageCreateInfo bc_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_BC7_UNORM_BLOCK,
      .extent = { 64, 64, 1 },
      .mipLevels = 1,
      .arrayLayers = 8,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage bc_handle = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &bc_ci, NULL, &bc_handle) == VK_SUCCESS);
   struct hk_image *bc_img = hk_image_from_handle(bc_handle);
   bc_img->planes[0].addr = 0x20000000ull;

   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.size = 64 * 64 * 8;
   buf.vk.device_address = 0x10000000ull;

   VkBufferImageCopy2 reg = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = 0,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 8,
      },
      .imageExtent = { 64, 64, 1 },
   };
   VkCopyBufferToImageInfo2 b2i = {
      .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
      .srcBuffer = hk_buffer_to_handle(&buf),
      .dstImage = bc_handle,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &reg,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_grid.count[2] == 8);
   assert(last_copy_image_args.slice_count == 8);
   assert(last_copy_image_args.dest_slice_stride_B ==
          bc_img->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.src_slice_stride_B == 16 * 16 * 16);
   assert(last_copy_image_idx != LIBAGX_COPY_IMAGE_0);

   /* 2. slice_count > maxComputeWorkGroupCount[2] falls back to per-slice
    *    dispatches cleanly. */
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 4;
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 8);
   assert(last_copy_image_grid.count[2] == 1);
   pdev->vk.properties.maxComputeWorkGroupCount[2] = 65535;

   /* 3. Multi-slice sub-region raw 3D image-to-image copy collapses to one 3D
    *    dispatch with exact first-slice offsets and layer strides (sub-rect
    *    disables linear_slice_B). */
   VkImageCreateInfo img3d_ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_3D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64, 64, 8 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   VkImage src3d_h = VK_NULL_HANDLE, dst3d_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &img3d_ci, NULL, &src3d_h) == VK_SUCCESS);
   assert(hk_CreateImage(device, &img3d_ci, NULL, &dst3d_h) == VK_SUCCESS);
   struct hk_image *src3d = hk_image_from_handle(src3d_h);
   struct hk_image *dst3d = hk_image_from_handle(dst3d_h);
   src3d->planes[0].addr = 0x30000000ull;
   dst3d->planes[0].addr = 0x40000000ull;

   VkImageCopy2 ic = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffset = { 4, 4, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstOffset = { 8, 8, 2 },
      .extent = { 32, 32, 5 },
   };
   VkCopyImageInfo2 ci2 = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = src3d_h,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = dst3d_h,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &ic,
   };
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyImage2(hk_cmd_buffer_to_handle(cmd), &ci2);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_grid.count[2] == 5);
   assert(last_copy_image_args.slice_count == 5);
   assert(last_copy_image_args.src_slice_stride_B ==
          src3d->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.dest_slice_stride_B ==
          dst3d->planes[0].layout.layer_stride_B);
   assert(last_copy_image_args.src ==
          src3d->planes[0].addr + ail_get_layer_level_B(&src3d->planes[0].layout, 1, 0));
   assert(last_copy_image_args.dest ==
          dst3d->planes[0].addr + ail_get_layer_level_B(&dst3d->planes[0].layout, 2, 0));

   /* 4. Misaligned slice stride (e.g. non-multiple-of-16 base or stride) forces
    *    width variant 0 when slice_count > 1. */
   VkImageCreateInfo bc_lin_ci = bc_ci;
   bc_lin_ci.arrayLayers = 4;
   bc_lin_ci.extent = (VkExtent3D){ 16, 16, 1 };
   VkImage bc2_h = VK_NULL_HANDLE;
   assert(hk_CreateImage(device, &bc_lin_ci, NULL, &bc2_h) == VK_SUCCESS);
   struct hk_image *bc2 = hk_image_from_handle(bc2_h);
   bc2->planes[0].addr = 0x50000000ull;
   /* Make destination layer_stride_B misaligned to 16B to verify slice-stride
    * alignment downgrade in hk_dispatch_raw_image_copy(). */
   bc2->planes[0].layout.layer_stride_B += 8;
   reg.imageSubresource.layerCount = 4;
   reg.imageExtent = (VkExtent3D){ 16, 16, 1 };
   b2i.dstImage = bc2_h;
   reset_counters();
   init_cmd(cmd, pool, dev);
   hk_CmdCopyBufferToImage2(hk_cmd_buffer_to_handle(cmd), &b2i);
   assert(cmd->vk.record_result == VK_SUCCESS);
   assert(copy_image_dispatches == 1);
   assert(last_copy_image_idx == LIBAGX_COPY_IMAGE_0);

   hk_DestroyImage(device, bc2_h, NULL);
   hk_DestroyImage(device, dst3d_h, NULL);
   hk_DestroyImage(device, src3d_h, NULL);
   hk_DestroyImage(device, bc_handle, NULL);
   vk_object_base_finish(&buf.vk.base);
   vk_object_base_finish(&cmd->vk.base);
   vk_object_base_finish(&pool->vk.base);
   hk_device_finish_meta(dev);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance.vk.base);
   free(cmd);
   free(pool);
   free(dev);
   free(pdev);
}

int
main(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i)
      test_chip(chips[i]);

   test_large_image_clears_and_host_copies(AGX_CHIP_G14G, AGX_BARRIER_ALL, false);
   test_large_image_clears_and_host_copies(AGX_CHIP_G17P, AGX_BARRIER_OVERLAP,
                                           true);
   test_large_image_clears_and_host_copies(AGX_CHIP_G17S, AGX_BARRIER_OVERLAP,
                                           false);
   test_large_image_clears_and_host_copies(AGX_CHIP_G18G, AGX_BARRIER_ALL, false);
   test_zero_init_compressed_transition(AGX_CHIP_G14G);
   test_zero_init_compressed_transition(AGX_CHIP_G17P);
   test_zero_init_compressed_transition(AGX_CHIP_G17S);
   test_copy_image_3d_dispatch(AGX_CHIP_G17P);

   return 0;
}
