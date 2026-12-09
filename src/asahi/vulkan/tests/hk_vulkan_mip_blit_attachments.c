/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that standalone compute mipmap blits on AGX3B (G17P) record their
 * source and destination images in DRM_ASAHI_SET_COMPUTE_ATTACHMENTS across
 * all three compute blit paths:
 *   1. compressed exact-2x2 block-mip (hk_g17p_block_mip_region)
 *   2. compressed odd and compressed-to-plain raw writes (hk_compressed_mip_blit)
 *   3. uncompressed GPU-tiled even and odd downsamples (hk_g17p_compute_blit)
 *
 * Also verify that filling the 16-entry kernel attachment limit with disjoint
 * two-image blits splits the compute stream before a 9th blit or a distinct
 * trailing transfer so every range reaches the submitted payloads without
 * truncation or re-merging past the limit.
 *
 * Nothing executes on the GPU, so the test runs under the no-op DRM shim and
 * inspects the submitted command stream via ASAHI_SHIM_SUBMIT_LOG.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL: %s: %d\n", #call, r_);                         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* sizeof(struct drm_asahi_attachment) == 24 bytes in the UAPI */
#define ATTACHMENT_BYTES     24u
#define MAX_ATT_PER_CMD      16u
#define MAX_LOGGED_RANGES    128u

struct att_range {
   uint64_t ptr;
   uint64_t size;
};

struct submit_log_summary {
   unsigned compute_cmds;
   unsigned render_cmds;
   unsigned att_cmds;
   unsigned empty_att_cmds;
   unsigned min_att_per_cmd;
   unsigned max_att_per_cmd;
   unsigned last_att_size;
   unsigned range_count;
   struct att_range ranges[MAX_LOGGED_RANGES];
};

static VkPhysicalDevice pdev;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "FAIL: no memory type for %#x\n", flags);
   exit(1);
}

static VkImage
image_create(uint32_t w, uint32_t h, uint32_t levels, VkImageUsageFlags usage,
             VkDeviceMemory *mem_out)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {w, h, 1},
      .mipLevels = levels,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &info, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex =
         memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, mem_out));
   CHECK(vkBindImageMemory(dev, image, *mem_out, 0));
   return image;
}

static VkBuffer
buffer_create_bda(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkDeviceMemory *mem_out, uint64_t *addr_out)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &info, NULL, &buf));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, buf, &req);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = req.size,
      .memoryTypeIndex =
         memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, mem_out));
   CHECK(vkBindBufferMemory(dev, buf, *mem_out, 0));
   const VkBufferDeviceAddressInfo bda = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buf,
   };
   *addr_out = vkGetBufferDeviceAddress(dev, &bda);
   return buf;
}

static void
transition_images_to_general(const VkImage *images, unsigned count)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &bi));

   VkImageMemoryBarrier *barriers = calloc(count, sizeof(*barriers));
   if (!barriers) {
      perror("calloc");
      exit(1);
   }
   for (unsigned i = 0; i < count; ++i) {
      barriers[i] = (VkImageMemoryBarrier){
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .srcAccessMask = 0,
         .dstAccessMask =
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = images[i],
         .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
         },
      };
   }
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                        count, barriers);
   free(barriers);
   CHECK(vkEndCommandBuffer(cmd));

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cmd);
}

static void
truncate_log(const char *log_path)
{
   FILE *trunc = fopen(log_path, "w");
   if (!trunc) {
      perror("fopen");
      exit(1);
   }
   fclose(trunc);
}

static void
parse_submit_log(const char *log_path, struct submit_log_summary *out)
{
   memset(out, 0, sizeof(*out));
   FILE *log = fopen(log_path, "r");
   if (!log) {
      perror("fopen");
      exit(1);
   }

   char line[512];
   while (fgets(line, sizeof(line), log)) {
      if (strstr(line, "  cmd compute ")) {
         out->compute_cmds++;
      } else if (strstr(line, "  cmd render ")) {
         out->render_cmds++;
      } else if (strstr(line, "  cmd set-compute-attachments ")) {
         unsigned type = 0, size = 0;
         if (sscanf(line, "  cmd set-compute-attachments type=%u size=%u",
                    &type, &size) == 2) {
            out->att_cmds++;
            out->last_att_size = size;
            const unsigned count = size / ATTACHMENT_BYTES;
            if (count == 0)
               out->empty_att_cmds++;
            if (out->att_cmds == 1 || count < out->min_att_per_cmd)
               out->min_att_per_cmd = count;
            if (count > out->max_att_per_cmd)
               out->max_att_per_cmd = count;
         }
      } else if (strstr(line, "    attachment ")) {
         unsigned idx = 0;
         unsigned long long ptr = 0, size = 0;
         if (sscanf(line, "    attachment %u ptr=0x%llx size=0x%llx", &idx,
                    &ptr, &size) == 3) {
            if (out->range_count >= MAX_LOGGED_RANGES) {
               fprintf(stderr, "FAIL: logged attachment overflow\n");
               exit(1);
            }
            out->ranges[out->range_count++] = (struct att_range){
               .ptr = (uint64_t)ptr,
               .size = (uint64_t)size,
            };
         }
      }
   }
   fclose(log);
}

static bool
range_is_covered(const struct submit_log_summary *log, struct att_range want)
{
   const uint64_t want_end = want.ptr + want.size;
   for (unsigned i = 0; i < log->range_count; ++i) {
      const uint64_t have_start = log->ranges[i].ptr;
      const uint64_t have_end = have_start + log->ranges[i].size;
      if (have_start <= want.ptr && want_end <= have_end)
         return true;
   }
   return false;
}

static bool
ranges_touch(struct att_range a, struct att_range b)
{
   return a.ptr <= b.ptr + b.size && b.ptr <= a.ptr + a.size;
}

static void
check_blit_submit(const char *name, const char *log_path, VkImage src,
                  uint32_t src_level, uint32_t sw, uint32_t sh, VkImage dst,
                  uint32_t dst_level, uint32_t dw, uint32_t dh,
                  unsigned expected_attachments,
                  struct att_range *ranges_out)
{
   truncate_log(log_path);

   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &bi));

   const VkImageBlit blit = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_level, 0, 1},
      .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_level, 0, 1},
      .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}},
   };
   vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst,
                  VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
   CHECK(vkEndCommandBuffer(cmd));

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cmd);

   struct submit_log_summary log;
   parse_submit_log(log_path, &log);

   const unsigned want_size = expected_attachments * ATTACHMENT_BYTES;
   if (log.compute_cmds != 1 || log.render_cmds != 0 || log.att_cmds != 1 ||
       log.last_att_size != want_size ||
       log.range_count != expected_attachments) {
      fprintf(stderr,
              "FAIL: %s: compute=%u (want 1) render=%u (want 0) "
              "set-compute-attachments=%u (want 1) size=%u (want %u) "
              "ranges=%u (want %u)\n",
              name, log.compute_cmds, log.render_cmds, log.att_cmds,
              log.last_att_size, want_size, log.range_count,
              expected_attachments);
      exit(1);
   }
   for (unsigned i = 0; i < log.range_count; ++i) {
      if (!log.ranges[i].ptr || !log.ranges[i].size) {
         fprintf(stderr, "FAIL: %s: empty attachment range %u\n", name, i);
         exit(1);
      }
      if (ranges_out)
         ranges_out[i] = log.ranges[i];
   }
   if (name) {
      printf("PASS: %s (compute=%u, set-compute-attachments size=%u)\n", name,
             log.compute_cmds, log.last_att_size);
   }
}

static void
probe_copy_image_ranges(const char *log_path, VkImage src, VkImage dst,
                        uint32_t w, uint32_t h, struct att_range ranges_out[2])
{
   truncate_log(log_path);

   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &bi));

   const VkImageCopy copy = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {w, h, 1},
   };
   vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_GENERAL, dst,
                  VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
   CHECK(vkEndCommandBuffer(cmd));

   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cmd);

   struct submit_log_summary log;
   parse_submit_log(log_path, &log);
   if (log.compute_cmds != 1 || log.render_cmds != 0 || log.att_cmds != 1 ||
       log.range_count != 2) {
      fprintf(stderr,
              "FAIL: probe-copy-image: compute=%u render=%u att_cmds=%u "
              "ranges=%u\n",
              log.compute_cmds, log.render_cmds, log.att_cmds, log.range_count);
      exit(1);
   }
   ranges_out[0] = log.ranges[0];
   ranges_out[1] = log.ranges[1];
}

struct blit_pair {
   VkImage src;
   VkImage dst;
   VkDeviceMemory src_mem;
   VkDeviceMemory dst_mem;
   uint32_t sw, sh;
   uint32_t dw, dh;
   struct att_range ranges[2];
};

static void
create_blit_pair(struct blit_pair *p, uint32_t sw, uint32_t sh,
                 VkImageUsageFlags src_usage, uint32_t dw, uint32_t dh,
                 VkImageUsageFlags dst_usage)
{
   p->sw = sw;
   p->sh = sh;
   p->dw = dw;
   p->dh = dh;
   p->src = image_create(sw, sh, 1, src_usage, &p->src_mem);
   p->dst = image_create(dw, dh, 1, dst_usage, &p->dst_mem);
}

static void
destroy_blit_pair(struct blit_pair *p)
{
   vkDestroyImage(dev, p->src, NULL);
   vkDestroyImage(dev, p->dst, NULL);
   vkFreeMemory(dev, p->src_mem, NULL);
   vkFreeMemory(dev, p->dst_mem, NULL);
}

static void
record_blit_pair(VkCommandBuffer cmd, const struct blit_pair *p)
{
   const VkImageBlit blit = {
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .srcOffsets = {{0, 0, 0}, {(int32_t)p->sw, (int32_t)p->sh, 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstOffsets = {{0, 0, 0}, {(int32_t)p->dw, (int32_t)p->dh, 1}},
   };
   vkCmdBlitImage(cmd, p->src, VK_IMAGE_LAYOUT_GENERAL, p->dst,
                  VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
}

static void
verify_split_submit(const char *name, const char *log_path,
                    const struct att_range *expected, unsigned expected_count)
{
   struct submit_log_summary log;
   parse_submit_log(log_path, &log);

   if (log.render_cmds != 0 || log.compute_cmds < 2 ||
       log.att_cmds != log.compute_cmds ||
       log.max_att_per_cmd > MAX_ATT_PER_CMD) {
      fprintf(stderr,
              "FAIL: %s: compute=%u (want >=2) render=%u (want 0) "
              "att_cmds=%u (want %u) max_att_per_cmd=%u (want <=%u)\n",
              name, log.compute_cmds, log.render_cmds, log.att_cmds,
              log.compute_cmds, log.max_att_per_cmd, MAX_ATT_PER_CMD);
      exit(1);
   }

   for (unsigned i = 0; i < expected_count; ++i) {
      if (!range_is_covered(&log, expected[i])) {
         fprintf(stderr,
                 "FAIL: %s: expected attachment %u [0x%llx, +0x%llx) missing "
                 "from submitted payload (compute=%u, total_ranges=%u)\n",
                 name, i, (unsigned long long)expected[i].ptr,
                 (unsigned long long)expected[i].size, log.compute_cmds,
                 log.range_count);
         exit(1);
      }
   }

   printf("PASS: %s (compute=%u, max_att_per_cmd=%u, verified_ranges=%u/%u)\n",
          name, log.compute_cmds, log.max_att_per_cmd, expected_count,
          log.range_count);
}

static void
test_multi_blit_attachment_limit(const char *log_path,
                                 VkImageUsageFlags comp_usage,
                                 VkImageUsageFlags plain_usage)
{
   /* Eight disjoint two-image blits fill the 16-entry kernel attachment limit
    * on a single compute stream; three more pairs exercise crossing the limit
    * via each compute blit path (block-mip, compressed-to-plain raw, plain
    * odd), plus a distinct trailing vkCmdFillBuffer and vkCmdCopyImage. */
   struct blit_pair pairs[11];
   VkImage all_images[24];
   unsigned img_count = 0;

   /* Pairs 0..7: mix of all three compute blit paths filling 16 slots. */
   for (unsigned i = 0; i < 8; ++i) {
      if (i < 3) {
         create_blit_pair(&pairs[i], 256, 256, comp_usage, 128, 128,
                          comp_usage);
      } else if (i < 6) {
         create_blit_pair(&pairs[i], 256, 256, comp_usage, 128, 128,
                          plain_usage);
      } else {
         create_blit_pair(&pairs[i], 129, 127, plain_usage, 64, 63,
                          plain_usage);
      }
      all_images[img_count++] = pairs[i].src;
      all_images[img_count++] = pairs[i].dst;
   }

   /* Pair 8: compressed exact-2x2 block-mip (hk_g17p_block_mip_region). */
   create_blit_pair(&pairs[8], 256, 256, comp_usage, 128, 128, comp_usage);
   /* Pair 9: compressed-to-plain raw (hk_compressed_mip_blit). */
   create_blit_pair(&pairs[9], 256, 256, comp_usage, 128, 128, plain_usage);
   /* Pair 10: uncompressed GPU-tiled odd (hk_g17p_compute_blit). */
   create_blit_pair(&pairs[10], 129, 127, plain_usage, 64, 63, plain_usage);
   for (unsigned i = 8; i < 11; ++i) {
      all_images[img_count++] = pairs[i].src;
      all_images[img_count++] = pairs[i].dst;
   }

   VkDeviceMemory copy_src_mem, copy_dst_mem;
   VkImage copy_src = image_create(256, 256, 1, comp_usage, &copy_src_mem);
   VkImage copy_dst = image_create(256, 256, 1, comp_usage, &copy_dst_mem);
   all_images[img_count++] = copy_src;
   all_images[img_count++] = copy_dst;

   transition_images_to_general(all_images, img_count);

   const VkDeviceSize fill_size = 64 * 1024;
   VkDeviceMemory fill_mem;
   uint64_t fill_va = 0;
   VkBuffer fill_buf =
      buffer_create_bda(fill_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &fill_mem,
                        &fill_va);
   const struct att_range fill_range = {
      .ptr = fill_va,
      .size = fill_size,
   };

   /* Probe exact driver-recorded spans for every pair so the combined submits
    * below can verify exact range coverage and pairwise disjointness. */
   for (unsigned i = 0; i < 11; ++i) {
      check_blit_submit(NULL, log_path, pairs[i].src, 0, pairs[i].sw,
                        pairs[i].sh, pairs[i].dst, 0, pairs[i].dw, pairs[i].dh,
                        2, pairs[i].ranges);
   }
   struct att_range copy_ranges[2];
   probe_copy_image_ranges(log_path, copy_src, copy_dst, 256, 256, copy_ranges);

   struct att_range all_expected[25];
   unsigned all_n = 0;
   for (unsigned i = 0; i < 11; ++i) {
      all_expected[all_n++] = pairs[i].ranges[0];
      all_expected[all_n++] = pairs[i].ranges[1];
   }
   all_expected[all_n++] = fill_range;
   all_expected[all_n++] = copy_ranges[0];
   all_expected[all_n++] = copy_ranges[1];
   for (unsigned i = 0; i < all_n; ++i) {
      for (unsigned j = i + 1; j < all_n; ++j) {
         if (ranges_touch(all_expected[i], all_expected[j])) {
            fprintf(stderr,
                    "FAIL: multi-blit setup ranges %u and %u overlap/touch\n",
                    i, j);
            exit(1);
         }
      }
   }

   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };

   /* Subtest A: 8 disjoint two-image blits fill the 16-entry limit, followed
    * directly by a distinct vkCmdFillBuffer and a distinct vkCmdCopyImage in
    * the same command buffer. */
   {
      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      for (unsigned i = 0; i < 8; ++i)
         record_blit_pair(cmd, &pairs[i]);
      vkCmdFillBuffer(cmd, fill_buf, 0, fill_size, 0x12345678u);
      const VkImageCopy copy = {
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {256, 256, 1},
      };
      vkCmdCopyImage(cmd, copy_src, VK_IMAGE_LAYOUT_GENERAL, copy_dst,
                     VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      struct att_range expected[19];
      unsigned n = 0;
      for (unsigned i = 0; i < 8; ++i) {
         expected[n++] = pairs[i].ranges[0];
         expected[n++] = pairs[i].ranges[1];
      }
      expected[n++] = fill_range;
      expected[n++] = copy_ranges[0];
      expected[n++] = copy_ranges[1];
      verify_split_submit("multi-blit-8-plus-trailing-transfers", log_path,
                          expected, n);
   }

   /* Subtest B: 8 disjoint two-image blits followed by a 9th disjoint blit on
    * each of the three compute blit paths plus a trailing vkCmdFillBuffer. */
   const char *ninth_names[3] = {
      "multi-blit-overflow-block-mip-plus-fill",
      "multi-blit-overflow-compressed-raw-plus-fill",
      "multi-blit-overflow-plain-odd-plus-fill",
   };
   for (unsigned p = 0; p < 3; ++p) {
      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      for (unsigned i = 0; i < 8; ++i)
         record_blit_pair(cmd, &pairs[i]);
      record_blit_pair(cmd, &pairs[8 + p]);
      vkCmdFillBuffer(cmd, fill_buf, 0, fill_size, 0xdeadbeefu);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      struct att_range expected[19];
      unsigned n = 0;
      for (unsigned i = 0; i < 8; ++i) {
         expected[n++] = pairs[i].ranges[0];
         expected[n++] = pairs[i].ranges[1];
      }
      expected[n++] = pairs[8 + p].ranges[0];
      expected[n++] = pairs[8 + p].ranges[1];
      expected[n++] = fill_range;
      verify_split_submit(ninth_names[p], log_path, expected, n);
   }

   /* Subtest C: query-result copy + 7 disjoint two-image blits + 1 fill fill
    * all 16 attachment entries, followed by a second query-result copy without
    * WAIT (17th range). Must split before the second query copy so neither
    * query destination is dropped. */
   {
      const VkQueryPoolCreateInfo qpci = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_TIMESTAMP,
         .queryCount = 2,
      };
      VkQueryPool qpool;
      CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qpool));

      const VkDeviceSize qbuf_size = 4096;
      VkDeviceMemory qmem_a, qmem_b;
      uint64_t qva_a = 0, qva_b = 0;
      VkBuffer qbuf_a = buffer_create_bda(
         qbuf_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &qmem_a, &qva_a);
      VkBuffer qbuf_b = buffer_create_bda(
         qbuf_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &qmem_b, &qva_b);
      const struct att_range qrange_a = {.ptr = qva_a, .size = 8};
      const struct att_range qrange_b = {.ptr = qva_b, .size = 8};

      /* Reset the pool in a separate submit so the tested CB starts empty. */
      VkCommandBuffer reset_cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &reset_cmd));
      CHECK(vkBeginCommandBuffer(reset_cmd, &bi));
      vkCmdResetQueryPool(reset_cmd, qpool, 0, 2);
      CHECK(vkEndCommandBuffer(reset_cmd));
      const VkSubmitInfo rsi = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &reset_cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &rsi, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &reset_cmd);

      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      vkCmdCopyQueryPoolResults(cmd, qpool, 0, 1, qbuf_a, 0, 8,
                                VK_QUERY_RESULT_64_BIT);
      for (unsigned i = 0; i < 7; ++i)
         record_blit_pair(cmd, &pairs[i]);
      vkCmdFillBuffer(cmd, fill_buf, 0, fill_size, 0x12345678u);
      vkCmdCopyQueryPoolResults(cmd, qpool, 1, 1, qbuf_b, 0, 8,
                                VK_QUERY_RESULT_64_BIT);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      struct att_range expected[17];
      unsigned n = 0;
      expected[n++] = qrange_a;
      for (unsigned i = 0; i < 7; ++i) {
         expected[n++] = pairs[i].ranges[0];
         expected[n++] = pairs[i].ranges[1];
      }
      expected[n++] = fill_range;
      expected[n++] = qrange_b;
      verify_split_submit("multi-blit-query-copy-overflow-17", log_path,
                          expected, n);

      vkDestroyBuffer(dev, qbuf_a, NULL);
      vkDestroyBuffer(dev, qbuf_b, NULL);
      vkFreeMemory(dev, qmem_a, NULL);
      vkFreeMemory(dev, qmem_b, NULL);
      vkDestroyQueryPool(dev, qpool, NULL);
   }

   /* Subtest D: 8 disjoint two-image blits fill all 16 attachment entries,
    * followed directly by a disjoint vkCmdCopyImage (entries 17-18). */
   {
      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      for (unsigned i = 0; i < 8; ++i)
         record_blit_pair(cmd, &pairs[i]);
      const VkImageCopy copy = {
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .extent = {256, 256, 1},
      };
      vkCmdCopyImage(cmd, copy_src, VK_IMAGE_LAYOUT_GENERAL, copy_dst,
                     VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      struct att_range expected[18];
      unsigned n = 0;
      for (unsigned i = 0; i < 8; ++i) {
         expected[n++] = pairs[i].ranges[0];
         expected[n++] = pairs[i].ranges[1];
      }
      expected[n++] = copy_ranges[0];
      expected[n++] = copy_ranges[1];
      verify_split_submit("multi-blit-8-plus-trailing-copy-image", log_path,
                          expected, n);
   }

   vkDestroyBuffer(dev, fill_buf, NULL);
   vkFreeMemory(dev, fill_mem, NULL);
   vkDestroyImage(dev, copy_src, NULL);
   vkDestroyImage(dev, copy_dst, NULL);
   vkFreeMemory(dev, copy_src_mem, NULL);
   vkFreeMemory(dev, copy_dst_mem, NULL);
   for (unsigned i = 0; i < 11; ++i)
      destroy_blit_pair(&pairs[i]);
}

static VkImage
image_create_ex(VkFormat format, uint32_t w, uint32_t h, uint32_t levels,
                uint32_t layers, VkImageUsageFlags usage,
                VkDeviceMemory *mem_out)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {w, h, 1},
      .mipLevels = levels,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &info, NULL, &image));
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex =
         memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   CHECK(vkAllocateMemory(dev, &alloc, NULL, mem_out));
   CHECK(vkBindImageMemory(dev, image, *mem_out, 0));
   return image;
}

static void
verify_every_compute_has_attachments(const char *name, const char *log_path,
                                     unsigned min_compute_cmds,
                                     unsigned min_att_per_cmd)
{
   struct submit_log_summary log;
   parse_submit_log(log_path, &log);

   if (log.compute_cmds < min_compute_cmds || log.render_cmds != 0 ||
       log.att_cmds < min_compute_cmds || log.empty_att_cmds != 0 ||
       log.min_att_per_cmd < min_att_per_cmd) {
      fprintf(stderr,
              "FAIL: %s: compute=%u (want >=%u) render=%u (want 0) "
              "set-compute-attachments=%u empty=%u min_att=%u (want >=%u)\n",
              name, log.compute_cmds, min_compute_cmds, log.render_cmds,
              log.att_cmds, log.empty_att_cmds, log.min_att_per_cmd,
              min_att_per_cmd);
      exit(1);
   }
   printf("PASS: %s (compute=%u, set-compute-attachments=%u, min_att=%u)\n",
          name, log.compute_cmds, log.att_cmds, log.min_att_per_cmd);
}

static void
test_g18g_meta_loop_split(const char *log_path)
{
   const VkCommandBufferAllocateInfo cai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   const VkImageUsageFlags plain_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT;

   /* 1. 65 layers crosses HK_G18_BATCH_LAUNCHES (64), rotating the compute
    *    stream inside hk_g17p_copy_uncompressed_buffer_to_image()'s tiled
    *    slice loop. Every emitted compute stream must carry the destination
    *    image in DRM_ASAHI_SET_COMPUTE_ATTACHMENTS. */
   {
      const uint32_t layers = 65;
      VkDeviceMemory img_mem, buf_mem;
      VkImage img = image_create_ex(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, layers,
                                    plain_usage, &img_mem);
      uint64_t buf_addr = 0;
      VkBuffer buf = buffer_create_bda((VkDeviceSize)layers * 64 * 64 * 4,
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                       &buf_mem, &buf_addr);
      transition_images_to_general(&img, 1);

      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      const VkBufferImageCopy region = {
         .bufferOffset = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers},
         .imageExtent = {64, 64, 1},
      };
      vkCmdCopyBufferToImage(cmd, buf, img, VK_IMAGE_LAYOUT_GENERAL, 1,
                             &region);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      verify_every_compute_has_attachments("g18g-tiled-upload-65-layers-split",
                                           log_path, 2, 1);

      vkDestroyBuffer(dev, buf, NULL);
      vkFreeMemory(dev, buf_mem, NULL);
      vkDestroyImage(dev, img, NULL);
      vkFreeMemory(dev, img_mem, NULL);
   }

   /* 2. 63-layer tiled upload to img_a followed by a 2-layer tiled upload to
    *    img_b in the same command buffer: img_b's slice 0 is launch 64 and
    *    seals stream 1, while slice 1 rotates to stream 2. Stream 1 must carry
    *    both img_a and img_b (2 attachments) and stream 2 must carry img_b (1).
    *    Without per-dispatch recording, stream 1 only carries img_a. */
   {
      VkDeviceMemory a_mem, b_mem, buf_mem;
      VkImage img_a = image_create_ex(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 63,
                                      plain_usage, &a_mem);
      VkImage img_b = image_create_ex(VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 2,
                                      plain_usage, &b_mem);
      uint64_t buf_addr = 0;
      VkBuffer buf = buffer_create_bda((VkDeviceSize)63 * 64 * 64 * 4,
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                       &buf_mem, &buf_addr);
      const VkImage imgs[2] = {img_a, img_b};
      transition_images_to_general(imgs, 2);

      truncate_log(log_path);
      VkCommandBuffer cmd;
      CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
      CHECK(vkBeginCommandBuffer(cmd, &bi));
      const VkBufferImageCopy reg_a = {
         .bufferOffset = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 63},
         .imageExtent = {64, 64, 1},
      };
      const VkBufferImageCopy reg_b = {
         .bufferOffset = 0,
         .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
         .imageExtent = {64, 64, 1},
      };
      vkCmdCopyBufferToImage(cmd, buf, img_a, VK_IMAGE_LAYOUT_GENERAL, 1,
                             &reg_a);
      vkCmdCopyBufferToImage(cmd, buf, img_b, VK_IMAGE_LAYOUT_GENERAL, 1,
                             &reg_b);
      CHECK(vkEndCommandBuffer(cmd));

      const VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1,
         .pCommandBuffers = &cmd,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      struct submit_log_summary log;
      parse_submit_log(log_path, &log);
      if (log.compute_cmds != 2 || log.render_cmds != 0 || log.att_cmds != 2 ||
          log.empty_att_cmds != 0 || log.min_att_per_cmd != 1 ||
          log.max_att_per_cmd != 2 || log.range_count != 3) {
         fprintf(stderr,
                 "FAIL: g18g-tiled-upload-straddle-boundary: compute=%u "
                 "(want 2) render=%u (want 0) att_cmds=%u empty=%u "
                 "min_att=%u (want 1) max_att=%u (want 2) ranges=%u (want 3)\n",
                 log.compute_cmds, log.render_cmds, log.att_cmds,
                 log.empty_att_cmds, log.min_att_per_cmd, log.max_att_per_cmd,
                 log.range_count);
         exit(1);
      }
      printf("PASS: g18g-tiled-upload-straddle-boundary (compute=%u, "
             "min_att=%u, max_att=%u, ranges=%u)\n",
             log.compute_cmds, log.min_att_per_cmd, log.max_att_per_cmd,
             log.range_count);

      vkDestroyBuffer(dev, buf, NULL);
      vkFreeMemory(dev, buf_mem, NULL);
      vkDestroyImage(dev, img_a, NULL);
      vkDestroyImage(dev, img_b, NULL);
      vkFreeMemory(dev, a_mem, NULL);
      vkFreeMemory(dev, b_mem, NULL);
   }
}

int
main(int argc, char **argv)
{
   const bool mode_g18g_loop =
      argc > 1 && strcmp(argv[1], "--g18g-loop-split") == 0;
   const char *tmpdir = getenv("TMPDIR");
   if (!tmpdir || !*tmpdir)
      tmpdir = "/tmp";
   char log_path[256];
   snprintf(log_path, sizeof(log_path), "%s/brl-mip-blit-att-XXXXXX", tmpdir);
   int fd = mkstemp(log_path);
   if (fd < 0) {
      perror("mkstemp");
      return 1;
   }
   close(fd);
   setenv("ASAHI_SHIM_SUBMIT_LOG", log_path, 1);

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   CHECK(vkEnumeratePhysicalDevices(instance, &count, &pdev));

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .bufferDeviceAddress = VK_TRUE,
   };
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &vk12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
   };
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);

   const VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

   if (mode_g18g_loop) {
      test_g18g_meta_loop_split(log_path);
      vkDestroyCommandPool(dev, pool, NULL);
      vkDestroyDevice(dev, NULL);
      vkDestroyInstance(instance, NULL);
      unlink(log_path);
      return 0;
   }

   const VkImageUsageFlags comp_usage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   const VkImageUsageFlags plain_usage = comp_usage | VK_IMAGE_USAGE_STORAGE_BIT;

   VkDeviceMemory comp_even_mem, comp_odd_mem, plain_even_mem, plain_odd_src_mem,
      plain_odd_dst_mem;
   VkImage comp_even = image_create(256, 256, 2, comp_usage, &comp_even_mem);
   VkImage comp_odd = image_create(129, 127, 2, comp_usage, &comp_odd_mem);
   VkImage plain_even = image_create(256, 256, 2, plain_usage, &plain_even_mem);
   VkImage plain_odd_src =
      image_create(129, 127, 1, plain_usage, &plain_odd_src_mem);
   VkImage plain_odd_dst =
      image_create(64, 63, 1, plain_usage, &plain_odd_dst_mem);

   const VkImage standalone_images[] = {
      comp_even, comp_odd, plain_even, plain_odd_src, plain_odd_dst,
   };
   transition_images_to_general(standalone_images,
                                sizeof(standalone_images) /
                                   sizeof(standalone_images[0]));

   /* 1. Compressed exact-2x2 block-mip (hk_g17p_block_mip_region), same image */
   check_blit_submit("compressed-block-mip-same-image", log_path, comp_even, 0,
                     256, 256, comp_even, 1, 128, 128, 1, NULL);

   /* 2. Compressed odd raw-write (hk_compressed_mip_blit), same image */
   check_blit_submit("compressed-odd-raw-same-image", log_path, comp_odd, 0,
                     129, 127, comp_odd, 1, 64, 63, 1, NULL);

   /* 3. Compressed-to-plain raw-write (hk_compressed_mip_blit), two images */
   check_blit_submit("compressed-to-plain-two-images", log_path, comp_even, 0,
                     256, 256, plain_even, 1, 128, 128, 2, NULL);

   /* 4. Uncompressed GPU-tiled even (hk_g17p_compute_blit), same image */
   check_blit_submit("plain-even-same-image", log_path, plain_even, 0, 256, 256,
                     plain_even, 1, 128, 128, 1, NULL);

   /* 5. Uncompressed GPU-tiled odd (hk_g17p_compute_blit), two images */
   check_blit_submit("plain-odd-two-images", log_path, plain_odd_src, 0, 129,
                     127, plain_odd_dst, 0, 64, 63, 2, NULL);

   /* 6. Multi-blit attachment limit splitting and trailing transfer coverage */
   test_multi_blit_attachment_limit(log_path, comp_usage, plain_usage);

   vkDestroyImage(dev, comp_even, NULL);
   vkDestroyImage(dev, comp_odd, NULL);
   vkDestroyImage(dev, plain_even, NULL);
   vkDestroyImage(dev, plain_odd_src, NULL);
   vkDestroyImage(dev, plain_odd_dst, NULL);
   vkFreeMemory(dev, comp_even_mem, NULL);
   vkFreeMemory(dev, comp_odd_mem, NULL);
   vkFreeMemory(dev, plain_even_mem, NULL);
   vkFreeMemory(dev, plain_odd_src_mem, NULL);
   vkFreeMemory(dev, plain_odd_dst_mem, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   unlink(log_path);
   return 0;
}
