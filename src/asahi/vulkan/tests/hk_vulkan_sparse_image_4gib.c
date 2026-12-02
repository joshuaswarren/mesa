/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Sparse images of 4 GiB or more get an address range covering all of them.
 *
 * 1. A sparse 16384x16384 RGBA8 image of 4 layers, exactly 4 GiB, is
 *    created.
 * 2. In a 5-layer one, the first tile of the last layer, past 4 GiB, is
 *    bound to memory, the layer is cleared to a colour, and the tile is
 *    copied to a buffer: every texel must hold the colour.
 *
 * With a range sized in 32 bits, the first image gets no range at all
 * (vkCreateImage fails), and the second one only 1 GiB, so the tile's bind
 * lands outside the image.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r_ = (call);                                                    \
      if (r_ != VK_SUCCESS) {                                                  \
         fprintf(stderr, "FAIL: %s: %d\n", #call, r_);                         \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define SIZE 16384u

static VkDevice dev;
static VkPhysicalDevice pdev;

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties props;
   vkGetPhysicalDeviceMemoryProperties(pdev, &props);
   for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   }
   fprintf(stderr, "FAIL: no memory type with flags 0x%x\n", flags);
   exit(1);
}

static VkImage
create_sparse_image(uint32_t layers)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
               VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage =
         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage image;
   CHECK(vkCreateImage(dev, &info, NULL, &image));
   return image;
}

int
main(void)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));
   uint32_t count = 1;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      return 2;
   }

   VkPhysicalDeviceFeatures features;
   vkGetPhysicalDeviceFeatures(pdev, &features);
   if (!features.sparseBinding || !features.sparseResidencyImage2D) {
      fprintf(stderr, "sparseBinding or sparseResidencyImage2D missing\n");
      return 1;
   }

   /* One queue for the bind, the clear and the copy */
   VkQueueFamilyProperties families[8];
   uint32_t family_count = 8;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, families);
   const VkQueueFlags need =
      VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_GRAPHICS_BIT;
   uint32_t family = UINT32_MAX;
   for (uint32_t i = 0; i < family_count && family == UINT32_MAX; i++) {
      if ((families[i].queueFlags & need) == need)
         family = i;
   }
   if (family == UINT32_MAX) {
      fprintf(stderr, "no queue for sparse binding and graphics\n");
      return 1;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceFeatures enabled = {
      .sparseBinding = VK_TRUE,
      .sparseResidencyImage2D = VK_TRUE,
   };
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .pEnabledFeatures = &enabled,
   };
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, family, 0, &queue);

   /* 1. Exactly 4 GiB */
   VkImage image4 = create_sparse_image(4);
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev, image4, &reqs);
   if (reqs.size < 4ull * SIZE * SIZE * 4) {
      fprintf(stderr, "FAIL: 4-layer image needs only %llu bytes\n",
              (unsigned long long)reqs.size);
      return 1;
   }
   vkDestroyImage(dev, image4, NULL);

   /* 2. The first tile of the last layer of a 5 GiB image */
   const uint32_t last = 4;
   VkImage image = create_sparse_image(last + 1);
   vkGetImageMemoryRequirements(dev, image, &reqs);
   VkSparseImageMemoryRequirements sparse_reqs;
   uint32_t sparse_count = 1;
   vkGetImageSparseMemoryRequirements(dev, image, &sparse_count, &sparse_reqs);
   if (sparse_count == 0) {
      fprintf(stderr, "FAIL: no sparse memory requirements\n");
      return 1;
   }
   const VkExtent3D tile = sparse_reqs.formatProperties.imageGranularity;

   const VkMemoryAllocateInfo tile_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = reqs.alignment,
      .memoryTypeIndex = memory_type(reqs.memoryTypeBits, 0),
   };
   VkDeviceMemory tile_memory;
   CHECK(vkAllocateMemory(dev, &tile_alloc, NULL, &tile_memory));

   const VkSparseImageMemoryBind bind = {
      .subresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, last},
      .offset = {0, 0, 0},
      .extent = tile,
      .memory = tile_memory,
      .memoryOffset = 0,
   };
   const VkSparseImageMemoryBindInfo image_bind = {
      .image = image,
      .bindCount = 1,
      .pBinds = &bind,
   };
   const VkBindSparseInfo bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .imageBindCount = 1,
      .pImageBinds = &image_bind,
   };
   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkFence fence;
   CHECK(vkCreateFence(dev, &fence_info, NULL, &fence));
   CHECK(vkQueueBindSparse(queue, 1, &bind_info, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
   CHECK(vkResetFences(dev, 1, &fence));

   /* Readback buffer for the tile */
   const VkDeviceSize tile_bytes = (VkDeviceSize)tile.width * tile.height * 4;
   const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = tile_bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer buffer;
   CHECK(vkCreateBuffer(dev, &buffer_info, NULL, &buffer));
   VkMemoryRequirements buffer_reqs;
   vkGetBufferMemoryRequirements(dev, buffer, &buffer_reqs);
   const VkMemoryAllocateInfo buffer_alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = buffer_reqs.size,
      .memoryTypeIndex = memory_type(buffer_reqs.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory buffer_memory;
   CHECK(vkAllocateMemory(dev, &buffer_alloc, NULL, &buffer_memory));
   CHECK(vkBindBufferMemory(dev, buffer, buffer_memory, 0));
   uint32_t *texels;
   CHECK(
      vkMapMemory(dev, buffer_memory, 0, VK_WHOLE_SIZE, 0, (void **)&texels));
   for (VkDeviceSize i = 0; i < tile_bytes / 4; i++)
      texels[i] = 0xdeadbeef;

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
   };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
   const VkCommandBufferAllocateInfo cmd_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cmd_info, &cmd));
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &begin));

   const VkImageSubresourceRange layer = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, last,
                                          1};
   VkImageMemoryBarrier to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = 0,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange = layer,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &to_dst);

   /* A UNORM image takes the float members; n / 255.0 stores n exactly. */
   const VkClearColorValue colour = {
      .float32 = {0x11 / 255.0f, 0x22 / 255.0f, 0x33 / 255.0f, 0x44 / 255.0f},
   };
   const uint32_t expected = 0x44332211;
   vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &colour, 1, &layer);

   VkImageMemoryBarrier to_src = to_dst;
   to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
   to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
   to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &to_src);

   const VkBufferImageCopy copy = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, last, 1},
      .imageExtent = tile,
   };
   vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          buffer, 1, &copy);

   const VkMemoryBarrier to_host = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, NULL, 0,
                        NULL);
   CHECK(vkEndCommandBuffer(cmd));

   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &submit, fence));
   CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));

   uint64_t wrong = 0;
   for (VkDeviceSize i = 0; i < tile_bytes / 4; i++) {
      if (texels[i] != expected) {
         if (wrong++ == 0)
            fprintf(stderr, "texel %llu: 0x%08x, expected 0x%08x\n",
                    (unsigned long long)i, texels[i], expected);
      }
   }

   vkDestroyCommandPool(dev, pool, NULL);
   vkUnmapMemory(dev, buffer_memory);
   vkDestroyBuffer(dev, buffer, NULL);
   vkFreeMemory(dev, buffer_memory, NULL);
   vkDestroyFence(dev, fence, NULL);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, tile_memory, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);

   if (wrong) {
      fprintf(stderr,
              "FAIL: %llu of %llu texels of the tile past 4 GiB are "
              "wrong\n",
              (unsigned long long)wrong, (unsigned long long)(tile_bytes / 4));
      return 1;
   }
   printf("sparse images of 4 GiB and more: ok\n");
   return 0;
}
