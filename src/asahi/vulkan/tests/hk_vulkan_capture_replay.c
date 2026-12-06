/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Buffer device address capture/replay without a second mapping: a
 * capture/replay buffer takes its memory's address plus the bind offset,
 * memory allocated again on another device at its captured address gets it
 * back and so does the buffer, and an address still in use is refused with
 * VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS. With VK_EXT_buffer_device_address,
 * whose memory need not be capture/replay memory, the buffer's own address
 * replays. Nothing executes on the GPU, so the test also runs under the
 * no-op DRM shim.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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

#define EXPECT(cond)                                                           \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s\n", #cond);                                 \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static const VkDeviceSize offset = 64 * 1024, size = 256 * 1024;

static VkDevice
make_device(VkPhysicalDevice pdev, bool ext)
{
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay = VK_TRUE,
   };
   const VkPhysicalDeviceBufferDeviceAddressFeaturesEXT fext = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay = VK_TRUE,
   };
   const char *ext_name = VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = ext ? (const void *)&fext : &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = ext,
      .ppEnabledExtensionNames = &ext_name,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   return dev;
}

static VkResult
alloc(VkDevice dev, uint64_t replay_addr, VkDeviceMemory *mem)
{
   const VkMemoryOpaqueCaptureAddressAllocateInfo capture = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO,
      .opaqueCaptureAddress = replay_addr,
   };
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .pNext = &capture,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
               VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &flags,
      .allocationSize = size,
   };
   return vkAllocateMemory(dev, &info, NULL, mem);
}

/* A capture/replay buffer bound at `offset` in `mem`; returns its address. */
static uint64_t
bind_buffer(VkDevice dev, VkDeviceMemory mem, uint64_t replay_addr,
            VkBuffer *buf)
{
   const VkBufferOpaqueCaptureAddressCreateInfo capture = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
      .opaqueCaptureAddress = replay_addr,
   };
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = &capture,
      .flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
      .size = 4096,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(vkCreateBuffer(dev, &info, NULL, buf));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = *buf,
   };
   /* Before the bind, the address asked for (none on capture). */
   EXPECT(vkGetBufferOpaqueCaptureAddress(dev, &addr_info) == replay_addr);
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, *buf, &req);
   EXPECT((req.memoryTypeBits & 1) && offset % req.alignment == 0);
   CHECK(vkBindBufferMemory(dev, *buf, mem, offset));

   const uint64_t addr = vkGetBufferDeviceAddress(dev, &addr_info);
   EXPECT(vkGetBufferOpaqueCaptureAddress(dev, &addr_info) == addr);
   return addr;
}

static uint64_t
memory_addr(VkDevice dev, VkDeviceMemory mem)
{
   const VkDeviceMemoryOpaqueCaptureAddressInfo info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO,
      .memory = mem,
   };
   return vkGetDeviceMemoryOpaqueCaptureAddress(dev, &info);
}

struct guard_alloc_slot {
   void *ptr;
   size_t mapped;
   size_t req_size;
};

struct guard_alloc_state {
   struct guard_alloc_slot slots[64];
};

static size_t
guard_round_page(size_t size)
{
   long pg = sysconf(_SC_PAGESIZE);
   size_t page = pg > 0 ? (size_t)pg : 4096u;
   if (size == 0)
      return page;
   return (size + page - 1u) & ~(page - 1u);
}

static void *VKAPI_CALL
guard_alloc_fn(void *pUserData, size_t size, size_t alignment,
               VkSystemAllocationScope scope)
{
   (void)alignment;
   (void)scope;
   struct guard_alloc_state *st = pUserData;
   size_t mapped = guard_round_page(size);
   void *ptr = mmap(NULL, mapped, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   if (ptr == MAP_FAILED)
      return NULL;
   for (unsigned i = 0; i < 64; ++i) {
      if (!st->slots[i].ptr) {
         st->slots[i] = (struct guard_alloc_slot){
            .ptr = ptr,
            .mapped = mapped,
            .req_size = size,
         };
         return ptr;
      }
   }
   munmap(ptr, mapped);
   return NULL;
}

static void VKAPI_CALL
guard_free_fn(void *pUserData, void *pMemory)
{
   if (!pMemory)
      return;
   struct guard_alloc_state *st = pUserData;
   for (unsigned i = 0; i < 64; ++i) {
      if (st->slots[i].ptr == pMemory) {
         munmap(st->slots[i].ptr, st->slots[i].mapped);
         st->slots[i] = (struct guard_alloc_slot){0};
         return;
      }
   }
}

static void *VKAPI_CALL
guard_realloc_fn(void *pUserData, void *pOriginal, size_t size,
                 size_t alignment, VkSystemAllocationScope scope)
{
   if (!pOriginal)
      return guard_alloc_fn(pUserData, size, alignment, scope);
   if (size == 0) {
      guard_free_fn(pUserData, pOriginal);
      return NULL;
   }
   struct guard_alloc_state *st = pUserData;
   size_t old_size = 0;
   for (unsigned i = 0; i < 64; ++i) {
      if (st->slots[i].ptr == pOriginal) {
         old_size = st->slots[i].req_size;
         break;
      }
   }
   void *fresh = guard_alloc_fn(pUserData, size, alignment, scope);
   if (!fresh)
      return NULL;
   memcpy(fresh, pOriginal, old_size < size ? old_size : size);
   guard_free_fn(pUserData, pOriginal);
   return fresh;
}

static VkDevice
make_descriptor_buffer_device(VkPhysicalDevice pdev)
{
   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceDescriptorBufferFeaturesEXT db_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
      .descriptorBufferCaptureReplay = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = (void *)&db_feat,
      .bufferDeviceAddress = VK_TRUE,
      .bufferDeviceAddressCaptureReplay = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .samplerAnisotropy = VK_TRUE,
      .sparseBinding = VK_TRUE,
   };
   const char *ext_name = VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
   const VkDeviceCreateInfo device_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &queue_info,
      .enabledExtensionCount = 1,
      .ppEnabledExtensionNames = &ext_name,
      .pEnabledFeatures = &features,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pdev, &device_info, NULL, &dev));
   return dev;
}

static void
check_sampler_pack_error_uaf(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   struct guard_alloc_state state = {0};
   const VkAllocationCallbacks alloc = {
      .pUserData = &state,
      .pfnAllocation = guard_alloc_fn,
      .pfnReallocation = guard_realloc_fn,
      .pfnFree = guard_free_fn,
   };

   /* Trigger pack_sampler() failure via compareEnable + MIN reduction mode
    * while using munmap-on-free allocator callbacks: reading
    * sampler->vk.reduction_mode after hk_DestroySampler() immediately faults
    * with SIGSEGV. */
   const VkSamplerReductionModeCreateInfo red_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
      .reductionMode = VK_SAMPLER_REDUCTION_MODE_MIN,
   };
   const VkSamplerCreateInfo bad_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &red_info,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .compareEnable = VK_TRUE,
      .compareOp = VK_COMPARE_OP_LESS,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   VkResult res = vkCreateSampler(dev, &bad_info, &alloc, &sampler);
   EXPECT(res == VK_ERROR_FEATURE_NOT_PRESENT);
   EXPECT(sampler == VK_NULL_HANDLE);

   vkDestroyDevice(dev, NULL);
}

static void
check_sampler_replay_null_data(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   const VkOpaqueCaptureDescriptorDataCreateInfoEXT replay = {
      .sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
      .opaqueCaptureDescriptorData = NULL,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &replay,
      .flags = VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   VkResult res = vkCreateSampler(dev, &info, NULL, &sampler);
   EXPECT(res == VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   EXPECT(sampler == VK_NULL_HANDLE);

   vkDestroyDevice(dev, NULL);
}

static void
check_sampler_replay_zero_index(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   uint64_t zero_capture[4] = {0};
   const VkOpaqueCaptureDescriptorDataCreateInfoEXT replay = {
      .sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
      .opaqueCaptureDescriptorData = zero_capture,
   };
   const VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .pNext = &replay,
      .flags = VK_SAMPLER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
      .magFilter = VK_FILTER_NEAREST,
      .minFilter = VK_FILTER_NEAREST,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   VkResult res = vkCreateSampler(dev, &info, NULL, &sampler);
   if (sampler != VK_NULL_HANDLE)
      vkDestroySampler(dev, sampler, NULL);
   if (res != VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) {
      fprintf(stderr, "FAIL: zero-index sampler replay returned %d expected %d\n",
              res, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
      vkDestroyDevice(dev, NULL);
      exit(1);
   }

   /* Verify real capture + replay round-trip still succeeds. */
   PFN_vkGetSamplerOpaqueCaptureDescriptorDataEXT get_data =
      (PFN_vkGetSamplerOpaqueCaptureDescriptorDataEXT)vkGetDeviceProcAddr(
         dev, "vkGetSamplerOpaqueCaptureDescriptorDataEXT");
   EXPECT(get_data != NULL);

   VkSamplerCreateInfo cap_info = info;
   cap_info.pNext = NULL;
   VkSampler captured = VK_NULL_HANDLE;
   CHECK(vkCreateSampler(dev, &cap_info, NULL, &captured));
   uint64_t blob[4] = {0};
   const VkSamplerCaptureDescriptorDataInfoEXT cap_req = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
      .sampler = captured,
   };
   CHECK(get_data(dev, &cap_req, blob));
   vkDestroySampler(dev, captured, NULL);

   const VkOpaqueCaptureDescriptorDataCreateInfoEXT valid_replay = {
      .sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
      .opaqueCaptureDescriptorData = blob,
   };
   cap_info.pNext = &valid_replay;
   VkSampler replayed = VK_NULL_HANDLE;
   CHECK(vkCreateSampler(dev, &cap_info, NULL, &replayed));
   vkDestroySampler(dev, replayed, NULL);

   vkDestroyDevice(dev, NULL);
}

static void
check_sampler_anisotropy_ub(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   VkSamplerCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .anisotropyEnable = VK_TRUE,
   };

   /* Valid anisotropy values [1, 16] must succeed. */
   const float ok_vals[] = { 1.0f, 4.0f, 16.0f };
   for (unsigned i = 0; i < sizeof(ok_vals) / sizeof(ok_vals[0]); ++i) {
      info.maxAnisotropy = ok_vals[i];
      VkSampler s = VK_NULL_HANDLE;
      CHECK(vkCreateSampler(dev, &info, NULL, &s));
      vkDestroySampler(dev, s, NULL);
   }

   /* Out-of-range / non-finite anisotropy (including 0x80000100u = 2147483904.0f
    * which triggers 1u << 32 shift UB in util_next_power_of_two()) must be
    * rejected cleanly with VK_ERROR_FEATURE_NOT_PRESENT. */
   const float bad_vals[] = { 2147483904.0f, INFINITY, -INFINITY, NAN, 32.0f };
   for (unsigned i = 0; i < sizeof(bad_vals) / sizeof(bad_vals[0]); ++i) {
      info.maxAnisotropy = bad_vals[i];
      VkSampler s = VK_NULL_HANDLE;
      VkResult res = vkCreateSampler(dev, &info, NULL, &s);
      if (s != VK_NULL_HANDLE)
         vkDestroySampler(dev, s, NULL);
      if (res != VK_ERROR_FEATURE_NOT_PRESENT) {
         fprintf(stderr, "FAIL: bad maxAnisotropy[%u]=%f returned %d expected %d\n",
                 i, bad_vals[i], res, VK_ERROR_FEATURE_NOT_PRESENT);
         vkDestroyDevice(dev, NULL);
         exit(1);
      }
   }

   vkDestroyDevice(dev, NULL);
}

static void
create_bound_2d_image(VkDevice dev, VkFormat format, uint32_t width,
                      uint32_t height, uint32_t layers,
                      VkSampleCountFlagBits samples, VkImageCreateFlags flags,
                      VkImageUsageFlags usage, bool bind_mem, VkImage *out_img,
                      VkDeviceMemory *out_mem)
{
   const VkImageCreateInfo img_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = flags,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = { width, height, 1 },
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = samples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(dev, &img_info, NULL, out_img));
   *out_mem = VK_NULL_HANDLE;
   if (bind_mem) {
      VkMemoryRequirements req;
      vkGetImageMemoryRequirements(dev, *out_img, &req);
      EXPECT(req.memoryTypeBits & 1);
      const VkMemoryAllocateInfo alloc_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = req.size,
         .memoryTypeIndex = 0,
      };
      CHECK(vkAllocateMemory(dev, &alloc_info, NULL, out_mem));
      CHECK(vkBindImageMemory(dev, *out_img, *out_mem, 0));
   }
}

static void
query_db_props(VkPhysicalDevice pdev,
               VkPhysicalDeviceDescriptorBufferPropertiesEXT *props)
{
   memset(props, 0, sizeof(*props));
   props->sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
   VkPhysicalDeviceProperties2 props2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = props,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props2);
}

static void
check_image_view_replay_null_data(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props;
   query_db_props(pdev, &db_props);
   EXPECT(db_props.imageViewCaptureReplayDescriptorDataSize > 0 &&
          db_props.imageViewCaptureReplayDescriptorDataSize <= 128);

   PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT get_data =
      (PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT)vkGetDeviceProcAddr(
         dev, "vkGetImageViewOpaqueCaptureDescriptorDataEXT");
   EXPECT(get_data != NULL);

   VkImage img = VK_NULL_HANDLE;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   create_bound_2d_image(dev, VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                         VK_SAMPLE_COUNT_1_BIT, 0,
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT,
                         true, &img, &mem);

   /* Positive control: valid capture-capable view + opaque capture read. */
   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .flags = VK_IMAGE_VIEW_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkImageView captured = VK_NULL_HANDLE;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &captured));

   uint8_t blob[128] = {0};
   const VkImageViewCaptureDescriptorDataInfoEXT cap_req = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
      .imageView = captured,
   };
   CHECK(get_data(dev, &cap_req, blob));

   /* Negative controls: NULL pData, NULL pInfo, NULL imageView handle, and
    * NULL opaqueCaptureDescriptorData must return
    * VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS instead of dereferencing NULL. */
   EXPECT(get_data(dev, &cap_req, NULL) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   EXPECT(get_data(dev, NULL, blob) == VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   const VkImageViewCaptureDescriptorDataInfoEXT null_view_req = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
      .imageView = VK_NULL_HANDLE,
   };
   EXPECT(get_data(dev, &null_view_req, blob) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   vkDestroyImageView(dev, captured, NULL);

   const VkOpaqueCaptureDescriptorDataCreateInfoEXT null_replay = {
      .sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
      .opaqueCaptureDescriptorData = NULL,
   };
   view_info.pNext = &null_replay;
   VkImageView bad_view = VK_NULL_HANDLE;
   VkResult res = vkCreateImageView(dev, &view_info, NULL, &bad_view);
   if (bad_view != VK_NULL_HANDLE)
      vkDestroyImageView(dev, bad_view, NULL);
   EXPECT(res == VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);

   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);
}

static void
check_image_view_replay_zero_index(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props;
   query_db_props(pdev, &db_props);
   const size_t blob_sz = db_props.imageViewCaptureReplayDescriptorDataSize;
   EXPECT(blob_sz > 0 && blob_sz <= 128 && (blob_sz % sizeof(uint32_t)) == 0);

   PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT get_data =
      (PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT)vkGetDeviceProcAddr(
         dev, "vkGetImageViewOpaqueCaptureDescriptorDataEXT");
   EXPECT(get_data != NULL);

   VkImage img = VK_NULL_HANDLE;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   create_bound_2d_image(dev, VK_FORMAT_R8G8B8A8_UNORM, 64, 64, 1,
                         VK_SAMPLE_COUNT_1_BIT, 0,
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                         true, &img, &mem);

   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .flags = VK_IMAGE_VIEW_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkImageView captured = VK_NULL_HANDLE;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &captured));

   uint32_t blob[32] = {0};
   const VkImageViewCaptureDescriptorDataInfoEXT cap_req = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
      .imageView = captured,
   };
   CHECK(get_data(dev, &cap_req, blob));
   vkDestroyImageView(dev, captured, NULL);

   unsigned nonzero_count = 0;
   unsigned second_nonzero_word = 0;
   for (unsigned i = 0; i < blob_sz / sizeof(uint32_t); ++i) {
      if (blob[i] != 0) {
         if (nonzero_count == 1)
            second_nonzero_word = i;
         ++nonzero_count;
      }
   }

   /* Positive control: replaying the genuine captured blob must succeed. */
   const VkOpaqueCaptureDescriptorDataCreateInfoEXT valid_replay = {
      .sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
      .opaqueCaptureDescriptorData = blob,
   };
   view_info.pNext = &valid_replay;
   VkImageView replayed = VK_NULL_HANDLE;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &replayed));
   vkDestroyImageView(dev, replayed, NULL);

   /* On AGX3 (device texture heap present, nonzero_count >= 2), an all-zero
    * or partially-zeroed capture blob must be rejected with
    * VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS without silently allocating new
    * slots or leaking earlier slots on rollback. */
   if (nonzero_count > 0) {
      uint32_t zero_blob[32] = {0};
      const VkOpaqueCaptureDescriptorDataCreateInfoEXT zero_replay = {
         .sType =
            VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
         .opaqueCaptureDescriptorData = zero_blob,
      };
      view_info.pNext = &zero_replay;
      VkImageView bad = VK_NULL_HANDLE;
      VkResult res = vkCreateImageView(dev, &view_info, NULL, &bad);
      if (bad != VK_NULL_HANDLE)
         vkDestroyImageView(dev, bad, NULL);
      if (res != VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) {
         fprintf(stderr,
                 "FAIL: zero-index image view replay returned %d expected %d\n",
                 res, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
         vkDestroyImage(dev, img, NULL);
         vkFreeMemory(dev, mem, NULL);
         vkDestroyDevice(dev, NULL);
         exit(1);
      }

      if (nonzero_count >= 2) {
         uint32_t partial_blob[32];
         memcpy(partial_blob, blob, sizeof(partial_blob));
         partial_blob[second_nonzero_word] = 0;
         const VkOpaqueCaptureDescriptorDataCreateInfoEXT partial_replay = {
            .sType =
               VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT,
            .opaqueCaptureDescriptorData = partial_blob,
         };
         view_info.pNext = &partial_replay;
         bad = VK_NULL_HANDLE;
         res = vkCreateImageView(dev, &view_info, NULL, &bad);
         if (bad != VK_NULL_HANDLE)
            vkDestroyImageView(dev, bad, NULL);
         if (res != VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) {
            fprintf(stderr,
                    "FAIL: partial-zero image view replay returned %d expected %d\n",
                    res, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
            vkDestroyImage(dev, img, NULL);
            vkFreeMemory(dev, mem, NULL);
            vkDestroyDevice(dev, NULL);
            exit(1);
         }

         /* Rollback check: the valid blob's first slot must not have leaked. */
         view_info.pNext = &valid_replay;
         replayed = VK_NULL_HANDLE;
         CHECK(vkCreateImageView(dev, &view_info, NULL, &replayed));
         vkDestroyImageView(dev, replayed, NULL);
      }
   }

   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);
}

static void
check_image_view_unsupported_format(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   VkImage img = VK_NULL_HANDLE;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   create_bound_2d_image(dev, VK_FORMAT_R8_UNORM, 64, 64, 1,
                         VK_SAMPLE_COUNT_1_BIT,
                         VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT,
                         true, &img, &mem);

   /* Positive control: supported 8-bit compatible format succeeds. */
   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8_UINT,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkImageView ok_view = VK_NULL_HANDLE;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &ok_view));
   vkDestroyImageView(dev, ok_view, NULL);

   /* Negative control: VK_FORMAT_R4G4_UNORM_PACK8 is 8-bit compatible in size
    * with R8_UNORM but is not a texturable hardware format; pack_texture()
    * must reject it with VK_ERROR_FORMAT_NOT_SUPPORTED instead of silently
    * encoding a zero-initialized R8_UNORM descriptor. */
   view_info.format = VK_FORMAT_R4G4_UNORM_PACK8;
   VkImageView bad_view = VK_NULL_HANDLE;
   VkResult res = vkCreateImageView(dev, &view_info, NULL, &bad_view);
   if (bad_view != VK_NULL_HANDLE)
      vkDestroyImageView(dev, bad_view, NULL);
   if (res != VK_ERROR_FORMAT_NOT_SUPPORTED) {
      fprintf(stderr,
              "FAIL: unsupported view format R4G4_UNORM_PACK8 returned %d expected %d\n",
              res, VK_ERROR_FORMAT_NOT_SUPPORTED);
      vkDestroyImage(dev, img, NULL);
      vkFreeMemory(dev, mem, NULL);
      vkDestroyDevice(dev, NULL);
      exit(1);
   }

   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);
}

static void
check_image_view_msaa_pbe_overflow(VkPhysicalDevice pdev)
{
   VkDevice dev = make_descriptor_buffer_device(pdev);
   VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props;
   query_db_props(pdev, &db_props);
   const size_t storage_sz = db_props.storageImageDescriptorSize;
   EXPECT(storage_sz >= 64 && storage_sz <= 128);

   PFN_vkGetDescriptorEXT get_desc =
      (PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(dev, "vkGetDescriptorEXT");
   PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT get_data =
      (PFN_vkGetImageViewOpaqueCaptureDescriptorDataEXT)vkGetDeviceProcAddr(
         dev, "vkGetImageViewOpaqueCaptureDescriptorDataEXT");
   EXPECT(get_desc != NULL && get_data != NULL);

   /* Obtain the reference null storage image descriptor (PBE half). */
   uint8_t null_desc[128] = {0};
   const VkDescriptorImageInfo null_img_info = {
      .imageView = VK_NULL_HANDLE,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorGetInfoEXT null_get = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &null_img_info,
   };
   get_desc(dev, &null_get, storage_sz, null_desc);

   /* Positive control: small 1-layer 4x MSAA R8_UNORM image (fits well within
    * the 16384x16384 linear PBE window). */
   VkImage small_img = VK_NULL_HANDLE;
   VkDeviceMemory small_mem = VK_NULL_HANDLE;
   create_bound_2d_image(dev, VK_FORMAT_R8_UNORM, 64, 64, 1,
                         VK_SAMPLE_COUNT_4_BIT, 0,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_STORAGE_BIT,
                         true, &small_img, &small_mem);
   VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .flags = VK_IMAGE_VIEW_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
      .image = small_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .format = VK_FORMAT_R8_UNORM,
      .subresourceRange = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .levelCount = 1,
         .layerCount = 1,
      },
   };
   VkImageView small_view = VK_NULL_HANDLE;
   CHECK(vkCreateImageView(dev, &view_info, NULL, &small_view));

   uint32_t small_blob[32] = {0};
   const VkImageViewCaptureDescriptorDataInfoEXT small_cap = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
      .imageView = small_view,
   };
   CHECK(get_data(dev, &small_cap, small_blob));
   const bool has_agx3_heap = small_blob[0] != 0;
   if (has_agx3_heap) {
      /* On AGX3, a valid 1-layer MSAA color attachment view packs its eMRT
       * PBE and reserves an eMRT read heap slot (word 4 = HK_VIEW_HEAP_EMRT_READ). */
      EXPECT(small_blob[4] != 0);
   } else {
      /* On AGX2, storage image descriptor bytes [32..56) hold the packed PBE
       * and must differ from the null PBE for a valid small MSAA image. */
      uint8_t small_desc[128] = {0};
      const VkDescriptorImageInfo small_img_info = {
         .imageView = small_view,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkDescriptorGetInfoEXT small_get = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .data.pStorageImage = &small_img_info,
      };
      get_desc(dev, &small_get, storage_sz, small_desc);
      EXPECT(memcmp(small_desc + 32, null_desc + 32, 24) != 0);
   }
   vkDestroyImageView(dev, small_view, NULL);
   vkDestroyImage(dev, small_img, NULL);
   vkFreeMemory(dev, small_mem, NULL);

   /* Negative controls:
    * 1) 5-layer 16384x1024 4x MSAA R8_UNORM = 320 MiB (> 256M texel limit,
    *    height = 20480 > 16384): previously hit AGX_PBE_pack height assert
    *    (SIGABRT) on AGX2.
    * 2) 65-layer 16384x1024 4x MSAA R8_UNORM = 4.0625 GiB (0x104000000 bytes):
    *    previously truncated 64-bit size_px to 32-bit 0x04000000 (height = 4096)
    *    and silently packed a corrupt 1-layer PBE on both AGX2 and AGX3.
    * Use sparse-binding images so layout->size_B is realistic without
    * needing 4 GiB of backing allocation. */
   const uint32_t bad_layers[] = { 5, 65 };
   for (unsigned i = 0; i < sizeof(bad_layers) / sizeof(bad_layers[0]); ++i) {
      VkImage big_img = VK_NULL_HANDLE;
      VkDeviceMemory big_mem = VK_NULL_HANDLE;
      create_bound_2d_image(dev, VK_FORMAT_R8_UNORM, 16384, 1024,
                            bad_layers[i], VK_SAMPLE_COUNT_4_BIT,
                            VK_IMAGE_CREATE_SPARSE_BINDING_BIT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT |
                               VK_IMAGE_USAGE_STORAGE_BIT,
                            false, &big_img, &big_mem);

      view_info.image = big_img;
      view_info.subresourceRange.layerCount = bad_layers[i];
      VkImageView big_view = VK_NULL_HANDLE;
      CHECK(vkCreateImageView(dev, &view_info, NULL, &big_view));

      if (has_agx3_heap) {
         uint32_t big_blob[32] = {0};
         const VkImageViewCaptureDescriptorDataInfoEXT big_cap = {
            .sType =
               VK_STRUCTURE_TYPE_IMAGE_VIEW_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
            .imageView = big_view,
         };
         CHECK(get_data(dev, &big_cap, big_blob));
         if (big_blob[4] != 0) {
            fprintf(stderr,
                    "FAIL: %u-layer MSAA view packed truncated eMRT PBE (heap idx=%u)\n",
                    bad_layers[i], big_blob[4]);
            vkDestroyImageView(dev, big_view, NULL);
            vkDestroyImage(dev, big_img, NULL);
            vkDestroyDevice(dev, NULL);
            exit(1);
         }
      } else {
         uint8_t big_desc[128] = {0};
         const VkDescriptorImageInfo big_img_info = {
            .imageView = big_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         };
         const VkDescriptorGetInfoEXT big_get = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .data.pStorageImage = &big_img_info,
         };
         get_desc(dev, &big_get, storage_sz, big_desc);
         if (memcmp(big_desc + 32, null_desc + 32, 24) != 0) {
            fprintf(stderr,
                    "FAIL: %u-layer MSAA view packed non-null truncated storage PBE\n",
                    bad_layers[i]);
            vkDestroyImageView(dev, big_view, NULL);
            vkDestroyImage(dev, big_img, NULL);
            vkDestroyDevice(dev, NULL);
            exit(1);
         }
      }

      vkDestroyImageView(dev, big_view, NULL);
      vkDestroyImage(dev, big_img, NULL);
   }

   vkDestroyDevice(dev, NULL);
}

int
main(int argc, char **argv)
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
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &count, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) {
      fprintf(stderr, "no physical device\n");
      return 2;
   }

   if (argc == 2) {
      if (!strcmp(argv[1], "--check-sampler-pack-error-uaf")) {
         check_sampler_pack_error_uaf(pdev);
      } else if (!strcmp(argv[1], "--check-sampler-replay-null-data")) {
         check_sampler_replay_null_data(pdev);
      } else if (!strcmp(argv[1], "--check-sampler-replay-zero-index")) {
         check_sampler_replay_zero_index(pdev);
      } else if (!strcmp(argv[1], "--check-sampler-anisotropy-ub")) {
         check_sampler_anisotropy_ub(pdev);
      } else if (!strcmp(argv[1], "--check-image-view-replay-null-data")) {
         check_image_view_replay_null_data(pdev);
      } else if (!strcmp(argv[1], "--check-image-view-replay-zero-index")) {
         check_image_view_replay_zero_index(pdev);
      } else if (!strcmp(argv[1], "--check-image-view-unsupported-format")) {
         check_image_view_unsupported_format(pdev);
      } else if (!strcmp(argv[1], "--check-image-view-msaa-pbe-overflow")) {
         check_image_view_msaa_pbe_overflow(pdev);
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         vkDestroyInstance(instance, NULL);
         return 2;
      }
      vkDestroyInstance(instance, NULL);
      return 0;
   }

   /* Capture. */
   VkDevice dev = make_device(pdev, false);
   VkDeviceMemory mem, taken;
   VkBuffer buf;
   CHECK(alloc(dev, 0, &mem));
   const uint64_t mem_addr = memory_addr(dev, mem);
   const uint64_t buf_addr = bind_buffer(dev, mem, 0, &buf);
   EXPECT(mem_addr != 0 && buf_addr == mem_addr + offset);
   EXPECT(alloc(dev, mem_addr, &taken) ==
          VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);

   /* Replay, on a new device. */
   dev = make_device(pdev, false);
   CHECK(alloc(dev, mem_addr, &mem));
   EXPECT(memory_addr(dev, mem) == mem_addr);
   EXPECT(bind_buffer(dev, mem, buf_addr, &buf) == buf_addr);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, mem, NULL);

   /* Freed, the address is free again. */
   CHECK(alloc(dev, mem_addr, &mem));
   vkFreeMemory(dev, mem, NULL);
   vkDestroyDevice(dev, NULL);

   /* VK_EXT_buffer_device_address: ordinary memory, the buffer replays its
    * own address. The replay device allocates other memory first, so that
    * ordinary addresses differ from the capture's. */
   const VkMemoryAllocateInfo plain = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
   };
   uint64_t ext_addr = 0;
   for (unsigned replay = 0; replay < 2; replay++) {
      dev = make_device(pdev, true);
      PFN_vkGetBufferDeviceAddressEXT get_addr =
         (PFN_vkGetBufferDeviceAddressEXT)vkGetDeviceProcAddr(
            dev, "vkGetBufferDeviceAddressEXT");
      EXPECT(get_addr != NULL);
      VkDeviceMemory other = VK_NULL_HANDLE;
      if (replay)
         CHECK(vkAllocateMemory(dev, &plain, NULL, &other));
      CHECK(vkAllocateMemory(dev, &plain, NULL, &mem));
      const VkBufferDeviceAddressCreateInfoEXT replay_info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_CREATE_INFO_EXT,
         .deviceAddress = ext_addr,
      };
      const VkBufferCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .pNext = &replay_info,
         .flags = VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
         .size = 4096,
         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      };
      CHECK(vkCreateBuffer(dev, &info, NULL, &buf));
      const VkBufferDeviceAddressInfo addr_info = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = buf,
      };
      /* The EXT feature lets the address be asked before the bind
       * (VUID-vkGetBufferDeviceAddress-bufferDeviceAddress-03324). */
      const uint64_t addr = get_addr(dev, &addr_info);
      CHECK(vkBindBufferMemory(dev, buf, mem, offset));
      EXPECT(get_addr(dev, &addr_info) == addr);
      EXPECT(addr != 0 && (!replay || addr == ext_addr));
      ext_addr = addr;
      vkDestroyBuffer(dev, buf, NULL);
      vkFreeMemory(dev, mem, NULL);
      vkFreeMemory(dev, other, NULL);
      vkDestroyDevice(dev, NULL);
   }

   check_sampler_pack_error_uaf(pdev);
   check_sampler_replay_null_data(pdev);
   check_sampler_replay_zero_index(pdev);
   check_sampler_anisotropy_ub(pdev);
   check_image_view_replay_null_data(pdev);
   check_image_view_replay_zero_index(pdev);
   check_image_view_unsupported_format(pdev);
   check_image_view_msaa_pbe_overflow(pdev);

   vkDestroyInstance(instance, NULL);
   printf("PASS\n");
   return 0;
}
