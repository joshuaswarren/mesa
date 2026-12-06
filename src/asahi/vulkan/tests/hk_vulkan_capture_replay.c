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

   vkDestroyInstance(instance, NULL);
   printf("PASS\n");
   return 0;
}
