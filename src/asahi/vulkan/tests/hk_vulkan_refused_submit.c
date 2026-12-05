/* SPDX-License-Identifier: MIT
 * A SUBMIT the kernel refuses before taking any of it.
 *
 * The program's own ioctl() fails the second DRM_IOCTL_ASAHI_SUBMIT without
 * calling the kernel, with ENOMEM or ENOSPC, as a kernel that keeps every
 * output untouched on those errnos. vkQueueSubmit must then return
 * VK_ERROR_OUT_OF_HOST_MEMORY or VK_ERROR_OUT_OF_DEVICE_MEMORY, leave the
 * signal semaphore and the buffer as they were, and the same submission must
 * succeed when retried. "published" first signals the outputs, as a kernel
 * that fences them on failure, and "eio" fails with another errno: both lose
 * the device.
 *
 * Submit 1 fills a buffer with 1 and signals timeline value 1, the refused
 * submit 2 fills 2 and signals 2, then submit 2 is retried and submit 3
 * fills 3 and signals 3. Needs the GPU; run as
 * hk-vulkan-refused-submit enomem|enospc|published|eio|multi|temporary.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>
#include "drm-uapi/asahi_drm.h"

static int fail_errno;
static unsigned refuse_at = 2;
static bool fail_publish;
static int submits;

/* Found by the driver's libdrm instead of libc's (-rdynamic). It also plays
 * a kernel with DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED: GET_PARAMS
 * reports it. */
__attribute__((visibility("default"))) int
ioctl(int fd, unsigned long req, ...)
{
   va_list ap;
   va_start(ap, req);
   void *arg = va_arg(ap, void *);
   va_end(ap);
   static int (*real)(int, unsigned long, ...);
   if (!real)
      real = dlsym(RTLD_NEXT, "ioctl");

   if (req == DRM_IOCTL_ASAHI_GET_PARAMS) {
      const struct drm_asahi_get_params *g = arg;
      int ret = real(fd, req, arg);
      if (!ret && g->param_group == 0 &&
          g->size >= offsetof(struct drm_asahi_params_global, features) +
                        sizeof(uint64_t)) {
         struct drm_asahi_params_global *params = (void *)(uintptr_t)g->pointer;
         params->features |= DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED;
      }
      return ret;
   }
   if (req != DRM_IOCTL_ASAHI_SUBMIT)
      return real(fd, req, arg);

   struct drm_asahi_submit *s = arg;
   if (++submits == refuse_at) {
      if (fail_publish) {
         struct drm_asahi_sync *syncs = (void *)(uintptr_t)s->syncs;
         for (unsigned i = s->in_sync_count;
              i < s->in_sync_count + s->out_sync_count; ++i) {
            uint64_t v = syncs[i].timeline_value;
            struct drm_syncobj_timeline_array a = {
               .handles = (uintptr_t)&syncs[i].handle,
               .points = (uintptr_t)&v,
               .count_handles = 1,
            };
            if (syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ) {
               struct drm_syncobj_array b = {
                  .handles = (uintptr_t)&syncs[i].handle, .count_handles = 1};
               real(fd, DRM_IOCTL_SYNCOBJ_SIGNAL, &b);
            } else {
               real(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &a);
            }
         }
      }
      errno = fail_errno;
      return -1;
   }
   return real(fd, req, arg);
}

#define CK(x) do { VkResult r_ = (x); if (r_) { printf("%s = %d\n", #x, r_); return 1; } } while (0)

static VkDevice dev;
static VkQueue q;
static VkCommandPool pool;
static VkBuffer buf;
static VkSemaphore sem;

static VkResult
record_fill(uint32_t value, VkCommandBuffer *cb)
{
   VkResult result = vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
      .commandBufferCount = 1}, cb);
   if (result != VK_SUCCESS)
      return result;
   result = vkBeginCommandBuffer(*cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO});
   if (result != VK_SUCCESS)
      return result;
   vkCmdFillBuffer(*cb, buf, 0, VK_WHOLE_SIZE, value);
   VkMemoryBarrier barrier = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
   vkCmdPipelineBarrier(*cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 1, &barrier, 0, NULL, 0, NULL);
   return vkEndCommandBuffer(*cb);
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : "";
   const char *expect;
   const bool multi = !strcmp(mode, "multi");
   const bool temporary = !strcmp(mode, "temporary");
   if (!strcmp(mode, "enomem")) {
      fail_errno = ENOMEM;
      expect = "refused-host";
   } else if (!strcmp(mode, "enospc")) {
      fail_errno = ENOSPC;
      expect = "refused-device";
   } else if (multi || temporary) {
      fail_errno = ENOMEM;
      refuse_at = multi ? 3 : 2;
      expect = multi ? "lost" : "refused-host";
   } else if (!strcmp(mode, "published")) {
      fail_errno = ENOMEM;
      fail_publish = true;
      expect = "lost";
   } else if (!strcmp(mode, "eio")) {
      fail_errno = EIO;
      expect = "lost";
   } else {
      fprintf(stderr, "usage: %s enomem|enospc|published|eio|multi|temporary\n", argv[0]);
      return 2;
   }
   VkInstance inst;
   CK(vkCreateInstance(&(VkInstanceCreateInfo){VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}},
      NULL, &inst));
   uint32_t n = 1;
   VkPhysicalDevice pd;
   vkEnumeratePhysicalDevices(inst, &n, &pd);
   float prio = 1;
   CK(vkCreateDevice(pd, &(VkDeviceCreateInfo){VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &(VkPhysicalDeviceVulkan12Features){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .timelineSemaphore = VK_TRUE,
         .pNext = &(VkPhysicalDeviceVulkan13Features){
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .synchronization2 = VK_TRUE}},
      .enabledExtensionCount = temporary ? 1 : 0,
      .ppEnabledExtensionNames = (const char *[]){VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME},
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1, .pQueuePriorities = &prio}}, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &q);
   CK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}, NULL, &pool));
   CK(vkCreateBuffer(dev, &(VkBufferCreateInfo){VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 65536,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT}, NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   uint32_t type = 0;
   while (type < mp.memoryTypeCount && (!(mr.memoryTypeBits & (1u << type)) ||
          (mp.memoryTypes[type].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) != (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)))
      type++;
   if (type == mp.memoryTypeCount)
      return 2;
   VkDeviceMemory mem;
   CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = type}, NULL, &mem));
   CK(vkBindBufferMemory(dev, buf, mem, 0));
   uint32_t *map;
   CK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   CK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &(VkSemaphoreTypeCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE}}, NULL, &sem));

   VkSemaphore binary = VK_NULL_HANDLE;
   if (temporary) {
      CK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, NULL, &binary));
      PFN_vkImportSemaphoreFdKHR import_fd =
         (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(dev, "vkImportSemaphoreFdKHR");
      if (!import_fd)
         return 2;
      /* -1 imports a signaled sync fd. The permanent payload is unsignaled. */
      CK(import_fd(dev, &(VkImportSemaphoreFdInfoKHR){
         .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
         .semaphore = binary, .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
         .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, .fd = -1}));
   }

   VkSemaphoreSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = binary, .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT};
   VkCommandBufferSubmitInfo commands[3];
   VkSemaphoreSubmitInfo signals[3];
   VkSubmitInfo2 batches[3];
   for (unsigned i = 0; i < 3; i++) {
      commands[i] = (VkCommandBufferSubmitInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      CK(record_fill(i + 1, &commands[i].commandBuffer));
      signals[i] = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = sem, .value = i + 1, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
      batches[i] = (VkSubmitInfo2){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = 1, .pCommandBufferInfos = &commands[i],
         .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signals[i]};
   }
   if (temporary) {
      batches[1].waitSemaphoreInfoCount = 1;
      batches[1].pWaitSemaphoreInfos = &wait;
   }
   VkFence fence;
   CK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
                    NULL, &fence));
   CK(vkQueueSubmit2(q, 1, &batches[0], VK_NULL_HANDLE));
   VkSemaphoreWaitInfo host_wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &sem, .pValues = &signals[0].value};
   CK(vkWaitSemaphores(dev, &host_wait, 5000000000ull));
   if (map[0] != 1)
      return 1;

   VkResult result = vkQueueSubmit2(q, multi ? 2 : 1, &batches[1], fence);
   if (!strcmp(expect, "lost")) {
      printf("%s: submit returned %d\n", mode, result);
      return result != VK_ERROR_DEVICE_LOST;
   }
   uint64_t value;
   CK(vkGetSemaphoreCounterValue(dev, sem, &value));
   if (result != (fail_errno == ENOMEM ? VK_ERROR_OUT_OF_HOST_MEMORY :
                                         VK_ERROR_OUT_OF_DEVICE_MEMORY) ||
       map[0] != 1 || value != 1 || vkGetFenceStatus(dev, fence) != VK_NOT_READY)
      return 1;
   CK(vkQueueSubmit2(q, 1, &batches[1], fence));
   CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
   if (map[0] != 2)
      return 1;
   CK(vkQueueSubmit2(q, 1, &batches[2], VK_NULL_HANDLE));
   host_wait.pValues = &signals[2].value;
   CK(vkWaitSemaphores(dev, &host_wait, 5000000000ull));
   printf("%s: final word %u\n", mode, map[0]);
   return map[0] != 3;
}
