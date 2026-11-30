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
 * hk-vulkan-refused-submit enomem|enospc|published|eio.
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
   if (++submits == 2) {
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
submit_fill(uint32_t value, uint64_t signal)
{
   VkCommandBuffer cb;
   vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cb);
   vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO});
   vkCmdFillBuffer(cb, buf, 0, VK_WHOLE_SIZE, value);
   vkEndCommandBuffer(cb);
   VkTimelineSemaphoreSubmitInfo ti = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &signal};
   return vkQueueSubmit(q, 1, &(VkSubmitInfo){VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti,
      .commandBufferCount = 1, .pCommandBuffers = &cb, .signalSemaphoreCount = 1, .pSignalSemaphores = &sem},
      VK_NULL_HANDLE);
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : "";
   const char *expect;
   if (!strcmp(mode, "enomem")) {
      fail_errno = ENOMEM;
      expect = "refused-host";
   } else if (!strcmp(mode, "enospc")) {
      fail_errno = ENOSPC;
      expect = "refused-device";
   } else if (!strcmp(mode, "published")) {
      fail_errno = ENOMEM;
      fail_publish = true;
      expect = "lost";
   } else if (!strcmp(mode, "eio")) {
      fail_errno = EIO;
      expect = "lost";
   } else {
      fprintf(stderr, "usage: %s enomem|enospc|published|eio\n", argv[0]);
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
      .pNext = &(VkPhysicalDeviceVulkan12Features){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .timelineSemaphore = VK_TRUE},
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
   while (!(mr.memoryTypeBits & (1u << type)) ||
          !(mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      type++;
   VkDeviceMemory mem;
   CK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = type}, NULL, &mem));
   CK(vkBindBufferMemory(dev, buf, mem, 0));
   uint32_t *map;
   CK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   CK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &(VkSemaphoreTypeCreateInfo){VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE}}, NULL, &sem));

   uint64_t v = 0;
   VkResult r1 = submit_fill(1, 1);
   VkResult w1 = vkWaitSemaphores(dev, &(VkSemaphoreWaitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &sem, .pValues = &(uint64_t){1}}, 5000000000ull);
   printf("submit 1: %d wait %d word %u\n", r1, w1, map[0]);

   VkResult r2 = submit_fill(2, 2);   /* the shim refuses this one */
   uint64_t v2 = 0;
   vkGetSemaphoreCounterValue(dev, sem, &v2);
   printf("submit 2: %d semaphore %lu word %u\n", r2, (unsigned long)v2, map[0]);

   VkResult r3 = submit_fill(2, 2);   /* retry */
   VkResult r4 = submit_fill(3, 3);
   VkResult w4 = vkWaitSemaphores(dev, &(VkSemaphoreWaitInfo){VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1, .pSemaphores = &sem, .pValues = &(uint64_t){3}}, 5000000000ull);
   VkResult idle = vkDeviceWaitIdle(dev);
   vkGetSemaphoreCounterValue(dev, sem, &v);
   printf("retry: %d next: %d wait %d idle %d semaphore %lu word %u\n", r3, r4, w4, idle,
          (unsigned long)v, map[0]);

   bool ok;
   if (!strcmp(expect, "lost"))
      ok = r1 == VK_SUCCESS && r2 == VK_ERROR_DEVICE_LOST;
   else
      ok = r1 == VK_SUCCESS && w1 == VK_SUCCESS &&
           r2 == (!strcmp(expect, "refused-host") ? VK_ERROR_OUT_OF_HOST_MEMORY
                                                  : VK_ERROR_OUT_OF_DEVICE_MEMORY) &&
           v2 == 1 && r3 == VK_SUCCESS && r4 == VK_SUCCESS && w4 == VK_SUCCESS && idle == VK_SUCCESS &&
           v == 3 && map[0] == 3;
   printf("%s: %s\n", expect, ok ? "OK" : "FAIL");
   return !ok;
}
