/*
 * Copyright 2021 Red Hat, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/** VK_EXT_headless_surface */

#include "util/cnd_monotonic.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/stack_array.h"
#include "util/timespec.h"
#include "util/u_atomic.h"
#include "vk_device.h"
#include "vk_util.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

#include "drm-uapi/drm_fourcc.h"

struct wsi_headless {
   struct wsi_interface base;
};

static VkResult
wsi_headless_surface_get_support(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t queueFamilyIndex,
                                 VkBool32* pSupported)
{
   *pSupported = true;

   return VK_SUCCESS;
}

static const VkPresentModeKHR present_modes[] = {
   VK_PRESENT_MODE_MAILBOX_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_headless_surface_get_capabilities(VkIcdSurfaceBase *surface,
                                      struct wsi_device *wsi_device,
                                      VkSurfaceCapabilities2KHR* caps)
{
   /* For true mailbox mode, we need at least 4 images:
    *  1) One to scan out from
    *  2) One to have queued for scan-out
    *  3) One to be currently held by the Wayland compositor
    *  4) One to render to
    */
   caps->surfaceCapabilities.minImageCount = 4;
   /* There is no real maximum */
   caps->surfaceCapabilities.maxImageCount = 0;

   caps->surfaceCapabilities.currentExtent = (VkExtent2D) { -1, -1 };
   caps->surfaceCapabilities.minImageExtent = (VkExtent2D) { 1, 1 };
   caps->surfaceCapabilities.maxImageExtent = (VkExtent2D) {
      wsi_device->maxImageDimension2D,
      wsi_device->maxImageDimension2D,
   };

   caps->surfaceCapabilities.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.maxImageArrayLayers = 1;

   caps->surfaceCapabilities.supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;

   VkImageUsageFlags image_usage = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      image_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   VkImageUsageFlags2CreateInfoKHR *usage2 =
      vk_find_struct(caps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2) {
      usage2->usage = image_usage;
   } else {
      caps->surfaceCapabilities.supportedUsageFlags = image_usage;
   }

   return VK_SUCCESS;
}

static VkResult
wsi_headless_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       const void *info_next,
                                       VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_EXT);

   VkResult result =
      wsi_headless_surface_get_capabilities(surface, wsi_device,
                                      caps);

   vk_foreach_struct(sType, ext, caps->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected = ext;
         protected->supportsProtected = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         /* Unsupported */
         VkSurfacePresentScalingCapabilitiesKHR *scaling = ext;
         scaling->supportedPresentScaling = 0;
         scaling->supportedPresentGravityX = 0;
         scaling->supportedPresentGravityY = 0;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }
      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         /* Unsupported */
         VkSurfacePresentModeCompatibilityKHR *compat = ext;
         if (compat->pPresentModes == NULL) {
            if (!present_mode) {
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            }
            compat->presentModeCount = 1;
         } else if (compat->presentModeCount) {
            assert(present_mode);
            compat->presentModeCount = 1;
            compat->pPresentModes[0] = present_mode->presentMode;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = ext;

         wait->presentStageQueries = 0;
         wait->presentTimingSupported = VK_FALSE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT: {
         VkSwapchainFlagsSurfaceCapabilitiesEXT *surface_caps = ext;
         VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);

         if (pdevice->supported_extensions.EXT_multisampled_render_to_swapchain)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
         if (pdevice->supported_extensions.KHR_bind_memory2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_id2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_wait2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_swapchain_mutable_format)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
         if (pdevice->supported_extensions.EXT_present_timing)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
         if (pdevice->supported_extensions.KHR_swapchain_maintenance1 ||
             pdevice->supported_extensions.EXT_swapchain_maintenance1)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_EXT;
      }
      break;

      case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR: {
         VkSurfaceCapabilitiesPresentId2KHR *pid2 = ext;

         pid2->presentId2Supported = VK_TRUE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR: {
         VkSurfaceCapabilitiesPresentWait2KHR *pwait2 = ext;

         pwait2->presentWait2Supported = VK_TRUE;
         break;
      }

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}

static VkResult
wsi_headless_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t* pSurfaceFormatCount,
                                 VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   if (wsi_device->force_bgra8_unorm_first) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_B8G8R8A8_UNORM;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_R8G8B8A8_UNORM;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_B8G8R8A8_SRGB;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_R8G8B8A8_SRGB;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   } else {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_R8G8B8A8_UNORM;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_B8G8R8A8_UNORM;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_R8G8B8A8_SRGB;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, out_fmt) {
         out_fmt->format = VK_FORMAT_B8G8R8A8_SRGB;
         out_fmt->colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_headless_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                                  struct wsi_device *wsi_device,
                                  const void *info_next,
                                  uint32_t* pSurfaceFormatCount,
                                  VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   if (wsi_device->force_bgra8_unorm_first) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_B8G8R8A8_UNORM;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_R8G8B8A8_UNORM;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_B8G8R8A8_SRGB;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_R8G8B8A8_SRGB;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   } else {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_R8G8B8A8_UNORM;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_B8G8R8A8_UNORM;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_R8G8B8A8_SRGB;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, out_fmt) {
         out_fmt->surfaceFormat.format = VK_FORMAT_B8G8R8A8_SRGB;
         out_fmt->surfaceFormat.colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_headless_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       uint32_t* pPresentModeCount,
                                       VkPresentModeKHR* pPresentModes)
{
   if (pPresentModes == NULL) {
      *pPresentModeCount = ARRAY_SIZE(present_modes);
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, ARRAY_SIZE(present_modes));
   typed_memcpy(pPresentModes, present_modes, *pPresentModeCount);

   if (*pPresentModeCount < ARRAY_SIZE(present_modes))
      return VK_INCOMPLETE;
   else
      return VK_SUCCESS;
}

static VkResult
wsi_headless_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                            struct wsi_device *wsi_device,
                                            uint32_t* pRectCount,
                                            VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = (VkRect2D) {
         .offset = { 0, 0 },
         .extent = { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

struct wsi_headless_retirement {
   unsigned refcount;
   VkFence fence;
};

struct wsi_headless_image {
   struct wsi_image base;

   /* whether the host side ownership is taken by the app or the display */
   bool busy_on_host;

   /* whether the image may still be worked on by the device
    *
    * The headless display does not involve a presentation queue to wait for
    * the gpu out-fence. To let the app acquire the most likely idle image, we
    * use a second boolean to steer the app to acquire all the swapchain images
    * in a loop.
    */
   bool busy_on_device;

   struct wsi_headless_retirement *retirement;
   bool pending;
   uint64_t present_id;
   uint64_t previous_id;
};

struct wsi_headless_swapchain {
   struct wsi_swapchain base;

   /* WaitForPresent may run concurrently with acquire and present. */
   mtx_t present_lock;
   struct u_cnd_monotonic present_cond;
   uint64_t last_present_id;
   uint32_t next_image;

   struct wsi_headless_image images[0];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(wsi_headless_swapchain, base.base, VkSwapchainKHR,
                               VK_OBJECT_TYPE_SWAPCHAIN_KHR)

static struct wsi_image *
wsi_headless_swapchain_get_wsi_image(struct wsi_swapchain *wsi_chain,
                                     uint32_t image_index)
{
   struct wsi_headless_swapchain *chain =
      (struct wsi_headless_swapchain *)wsi_chain;
   return &chain->images[image_index].base;
}

static void
wsi_headless_retirement_unref(const struct wsi_swapchain *chain,
                              struct wsi_headless_retirement *retirement)
{
   if (!retirement || !p_atomic_dec_zero(&retirement->refcount))
      return;

   chain->wsi->DestroyFence(chain->device, retirement->fence, &chain->alloc);
   vk_free(&chain->alloc, retirement);
}

static VkResult
wsi_headless_prepare_retirement(const struct wsi_swapchain *chain,
                                 struct wsi_headless_image *image)
{
   const struct wsi_device *wsi = chain->wsi;
   const struct wsi_headless_retirement *old = image->retirement;

   /* The image is acquired, so no new waiter can take a reference. */
   assert(!image->pending);
   if (old && p_atomic_read(&old->refcount) == 1)
      return wsi->ResetFences(chain->device, 1, &old->fence);

   struct wsi_headless_retirement *retirement =
      vk_alloc(&chain->alloc, sizeof(*retirement), 8,
               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!retirement)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const VkFenceCreateInfo fence_info = {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   };
   VkResult result = wsi->CreateFence(chain->device, &fence_info,
                                      &chain->alloc, &retirement->fence);
   if (result != VK_SUCCESS) {
      vk_free(&chain->alloc, retirement);
      return result;
   }

   retirement->refcount = 1;
   wsi_headless_retirement_unref(chain, image->retirement);
   image->retirement = retirement;
   return VK_SUCCESS;
}

/* Periodically recheck device status even if loss prevents signaling. */
static uint64_t
wsi_headless_wait_slice(uint64_t deadline)
{
   uint64_t now = os_time_get_nano();
   return deadline > now ? MIN2(deadline - now, 100000000) : 0;
}

static VkResult
wsi_headless_wait_fences(const struct wsi_swapchain *chain, uint32_t count,
                         const VkFence *fences, VkBool32 all, uint64_t deadline)
{
   VkResult result;
   do {
      result = chain->wsi->WaitForFences(chain->device, count, fences, all,
                                         wsi_headless_wait_slice(deadline));
   } while (result == VK_TIMEOUT && wsi_headless_wait_slice(deadline));
   return result;
}

static VkResult
wsi_headless_acquire_ready_image(struct wsi_headless_swapchain *chain,
                                 uint64_t timeout, uint32_t *image_index)
{
   struct wsi_swapchain *wsi_chain = &chain->base;
   const struct wsi_device *wsi = wsi_chain->wsi;
   VK_FROM_HANDLE(vk_device, device, wsi_chain->device);
   const uint64_t deadline = os_time_get_absolute_timeout(timeout);
   STACK_ARRAY(VkFence, pending, wsi_chain->image_count);
   if (!pending)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result;
   for (;;) {
      if (vk_device_is_lost(device)) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }

      uint32_t pending_count = 0;
      for (uint32_t n = 0; n < wsi_chain->image_count; n++) {
         const uint32_t i = (chain->next_image + n) % wsi_chain->image_count;
         struct wsi_headless_image *image = &chain->images[i];
         if (image->busy_on_host)
            continue;

         if (image->pending) {
            VkFence fence = image->retirement->fence;
            result = wsi->GetFenceStatus(wsi_chain->device, fence);
            if (result == VK_NOT_READY) {
               pending[pending_count++] = fence;
               continue;
            }
            if (result != VK_SUCCESS)
               goto out;
         }

         /* Common acquire may use already-signaled payloads. Only return
          * images whose own GPU work has retired, irrespective of ID order. */
         mtx_lock(&chain->present_lock);
         image->pending = false;
         mtx_unlock(&chain->present_lock);
         image->busy_on_host = true;
         chain->next_image = (i + 1) % wsi_chain->image_count;
         *image_index = i;
         result = VK_SUCCESS;
         goto out;
      }

      const uint64_t slice = wsi_headless_wait_slice(deadline);
      if (!slice) {
         result = timeout ? VK_TIMEOUT : VK_NOT_READY;
         break;
      }

      if (pending_count) {
         result = wsi->WaitForFences(wsi_chain->device, pending_count, pending,
                                     VK_FALSE, slice);
         if (result != VK_SUCCESS && result != VK_TIMEOUT)
            break;
         if (result == VK_TIMEOUT && !wsi_headless_wait_slice(deadline))
            break;
      } else {
         result = vk_device_check_status(device);
         if (result != VK_SUCCESS)
            break;
         os_time_nanosleep_until(os_time_get_absolute_timeout(slice));
      }
   }

out:
   STACK_ARRAY_FINISH(pending);
   return result;
}

static VkResult
wsi_headless_swapchain_release_images(struct wsi_swapchain *wsi_chain,
                                      uint32_t count, const uint32_t *indices)
{
   struct wsi_headless_swapchain *chain =
      (struct wsi_headless_swapchain *)wsi_chain;

   for (uint32_t i = 0; i < count; i++) {
      uint32_t index = indices[i];
      assert(index < chain->base.image_count);
      assert(!chain->images[index].pending);
      chain->images[index].busy_on_device = false;
      chain->images[index].busy_on_host = false;
   }

   return VK_SUCCESS;
}

static bool
wsi_headless_swapchain_is_async(const struct wsi_swapchain *chain)
{
   VK_FROM_HANDLE(vk_device, device, chain->device);
   return wsi_headless_async_enabled(chain->wsi, device);
}

static VkResult
wsi_headless_swapchain_acquire_next_image(struct wsi_swapchain *wsi_chain,
                                          const VkAcquireNextImageInfoKHR *info,
                                          uint32_t *image_index)
{
   struct wsi_headless_swapchain *chain =
      (struct wsi_headless_swapchain *)wsi_chain;
   if (wsi_headless_swapchain_is_async(wsi_chain))
      return wsi_headless_acquire_ready_image(chain, info->timeout, image_index);

   struct timespec start_time, end_time;
   struct timespec rel_timeout;

   timespec_from_nsec(&rel_timeout, info->timeout);

   clock_gettime(CLOCK_MONOTONIC, &start_time);
   timespec_add(&end_time, &rel_timeout, &start_time);

   while (1) {
      /* Try to find a free image. */
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (!chain->images[i].busy_on_host) {
            if (chain->images[i].busy_on_device) {
               /* simple trick to avoid the just presented image */
               chain->images[i].busy_on_device = false;
               continue;
            }

            /* We found a non-busy image */
            *image_index = i;
            chain->images[i].busy_on_host = true;
            chain->images[i].busy_on_device = true;
            return VK_SUCCESS;
         }
      }

      /* Check for timeout. */
      struct timespec current_time;
      clock_gettime(CLOCK_MONOTONIC, &current_time);
      if (timespec_after(&current_time, &end_time))
         return VK_NOT_READY;
   }
}

static VkResult
wsi_headless_swapchain_queue_present(struct wsi_swapchain *wsi_chain,
                                     uint32_t image_index,
                                     uint64_t present_id,
                                     const VkPresentRegionKHR *damage)
{
   struct wsi_headless_swapchain *chain =
      (struct wsi_headless_swapchain *)wsi_chain;

   assert(image_index < chain->base.image_count);

   chain->images[image_index].busy_on_host = false;

   return VK_SUCCESS;
}

static void
wsi_headless_publish_present(struct wsi_headless_swapchain *chain,
                             uint32_t index, uint64_t present_id)
{
   struct wsi_headless_image *image = &chain->images[index];

   assert(image->base.acquired && image->busy_on_host && !image->pending);
   image->base.acquired = false;
   image->base.present_serial = ++chain->base.present_serial;
   image->busy_on_host = false;

   if (chain->base.wsi->set_memory_ownership)
      chain->base.wsi->set_memory_ownership(chain->base.device,
                                            image->base.memory, false);

   mtx_lock(&chain->present_lock);
   image->pending = true;
   image->present_id = present_id;
   image->previous_id = chain->last_present_id;
   if (present_id) {
      assert(present_id > chain->last_present_id);
      chain->last_present_id = present_id;
      u_cnd_monotonic_broadcast(&chain->present_cond);
   }
   mtx_unlock(&chain->present_lock);
}

VkResult
wsi_headless_queue_present_async(struct vk_queue *queue,
                                 const VkPresentInfoKHR *info)
{
   struct vk_device *device = queue->base.device;
   const struct wsi_device *wsi = device->physical->wsi_device;
   const VkQueue queue_handle = vk_queue_to_handle(queue);
   const VkPresentIdKHR *ids = vk_find_struct_const(info->pNext, PRESENT_ID_KHR);
   const VkPresentId2KHR *ids2 = vk_find_struct_const(info->pNext, PRESENT_ID_2_KHR);
   const VkSwapchainPresentFenceInfoKHR *present_fences =
      vk_find_struct_const(info->pNext, SWAPCHAIN_PRESENT_FENCE_INFO_KHR);

   STACK_ARRAY(VkSemaphoreSubmitInfo, waits, info->waitSemaphoreCount);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!waits)
      goto out;

   /* Only private state can change before the application's waits are moved. */
   for (uint32_t i = 0; i < info->swapchainCount; i++) {
      VK_FROM_HANDLE(wsi_headless_swapchain, chain, info->pSwapchains[i]);
      result = wsi_headless_prepare_retirement(
         &chain->base, &chain->images[info->pImageIndices[i]]);
      if (result != VK_SUCCESS)
         goto out;
   }

   for (uint32_t i = 0; i < info->waitSemaphoreCount; i++) {
      waits[i] = (VkSemaphoreSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = info->pWaitSemaphores[i],
         .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      };
   }

   VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = info->waitSemaphoreCount,
      .pWaitSemaphoreInfos = waits,
   };

   /* The only waits submitted to the application queue are its own. A
    * retirement fence covers this queue's work, never an earlier present
    * from another queue. Submit additional fences without any waits. */
   for (uint32_t i = 0; i < info->swapchainCount; i++) {
      VK_FROM_HANDLE(wsi_headless_swapchain, chain, info->pSwapchains[i]);
      struct wsi_headless_image *image = &chain->images[info->pImageIndices[i]];
      result = wsi->QueueSubmit2(queue_handle, 1, &submit,
                                 image->retirement->fence);
      if (result != VK_SUCCESS) {
         if (i || info->waitSemaphoreCount ||
             (result != VK_ERROR_OUT_OF_HOST_MEMORY &&
              result != VK_ERROR_OUT_OF_DEVICE_MEMORY))
            goto submit_failed;
         goto out;
      }
      submit.waitSemaphoreInfoCount = 0;
      submit.pWaitSemaphoreInfos = NULL;
   }

   /* The ordered queue path supplies the required ordering of presentation
    * fences for the same swapchain on this queue. It also supplies the
    * usual fence payload for external export and reset. Across queues
    * Vulkan permits these fences to complete independently. */
   if (present_fences && present_fences->pFences) {
      for (uint32_t i = 0; i < info->swapchainCount; i++) {
         VkFence fence = present_fences->pFences[i];
         if (fence == VK_NULL_HANDLE)
            continue;
         result = wsi->QueueSubmit2(queue_handle, 1, &submit, fence);
         if (result != VK_SUCCESS)
            goto submit_failed;
      }
   }

   for (uint32_t i = 0; i < info->swapchainCount; i++) {
      VK_FROM_HANDLE(wsi_headless_swapchain, chain, info->pSwapchains[i]);
      uint64_t present_id = 0;
      if (ids && ids->pPresentIds)
         present_id = ids->pPresentIds[i];
      /* Both extension structs share the same ID namespace. A zero
       * entry in one must not erase the ID supplied in the other. */
      if (ids2 && ids2->pPresentIds)
         present_id = MAX2(present_id, ids2->pPresentIds[i]);
      wsi_headless_publish_present(chain, info->pImageIndices[i], present_id);
   }
   result = VK_SUCCESS;
   goto out;

submit_failed:
   /* Wait payloads may have moved, or some signal work may be accepted.
    * The native driver's lost-device teardown drains host submissions. */
   result = vk_device_set_lost(device, "Headless present submission failed");
out:
   if (info->pResults) {
      for (uint32_t i = 0; i < info->swapchainCount; i++)
         info->pResults[i] = result;
   }
   STACK_ARRAY_FINISH(waits);
   return result;
}

static VkResult
wsi_headless_wait_for_id(struct wsi_headless_swapchain *chain,
                         uint64_t wait_id, uint64_t timeout)
{
   const struct wsi_swapchain *wsi_chain = &chain->base;
   VK_FROM_HANDLE(vk_device, device, wsi_chain->device);
   const uint64_t deadline = os_time_get_absolute_timeout(timeout);
   STACK_ARRAY(VkFence, fences, wsi_chain->image_count);
   STACK_ARRAY(struct wsi_headless_retirement *, refs, wsi_chain->image_count);
   uint32_t count = 0;
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   if (!fences || !refs)
      goto out;

   for (;;) {
      result = vk_device_check_status(device);
      if (result != VK_SUCCESS)
         goto out;

      mtx_lock(&chain->present_lock);
      if (wait_id <= chain->last_present_id)
         break;

      const uint64_t slice = wsi_headless_wait_slice(deadline);
      if (!slice) {
         mtx_unlock(&chain->present_lock);
         result = VK_TIMEOUT;
         goto out;
      }

      const uint64_t wake = os_time_get_absolute_timeout(slice);
      struct timespec abs_time;
      timespec_from_nsec(&abs_time, wake);
      int ret = u_cnd_monotonic_timedwait(&chain->present_cond,
                                         &chain->present_lock, &abs_time);
      mtx_unlock(&chain->present_lock);
      if (ret != thrd_success && ret != thrd_timedout) {
         result = VK_ERROR_UNKNOWN;
         goto out;
      }
   }

   /* The first submitted ID >= wait_id ends the required prefix. An image
    * whose predecessor ID is below wait_id belongs to that prefix. Earlier
    * presentations which were reacquired are already complete. This also
    * handles skipped IDs and repeated reuse ahead of an unfinished image. */
   for (uint32_t i = 0; wait_id && i < wsi_chain->image_count; i++) {
      struct wsi_headless_image *image = &chain->images[i];
      if (!image->pending || !image->present_id || image->previous_id >= wait_id)
         continue;

      struct wsi_headless_retirement *retirement = image->retirement;
      p_atomic_inc(&retirement->refcount);
      refs[count] = retirement;
      fences[count++] = retirement->fence;
   }
   mtx_unlock(&chain->present_lock);

   if (count)
      result = wsi_headless_wait_fences(wsi_chain, count, fences, VK_TRUE, deadline);
out:
   for (uint32_t i = 0; i < count; i++)
      wsi_headless_retirement_unref(wsi_chain, refs[i]);
   STACK_ARRAY_FINISH(refs);
   STACK_ARRAY_FINISH(fences);
   return result;
}

static VkResult
wsi_headless_swapchain_wait_for_present(struct wsi_swapchain *wsi_chain,
                                        uint64_t waitValue,
                                        uint64_t timeout)
{
   if (wsi_headless_swapchain_is_async(wsi_chain))
      return wsi_headless_wait_for_id((struct wsi_headless_swapchain *)wsi_chain,
                                      waitValue, timeout);

   return wsi_swapchain_wait_for_present_semaphore(
      wsi_chain, waitValue, timeout);
}

static void
wsi_headless_finish_retirements(struct wsi_headless_swapchain *chain)
{
   struct wsi_swapchain *wsi_chain = &chain->base;
   VK_FROM_HANDLE(vk_device, device, wsi_chain->device);

   for (uint32_t i = 0; i < wsi_chain->image_count; i++) {
      struct wsi_headless_image *image = &chain->images[i];
      if (!image->pending)
         continue;

      VkResult result = wsi_headless_wait_fences(
         wsi_chain, 1, &image->retirement->fence, VK_TRUE, UINT64_MAX);
      if (result != VK_SUCCESS) {
         vk_device_set_lost(device, "Failed to drain headless present work");
         break;
      }
   }

   for (uint32_t i = 0; i < wsi_chain->image_count; i++)
      wsi_headless_retirement_unref(wsi_chain, chain->images[i].retirement);
   u_cnd_monotonic_destroy(&chain->present_cond);
   mtx_destroy(&chain->present_lock);
}

static VkResult
wsi_headless_swapchain_destroy(struct wsi_swapchain *wsi_chain,
                               const VkAllocationCallbacks *pAllocator)
{
   struct wsi_headless_swapchain *chain =
      (struct wsi_headless_swapchain *)wsi_chain;

   if (wsi_headless_swapchain_is_async(wsi_chain))
      wsi_headless_finish_retirements(chain);

   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      if (chain->images[i].base.image != VK_NULL_HANDLE)
         wsi_destroy_image(&chain->base, &chain->images[i].base);
   }

   wsi_swapchain_finish(&chain->base);

   vk_free(pAllocator, chain);

   return VK_SUCCESS;
}

static VkResult
wsi_headless_surface_create_swapchain(VkIcdSurfaceBase *icd_surface,
                                      VkDevice device,
                                      struct wsi_device *wsi_device,
                                      const VkSwapchainCreateInfoKHR* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      struct wsi_swapchain **swapchain_out)
{
   struct wsi_headless_swapchain *chain;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   int num_images = pCreateInfo->minImageCount;

   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);
   chain = vk_zalloc(pAllocator, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkDrmFormatModifierPropertiesListEXT mod_list = {
      .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
   };
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
      .pNext = &mod_list,
   };
   if (!wsi_device->sw && wsi_device->supports_modifiers) {
      wsi_device->GetPhysicalDeviceFormatProperties2(
         wsi_device->pdevice, pCreateInfo->imageFormat, &props);
      assert(mod_list.drmFormatModifierCount > 0);
   }

   STACK_ARRAY(VkDrmFormatModifierPropertiesEXT, mod_props,
               mod_list.drmFormatModifierCount);
   STACK_ARRAY(uint64_t, mods, mod_list.drmFormatModifierCount);

   if (mod_list.drmFormatModifierCount > 0) {
      mod_list.pDrmFormatModifierProperties = mod_props;
      wsi_device->GetPhysicalDeviceFormatProperties2(
         wsi_device->pdevice, pCreateInfo->imageFormat, &props);

      for (uint32_t i = 0; i < mod_list.drmFormatModifierCount; i++)
         mods[i] = mod_props[i].drmFormatModifier;
   }

   struct wsi_base_image_params *image_params = NULL;
   struct wsi_cpu_image_params cpu_params;
   struct wsi_drm_image_params drm_params;
   if (wsi_device->sw) {
      cpu_params = (struct wsi_cpu_image_params) {
         .base.image_type = WSI_IMAGE_TYPE_CPU,
         .no_readback = true,
      };
      image_params = &cpu_params.base;
   } else {
      drm_params = (struct wsi_drm_image_params) {
         .base.image_type = WSI_IMAGE_TYPE_DRM,
         .same_gpu = true,
         .num_modifier_lists = mod_list.drmFormatModifierCount > 0 ? 1 : 0,
         .num_modifiers = &mod_list.drmFormatModifierCount,
         .modifiers = (const uint64_t **)&mods,
      };
      image_params = &drm_params.base;
   }

   result = wsi_swapchain_init(wsi_device, &chain->base, device,
                               pCreateInfo, image_params, pAllocator);

   STACK_ARRAY_FINISH(mods);
   STACK_ARRAY_FINISH(mod_props);

   if (result != VK_SUCCESS)
      goto fail_free_chain;

   chain->base.destroy = wsi_headless_swapchain_destroy;
   chain->base.get_wsi_image = wsi_headless_swapchain_get_wsi_image;
   chain->base.acquire_next_image = wsi_headless_swapchain_acquire_next_image;
   chain->base.release_images = wsi_headless_swapchain_release_images;
   chain->base.queue_present = wsi_headless_swapchain_queue_present;
   chain->base.wait_for_present = wsi_headless_swapchain_wait_for_present;
   chain->base.wait_for_present2 = wsi_headless_swapchain_wait_for_present;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, pCreateInfo);
   chain->base.image_count = num_images;

   const bool async_headless = wsi_headless_swapchain_is_async(&chain->base);
   if (async_headless) {
      assert(chain->base.blit.type == WSI_SWAPCHAIN_NO_BLIT &&
             !chain->base.image_info.explicit_sync &&
             chain->base.dma_buf_semaphore == VK_NULL_HANDLE);
      if (mtx_init(&chain->present_lock, mtx_plain) != thrd_success) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_finish_chain;
      }
      if (u_cnd_monotonic_init(&chain->present_cond) != thrd_success) {
         mtx_destroy(&chain->present_lock);
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_finish_chain;
      }
   }

   uint32_t image = 0;
   for (; image < chain->base.image_count; image++) {
      result = wsi_create_image(&chain->base, &chain->base.image_info,
                                &chain->images[image].base);
      if (result != VK_SUCCESS)
         goto fail_destroy_images;

      chain->images[image].busy_on_host = false;
      chain->images[image].busy_on_device = false;
   }

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail_destroy_images:
   for (uint32_t i = 0; i < image; i++)
      wsi_destroy_image(&chain->base, &chain->images[i].base);
   if (async_headless)
      wsi_headless_finish_retirements(chain);
fail_finish_chain:
   wsi_swapchain_finish(&chain->base);
fail_free_chain:
   vk_free(pAllocator, chain);

   return result;
}

VkResult
wsi_headless_init_wsi(struct wsi_device *wsi_device,
                      const VkAllocationCallbacks *alloc,
                      VkPhysicalDevice physical_device)
{
   struct wsi_headless *wsi;
   VkResult result;

   wsi = vk_alloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->base.get_support = wsi_headless_surface_get_support;
   wsi->base.get_capabilities2 = wsi_headless_surface_get_capabilities2;
   wsi->base.get_formats = wsi_headless_surface_get_formats;
   wsi->base.get_formats2 = wsi_headless_surface_get_formats2;
   wsi->base.get_present_modes = wsi_headless_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_headless_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_headless_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_HEADLESS] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_HEADLESS] = NULL;

   return result;
}

void
wsi_headless_finish_wsi(struct wsi_device *wsi_device,
                        const VkAllocationCallbacks *alloc)
{
   struct wsi_headless *wsi =
      (struct wsi_headless *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_HEADLESS];
   if (!wsi)
      return;

   vk_free(alloc, wsi);
}

VkResult wsi_CreateHeadlessSurfaceEXT(
    VkInstance                                  _instance,
    const VkHeadlessSurfaceCreateInfoEXT*       pCreateInfo,
    const VkAllocationCallbacks*                pAllocator,
    VkSurfaceKHR*                               pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   VkIcdSurfaceHeadless *surface;

   surface = vk_alloc2(&instance->alloc, pAllocator, sizeof *surface, 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.platform = VK_ICD_WSI_PLATFORM_HEADLESS;

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base);
   return VK_SUCCESS;
}
