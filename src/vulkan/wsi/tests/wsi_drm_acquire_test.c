/* SPDX-License-Identifier: MIT */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <xf86drm.h>

#include "util/u_sync_provider.h"
#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_physical_device.h"
#include "wsi_common_private.h"

struct acquire_provider {
   struct util_sync_provider base;
   unsigned creates;
   unsigned destroys;
   unsigned transfers;
   unsigned fail_transfer;
};

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      abort();
   }
}

static int
create(struct util_sync_provider *base, uint32_t flags, uint32_t *handle)
{
   struct acquire_provider *p = (struct acquire_provider *)base;
   *handle = ++p->creates;
   return 0;
}

static int
destroy(struct util_sync_provider *base, uint32_t handle)
{
   struct acquire_provider *p = (struct acquire_provider *)base;
   require(handle == 1 || handle == 2, "destroyed a borrowed image syncobj");
   p->destroys++;
   return 0;
}

static int
wait(struct util_sync_provider *base, uint32_t *handles, unsigned count,
     int64_t timeout, unsigned flags, uint32_t *first)
{
   return 0;
}

static int
timeline_wait(struct util_sync_provider *base, uint32_t *handles,
              uint64_t *points, unsigned count, int64_t timeout, unsigned flags,
              uint32_t *first)
{
   abort();
}

static int
transfer(struct util_sync_provider *base, uint32_t dst, uint64_t dst_point,
         uint32_t src, uint64_t src_point, uint32_t flags)
{
   struct acquire_provider *p = (struct acquire_provider *)base;
   switch (++p->transfers) {
   case 1:
      require(src == 41 && src_point == 11 && dst == 2 && dst_point == 1,
              "missing previous application rendering on the acquire point");
      break;
   case 2:
      require(src == 42 && src_point == 17 && dst == 2 && dst_point == 2,
              "missing compositor release on the chain");
      break;
   case 3:
      require(src == 2 && src_point == 0 && dst == 1 && dst_point == 0,
              "must snapshot the entire chain as a binary fence");
      break;
   default:
      abort();
   }

   if (p->transfers == p->fail_transfer) {
      errno = EINVAL;
      return -1;
   }

   return 0;
}

static void
run(unsigned fail_transfer, enum vk_sync_features required)
{
   struct acquire_provider p = {
      .base = {
         .create = create,
         .destroy = destroy,
         .wait = wait,
         .timeline_wait = timeline_wait,
         .transfer = transfer,
      },
      .fail_transfer = fail_transfer,
   };
   const struct vk_sync_type type = vk_drm_syncobj_get_type_from_provider(&p.base);
   const struct vk_sync_type *types[] = {&type, NULL};
   struct vk_physical_device physical = {.supported_sync_types = types};
   struct vk_device dev = {
      .sync = &p.base,
      .physical = &physical,
      .alloc = *vk_default_allocator(),
   };
   vk_object_base_init(&dev, &dev.base, VK_OBJECT_TYPE_DEVICE);
   p.creates = p.destroys = 0;

   struct wsi_swapchain chain = {.device = vk_device_to_handle(&dev)};
   struct wsi_image image = {
      .explicit_sync = {
         [WSI_ES_ACQUIRE] = {.handle = 41, .timeline = 11},
         [WSI_ES_RELEASE] = {.handle = 42, .timeline = 17},
      },
   };

   struct vk_sync *out = NULL;
   const VkResult result =
      wsi_create_sync_for_image_syncobj(&chain, &image, required, &out);
   if (fail_transfer) {
      require(result != VK_SUCCESS && !out, "failed transfer published a payload");
      require(p.transfers == fail_transfer, "issued transfers after failure");
   } else {
      require(result == VK_SUCCESS && out && p.transfers == 3,
              "both timeline points must be transferred");
      require(vk_sync_as_drm_syncobj(out)->syncobj == 1 && p.destroys == 1,
              "must retain only the acquired binary payload");
      vk_sync_destroy(&dev, out);
   }
   require(p.creates == 2 && p.destroys == 2, "leaked a syncobj");
   vk_object_base_finish(&dev.base);
}

int
main(void)
{
   run(0, VK_SYNC_FEATURE_GPU_WAIT);
   run(0, VK_SYNC_FEATURE_CPU_WAIT);
   for (unsigned fail_transfer = 1; fail_transfer <= 3; fail_transfer++)
      run(fail_transfer, VK_SYNC_FEATURE_GPU_WAIT);
   return 0;
}
