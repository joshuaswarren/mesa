/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify hk_m5_rt_init() error propagation and cleanup: when rayTracingPipeline
 * is enabled on M5, intersector setup failures must return
 * VK_ERROR_OUT_OF_DEVICE_MEMORY rather than silently falling back with
 * rt->enabled == false.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx_bo.h"
#include "compiler/glsl_types.h"
#include "drm-uapi/asahi_drm.h"
#include "util/u_math.h"

#include "hk_device.h"
#include "hk_m5_rt.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   void *data;
   bool live;
};

static struct fake_bo fake_bos[16];
static unsigned fake_bo_calls;
static unsigned fake_bo_live;
static unsigned fail_alloc_at;
static unsigned fail_map_at;
static bool fail_compile;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
bool __real_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);
bool __wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);

static void
reset_fakes(unsigned alloc_fail, unsigned map_fail, bool compile_fail)
{
   CHECK(fake_bo_live == 0);
   memset(fake_bos, 0, sizeof(fake_bos));
   fake_bo_calls = 0;
   fail_alloc_at = alloc_fail;
   fail_map_at = map_fail;
   fail_compile = compile_fail;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   const unsigned call = ++fake_bo_calls;
   if (fail_alloc_at && call == fail_alloc_at)
      return NULL;

   CHECK(call <= ARRAY_SIZE(fake_bos));
   struct fake_bo *slot = &fake_bos[call - 1];
   memset(slot, 0, sizeof(*slot));

   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   slot->va.addr = (uint64_t)call * 0x1000000u;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo.flags = flags | AGX_BO_HOST_PTR;
   if (!fail_map_at || call != fail_map_at) {
      slot->data = calloc(1, alloc_size);
      CHECK(slot->data != NULL);
      slot->bo._map = slot->data;
   }
   slot->live = true;
   fake_bo_live++;
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(fake_bos); ++i) {
      if (&fake_bos[i].bo == bo) {
         CHECK(fake_bos[i].live);
         free(fake_bos[i].data);
         fake_bos[i].data = NULL;
         fake_bos[i].live = false;
         fake_bo_live--;
         return;
      }
   }
   CHECK(!"unexpected agx_bo_unreference");
}

bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   if (fail_compile)
      return false;
   return __real_agx_compile_shader_nir(nir, key, out);
}

static void
init_m5_dev(struct hk_device *dev, bool compute_resources, bool rt_pipeline)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.num_clusters_total = 1;
   dev->dev.params.num_dies = 1;
   if (compute_resources)
      dev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   dev->vk.enabled_features.rayTracingPipeline = rt_pipeline;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   struct hk_device dev;

   /* Without COMPUTE_RESOURCES the M5 intersector is unsupported and init is a
    * clean no-op. */
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, false, false);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(!dev.m5_rt.enabled);
   CHECK(fake_bo_calls == 0);
   CHECK(fake_bo_live == 0);

   /* BO allocation and map failures on each of the three BOs. */
   for (unsigned rt_pipe = 0; rt_pipe < 2; ++rt_pipe) {
      const VkResult expected =
         rt_pipe ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;

      for (unsigned which = 1; which <= 3; ++which) {
         reset_fakes(which, 0, false);
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);

         reset_fakes(0, which, false);
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);
      }

      /* Intersection table compilation failure. */
      reset_fakes(0, 0, true);
      init_m5_dev(&dev, true, rt_pipe != 0);
      CHECK(hk_m5_rt_init(&dev) == expected);
      CHECK(!dev.m5_rt.enabled);
      CHECK(fake_bo_live == 0);
   }

   /* Happy path with real shader compilation and clean teardown. */
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, true, true);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(dev.m5_rt.enabled);
   CHECK(fake_bo_live == 3);
   hk_m5_rt_finish(&dev);
   CHECK(!dev.m5_rt.enabled);
   CHECK(fake_bo_live == 0);

   glsl_type_singleton_decref();
   printf("m5 rt init: ok\n");
   return 0;
}
