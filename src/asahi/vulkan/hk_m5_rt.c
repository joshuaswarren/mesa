/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_m5_rt.h"

#include <string.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "drm-uapi/asahi_drm.h"
#include "util/macros.h"
#include "util/u_math.h"

#include "hk_device.h"

static_assert(HK_M5_RT_POOL_B % 0x4000 == 0, "the pool is a multiple of 16 KiB");
static_assert((HK_M5_RT_FIRST_BLOCK + HK_M5_RT_BLOCKS) * HK_M5_RT_BLOCK_B <=
                 HK_M5_RT_POOL_B,
              "the table blocks fit the pool");
static_assert(HK_M5_RT_BLOCKS > 0 && HK_M5_RT_BLOCKS < (1u << 18),
              "the block count fits its 18-bit field");

#define HK_M5_RT_SCS_STATE_B 0x8000u
#define HK_M5_RT_SCS_PAGE_B  4096u

bool
hk_m5_rt_supported(const struct agx_device *dev)
{
   return agx_chip_g17_m5(dev->chip) &&
          agx_chip_isa_encoding(dev->chip) == AGX_ISA_ENCODING_AGX3C &&
          (dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_RESOURCES);
}

uint64_t
hk_m5_rt_upload_program(struct hk_device *dev, nir_shader *nir,
                        unsigned *nr_gprs)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   struct agx_shader_key key = {
      .dev = agx_gather_device_key(&dev->dev),
      .no_preamble = true,
   };
   struct agx_shader_part part = {0};
   agx_preprocess_nir(nir);
   if (!agx_compile_shader_nir(nir, &key, &part))
      return 0;

   const unsigned size = part.info.main_size;
   const unsigned at = ALIGN_POT(rt->code_used, HK_M5_RT_CODE_ALIGN);
   uint64_t va = 0;
   if (size && at + size <= HK_M5_RT_CODE_B) {
      memcpy((uint8_t *)agx_bo_map(rt->code) + at,
             (const uint8_t *)part.binary + part.info.main_offset, size);
      rt->code_used = at + size;
      va = rt->code->va->addr + at;
      if (nr_gprs)
         *nr_gprs = part.info.nr_gprs;
   }
   free(part.binary);
   return va;
}

void
hk_m5_rt_set_slot(struct hk_device *dev, unsigned slot, uint64_t entry)
{
   assert(slot < HK_M5_RT_SLOTS);
   uint64_t *table = (uint64_t *)((uint8_t *)agx_bo_map(dev->m5_rt.pool) +
                                  HK_M5_RT_FIRST_BLOCK * HK_M5_RT_BLOCK_B);
   table[slot * 2] = entry;
   table[slot * 2 + 1] = 0;
}

VkResult
hk_m5_rt_init(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   memset(rt, 0, sizeof(*rt));
   if (!hk_m5_rt_supported(&dev->dev))
      return VK_SUCCESS;

   /* One instance level (a TLAS over BLASes). The stack covers the deepest
    * node chain the M5 planner builds, seven pending siblings per level.
    * The driver payload holds the 64-byte ray packet and the 8-byte
    * completion record of each thread. */
   rt->layout = (struct hk_m5_rt_layout){
      .cliques = 96,
      .depth = 64,
      .levels = 1,
      .user_B = 0,
      .driver_B = 128,
   };
   rt->scs_layout = hk_m5_rt_pack_layout(&rt->layout);
   uint32_t total_B;
   if (!hk_m5_rt_layout_ends(rt->scs_layout, &rt->stacks_end, &rt->driver_end,
                             &total_B))
      return VK_SUCCESS;
   /* The auxiliary allocation is a per-USC page count on top of the
    * layout's pages; the kernel allots at least 8. Take the fixed state
    * (sections 1 and 2) and the level records (section 6), which gives 14
    * for a 96-clique single-level layout. */
   const uint32_t level_B =
      rt->layout.cliques * 256 * (rt->layout.levels + (rt->layout.levels > 1));
   rt->auxiliary_pages =
      DIV_ROUND_UP(HK_M5_RT_SCS_STATE_B + level_B, HK_M5_RT_SCS_PAGE_B);

   rt->pool = agx_bo_create(&dev->dev, HK_M5_RT_POOL_B, HK_M5_RT_POOL_B,
                            AGX_BO_WRITEBACK, "M5 intersection table");
   rt->code = agx_bo_create(&dev->dev, HK_M5_RT_CODE_B, HK_M5_RT_CODE_ALIGN,
                            AGX_BO_EXEC | AGX_BO_LOW_VA,
                            "M5 intersection programs");
   if (!rt->pool || !rt->code || !agx_bo_map(rt->pool) ||
       !agx_bo_map(rt->code)) {
      hk_m5_rt_finish(dev);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   memset(agx_bo_map(rt->pool), 0, HK_M5_RT_POOL_B);
   memset(agx_bo_map(rt->code), 0, HK_M5_RT_CODE_B);
   rt->enabled = true;
   return VK_SUCCESS;
}

void
hk_m5_rt_finish(struct hk_device *dev)
{
   struct hk_m5_rt *rt = &dev->m5_rt;
   agx_bo_unreference(&dev->dev, rt->pool);
   agx_bo_unreference(&dev->dev, rt->code);
   memset(rt, 0, sizeof(*rt));
}

void
hk_m5_rt_fill_compute(const struct hk_device *dev,
                      struct drm_asahi_cmd_compute_with_prior *cmd)
{
   const struct hk_m5_rt *rt = &dev->m5_rt;
   assert(rt->enabled);
   cmd->scs_layout = rt->scs_layout;
   cmd->cdm_auxiliary_allocation = rt->auxiliary_pages;
   cmd->intersection_pool = rt->pool->va->addr;
   cmd->intersection_pool_bytes = HK_M5_RT_POOL_B;
   cmd->intersection_first = HK_M5_RT_FIRST_BLOCK;
   cmd->intersection_count = HK_M5_RT_BLOCKS;
   cmd->intersection_default_program = rt->default_program;
   cmd->intersection_default_control = rt->default_control;
}
