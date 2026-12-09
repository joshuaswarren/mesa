/* Copyright 2026 Aurora Silicon */
/* SPDX-License-Identifier: MIT */

/* Direct unit tests for native AGX3 compute dispatches whose shader uses a
 * resource-info query (textureSize/imageSize/textureQueryLevels, etc.).
 *
 * Legacy G15 firmware (RTKit 2419 / macOS 14.x, without
 * DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH) uses the older direct CDM launch
 * layout which has no thread-invariant spill field in word 1 and rejects any
 * non-zero launch_template.word1.  Mesa computes resource-info queries from
 * descriptor memory, so a device without native compute preambles / spill
 * launches must not request 0x20 B of TI spill for uses_resource_info_query.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx3_cdm_direct_launch_semantic_core.h"
#include "asahi/lib/agx_device.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_cs_root_size.h"
#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "util/u_dynarray.h"

static unsigned checks;

#define CHECK(x)                                                               \
   do {                                                                        \
      ++checks;                                                                \
      if (!(x)) {                                                              \
         fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);                  \
         abort();                                                              \
      }                                                                        \
   } while (0)

static uint32_t
load_le32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, sizeof(v));
   return v;
}

static void
init_fixture(enum agx_chip chip, uint64_t features, struct hk_device *dev,
             struct hk_physical_device *pdev, struct hk_shader *s,
             struct hk_linked_shader *linked, struct agx_bo *linked_bo,
             struct agx_va *linked_va, struct hk_compute_pair_dispatch *p)
{
   memset(dev, 0, sizeof(*dev));
   memset(pdev, 0, sizeof(*pdev));
   memset(s, 0, sizeof(*s));
   memset(linked, 0, sizeof(*linked));
   memset(linked_bo, 0, sizeof(*linked_bo));
   memset(linked_va, 0, sizeof(*linked_va));
   memset(p, 0, sizeof(*p));

   dev->vk.physical = &pdev->vk;
   pdev->vk.properties.maxComputeWorkGroupInvocations = 1024;
   dev->dev.chip = chip;
   dev->dev.params.features = features;
   dev->dev.shader_base = UINT64_C(0x1000000000);

   linked_va->addr = dev->dev.shader_base + 0x200000;
   linked_bo->va = linked_va;
   p_atomic_set(&linked_bo->refcnt, 1);

   linked->b.bo = linked_bo;
   linked->b.entry_offset = 0x40;
   linked->b.size = 256;
   linked->b.nr_gprs = 24;

   s->only_linked = linked;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;

   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 64;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.binary_size = 256;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 12;
   s->b.info.uses_resource_info_query = true;

   p->exec_local[0] = 64;
   p->exec_local[1] = 1;
   p->exec_local[2] = 1;
   p->exec_threads[0] = 256;
   p->exec_threads[1] = 1;
   p->exec_threads[2] = 1;
   p->root_va = UINT64_C(0x5a89abcde0);
   p->root_size = hk_shader_root_size(s);
}

static void
check_direct_and_fused(enum agx_chip chip, uint64_t features,
                       bool expect_hal200_layout, bool expect_query_ti_spill)
{
   struct hk_device dev;
   struct hk_physical_device pdev;
   struct hk_shader s;
   struct hk_linked_shader linked;
   struct agx_bo linked_bo;
   struct agx_va linked_va;
   struct hk_compute_pair_dispatch pair;

   init_fixture(chip, features, &dev, &pdev, &s, &linked, &linked_bo,
                &linked_va, &pair);
   CHECK(agx_dev_query_ti_spill(&dev.dev) == expect_query_ti_spill);

   /* 1. Ordinary compute dispatch path (hk_dispatch_g17p_native). */
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *cs_buf = calloc(1, 0x4000);
   uint8_t *ioto_buf = calloc(1, 0x2000);
   struct hk_root_descriptor_table root_buf;
   CHECK(cmd && cs_buf && ioto_buf);

   memset(&root_buf, 0, sizeof(root_buf));
   root_buf.root_desc_addr = pair.root_va;

   cmd->vk.base.device = &dev.vk;
   cmd->vk.record_result = VK_SUCCESS;
   util_dynarray_init(&cmd->large_bos, NULL);
   cmd->ioto.map = ioto_buf;
   cmd->ioto.base = dev.dev.shader_base + 0x300000;
   cmd->ioto.capacity = 0x2000;
   cmd->state.cs.descriptors.root = root_buf;
   cmd->state.cs.descriptors.uploaded_root = (struct agx_ptr){
      .cpu = &root_buf,
      .gpu = pair.root_va,
   };
   cmd->state.cs.descriptors.uploaded_root_size = hk_shader_root_size(&s);
   cmd->state.cs.descriptors.uploaded_root_cpu_cached = true;

   struct hk_cs cs = {
      .cmd = cmd,
      .type = HK_CS_CDM,
      .current = cs_buf,
      .end = cs_buf + 0x4000,
   };

   const struct agx_grid grid = agx_3d(256, 1, 1);
   const struct agx_workgroup local = agx_workgroup(64, 1, 1);
   hk_dispatch_g17p_native(cmd, &cs, &s, grid, local);

   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK((uint8_t *)cs.current - cs_buf == AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);

   const uint32_t word1 = load_le32(cs_buf + 4);
   const uint32_t word3 = load_le32(cs_buf + 12);
   if (expect_hal200_layout) {
      CHECK((word3 & UINT32_C(0x40000000)) != 0);
      const uint32_t ti_word1 = word1 & ((UINT32_C(1) << 22) - 1);
      CHECK(ti_word1 == (expect_query_ti_spill ? UINT32_C(0x40) : 0));
   } else {
      CHECK(word3 == UINT32_C(0x40));
      CHECK((word1 & 0xffffu) == 0);
   }

   /* 2. Fused submit-pack compute dispatch path (hk_emit_fused_compute_dispatch). */
   memset(cs_buf, 0, 0x4000);
   memset(ioto_buf, 0, 0x2000);
   cs.current = cs_buf;
   cs.end = cs_buf + 0x4000;
   cs.weak_barrier_end = NULL;

   size_t ioto_used = 0;
   const uint64_t fused_ioto_va = dev.dev.shader_base + 0x310000;
   CHECK(hk_emit_fused_compute_dispatch(&dev, &cs, &s, &pair, ioto_buf,
                                        fused_ioto_va, 0x2000, &ioto_used));
   CHECK(ioto_used > 0);
   CHECK((uint8_t *)cs.current - cs_buf == AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE);

   const uint32_t f_word1 = load_le32(cs_buf + 4);
   const uint32_t f_word3 = load_le32(cs_buf + 12);
   if (expect_hal200_layout) {
      CHECK((f_word3 & UINT32_C(0x40000000)) != 0);
      const uint32_t ti_word1 = f_word1 & ((UINT32_C(1) << 22) - 1);
      CHECK(ti_word1 == (expect_query_ti_spill ? UINT32_C(0x40) : 0));
   } else {
      CHECK(f_word3 == UINT32_C(0x40));
      CHECK((f_word1 & 0xffffu) == 0);
   }

   hk_g17p_linked_compute_cache_finish(&linked);
   util_dynarray_fini(&cmd->large_bos);
   free(ioto_buf);
   free(cs_buf);
   free(cmd);
}

int
main(void)
{
   /* Legacy G15 firmware (no DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH):
    * uses_resource_info_query must not set launch_template.word1 != 0, or
    * agx3_g17p_native_compute_launch_pack() fails and hk_dispatch_g17p_native()
    * poisons the command buffer with VK_ERROR_FEATURE_NOT_PRESENT. */
   const enum agx_chip g15_chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G15S,
      AGX_CHIP_G15C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(g15_chips); ++i) {
      check_direct_and_fused(g15_chips[i], 0, false, false);
      check_direct_and_fused(g15_chips[i],
                             DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, true,
                             true);
   }

   /* HAL200 native chips keep the 0x20 B query TI spill allocation. */
   check_direct_and_fused(AGX_CHIP_G16G, 0, true, true);
   check_direct_and_fused(AGX_CHIP_G17P, 0, true, true);

   printf("PASS hk_g15_query_ti_spill (%u checks)\n", checks);
   return 0;
}
