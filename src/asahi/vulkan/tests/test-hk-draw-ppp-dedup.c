/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU-only unit tests for VDM vertex-state deduplication, per-command-buffer
 * PPP record upload caching & 4-entry M5 pack memo, per-command-buffer
 * draw-params/draw-ID/group-count caching, superset root-table reuse, and
 * zero-copy push-descriptor no-op elision across AGX2/G15/G16/G17P/G17S. */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_hal200_draw_state.h"
#include "asahi/lib/agx_ppp_hal200_graphics_core.h"
#include "asahi/lib/agx_ppp_hal300_graphics_core.h"
#include "asahi/lib/agx_m5_va.h"
#include "asahi/lib/agx_vdm_state_update_core.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_descriptor_update_template.h"
#include "vk_pipeline_layout.h"

static unsigned checks;

#define CHECK(cond)                                                            \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         return 1;                                                             \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   uint8_t stream[0x2000];
   uint8_t main_pool[0x10000];
   uint8_t root_pool[0x10000];
   uint8_t usc_pool[0x4000];
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, bool cpu_cached)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.vdm_allocations);
   util_dynarray_init(&f->cmd.sync_pass_records, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.oq_ends, NULL);
   util_dynarray_init(&f->cmd.meta_push_saves, NULL);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   f->cmd.uploader.main.map = f->main_pool;
   f->cmd.uploader.main.base = UINT64_C(0x10000000);
   f->cmd.uploader.main.capacity = sizeof(f->main_pool);
   f->cmd.uploader.main.offset = 0;

   f->cmd.uploader.usc.map = f->usc_pool;
   f->cmd.uploader.usc.base = UINT64_C(0x20000000);
   f->cmd.uploader.usc.capacity = sizeof(f->usc_pool);
   f->cmd.uploader.usc.offset = 0;
   f->cmd.uploader.main.cpu_cached = cpu_cached;

   f->cmd.uploader.root.map = f->root_pool;
   f->cmd.uploader.root.base = UINT64_C(0x20000000);
   f->cmd.uploader.root.capacity = sizeof(f->root_pool);
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.root.cpu_cached = cpu_cached;

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_VDM;
   f->cs.start = f->stream;
   f->cs.current = f->stream;
   f->cs.end = f->stream + sizeof(f->stream);
   f->cs.chunk.cpu = f->stream;
   f->cs.chunk.gpu = UINT64_C(0x30000000);
   f->cmd.current_cs.gfx = &f->cs;
   list_addtail(&f->cs.node, &f->cmd.control_streams);
}

static void
fixture_fini(struct test_fixture *f)
{
   for (unsigned i = 0; i < HK_MAX_SETS; ++i) {
      if (f->cmd.state.gfx.descriptors.push[i])
         vk_free(&f->pool.vk.alloc, f->cmd.state.gfx.descriptors.push[i]);
      if (f->cmd.state.cs.descriptors.push[i])
         vk_free(&f->pool.vk.alloc, f->cmd.state.cs.descriptors.push[i]);
   }
   util_dynarray_fini(&f->cmd.sync_pass_records);
   util_dynarray_fini(&f->cmd.sparse_sites);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.oq_ends);
   util_dynarray_fini(&f->cmd.meta_push_saves);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
}

static int
test_vdm_vertex_state_dedup_and_invalidation(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, chips[c], true);

      uint8_t vdm_a[AGX_VDM_STATE_UPDATE_LENGTH];
      uint8_t vdm_b[AGX_VDM_STATE_UPDATE_LENGTH];
      memset(vdm_a, 0x11, sizeof(vdm_a));
      memset(vdm_b, 0x11, sizeof(vdm_b));
      vdm_b[12] = 0x22; /* Different vertex pipeline VA */

      /* AGX3 VDM Vertex State Update deduplication */
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));
      CHECK(!hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_b, sizeof(vdm_b)));
      CHECK(!hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_b, sizeof(vdm_b)));
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));

      /* AGX2 VDM vertex-state deduplication */
      uint32_t agx2_a[6] = {1, 2, 3, 4, 5, 0};
      uint32_t agx2_b[6] = {1, 2, 99, 4, 5, 0};
      CHECK(hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_a, sizeof(agx2_a)));
      CHECK(!hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_a, sizeof(agx2_a)));
      CHECK(hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_b, sizeof(agx2_b)));
      CHECK(!hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_b, sizeof(agx2_b)));

      /* hk_cmd_buffer_dirty_all() (render pass / ExecuteCommands / meta) must
       * invalidate both latched VDM snapshots on current_cs.gfx. */
      hk_cmd_buffer_dirty_all(&f->cmd);
      CHECK(!f->cs.agx3_vdm_vs_emitted_valid);
      CHECK(!f->cs.agx2_vdm_vs_emitted_valid);
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));
      CHECK(hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_b, sizeof(agx2_b)));

      /* Explicit hk_cs_invalidate_vdm_vertex_state() (mesh state, indirect
       * multi-draw, DrawIndirectCount truncation, VDM chunk link) forces
       * re-emission of the identical bytes. */
      hk_cs_invalidate_vdm_vertex_state(&f->cs);
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));
      CHECK(hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_b, sizeof(agx2_b)));

      /* Real VDM chunk link via hk_ensure_cs_has_space() must invalidate
       * latched VDM vertex state (and native AGX3 g17p_bind_tail.valid) when
       * enough space exists in main uploader for a 64 KiB continuation chunk. */
      if (chips[c] == AGX_CHIP_G17P || chips[c] == AGX_CHIP_G17S ||
          chips[c] == AGX_CHIP_G13G) {
         uint8_t *big_pool = calloc(1, 0x30000);
         CHECK(big_pool != NULL);
         f->cmd.uploader.main.map = big_pool;
         f->cmd.uploader.main.base = chips[c] == AGX_CHIP_G17S ? AGX_M5_DRIVER_BASE + 0x100000 : UINT64_C(0x40000000);
         f->cmd.uploader.main.capacity = 0x30000;
         f->cmd.uploader.main.offset = 0;
         struct hk_vdm_allocation vdm_alias = {
            .addr = UINT64_C(0x40000000),
            .size = 0x30000,
            .alias = AGX_G17P_VDM_ALIAS_BASE,
         };
         if (chips[c] == AGX_CHIP_G17P)
            f->cmd.g17p_vdm_last_allocation = &vdm_alias;
         f->cs.current = f->cs.end - 0x400; /* Forces link for 0x2000 request */
         f->cs.g17p_bind_tail.valid = true;
         CHECK(f->cs.agx3_vdm_vs_emitted_valid);
         CHECK(f->cs.agx2_vdm_vs_emitted_valid);
         hk_ensure_cs_has_space(&f->cmd, &f->cs, 0x2000);
         CHECK(f->cs.stream_linked);
         CHECK(!f->cs.agx3_vdm_vs_emitted_valid);
         CHECK(!f->cs.agx2_vdm_vs_emitted_valid);
         if (chips[c] == AGX_CHIP_G17P)
            CHECK(!f->cs.g17p_bind_tail.valid);
         CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm_a, sizeof(vdm_a)));
         CHECK(hk_cs_should_emit_agx2_vdm_vs(&f->cs, agx2_b, sizeof(agx2_b)));
         f->cmd.g17p_vdm_last_allocation = NULL;
         free(big_pool);
      }

      /* Fresh hk_cs (new render pass) starts invalidated. */
      struct hk_cs cs2;
      memset(&cs2, 0, sizeof(cs2));
      CHECK(!cs2.agx3_vdm_vs_emitted_valid);
      CHECK(!cs2.agx2_vdm_vs_emitted_valid);
      CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs2, vdm_a, sizeof(vdm_a)));

      fixture_fini(f);
      free(f);
   }

   return 0;
}

static int
test_ppp_record_upload_cache_and_m5_pack_memo(void)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G17S, true);

   /* Pack 4 distinct M5 HAL300 graphics cores (alternating cull/depth/FS). */
   struct agx_ppp_hal300_graphics_fields fields[5];
   struct agx_ppp_hal300_graphics_core cores[5];
   for (unsigned i = 0; i < 5; ++i) {
      memset(&fields[i], 0, sizeof(fields[i]));
      fields[i].viewport_count = 1;
      fields[i].fragment_program = UINT64_C(0x100000000) + i * 0x100u;
      fields[i].cull_mode = i % 3;
      fields[i].front_face_ccw = (i & 1) != 0;
      fields[i].scissor_enable = true;
      fields[i].object_type = AGX_PPP_HAL300_TRIANGLES;
      fields[i].uvs_words = 4;
      fields[i].depth_active = (i >= 2);
      fields[i].depth_write = (i == 3);
      fields[i].depth_compare = fields[i].depth_active ? VK_COMPARE_OP_LESS : 0;
      CHECK(agx_ppp_hal300_graphics_core_pack(AGX_CHIP_G17S, &fields[i],
                                              &cores[i]));
   }

   /* Verify all 9 HAL300 records fit inside HK_PPP_RECORD_MAX_BYTES and
    * verify per-record upload caching across material switches. */
   for (unsigned r = 0; r < AGX_PPP_HAL300_GRAPHICS_RECORDS; ++r) {
      CHECK(cores[0].lengths[r] > 0 &&
            cores[0].lengths[r] <= HK_PPP_RECORD_MAX_BYTES);
      uint64_t gpu = 0;
      CHECK(!hk_ppp_record_cache_lookup(
         &f->cmd, cores[0].bytes + cores[0].offsets[r], cores[0].lengths[r],
         &gpu));
      const uint64_t expected_va = UINT64_C(0x40000000) + r * 64u;
      hk_ppp_record_cache_insert(&f->cmd, cores[0].bytes + cores[0].offsets[r],
                                 cores[0].lengths[r], expected_va);
      CHECK(f->cmd.used_ppp_record_cache);
      CHECK(hk_ppp_record_cache_lookup(
         &f->cmd, cores[0].bytes + cores[0].offsets[r], cores[0].lengths[r],
         &gpu));
      CHECK(gpu == expected_va);
   }

   /* HAL200 standalone CULL (8B) and FS (28B) records also fit and hit. */
   struct agx_ppp_hal200_graphics_fields cull_f = {.words = {0x12345678u}};
   struct agx_ppp_hal200_graphics_core cull_rec;
   CHECK(agx_ppp_hal200_graphics_core_pack(AGX_CHIP_G17P,
                                           AGX_PPP_HAL200_GRAPHICS_CULL,
                                           &cull_f, &cull_rec));
   CHECK(cull_rec.length == AGX_PPP_HAL200_CULL_LENGTH);
   uint64_t cull_va = 0;
   CHECK(!hk_ppp_record_cache_lookup(&f->cmd, cull_rec.bytes, cull_rec.length,
                                     &cull_va));
   hk_ppp_record_cache_insert(&f->cmd, cull_rec.bytes, cull_rec.length,
                              UINT64_C(0x50000040));
   CHECK(hk_ppp_record_cache_lookup(&f->cmd, cull_rec.bytes, cull_rec.length,
                                    &cull_va));
   CHECK(cull_va == UINT64_C(0x50000040));

   /* Single-byte mutation must miss. */
   cull_rec.bytes[cull_rec.length - 1] ^= 0x01;
   CHECK(!hk_ppp_record_cache_lookup(&f->cmd, cull_rec.bytes, cull_rec.length,
                                     &cull_va));

   /* 4-entry M5 pack memo keeps 4 alternating materials hot with 0 misses. */
   for (unsigned i = 0; i < 4; ++i) {
      CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[i]) == NULL);
      hk_m5_ppp_pack_memo_insert(&f->cmd, &fields[i], &cores[i]);
   }
   for (unsigned pass = 0; pass < 3; ++pass) {
      for (unsigned i = 0; i < 4; ++i) {
         const struct agx_ppp_hal300_graphics_core *hit =
            hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[i]);
         CHECK(hit != NULL);
         CHECK(memcmp(hit, &cores[i], sizeof(cores[i])) == 0);
      }
   }

   /* 5th distinct material evicts slot 0 while keeping slots 1..3 warm. */
   hk_m5_ppp_pack_memo_insert(&f->cmd, &fields[4], &cores[4]);
   CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[0]) == NULL);
   for (unsigned i = 1; i <= 4; ++i)
      CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[i]) != NULL);

   /* Command-buffer reset clears BO-backed PPP record cache while keeping the
    * pure-function M5 pack memo warm across resets. */
   list_delinit(&f->cs.node);
   list_inithead(&f->cmd.alias_link);
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   hk_reset_cmd_buffer_quiesced(&f->cmd, 0, true);
   CHECK(!f->cmd.used_ppp_record_cache);
   CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[0]) == NULL);
   for (unsigned i = 1; i <= 4; ++i) {
      const struct agx_ppp_hal300_graphics_core *hit =
         hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[i]);
      CHECK(hit != NULL && memcmp(hit, &cores[i], sizeof(cores[i])) == 0);
   }

   /* Manual validity-mask clear drops all pack-memo entries. */
   f->cmd.m5_ppp_pack_memo_valid = 0;
   for (unsigned i = 0; i < 5; ++i)
      CHECK(hk_m5_ppp_pack_memo_lookup(&f->cmd, &fields[i]) == NULL);

   fixture_fini(f);
   free(f);
   return 0;
}

static int
test_draw_params_draw_id_and_group_count_caches(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, chips[c], true);

      /* Alternating draw_params across meshes: (0,0), (1024,0), (2048,3). */
      hk_cmd_upload_draw_params(&f->cmd, 0, 0);
      const uint64_t va_0_0 = f->cmd.state.gfx.draw_params;
      CHECK(va_0_0 != 0);
      CHECK(f->cmd.used_draw_params_cache);
      const uint32_t off_after_1 = f->cmd.uploader.main.offset;

      hk_cmd_upload_draw_params(&f->cmd, 1024, 0);
      const uint64_t va_1024_0 = f->cmd.state.gfx.draw_params;
      CHECK(va_1024_0 != 0 && va_1024_0 != va_0_0);

      hk_cmd_upload_draw_params(&f->cmd, 2048, 3);
      const uint64_t va_2048_3 = f->cmd.state.gfx.draw_params;
      CHECK(va_2048_3 != 0 && va_2048_3 != va_0_0 && va_2048_3 != va_1024_0);
      const uint32_t off_after_3 = f->cmd.uploader.main.offset;
      CHECK(off_after_3 > off_after_1);

      /* Re-visiting all three in alternating order must allocate 0 bytes and
       * return the exact cached GPU VAs. */
      hk_cmd_upload_draw_params(&f->cmd, 0, 0);
      CHECK(f->cmd.state.gfx.draw_params == va_0_0);
      hk_cmd_upload_draw_params(&f->cmd, 1024, 0);
      CHECK(f->cmd.state.gfx.draw_params == va_1024_0);
      hk_cmd_upload_draw_params(&f->cmd, 2048, 3);
      CHECK(f->cmd.state.gfx.draw_params == va_2048_3);
      hk_cmd_upload_draw_params(&f->cmd, 0, 0);
      CHECK(f->cmd.state.gfx.draw_params == va_0_0);
      CHECK(f->cmd.uploader.main.offset == off_after_3);

      /* Verify actual uploaded bytes for (2048, 3). */
      uint32_t uploaded_vals[2] = {0};
      memcpy(uploaded_vals,
             f->main_pool + (va_2048_3 - f->cmd.uploader.main.base),
             sizeof(uploaded_vals));
      CHECK(uploaded_vals[0] == 2048 && uploaded_vals[1] == 3);

      /* Sequential draw_id 0..15 uploaded once, reused cleanly on pass 2. */
      uint64_t id_vas[16];
      for (uint32_t i = 0; i < 16; ++i) {
         hk_cmd_upload_draw_id(&f->cmd, i);
         id_vas[i] = f->cmd.state.gfx.draw_id_ptr;
         CHECK(id_vas[i] != 0);
      }
      CHECK(f->cmd.used_draw_id_cache);
      const uint32_t off_after_ids = f->cmd.uploader.main.offset;
      for (uint32_t i = 0; i < 16; ++i) {
         hk_cmd_upload_draw_id(&f->cmd, i);
         CHECK(f->cmd.state.gfx.draw_id_ptr == id_vas[i]);
      }
      CHECK(f->cmd.uploader.main.offset == off_after_ids);

      /* Compute group_count cache (used by CmdDispatchBase & tiled path). */
      const VkDispatchIndirectCommand gc1 = {64, 32, 1};
      const VkDispatchIndirectCommand gc2 = {16, 16, 1};
      const uint64_t gc1_va = hk_cmd_upload_group_count(&f->cmd, gc1);
      const uint64_t gc2_va = hk_cmd_upload_group_count(&f->cmd, gc2);
      CHECK(gc1_va != 0 && gc2_va != 0 && gc1_va != gc2_va);
      const uint32_t off_after_gc = f->cmd.uploader.main.offset;
      CHECK(hk_cmd_upload_group_count(&f->cmd, gc1) == gc1_va);
      CHECK(hk_cmd_upload_group_count(&f->cmd, gc2) == gc2_va);
      CHECK(f->cmd.uploader.main.offset == off_after_gc);

      fixture_fini(f);
      free(f);
   }

   return 0;
}

static int
test_push_constants_and_cache_reset_invalidation(void)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G17S, true);

   struct hk_descriptor_state *gfx = &f->cmd.state.gfx.descriptors;
   struct hk_descriptor_state *cs = &f->cmd.state.cs.descriptors;
   const uint32_t c16[4] = {1, 2, 3, 4};
   const uint32_t c16_diff[4] = {1, 2, 3, 5};
   const uint32_t c4 = 0xdeadbeefu;

   /* Initial graphics+compute push dirties both and advances generation. */
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(c16), c16);
   CHECK(hk_root_dirty(gfx) && hk_root_dirty(cs));
   const uint64_t g_gen1 = gfx->generation;
   const uint64_t c_gen1 = cs->generation;
   hk_root_mark_clean(gfx);
   hk_root_mark_clean(cs);

   /* Identical re-push leaves both roots clean and generations unchanged. */
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(c16), c16);
   CHECK(!hk_root_dirty(gfx) && !hk_root_dirty(cs));
   CHECK(gfx->generation == g_gen1 && cs->generation == c_gen1);

   /* Changed 16B push dirties only targeted stage; unchanged 4B push is no-op. */
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(c16_diff), c16_diff);
   CHECK(hk_root_dirty(gfx) && gfx->generation == g_gen1 + 1);
   CHECK(!hk_root_dirty(cs) && cs->generation == c_gen1);
   hk_root_mark_clean(gfx);

   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_COMPUTE_BIT, 16, sizeof(c4), &c4);
   CHECK(hk_root_dirty(cs) && cs->generation == c_gen1 + 1);
   hk_root_mark_clean(cs);
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(&f->cmd), VK_NULL_HANDLE,
                       VK_SHADER_STAGE_COMPUTE_BIT, 16, sizeof(c4), &c4);
   CHECK(!hk_root_dirty(cs) && cs->generation == c_gen1 + 1);

   /* Secondary-CB invalidation (hk_cmd_invalidate_graphics_state) must reset
    * host draw_params / draw_id L0 state and VDM emitted state while keeping
    * immutable command-pool upload caches usable until command-buffer reset. */
   hk_cmd_upload_draw_params(&f->cmd, 42, 7);
   const uint64_t dp_va = f->cmd.state.gfx.draw_params;
   hk_cmd_upload_draw_id(&f->cmd, 3);
   const uint64_t id_va = f->cmd.state.gfx.draw_id_ptr;
   uint8_t vdm[AGX_VDM_STATE_UPDATE_LENGTH];
   memset(vdm, 0x33, sizeof(vdm));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm, sizeof(vdm)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm, sizeof(vdm)));

   hk_cmd_invalidate_graphics_state(&f->cmd);
   CHECK(!f->cs.agx3_vdm_vs_emitted_valid);
   CHECK(!f->cmd.state.gfx.g17p_draw_params_host_valid);
   CHECK(!f->cmd.state.gfx.g17p_draw_id_host_valid);
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&f->cs, vdm, sizeof(vdm)));

   /* After secondary-CB invalidation (host_valid == false), the first upload
    * publishes fresh host memory; subsequent alternating draws hit the
    * 16-entry per-recording cache again with 0 new pool bytes. */
   const uint32_t off_before = f->cmd.uploader.main.offset;
   hk_cmd_upload_draw_params(&f->cmd, 42, 7);
   hk_cmd_upload_draw_id(&f->cmd, 3);
   const uint64_t dp_va2 = f->cmd.state.gfx.draw_params;
   const uint64_t id_va2 = f->cmd.state.gfx.draw_id_ptr;
   CHECK(dp_va2 != dp_va && id_va2 != id_va);
   CHECK(f->cmd.uploader.main.offset > off_before);

   hk_cmd_upload_draw_params(&f->cmd, 99, 1);
   const uint32_t off_after_alt = f->cmd.uploader.main.offset;
   hk_cmd_upload_draw_params(&f->cmd, 42, 7);
   CHECK(f->cmd.state.gfx.draw_params == dp_va2);
   CHECK(f->cmd.uploader.main.offset == off_after_alt);

   fixture_fini(f);
   free(f);
   return 0;
}

static int
test_push_descriptor_noop_elision(bool cpu_cached)
{
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G17S, cpu_cached);

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      },
   };
   const VkDescriptorSetLayoutCreateInfo dsl_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout dsl_handle = VK_NULL_HANDLE;
   CHECK(hk_CreateDescriptorSetLayout(hk_device_to_handle(&f->dev), &dsl_info,
                                      NULL, &dsl_handle) == VK_SUCCESS);

   struct vk_pipeline_layout pl = {0};
   vk_object_base_init(&f->dev.vk, &pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   pl.set_count = 1;
   pl.set_layouts[0] = vk_descriptor_set_layout_from_handle(dsl_handle);

   struct hk_buffer buf_a = {0};
   buf_a.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf_a.vk.size = 4096;
   buf_a.vk.device_address = UINT64_C(0x60000000);

   struct hk_buffer buf_b = {0};
   buf_b.vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf_b.vk.size = 4096;
   buf_b.vk.device_address = UINT64_C(0x60010000);

   VkDescriptorBufferInfo bi_a = {
      .buffer = hk_buffer_to_handle(&buf_a),
      .offset = 0,
      .range = 256,
   };
   VkDescriptorBufferInfo bi_b = {
      .buffer = hk_buffer_to_handle(&buf_b),
      .offset = 0,
      .range = 256,
   };
   VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &bi_a,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &bi_b,
      },
   };
   const VkPushDescriptorSetInfoKHR push_info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      .layout = vk_pipeline_layout_to_handle(&pl),
      .set = 0,
      .descriptorWriteCount = 2,
      .pDescriptorWrites = writes,
   };

   struct hk_descriptor_state *desc = &f->cmd.state.gfx.descriptors;

   /* 1. Initial push dirties set 0 and flushes to pool. */
   hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
   CHECK((desc->push_dirty & BITFIELD_BIT(0)) != 0);
   CHECK((desc->push_active & BITFIELD_BIT(0)) != 0);
   hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
   CHECK(desc->push_dirty == 0);
   const uint64_t addr1 = desc->root.sets[0];
   const uint64_t gen1 = desc->generation;
   const uint32_t pool_off1 = f->cmd.uploader.main.offset;
   CHECK(addr1 != 0);
   if (!cpu_cached) {
      /* Write-combined pools never cache last_gpu_addr / last_cpu_ptr. */
      CHECK(desc->push[0]->last_gpu_addr == 0);
      CHECK(desc->push[0]->last_cpu_ptr == NULL);
      CHECK(desc->push[0]->last_size == 0);
      CHECK(desc->push[0]->data_dirty);
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
      CHECK((desc->push_dirty & BITFIELD_BIT(0)) != 0);
      hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
      CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != addr1);
      vk_descriptor_set_layout_unref(&f->dev.vk, pl.set_layouts[0]);
      fixture_fini(f);
      free(f);
      return 0;
   }
   CHECK(!desc->push[0]->data_dirty);
   CHECK(desc->push[0]->last_cpu_ptr != NULL);

   /* 2. Identical re-push on WB pools is a complete no-op:
    *    push_dirty stays 0, data_dirty stays false, 0 pool bytes allocated. */
   hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
   CHECK(desc->push_dirty == 0);
   CHECK(!desc->push[0]->data_dirty);
   CHECK(desc->root.sets[0] == addr1);
   CHECK(desc->generation == gen1);
   CHECK(f->cmd.uploader.main.offset == pool_off1);

   /* 3. Changing binding 0 buffer marks dirty and uploads a fresh buffer. */
   writes[0].pBufferInfo = &bi_b;
   hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
   CHECK((desc->push_dirty & BITFIELD_BIT(0)) != 0);
   CHECK(desc->push[0]->data_dirty);
   hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
   CHECK(desc->push_dirty == 0);
   const uint64_t addr2 = desc->root.sets[0];
   CHECK(addr2 != 0 && addr2 != addr1);
   CHECK(desc->generation == gen1 + 1);
   CHECK(!desc->push[0]->data_dirty);

   /* 4. A -> B -> A round-trip before flush on WB pool reuses addr2. */
   if (cpu_cached) {
      const uint32_t pool_off2 = f->cmd.uploader.main.offset;
      writes[0].pBufferInfo = &bi_a;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
      CHECK(desc->push[0]->data_dirty);
      writes[0].pBufferInfo = &bi_b;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
      CHECK(desc->root.sets[0] == addr2);
      CHECK(f->cmd.uploader.main.offset == pool_off2);
   }

   /* 4b. Push descriptor template no-op elision and change detection. */
   {
      struct {
         struct vk_descriptor_update_template base;
         struct vk_descriptor_template_entry entries[1];
      } tpl_storage = {0};
      struct vk_descriptor_update_template *tpl = &tpl_storage.base;
      vk_object_base_init(&f->dev.vk, &tpl->base,
                          VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
      tpl->bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
      tpl->entry_count = 1;
      tpl->entries[0] = (struct vk_descriptor_template_entry){
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .binding = 0,
         .array_element = 0,
         .array_count = 1,
         .offset = 0,
         .stride = sizeof(VkDescriptorBufferInfo),
      };
      const VkPushDescriptorSetWithTemplateInfoKHR tpl_info = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO_KHR,
         .descriptorUpdateTemplate =
            vk_descriptor_update_template_to_handle(tpl),
         .layout = vk_pipeline_layout_to_handle(&pl),
         .set = 0,
         .pData = &bi_b,
      };
      const uint32_t pool_before_tpl = f->cmd.uploader.main.offset;
      /* Identical template push keeps push_dirty == 0 and data_dirty == false. */
      hk_CmdPushDescriptorSetWithTemplate2KHR(hk_cmd_buffer_to_handle(&f->cmd),
                                              &tpl_info);
      CHECK(desc->push_dirty == 0);
      CHECK(!desc->push[0]->data_dirty);
      CHECK(f->cmd.uploader.main.offset == pool_before_tpl);

      /* Changing template payload dirties and uploads on flush. */
      VkPushDescriptorSetWithTemplateInfoKHR tpl_info_a = tpl_info;
      tpl_info_a.pData = &bi_a;
      hk_CmdPushDescriptorSetWithTemplate2KHR(hk_cmd_buffer_to_handle(&f->cmd),
                                              &tpl_info_a);
      CHECK((desc->push_dirty & BITFIELD_BIT(0)) != 0);
      CHECK(desc->push[0]->data_dirty);
      hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
      CHECK(desc->push_dirty == 0);
      CHECK(!desc->push[0]->data_dirty);
      CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != addr2);

      /* Restore bi_b before step 5. */
      hk_CmdPushDescriptorSetWithTemplate2KHR(hk_cmd_buffer_to_handle(&f->cmd),
                                              &tpl_info);
      hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
      CHECK(desc->push_dirty == 0);
   }

   /* 5. Meta/normal-bind reset invalidates cached upload and forces fresh
    *    upload even when identical descriptors are pushed again. */
   hk_push_descriptor_set_reset_upload(desc->push[0]);
   CHECK(desc->push[0]->data_dirty);
   CHECK(desc->push[0]->last_gpu_addr == 0);
   hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(&f->cmd), &push_info);
   CHECK((desc->push_dirty & BITFIELD_BIT(0)) != 0);
   hk_cmd_buffer_flush_push_descriptors(&f->cmd, desc);
   CHECK(desc->root.sets[0] != 0 && desc->root.sets[0] != addr2);

   vk_descriptor_set_layout_unref(&f->dev.vk, pl.set_layouts[0]);
   fixture_fini(f);
   free(f);
   return 0;
}

static int
test_agx2_vs_usc_template_matches_upload(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   const uint8_t fake_linked_usc[32] = {
      0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
      0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01,
      0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80,
      0x90, 0xa0, 0xb0, 0xc0, 0xd0, 0xe0, 0xf0, 0x02,
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, chips[ci], false);
      f->cmd.state.gfx.root = UINT64_C(0x123456780);

      struct hk_shader vs = {0};
      vs.info.stage = MESA_SHADER_VERTEX;
      vs.info.set_count = 2;
      BITSET_SET(vs.info.vs.attrib_components_read, 7);

      struct hk_linked_shader linked = {0};
      memcpy(linked.usc.data, fake_linked_usc, sizeof(fake_linked_usc));
      linked.usc.size = sizeof(fake_linked_usc);

      for (unsigned sw_idx = 0; sw_idx < 2; ++sw_idx) {
         linked.sw_indexing = sw_idx != 0;
         for (unsigned mask = 0; mask < 4; ++mask) {
            const bool uses_base = (mask & 1u) != 0;
            const bool uses_id = (mask & 2u) != 0;

            uint8_t stack_buf[512];
            struct hk_agx2_vs_usc_template tmpl = {0};
            CHECK(hk_agx2_build_vs_usc_template(&f->cmd, &vs, &linked,
                                                uses_base, uses_id, stack_buf,
                                                sizeof(stack_buf), &tmpl));
            CHECK(tmpl.buf == stack_buf);
            CHECK(tmpl.size > sizeof(fake_linked_usc));
            CHECK(tmpl.vbo_count == 2);

            for (uint32_t step = 0; step < 3; ++step) {
               const uint64_t dp =
                  uses_base ? UINT64_C(0x300000000) + step * 20u : 0;
               const uint64_t di =
                  uses_id ? UINT64_C(0x400000000) + step * 4u : 0;

               if (uses_base) {
                  struct agx_usc_builder pb = agx_usc_builder(
                     tmpl.buf + tmpl.draw_params_off,
                     tmpl.size - tmpl.draw_params_off);
                  agx_usc_uniform(&pb, AGX_ABI_VUNI_FIRST_VERTEX(tmpl.vbo_count),
                                  4, dp);
               }
               if (uses_id) {
                  struct agx_usc_builder pb = agx_usc_builder(
                     tmpl.buf + tmpl.draw_id_off,
                     tmpl.size - tmpl.draw_id_off);
                  agx_usc_uniform(&pb, AGX_ABI_VUNI_DRAW_ID(tmpl.vbo_count), 1,
                                  di);
               }

               f->cmd.uploader.usc.offset = 0;
               memset(f->usc_pool, 0xa5, 256);
               f->cmd.state.gfx.draw_params = dp;
               f->cmd.state.gfx.draw_id_ptr = di;
               const uint64_t ref_prog =
                  hk_upload_usc_words(&f->cmd, &vs, &linked);
               CHECK(ref_prog == f->cmd.uploader.usc.base);
               CHECK(memcmp(tmpl.buf, f->usc_pool, tmpl.size) == 0);
            }
         }
      }

      fixture_fini(f);
      free(f);
   }

   return 0;
}

/* Attachmentless vertex-only / rasterizer-discard passes leave
 * render.tilebuffer.nr_samples == 0. Every HAL300 chip (M5 and G18G) must
 * publish the inert fragment program using the single-sample empty imageblock
 * form without mutating the render state's deferred sample count. */
static int
test_hal300_attachmentless_fragment_upload(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G18G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct test_fixture *f = calloc(1, sizeof(*f));
      CHECK(f != NULL);
      fixture_init(f, chips[c], true);

      uint8_t ioto_pool[0x4000];
      memset(ioto_pool, 0, sizeof(ioto_pool));
      f->dev.dev.params.num_clusters_total = 1;
      f->dev.dev.shader_base = UINT64_C(0x1000000000);
      struct agx_va ioto_va = {
         .addr = f->dev.dev.shader_base + 0x10000,
         .size_B = sizeof(ioto_pool),
      };
      struct agx_bo ioto_bo = {
         .dev = &f->dev.dev,
         .va = &ioto_va,
         .size = sizeof(ioto_pool),
         ._map = ioto_pool,
         .refcnt = 1,
      };
      f->cmd.ioto.bo = &ioto_bo;
      f->cmd.ioto.map = ioto_pool;
      f->cmd.ioto.base = ioto_va.addr;
      f->cmd.ioto.capacity = sizeof(ioto_pool);
      f->cmd.ioto.cursor = 0;
      f->cmd.state.gfx.root = UINT64_C(0x10000000);
      f->cmd.state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
         .sample_size_B = 0,
         .nr_samples = 0,
         .tile_size = 32 * 32,
      };
      f->cmd.state.gfx.render.g17p_rt0_layout_supported = true;

      struct agx_va shader_va = {
         .addr = f->dev.dev.shader_base + 0x40000,
         .size_B = 0x1000,
      };
      struct agx_bo shader_bo = {
         .dev = &f->dev.dev,
         .va = &shader_va,
         .size = 0x1000,
         .refcnt = 1,
      };
      struct hk_shader fs = {
         .info.stage = MESA_SHADER_FRAGMENT,
         .b.info.stage = MESA_SHADER_FRAGMENT,
      };
      struct hk_linked_shader linked = {
         .b.bo = &shader_bo,
         .b.size = 64,
         .b.nr_gprs = 2,
         .b.g17p_compiler_d_valid = true,
         .b.g17p_compiler_d = 2,
      };

      const uint64_t published = hk_upload_usc_words(&f->cmd, &fs, &linked);
      CHECK(published != 0);
      CHECK((published & 0x3f) == 0);
      CHECK(published < (UINT64_C(1) << 48));
      CHECK(f->cmd.vk.record_result == VK_SUCCESS);
      CHECK(f->cmd.state.gfx.render.tilebuffer.nr_samples == 0);

      hk_g17p_linked_graphics_cache_finish(&f->dev, &linked);
      fixture_fini(f);
      free(f);
   }

   return 0;
}

/* Native HAL200 incremental stencil-ref patching must reproduce the exact
 * bind-group bytes of a full pack, and blend-constant-only root dirtiness
 * must publish a narrow 16-byte upload via hk_agx3_try_blend_const_only_fs_program()
 * while rejecting mixed dirty masks. */
static int
test_g17p_primary_face_and_blend_const_dirty(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15G,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct agx_hal200_draw_state ds = {
         .fragment_program = UINT64_C(0x1000004000),
         .vertex_output_size = 4,
         .viewport_count = 1,
         .viewports = {{.min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64,
                        .min_z_raw = 0, .max_z_raw = 0x3f800000u}},
         .scissor_enable = true,
         .stencil_test = true,
         .stencil_front = {.enabled = true, .compare = 7, .pass = 2,
                           .compare_mask = 0xff, .write_mask = 0xff,
                           .reference = 0x12},
         .stencil_back = {.enabled = true, .compare = 2, .pass = 1,
                          .compare_mask = 0xaa, .write_mask = 0x55,
                          .reference = 0x34},
         .object_type = AGX_OBJECT_TYPE_TRIANGLE,
         .polygon_mode = AGX_POLYGON_MODE_FILL,
         .cull_mode = VK_CULL_MODE_BACK_BIT,
         .front_face_ccw = true,
      };
      struct agx_hal200_draw_state_packed packed0 = {0}, packed1 = {0};
      CHECK(agx_hal200_draw_state_pack_viewports(chips[c], &ds, &packed0));
      CHECK(agx_hal200_draw_state_pack_bind_group(chips[c], &ds, &packed0));

      ds.stencil_front.reference = 0x9a;
      ds.stencil_back.reference = 0xbc;
      CHECK(agx_hal200_draw_state_pack_viewports(chips[c], &ds, &packed1));
      CHECK(agx_hal200_draw_state_pack_bind_group(chips[c], &ds, &packed1));

      /* Patch PRIMARY_FACE in place from packed0.primary_face and verify
       * bit-for-bit equality with full repack packed1.bind_group. */
      struct agx_ppp_hal200_graphics_fields pf;
      memcpy(pf.words, packed0.primary_face, sizeof(pf.words));
      pf.words[1] = (pf.words[1] & ~0xffu) | 0x9au;
      pf.words[3] = (pf.words[3] & ~0xffu) | 0xbcu;
      struct agx_ppp_hal200_graphics_core rec;
      CHECK(agx_ppp_hal200_graphics_core_pack(
         chips[c], AGX_PPP_HAL200_GRAPHICS_PRIMARY_FACE, &pf, &rec));

      uint8_t patched[sizeof(packed0.bind_group)];
      memcpy(patched, packed0.bind_group, sizeof(patched));
      memcpy(patched + AGX_HAL200_PRIMARY_FACE_OFFSET, rec.bytes, rec.length);
      CHECK(memcmp(patched, packed1.bind_group, sizeof(patched)) == 0);
   }

   /* Verify blend-constant dirty mask state machine + narrow 16B FS upload. */
   struct test_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G17P, true);

   struct hk_descriptor_state *desc = &f->cmd.state.gfx.descriptors;
   hk_root_mark_clean(desc);
   CHECK(!hk_root_dirty(desc));
   CHECK(!hk_root_blend_const_only_dirty(desc));
   CHECK(hk_root_reads_ignore_dirty(0, 0, 0, desc));

   hk_root_mark_blend_const_dirty(desc);
   CHECK(hk_root_dirty(desc));
   CHECK(hk_root_blend_const_only_dirty(desc));
   CHECK(!hk_root_bypass_dirty(desc));
   CHECK(!hk_root_reads_ignore_dirty(0, 0, 0, desc));
   CHECK(!desc->root_change.blend_const_launched);

   desc->root_change.blend_const_launched = true;
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(!desc->root_change.blend_const_launched);
   CHECK(!hk_root_blend_const_only_dirty(desc));
   CHECK(!hk_root_bypass_dirty(desc));

   hk_root_mark_clean(desc);
   CHECK(!hk_root_dirty(desc));

   /* Exercise hk_agx3_try_blend_const_only_fs_program() end-to-end on G17P. */
   uint8_t ioto_pool[0x4000];
   memset(ioto_pool, 0, sizeof(ioto_pool));
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.dev.shader_base = UINT64_C(0x1000000000);
   struct agx_va ioto_va = {
      .addr = f->dev.dev.shader_base + 0x10000,
      .size_B = sizeof(ioto_pool),
   };
   struct agx_bo ioto_bo = {
      .dev = &f->dev.dev,
      .va = &ioto_va,
      .size = sizeof(ioto_pool),
      ._map = ioto_pool,
      .refcnt = 1,
   };
   f->cmd.ioto.bo = &ioto_bo;
   f->cmd.ioto.map = ioto_pool;
   f->cmd.ioto.base = ioto_va.addr;
   f->cmd.ioto.capacity = sizeof(ioto_pool);
   f->cmd.ioto.cursor = 0;
   f->cmd.state.gfx.root = UINT64_C(0x10000000);
   f->cmd.state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
      .sample_size_B = 8,
      .nr_samples = 1,
      .tile_size = 32 * 32,
   };
   f->cmd.state.gfx.render.g17p_rt0_layout_supported = true;
   f->cmd.vk.dynamic_graphics_state.cb.attachment_count = 1;
   f->cmd.vk.dynamic_graphics_state.cb.attachments[0].src_color_blend_factor =
      VK_BLEND_FACTOR_CONSTANT_COLOR;

   struct agx_va shader_va = {
      .addr = f->dev.dev.shader_base + 0x40000,
      .size_B = 0x1000,
   };
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 0x1000,
      .refcnt = 1,
   };
   struct hk_api_shader *vs_obj =
      calloc(1, sizeof(*vs_obj) + sizeof(struct hk_shader));
   CHECK(vs_obj != NULL);
   struct hk_shader *vs = &vs_obj->variants[HK_VS_VARIANT_HW];
   vs->info.stage = MESA_SHADER_VERTEX;
   vs->b.info.stage = MESA_SHADER_VERTEX;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_obj;

   struct hk_shader fs = {
      .info.stage = MESA_SHADER_FRAGMENT,
      .b.info.stage = MESA_SHADER_FRAGMENT,
   };
   struct hk_linked_shader linked = {
      .b.bo = &shader_bo,
      .b.size = 64,
      .b.nr_gprs = 2,
      .b.g17p_compiler_d_valid = true,
      .b.g17p_compiler_d = 2,
   };

   const uint64_t initial_prog = hk_upload_usc_words(&f->cmd, &fs, &linked);
   CHECK(initial_prog != 0);
   CHECK((initial_prog & 0x3f) == 0);

   /* Clean root must refuse bypass. */
   CHECK(hk_agx3_try_blend_const_only_fs_program(&f->cmd, &fs, &linked, vs) ==
         0);

   /* Blend-const-only dirty uploads exactly 16 bytes and publishes a new
    * fragment Ioto program without touching gfx->root. */
   const uint32_t main_off_before = f->cmd.uploader.main.offset;
   const float c_new[4] = {0.25f, 0.5f, 0.75f, 1.0f};
   memcpy(desc->root.draw.blend_constant, c_new, sizeof(c_new));
   hk_root_mark_blend_const_dirty(desc);
   const uint64_t bypass_prog =
      hk_agx3_try_blend_const_only_fs_program(&f->cmd, &fs, &linked, vs);
   CHECK(bypass_prog != 0);
   CHECK(bypass_prog != initial_prog);
   CHECK((bypass_prog & 0x3f) == 0);
   CHECK(f->cmd.uploader.main.offset == main_off_before + 16);
   CHECK(memcmp(f->main_pool + main_off_before, c_new, sizeof(c_new)) == 0);

   /* Mixed BLEND_CONST | PUSH dirty mask must refuse narrow bypass. */
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(hk_agx3_try_blend_const_only_fs_program(&f->cmd, &fs, &linked, vs) ==
         0);

   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked);
   free(vs_obj);
   fixture_fini(f);
   free(f);
   return 0;
}

int
main(void)
{
   if (test_vdm_vertex_state_dedup_and_invalidation() != 0)
      return 1;
   if (test_ppp_record_upload_cache_and_m5_pack_memo() != 0)
      return 1;
   if (test_draw_params_draw_id_and_group_count_caches() != 0)
      return 1;
   if (test_push_constants_and_cache_reset_invalidation() != 0)
      return 1;
   if (test_push_descriptor_noop_elision(true) != 0)
      return 1;
   if (test_push_descriptor_noop_elision(false) != 0)
      return 1;
   if (test_agx2_vs_usc_template_matches_upload() != 0)
      return 1;
   if (test_hal300_attachmentless_fragment_upload() != 0)
      return 1;
   if (test_g17p_primary_face_and_blend_const_dirty() != 0)
      return 1;

   printf("hk draw/ppp dedup: PASS (%u checks)\n", checks);
   return 0;
}
