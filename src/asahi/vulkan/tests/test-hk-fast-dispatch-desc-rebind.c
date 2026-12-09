/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast descriptor-set and descriptor-buffer rebinds
 * in hk_agx3_try_fast_direct_dispatch() and hk_g17p_build_compute_program():
 *   1. Slice-bypass compute shader (sets + push + set-DMA + indexed sampler
 *      heap): descriptor-buffer offset rebinds, push-only updates after a
 *      rebind, simultaneous rebind + push + grid change, NULL set zero-page
 *      patching, and misaligned-set decline — verified byte-for-byte against
 *      agx3_g17p_compute_program_generate().
 *   2. General-root compute shader (uses_root_uniform + set-DMA): descriptor
 *      and dynamic-offset rebinds upload compact compute root and patch both
 *      root and set relocations inline.
 *   3. Barriered dispatches reuse cmd->g17p_cs_cache across descriptor rebinds
 *      (promoting shared loaders to independent on first rebind).
 *   4. Safe declines (AGX3_UNIFORM_DMA_BUFFER, direct storage/txf texture ABI,
 *      push_dirty != 0), atomic rollback on Ioto arena exhaustion, and zero-
 *      range zero-upload no-op rebinds.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/lib/agx3_compute_program_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_pipeline_layout.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct vk_pipeline_layout pl;
   struct hk_descriptor_set_layout set_layouts[2];
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va sampler_va;
   struct agx_bo sampler_bo;
   struct hk_cmd_bo root_cmd_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *cdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *cs_api;
   struct hk_linked_shader linked;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->cdm_buf = calloc(1, 32 * 1024);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->cdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = shader_base;
   f->dev.dev.params.num_clusters_total = 1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   f->sampler_va = (struct agx_va){.addr = UINT64_C(0x70000000), .size_B = 4096};
   f->sampler_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->sampler_va, .size = 4096, .refcnt = 1};
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = &f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   f->pl.set_count = 2;
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&f->dev.vk, &f->set_layouts[i].vk.base,
                          VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
      f->set_layouts[i].max_buffer_size = 4096;
      f->pl.set_layouts[i] = &f->set_layouts[i].vk;
      f->pl.dynamic_descriptor_offset[i] = i * 2;
   }

   f->arena_va =
      (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va =
      (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};
   f->root_va = (struct agx_va){.addr = UINT64_C(0x60000000), .size_B = root_cap};
   f->root_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->root_va, .size = root_cap, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 64;

   f->root_cmd_bo = (struct hk_cmd_bo){
      .bo = &f->root_bo,
      .map = f->root_map,
      .addr = f->root_va.addr,
      .size = root_cap,
   };
   list_addtail(&f->root_cmd_bo.link, &f->cmd.uploader.root.bos);
   f->cmd.uploader.root.current_bo = &f->root_cmd_bo;
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 64;
   f->cmd.uploader.root.cpu_cached = true;

   f->cs.type = HK_CS_CDM;
   f->cs.cmd = &f->cmd;
   f->cs.chunk.cpu = f->cdm_buf;
   f->cs.chunk.gpu = UINT64_C(0x58000000);
   f->cs.start = f->cdm_buf;
   f->cs.current = f->cdm_buf;
   f->cs.end = f->cdm_buf + 32 * 1024;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.used_cs = true;

   f->linked.b.bo = &f->shader_bo;
   f->linked.b.entry_offset = 0x80;
   f->linked.b.size = 256;
   f->linked.b.nr_gprs = 16;

   f->cs_api = calloc(1, sizeof(*f->cs_api) + sizeof(f->cs_api->variants[0]));
   CHECK(f->cs_api != NULL);
   f->cs_api->vk.stage = MESA_SHADER_COMPUTE;
   struct hk_shader *s = &f->cs_api->variants[0];
   s->compiled = true;
   s->only_linked = &f->linked;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 64;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.stats.instrs = 16;
   s->b.info.nr_gprs = 16;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 8;
   s->info.agx3_root_reads = HK_ROOT_PROVEN_CS_NO_GROUP_COUNT;
   f->cmd.state.cs.shader = f->cs_api;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_compute_cache_finish(&f->linked);
   list_del(&f->root_cmd_bo.link);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->cs_api);
   free(f->ioto_map);
   free(f->main_map);
   free(f->root_map);
   free(f->cdm_buf);
}

static void
assert_ioto_matches_fresh(const struct test_fixture *f,
                          const struct agx3_ioto_uniform_range *ranges,
                          size_t range_count, uint64_t program_va,
                          const uint8_t *emitted, uint16_t emitted_len,
                          bool patchable)
{
   struct agx3_cdm_direct_template_sources launch_sources;
   CHECK(agx3_cdm_direct_template_sources_compute(false, false, false,
                                                  &launch_sources));
   const struct hk_shader *s = &f->cs_api->variants[0];
   const struct agx3_g17p_compute_program_desc desc = {
      .program_va = program_va,
      .shader_va = f->linked.b.bo->va->addr + f->linked.b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = f->linked.b.size,
      .scratch_size = 0,
      .nr_gprs = f->linked.b.nr_gprs,
      .compiler_d_valid = true,
      .compiler_d = (uint32_t)s->b.info.agx3_staging_halfs * 2,
      .launch_sources = launch_sources,
      .ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
      .patchable = patchable,
   };
   struct agx3_g17p_compute_program *fresh = calloc(1, sizeof(*fresh));
   CHECK(fresh != NULL);
   CHECK(agx3_g17p_compute_program_generate(AGX_CHIP_G17P, &desc, fresh));
   CHECK(fresh->length == emitted_len);
   CHECK(memcmp(fresh->bytes, emitted, emitted_len) == 0);
   free(fresh);
}

static void
set_desc_buffer_offset(struct test_fixture *f, uint32_t set, uint64_t base,
                       VkDeviceSize offset)
{
   f->cmd.state.descriptor_buffers[0] = base;
   const uint32_t buf_idx = 0;
   const VkSetDescriptorBufferOffsetsInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .layout = vk_pipeline_layout_to_handle(&f->pl),
      .firstSet = set,
      .setCount = 1,
      .pBufferIndices = &buf_idx,
      .pOffsets = &offset,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(&f->cmd), &info);
}

static void
test_slice_bypass_set_and_push_rebinds(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* Slice-bypass shader with 2 descriptor sets, indexed sampler heap, 16 B
    * push DMA span, and 16 B set-0 DMA span. */
   s->info.agx3_uses_root = false;
   s->info.agx3_indexed_sampler_valid = true;
   s->info.agx3_root_uniform = 8;
   s->info.set_count = 2;
   s->root_descriptor_size = hk_root_descriptor_offset(push) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = false;
   s->b.info.agx3_uniform_dma_count = 2;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 32,
      .halfs = 8,
   };
   s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = s->info.agx3_root_uniform + 4, /* set 0 */
      .offset_B = 32,
      .dest = 48,
      .halfs = 8,
   };

   const uint64_t db_base = UINT64_C(0x80000000);
   set_desc_buffer_offset(&f, 0, db_base, 0x100);
   set_desc_buffer_offset(&f, 1, db_base, 0x200);
   const uint32_t pc0[4] = {1, 2, 3, 4};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc0), pc0);

   /* Arming dispatch through full native path. */
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   CHECK(fast->valid);
   CHECK(fast->push_bypass_ready);
   CHECK(fast->sets_slice_bypass);
   CHECK(fast->desc_rebind_ready);
   CHECK(fast->sets_slice_size_B == 24); /* 8 * (1 + 2 sets) */
   CHECK(fast->root0_reloc_count > 0);
   CHECK(fast->ioto_reloc_count > 0);
   CHECK(fast->set_reloc_count > 0);
   const uint64_t arm_push_va = fast->last_push_va;
   CHECK(arm_push_va != 0);

   /* 1a. Descriptor-buffer offset rebind only: zero root upload, 24 B sets
    *     slice upload, zero push upload, exact byte-for-byte Ioto match. */
   set_desc_buffer_offset(&f, 0, db_base, 0x400);
   const uint32_t root_off_before = cmd->uploader.root.offset;
   const uint32_t main_off_before = cmd->uploader.main.offset;
   const uint32_t ioto_before = cmd->ioto.cursor;
   const uint8_t *cs_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   CHECK((uint8_t *)f.cs.current - cs_before == 40);
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_before, 8) == 24);
   CHECK(fast->last_push_va == arm_push_va);
   const uint64_t sets_va1 = fast->last_root_ptr;
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + (sets_va1 - f.main_va.addr),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == sets_va1);
   CHECK(uploaded_sets[1] == db_base + 0x400);
   CHECK(uploaded_sets[2] == db_base + 0x200);
   const uint32_t ioto_off1 =
      (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   CHECK(fast->program_va == f.arena_va.addr + ioto_off1);
   const struct agx3_ioto_uniform_range expect_r1[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = arm_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1, 4, fast->program_va,
                             f.ioto_map + ioto_off1, fast->ioto_length, true);

   /* 1b. Push-only update AFTER descriptor rebind must preserve sets_va1 and
    *     the rebound set-0 DMA address while uploading only 16 B push slice. */
   const uint32_t pc1[4] = {10, 20, 30, 40};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), pc1);
   const uint32_t main_off_1b = cmd->uploader.main.offset;
   const uint32_t ioto_1b = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 4, 1, 1));
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_1b, 4) == 16);
   CHECK(fast->last_root_ptr == sets_va1);
   CHECK(fast->last_push_va != arm_push_va);
   const uint32_t ioto_off_1b =
      (ioto_1b + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1b[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = sets_va1},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x400 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1b, 4, fast->program_va,
                             f.ioto_map + ioto_off_1b, fast->ioto_length, true);

   /* 1c. Simultaneous descriptor rebind + push update + 2D grid change:
    *     single contiguous 40 B upload (24 B sets + 16 B push). */
   set_desc_buffer_offset(&f, 0, db_base, 0x800);
   set_desc_buffer_offset(&f, 1, db_base, 0x900);
   const uint32_t pc2[4] = {100, 200, 300, 400};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), pc2);
   const uint32_t main_off_1c = cmd->uploader.main.offset;
   const uint32_t ioto_1c = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   CHECK(cmd->uploader.root.offset == root_off_before);
   CHECK(cmd->uploader.main.offset - align(main_off_1c, 8) == 40);
   CHECK(fast->last_groups[0] == 6 && fast->last_groups[1] == 3);
   CHECK(fast->last_global[0] == 384 && fast->last_global[1] == 3);
   CHECK(fast->last_push_va == fast->last_root_ptr + 24);
   const uint32_t ioto_off_1c =
      (ioto_1c + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1c[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = db_base + 0x800 + 32},
   };
   assert_ioto_matches_fresh(&f, expect_r1c, 4, fast->program_va,
                             f.ioto_map + ioto_off_1c, fast->ioto_length, true);

   /* 1d. Unbound (NULL) set 0 patches set-DMA to AGX_ZERO_PAGE_ADDRESS. */
   desc->root.sets[0] = 0;
   desc->generation++;
   desc->non_push_generation++;
   const uint32_t ioto_1d = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   const uint32_t ioto_off_1d =
      (ioto_1d + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r1d[4] = {
      {.start_halfs = 8, .size_halfs = 12, .address = fast->last_root_ptr},
      {.start_halfs = 0,
       .size_halfs = 8,
       .address = f.dev.rodata.indexed_heap_pointers},
      {.start_halfs = 32, .size_halfs = 8, .address = fast->last_push_va},
      {.start_halfs = 48, .size_halfs = 8, .address = AGX_ZERO_PAGE_ADDRESS},
   };
   assert_ioto_matches_fresh(&f, expect_r1d, 4, fast->program_va,
                             f.ioto_map + ioto_off_1d, fast->ioto_length, true);

   /* 1e. Misaligned set address declines cleanly with zero mutation. */
   desc->root.sets[0] = UINT64_C(0x80000402);
   desc->generation++;
   desc->non_push_generation++;
   const uint8_t *cs_mis = f.cs.current;
   const uint32_t main_mis = cmd->uploader.main.offset;
   const uint32_t ioto_mis = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 6, 3, 1));
   CHECK(f.cs.current == cs_mis && cmd->uploader.main.offset == main_mis &&
         cmd->ioto.cursor == ioto_mis);

   fixture_fini(&f);
   printf("PASS test_slice_bypass_set_and_push_rebinds\n");
}

static void
test_general_root_dynbuf_and_set_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   /* General-root shader (uses_root_uniform = true, e.g. dynamic buffers) with
    * 1 descriptor set + set-0 DMA span. */
   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(dynamic_buffers) + 32;
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = true;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* set 0 */
      .offset_B = 16,
      .dest = 24,
      .halfs = 8,
   };

   desc->root.sets[0] = UINT64_C(0x81000000);
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] =
      (struct hk_buffer_address){.base_addr = UINT64_C(0x90000000), .size = 256};

   hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
   struct hk_agx3_direct_dispatch_fast *fast = &cmd->g17p_cs_fast;
   CHECK(fast->valid);
   CHECK(!fast->push_bypass_ready && !fast->sets_slice_bypass);
   CHECK(fast->root_inline_ioto);
   CHECK(fast->desc_rebind_ready);
   CHECK(fast->ioto_reloc_count > 0 && fast->set_reloc_count > 0);

   /* Rebind set 0 + dynamic buffer address: inline root upload + patch. */
   desc->root.sets[0] = UINT64_C(0x82000000);
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x90001000);
   desc->generation++;
   desc->non_push_generation++;
   const uint32_t root_before = cmd->uploader.root.offset;
   const uint32_t ioto_before = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
   CHECK(cmd->uploader.root.offset > root_before);
   CHECK(fast->last_root_ptr == desc->uploaded_root.gpu);
   const uint32_t ioto_off =
      (ioto_before + HK_IOTO_PROGRAM_ALIGNMENT - 1) &
      ~(HK_IOTO_PROGRAM_ALIGNMENT - 1);
   const struct agx3_ioto_uniform_range expect_r[2] = {
      {.start_halfs = 0, .size_halfs = 8, .address = fast->last_root_ptr},
      {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x82000000) + 16},
   };
   assert_ioto_matches_fresh(&f, expect_r, 2, fast->program_va,
                             f.ioto_map + ioto_off, fast->ioto_length, false);

   /* Verify short_mask overflow declines cleanly without mutating state when a
    * non-patchable loader encoded hi==0 as short LDIMM and set 0 moves >= 128<<32. */
   desc->root.sets[0] = UINT64_C(0x10082000000);
   desc->generation++;
   desc->non_push_generation++;
   const uint8_t *cs_hi = f.cs.current;
   const uint32_t ioto_hi = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
   CHECK(f.cs.current == cs_hi && cmd->ioto.cursor == ioto_hi);

   /* Verify uploaded root carries the new dynamic buffer address. */
   struct hk_buffer_address uploaded_dyn;
   memcpy(&uploaded_dyn,
          (const uint8_t *)desc->uploaded_root.cpu +
             hk_root_descriptor_offset(dynamic_buffers),
          sizeof(uploaded_dyn));
   CHECK(uploaded_dyn.base_addr == UINT64_C(0x90001000));

   fixture_fini(&f);
   printf("PASS test_general_root_dynbuf_and_set_rebind\n");
}

static void
test_barriered_g17p_cs_cache_desc_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct hk_shader *s = &f.cs_api->variants[0];

   s->info.agx3_uses_root = true;
   s->info.agx3_root_uniform = 0;
   s->info.set_count = 1;
   s->root_descriptor_size = hk_root_descriptor_offset(push);
   s->b.info.agx3_root_uniform_usage_valid = true;
   s->b.info.agx3_main_uses_root_uniform = true;
   s->b.info.agx3_uniform_dma_count = 1;
   s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* set 0 */
      .offset_B = 64,
      .dest = 24,
      .halfs = 8,
   };

   /* Start with set 0 close to root so initial loader may share bases. */
   desc->root.sets[0] = f.root_va.addr + 0x1000;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(cmd->g17p_cs_cache.valid);
   CHECK(cmd->g17p_cs_cache.set_range_mask != 0);

   /* Break direct fast path (simulating a CDM barrier between dispatches) and
    * rebind set 0 to a distant address. */
   f.cs.weak_barrier_end = NULL;
   desc->root.sets[0] = UINT64_C(0x98000000);
   desc->generation++;
   desc->non_push_generation++;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(cmd->g17p_cs_cache.valid);
   CHECK(cmd->g17p_cs_cache.non_push_generation == desc->non_push_generation);
   const void *promoted_loader = cmd->g17p_cs_cache.loader;

   /* Subsequent barriered rebinds reuse the cached independent loader directly. */
   f.cs.weak_barrier_end = NULL;
   desc->root.sets[0] = UINT64_C(0x9a000000);
   desc->generation++;
   desc->non_push_generation++;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   CHECK(cmd->g17p_cs_cache.valid);
   CHECK(cmd->g17p_cs_cache.loader == promoted_loader);
   CHECK(cmd->g17p_cs_cache.non_push_generation == desc->non_push_generation);
   const struct agx3_ioto_uniform_range expect_r[2] = {
      {.start_halfs = 0, .size_halfs = 8, .address = desc->uploaded_root.gpu},
      {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x9a000000) + 64},
   };
   assert_ioto_matches_fresh(&f, expect_r, 2,
                             cmd->g17p_cs_cache.launch.program_va,
                             cmd->g17p_cs_cache.program_bytes,
                             cmd->g17p_cs_cache.program_length, true);

   fixture_fini(&f);
   printf("PASS test_barriered_g17p_cs_cache_desc_rebind\n");
}

static void
test_declines_rollback_and_zero_range(void)
{
   /* 4a. AGX3_UNIFORM_DMA_BUFFER marks has_non_fast_dma -> declines rebind. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 0;
      s->root_descriptor_size = hk_root_descriptor_offset(dynamic_buffers) + 32;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = 0,
         .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
         .offset_B = 0,
         .dest = 16,
         .halfs = 8,
      };
      desc->dynamic_buffer_end = 1;
      desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
         .base_addr = UINT64_C(0x88000000), .size = 256};

      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_cache.has_non_fast_dma);
      CHECK(!cmd->g17p_cs_fast.desc_rebind_ready);

      desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x89000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      fixture_fini(&f);
   }

   /* 4b. push_dirty != 0 declines cleanly; Ioto exhaustion rolls back atomically. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      desc->root.sets[0] = UINT64_C(0x83000000);

      hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
      CHECK(cmd->g17p_cs_fast.sets_slice_bypass);
      CHECK(cmd->g17p_cs_fast.desc_rebind_ready);

      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      desc->push_dirty = 1;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      desc->push_dirty = 0;

      /* Exhaust Ioto arena -> atomic rollback. */
      const uint32_t saved_cursor = cmd->ioto.cursor;
      const uint32_t saved_main = cmd->uploader.main.offset;
      const uint8_t *saved_cs = f.cs.current;
      cmd->ioto.cursor = cmd->ioto.capacity;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(f.cs.current == saved_cs && cmd->uploader.main.offset == saved_main);
      CHECK(cmd->g17p_cs_fast.non_push_generation != desc->non_push_generation);
      cmd->ioto.cursor = saved_cursor;

      /* With arena restored, succeeds with 16 B sets slice upload. */
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(cmd->uploader.main.offset - align(saved_main, 8) == 16);
      fixture_fini(&f);
   }

   /* 4c. Zero-range compute shader: descriptor rebind takes fast path with
    *     zero uploader and zero Ioto bytes. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.set_count = 0;
      s->root_descriptor_size = 8;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;

      hk_CmdDispatchBase(cb, 0, 0, 0, 2, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.desc_rebind_ready);

      desc->generation++;
      desc->non_push_generation++;
      const uint32_t main_before = cmd->uploader.main.offset;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 2, 1, 1));
      CHECK(cmd->uploader.main.offset == main_before);
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }

   /* 4d. Short-reloc and unaligned-set declines must reject before uploading
    *     roots or touching pool allocators on all three repatch paths. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      /* Case 1: root_inline_ioto with short_mask on ioto_relocs[0]. */
      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push) + 16;
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_fast.root_inline_ioto);
      CHECK(cmd->g17p_cs_fast.ioto_reloc_count > 0);

      cmd->g17p_cs_fast.ioto_relocs[0].short_mask = 1;
      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint64_t up_gen_before = desc->uploaded_root_generation;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(desc->uploaded_root_generation == up_gen_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }
   {
      /* Case 2: combined sets_slice_bypass with short_mask when !up_fast. */
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = false;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = false;
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.sets_slice_bypass);
      CHECK(cmd->g17p_cs_fast.root0_reloc_count > 0);

      cmd->g17p_cs_fast.root0_relocs[0].short_mask = 1;
      cmd->uploader.main.offset = cmd->uploader.main.capacity;
      desc->root.sets[0] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t ioto_before = cmd->ioto.cursor;
      const uint32_t root_before = cmd->uploader.root.offset;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.main.offset == cmd->uploader.main.capacity);
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }
   {
      /* Case 3: cached-range root_patch_ready with unaligned set address. */
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 1;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 1;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 16,
         .dest = 32,
         .halfs = 8,
      };
      desc->root.sets[0] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_fast.valid && cmd->g17p_cs_cache.valid);
      /* Force the cached-range root_patch_ready path. */
      cmd->g17p_cs_fast.root_inline_ioto = false;
      cmd->g17p_cs_fast.push_bypass_ready = false;
      cmd->g17p_cs_fast.sets_slice_bypass = false;
      cmd->g17p_cs_fast.set_reloc_count = 0;
      cmd->g17p_cs_fast.root_patch_ready = true;
      cmd->g17p_cs_fast.desc_rebind_ready = true;

      desc->root.sets[0] = UINT64_C(0x84000001); /* unaligned -> must decline */
      desc->generation++;
      desc->non_push_generation++;
      const uint32_t root_before = cmd->uploader.root.offset;
      const uint64_t up_gen_before = desc->uploaded_root_generation;
      const uint32_t ioto_before = cmd->ioto.cursor;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      CHECK(cmd->uploader.root.offset == root_before);
      CHECK(desc->uploaded_root_generation == up_gen_before);
      CHECK(cmd->ioto.cursor == ioto_before);
      fixture_fini(&f);
   }

   /* 4e. Aliased set-DMA ranges: binding the same descriptor memory to two
    *     slots must keep them coupled under a shared leader so rebinding only
    *     one slot cannot silently read the other slot's descriptors in either
    *     the fast rebind path or cached-loader reuse. */
   {
      struct test_fixture f;
      fixture_init(&f);
      struct hk_cmd_buffer *cmd = &f.cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      struct hk_descriptor_state *desc = &cmd->state.cs.descriptors;
      struct hk_shader *s = &f.cs_api->variants[0];

      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = 0;
      s->info.set_count = 2;
      s->root_descriptor_size = hk_root_descriptor_offset(push);
      s->b.info.agx3_root_uniform_usage_valid = true;
      s->b.info.agx3_main_uses_root_uniform = true;
      s->b.info.agx3_uniform_dma_count = 2;
      s->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 4, /* set 0 */
         .offset_B = 16,
         .dest = 24,
         .halfs = 8,
      };
      s->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = 8, /* set 1 */
         .offset_B = 16,
         .dest = 40,
         .halfs = 8,
      };

      /* Bind the exact same descriptor memory to both set 0 and set 1. */
      desc->root.sets[0] = UINT64_C(0x83000000);
      desc->root.sets[1] = UINT64_C(0x83000000);
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_cache.valid);
      const void *aliased_loader = cmd->g17p_cs_cache.loader;
      CHECK(aliased_loader != NULL);
      /* Must not populate an independent set-rebind cache from aliased sets. */
      CHECK(!cmd->g17p_cs_fast.desc_rebind_ready ||
            cmd->g17p_cs_fast.root_patch_ready);

      /* Rebind only set 1: fast path must decline and slow-path cached-loader
       * reuse must miss the aliased loader and compose distinct addresses. */
      desc->root.sets[1] = UINT64_C(0x84000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(!hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
      CHECK(cmd->g17p_cs_cache.valid);
      const void *ind_loader = cmd->g17p_cs_cache.loader;
      CHECK(ind_loader != NULL && ind_loader != aliased_loader);
      const uint16_t root_halfs = cmd->g17p_cs_cache.ranges[0].size_halfs;
      const struct agx3_ioto_uniform_range expect_unaliased[3] = {
         {.start_halfs = 0, .size_halfs = root_halfs, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x83000000) + 16},
         {.start_halfs = 40, .size_halfs = 8, .address = UINT64_C(0x84000000) + 16},
      };
      assert_ioto_matches_fresh(&f, expect_unaliased, 3,
                                cmd->g17p_cs_cache.launch.program_va,
                                cmd->g17p_cs_cache.program_bytes,
                                cmd->g17p_cs_cache.program_length, true);

      /* Now that sets are distinct and the loader is independent, rebinding
       * set 1 again succeeds via the fast path with distinct patched ranges. */
      desc->root.sets[1] = UINT64_C(0x85000000);
      desc->generation++;
      desc->non_push_generation++;
      CHECK(hk_agx3_try_fast_direct_dispatch(cmd, 0, 0, 0, 1, 1, 1));
      const uint32_t fast_off =
         (uint32_t)(cmd->g17p_cs_fast.program_va - f.arena_va.addr);
      const struct agx3_ioto_uniform_range expect_rebound[3] = {
         {.start_halfs = 0, .size_halfs = root_halfs, .address = desc->uploaded_root.gpu},
         {.start_halfs = 24, .size_halfs = 8, .address = UINT64_C(0x83000000) + 16},
         {.start_halfs = 40, .size_halfs = 8, .address = UINT64_C(0x85000000) + 16},
      };
      assert_ioto_matches_fresh(&f, expect_rebound, 3,
                                cmd->g17p_cs_fast.program_va,
                                f.ioto_map + fast_off,
                                cmd->g17p_cs_fast.ioto_length, true);
      fixture_fini(&f);
   }

   printf("PASS test_declines_rollback_and_zero_range\n");
}

int
main(void)
{
   test_slice_bypass_set_and_push_rebinds();
   test_general_root_dynbuf_and_set_rebind();
   test_barriered_g17p_cs_cache_desc_rebind();
   test_declines_rollback_and_zero_range();
   return 0;
}
