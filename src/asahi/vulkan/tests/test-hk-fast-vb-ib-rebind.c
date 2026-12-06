/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast index-buffer and vertex-buffer rebinds
 * inside hk_agx3_try_fast_direct_draw_indexed() and
 * hk_agx3_push_bypass_ioto_prepare():
 *   1. Index-buffer rebinds (UINT16/UINT32 valid, OOB, misaligned, null/zero-
 *      page, >= 48-bit VA, index-type switch, pending transfer, non-native M5).
 *   2. Shared-cluster initial loader promotion to an independent bypass loader.
 *   3. Vertex-buffer rebinds (base+clamp, base-only, non-PoT stride, zero
 *      stride, short-buffer zero-page clamping) matching
 *      hk_agx3_try_push_only_vs_program() byte-for-byte.
 *   4. Simultaneous VB + IB + push-constant rebind in one draw.
 *   5. Vertex-pulling VS (attribs_read == 0) zero-upload no-op.
 *   6. Declines (FS / general-root VS HK_ROOT_READS_VERTEX_INPUT, legacy
 *      unaligned VB transition) and atomic rollback on main-uploader exhaustion.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_helpers.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "vk_format.h"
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
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *vdm_buf;
   struct hk_cs cs;
   struct hk_api_shader *vs_api;
   struct hk_linked_shader linked_vs;
};

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->vdm_buf = calloc(1, 16384);
   CHECK(f->ioto_map && f->main_map && f->vdm_buf);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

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

   f->arena_va = (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->shader_va = (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->shader_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->shader_va, .size = 4096, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = &f->arena_bo,
      .map = f->ioto_map,
      .base = f->arena_va.addr,
      .capacity = ioto_cap,
   };
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = f->main_va.addr;
   f->cmd.uploader.main.capacity = main_cap;
   f->cmd.uploader.main.offset = 0;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 16384;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = 0x900000;
   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = 0x12340;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cmd.current_cs.gfx = &f->cs;

   f->vs_api =
      calloc(1, sizeof(*f->vs_api) +
                   (HK_VS_VARIANT_HW + 1) * sizeof(f->vs_api->variants[0]));
   CHECK(f->vs_api != NULL);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 0;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0) | BITFIELD_BIT(1);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 7);
   hw_vs->info.vs.use_prolog = true;
   /* ATTRIB_BASE (16B) + ATTRIB_CLAMP (8B) are synthesized from
    * attrib_components_read alongside this 20B push span — all inside
    * gfx->root on Draw 0 so launch->loader has plan.shared == true, exercising
    * automatic promotion to an independent bypass loader. */
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 28,
      .halfs = 10, /* 20 bytes (> 16B inline-imm cap) */
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   f->linked_vs.b.bo = &f->shader_bo;
   f->linked_vs.b.entry_offset = 0x80;
   f->linked_vs.b.size = 256;
   f->linked_vs.b.nr_gprs = 16;
   f->linked_vs.b.g17p_compiler_d_valid = true;
   f->linked_vs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   f->cmd.used_gfx = true;
   gfx->root = UINT64_C(0x800000);
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->shaders[MESA_SHADER_VERTEX] = f->vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &f->linked_vs;

   /* Binding 0: stride 32 (PoT), attrs 0 (off 0, R32G32B32A32) & 1 (off 16). */
   struct vk_vertex_input_state *vi = f->cmd.vk.dynamic_graphics_state.vi;
   vi->bindings_valid = BITFIELD_BIT(0);
   vi->attributes_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1);
   vi->attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0};
   vi->attributes[1] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16};
   f->cmd.vk.dynamic_graphics_state.vi_binding_strides[0] = 32;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->vs_api);
   free(f->vdm_buf);
   free(f->main_map);
   free(f->ioto_map);
}

static void
arm_fast_for_test(struct test_fixture *f, enum agx_index_size index_size,
                  struct hk_addr_range ib, bool native_agx3)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   gfx->index.buffer = ib;
   gfx->index.size = index_size;
   f->cs.restart_index_set = true;
   f->cs.restart_index = agx_primitive_restart_index(index_size);

   fast->cs = &f->cs;
   fast->cs_chunk_gpu = f->cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = gfx->descriptors.non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = gfx->root;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = f->cs.g17p_bind_tail.state_compact;
   fast->draw_header_word = UINT32_C(0x61f00000) |
                            ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8) |
                            ((uint32_t)index_size << 17);
   fast->index_buffer = ib;
   fast->index_size = index_size;
   fast->restart_index = f->cs.restart_index;
   fast->restart_enable = false;
   fast->emit_restart_record = false;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->indexed = true;
   fast->is_native_agx3 = native_agx3;
   fast->vdm_raw_template = 0x10;
   fast->vb_attribs_read = hw_vs->info.vs.attribs_read;
   fast->vb_needs_unaligned_check = false;
   fast->vb_unaligned_slots = 0;

   unsigned n = 0;
   u_foreach_bit(a, fast->vb_attribs_read) {
      struct hk_agx3_vb_slot slot = {0};
      if (dyn->vi->attributes_valid & BITFIELD_BIT(a)) {
         const struct vk_vertex_attribute_state attr = dyn->vi->attributes[a];
         const enum pipe_format fmt = vk_format_to_pipe_format(attr.format);
         const uint16_t stride = dyn->vi_binding_strides[attr.binding];
         slot.offset = attr.offset;
         slot.subtracted_B = attr.offset + util_format_get_blocksize(fmt);
         slot.stride = stride;
         slot.binding = (uint8_t)attr.binding;
         slot.stride_shift = util_is_power_of_two_nonzero(stride)
                                ? (int8_t)util_logbase2(stride)
                                : -1;
         slot.valid = true;
      }
      fast->vb_slots[n++] = slot;
   }
   fast->vb_slot_count = (uint8_t)n;
   fast->valid = true;
}

static void
test_ib_rebinds(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   struct hk_addr_range ib0 = {.addr = UINT64_C(0x10000000), .range = 1024};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);

   /* 1. Valid UINT16 IB rebind encodes new IB VA + dword bound directly. */
   struct hk_addr_range ib1 = {.addr = UINT64_C(0x20000002), .range = 64};
   gfx->index.buffer = ib1;
   uint8_t *before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 7, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);
   CHECK(fast->index_buffer.addr == ib1.addr &&
         fast->index_buffer.range == ib1.range);
   uint32_t w[7];
   memcpy(w, before, sizeof(w));
   const uint64_t expected_ib = ib1.addr + 2u * 2u;
   const uint64_t rem_B = ib1.range - 4u;
   const uint64_t expected_dwords = (rem_B + (expected_ib & 3) + 3) >> 2;
   CHECK(w[0] == (fast->draw_header_word | (uint32_t)((expected_ib >> 32) & 0xff)));
   CHECK(w[1] == (uint32_t)expected_ib);
   CHECK(w[2] == 6u && w[3] == 1u && w[4] == 7u);
   CHECK(w[5] == (uint32_t)(expected_dwords - 1));
   CHECK(w[6] == (uint32_t)((expected_ib >> 40) & 0xff));

   /* 2. OOB draw on new IB declines cleanly without advancing VDM cursor. */
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 40, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 3. Misaligned UINT16 IB (odd address) declines. */
   gfx->index.buffer = (struct hk_addr_range){.addr = UINT64_C(0x20000001), .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 4. Zero / AGX_ZERO_PAGE_ADDRESS / >= 48-bit VA / wrapping range decline. */
   gfx->index.buffer = (struct hk_addr_range){.addr = 0, .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = AGX_ZERO_PAGE_ADDRESS, .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = (UINT64_C(1) << 48), .range = 64};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = (UINT64_C(1) << 48) - 16, .range = 32};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 5. Index type switch (U16 -> U32) declines. */
   gfx->index.buffer = ib1;
   gfx->index.size = AGX_INDEX_SIZE_U32;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   /* 6. Valid UINT32 IB rebind (4-byte aligned succeeds, 2-byte aligned declines). */
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U32,
                     (struct hk_addr_range){.addr = UINT64_C(0x30000000), .range = 256},
                     true);
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000002), .range = 256};
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000100), .range = 256};
   before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 4, 0, 0));
   CHECK((uint8_t *)f.cs.current - before == 28);
   memcpy(w, before, sizeof(w));
   CHECK(w[1] == (uint32_t)(UINT64_C(0x30000100) + 16u));

   /* 7. Pending transfer declines IB rebind. */
   cmd->sync.xfer_write_count = 1;
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x30000200), .range = 256};
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);
   cmd->sync.xfer_write_count = 0;

   /* 8. Non-native M5 declines IB rebind while unchanged IB still works. */
   struct hk_addr_range m5_ib = {.addr = UINT64_C(0x40000000), .range = 256};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, m5_ib, false);
   gfx->index.buffer =
      (struct hk_addr_range){.addr = UINT64_C(0x40000100), .range = 256};
   before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == before);

   fixture_fini(&f);
   printf("PASS test_ib_rebinds\n");
}

static void
test_vb_rebinds_and_rollback(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];

   /* Seed initial VB0 and upload initial VS Ioto program (shared root loader). */
   const struct hk_addr_range vb0 = {.addr = UINT64_C(0x60000000), .range = 1024};
   gfx->vb[0] = vb0;
   desc->root.draw.attrib_base[0] = vb0.addr + 0;
   desc->root.draw.attrib_base[1] = vb0.addr + 16;
   desc->root.draw.attrib_clamps[0] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 32, 0, &desc->root.draw.attrib_base[0]);
   desc->root.draw.attrib_clamps[1] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 32, 16, &desc->root.draw.attrib_base[1]);

   const uint64_t p0 = hk_upload_usc_words(cmd, hw_vs, &f.linked_vs);
   CHECK(p0 != 0 && cmd->vk.record_result == VK_SUCCESS);
   const struct hk_g17p_gfx_loader *const initial_loader = gfx->g17p_ioto[0].loader;
   CHECK(initial_loader != NULL);

   /* Prepare bypass template: must promote shared loader to independent loader
    * so attrib_base, attrib_clamps, and push are all immediately ready. */
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &f.linked_vs, fast));
   CHECK(!fast->push_inline_imm);
   CHECK(fast->arm_loader == initial_loader);
   CHECK(fast->loader != NULL && fast->loader != initial_loader);
   CHECK(fast->vb_has_base_source && fast->vb_has_clamp_source);
   CHECK(fast->vb_base_bypass_ready && fast->vb_clamp_bypass_ready &&
         fast->push_bypass_ready);
   CHECK(fast->vb_base_size_B == 16 && fast->vb_clamp_size_B == 8);
   CHECK(fast->vb_base_reloc_count >= 1 && fast->vb_clamp_reloc_count >= 1);

   const struct hk_addr_range ib0 = {.addr = UINT64_C(0x10000000), .range = 1024};
   arm_fast_for_test(&f, AGX_INDEX_SIZE_U16, ib0, true);

   /* 1. VB rebind (base + clamp change) matches hk_agx3_try_push_only_vs_program()
    * byte-for-byte. */
   const struct hk_addr_range vb1 = {.addr = UINT64_C(0x60010000), .range = 512};
   uint64_t exp_base1[2];
   uint32_t exp_clamp1[2];
   exp_clamp1[0] = agx_calculate_vbo_clamp(
      vb1.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb1.range, 32, 0, &exp_base1[0]);
   exp_clamp1[1] = agx_calculate_vbo_clamp(
      vb1.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb1.range, 32, 16, &exp_base1[1]);

   /* Reference Ioto bytes at the same uploader/arena offsets. */
   const uint32_t saved_main_off = cmd->uploader.main.offset;
   const uint32_t saved_ioto_cur = cmd->ioto.cursor;
   struct hk_descriptor_state saved_desc = *desc;
   struct hk_g17p_graphics_ioto_cache_entry saved_ioto = gfx->g17p_ioto[0];
   memcpy(desc->root.draw.attrib_base, exp_base1, sizeof(exp_base1));
   memcpy(desc->root.draw.attrib_clamps, exp_clamp1, sizeof(exp_clamp1));
   hk_root_mark_vb_dirty(desc, true, true);
   const uint64_t p_ref = hk_agx3_try_push_only_vs_program(cmd, hw_vs, &f.linked_vs);
   CHECK(p_ref != 0);
   uint8_t ref_ioto[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
   memcpy(ref_ioto, f.ioto_map + (p_ref - f.arena_va.addr), fast->ioto_length);

   /* Rewind and run the fast path via hk_cmd_bind_vertex_buffer + draw. */
   cmd->uploader.main.offset = saved_main_off;
   cmd->ioto.cursor = saved_ioto_cur;
   *desc = saved_desc;
   gfx->g17p_ioto[0] = saved_ioto;

   hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
   CHECK((gfx->dirty & HK_DIRTY_VB) != 0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   /* Emitted 28B VDM State Update + 28B HAL200 indexed draw. */
   CHECK((uint8_t *)f.cs.current - vdm_before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(gfx->root_vertex_buffer_generation == gfx->vertex_buffer_generation);
   CHECK(fast->vertex_buffer_generation == gfx->vertex_buffer_generation);
   CHECK(gfx->g17p_ioto[0].loader == fast->loader);
   CHECK(fast->arm_loader == fast->loader);
   CHECK(desc->root_change.dirty_mask ==
         (HK_ROOT_DIRTY_VB_BASE | HK_ROOT_DIRTY_VB_CLAMP));
   CHECK(desc->root_change.bypass_launched);
   CHECK(memcmp(desc->root.draw.attrib_base, exp_base1, sizeof(exp_base1)) == 0);
   CHECK(memcmp(desc->root.draw.attrib_clamps, exp_clamp1, sizeof(exp_clamp1)) == 0);
   const uint64_t p_fast = gfx->g17p_ioto[0].loader_program;
   CHECK(p_fast == p_ref);
   CHECK(memcmp(f.ioto_map + (p_fast - f.arena_va.addr), ref_ioto,
                fast->ioto_length) == 0);
   const uint64_t clamp1_va = gfx->g17p_ioto[0].loader_ranges[fast->vb_clamp_range].address;
   CHECK(clamp1_va != 0);

   /* 2. Base-only VB rebind (same range -> clamp unchanged!) skips vb_clamp upload
    * and preserves clamp1_va in cached->loader_ranges[]. */
   const struct hk_addr_range vb2 = {.addr = UINT64_C(0x60020000), .range = 512};
   const uint32_t off_before_base_only = cmd->uploader.main.offset;
   hk_cmd_bind_vertex_buffer(cmd, 0, vb2);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->uploader.main.offset - align(off_before_base_only, 8) == 16);
   CHECK(gfx->g17p_ioto[0].loader_ranges[fast->vb_clamp_range].address == clamp1_va);
   CHECK(desc->root.draw.attrib_base[0] == vb2.addr);
   CHECK(desc->root.draw.attrib_base[1] == vb2.addr + 16);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);

   /* 3. Simultaneous VB + IB + Push Constant update in a single draw. */
   const struct hk_addr_range vb3 = {.addr = UINT64_C(0x60030000), .range = 256};
   const struct hk_addr_range ib2 = {.addr = UINT64_C(0x10002000), .range = 128};
   const uint32_t push_vals[5] = {0x11u, 0x22u, 0x33u, 0x44u, 0x55u};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb3);
   gfx->index.buffer = ib2;
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push_vals),
                       push_vals);
   const uint32_t off_before_combo = cmd->uploader.main.offset;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 1, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == AGX_VDM_STATE_UPDATE_LENGTH + 28);
   /* Single contiguous bump: 16B vb_base + 8B vb_clamp + 20B push = 44B. */
   CHECK(cmd->uploader.main.offset - align(off_before_combo, 8) == 44);
   CHECK(fast->index_buffer.addr == ib2.addr);
   CHECK(desc->root.draw.attrib_base[0] == vb3.addr);
   CHECK(desc->root_change.bypass_launched);
   uint32_t draw_w[7];
   memcpy(draw_w, vdm_before + AGX_VDM_STATE_UPDATE_LENGTH, sizeof(draw_w));
   CHECK(draw_w[1] == (uint32_t)(ib2.addr + 2u));

   /* 4. Non-PoT stride (12), zero stride (UINT32_MAX), and short buffer
    * (size_B < offset + blocksize -> AGX_ZERO_PAGE_ADDRESS, clamp 0). */
   fast->vb_slots[0].stride = 12;
   fast->vb_slots[0].stride_shift = -1;
   fast->vb_slots[1].stride = 0;
   fast->vb_slots[1].stride_shift = -1;
   const struct hk_addr_range vb_npot = {.addr = UINT64_C(0x60040000), .range = 100};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb_npot);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   uint64_t npot_base0, npot_base1;
   uint32_t npot_clamp0 = agx_calculate_vbo_clamp(
      vb_npot.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb_npot.range, 12, 0, &npot_base0);
   uint32_t npot_clamp1 = agx_calculate_vbo_clamp(
      vb_npot.addr, PIPE_FORMAT_R32G32B32A32_FLOAT, vb_npot.range, 0, 16, &npot_base1);
   CHECK(desc->root.draw.attrib_base[0] == npot_base0 &&
         desc->root.draw.attrib_clamps[0] == npot_clamp0);
   CHECK(desc->root.draw.attrib_base[1] == npot_base1 &&
         desc->root.draw.attrib_clamps[1] == UINT32_MAX &&
         npot_clamp1 == UINT32_MAX);

   const struct hk_addr_range vb_short = {.addr = UINT64_C(0x60050000), .range = 20};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb_short);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   /* attr0 needs 16B -> valid; attr1 needs 16+16=32B > 20 -> zero page + clamp 0. */
   CHECK(desc->root.draw.attrib_base[0] == vb_short.addr);
   CHECK(desc->root.draw.attrib_base[1] == AGX_ZERO_PAGE_ADDRESS &&
         desc->root.draw.attrib_clamps[1] == 0);

   /* 5. FS reading HK_ROOT_READS_VERTEX_INPUT declines atomically. */
   const struct hk_addr_range vb4 = {.addr = UINT64_C(0x60060000), .range = 512};
   const uint64_t prev_base0 = desc->root.draw.attrib_base[0];
   const uint32_t prev_clamp0 = desc->root.draw.attrib_clamps[0];
   const uint8_t prev_dm = desc->root_change.dirty_mask;
   fast->fs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
   hk_cmd_bind_vertex_buffer(cmd, 0, vb4);
   vdm_before = f.cs.current;
   const uint32_t ioto_before = cmd->ioto.cursor;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   CHECK(desc->root.draw.attrib_base[0] == prev_base0 &&
         desc->root.draw.attrib_clamps[0] == prev_clamp0 &&
         desc->root_change.dirty_mask == prev_dm &&
         (gfx->dirty & HK_DIRTY_VB) != 0);
   fast->fs_root_reads = 0;

   /* 6. General-root VS reading HK_ROOT_READS_VERTEX_INPUT declines atomically. */
   fast->vs_has_general_root = true;
   fast->vs_root_reads = HK_ROOT_READS_VERTEX_INPUT;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   fast->vs_has_general_root = false;
   fast->vs_root_reads = 0;

   /* 7. Legacy unaligned VB transition declines atomically. */
   fast->vb_needs_unaligned_check = true;
   fast->vb_unaligned_slots = 0;
   hk_cmd_bind_vertex_buffer(
      cmd, 0, (struct hk_addr_range){.addr = UINT64_C(0x60060001), .range = 512});
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   fast->vb_needs_unaligned_check = false;

   /* 8. Exhausted uploader.main rolls back atomically without mutating root or
    * clearing HK_DIRTY_VB. */
   hk_cmd_bind_vertex_buffer(cmd, 0, vb4);
   const uint32_t orig_main_off = cmd->uploader.main.offset;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before && cmd->ioto.cursor == ioto_before);
   CHECK(desc->root.draw.attrib_base[0] == prev_base0 &&
         desc->root.draw.attrib_clamps[0] == prev_clamp0 &&
         (gfx->dirty & HK_DIRTY_VB) != 0);
   cmd->uploader.main.offset = orig_main_off;

   /* 9. Vertex-pulling VS (vb_attribs_read == 0) clears HK_DIRTY_VB with zero
    * upload, zero Ioto, and zero VDM state update. */
   fast->vb_attribs_read = 0;
   fast->vb_slot_count = 0;
   const uint32_t main_before_vp = cmd->uploader.main.offset;
   const uint32_t ioto_before_vp = cmd->ioto.cursor;
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == 28);
   CHECK(cmd->uploader.main.offset == main_before_vp);
   CHECK(cmd->ioto.cursor == ioto_before_vp);
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(fast->vertex_buffer_generation == gfx->vertex_buffer_generation);

   fixture_fini(&f);
   printf("PASS test_vb_rebinds_and_rollback\n");
}

int
main(void)
{
   test_ib_rebinds();
   test_vb_rebinds_and_rollback();
   return 0;
}
