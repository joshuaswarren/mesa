/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for native AGX3 fast graphics descriptor rebinds inside
 * hk_agx3_try_fast_direct_draw_indexed(), hk_agx3_arm_direct_draw_fast(),
 * and hk_agx3_fast_desc_rebind_programs():
 *   1. FS-only descriptor set rebind using a narrow 24-byte sets-only slice:
 *      zero full-root uploads, VS skipped completely (only FS PPP + draw
 *      emitted), desc_rebind_launched set while keeping hk_root_dirty() true
 *      for other pipelines, followed by a plain identical draw (28B only).
 *   2. VS+FS descriptor set rebind with zero full-root upload, followed by
 *      push-constant updates exercising root clean and lazy
 *      hk_agx3_fast_sync_vs_template() (verifying updated set 0 UBO survives
 *      subsequent push-only bypass draws).
 *   3. Preamble-using VS (has_preamble == true) arming direct_draw_fast and
 *      taking descriptor-buffer offset rebinds via shared 24-byte sets-only
 *      slice with automatic independent bypass-loader promotion.
 *   4. Simultaneous VB + IB + descriptor-set + push-constant rebind in one
 *      fast draw (uploading gfx->root once and clearing HK_DIRTY_VB).
 *   5. Guardrails and declines: local_read_nir, combined samplers, VS image
 *      reads, gen1_fragment_rq, hoisted preamble, patch_draw_params +
 *      desc_rebind, invalid draw_params host copy, pending push descriptors,
 *      insufficient CS space, and bypass uploader-exhaustion non-fallback.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_helpers.h"
#include "asahi/lib/agx_vdm_ppp_state_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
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
   struct hk_descriptor_set_layout dsl0;
   struct hk_descriptor_set_layout dsl1;
   struct hk_descriptor_set set0_a;
   struct hk_descriptor_set set0_b;
   struct hk_descriptor_set set1_a;
   struct hk_descriptor_set set1_b;
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va shader_va;
   struct agx_bo shader_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va root_va;
   struct agx_bo root_bo;
   struct agx_va vdm_up_va;
   struct agx_bo vdm_up_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   uint8_t *root_map;
   uint8_t *vdm_up_map;
   uint8_t *vdm_buf;
   uint8_t set0_a_mem[64];
   uint8_t set0_b_mem[64];
   uint8_t set1_a_mem[64];
   uint8_t set1_b_mem[64];
   uint8_t shader_code[512];
   struct hk_cs cs;
   struct hk_api_shader *vs_api;
   struct hk_api_shader *fs_api;
   struct hk_linked_shader linked_vs;
   struct hk_linked_shader linked_fs;
};

static void
init_ubo_set(struct hk_device *dev, struct hk_descriptor_set *set,
             struct hk_descriptor_set_layout *layout, uint64_t set_addr,
             uint8_t *set_mem, uint64_t ubo_addr, uint32_t ubo_size)
{
   memset(set, 0, sizeof(*set));
   vk_object_base_init(&dev->vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   set->addr = set_addr;
   set->mapped_ptr = set_mem;
   set->size = 64;
   struct hk_buffer_address ba = {
      .base_addr = ubo_addr,
      .size = ubo_size,
   };
   memcpy(set_mem, &ba, sizeof(ba));
}

static void
fixture_init(struct test_fixture *f, bool vs_preamble_descbuf)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;
   const size_t root_cap = 64 * 1024;
   const size_t vdm_up_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   f->root_map = calloc(1, root_cap);
   f->vdm_up_map = calloc(1, vdm_up_cap);
   f->vdm_buf = calloc(1, 16384);
   CHECK(f->ioto_map && f->main_map && f->root_map && f->vdm_up_map &&
         f->vdm_buf);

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
   f->dev.dev.debug = AGX_DBG_PERF;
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
   list_inithead(&f->cmd.uploader.vdm.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);

   vk_object_base_init(&f->dev.vk, &f->pl.base, VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl0.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   vk_object_base_init(&f->dev.vk, &f->dsl1.vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   f->pl.set_count = 2;
   f->pl.set_layouts[0] = &f->dsl0.vk;
   f->pl.set_layouts[1] = &f->dsl1.vk;
   f->dsl0.max_buffer_size = 64;
   f->dsl1.max_buffer_size = 64;

   init_ubo_set(&f->dev, &f->set0_a, &f->dsl0, UINT64_C(0x30001000),
                f->set0_a_mem, UINT64_C(0x40001000), 64);
   init_ubo_set(&f->dev, &f->set0_b, &f->dsl0, UINT64_C(0x30002000),
                f->set0_b_mem, UINT64_C(0x40002000), 64);
   init_ubo_set(&f->dev, &f->set1_a, &f->dsl1, UINT64_C(0x30011000),
                f->set1_a_mem, UINT64_C(0x40011000), 64);
   init_ubo_set(&f->dev, &f->set1_b, &f->dsl1, UINT64_C(0x30012000),
                f->set1_b_mem, UINT64_C(0x40012000), 64);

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
   /* VDM draw-state pool must sit in the low 32-bit compact VA range. */
   f->vdm_up_va =
      (struct agx_va){.addr = UINT64_C(0x00800000), .size_B = vdm_up_cap};
   f->vdm_up_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->vdm_up_va, .size = vdm_up_cap, .refcnt = 1};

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
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = f->root_va.addr;
   f->cmd.uploader.root.capacity = root_cap;
   f->cmd.uploader.root.offset = 0;
   f->cmd.uploader.vdm.map = f->vdm_up_map;
   f->cmd.uploader.vdm.base = f->vdm_up_va.addr;
   f->cmd.uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   f->cmd.uploader.vdm.capacity = vdm_up_cap;
   f->cmd.uploader.vdm.offset = 0;

   f->cs.type = HK_CS_VDM;
   f->cs.start = f->vdm_buf;
   f->cs.current = f->vdm_buf;
   f->cs.end = f->vdm_buf + 16384;
   f->cs.chunk.cpu = f->vdm_buf;
   f->cs.chunk.gpu = 0x900000;
   f->cs.g17p_bind_tail.valid = true;
   f->cs.g17p_bind_tail.state_compact = 0x12340;
   f->cs.tib.sample_size_B = 8;
   f->cs.m5_ppp_emitted_valid = true;
   f->cs.g17p_primitive_bound = 16;
   f->cs.restart_index_set = true;
   f->cs.restart_index = 0xffffu;
   f->cmd.current_cs.gfx = &f->cs;

   f->vs_api =
      calloc(1, sizeof(*f->vs_api) +
                   (HK_VS_VARIANT_HW + 1) * sizeof(f->vs_api->variants[0]));
   f->fs_api = calloc(1, sizeof(*f->fs_api) + sizeof(f->fs_api->variants[0]));
   CHECK(f->vs_api != NULL && f->fs_api != NULL);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   hw_vs->compiled = true;
   hw_vs->bo = &f->shader_bo;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 2;
   hw_vs->root_descriptor_size = hk_root_descriptor_offset(push) + HK_MAX_PUSH_SIZE;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_preamble_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_halfs_valid = true;
   hw_vs->b.info.agx3_staging_known = true;
   hw_vs->info.vs.attribs_read = BITFIELD_BIT(0);
   BITSET_SET_RANGE(hw_vs->info.vs.attrib_components_read, 0, 3);
   hw_vs->info.vs.use_prolog = true;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   if (vs_preamble_descbuf) {
      /* Descriptor-buffer style VS with a native preamble reading set 0
       * (uniforms 12..15 = root_uniform + 4..+7) plus a 20B push span. */
      hw_vs->b.info.has_preamble = true;
      hw_vs->code_ptr = f->shader_code;
      hw_vs->code_size = sizeof(f->shader_code);
      hw_vs->b.info.preamble_offset = 0x100;
      hw_vs->b.info.preamble_size = 64;
      hw_vs->b.info.binary_size = sizeof(f->shader_code);
      hw_vs->b.info.nr_preamble_gprs = 8;
      hw_vs->b.info.agx3_preamble_staging_known = true;
      hw_vs->b.info.agx3_preamble_in_base_half = 12;
      hw_vs->b.info.agx3_preamble_in_size_halfs = 4;
      hw_vs->b.info.agx3_preamble_out_start_half = 32;
      hw_vs->b.info.agx3_preamble_out_size_halfs = 8;
      hw_vs->b.info.agx3_uniform_halfs[0] = BITFIELD64_RANGE(12, 4);
      hw_vs->b.info.agx3_uniform_dma_count = 1;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   } else {
      /* Descriptor-set VS: set 0 UBO promoted directly via uniform DMA +
       * 20B push span; no general root range at all. */
      hw_vs->b.info.agx3_uniform_halfs[0] = 0;
      hw_vs->b.info.agx3_uniform_dma_count = 2;
      hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_BUFFER,
         .pointer = hw_vs->info.agx3_root_uniform + 4, /* set 0 */
         .descriptor_B = 0,
         .offset_B = 0,
         .dest = 32,
         .halfs = 8,
      };
      hw_vs->b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
         .source = AGX3_UNIFORM_DMA_POINTER,
         .pointer = hw_vs->info.agx3_root_uniform,
         .offset_B = hk_root_descriptor_offset(push),
         .dest = 40,
         .halfs = 10,
      };
   }

   /* FS reads only set 1 (uniforms 20..23 = AGX_ABI_FUNI_ROOT + 4 + 4*1)
    * through a sets-only offset-0 ROOT range (never reads root_desc_addr). */
   struct hk_shader *fs = &f->fs_api->variants[0];
   fs->compiled = true;
   fs->bo = &f->shader_bo;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_uses_root = false;
   fs->info.agx3_root_uniform = AGX_ABI_FUNI_ROOT;
   fs->info.set_count = 2;
   fs->root_descriptor_size = 72;
   fs->b.info.agx3_uniform_halfs_valid = true;
   fs->b.info.agx3_staging_known = true;
   fs->b.info.agx3_uniform_halfs[0] =
      BITFIELD64_RANGE(AGX_ABI_FUNI_ROOT + 4 + 4 * 1, 4);
   fs->b.info.agx3_colour_link.entry_emitted = true;
   fs->b.info.agx3_colour_link.colour_classes = 1;

   f->linked_vs.b.bo = &f->shader_bo;
   f->linked_vs.b.entry_offset = 0x80;
   f->linked_vs.b.size = 256;
   f->linked_vs.b.nr_gprs = 16;
   f->linked_vs.b.g17p_compiler_d_valid = true;
   f->linked_vs.b.g17p_compiler_d = 16;

   f->linked_fs.b.bo = &f->shader_bo;
   f->linked_fs.b.entry_offset = 0x400;
   f->linked_fs.b.size = 256;
   f->linked_fs.b.nr_gprs = 16;
   f->linked_fs.b.g17p_compiler_d_valid = true;
   f->linked_fs.b.g17p_compiler_d = 16;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   f->cmd.used_gfx = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.first_draw_seen = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   gfx->shaders[MESA_SHADER_VERTEX] = f->vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = &f->linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &f->linked_fs;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_fs.valid = true;

   gfx->g17p_vdm_update_memo.valid = true;
   gfx->g17p_vdm_update_memo.encoded.length = AGX_VDM_STATE_UPDATE_LENGTH;
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = f->cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;

   struct vk_vertex_input_state *vi = f->cmd.vk.dynamic_graphics_state.vi;
   vi->bindings_valid = BITFIELD_BIT(0);
   vi->attributes_valid = BITFIELD_BIT(0);
   vi->attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 0};
   f->cmd.vk.dynamic_graphics_state.vi_binding_strides[0] = 16;

   const struct hk_addr_range vb0 = {.addr = UINT64_C(0x70000000), .range = 1024};
   gfx->vb[0] = vb0;
   gfx->descriptors.root.draw.attrib_base[0] = vb0.addr;
   gfx->descriptors.root.draw.attrib_clamps[0] =
      agx_calculate_vbo_clamp(vb0.addr, PIPE_FORMAT_R32G32B32A32_FLOAT,
                              vb0.range, 16, 0,
                              &gfx->descriptors.root.draw.attrib_base[0]);
   gfx->index.buffer = (struct hk_addr_range){.addr = UINT64_C(0x10000000), .range = 1024};
   gfx->index.size = AGX_INDEX_SIZE_U16;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->linked_fs);
   util_dynarray_fini(&f->cmd.large_bos);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->vs_api);
   free(f->fs_api);
   free(f->vdm_buf);
   free(f->vdm_up_map);
   free(f->root_map);
   free(f->main_map);
   free(f->ioto_map);
}

static void
bind_initial_and_arm(struct test_fixture *f, bool use_descbuf)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];

   if (use_descbuf) {
      cmd->state.descriptor_buffers[0] = UINT64_C(0x31000000);
      uint32_t bidxs[2] = {0, 0};
      VkDeviceSize offs[2] = {0, 0x100};
      VkSetDescriptorBufferOffsetsInfoEXT oi = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = vk_pipeline_layout_to_handle(&f->pl),
         .firstSet = 0,
         .setCount = 2,
         .pBufferIndices = bidxs,
         .pOffsets = offs,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   } else {
      VkDescriptorSet sets[2] = {
         hk_descriptor_set_to_handle(&f->set0_a),
         hk_descriptor_set_to_handle(&f->set1_a),
      };
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->pl), 0, 2, sets,
                               0, NULL);
   }

   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   const uint64_t vs_prog = hk_upload_usc_words(cmd, hw_vs, &f->linked_vs);
   const uint64_t fs_prog = hk_upload_usc_words(cmd, fs, &f->linked_fs);
   CHECK(vs_prog != 0 && fs_prog != 0);
   f->cs.g17p_bind_tail.fs_program = fs_prog;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog;
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = gfx->root;
   gfx->g17p_bind_tail.fragment_program = fs_prog;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;

   struct agx_draw draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };
   hk_agx3_arm_direct_draw_fast(cmd, &f->cs, 0, draw, false, false, false,
                                false);
}

static void
test_fs_only_sets_rebind_and_zero_root_upload(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   CHECK(fast->valid && fast->desc_rebind_ready);
   CHECK(fast->push_bypass_ready && fast->vb_base_bypass_ready);
   CHECK(desc->fast_sets_dirty == 0);

   const uint64_t root0 = gfx->root;
   const uint64_t vs_prog0 = fast->last_vs_program;
   const uint64_t fs_prog0 = f.cs.g17p_bind_tail.fs_program;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. FS-only set 1 rebind: zero full-root upload, VS skipped completely,
    * only 24-byte sets slice + 12B FS PPP + 28B draw emitted. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   CHECK(!desc->root_change.other_non_sets_dirty);
   CHECK(desc->fast_sets_dirty == BITFIELD_BIT(1));

   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program == vs_prog0);
   CHECK(!fast->vs_template_stale);
   CHECK(f.cs.g17p_bind_tail.fs_program != fs_prog0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == f.set0_a.addr);
   CHECK(uploaded_sets[2] == f.set1_b.addr);
   CHECK(hk_root_dirty(desc));
   CHECK(desc->root_change.desc_rebind_launched);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(desc->fast_sets_dirty == 0);

   /* 2. Plain identical draw immediately after skipped-root rebind takes the
    * 28-byte zero-upload path via desc_rebind_launched_clean. */
   vdm_before = f.cs.current;
   const uint32_t main_before_plain = cmd->uploader.main.offset;
   const uint32_t ioto_before_plain = cmd->ioto.cursor;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before == 28);
   CHECK(cmd->uploader.main.offset == main_before_plain);
   CHECK(cmd->ioto.cursor == ioto_before_plain);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);

   /* 3. VS+FS rebind (set0_b + set1_a): still zero full-root upload, updates
    * both VS (set 0 UBO) and FS (24B slice), marks vs_template_stale lazily. */
   VkDescriptorSet pair[2] = {
      hk_descriptor_set_to_handle(&f.set0_b),
      hk_descriptor_set_to_handle(&f.set1_a),
   };
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 0, 2, pair, 0,
                            NULL);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(fast->last_vs_program != vs_prog0);
   CHECK(fast->vs_template_stale);
   /* Confirm cached VS loader_ranges now references set0_b's UBO address. */
   bool saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   /* 4. Push-constant update after skipped-root rebind uploads a fresh clean
    * gfx->root once; the following push-constant update takes bypass and runs
    * lazy hk_agx3_fast_sync_vs_template(), preserving set0_b's UBO address. */
   const uint32_t pc1[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc1), pc1);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK(gfx->root != root0 && fast->root == gfx->root);
   CHECK(fast->vs_template_stale);

   const uint32_t pc2[5] = {6, 7, 8, 9, 10};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!fast->vs_template_stale);
   CHECK(desc->root_change.bypass_launched);
   saw_set0_b_ubo = false;
   for (unsigned i = 0; i < ARRAY_SIZE(gfx->g17p_ioto[0].loader_ranges); ++i) {
      if (gfx->g17p_ioto[0].loader_ranges[i].address == UINT64_C(0x40002000))
         saw_set0_b_ubo = true;
   }
   CHECK(saw_set0_b_ubo);

   fixture_fini(&f);
   printf("PASS test_fs_only_sets_rebind_and_zero_root_upload\n");
}

static void
test_preamble_vs_descbuf_and_full_obj_rebind(void)
{
   struct test_fixture f;
   fixture_init(&f, true);
   bind_initial_and_arm(&f, true);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;

   /* Preamble-using VS must now arm direct_draw_fast + desc_rebind_ready. */
   CHECK(fast->valid && fast->desc_rebind_ready);

   const uint64_t root0 = gfx->root;
   const uint64_t root_uploads0 = cmd->state.upload_stats.root_uploads;

   /* 1. Descriptor-buffer offset rebind: both VS and FS share one 24B
    * sets-only slice with zero full-root upload and promote VS to an
    * independent loader on first split. */
   uint32_t bidxs[2] = {0, 0};
   VkDeviceSize offs1[2] = {0x40, 0x140};
   VkSetDescriptorBufferOffsetsInfoEXT oi = {
      .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&f.pl),
      .firstSet = 0,
      .setCount = 2,
      .pBufferIndices = bidxs,
      .pOffsets = offs1,
   };
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t main_before = cmd->uploader.main.offset;
   uint8_t *vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0);
   CHECK(gfx->root == root0);
   CHECK(cmd->uploader.main.offset - align(main_before, 8) == 24);
   uint64_t uploaded_sets[3];
   memcpy(uploaded_sets, f.main_map + align(main_before, 8),
          sizeof(uploaded_sets));
   CHECK(uploaded_sets[0] == root0);
   CHECK(uploaded_sets[1] == UINT64_C(0x31000040));
   CHECK(uploaded_sets[2] == UINT64_C(0x31000140));
   CHECK(desc->root_change.desc_rebind_launched);

   /* 2. Simultaneous VB + IB + desc-buffer + push-constant rebind uploads
    * gfx->root once, clears HK_DIRTY_VB, updates IB, and cleans root_change. */
   const struct hk_addr_range vb1 = {.addr = UINT64_C(0x70010000), .range = 512};
   const struct hk_addr_range ib1 = {.addr = UINT64_C(0x10002000), .range = 256};
   hk_cmd_bind_vertex_buffer(cmd, 0, vb1);
   gfx->index.buffer = ib1;
   VkDeviceSize offs2[2] = {0x80, 0x180};
   oi.pOffsets = offs2;
   hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &oi);
   const uint32_t pc[5] = {11, 22, 33, 44, 55};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   vdm_before = f.cs.current;
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 6, 1, 2, 0, 0));
   CHECK((uint8_t *)f.cs.current - vdm_before ==
         AGX_VDM_PPP_STATE_CORE_LENGTH + AGX_VDM_STATE_UPDATE_LENGTH + 28);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads0 + 1);
   CHECK(!hk_root_dirty(desc));
   CHECK((gfx->dirty & HK_DIRTY_VB) == 0);
   CHECK(desc->root.draw.attrib_base[0] == vb1.addr);
   CHECK(fast->index_buffer.addr == ib1.addr);
   CHECK(fast->root == gfx->root && gfx->root != root0);

   fixture_fini(&f);
   printf("PASS test_preamble_vs_descbuf_and_full_obj_rebind\n");
}

static void
test_declines_and_guardrails(void)
{
   struct test_fixture f;
   fixture_init(&f, false);
   bind_initial_and_arm(&f, false);

   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct hk_shader *hw_vs = &f.vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f.fs_api->variants[0];

   struct agx_draw draw = {
      .indexed = true,
      .index_size = AGX_INDEX_SIZE_U16,
      .index_buffer = gfx->index.buffer.addr,
      .index_buffer_range_B = gfx->index.buffer.range,
   };

   /* Arm declines desc_rebind_ready on combined samplers, VS image reads,
    * gen1_fragment_rq, and local_read_nir. */
   fs->info.agx3_combined_sampler_valid = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->info.agx3_combined_sampler_valid = false;

   hw_vs->info.reads_images = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   hw_vs->info.reads_images = false;

   fs->info.agx3_gen1_fragment_rq = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->info.agx3_gen1_fragment_rq = false;

   fs->local_read_nir = (void *)0x1;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && !fast->desc_rebind_ready);
   fs->local_read_nir = NULL;

   /* Hoist-requested / hoisted preamble declines arming direct_draw_fast. */
   gfx->g17p_hoist_preamble_requested = true;
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);
   gfx->g17p_hoist_preamble_requested = false;

   /* Re-arm cleanly. */
   hk_agx3_arm_direct_draw_fast(cmd, &f.cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && fast->desc_rebind_ready);

   /* Pending push descriptors decline desc rebind. */
   VkDescriptorSet s1b = hk_descriptor_set_to_handle(&f.set1_b);
   hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f.pl), 1, 1, &s1b, 0,
                            NULL);
   desc->push_dirty = BITFIELD_BIT(0);
   uint8_t *vdm_before = f.cs.current;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   desc->push_dirty = 0;

   /* patch_draw_params alongside desc_rebind declines cleanly. */
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   gfx->g17p_draw_params_host_valid = true;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 5, 0));
   CHECK(f.cs.current == vdm_before);

   /* uses_base_param with invalid host draw_params declines even with base=0. */
   gfx->g17p_draw_params_host_valid = false;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   fast->uses_base_param = false;

   /* Insufficient CS space declines without advancing VDM cursor. */
   uint8_t *saved_end = f.cs.end;
   f.cs.end = f.cs.current + 32;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   f.cs.end = saved_end;

   /* Clean up the set rebind, then verify bypass uploader.main exhaustion
    * declines instead of falling through into desc_rebind. */
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   const uint32_t pc[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
   CHECK(hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(!hk_root_dirty(desc));

   const uint32_t pc2[5] = {2, 3, 4, 5, 6};
   hk_CmdPushConstants(hk_cmd_buffer_to_handle(cmd),
                       vk_pipeline_layout_to_handle(&f.pl),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc2), pc2);
   const uint32_t saved_main_off = cmd->uploader.main.offset;
   const uint64_t root_uploads_before = cmd->state.upload_stats.root_uploads;
   vdm_before = f.cs.current;
   cmd->uploader.main.offset = cmd->uploader.main.capacity;
   CHECK(!hk_agx3_try_fast_direct_draw_indexed(cmd, 3, 1, 0, 0, 0));
   CHECK(f.cs.current == vdm_before);
   CHECK(cmd->state.upload_stats.root_uploads == root_uploads_before);
   cmd->uploader.main.offset = saved_main_off;

   fixture_fini(&f);
   printf("PASS test_declines_and_guardrails\n");
}

int
main(void)
{
   test_fs_only_sets_rebind_and_zero_root_upload();
   test_preamble_vs_descbuf_and_full_obj_rebind();
   test_declines_and_guardrails();
   return 0;
}
