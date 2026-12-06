/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify:
 * 1. HK_G17P_LAUNCH_SLOTS == 32 and FS+VS launch slot hashing avoids
 *    self-eviction when multiple hardware VS variants share one fragment shader.
 * 2. hk_cmd_invalidate_graphics_state() preserves self-validating shader-keyed
 *    memos (g17p_launch[], g17p_ioto[].admit, vb_format_memo[]) plus render
 *    pass and active query state across vkCmdExecuteCommands, while strictly
 *    invalidating all bound pipeline/descriptor/VB/index/dynamic/draw caches,
 *    and keeping g17p_gfx_caches_used armed so command-buffer reset still
 *    clears the surviving entries.
 * 3. hk_xfer_check_draw_slow() and hk_xfer_match_descriptors() early-exit once
 *    best reaches cmd->sync.xfer_latest_cs.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_chip_caps.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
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

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
}

static void
fixture_fini(struct fixture *f)
{
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
}

/* 1. Verify HK_G17P_LAUNCH_SLOTS == 32 and VS-mixed FS slot distribution. */
static void
test_launch_slot_hash_distribution(void)
{
   static_assert(HK_G17P_LAUNCH_SLOTS == 32, "expected 32 launch slots");

   /* One shared linked FS paired with 16 distinct hardware VS variants across
    * common allocation strides must spread across distinct slots instead of
    * colliding onto 1 slot. */
   const struct hk_linked_shader *shared_fs =
      (const struct hk_linked_shader *)(uintptr_t)0x7f1234001000ULL;

   const uintptr_t strides[] = {
      sizeof(struct hk_shader),
      64,
      256,
      4096,
   };
   for (unsigned s = 0; s < ARRAY_SIZE(strides); ++s) {
      uint32_t seen = 0;
      for (unsigned i = 0; i < 16; ++i) {
         const struct hk_shader *vs =
            (const struct hk_shader *)(uintptr_t)(0x7f5500000000ULL +
                                                  i * strides[s]);
         const unsigned slot = hk_g17p_launch_slot_index(shared_fs, vs);
         assert(slot < HK_G17P_LAUNCH_SLOTS);
         seen |= BITFIELD_BIT(slot);
      }
      /* At least 10 distinct slots out of 16 draws with the same FS! */
      assert(util_bitcount(seen) >= 10);
   }

   /* VS stage (hw_vs == NULL): 16 distinct linked_vs pointers also spread well. */
   uint32_t vs_seen = 0;
   for (unsigned i = 0; i < 16; ++i) {
      const struct hk_linked_shader *lvs =
         (const struct hk_linked_shader *)(uintptr_t)(0x7f8800000000ULL +
                                                      i * 192ULL);
      const unsigned slot = hk_g17p_launch_slot_index(lvs, NULL);
      assert(slot < HK_G17P_LAUNCH_SLOTS);
      vs_seen |= BITFIELD_BIT(slot);
   }
   assert(util_bitcount(vs_seen) >= 10);

   printf("PASS test_launch_slot_hash_distribution\n");
}

/* 2. Verify secondary-CB invalidation preserves ONLY self-validating memos
 *    (g17p_launch, g17p_ioto.admit, vb_format_memo) + render pass + active
 *    queries, invalidates every bound graphics state & draw cache, and full
 *    command-buffer reset still wipes the surviving launch/admit entries. */
static void
test_secondary_cb_invalidation_preservation(void)
{
   struct fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   cmd->used_gfx = true;
   cmd->g17p_gfx_caches_used = true;

   /* Active render pass & active queries (must survive). */
   gfx->render.color_att_count = 2;
   gfx->render.tilebuffer.nr_samples = 4;
   gfx->descriptors.root.draw.pipeline_stats = 0x11110000ULL;
   gfx->descriptors.root.draw.pipeline_stats_flags =
      VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
   gfx->descriptors.root.mesh_prims_query = 0x22220000ULL;
   gfx->xfb_query[1] = 0x33330000ULL;
   gfx->prims_generated_query[2] = 0x44440000ULL;
   gfx->occlusion.mode = AGX_VISIBILITY_MODE_COUNTING;
   gfx->occlusion.index = 7;
   gfx->occlusion.pending_pool = (struct hk_query_pool *)(uintptr_t)0x55550000ULL;
   gfx->occlusion.pending_query = 3;

   /* Bound pipeline, shader, descriptor, VB, index, XFB, dynamic state
    * (ALL must be cleared/invalidated). */
   memset(&gfx->mesh_spill, 0xaa, sizeof(gfx->mesh_spill));
   gfx->shaders_write_memory = true;
   gfx->descriptors.sets[0] = (struct hk_descriptor_set *)(uintptr_t)0xbbb00000ULL;
   gfx->descriptors.root.sets[0] = 0xccc00000ULL;
   gfx->descriptors.root.push[0] = 0x5au;
   gfx->descriptors.push_written_dwords = 1;
   gfx->descriptors.dynamic_buffer_end = 2;
   gfx->descriptors.root.dynamic_buffers[0].base_addr = 0xddd00000ULL;
   gfx->root = 0xeee00000ULL;
   gfx->root_cpu = (const struct hk_root_descriptor_table *)(uintptr_t)0x1000;
   gfx->fs_root = 0xfff00000ULL;
   gfx->root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x2000;
   gfx->fs_root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x3000;
   gfx->shaders[MESA_SHADER_VERTEX] =
      (struct hk_api_shader *)(uintptr_t)0x4000;
   gfx->linked[MESA_SHADER_FRAGMENT] =
      (struct hk_linked_shader *)(uintptr_t)0x5000;
   gfx->mesh_fs = (struct hk_api_shader *)(uintptr_t)0x6000;
   gfx->fbl_fs = (struct hk_api_shader *)(uintptr_t)0x7000;
   gfx->vb[0] = (struct hk_addr_range){ .addr = 0x80000, .range = 4096 };
   gfx->bound_vb_mask = BITFIELD_BIT(0);
   gfx->index.buffer = (struct hk_addr_range){ .addr = 0x90000, .range = 512 };
   gfx->xfb_enabled = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->provoking = 2;
   gfx->generate_primitive_id = true;
   gfx->tess.out_draws = 0x99900000ULL;
   gfx->mesh.grid = 0x88800000ULL;
   gfx->_dynamic_vi.bindings_valid = 0x3;
   gfx->_dynamic_sl.per_pixel = 4;
   cmd->vk.last_graphics_pipeline =
      (const struct vk_pipeline *)(uintptr_t)0xdeadbeefULL;

   /* Non-shader-keyed draw caches (ALL must be invalidated). */
   gfx->g17p_ioto[0].loader = (const struct hk_g17p_gfx_loader *)(uintptr_t)0x1110;
   gfx->g17p_ioto[0].inline_push_loader =
      (const struct hk_g17p_inline_push_loader *)(uintptr_t)0x1120;
   gfx->g17p_ioto[0].loader_linked =
      (const struct hk_linked_shader *)(uintptr_t)0x1130;
   gfx->g17p_ioto[0].loader_program = 0x1140000ULL;
   gfx->g17p_ioto[1].loader_program = 0x1150000ULL;
   hk_g17p_combined_sampler_set_valid(gfx, 5, true);
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_vdm_update_memo.valid = true;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_fs.valid = true;
   gfx->fast_link_fs.color_written = 0xf;
   gfx->fast_link_fs.app_color_written = 0x3;
   gfx->g17p_spilled_rt_descs.valid = true;
   gfx->direct_draw_fast.valid = true;
   gfx->direct_draw_fast.unsupported_linked_vs =
      (const struct hk_linked_shader *)(uintptr_t)0x2220;
   cmd->sync.xfer_clean.desc_valid = true;
   cmd->sync.xfer_clean.vb_valid = true;
   cmd->sync.xfer_clean.index_valid = true;

   /* Self-validating shader-keyed / pure memos (MUST survive invalidation). */
   const struct hk_shader *vs_tag = (const struct hk_shader *)(uintptr_t)0x30000;
   const struct hk_linked_shader *vs_linked =
      (const struct hk_linked_shader *)(uintptr_t)0x31000;
   const struct hk_shader *fs_tag = (const struct hk_shader *)(uintptr_t)0x40000;
   const struct hk_linked_shader *fs_linked =
      (const struct hk_linked_shader *)(uintptr_t)0x41000;
   const unsigned vs_slot = hk_g17p_launch_slot_index(vs_linked, NULL);
   const unsigned fs_slot = hk_g17p_launch_slot_index(fs_linked, vs_tag);

   hk_g17p_launch_slot_set_valid(gfx, 0, vs_slot, true);
   gfx->g17p_launch[0][vs_slot].s = vs_tag;
   gfx->g17p_launch[0][vs_slot].linked = vs_linked;
   hk_g17p_launch_slot_set_valid(gfx, 1, fs_slot, true);
   gfx->g17p_launch[1][fs_slot].s = fs_tag;
   gfx->g17p_launch[1][fs_slot].linked = fs_linked;
   gfx->g17p_launch[1][fs_slot].hw_vs = vs_tag;

   gfx->g17p_ioto[0].admit.s = vs_tag;
   gfx->g17p_ioto[0].admit.linked = vs_linked;
   gfx->g17p_ioto[1].admit.s = fs_tag;
   gfx->g17p_ioto[1].admit.linked = fs_linked;
   gfx->g17p_ioto[1].admit.hw_vs = vs_tag;
   gfx->vb_format_memo[0].vk_format = VK_FORMAT_R32G32B32_SFLOAT;
   gfx->vb_format_memo[0].format = PIPE_FORMAT_R32G32B32_FLOAT;

   hk_cmd_invalidate_graphics_state(cmd);

   /* Preserved: render pass, active queries, self-validating memos. */
   assert(gfx->render.color_att_count == 2);
   assert(gfx->render.tilebuffer.nr_samples == 4);
   assert(gfx->descriptors.root.draw.pipeline_stats == 0x11110000ULL);
   assert(gfx->descriptors.root.draw.pipeline_stats_flags ==
          VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
   assert(gfx->descriptors.root.mesh_prims_query == 0x22220000ULL);
   assert(gfx->xfb_query[1] == 0x33330000ULL);
   assert(gfx->prims_generated_query[2] == 0x44440000ULL);
   assert(gfx->occlusion.mode == AGX_VISIBILITY_MODE_COUNTING);
   assert(gfx->occlusion.index == 7);
   assert(gfx->occlusion.pending_pool ==
          (struct hk_query_pool *)(uintptr_t)0x55550000ULL);
   assert(gfx->occlusion.pending_query == 3);

   assert(cmd->g17p_gfx_caches_used);
   assert(hk_g17p_launch_slot_valid(gfx, 0, vs_slot));
   assert(gfx->g17p_launch[0][vs_slot].s == vs_tag);
   assert(gfx->g17p_launch[0][vs_slot].linked == vs_linked);
   assert(hk_g17p_launch_slot_valid(gfx, 1, fs_slot));
   assert(gfx->g17p_launch[1][fs_slot].s == fs_tag);
   assert(gfx->g17p_launch[1][fs_slot].linked == fs_linked);
   assert(gfx->g17p_launch[1][fs_slot].hw_vs == vs_tag);
   assert(gfx->g17p_ioto[0].admit.s == vs_tag &&
          gfx->g17p_ioto[0].admit.linked == vs_linked);
   assert(gfx->g17p_ioto[1].admit.s == fs_tag &&
          gfx->g17p_ioto[1].admit.linked == fs_linked &&
          gfx->g17p_ioto[1].admit.hw_vs == vs_tag);
   assert(gfx->vb_format_memo[0].vk_format == VK_FORMAT_R32G32B32_SFLOAT);

   /* Strictly invalidated: all bound pipeline, descriptor, dynamic, draw caches. */
   const struct agx_mesh_spill_root zero_mesh_spill = {0};
   assert(memcmp(&gfx->mesh_spill, &zero_mesh_spill, sizeof(gfx->mesh_spill)) == 0);
   assert(!gfx->shaders_write_memory);
   assert(gfx->descriptors.sets[0] == NULL);
   assert(gfx->descriptors.root.sets[0] == 0);
   assert(gfx->descriptors.root.push[0] == 0);
   assert(gfx->descriptors.root.dynamic_buffers[0].base_addr == 0);
   assert(gfx->root == 0 && gfx->root_cpu == NULL && gfx->fs_root == 0);
   assert(gfx->root_fragment_snapshot_cpu == NULL &&
          gfx->fs_root_fragment_snapshot_cpu == NULL);
   assert(gfx->shaders[MESA_SHADER_VERTEX] == NULL);
   assert(gfx->linked[MESA_SHADER_FRAGMENT] == NULL);
   assert(gfx->mesh_fs == NULL && gfx->fbl_fs == NULL);
   assert(gfx->bound_vb_mask == 0 && gfx->vb[0].range == 0);
   assert(gfx->index.buffer.range == 0 && !gfx->xfb_enabled);
   assert(!gfx->generate_primitive_id && gfx->tess.out_draws == 0 &&
          gfx->mesh.grid == 0);
   assert(gfx->_dynamic_vi.bindings_valid == 0 &&
          gfx->_dynamic_sl.per_pixel == 0);
   assert(cmd->vk.last_graphics_pipeline == NULL);

   assert(gfx->g17p_ioto[0].loader == NULL &&
          gfx->g17p_ioto[0].inline_push_loader == NULL &&
          gfx->g17p_ioto[0].loader_linked == NULL &&
          gfx->g17p_ioto[0].loader_program == 0 &&
          gfx->g17p_ioto[1].loader_program == 0);
   assert(!hk_g17p_combined_sampler_valid(gfx, 5));
   assert(gfx->g17p_combined_sampler_valid_mask == 0);
   assert(!gfx->g17p_bind_tail.valid &&
          !gfx->g17p_bind_tail.fs_record_in_tail_valid);
   assert(!gfx->g17p_bind_tail_memo.valid &&
          !gfx->g17p_bind_tail_memo.viewport_valid);
   assert(!gfx->g17p_vdm_update_memo.valid);
   assert(!gfx->fast_link_vs.valid && !gfx->fast_link_fs.valid &&
          gfx->fast_link_fs.color_written == 0 &&
          gfx->fast_link_fs.app_color_written == 0);
   assert(!gfx->g17p_spilled_rt_descs.valid);
   assert(!gfx->direct_draw_fast.valid &&
          gfx->direct_draw_fast.unsupported_linked_vs == NULL);
   assert(!cmd->sync.xfer_clean.desc_valid && !cmd->sync.xfer_clean.vb_valid &&
          !cmd->sync.xfer_clean.index_valid);

   /* Full command-buffer reset MUST still clear surviving launch & admit tags. */
   hk_reset_cmd_buffer_quiesced(cmd, 0, true);
   assert(!cmd->g17p_gfx_caches_used);
   assert(!hk_g17p_launch_slot_valid(gfx, 0, vs_slot));
   assert(!hk_g17p_launch_slot_valid(gfx, 1, fs_slot));
   assert(gfx->g17p_launch_valid_mask[0] == 0 &&
          gfx->g17p_launch_valid_mask[1] == 0);
   assert(gfx->g17p_combined_sampler_valid_mask == 0);
   assert(gfx->g17p_ioto[0].admit.s == NULL &&
          gfx->g17p_ioto[1].admit.s == NULL);
   assert(gfx->vb_format_memo[0].vk_format == VK_FORMAT_R32G32B32_SFLOAT);

   fixture_fini(&f);
   printf("PASS test_secondary_cb_invalidation_preservation\n");
}

/* 3. Verify hk_xfer_check_draw_slow() early-exits when best == xfer_latest_cs
 *    without redundantly walking descriptors. */
static void
test_xfer_draw_early_exit(void)
{
   struct fixture f;
   fixture_init(&f);
   f.dev.dev.debug |= AGX_DBG_PERF;
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* Note an xfer_any write (latest == xfer_any): hk_xfer_check_draw_slow()
    * must order immediately without walking descriptors (xfer_desc_walks == 0). */
   struct hk_cs xfer_cs = {
      .type = HK_CS_CDM,
      .sync.seq = 1,
   };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x500000,
      .hi = 0x501000,
      .valid = true,
      .device_address = true,
   };
   hk_sync_note_xfer_write(cmd, &xfer_cs);
   assert(cmd->sync.xfer_any == &xfer_cs &&
          cmd->sync.xfer_latest_cs == &xfer_cs);

   hk_xfer_check_draw_slow(cmd, 0, 0);
   assert(cmd->state.upload_stats.xfer_desc_walks == 0);
   assert(cmd->sync.xfer_any == NULL && cmd->sync.xfer_latest_cs == NULL);

   /* Note two transfer writes, bind a set with a UBO hitting the latest write
    * at set 0 followed by a malformed/oversized set 1 layout that would force
    * match_all if visited: early-exit on best == latest skips set 1 cleanly. */
   struct hk_cs xfer1 = { .type = HK_CS_CDM, .sync.seq = 2 };
   struct hk_cs xfer2 = { .type = HK_CS_CDM, .sync.seq = 3 };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x100000, .hi = 0x101000, .valid = true, .device_address = false,
   };
   hk_sync_note_xfer_write(cmd, &xfer1);
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x200000, .hi = 0x201000, .valid = true, .device_address = false,
   };
   hk_sync_note_xfer_write(cmd, &xfer2);
   assert(cmd->sync.xfer_latest_cs == &xfer2);

   struct hk_buffer_address set0_buf = { .base_addr = 0x200100, .size = 64 };
   struct hk_descriptor_set_layout *layout0 =
      calloc(1, sizeof(*layout0) + sizeof(layout0->binding[0]));
   assert(layout0);
   layout0->descriptor_generation = 9;
   layout0->binding_count = 1;
   layout0->binding[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   layout0->binding[0].array_size = 1;
   layout0->binding[0].stride = sizeof(set0_buf);
   layout0->binding[0].offset = 0;

   struct hk_descriptor_set set0 = {
      .layout = layout0,
      .mapped_ptr = &set0_buf,
      .size = sizeof(set0_buf),
   };
   /* Set 1 has NULL layout: would crash if hk_xfer_match_descriptors() failed
    * to early-exit after set 0 matched xfer_latest_cs. */
   struct hk_descriptor_set set1 = {
      .layout = NULL,
      .mapped_ptr = NULL,
      .size = 0,
   };
   cmd->state.gfx.descriptors.sets[0] = &set0;
   cmd->state.gfx.descriptors.sets[1] = &set1;
   cmd->state.gfx.descriptors.non_push_generation = 1;

   hk_xfer_check_draw_slow(cmd, 0, 0);
   assert(cmd->state.upload_stats.xfer_desc_walks == 1);
   assert(cmd->sync.xfer_write_count == 0 && cmd->sync.xfer_latest_cs == NULL);

   free(layout0);
   fixture_fini(&f);
   printf("PASS test_xfer_draw_early_exit\n");
}

int
main(void)
{
   test_launch_slot_hash_distribution();
   test_secondary_cb_invalidation_preservation();
   test_xfer_draw_early_exit();
   return 0;
}
