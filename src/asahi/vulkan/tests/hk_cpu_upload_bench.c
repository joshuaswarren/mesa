/* SPDX-License-Identifier: MIT
 * Host-only command-recording microbenchmark. No Vulkan device is created and
 * nothing is submitted. The real descriptor-bind and upload paths run against
 * preallocated command-buffer storage. Run with ASAHI_MESA_DEBUG=perf.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "asahi/lib/agx_hal200_draw_state.h"
#include "asahi/lib/agx_ppp_hal200_graphics_core.h"
#include "asahi/lib/agx_vdm_hal200_direct_draw_core.h"
#include "asahi/lib/agx_vdm_ppp_state_core.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"

#define CHECK(c) do { if (!(c)) { \
   fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #c); \
   exit(EXIT_FAILURE); } } while (0)

struct fixture {
   struct hk_cmd_buffer cmd;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct vk_pipeline_layout layout;
   struct hk_descriptor_set_layout set_layout;
   /* hk_descriptor_set ends in a dynamic-buffer array. */
   struct hk_descriptor_set *set;
   struct hk_shader vs, fs;
   struct hk_api_shader *vs_api, *fs_api;
   uint8_t constants[128];
   void *main_map, *root_map;
};

static void
reset(struct fixture *f)
{
   memset(&f->cmd.state, 0, sizeof(f->cmd.state));
   if (f->cmd.used_group_count_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(f->cmd.group_count_cache); ++i)
         f->cmd.group_count_cache[i].valid = 0;
      f->cmd.used_group_count_cache = false;
   }
   if (f->cmd.used_draw_params_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(f->cmd.draw_params_cache); ++i)
         f->cmd.draw_params_cache[i].valid = 0;
      f->cmd.used_draw_params_cache = false;
   }
   if (f->cmd.used_draw_id_cache) {
      for (unsigned i = 0; i < ARRAY_SIZE(f->cmd.draw_id_cache); ++i)
         f->cmd.draw_id_cache[i].valid = 0;
      f->cmd.used_draw_id_cache = false;
   }
   f->cmd.uploader.main.offset = f->cmd.uploader.root.offset = 0;
   f->cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = f->vs_api;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
}

static struct fixture *
fixture(void)
{
   struct fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   f->main_map = calloc(1, HK_CMD_BO_SIZE);
   f->root_map = calloc(1, HK_CMD_BO_SIZE);
   f->set = calloc(1, sizeof(*f->set) + sizeof(f->set->dynamic_buffers[0]));
   CHECK(f->main_map && f->root_map && f->set);
   f->pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.debug = AGX_DBG_PERF;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   list_inithead(&f->cmd.uploader.main.bos);
   f->cmd.uploader.main.map = f->main_map;
   f->cmd.uploader.main.base = 0x100000;
   f->cmd.uploader.main.capacity = HK_CMD_BO_SIZE;
   f->cmd.uploader.main.cpu_cached = true;
   list_inithead(&f->cmd.uploader.root.bos);
   f->cmd.uploader.root.map = f->root_map;
   f->cmd.uploader.root.base = 0x200000;
   f->cmd.uploader.root.capacity = HK_CMD_BO_SIZE;
   f->cmd.uploader.root.cpu_cached = true;
   f->layout.base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
   f->set_layout.vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   f->set_layout.vk.dynamic_descriptor_count = 1;
   f->layout.set_layouts[0] = &f->set_layout.vk;
   f->set->base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
   f->set->layout = &f->set_layout;
   f->set->addr = 0x300000;
   f->set->size = 64;
   f->set->dynamic_buffers[0].base_addr = 0x400000;
   f->set->dynamic_buffers[0].size = 4096;
   f->vs.data_ptr = f->fs.data_ptr = f->constants;
   f->vs.data_size = f->fs.data_size = sizeof(f->constants);
   f->vs.constant_data_id = 1;
   f->fs.constant_data_id = 2;
   f->vs_api = calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, false));
   f->fs_api = calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, false));
   CHECK(f->vs_api && f->fs_api);
   f->vs_api->vk.stage = MESA_SHADER_VERTEX;
   f->fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   f->vs_api->variants[HK_VS_VARIANT_HW].compiled = true;
   f->fs_api->variants[0].compiled = true;
   reset(f);
   CHECK(16 * sizeof(struct hk_root_descriptor_table) <= HK_CMD_BO_SIZE);
   return f;
}

static void
bind(struct fixture *f, uint32_t offset, VkShaderStageFlags stages)
{
   VkDescriptorSet set = hk_descriptor_set_to_handle(f->set);
   VkBindDescriptorSetsInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = stages,
      .layout = vk_pipeline_layout_to_handle(&f->layout),
      .descriptorSetCount = 1,
      .pDescriptorSets = &set,
      .dynamicOffsetCount = 1,
      .pDynamicOffsets = &offset,
   };
   hk_CmdBindDescriptorSets2KHR(hk_cmd_buffer_to_handle(&f->cmd), &info);
}

static void push_descriptor_and_msaa_correctness(struct fixture *f);

static void
correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT);
   CHECK(cmd->state.gfx.descriptors.root.dynamic_buffers[0].base_addr == 0x400010);
   CHECK(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr == 0x400010);
   uint64_t root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root);
   uint8_t old[sizeof(struct hk_root_descriptor_table)];
   memcpy(old, f->root_map, sizeof(old));
   bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(cmd->state.gfx.descriptors.root.dynamic_buffers[0].base_addr == 0x400020);
   CHECK(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr == 0x400010);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != root);
   CHECK(memcmp(old, f->root_map, sizeof(old)) == 0);
   /* Pure dynamic-offset rebind marks only HK_ROOT_DIRTY_DYNBUF and keeps
    * non_dynbuf_generation stable; changing set/layout advances it. */
   {
      struct hk_descriptor_state *gd = &cmd->state.gfx.descriptors;
      hk_root_mark_clean(gd);
      const uint64_t g0 = gd->generation;
      const uint64_t np0 = gd->non_push_generation;
      const uint64_t nd0 = gd->non_dynbuf_generation;
      bind(f, 64, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(gd->generation == g0 + 1);
      CHECK(gd->non_push_generation == np0 + 1);
      CHECK(gd->non_dynbuf_generation == nd0);
      CHECK(hk_root_bypass_dirty(gd));
      CHECK(gd->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(0));
      /* Identical rebind is a no-op and preserves state. */
      bind(f, 64, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(gd->generation == g0 + 1 && gd->non_dynbuf_generation == nd0);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(gd->non_dynbuf_generation == nd0);
   }
   /* Switching from push descriptors back to the same set is a real bind. */
   cmd->state.gfx.descriptors.push_active = 1;
   cmd->state.gfx.descriptors.root.sets[0] = 0x500000;
   {
      const uint64_t nd_before = cmd->state.gfx.descriptors.non_dynbuf_generation;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(cmd->state.gfx.descriptors.non_dynbuf_generation == nd_before + 1);
      CHECK(!hk_root_bypass_dirty(&cmd->state.gfx.descriptors));
   }
   CHECK(!cmd->state.gfx.descriptors.push_active);
   CHECK(cmd->state.gfx.descriptors.root.sets[0] == f->set->addr);
   /* An identical set with changed dynamic-layout indexing is a real change. */
   f->layout.dynamic_descriptor_offset[0] = 1;
   {
      const uint64_t nd_before = cmd->state.gfx.descriptors.non_dynbuf_generation;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(cmd->state.gfx.descriptors.non_dynbuf_generation == nd_before + 1);
   }
   CHECK(cmd->state.gfx.descriptors.root.set_dynamic_buffer_start[0] == 1);
   CHECK(cmd->state.gfx.descriptors.root.dynamic_buffers[1].base_addr == 0x400020);
   f->layout.dynamic_descriptor_offset[0] = 0;
   hk_cmd_upload_draw_params(cmd, (uint32_t)-7, 3);
   uint64_t params = cmd->state.gfx.draw_params;
   const uint32_t *data = (uint32_t *)((uint8_t *)f->main_map + params - 0x100000);
   CHECK(data[0] == (uint32_t)-7 && data[1] == 3);
   /* Indirect parameters are read at execution time; never compare GPU data. */
   cmd->state.gfx.draw_params = 0x600000;
   cmd->state.gfx.g17p_draw_params_host_valid = false;
   hk_cmd_upload_draw_params(cmd, (uint32_t)-7, 3);
   CHECK(cmd->state.gfx.draw_params != 0x600000);
   hk_cmd_upload_draw_params(cmd, 9, 4);
   CHECK(data[0] == (uint32_t)-7 && data[1] == 3);
   hk_cmd_upload_draw_id(cmd, 65535);
   const uint32_t *id = (uint32_t *)((uint8_t *)f->main_map +
                                    cmd->state.gfx.draw_id_ptr - 0x100000);
   CHECK(*id == 65535);
   hk_cmd_upload_draw_id(cmd, 0);
   CHECK(*id == 65535);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   reset(f);
   push_descriptor_and_msaa_correctness(f);
}

static void
descriptor_rebind_invalidation(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);

   reset(f);
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);

   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   const uint64_t generation = desc->generation;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == generation);
   CHECK(!hk_root_dirty(desc) && !desc->sets_dirty);

   p_atomic_inc(&f->set->update_seq);
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == generation + 1);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   CHECK(desc->sets_dirty == BITFIELD_BIT(0));

   /* A new fragment program using CPU-decoded samplers requires the
    * conservative path for update-after-bind even on an identical bind. */
   struct hk_api_shader *fs =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, false));
   CHECK(fs);
   fs->vk.stage = MESA_SHADER_FRAGMENT;
   fs->variants[0].compiled = true;
   fs->variants[0].info.agx3_combined_sampler_valid = true;
   fs->any_variant_combined_sampler = true;
   hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_FRAGMENT, fs);
   /* Rebind through NULL -> UAB set so uab_sets_mask reflects the layout. */
   const VkDescriptorSet null_set = VK_NULL_HANDLE;
   hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                            &null_set, 0, NULL);
   CHECK(desc->bound_sets_mask == 0 && desc->uab_sets_mask == 0);
   f->set_layout.has_update_after_bind = true;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->bound_sets_mask == BITFIELD_BIT(0) &&
         desc->uab_sets_mask == BITFIELD_BIT(0));
   const uint64_t uab_gen = desc->generation;
   hk_root_mark_clean(desc);
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == uab_gen + 1);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                            &null_set, 0, NULL);
   f->set_layout.has_update_after_bind = false;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->bound_sets_mask == BITFIELD_BIT(0) && desc->uab_sets_mask == 0);

   /* Direct hk_CmdBindDescriptorSets fast-path dynamic-offset rebind,
    * compute bind point, and meta save/restore of bound_sets_mask/uab_sets_mask. */
   {
      const VkDescriptorSet set_h = hk_descriptor_set_to_handle(f->set);
      uint32_t dyn_off = 48;
      hk_root_mark_clean(desc);
      const uint64_t nd_before = desc->non_dynbuf_generation;
      const uint64_t gen_before = desc->generation;
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &set_h, 1, &dyn_off);
      CHECK(desc->bound_sets_mask == BITFIELD_BIT(0));
      CHECK(desc->uab_sets_mask == 0);
      CHECK(desc->dynbuf_valid_mask == BITFIELD_BIT(0));
      CHECK(desc->root.dynamic_buffers[0].base_addr == 0x400030);
      CHECK(desc->root.dynamic_buffers[0].size == f->set->dynamic_buffers[0].size);
      CHECK(desc->non_dynbuf_generation == nd_before);
      CHECK(desc->generation == gen_before + 1);
      CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_DYNBUF);
      CHECK(desc->root_change.dynbuf_dirty_mask == BITFIELD64_BIT(0));

      /* Identical direct rebind is a true no-op. */
      hk_root_mark_clean(desc);
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &set_h, 1, &dyn_off);
      CHECK(!hk_root_dirty(desc));
      CHECK(desc->generation == gen_before + 1);

      /* If another layout clobbered root.dynamic_buffers[0] (clearing
       * dynbuf_valid_mask bit 0), rebinding the same set restores size &
       * sparse_map_page on the slow path. */
      desc->dynbuf_valid_mask = 0;
      desc->root.dynamic_buffers[0].size = 0x1234;
      desc->root.dynamic_buffers[0].sparse_map_page = 99;
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &set_h, 1, &dyn_off);
      CHECK(desc->dynbuf_valid_mask == BITFIELD_BIT(0));
      CHECK(desc->root.dynamic_buffers[0].base_addr == 0x400030);
      CHECK(desc->root.dynamic_buffers[0].size == f->set->dynamic_buffers[0].size);
      CHECK(desc->root.dynamic_buffers[0].sparse_map_page ==
            f->set->dynamic_buffers[0].sparse_map_page);

      /* Compute bind point via direct hk_CmdBindDescriptorSets. */
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &set_h, 1, &dyn_off);
      CHECK(cmd->used_cs);
      CHECK(cmd->state.cs.descriptors.bound_sets_mask == BITFIELD_BIT(0));
      CHECK(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr ==
            0x400030);

      /* Meta save/restore preserves bound_sets_mask & uab_sets_mask. */
      struct hk_meta_save meta_save;
      hk_meta_begin(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      hk_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &null_set, 0, NULL);
      CHECK(desc->bound_sets_mask == 0);
      hk_meta_end(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(desc->bound_sets_mask == BITFIELD_BIT(0));
      CHECK(desc->uab_sets_mask == 0);
      CHECK(desc->sets[0] == f->set);
   }

   /* Replaying even an empty secondary invalidates previously bound state. */
   struct hk_cmd_buffer *secondary = calloc(1, sizeof(*secondary));
   CHECK(secondary);
   secondary->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   secondary->vk.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
   vk_cmd_queue_init(&secondary->vk.cmd_queue);
   const VkCommandBuffer secondary_cb = hk_cmd_buffer_to_handle(secondary);
   hk_CmdExecuteCommands(cb, 1, &secondary_cb);
   CHECK(desc->sets[0] == NULL && !cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT]);
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->sets[0] == f->set && desc->sets_dirty == BITFIELD_BIT(0));
   CHECK(desc->root.dynamic_buffers[0].base_addr == 0x400010);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_OTHER);
   vk_free_queue(&secondary->vk.cmd_queue);
   free(secondary);
   free(fs);
   reset(f);
}

static void
push_descriptor_and_msaa_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;

   /* Sample-variant fragment shaders retain descriptor roots when the bound
    * sample variant is published (ready) and neither it nor any ready sibling
    * uses CPU-decoded combined samplers. */
   {
      struct hk_api_shader *msaa_fs =
         calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 3));
      CHECK(msaa_fs);
      msaa_fs->vk.stage = MESA_SHADER_FRAGMENT;
      msaa_fs->g17p_sample_variants = 3;
      msaa_fs->variants[2].compiled = true; /* 4x MSAA variant only */
      CHECK(hk_fs_sample_variant_ready(msaa_fs, 2));
      CHECK(!hk_fs_sample_variant_ready(msaa_fs, 1));
      CHECK(!hk_fs_sample_variant_ready(msaa_fs, 3));
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = msaa_fs;
      cmd->vk.dynamic_graphics_state.ms.rasterization_samples = 4;

      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      uint64_t gen = desc->generation;
      hk_root_mark_clean(desc);
      desc->sets_dirty = 0;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen && !hk_root_dirty(desc) && !desc->sets_dirty);

      /* Bound 4x variant using CPU-decoded combined samplers retains only
       * while static non-UAB sets are unchanged, and fails closed otherwise. */
      msaa_fs->variants[2].info.agx3_combined_sampler_valid = true;
      msaa_fs->any_variant_combined_sampler = true;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen && !hk_root_dirty(desc));
      const VkDescriptorSet null_set = VK_NULL_HANDLE;
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &null_set, 0, NULL);
      f->set_layout.has_update_after_bind = true;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->uab_sets_mask == BITFIELD_BIT(0));
      gen = desc->generation;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &null_set, 0, NULL);
      f->set_layout.has_update_after_bind = false;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->uab_sets_mask == 0);
      msaa_fs->variants[2].info.agx3_combined_sampler_valid = false;
      msaa_fs->any_variant_combined_sampler = false;

      /* Published sibling 1x variant with combined samplers sets
       * any_variant_combined_sampler and gates on hk_descriptor_sets_unchanged()
       * (failing closed on UAB sets). */
      msaa_fs->variants[0].compiled = true;
      msaa_fs->variants[0].info.agx3_combined_sampler_valid = true;
      msaa_fs->any_variant_combined_sampler = true;
      gen = desc->generation;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen && !hk_root_dirty(desc));
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &null_set, 0, NULL);
      f->set_layout.has_update_after_bind = true;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->uab_sets_mask == BITFIELD_BIT(0));
      gen = desc->generation;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
      hk_CmdBindDescriptorSets(hk_cmd_buffer_to_handle(cmd),
                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&f->layout), 0, 1,
                               &null_set, 0, NULL);
      f->set_layout.has_update_after_bind = false;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      msaa_fs->variants[0].info.agx3_combined_sampler_valid = false;
      msaa_fs->any_variant_combined_sampler = false;

      /* Uncompiled bound variant (2x) must not retain. */
      cmd->vk.dynamic_graphics_state.ms.rasterization_samples = 2;
      gen = desc->generation;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));

      /* Out-of-range sample count (8x on 3-variant shader) fails closed. */
      cmd->vk.dynamic_graphics_state.ms.rasterization_samples = 8;
      gen = desc->generation;
      hk_root_mark_clean(desc);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));

      cmd->vk.dynamic_graphics_state.ms.rasterization_samples = 1;
      cmd->state.gfx.shaders[MESA_SHADER_FRAGMENT] = f->fs_api;
      free(msaa_fs);
   }

   /* Push-descriptor elision, WC guard, invalidation paths, and transfer sync. */
   {
      struct hk_descriptor_set_layout *push_layout =
         calloc(1, sizeof(*push_layout) + sizeof(push_layout->binding[0]));
      struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
      struct hk_push_descriptor_set *cs_push = calloc(1, sizeof(*cs_push));
      CHECK(push_layout && push && cs_push);

      push_layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
      push_layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
      push_layout->descriptor_generation = 9;
      push_layout->non_variable_descriptor_buffer_size = 64;
      push_layout->max_buffer_size = 64;
      push_layout->binding_count = 1;
      push_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .array_size = 1,
         .offset = 0,
         .stride = sizeof(struct hk_buffer_address),
      };

      struct vk_pipeline_layout push_pl = {0};
      push_pl.base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
      push_pl.set_layouts[0] = &push_layout->vk;

      struct hk_buffer buf = {0};
      buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      buf.vk.base.device = &f->dev.vk;
      buf.vk.device_address = 0x800000;
      buf.vk.size = 4096;

      desc->push[0] = push;
      VkDescriptorBufferInfo bi = {
         .buffer = hk_buffer_to_handle(&buf),
         .offset = 0,
         .range = 64,
      };
      VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &bi,
      };
      VkPushDescriptorSetInfoKHR push_info = {
         .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = vk_pipeline_layout_to_handle(&push_pl),
         .set = 0,
         .descriptorWriteCount = 1,
         .pDescriptorWrites = &write,
      };

      /* Initial push + flush uploads, dirties root, and advances generation. */
      hk_root_mark_clean(desc);
      uint64_t gen = desc->generation;
      const uint32_t off0 = cmd->uploader.main.offset;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      CHECK(desc->push_dirty == BITFIELD_BIT(0) && desc->generation == gen);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      const uint64_t addr1 = desc->root.sets[0];
      const uint32_t off1 = cmd->uploader.main.offset;
      CHECK(addr1 != 0 && off1 > off0);
      CHECK(hk_root_dirty(desc) && desc->generation == gen + 1);
      CHECK(desc->set_sizes[0] == 64 && !desc->push_dirty);

      /* Identical re-push on G17P elides allocation, root dirty, and gen bump. */
      hk_root_mark_clean(desc);
      gen = desc->generation;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(desc->root.sets[0] == addr1 && cmd->uploader.main.offset == off1);
      CHECK(!hk_root_dirty(desc) && desc->generation == gen);

      /* Mutating the pushed UBO offset allocates a fresh immutable upload. */
      bi.offset = 64;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      const uint64_t addr2 = desc->root.sets[0];
      CHECK(addr2 != addr1 && cmd->uploader.main.offset > off1);
      struct hk_buffer_address uploaded1, uploaded2;
      memcpy(&uploaded1, (const uint8_t *)f->main_map + addr1 - 0x100000,
             sizeof(uploaded1));
      memcpy(&uploaded2, (const uint8_t *)f->main_map + addr2 - 0x100000,
             sizeof(uploaded2));
      CHECK(uploaded1.base_addr == 0x800000 && uploaded2.base_addr == 0x800040);
      CHECK(hk_root_dirty(desc) && desc->generation == gen + 1);

      /* Changing pushed layout size forces a fresh upload even with matching prefix. */
      hk_root_mark_clean(desc);
      gen = desc->generation;
      push_layout->non_variable_descriptor_buffer_size = 96;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(desc->root.sets[0] != addr2 && desc->set_sizes[0] == 96);
      CHECK(hk_root_dirty(desc) && desc->generation == gen + 1);
      push_layout->non_variable_descriptor_buffer_size = 64;

      /* Reuse follows the backing command-pool BO cache mode (AGX_BO_WRITEBACK),
       * not the GPU chip: CPU-cached pool BOs elide on non-G17P chips, while
       * write-combined (!AGX_BO_WRITEBACK) pool BOs never record last_cpu_ptr
       * or read mapped memory even on G17P. */
      {
         struct hk_cmd_pool mock_pool = {0};
         mock_pool.vk.base.device = &f->dev.vk;
         for (enum hk_cmd_bo_type t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t)
            list_inithead(&mock_pool.free_bos[t]);
         cmd->vk.pool = &mock_pool.vk;

         uint8_t wb_storage[256] = {0};
         uint8_t wc_storage[256] = {0};
         struct agx_bo wb_agx_bo = {.flags = AGX_BO_WRITEBACK};
         struct agx_bo wc_agx_bo = {.flags = 0};
         struct hk_cmd_bo wb_bo = {
            .bo = &wb_agx_bo,
            .map = wb_storage,
            .addr = 0x1000000,
            .size = sizeof(wb_storage),
         };
         struct hk_cmd_bo wc_bo = {
            .bo = &wc_agx_bo,
            .map = wc_storage,
            .addr = 0x2000000,
            .size = sizeof(wc_storage),
         };

         const struct hk_uploader saved_main = cmd->uploader.main;

         /* Non-G17P chips with an AGX_BO_WRITEBACK command-pool BO elide. */
         const enum agx_chip other_chips[] = {AGX_CHIP_G13G, AGX_CHIP_G17S};
         for (unsigned i = 0; i < ARRAY_SIZE(other_chips); ++i) {
            f->dev.dev.chip = other_chips[i];
            hk_push_descriptor_set_reset_upload(push);
            desc->root.sets[0] = 0;
            list_inithead(&cmd->uploader.main.bos);
            cmd->uploader.main.map = NULL;
            cmd->uploader.main.base = 0;
            cmd->uploader.main.offset = 0;
            cmd->uploader.main.capacity = 0;
            cmd->uploader.main.cpu_cached = false;
            list_addtail(&wb_bo.link, &mock_pool.free_bos[HK_CMD_BO_MAIN]);
            mock_pool.num_free_bos[HK_CMD_BO_MAIN] = 1;

            hk_root_mark_clean(desc);
            gen = desc->generation;
            hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd),
                                        &push_info);
            hk_cmd_buffer_flush_push_descriptors(cmd, desc);
            const uint64_t wb_addr = desc->root.sets[0];
            const uint32_t wb_off = cmd->uploader.main.offset;
            CHECK(wb_addr == wb_bo.addr && cmd->uploader.main.cpu_cached);
            CHECK(push->last_gpu_addr == wb_addr &&
                  push->last_cpu_ptr == wb_bo.map && push->last_size == 64);
            CHECK(hk_root_dirty(desc) && desc->generation == gen + 1);

            hk_root_mark_clean(desc);
            gen = desc->generation;
            hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd),
                                        &push_info);
            hk_cmd_buffer_flush_push_descriptors(cmd, desc);
            CHECK(desc->root.sets[0] == wb_addr &&
                  cmd->uploader.main.offset == wb_off);
            CHECK(!hk_root_dirty(desc) && desc->generation == gen);
            list_del(&wb_bo.link);
         }

         /* Write-combined (!AGX_BO_WRITEBACK) pool BOs never read mapped
          * memory on either G17P or non-G17P chips. */
         const enum agx_chip wc_chips[] = {
            AGX_CHIP_G17P, AGX_CHIP_G13G, AGX_CHIP_G17S,
         };
         for (unsigned i = 0; i < ARRAY_SIZE(wc_chips); ++i) {
            f->dev.dev.chip = wc_chips[i];
            hk_push_descriptor_set_reset_upload(push);
            list_inithead(&cmd->uploader.main.bos);
            cmd->uploader.main.map = NULL;
            cmd->uploader.main.base = 0;
            cmd->uploader.main.offset = 0;
            cmd->uploader.main.capacity = 0;
            cmd->uploader.main.cpu_cached = true;
            list_addtail(&wc_bo.link, &mock_pool.free_bos[HK_CMD_BO_MAIN]);
            mock_pool.num_free_bos[HK_CMD_BO_MAIN] = 1;

            hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd),
                                        &push_info);
            hk_cmd_buffer_flush_push_descriptors(cmd, desc);
            const uint64_t wc_addr1 = desc->root.sets[0];
            CHECK(wc_addr1 == wc_bo.addr && !cmd->uploader.main.cpu_cached);
            CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
                  push->last_size == 0);

            hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd),
                                        &push_info);
            hk_cmd_buffer_flush_push_descriptors(cmd, desc);
            CHECK(desc->root.sets[0] != wc_addr1 &&
                  push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
                  push->last_size == 0);
            list_del(&wc_bo.link);
         }

         /* Slow-path BO burn without replacing the current uploader must use
          * the returned BO's cache mode, not the retained uploader's. */
         f->dev.dev.chip = AGX_CHIP_G17P;
         hk_push_descriptor_set_reset_upload(push);
         list_inithead(&cmd->uploader.main.bos);
         cmd->uploader.main.map = wb_storage;
         cmd->uploader.main.base = 0x1000000;
         cmd->uploader.main.capacity = 256;
         cmd->uploader.main.offset = 200; /* 56 B left < 64 B push set */
         cmd->uploader.main.cpu_cached = true;
         wc_bo.size = 100; /* 100 - 64 = 36 <= 56: old cached BO stays current */
         list_addtail(&wc_bo.link, &mock_pool.free_bos[HK_CMD_BO_MAIN]);
         mock_pool.num_free_bos[HK_CMD_BO_MAIN] = 1;
         hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
         hk_cmd_buffer_flush_push_descriptors(cmd, desc);
         CHECK(desc->root.sets[0] == wc_bo.addr &&
               cmd->uploader.main.map == wb_storage &&
               cmd->uploader.main.cpu_cached);
         CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
               push->last_size == 0);
         list_del(&wc_bo.link);

         /* Inverse: current uploader is WC, burned BO is AGX_BO_WRITEBACK. */
         hk_push_descriptor_set_reset_upload(push);
         list_inithead(&cmd->uploader.main.bos);
         cmd->uploader.main.map = wc_storage;
         cmd->uploader.main.base = 0x2000000;
         cmd->uploader.main.capacity = 256;
         cmd->uploader.main.offset = 200;
         cmd->uploader.main.cpu_cached = false;
         wb_bo.size = 100;
         list_addtail(&wb_bo.link, &mock_pool.free_bos[HK_CMD_BO_MAIN]);
         mock_pool.num_free_bos[HK_CMD_BO_MAIN] = 1;
         hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
         hk_cmd_buffer_flush_push_descriptors(cmd, desc);
         CHECK(desc->root.sets[0] == wb_bo.addr &&
               cmd->uploader.main.map == wc_storage &&
               !cmd->uploader.main.cpu_cached);
         CHECK(push->last_gpu_addr == wb_bo.addr &&
               push->last_cpu_ptr == wb_bo.map && push->last_size == 64);
         hk_root_mark_clean(desc);
         gen = desc->generation;
         hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
         hk_cmd_buffer_flush_push_descriptors(cmd, desc);
         CHECK(desc->root.sets[0] == wb_bo.addr &&
               !hk_root_dirty(desc) && desc->generation == gen);
         list_del(&wb_bo.link);

         cmd->vk.pool = NULL;
         cmd->uploader.main = saved_main;
         list_inithead(&cmd->uploader.main.bos);
         hk_push_descriptor_set_reset_upload(push);
         f->dev.dev.chip = AGX_CHIP_G17P;
      }

      /* Binding a regular descriptor set resets the push upload snapshot. */
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0 && push->last_cpu_ptr != NULL);
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);

      /* Binding a descriptor buffer (hk_bind_buffer_set) resets the snapshot. */
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0 && push->last_cpu_ptr != NULL);
      cmd->state.descriptor_buffers[0] = 0x900000;
      const uint32_t buf_idx = 0;
      const VkDeviceSize buf_off = 0;
      const VkSetDescriptorBufferOffsetsInfoEXT dbo = {
         .sType = VK_STRUCTURE_TYPE_SET_DESCRIPTOR_BUFFER_OFFSETS_INFO_EXT,
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .layout = vk_pipeline_layout_to_handle(&push_pl),
         .firstSet = 0,
         .setCount = 1,
         .pBufferIndices = &buf_idx,
         .pOffsets = &buf_off,
      };
      hk_CmdSetDescriptorBufferOffsets2EXT(hk_cmd_buffer_to_handle(cmd), &dbo);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);

      /* Meta save/restore resets push upload snapshots across all branches. */
      cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
      cmd->vk.dynamic_graphics_state.ms.sample_locations =
         &cmd->state.gfx._dynamic_sl;
      struct hk_meta_save save = {0};

      /* Branch 1: save->has_push_desc0 restores saved bytes and resets snapshot. */
      bi.offset = 0;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      bi.offset = 128;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);
      struct hk_buffer_address restored;
      memcpy(&restored, push->data, sizeof(restored));
      CHECK(restored.base_addr == 0x800000);

      /* Branch 2: save->desc0 resets desc->push[0] if meta pushed to set 0,
       * and restores the bound set's size over the meta push set's. */
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      push_layout->non_variable_descriptor_buffer_size = 96;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0 && desc->set_sizes[0] == 96);
      push_layout->non_variable_descriptor_buffer_size = 64;
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);
      CHECK(desc->root.sets[0] == f->set->addr &&
            desc->set_sizes[0] == f->set->size);

      /* Branch 3: trailing else (neither set0 nor push0 at begin) resets snapshot. */
      desc->sets[0] = NULL;
      desc->push[0] = NULL;
      desc->push_active = 0;
      desc->buffer_active = 0;
      hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      desc->push[0] = push;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0);
      hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);

      /* Secondary command-buffer state invalidation resets gfx and cs snapshots. */
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, desc);
      CHECK(push->last_gpu_addr != 0);
      hk_cmd_invalidate_graphics_state(cmd);
      CHECK(push->last_gpu_addr == 0 && push->last_cpu_ptr == NULL &&
            push->last_size == 0);

      cmd->state.cs.descriptors.push[0] = cs_push;
      push_info.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      hk_cmd_buffer_flush_push_descriptors(cmd, &cmd->state.cs.descriptors);
      CHECK(cs_push->last_gpu_addr != 0);
      hk_cmd_invalidate_compute_state(cmd);
      CHECK(cs_push->last_gpu_addr == 0 && cs_push->last_cpu_ptr == NULL &&
            cs_push->last_size == 0);

      /* Transfer-to-draw xfer_clean cache must not skip hk_xfer_match_descriptors()
       * when push_dirty is set before desc->generation advances at flush. */
      push_info.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
      f->set_layout.descriptor_generation = 9;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      struct hk_cs xfer_cs = {
         .type = HK_CS_CDM,
         .sync = {.seq = 1},
      };
      memset(&cmd->sync, 0, sizeof(cmd->sync));
      cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
         .lo = 0x900000,
         .hi = 0x901000,
         .valid = true,
         .device_address = false,
      };
      hk_sync_note_xfer_write(cmd, &xfer_cs);
      hk_xfer_check_draw_slow(cmd, 0, 0);
      CHECK(cmd->sync.xfer_clean.desc_valid && cmd->sync.xfer_write_count == 1);
      CHECK(cmd->sync.xfer_clean.descriptors == desc->non_push_generation);

      hk_CmdPushDescriptorSet2KHR(hk_cmd_buffer_to_handle(cmd), &push_info);
      CHECK(desc->push_dirty == BITFIELD_BIT(0));
      CHECK(cmd->sync.xfer_clean.descriptors == desc->non_push_generation);
      hk_xfer_check_draw_slow(cmd, 0, 0);
      CHECK(cmd->sync.xfer_write_count == 0 && !cmd->sync.xfer_clean.desc_valid);

      memset(&cmd->sync, 0, sizeof(cmd->sync));
      f->set_layout.descriptor_generation = 0;
      util_dynarray_fini(&cmd->meta_push_saves);
      desc->push[0] = NULL;
      cmd->state.cs.descriptors.push[0] = NULL;
      free(cs_push);
      free(push);
      free(push_layout);
   }

   reset(f);
}

static void
reuse_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   const uint64_t generation = desc->generation;
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   bind(f, 16, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == generation && !hk_root_dirty(desc) && !desc->sets_dirty);
   bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == generation + 1 && hk_root_dirty(desc));

   uint64_t root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);
   cmd->state.gfx.root = root;
   cmd->state.gfx.g17p_bind_tail.valid = true;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);
   CHECK(cmd->state.gfx.g17p_bind_tail.valid);
   const size_t head = hk_root_descriptor_offset(dynamic_buffers) +
      desc->dynamic_buffer_end * sizeof(desc->root.dynamic_buffers[0]);
   const size_t tail = hk_root_descriptor_offset(set_dynamic_buffer_start);
   memset((uint8_t *)desc->uploaded_root.cpu + head, 0xa5, tail - head);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);
   /* Restoring descriptor state can return to an older cached root. */
   cmd->state.gfx.root = root + 8;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);
   CHECK(!cmd->state.gfx.g17p_bind_tail.valid);
   cmd->state.gfx.root = root;

   const uint64_t compute = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   CHECK(compute != root);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE) == compute);
   /* A shader switch must not reuse a shorter root allocation. Test the
    * copied prefix, omitted footer, reuse, expansion and contraction. */
   struct hk_api_shader *cs = calloc(1, hk_api_shader_size(MESA_SHADER_COMPUTE, false));
   CHECK(cs);
   cs->vk.stage = MESA_SHADER_COMPUTE;
   cmd->state.cs.shader = cs;
   struct hk_descriptor_state *cd = &cmd->state.cs.descriptors;
   const size_t small_B = 64;
   cs->variants[0].root_descriptor_size = small_B;
   cd->root.push[0] = 0x78;
   uint64_t small = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   CHECK(small != compute && cd->uploaded_root_size == small_B);
   CHECK(memcmp(cd->uploaded_root.cpu, &cd->root, small_B) == 0);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE) == small);
   cs->variants[0].root_descriptor_size = sizeof(cd->root);
   uint64_t full = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   CHECK(full != small && cd->uploaded_root_size == sizeof(cd->root));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE) == full);
   cs->variants[0].root_descriptor_size = small_B;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE) != full);
   CHECK(cd->uploaded_root_size == small_B);
   /* Alternate compute variants (identity_copy4, im2col_vec4, depthwise_vec4,
    * byte_stencil) upload their own measured prefix rather than the bound API
    * shader's. */
   struct hk_shader alt_cs = {.root_descriptor_size = small_B * 2};
   cs->depthwise_vec4 = &alt_cs;
   const uint64_t alt_large = hk_cmd_buffer_upload_compute_root(cmd, cs->depthwise_vec4);
   CHECK(alt_large != small && cd->uploaded_root_size == small_B * 2);
   CHECK(hk_cmd_buffer_upload_compute_root(cmd, cs->depthwise_vec4) == alt_large);
   alt_cs.root_descriptor_size = small_B / 2;
   const uint64_t alt_small = hk_cmd_buffer_upload_compute_root(cmd, cs->depthwise_vec4);
   CHECK(alt_small != alt_large && cd->uploaded_root_size == small_B / 2);
   alt_cs.root_descriptor_size = 0;
   CHECK(hk_cmd_buffer_upload_compute_root(cmd, cs->depthwise_vec4) != alt_small);
   CHECK(cd->uploaded_root_size == sizeof(cd->root));
   cs->depthwise_vec4 = NULL;

   /* Submit-time compute-pair fusion must reject a fused shader whose root
    * prefix exceeds what the producer uploaded (including depthwise_vec4). */
   struct hk_physical_device pdev = {0};
   pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   struct vk_physical_device *saved_pdev = f->dev.vk.physical;
   f->dev.vk.physical = &pdev.vk;
   struct agx_va fused_va = {.addr = 0x100000};
   struct agx_bo fused_bo = {.va = &fused_va};
   struct hk_linked_shader fused_linked = {
      .b = {.bo = &fused_bo, .size = 64, .nr_gprs = 8},
   };
   struct hk_shader fused_cs = {
      .only_linked = &fused_linked,
      .root_descriptor_size = small_B,
      .info = {.stage = MESA_SHADER_COMPUTE, .agx3_uses_root = true, .set_count = 1},
      .b = {.info = {.stage = MESA_SHADER_COMPUTE,
                     .workgroup_size = {32, 4, 1},
                     .agx3_staging_known = true}},
   };
   struct hk_compute_pair_dispatch pair = {
      .exec_threads = {32, 4, 1},
      .exec_local = {32, 4, 1},
      .root_va = alt_large,
      .root_size = small_B,
      .alt_kind = HK_COMPUTE_PAIR_ALT_DEPTHWISE_VEC4,
   };
   CHECK(hk_fused_compute_shader_eligible(&f->dev, &fused_cs, &pair));
   fused_cs.root_descriptor_size = small_B * 2;
   CHECK(!hk_fused_compute_shader_eligible(&f->dev, &fused_cs, &pair));
   fused_cs.root_descriptor_size = 0;
   CHECK(!hk_fused_compute_shader_eligible(&f->dev, &fused_cs, &pair));
   pair.root_size = sizeof(cd->root);
   CHECK(hk_fused_compute_shader_eligible(&f->dev, &fused_cs, &pair));
   f->dev.vk.physical = saved_pdev;
   /* Every chip uploads only the measured compute prefix, including the AGX2
    * and native-encoding M3 paths, and an unmeasured shader the whole table. */
   for (enum agx_chip chip = AGX_CHIP_G13G; chip < AGX_CHIP_UNKNOWN; ++chip) {
      f->dev.dev.chip = chip;
      cs->variants[0].root_descriptor_size = small_B;
      CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE));
      CHECK(cd->uploaded_root_size == small_B);
      CHECK(memcmp(cd->uploaded_root.cpu, &cd->root, small_B) == 0);
      cs->variants[0].root_descriptor_size = 0;
      CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE));
      CHECK(cd->uploaded_root_size == sizeof(cd->root));
   }
   cs->variants[0].root_descriptor_size = small_B;
   const enum agx_chip trimmed_chips[] = {
      AGX_CHIP_G17P, AGX_CHIP_G16G, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C
   };
   const size_t gfx_small_B =
      ALIGN_POT(hk_root_descriptor_offset(push) + 16, 16);
   const size_t gfx_large_B =
      ALIGN_POT(hk_root_descriptor_offset(push) + 64, 16);
   for (unsigned i = 0; i < ARRAY_SIZE(trimmed_chips); ++i) {
      f->dev.dev.chip = trimmed_chips[i];
      CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE));
      CHECK(cd->uploaded_root_size == small_B);

      /* Graphics root trimming + growth detection on HAL200 and M5. */
      f->vs_api->variants[HK_VS_VARIANT_HW].root_descriptor_size = gfx_small_B;
      f->fs_api->variants[0].root_descriptor_size =
         ALIGN_POT(hk_root_descriptor_offset(push), 16);
      CHECK(hk_gfx_root_descriptor_size(cmd) == gfx_small_B);
      uint64_t gsmall =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(gsmall && desc->uploaded_root_size == gfx_small_B);
      CHECK(!hk_root_upload_needs_growth(desc->uploaded_root_size,
                                         hk_gfx_root_descriptor_size(cmd)));

      /* Binding a shader with a larger root forces a re-upload. */
      f->fs_api->variants[0].root_descriptor_size = gfx_large_B;
      CHECK(hk_gfx_root_descriptor_size(cmd) == gfx_large_B);
      CHECK(hk_root_upload_needs_growth(desc->uploaded_root_size,
                                        hk_gfx_root_descriptor_size(cmd)));
      uint64_t glarge =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(glarge && glarge != gsmall &&
            desc->uploaded_root_size == gfx_large_B);

      /* Missing FS trimmed footprint falls back to full root table. */
      f->fs_api->variants[0].root_descriptor_size = 0;
      CHECK(hk_gfx_root_descriptor_size(cmd) == sizeof(desc->root));
      CHECK(hk_root_upload_needs_growth(desc->uploaded_root_size,
                                        hk_gfx_root_descriptor_size(cmd)));
   }
   /* Native AGX3B (including M3 G15G/G15S) and AGX2 (M1/M2) trim graphics
    * root uploads too; G18G keeps full graphics root uploads. */
   f->vs_api->variants[HK_VS_VARIANT_HW].root_descriptor_size = gfx_small_B;
   f->fs_api->variants[0].root_descriptor_size = gfx_small_B;
   f->dev.dev.chip = AGX_CHIP_G15G;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS));
   CHECK(desc->uploaded_root_size == gfx_small_B);
   f->dev.dev.chip = AGX_CHIP_G15S;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS));
   CHECK(desc->uploaded_root_size == gfx_small_B);
   f->dev.dev.chip = AGX_CHIP_G13G;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS));
   CHECK(desc->uploaded_root_size == gfx_small_B);
   f->dev.dev.chip = AGX_CHIP_G14G;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS));
   CHECK(desc->uploaded_root_size == gfx_small_B);
   f->dev.dev.chip = AGX_CHIP_G18G;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS));
   CHECK(desc->uploaded_root_size == sizeof(desc->root));

   f->dev.dev.chip = AGX_CHIP_G17P;
   f->vs_api->variants[HK_VS_VARIANT_HW].root_descriptor_size = 0;
   f->fs_api->variants[0].root_descriptor_size = 0;
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root && desc->uploaded_root_size == sizeof(desc->root));
   cmd->state.cs.shader = NULL;
   free(cs);
   /* Test both sides of the omitted dynamic-buffer region. */
   desc->root.push[3] = 42;
   uint64_t changed = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(changed != root);
   CHECK(((struct hk_root_descriptor_table *)f->root_map)->push[3] == 0);
   root = changed;
   f->dev.dev.printf_buffer_address = 0x700000;
   changed = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(changed != root);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == changed);
   root = changed;
   desc->dynamic_buffer_end++;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != root);
   f->dev.dev.printf_buffer_address = 0;

   /* Redundant graphics descriptor binds retain the uploaded root across all
    * GPU generations, not only native AGX3. */
   const enum agx_chip retain_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G16G,
      AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(retain_chips); ++i) {
      f->dev.dev.chip = retain_chips[i];
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      const uint64_t gen = desc->generation;
      hk_root_mark_clean(desc);
      desc->sets_dirty = 0;
      bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen && !hk_root_dirty(desc) && !desc->sets_dirty);
      bind(f, 64, VK_SHADER_STAGE_ALL_GRAPHICS);
      CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
   }
   f->dev.dev.chip = AGX_CHIP_G17P;
   bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);

   /* CPU-decoded combined-sampler shaders retain the root when the bound
    * non-update-after-bind descriptor sets are unchanged, and invalidate once
    * a set's update_seq advances (covered in detail below). */
   f->fs_api->variants[0].info.agx3_combined_sampler_valid = true;
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   const uint64_t before = desc->generation;
   hk_root_mark_clean(desc);
   bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == before && !hk_root_dirty(desc));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);
   p_atomic_inc(&f->set->update_seq);
   bind(f, 32, VK_SHADER_STAGE_ALL_GRAPHICS);
   CHECK(desc->generation == before + 1 && hk_root_dirty(desc));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != root);
   f->fs_api->variants[0].info.agx3_combined_sampler_valid = false;

   const enum agx_chip upload_reuse_chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(upload_reuse_chips); ++i) {
      f->dev.dev.chip = upload_reuse_chips[i];
      reset(f);
      hk_cmd_upload_draw_params(cmd, 7, 3);
      const uint64_t params = cmd->state.gfx.draw_params;
      CHECK(params != 0);
      hk_cmd_upload_draw_params(cmd, 7, 3);
      CHECK(cmd->state.gfx.draw_params == params);
      CHECK(cmd->state.upload_stats.draw_param_uploads == 1);
      CHECK(cmd->state.upload_stats.draw_param_reuses == 1);
      /* Indirect draw invalidation forces a fresh direct upload. */
      cmd->state.gfx.g17p_draw_params_host_valid = false;
      hk_cmd_upload_draw_params(cmd, 7, 3);
      CHECK(cmd->state.gfx.draw_params != params);
      const uint64_t params2 = cmd->state.gfx.draw_params;
      hk_cmd_upload_draw_params(cmd, 7, 4);
      CHECK(cmd->state.gfx.draw_params != params2);

      hk_cmd_upload_draw_id(cmd, 1234);
      const uint64_t id = cmd->state.gfx.draw_id_ptr;
      CHECK(id != 0);
      hk_cmd_upload_draw_id(cmd, 1234);
      CHECK(cmd->state.gfx.draw_id_ptr == id);
      CHECK(cmd->state.upload_stats.draw_id_uploads == 1);
      CHECK(cmd->state.upload_stats.draw_id_reuses == 1);
      hk_cmd_upload_draw_id(cmd, 1235);
      CHECK(cmd->state.gfx.draw_id_ptr != id);

      const uint64_t data = hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX);
      CHECK(data != 0);
      CHECK(hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX) == data);
      CHECK(hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_COMPUTE) != data);
      CHECK(cmd->state.upload_stats.constant_uploads == 2);
      CHECK(cmd->state.upload_stats.constant_reuses == 1);
      /* A new shader may occupy the same malloc address. Its unique payload ID
       * must force a new immutable upload without changing the earlier bytes. */
      const uint8_t *old = (uint8_t *)f->main_map + data - 0x100000;
      CHECK(old[0] == 0);
      f->constants[0] = 99;
      f->vs.constant_data_id = 3;
      CHECK(hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX) != data);
      CHECK(old[0] == 0);
      f->constants[0] = 0;
      f->vs.constant_data_id = 1;
   }

   /* G18G keeps uncached upload allocations. */
   const enum agx_chip non_reuse_chips[] = {AGX_CHIP_G18G};
   for (unsigned i = 0; i < ARRAY_SIZE(non_reuse_chips); ++i) {
      f->dev.dev.chip = non_reuse_chips[i];
      reset(f);
      hk_cmd_upload_draw_params(cmd, 7, 3);
      const uint64_t prev_params = cmd->state.gfx.draw_params;
      hk_cmd_upload_draw_params(cmd, 7, 3);
      CHECK(cmd->state.gfx.draw_params != prev_params);
      hk_cmd_upload_draw_id(cmd, 1234);
      const uint64_t prev_id = cmd->state.gfx.draw_id_ptr;
      hk_cmd_upload_draw_id(cmd, 1234);
      CHECK(cmd->state.gfx.draw_id_ptr != prev_id);
      const uint64_t prev_data =
         hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX);
      CHECK(hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX) !=
            prev_data);
   }
   f->dev.dev.chip = AGX_CHIP_G17P;

   reset(f);
   CHECK(cmd->state.gfx.descriptors.uploaded_root.gpu == 0);
   CHECK(cmd->state.constant_data[MESA_SHADER_VERTEX].id == 0);
   CHECK(!cmd->state.gfx.g17p_draw_params_host_valid);
   hk_cmd_upload_draw_params(cmd, 7, 3);
   hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX);
   CHECK(cmd->state.upload_stats.draw_param_uploads == 1);
   CHECK(cmd->state.upload_stats.constant_uploads == 1);

   const VkDispatchIndirectCommand gc_a = {32, 4, 1};
   const VkDispatchIndirectCommand gc_b = {64, 1, 1};
   CHECK(!cmd->used_group_count_cache);
   const uint64_t gc_addr_a = hk_cmd_upload_group_count(cmd, gc_a);
   CHECK(gc_addr_a != 0);
   CHECK(cmd->used_group_count_cache);
   const uint32_t main_off_after_a = cmd->uploader.main.offset;
   CHECK(hk_cmd_upload_group_count(cmd, gc_a) == gc_addr_a);
   CHECK(cmd->uploader.main.offset == main_off_after_a);
   const uint64_t gc_addr_b = hk_cmd_upload_group_count(cmd, gc_b);
   CHECK(gc_addr_b != 0 && gc_addr_b != gc_addr_a);
   CHECK(hk_cmd_upload_group_count(cmd, gc_a) == gc_addr_a);
   reset(f);
   CHECK(!cmd->used_group_count_cache);
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->group_count_cache); ++i)
      CHECK(!cmd->group_count_cache[i].valid);
   /* After reset, uploading gc_a again must not return a stale address from
    * the previous recording even when the bump allocator rewinds to 0. */
   const uint64_t gc_addr_a2 = hk_cmd_upload_group_count(cmd, gc_a);
   CHECK(gc_addr_a2 != 0 && cmd->used_group_count_cache);
   CHECK(cmd->uploader.main.offset > 0);
   reset(f);
   CHECK(!cmd->used_group_count_cache);
}

static void
vertex_input_elision_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   VkCommandBuffer vk_cb = hk_cmd_buffer_to_handle(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   reset(f);
   vk_dynamic_graphics_state_init(dyn);
   dyn->vi = &cmd->state.gfx._dynamic_vi;
   memset(dyn->vi, 0, sizeof(*dyn->vi));

   /* First-time empty call must not elide even though _dynamic_vi is zeroed. */
   vk_common_CmdSetVertexInputEXT(vk_cb, 0, NULL, 0, NULL);
   CHECK(BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VI));
   CHECK(BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VI_BINDINGS_VALID));
   CHECK(BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(dyn->generation > 0);

   /* Identical empty call after clearing dirty must elide cleanly. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   BITSET_ZERO(dyn->changed_since_pipeline_bind);
   uint64_t gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 0, NULL, 0, NULL);
   CHECK(dyn->generation == gen);
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(!BITSET_TEST(dyn->changed_since_pipeline_bind, MESA_VK_DYNAMIC_VI));

   const VkVertexInputBindingDescription2EXT bindings[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
         .binding = 0,
         .stride = 16,
         .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
         .divisor = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
         .binding = 2,
         .stride = 32,
         .inputRate = VK_VERTEX_INPUT_RATE_INSTANCE,
         .divisor = 4,
      },
   };
   const VkVertexInputAttributeDescription2EXT attrs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
         .location = 0,
         .binding = 0,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = 0,
      },
      {
         .sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT,
         .location = 3,
         .binding = 2,
         .format = VK_FORMAT_R32G32B32A32_SFLOAT,
         .offset = 16,
      },
   };

   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation > gen);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(dyn->vi->bindings_valid == (BITFIELD_BIT(0) | BITFIELD_BIT(2)));
   CHECK(dyn->vi->attributes_valid == (BITFIELD_BIT(0) | BITFIELD_BIT(3)));
   CHECK(dyn->vi_binding_strides[0] == 16 && dyn->vi_binding_strides[2] == 32);

   /* Identical state in reversed array order must also elide. */
   const VkVertexInputBindingDescription2EXT bindings_rev[2] = {
      bindings[1], bindings[0],
   };
   const VkVertexInputAttributeDescription2EXT attrs_rev[2] = {
      attrs[1], attrs[0],
   };
   vk_dynamic_graphics_state_clear_dirty(dyn);
   BITSET_ZERO(dyn->changed_since_pipeline_bind);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings_rev, 2, attrs_rev);
   CHECK(dyn->generation == gen);
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(!BITSET_TEST(dyn->changed_since_pipeline_bind, MESA_VK_DYNAMIC_VI));

   /* A dynamic stride override via CmdBindVertexBuffers2 must not be elided
    * when CmdSetVertexInputEXT restores the original stride. */
   const VkDeviceSize new_stride = 64;
   vk_cmd_set_vertex_binding_strides(&cmd->vk, 0, 1, &new_stride);
   CHECK(dyn->vi_binding_strides[0] == 64);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation > gen);
   CHECK(dyn->vi_binding_strides[0] == 16);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));

   /* Dirty VI state (e.g. after dirty_all) must not elide even if equal. */
   vk_dynamic_graphics_state_dirty_all(dyn);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation > gen);

   /* Differing divisor, attribute offset, or binding count must invalidate. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gen = dyn->generation;
   VkVertexInputBindingDescription2EXT diff_bindings[2] = {
      bindings[0], bindings[1],
   };
   diff_bindings[1].divisor = 2;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, diff_bindings, 2, attrs);
   CHECK(dyn->generation > gen && dyn->vi->bindings[2].divisor == 2);

   vk_dynamic_graphics_state_clear_dirty(dyn);
   gen = dyn->generation;
   VkVertexInputAttributeDescription2EXT diff_attrs[2] = {
      attrs[0], attrs[1],
   };
   diff_attrs[1].offset = 8;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, diff_bindings, 2, diff_attrs);
   CHECK(dyn->generation > gen && dyn->vi->attributes[3].offset == 8);

   vk_dynamic_graphics_state_clear_dirty(dyn);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 1, diff_bindings, 1, diff_attrs);
   CHECK(dyn->generation > gen);
   CHECK(dyn->vi->bindings_valid == BITFIELD_BIT(0));
   CHECK(dyn->vi->attributes_valid == BITFIELD_BIT(0));

   /* Static->dynamic VI pipeline transition: binding a static-VI pipeline
    * copies VI state into dyn and marks it dirty. Before a draw clears dirty,
    * transitioning to a dynamic-VI pipeline and calling CmdSetVertexInputEXT
    * with matching state must not elide. Once dirty is cleared, calling
    * CmdSetVertexInputEXT with the static pipeline's exact VI elides, while
    * differing VI updates and marks dirty. */
   struct vk_vertex_input_state static_vi;
   memset(&static_vi, 0, sizeof(static_vi));
   static_vi.bindings_valid = BITFIELD_BIT(0) | BITFIELD_BIT(2);
   static_vi.bindings[0] = (struct vk_vertex_binding_state){
      .stride = 16,
      .input_rate = VK_VERTEX_INPUT_RATE_VERTEX,
      .divisor = 1,
   };
   static_vi.bindings[2] = (struct vk_vertex_binding_state){
      .stride = 32,
      .input_rate = VK_VERTEX_INPUT_RATE_INSTANCE,
      .divisor = 4,
   };
   static_vi.attributes_valid = BITFIELD_BIT(0) | BITFIELD_BIT(3);
   static_vi.attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0,
      .format = VK_FORMAT_R32G32B32_SFLOAT,
      .offset = 0,
   };
   static_vi.attributes[3] = (struct vk_vertex_attribute_state){
      .binding = 2,
      .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      .offset = 16,
   };

   struct vk_dynamic_graphics_state static_pipe_dyn;
   vk_dynamic_graphics_state_init(&static_pipe_dyn);
   static_pipe_dyn.vi = &static_vi;
   static_pipe_dyn.vi_bindings_valid = static_vi.bindings_valid;
   static_pipe_dyn.vi_binding_strides[0] = 16;
   static_pipe_dyn.vi_binding_strides[2] = 32;
   BITSET_SET(static_pipe_dyn.set, MESA_VK_DYNAMIC_VI);
   BITSET_SET(static_pipe_dyn.set, MESA_VK_DYNAMIC_VI_BINDINGS_VALID);
   BITSET_SET(static_pipe_dyn.set, MESA_VK_DYNAMIC_VI_BINDING_STRIDES);

   vk_dynamic_graphics_state_clear_dirty(dyn);
   vk_cmd_set_dynamic_graphics_state(&cmd->vk, &static_pipe_dyn);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));

   /* Still dirty from static pipeline bind -> must not elide. */
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation > gen);

   /* After draw clears dirty and a dynamic-VI pipeline is bound (leaves VI
    * untouched in dyn), matching CmdSetVertexInputEXT elides cleanly. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   BITSET_ZERO(dyn->changed_since_pipeline_bind);
   struct vk_dynamic_graphics_state dyn_pipe_dyn;
   vk_dynamic_graphics_state_init(&dyn_pipe_dyn);
   vk_cmd_set_dynamic_graphics_state(&cmd->vk, &dyn_pipe_dyn);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation == gen);
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(!BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));
   CHECK(!BITSET_TEST(dyn->changed_since_pipeline_bind, MESA_VK_DYNAMIC_VI));

   /* Static pipeline with a different stride followed by dynamic-VI pipeline
    * must still invalidate when CmdSetVertexInputEXT restores bindings[]. */
   static_vi.bindings[0].stride = 48;
   static_pipe_dyn.vi_binding_strides[0] = 48;
   vk_cmd_set_dynamic_graphics_state(&cmd->vk, &static_pipe_dyn);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   vk_cmd_set_dynamic_graphics_state(&cmd->vk, &dyn_pipe_dyn);
   gen = dyn->generation;
   vk_common_CmdSetVertexInputEXT(vk_cb, 2, bindings, 2, attrs);
   CHECK(dyn->generation > gen);
   CHECK(dyn->vi->bindings[0].stride == 16 && dyn->vi_binding_strides[0] == 16);
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI));
   CHECK(BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_VI_BINDING_STRIDES));

   reset(f);
}

static void
xfer_clean_isolation_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   VkCommandBuffer vk_cb = hk_cmd_buffer_to_handle(cmd);

   reset(f);
   memset(&cmd->sync, 0, sizeof(cmd->sync));

   /* Build a Gen9 UBO descriptor set at a non-overlapping GPU VA. */
   union {
      struct hk_descriptor_set_layout layout;
      uint8_t storage[sizeof(struct hk_descriptor_set_layout) +
                      sizeof(struct hk_descriptor_set_binding_layout)];
   } ubo_layout_mem;
   memset(&ubo_layout_mem, 0, sizeof(ubo_layout_mem));
   struct hk_descriptor_set_layout *ubo_layout = &ubo_layout_mem.layout;
   ubo_layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   ubo_layout->descriptor_generation = 9;
   ubo_layout->binding_count = 1;
   ubo_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };

   struct hk_buffer_address ubo_desc = {
      .base_addr = 0x500000,
      .size = 4096,
   };
   struct hk_descriptor_set ubo_set = {
      .base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET,
      .layout = ubo_layout,
      .mapped_ptr = &ubo_desc,
      .addr = 0x380000,
      .size = sizeof(ubo_desc),
   };
   struct vk_pipeline_layout pipe_layout = {
      .base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT,
      .set_layouts = { &ubo_layout->vk },
   };
   VkDescriptorSet vk_set = hk_descriptor_set_to_handle(&ubo_set);
   VkBindDescriptorSetsInfoKHR bind_info = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&pipe_layout),
      .descriptorSetCount = 1,
      .pDescriptorSets = &vk_set,
   };
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_info);

   /* Bind non-overlapping VB 0 and index buffer. */
   hk_cmd_bind_vertex_buffer(cmd, 0, (struct hk_addr_range){
      .addr = 0x600000, .range = 4096,
   });
   CHECK(cmd->state.gfx.bound_vb_mask == BITFIELD_BIT(0));
   cmd->state.gfx.index.buffer = (struct hk_addr_range){
      .addr = 0x700000, .range = 1024,
   };

   /* Note a pending staging transfer to a disjoint range [0x900000, 0x901000). */
   struct hk_cs xfer_cs = {
      .type = HK_CS_CDM,
      .sync.seq = 1,
   };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x900000,
      .hi = 0x901000,
      .valid = true,
      .device_address = false,
   };
   hk_sync_note_xfer_write(cmd, &xfer_cs);
   CHECK(cmd->sync.xfer_write_count == 1);

   /* First draw populates all three xfer_clean slices with one descriptor walk. */
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 1);
   CHECK(cmd->sync.xfer_write_count == 1);
   CHECK(cmd->sync.xfer_clean.desc_valid);
   CHECK(cmd->sync.xfer_clean.vb_valid);
   CHECK(cmd->sync.xfer_clean.index_valid);

   /* Push-constant loop: generation advances, non_push_generation does not,
    * and hk_xfer_match_descriptors() must NOT be re-walked. */
   const uint64_t rg_before = cmd->state.gfx.descriptors.non_push_generation;
   const uint64_t gen_before = cmd->state.gfx.descriptors.generation;
   for (uint32_t i = 1; i <= 8; ++i) {
      VkPushConstantsInfoKHR pc = {
         .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
         .layout = vk_pipeline_layout_to_handle(&pipe_layout),
         .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
         .offset = 0,
         .size = sizeof(i),
         .pValues = &i,
      };
      hk_CmdPushConstants2KHR(vk_cb, &pc);
      hk_xfer_check_draw_slow(cmd, 0, 0);
   }
   CHECK(cmd->state.gfx.descriptors.generation == gen_before + 8);
   CHECK(cmd->state.gfx.descriptors.non_push_generation == rg_before);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 1);
   CHECK(cmd->sync.xfer_write_count == 1);

   /* Sparse VB changes must re-check only bound VBs and NEVER re-walk
    * descriptor sets. Verify bound_vb_mask sets and clears properly. */
   for (uint32_t i = 0; i < 4; ++i) {
      hk_cmd_bind_vertex_buffer(cmd, 17, (struct hk_addr_range){
         .addr = 0x620000 + i * 4096, .range = 4096,
      });
      CHECK(cmd->state.gfx.bound_vb_mask ==
            (BITFIELD_BIT(0) | BITFIELD_BIT(17)));
      hk_xfer_check_draw_slow(cmd, 0, 0);
   }
   hk_cmd_bind_vertex_buffer(cmd, 17, (struct hk_addr_range){
      .addr = 0, .range = 0,
   });
   CHECK(cmd->state.gfx.bound_vb_mask == BITFIELD_BIT(0));
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 1);
   CHECK(cmd->sync.xfer_write_count == 1);

   /* Index buffer change to a non-overlapping range does not re-walk descriptors,
    * while expanding range at the same base to overlap the transfer MUST order. */
   cmd->state.gfx.index.buffer = (struct hk_addr_range){
      .addr = 0x8ff000, .range = 0x1000,
   };
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 1);
   CHECK(cmd->sync.xfer_write_count == 1);

   cmd->state.gfx.index.buffer.range = 0x2000;
   const uint32_t ver_before_order = cmd->sync.xfer_version;
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 1);
   CHECK(cmd->sync.xfer_write_count == 0);
   CHECK(cmd->sync.xfer_version > ver_before_order);

   /* A pending transfer overlapping a high sparse VB slot must order properly. */
   struct hk_cs xfer_cs2 = {
      .type = HK_CS_CDM,
      .sync.seq = 2,
   };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0xa00000,
      .hi = 0xa01000,
      .valid = true,
      .device_address = false,
   };
   hk_sync_note_xfer_write(cmd, &xfer_cs2);
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 2);
   CHECK(cmd->sync.xfer_write_count == 1);

   hk_cmd_bind_vertex_buffer(cmd, 19, (struct hk_addr_range){
      .addr = 0xa00800, .range = 256,
   });
   CHECK(cmd->state.gfx.bound_vb_mask ==
         (BITFIELD_BIT(0) | BITFIELD_BIT(19)));
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->state.upload_stats.xfer_desc_walks == 2);
   CHECK(cmd->sync.xfer_write_count == 0);

   /* BDA transfers set sync.xfer_any and must order even after push-constant
    * updates with unchanged descriptor/VB/index slices. */
   struct hk_cs xfer_cs3 = {
      .type = HK_CS_CDM,
      .sync.seq = 3,
   };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0xb00000,
      .hi = 0xb01000,
      .valid = true,
      .device_address = true,
   };
   hk_sync_note_xfer_write(cmd, &xfer_cs3);
   CHECK(cmd->sync.xfer_any == &xfer_cs3);
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->sync.xfer_any == NULL);

   /* Secondary-CB graphics state invalidation clears bound_vb_mask and
    * invalidates xfer_clean so generation resets cannot falsely match. */
   struct hk_cs xfer_cs4 = {
      .type = HK_CS_CDM,
      .sync.seq = 4,
   };
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0xc00000,
      .hi = 0xc01000,
      .valid = true,
      .device_address = false,
   };
   hk_sync_note_xfer_write(cmd, &xfer_cs4);
   hk_xfer_check_draw_slow(cmd, 0, 0);
   CHECK(cmd->sync.xfer_clean.desc_valid && cmd->sync.xfer_clean.vb_valid);
   hk_cmd_invalidate_graphics_state(cmd);
   CHECK(cmd->state.gfx.bound_vb_mask == 0);
   CHECK(!cmd->sync.xfer_clean.desc_valid);
   CHECK(!cmd->sync.xfer_clean.vb_valid);
   CHECK(!cmd->sync.xfer_clean.index_valid);

   memset(&cmd->sync, 0, sizeof(cmd->sync));
   reset(f);
}

static void
combined_sampler_retention_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   VkCommandBuffer vk_cb = hk_cmd_buffer_to_handle(cmd);
   VkDevice vk_dev = hk_device_to_handle(&f->dev);

   reset(f);
   f->fs_api->variants[0].info.agx3_combined_sampler_valid = true;

   /* Two static Gen9 UBO descriptor sets (set 0 and set 1) with real mapped
    * storage so hk_UpdateDescriptorSets / copy / template paths run verbatim. */
   union {
      struct hk_descriptor_set_layout layout;
      uint8_t storage[sizeof(struct hk_descriptor_set_layout) +
                      sizeof(struct hk_descriptor_set_binding_layout)];
   } layout_mem;
   memset(&layout_mem, 0, sizeof(layout_mem));
   struct hk_descriptor_set_layout *set_layout = &layout_mem.layout;
   set_layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   set_layout->descriptor_generation = 9;
   set_layout->binding_count = 1;
   set_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .array_size = 2,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };

   struct hk_buffer_address storage0[2] = {{0}}, storage1[2] = {{0}};
   struct hk_descriptor_set set0 = {
      .base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET,
      .layout = set_layout,
      .mapped_ptr = storage0,
      .addr = 0x390000,
      .size = sizeof(storage0),
   };
   struct hk_descriptor_set set1 = {
      .base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET,
      .layout = set_layout,
      .mapped_ptr = storage1,
      .addr = 0x391000,
      .size = sizeof(storage1),
   };
   struct vk_pipeline_layout pipe_layout = {
      .base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT,
      .set_layouts = { &set_layout->vk, &set_layout->vk },
   };
   VkDescriptorSet vk_sets[2] = {
      hk_descriptor_set_to_handle(&set0),
      hk_descriptor_set_to_handle(&set1),
   };
   VkBindDescriptorSetsInfoKHR bind_both = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&pipe_layout),
      .firstSet = 0,
      .descriptorSetCount = 2,
      .pDescriptorSets = vk_sets,
   };

   /* Initial bind populates set_update_seq[] and uploads root. */
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   uint64_t root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root != 0);
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;

   /* Rebinding unchanged sets on a combined-sampler FS must retain the root. */
   uint64_t gen = desc->generation;
   uint64_t rgen = desc->non_push_generation;
   uint64_t noops = cmd->state.upload_stats.descriptor_noops;
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen);
   CHECK(desc->non_push_generation == rgen);
   CHECK(!hk_root_dirty(desc) && !desc->sets_dirty);
   CHECK(cmd->state.upload_stats.descriptor_noops == noops + 1);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);

   /* Updating set 0 via vkUpdateDescriptorSets (even across multiple writes
    * and elements) must advance update_seq once for the set and force root
    * invalidation on the next bind, even with the same set handle. */
   const VkDescriptorBufferInfo buf_infos[2] = {
      {
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      },
      {
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      },
   };
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = buf_infos,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = vk_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &buf_infos[1],
      },
   };
   const uint32_t seq_before = p_atomic_read(&set0.update_seq);
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(writes), writes, 0, NULL);
   CHECK(p_atomic_read(&set0.update_seq) == seq_before + 1);

   /* Rebinding only set 1 while set 0 was modified must still fail closed. */
   VkBindDescriptorSetsInfoKHR bind_set1 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&pipe_layout),
      .firstSet = 1,
      .descriptorSetCount = 1,
      .pDescriptorSets = &vk_sets[1],
   };
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_set1);
   CHECK(desc->generation == gen + 1);
   CHECK(desc->non_push_generation == rgen + 1);
   CHECK(hk_root_dirty(desc));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) != root);

   /* Rebinding set 0 picks up the new update_seq, invalidating once, after
    * which an identical rebind retains the newly uploaded root again. */
   hk_root_mark_clean(desc);
   gen = desc->generation;
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   gen = desc->generation;
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen && !hk_root_dirty(desc));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);

   /* Copy-update path must also bump update_seq once per set and invalidate
    * retention. */
   const VkCopyDescriptorSet copies[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = vk_sets[1],
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = vk_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = vk_sets[1],
         .srcBinding = 0,
         .srcArrayElement = 1,
         .dstSet = vk_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
      },
   };
   const uint32_t seq_before_copy = p_atomic_read(&set0.update_seq);
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, ARRAY_SIZE(copies), copies);
   CHECK(p_atomic_read(&set0.update_seq) == seq_before_copy + 1);
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);

   /* Template-update path must also bump update_seq once and invalidate
    * retention. */
   union {
      struct vk_descriptor_update_template tpl;
      uint8_t storage[sizeof(struct vk_descriptor_update_template) +
                      sizeof(struct vk_descriptor_template_entry)];
   } tpl_mem;
   memset(&tpl_mem, 0, sizeof(tpl_mem));
   tpl_mem.tpl.base.type = VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE;
   tpl_mem.tpl.entry_count = 1;
   tpl_mem.tpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 2,
      .offset = 0,
      .stride = sizeof(buf_infos[0]),
   };
   gen = desc->generation;
   const uint32_t seq_before_tpl = p_atomic_read(&set0.update_seq);
   hk_UpdateDescriptorSetWithTemplate(
      vk_dev, vk_sets[0],
      vk_descriptor_update_template_to_handle(&tpl_mem.tpl), buf_infos);
   CHECK(p_atomic_read(&set0.update_seq) == seq_before_tpl + 1);
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);

   /* hk_CreateDescriptorSetLayout() precomputes has_update_after_bind; layouts
    * permitting UPDATE_AFTER_BIND or UPDATE_UNUSED_WHILE_PENDING must fail
    * closed and never retain roots even when update_seq has not changed. */
   const VkDescriptorSetLayoutBinding ubo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 2,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
   };
   const struct {
      VkDescriptorSetLayoutCreateFlags layout_flags;
      VkDescriptorBindingFlags binding_flags;
      bool expect_late;
   } uab_cases[] = {
      { 0, 0, false },
      { VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, 0, true },
      { 0, VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, true },
      { 0, VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(uab_cases); ++i) {
      const VkDescriptorSetLayoutBindingFlagsCreateInfo bf_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1,
         .pBindingFlags = &uab_cases[i].binding_flags,
      };
      const VkDescriptorSetLayoutCreateInfo create_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = uab_cases[i].binding_flags ? &bf_info : NULL,
         .flags = uab_cases[i].layout_flags,
         .bindingCount = 1,
         .pBindings = &ubo_binding,
      };
      VkDescriptorSetLayout vk_uab_layout = VK_NULL_HANDLE;
      CHECK(hk_CreateDescriptorSetLayout(vk_dev, &create_info, NULL,
                                         &vk_uab_layout) == VK_SUCCESS);
      struct hk_descriptor_set_layout *uab_layout =
         hk_descriptor_set_layout_from_handle(vk_uab_layout);
      CHECK(uab_layout->has_update_after_bind == uab_cases[i].expect_late);
      CHECK(hk_descriptor_set_layout_allows_update_after_bind(uab_layout) ==
            uab_cases[i].expect_late);

      const VkDescriptorSet null_sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
      hk_CmdBindDescriptorSets(vk_cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&pipe_layout), 0, 2,
                               null_sets, 0, NULL);
      set0.layout = uab_layout;
      pipe_layout.set_layouts[0] = &uab_layout->vk;
      hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
      CHECK(!!(desc->uab_sets_mask & BITFIELD_BIT(0)) ==
            uab_cases[i].expect_late);
      hk_root_mark_clean(desc);
      desc->sets_dirty = 0;
      gen = desc->generation;
      hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
      if (uab_cases[i].expect_late) {
         CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));
      } else {
         CHECK(desc->generation == gen && !hk_root_dirty(desc));
      }
      hk_CmdBindDescriptorSets(vk_cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               vk_pipeline_layout_to_handle(&pipe_layout), 0, 2,
                               null_sets, 0, NULL);
      set0.layout = set_layout;
      pipe_layout.set_layouts[0] = &set_layout->vk;
      hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
      CHECK(desc->uab_sets_mask == 0);
      vk_descriptor_set_layout_unref(&f->dev.vk, &uab_layout->vk);
   }

   /* Meta begin/end must save and restore set 0's recorded set_update_seq[0]
    * alongside desc->sets[0]: unchanged set 0 retains roots after meta end,
    * while an update to set 0 during/after meta fails closed. */
   vk_dynamic_graphics_state_init(&cmd->vk.dynamic_graphics_state);
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   struct hk_meta_save meta_save;
   hk_meta_begin(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   VkBindDescriptorSetsInfoKHR bind_meta_set0 = {
      .sType = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .layout = vk_pipeline_layout_to_handle(&pipe_layout),
      .firstSet = 0,
      .descriptorSetCount = 1,
      .pDescriptorSets = &vk_sets[1],
   };
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_meta_set0);
   CHECK(desc->sets[0] == &set1);
   hk_meta_end(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(desc->sets[0] == &set0);
   CHECK(desc->set_update_seq[0] == p_atomic_read(&set0.update_seq));
   root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   gen = desc->generation;
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_both);
   CHECK(desc->generation == gen && !hk_root_dirty(desc));
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) == root);

   const uint32_t seq_before_meta = p_atomic_read(&set0.update_seq);
   hk_meta_begin(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_meta_set0);
   hk_UpdateDescriptorSets(vk_dev, 1, &writes[0], 0, NULL);
   CHECK(p_atomic_read(&set0.update_seq) == seq_before_meta + 1);
   hk_meta_end(cmd, &meta_save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(desc->sets[0] == &set0);
   CHECK(desc->set_update_seq[0] == seq_before_meta);
   hk_root_mark_clean(desc);
   desc->sets_dirty = 0;
   gen = desc->generation;
   hk_CmdBindDescriptorSets2KHR(vk_cb, &bind_set1);
   CHECK(desc->generation == gen + 1 && hk_root_dirty(desc));

   f->fs_api->variants[0].info.agx3_combined_sampler_valid = false;
   reset(f);
}

static uint64_t
now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void
run(struct fixture *f, const char *name, unsigned change_every, unsigned batches)
{
   struct hk_upload_stats totals = {0};
   const uint64_t start = now_ns();
   for (unsigned b = 0; b < batches; ++b) {
      reset(f);
      for (unsigned d = 0; d < 16; ++d) {
         const uint32_t value = d / change_every;
         bind(f, value * 16, VK_SHADER_STAGE_ALL_GRAPHICS);
         struct hk_cmd_buffer *cmd = &f->cmd;
         /* The general draw path calls this only for a dirty root. Force the
          * call too, to measure pass-boundary/over-invalidation reuse. */
         cmd->state.gfx.root =
            hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
         hk_cmd_upload_draw_params(cmd, value, 0);
         hk_cmd_upload_draw_id(cmd, value);
         CHECK(hk_cmd_upload_constants(cmd, &f->vs, MESA_SHADER_VERTEX));
         CHECK(hk_cmd_upload_constants(cmd, &f->fs, MESA_SHADER_FRAGMENT));
         hk_upload_stat(cmd, draws, 1);
      }
#define SUM(field) totals.field += f->cmd.state.upload_stats.field
      SUM(draws); SUM(descriptor_binds); SUM(descriptor_noops);
      SUM(root_uploads); SUM(root_bytes); SUM(root_reuses);
      SUM(draw_param_uploads); SUM(draw_param_bytes); SUM(draw_param_reuses);
      SUM(draw_id_uploads); SUM(draw_id_bytes); SUM(draw_id_reuses);
      SUM(constant_uploads); SUM(constant_bytes); SUM(constant_reuses);
#undef SUM
      CHECK(f->cmd.vk.record_result == VK_SUCCESS);
   }
   const uint64_t elapsed = now_ns() - start;
   const uint64_t changes = (15 / change_every) + 1;
   CHECK(totals.draws == (uint64_t)batches * 16);
   CHECK(totals.descriptor_binds == totals.draws);
   CHECK(totals.descriptor_noops == (16 - changes) * batches);
   CHECK(f->cmd.state.gfx.descriptors.generation == changes);
   CHECK(totals.root_uploads == changes * batches);
   CHECK(totals.root_reuses == (16 - changes) * batches);
   CHECK(totals.draw_param_uploads == changes * batches);
   CHECK(totals.draw_param_reuses == (16 - changes) * batches);
   CHECK(totals.draw_id_uploads == changes * batches);
   CHECK(totals.draw_id_reuses == (16 - changes) * batches);
   CHECK(totals.constant_uploads == (uint64_t)batches * 2);
   CHECK(totals.constant_reuses == (uint64_t)batches * 30);
   f->cmd.state.upload_stats = totals;
   printf("%s batches=%u draws=%" PRIu64 " ns_per_draw=%.2f\n", name, batches,
          totals.draws, (double)elapsed / totals.draws);
   hk_cmd_print_upload_stats(&f->cmd);
   printf("generation_per_batch=%" PRIu64 " root_struct_bytes=%zu\n",
          f->cmd.state.gfx.descriptors.generation,
          sizeof(struct hk_root_descriptor_table));
}

static void
graphics_launch_replay_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_capacity = 64 * 1024;
   uint8_t *ioto_map = calloc(1, ioto_capacity);
   struct hk_api_shader *mesh_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_MESH, false));
   CHECK(ioto_map && mesh_api);
   mesh_api->vk.stage = MESA_SHADER_MESH;
   mesh_api->variants[HK_MESH_VARIANT_MAIN].compiled = true;
   mesh_api->variants[HK_MESH_VARIANT_MAIN].info.stage = MESA_SHADER_MESH;

   struct agx_va arena_va = {.addr = shader_base + 0x20000, .size_B = ioto_capacity};
   struct agx_bo arena_bo = {
      .dev = &f->dev.dev,
      .va = &arena_va,
      .size = ioto_capacity,
      .refcnt = 1,
   };
   struct agx_va shader_va = {.addr = shader_base + 0x40000, .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 4096,
      .refcnt = 1,
   };

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *hw_fs = &f->fs_api->variants[0];
   const struct hk_shader saved_vs = *hw_vs;
   const struct hk_shader saved_fs = *hw_fs;

   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = true;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 1;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   hw_fs->info.stage = MESA_SHADER_FRAGMENT;
   hw_fs->b.info.stage = MESA_SHADER_FRAGMENT;
   hw_fs->info.agx3_uses_root = true;
   hw_fs->info.agx3_root_uniform = 8;
   hw_fs->info.set_count = 1;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 16;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 16;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &shader_bo;
   linked_fs.b.entry_offset = 0x280;
   linked_fs.b.size = 256;
   linked_fs.b.nr_gprs = 16;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 16;
   linked_fs.b.g17p_colour_classes = 1;

   struct vk_instance inst = {0};
   list_inithead(&inst.debug_utils.callbacks);
   list_inithead(&inst.debug_utils.instance_callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   /* Errors raised below log through the physical device's instance. Keep
    * the fixture's physical device, which the later tests use as well. */
   CHECK(f->dev.vk.physical == &f->pdev.vk);
   struct vk_instance *const saved_instance = f->pdev.vk.instance;
   f->pdev.vk.instance = &inst;
   f->dev.dev.shader_base = shader_base;
   util_dynarray_init(&cmd->large_bos, NULL);

   const struct {
      enum agx_chip chip;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G16G, 1}, {AGX_CHIP_G17P, 1}, {AGX_CHIP_G17G, 1},
      {AGX_CHIP_G17S, 2}, {AGX_CHIP_G17C, 4}, {AGX_CHIP_G17D, 8},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      f->dev.dev.chip = chips[i].chip;
      f->dev.dev.params.num_clusters_total = chips[i].clusters;
      reset(f);
      cmd->vk.record_result = VK_SUCCESS;
      cmd->ioto = (struct hk_ioto_arena){
         .bo = &arena_bo,
         .map = ioto_map,
         .base = arena_va.addr,
         .capacity = ioto_capacity,
      };
      cmd->state.gfx.root = 0x800000;
      cmd->state.gfx.render.g17p_rt0_layout_supported = true;
      cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
         .tile_size = 32 * 32,
         .sample_size_B = 8,
         .nr_samples = 1,
         .max_sample_size_B = 64,
         .max_samples_per_tile = 2048,
         .max_bytes_per_tile = 32768,
      };

      /* VS: identical draw params keep loader_program stable across draws
       * with zero new Ioto emissions; changing draw params replays via the
       * recorded launch and cached loader without creating a second loader
       * (root at 0x800000 and draw_params at 0x100000 have separate bases). */
      hk_cmd_upload_draw_params(cmd, 7, 3);
      const uint64_t vs_prog1 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_prog1 != 0 && cmd->vk.record_result == VK_SUCCESS);
      CHECK(cmd->ioto.programs == 1);
      CHECK(cmd->state.gfx.g17p_ioto[0].admit.s == hw_vs);
      CHECK(cmd->state.gfx.g17p_ioto[0].admit.linked == &linked_vs);
      const struct hk_g17p_gfx_loader *vs_loader =
         cmd->state.gfx.g17p_ioto[0].loader;
      CHECK(vs_loader != NULL);

      hk_cmd_upload_draw_params(cmd, 7, 3);
      const uint64_t vs_prog2 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_prog2 == vs_prog1);
      CHECK(cmd->ioto.programs == 1);

      hk_cmd_upload_draw_params(cmd, 9, 4);
      const uint64_t vs_prog3 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_prog3 != 0 && vs_prog3 != vs_prog1);
      CHECK(cmd->ioto.programs == 2);
      CHECK(cmd->state.gfx.g17p_ioto[0].loader == vs_loader);

      /* Adding identical draw ID reuses draw_id_ptr and keeps loader_program
       * stable across consecutive draws. */
      hk_cmd_upload_draw_id(cmd, 5);
      const uint64_t vs_id1 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_id1 != 0 && cmd->ioto.programs == 3);
      hk_cmd_upload_draw_id(cmd, 5);
      const uint64_t vs_id2 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_id2 == vs_id1 && cmd->ioto.programs == 3);

      /* Evicting the launch slot still hits cached->admit on every chip. */
      const struct hk_g17p_gfx_loader *vs_id_loader =
         cmd->state.gfx.g17p_ioto[0].loader;
      cmd->state.gfx.g17p_launch_valid_mask[0] = 0;
      const uint64_t vs_prog4 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(vs_prog4 == vs_id1);
      CHECK(cmd->ioto.programs == 3);
      CHECK(cmd->state.gfx.g17p_ioto[0].loader == vs_id_loader);

      /* FS with mesh shader bound (no vertex shader): populates launch->hw_vs
       * and cached->admit.hw_vs and replays cleanly. */
      cmd->state.gfx.shaders[MESA_SHADER_VERTEX] = NULL;
      cmd->state.gfx.shaders[MESA_SHADER_MESH] = mesh_api;
      const uint64_t fs_mesh1 = hk_upload_usc_words(cmd, hw_fs, &linked_fs);
      CHECK(fs_mesh1 != 0 && cmd->vk.record_result == VK_SUCCESS);
      CHECK(cmd->state.gfx.g17p_ioto[1].admit.hw_vs ==
            &mesh_api->variants[HK_MESH_VARIANT_MAIN]);
      const uint32_t progs_after_mesh1 = cmd->ioto.programs;
      const uint64_t fs_mesh2 = hk_upload_usc_words(cmd, hw_fs, &linked_fs);
      CHECK(fs_mesh2 == fs_mesh1);
      CHECK(cmd->ioto.programs == progs_after_mesh1);

      /* M5 MSAA/MRT layout where g17p_rt0_layout_supported is false: M5 admits,
       * caches admission, and hits launch replay; HAL200 stays refused. */
      reset(f);
      cmd->vk.record_result = VK_SUCCESS;
      cmd->ioto = (struct hk_ioto_arena){
         .bo = &arena_bo,
         .map = ioto_map,
         .base = arena_va.addr,
         .capacity = ioto_capacity,
      };
      cmd->state.gfx.root = 0x800000;
      cmd->state.gfx.render.g17p_rt0_layout_supported = false;
      cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
         .tile_size = 32 * 16,
         .sample_size_B = 16,
         .nr_samples = 4,
         .max_sample_size_B = 64,
         .max_samples_per_tile = 2048,
         .max_bytes_per_tile = 32768,
      };
      const uint64_t msaa1 = hk_upload_usc_words(cmd, hw_fs, &linked_fs);
      if (agx_chip_g17_m5(chips[i].chip)) {
         CHECK(msaa1 != 0 && cmd->vk.record_result == VK_SUCCESS);
         CHECK(cmd->ioto.programs == 1);
         CHECK(cmd->state.gfx.g17p_ioto[1].admit.s == hw_fs);
         const struct hk_g17p_gfx_loader *msaa_loader =
            cmd->state.gfx.g17p_ioto[1].loader;
         CHECK(msaa_loader != NULL);
         const uint64_t msaa2 = hk_upload_usc_words(cmd, hw_fs, &linked_fs);
         CHECK(msaa2 == msaa1);
         CHECK(cmd->ioto.programs == 1);
         /* Moving the fragment root replays via the recorded launch + loader. */
         cmd->state.gfx.root = 0x801000;
         cmd->state.gfx.fs_root = 0;
         const uint64_t msaa3 = hk_upload_usc_words(cmd, hw_fs, &linked_fs);
         CHECK(msaa3 != 0 && msaa3 != msaa1);
         CHECK(cmd->ioto.programs == 2);
         CHECK(cmd->state.gfx.g17p_ioto[1].loader == msaa_loader);
      } else {
         CHECK(msaa1 == 0);
         CHECK(cmd->vk.record_result == VK_ERROR_FEATURE_NOT_PRESENT);
      }

      hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
      hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_fs);
   }

   /* Restore fixture state cleanly without invoking DRM BO free on stack BOs. */
   util_dynarray_fini(&cmd->large_bos);
   free(cmd->retained_set);
   cmd->retained_set = NULL;
   cmd->retained_set_capacity = 0;
   cmd->retained_set_count = 0;
   cmd->retained_inline_count = 0;
   memset(cmd->recent_retained_bos, 0, sizeof(cmd->recent_retained_bos));
   memset(&cmd->ioto, 0, sizeof(cmd->ioto));
   *hw_vs = saved_vs;
   *hw_fs = saved_fs;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.num_clusters_total = 0;
   f->dev.dev.shader_base = 0;
   f->pdev.vk.instance = saved_instance;
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   cmd->vk.record_result = VK_SUCCESS;
   free(mesh_api);
   free(ioto_map);
   reset(f);
}

static void
cached_root_snapshot_elision_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const enum agx_chip saved_chip = f->dev.dev.chip;
   const unsigned saved_debug = f->dev.dev.debug;

   /* HAL200 (G16G, G17P) and M5 use the CPU-cached HK_CMD_BO_ROOT pool:
    * identical roots reuse without a new allocation, and
    * root_fragment_snapshot_publish() is skipped unless AGX_DBG_VERIFY is set. */
   const enum agx_chip cached_chips[] = {AGX_CHIP_G16G, AGX_CHIP_G17P,
                                         AGX_CHIP_G17C};
   for (unsigned i = 0; i < ARRAY_SIZE(cached_chips); ++i) {
      reset(f);
      f->dev.dev.chip = cached_chips[i];
      f->dev.dev.debug = 0;
      cmd->uploader.root.cpu_cached = true;

      desc->root.sets[0] = 0x10000 + i * 0x100;
      const uint64_t r1 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r1 != 0);
      CHECK(desc->uploaded_root_cpu_cached);
      CHECK(cmd->state.gfx.root_cpu_cached);
      CHECK(cmd->state.gfx.root_fragment_snapshot_cpu == NULL);

      /* Identical root reuses r1 without populating a shadow snapshot. */
      const uint64_t r2 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r2 == r1);
      CHECK(cmd->state.gfx.root_fragment_snapshot_cpu == NULL);

      /* AGX_DBG_VERIFY populates the shadow snapshot on reuse and fresh upload. */
      f->dev.dev.debug = AGX_DBG_VERIFY;
      const uint64_t r3 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r3 == r1);
      CHECK(cmd->state.gfx.root_fragment_snapshot_cpu ==
            cmd->state.gfx.root_cpu);

      desc->root.sets[0] ^= 0x40;
      const uint64_t r4 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r4 != 0 && r4 != r1);
      CHECK(cmd->state.gfx.root_fragment_snapshot_cpu ==
            cmd->state.gfx.root_cpu);
   }

   /* G15 also uses CPU-cached HK_CMD_BO_ROOT and reuses identical roots
    * without a new allocation. */
   const enum agx_chip shared_cached_chips[] = {AGX_CHIP_G15G};
   for (unsigned i = 0; i < ARRAY_SIZE(shared_cached_chips); ++i) {
      reset(f);
      f->dev.dev.chip = shared_cached_chips[i];
      f->dev.dev.debug = 0;
      cmd->uploader.root.cpu_cached = true;

      desc->root.sets[0] = 0x30000 + i * 0x100;
      const uint64_t r1 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r1 != 0);
      CHECK(desc->uploaded_root_cpu_cached);
      CHECK(cmd->state.gfx.root_cpu_cached);
      const uint64_t r2 =
         hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      CHECK(r2 == r1);
   }

   /* Uncached (WC) roots must never reuse via memcmp readback and must retain
    * the CPU shadow snapshot on HAL200/M5. */
   reset(f);
   f->dev.dev.chip = AGX_CHIP_G16G;
   f->dev.dev.debug = 0;
   cmd->uploader.main.cpu_cached = false;
   cmd->uploader.root.cpu_cached = false;
   desc->root.sets[0] = 0x20000;
   const uint64_t wc1 =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(wc1 != 0);
   CHECK(!desc->uploaded_root_cpu_cached);
   CHECK(!cmd->state.gfx.root_cpu_cached);
   CHECK(cmd->state.gfx.root_fragment_snapshot_cpu == cmd->state.gfx.root_cpu);
   const uint64_t wc2 =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(wc2 != 0 && wc2 != wc1);
   CHECK(cmd->state.gfx.root_fragment_snapshot_cpu == cmd->state.gfx.root_cpu);

   f->dev.dev.chip = saved_chip;
   f->dev.dev.debug = saved_debug;
   cmd->uploader.main.cpu_cached = true;
   cmd->uploader.root.cpu_cached = true;
   reset(f);
}

static const uint8_t test_bind_tail[] = {
   0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
   0xa8, 0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf,
   0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
};

static void
seed_g15_bind_tail(struct hk_graphics_state *gfx)
{
   struct hk_g17p_prepared_bind_tail *prepared = &gfx->g17p_bind_tail;
   prepared->valid = true;
   prepared->fs_record_in_tail_valid = true;
   prepared->tail.length = sizeof(test_bind_tail);
   memcpy(prepared->tail.bytes, test_bind_tail, sizeof(test_bind_tail));
   gfx->direct_draw_fast.draw_state_offset = 0x104;
}

static const uint8_t *
check_g15_vdm_prefix(const uint8_t *start, uint32_t draw_state_offset)
{
   uint32_t header;
   memcpy(&header, start, sizeof(header));
   CHECK(header == AGX_VDM_STATE_UPDATE_HEADER);
   const uint8_t *tail = start + AGX_VDM_STATE_UPDATE_LENGTH;
   CHECK(memcmp(tail, test_bind_tail, sizeof(test_bind_tail)) == 0);
   uint32_t selector;
   memcpy(&selector, tail + sizeof(test_bind_tail), sizeof(selector));
   CHECK(selector == draw_state_offset);
   return tail + sizeof(test_bind_tail) + sizeof(selector);
}

static void
check_g15_indexed_fast_draw(struct fixture *f, struct hk_cs *cs,
                           struct hk_linked_shader *linked_vs)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_linked_shader linked_fs = {0};
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->dirty = gfx->shaders_dirty = gfx->linked_dirty = 0;
   gfx->root = hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root);
   hk_root_mark_clean(&gfx->descriptors);
   CHECK(hk_upload_usc_words(cmd, hk_bound_hw_vs(gfx), linked_vs));
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->fast_link_vs.valid = gfx->fast_link_fs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->render.first_draw_seen = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->g17p_vdm_update_memo.valid = true;
   gfx->g17p_vdm_update_memo.encoded.length = AGX_VDM_STATE_UPDATE_LENGTH;
   memcpy(gfx->g17p_vdm_update_memo.encoded.bytes, fast->vdm_words,
          sizeof(fast->vdm_words));
   gfx->index.buffer = (struct hk_addr_range){.addr = 0x123400000, .range = 64};
   gfx->index.size = AGX_INDEX_SIZE_U16;
   dyn->ia.primitive_restart_index = UINT16_MAX;
   dyn->vp.viewport_count = 1;
   cs->tib.sample_size_B = 8;
   cs->g17p_bind_tail.valid = true;
   cs->restart_index_set = false;

   const struct agx_draw draw = agx_draw_indexed(
      6, 1, 2, -3, 0, gfx->index.buffer.addr, gfx->index.buffer.range,
      gfx->index.size, true);

   /* Must not arm before the stream holds the active restart index. */
   hk_agx3_arm_direct_draw_fast(cmd, cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);

   cs->restart_index_set = true;
   cs->restart_index = 0x1234;
   hk_agx3_arm_direct_draw_fast(cmd, cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);

   cs->restart_index = UINT16_MAX;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   hk_agx3_arm_direct_draw_fast(cmd, cs, 0, draw, false, false, false, false);
   CHECK(!fast->valid);
   vk_dynamic_graphics_state_clear_dirty(dyn);

   hk_agx3_arm_direct_draw_fast(cmd, cs, 0, draw, false, false, false, false);
   CHECK(fast->valid && fast->indexed && !fast->emit_restart_record &&
         !fast->needs_bind_tail_on_vdm_update);
   CHECK(fast->push_bypass_ready);
   const uint32_t push[5] = {1, 2, 3, 4, 5};
   hk_CmdPushConstants(cb, vk_pipeline_layout_to_handle(&f->layout),
                       VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), push);
   const uint8_t *start = cs->current;
   const unsigned calls = cs->stats.calls;
   hk_CmdDrawIndexed(cb, 6, 1, 2, -3, 0);
   CHECK(cs->stats.calls == calls + 1 && fast->valid);
   CHECK(gfx->descriptors.root_change.bypass_launched);
   uint32_t header;
   memcpy(&header, start, sizeof(header));
   CHECK(header == AGX_VDM_STATE_UPDATE_HEADER);
   const uint8_t *record = start + AGX_VDM_STATE_UPDATE_LENGTH;
   uint32_t words[7];
   CHECK((const uint8_t *)cs->current == record + sizeof(words));
   memcpy(words, record, sizeof(words));
   CHECK(words[0] == (fast->draw_header_word | 1) && words[1] == 0x23400004);
   CHECK(words[2] == 6 && words[3] == 1 && (int32_t)words[4] == -3);
   CHECK(words[5] == 14 && words[6] == 0);
}

static void
direct_draw_fast_path_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_descriptor_state *desc = &cmd->state.gfx.descriptors;
   const VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);
   const VkPipelineLayout layout = vk_pipeline_layout_to_handle(&f->layout);

   /* 1. Direct hk_CmdPushConstants: 4/8/16/32B specialization + no-op elision. */
   reset(f);
   const uint32_t v4 = 0x11223344u;
   const uint64_t v8 = UINT64_C(0x5566778899aabbcc);
   const uint32_t v16[4] = {1u, 2u, 3u, 4u};
   const uint32_t v32[8] = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u};

   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &v4);
   CHECK(desc->generation == 1);
   CHECK(desc->non_push_generation == 0);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);
   CHECK(desc->push_written_dwords == 0x1u);
   CHECK(memcmp(desc->root.push, &v4, 4) == 0);

   /* Identical re-push must be a no-op (generation and dirty state intact). */
   hk_root_mark_clean(desc);
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 4, &v4);
   CHECK(desc->generation == 1);
   CHECK(!hk_root_dirty(desc));

   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 8, 8, &v8);
   CHECK(desc->generation == 2);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);
   CHECK(memcmp(desc->root.push + 8, &v8, 8) == 0);
   hk_root_mark_clean(desc);
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 8, 8, &v8);
   CHECK(desc->generation == 2);
   CHECK(!hk_root_dirty(desc));

   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 16, 16, v16);
   CHECK(desc->generation == 3);
   CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_PUSH);
   CHECK(memcmp(desc->root.push + 16, v16, 16) == 0);
   hk_root_mark_clean(desc);
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 16, 16, v16);
   CHECK(desc->generation == 3);
   CHECK(!hk_root_dirty(desc));

   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 32, 32, v32);
   CHECK(desc->generation == 4);
   CHECK(memcmp(desc->root.push + 32, v32, 32) == 0);
   hk_root_mark_clean(desc);
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 32, 32, v32);
   CHECK(desc->generation == 4);
   CHECK(!hk_root_dirty(desc));

   /* Compute stage updates identity_copy4_push_mask and cs descriptors. */
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, v16);
   CHECK(cmd->state.cs.descriptors.generation == 1);
   CHECK(cmd->state.cs.descriptors.identity_copy4_push_mask == 0xffffu);

   /* A 16-byte write overlapping both prior ranges changes dwords 5 and 8
    * but preserves the two between them. A fragment program reading only
    * those two can keep its uploaded root until a write reaches them. */
   const uint32_t overlap[] = {0x11, v16[2], v16[3], 0x22};
   const VkPushConstantsInfoKHR update = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .layout = layout, .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .offset = 20, .size = sizeof(overlap), .pValues = overlap,
   };
   hk_CmdPushConstants2KHR(cb, &update);
   const uint64_t changed = BITFIELD64_BIT(5) | BITFIELD64_BIT(8);
   const uint64_t fs_reads = BITFIELD64_RANGE(6, 2);
   CHECK(desc->root_change.push_dirty_dwords == changed);
   CHECK(hk_root_reads_ignore_dirty(HK_ROOT_READS_PUSH, 0, fs_reads, desc));
   CHECK(!hk_root_reads_ignore_dirty(HK_ROOT_READS_PUSH, 0, 0, desc));
   CHECK(cmd->state.cs.descriptors.generation == 1);

   hk_root_mark_push_launched(desc);
   const uint64_t generation = desc->generation;
   hk_CmdPushConstants2KHR(cb, &update);
   CHECK(desc->generation == generation && desc->root_change.bypass_launched);
   CHECK(desc->root_change.push_dirty_dwords == changed);

   const uint32_t pair[] = {overlap[0], 0x33};
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL_GRAPHICS, 20, 8, pair);
   CHECK(desc->root_change.push_dirty_dwords == (changed | BITFIELD64_BIT(6)));
   CHECK(!desc->root_change.bypass_launched);
   CHECK(!hk_root_reads_ignore_dirty(HK_ROOT_READS_PUSH, 0, fs_reads, desc));

   hk_root_mark_clean(desc);
   const uint32_t last_pair[] = {0, 0x44};
   hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_ALL_GRAPHICS,
                       HK_MAX_PUSH_SIZE - sizeof(last_pair),
                       sizeof(last_pair), last_pair);
   CHECK(desc->root_change.push_dirty_dwords == BITFIELD64_BIT(63));
   CHECK((desc->push_written_dwords & BITFIELD64_RANGE(62, 2)) ==
         BITFIELD64_RANGE(62, 2));

   /* 2. Pre-baked push-bypass Ioto template matches hk_agx3_try_push_only_vs_program()
    * byte-for-byte on both G17P (HAL200) and G17S (M5 HAL300), and armed
    * hk_CmdDraw() emits identical VDM + Ioto + push bytes and updates state. */
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_capacity = 64 * 1024;
   uint8_t *ioto_map = calloc(1, ioto_capacity);
   uint8_t *vdm_buf = calloc(1, 16384);
   CHECK(ioto_map && vdm_buf);

   struct agx_va arena_va = {.addr = shader_base + 0x20000, .size_B = ioto_capacity};
   struct agx_bo arena_bo = {
      .dev = &f->dev.dev,
      .va = &arena_va,
      .size = ioto_capacity,
      .refcnt = 1,
   };
   struct agx_va shader_va = {.addr = shader_base + 0x40000, .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 4096,
      .refcnt = 1,
   };

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   const struct hk_shader saved_vs = *hw_vs;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.set_count = 0;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 16,
      .halfs = 10, /* 20 bytes (> 16B inline-imm cap): exercises uploader.main bypass */
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 16;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 16;

   struct vk_instance inst = {0};
   list_inithead(&inst.debug_utils.callbacks);
   list_inithead(&inst.debug_utils.instance_callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   struct vk_instance *const saved_instance = f->pdev.vk.instance;
   f->pdev.vk.instance = &inst;
   f->dev.dev.shader_base = shader_base;
   util_dynarray_init(&cmd->large_bos, NULL);

   const struct {
      enum agx_chip chip;
      unsigned clusters;
   } chips[] = {
      {AGX_CHIP_G15S, 2},
      {AGX_CHIP_G17P, 1},
      {AGX_CHIP_G17S, 2},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      f->dev.dev.chip = chips[i].chip;
      f->dev.dev.params.num_clusters_total = chips[i].clusters;
      reset(f);
      cmd->vk.record_result = VK_SUCCESS;
      cmd->ioto = (struct hk_ioto_arena){
         .bo = &arena_bo,
         .map = ioto_map,
         .base = arena_va.addr,
         .capacity = ioto_capacity,
      };
      cmd->state.gfx.root = 0x800000;
      cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
         .tile_size = 32 * 32,
         .sample_size_B = 8,
         .nr_samples = 1,
         .max_sample_size_B = 64,
         .max_samples_per_tile = 2048,
         .max_bytes_per_tile = 32768,
      };

      /* Initial upload records the launch and loader. */
      const uint64_t p0 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
      CHECK(p0 != 0 && cmd->vk.record_result == VK_SUCCESS);

      /* First bypass draw via reference path establishes bypass_loader. */
      const uint32_t push_a[5] = {0x101u, 0x202u, 0x303u, 0x404u, 0x505u};
      hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 20, push_a);
      const uint64_t p_ref1 =
         hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs);
      CHECK(p_ref1 != 0);
      hk_root_mark_bypass_launched(desc);

      /* Prepare fast-path template. */
      struct hk_agx3_direct_draw_fast *fast = &cmd->state.gfx.direct_draw_fast;
      memset(fast, 0, sizeof(*fast));
      CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
      CHECK(!fast->push_inline_imm);
      CHECK(fast->push_min_B == 0 && fast->push_size_B == 20);
      CHECK(fast->push_reloc_count >= 1);
      CHECK(fast->push_range_count == 1);

      /* Compare reference vs fast-path Ioto bytes for identical push VA. */
      const uint32_t saved_main_off = cmd->uploader.main.offset;
      const uint32_t saved_ioto_cur = cmd->ioto.cursor;
      const uint32_t push_b[5] = {0xaaaa0001u, 0xbbbb0002u, 0xcccc0003u,
                                  0xdddd0004u, 0xeeee0005u};
      hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 20, push_b);
      const uint64_t p_ref2 =
         hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs);
      CHECK(p_ref2 != 0);
      uint8_t ref_ioto[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
      memcpy(ref_ioto, ioto_map + (p_ref2 - arena_va.addr), fast->ioto_length);

      /* Rewind both uploaders and execute the armed fast-path hk_CmdDraw. */
      cmd->uploader.main.offset = saved_main_off;
      cmd->ioto.cursor = saved_ioto_cur;
      cmd->state.gfx.g17p_ioto[0].loader_program = p_ref1;

      struct hk_cs cs = {0};
      cs.type = HK_CS_VDM;
      cs.start = vdm_buf;
      cs.current = vdm_buf;
      cs.end = vdm_buf + 16384;
      cs.chunk.cpu = vdm_buf;
      cs.chunk.gpu = 0x900000;
      cs.g17p_bind_tail.valid = true;
      cs.g17p_bind_tail.state_compact = 0x12340;
      cs.m5_ppp_emitted_valid = true;
      cs.g17p_primitive_bound = 16;
      cmd->current_cs.gfx = &cs;

      fast->cs = &cs;
      fast->cs_chunk_gpu = cs.chunk.gpu;
      fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
      fast->non_dynbuf_generation = desc->non_dynbuf_generation;
      fast->vertex_buffer_generation = cmd->state.gfx.vertex_buffer_generation;
      fast->root = cmd->state.gfx.root;
      fast->sync_epoch = cmd->sync.epoch;
      fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
      fast->is_native_agx3 = agx_chip_native_agx3(chips[i].chip);
      fast->needs_bind_tail_on_vdm_update =
         fast->is_native_agx3 && !agx_chip_native_hal200(chips[i].chip);
      if (fast->needs_bind_tail_on_vdm_update)
         seed_g15_bind_tail(&cmd->state.gfx);
      fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
      fast->draw_header_word =
         (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
         ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
      fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
      fast->vdm_raw_template = 0;
      CHECK(fast->push_bypass_ready);
      fast->valid = true;

      /* Push-dirty direct draw: emits 28B VDM state update (+ cached bind
       * tail + 4B draw-state selector on G15) + direct draw. */
      hk_CmdDraw(cb, 6, 1, 0, 0);
      CHECK(cs.stats.calls == 1 && cs.stats.cmds == 1);
      CHECK(desc->root_change.bypass_launched);
      CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == p_ref2);
      CHECK(memcmp(ioto_map + (p_ref2 - arena_va.addr), ref_ioto,
                   fast->ioto_length) == 0);
      CHECK(memcmp((uint8_t *)cmd->uploader.main.map + saved_main_off, push_b,
                   20) == 0);
      const size_t after_push_draw = (uint8_t *)cs.current - vdm_buf;
      if (fast->is_native_agx3) {
         const uint8_t *draw = fast->needs_bind_tail_on_vdm_update
            ? check_g15_vdm_prefix(vdm_buf, fast->draw_state_offset)
            : vdm_buf + AGX_VDM_STATE_UPDATE_LENGTH;
         uint32_t w[4];
         CHECK(vdm_buf + after_push_draw == draw + sizeof(w));
         memcpy(w, draw, sizeof(w));
         CHECK(w[0] == fast->draw_header_word && w[1] == 6 && w[2] == 1 &&
               w[3] == 0);
      } else {
         CHECK(after_push_draw > AGX_VDM_STATE_UPDATE_LENGTH);
      }

      /* Clean repeat draw (no push change): skips VDM state update, bind tail
       * & Ioto on both HAL200 and G15! */
      const uint32_t ioto_before_clean = cmd->ioto.programs;
      const uint32_t main_before_clean = cmd->uploader.main.offset;
      hk_CmdDraw(cb, 12, 2, 3, 0);
      CHECK(cs.stats.calls == 2 && cs.stats.cmds == 2);
      CHECK(cmd->ioto.programs == ioto_before_clean);
      CHECK(cmd->uploader.main.offset == main_before_clean);
      if (fast->is_native_agx3) {
         CHECK((size_t)((uint8_t *)cs.current - vdm_buf) ==
               after_push_draw + 16);
         uint32_t w[4];
         memcpy(w, vdm_buf + after_push_draw, sizeof(w));
         CHECK(w[0] == fast->draw_header_word && w[1] == 12 && w[2] == 2 &&
               w[3] == 3);
      }

      /* Zero-count draw is a fast no-op. */
      const void *cur_before_zero = cs.current;
      hk_CmdDraw(cb, 0, 1, 0, 0);
      CHECK(cs.current == cur_before_zero);
      CHECK(cs.stats.calls == 2);

      /* A pushed UBO changed between cached draws is uploaded only by the
       * general path's push-descriptor flush, so the cached draw must not
       * record over the stale set. */
      {
         struct hk_descriptor_set_layout *push_layout = calloc(
            1, sizeof(*push_layout) + sizeof(push_layout->binding[0]));
         struct hk_push_descriptor_set *push_set =
            calloc(1, sizeof(*push_set));
         CHECK(push_layout && push_set);
         push_layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
         push_layout->vk.flags =
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
         push_layout->non_variable_descriptor_buffer_size = 64;
         push_layout->max_buffer_size = 64;
         push_layout->binding_count = 1;
         push_layout->binding[0] = (struct hk_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .array_size = 1,
            .offset = 0,
            .stride = sizeof(struct hk_buffer_address),
         };
         struct vk_pipeline_layout push_pl = {0};
         push_pl.base.type = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
         push_pl.set_layouts[0] = &push_layout->vk;

         struct hk_buffer ubo = {0};
         ubo.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         ubo.vk.base.device = &f->dev.vk;
         ubo.vk.device_address = 0xa00000;
         ubo.vk.size = 4096;

         desc->push[0] = push_set;
         VkDescriptorBufferInfo bi = {
            .buffer = hk_buffer_to_handle(&ubo),
            .offset = 256,
            .range = 64,
         };
         VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &bi,
         };
         VkPushDescriptorSetInfoKHR push_info = {
            .sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR,
            .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
            .layout = vk_pipeline_layout_to_handle(&push_pl),
            .set = 0,
            .descriptorWriteCount = 1,
            .pDescriptorWrites = &write,
         };

         const uint64_t root_set0 = desc->root.sets[0];
         const uint64_t npg = desc->non_push_generation;
         hk_CmdPushDescriptorSet2KHR(cb, &push_info);
         CHECK(desc->push_dirty == BITFIELD_BIT(0));
         CHECK(desc->non_push_generation == npg);
         CHECK(desc->root.sets[0] == root_set0);
         CHECK(fast->valid);

         /* With the push pending the cached draw declines and the general
          * path flushes the new set; without the guard the cached draw
          * records here over the old root.sets[0]. The general path cannot
          * finish the draw in this fixture, so no command is counted. */
         const void *cur_before_push = cs.current;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.current == cur_before_push);
         CHECK(cs.stats.calls == 2);
         CHECK(desc->push_dirty == 0);
         CHECK(desc->root.sets[0] != root_set0);
         CHECK(desc->non_push_generation != npg);
         cmd->vk.record_result = VK_SUCCESS;

         /* The flushed set invalidated the cached draw until it re-arms. */
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.current == cur_before_push);
         CHECK(cs.stats.calls == 2);
         cmd->vk.record_result = VK_SUCCESS;

         hk_push_descriptor_set_reset_upload(push_set);
         desc->push[0] = NULL;
         desc->push_active = 0;
         free(push_set);
         free(push_layout);
      }

      /* Only the draw that armed the cached direct draw may leave it valid.
       * A vertex shader bind followed by a draw that consumes the dirty bits
       * without re-arming (an indirect draw) must not let a later direct
       * draw reuse what the old shader published: the new one reads
       * firstInstance. */
      {
         struct vk_dynamic_graphics_state *dyn =
            &cmd->vk.dynamic_graphics_state;
         struct hk_buffer args = {0};
         args.vk.base.type = VK_OBJECT_TYPE_BUFFER;
         args.vk.base.device = &f->dev.vk;
         args.vk.device_address = 0xb00000;
         args.vk.size = 4096;

         /* Re-admit the cached draw over the current state. */
         hk_root_mark_clean(desc);
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->valid = true;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.stats.calls == 3);

         struct hk_api_shader *base_vs =
            calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, false));
         CHECK(base_vs);
         base_vs->vk.stage = MESA_SHADER_VERTEX;
         base_vs->variants[HK_VS_VARIANT_HW] = *hw_vs;
         base_vs->variants[HK_VS_VARIANT_HW].b.info.uses_base_param = true;

         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, base_vs);
         CHECK(!fast->valid);

         /* A dirty draw that does not re-arm leaves the cached draw dropped
          * even if the cache was still standing when it started. */
         fast->valid = true;
         hk_CmdDrawIndirect(cb, hk_buffer_to_handle(&args), 0, 1, 16);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;

         /* The indirect draw consumed the dirty bits; the direct draw with a
          * new firstInstance still takes the general path. */
         vk_dynamic_graphics_state_clear_dirty(dyn);
         cmd->state.gfx.dirty = 0;
         cmd->state.gfx.shaders_dirty = 0;
         cmd->state.gfx.linked_dirty = 0;
         hk_root_mark_clean(desc);
         const uint32_t calls_before = cs.stats.calls;
         hk_CmdDraw(cb, 6, 1, 0, 7);
         CHECK(cs.stats.calls == calls_before);
         cmd->vk.record_result = VK_SUCCESS;

         hk_cmd_bind_graphics_shader(cmd, MESA_SHADER_VERTEX, f->vs_api);
         free(base_vs);
      }

      /* A cached draw armed while a stage was bound without image-view minLod
       * emulation stands for that shader. Once the device creates a view with
       * minLod > base, hk_draw_impl() switches the stage to its emulating
       * twin, so the cached draw must decline and leave the draw to it. */
      {
         struct vk_dynamic_graphics_state *dyn =
            &cmd->vk.dynamic_graphics_state;
         vk_dynamic_graphics_state_clear_dirty(dyn);
         cmd->state.gfx.dirty = 0;
         cmd->state.gfx.shaders_dirty = 0;
         cmd->state.gfx.linked_dirty = 0;
         hk_root_mark_clean(desc);
         cs.g17p_bind_tail.valid = true;
         cs.g17p_bind_tail.state_compact = fast->bind_tail_compact;
         cs.m5_ppp_emitted_valid = true;
         fast->cs = &cs;
         fast->cs_chunk_gpu = cs.chunk.gpu;
         fast->dyn_generation = dyn->generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->vertex_buffer_generation =
            cmd->state.gfx.vertex_buffer_generation;
         fast->root = cmd->state.gfx.root;
         fast->sync_epoch = cmd->sync.epoch;
         fast->min_lod_free_stages = BITFIELD_BIT(MESA_SHADER_FRAGMENT);
         fast->valid = true;
         CHECK(!p_atomic_read(&f->pdev.min_lod_emulation));

         /* Emulation not yet needed: the cached draw still records. */
         const uint32_t calls_armed = cs.stats.calls;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.stats.calls == calls_armed + 1);
         CHECK(fast->valid);

         /* The device needs emulation now: the cached draw declines and the
          * general path records the draw, which drops the cached draw or
          * re-arms it over the stages it bound. Without the guard the cached
          * draw records and stays armed over the minLod-free stage. */
         p_atomic_set(&f->pdev.min_lod_emulation, 1);
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(!fast->valid || fast->min_lod_free_stages !=
                                  BITFIELD_BIT(MESA_SHADER_FRAGMENT));
         cmd->vk.record_result = VK_SUCCESS;

         p_atomic_set(&f->pdev.min_lod_emulation, 0);
         fast->min_lod_free_stages = 0;
      }

      /* 3. Static depth_bias.enable and non-ordered cs.m5_continued_pass hit
       * the fast path, while dirty depth-bias state and cs.m5_ordered fall
       * back cleanly. */
      {
         struct vk_dynamic_graphics_state *dyn =
            &cmd->vk.dynamic_graphics_state;
         vk_dynamic_graphics_state_clear_dirty(dyn);
         cmd->state.gfx.dirty = 0;
         cmd->state.gfx.shaders_dirty = 0;
         cmd->state.gfx.linked_dirty = 0;
         hk_root_mark_clean(desc);
         cs.g17p_bind_tail.valid = true;
         cs.g17p_bind_tail.state_compact = fast->bind_tail_compact;
         cs.m5_ppp_emitted_valid = true;

         dyn->rs.depth_bias.enable = true;
         dyn->rs.depth_bias.constant_factor = 1.5f;
         dyn->rs.depth_bias.slope_factor = 2.0f;
         fast->cs = &cs;
         fast->cs_chunk_gpu = cs.chunk.gpu;
         fast->dyn_generation = dyn->generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->vertex_buffer_generation =
            cmd->state.gfx.vertex_buffer_generation;
         fast->root = cmd->state.gfx.root;
         fast->sync_epoch = cmd->sync.epoch;
         fast->valid = true;

         /* Repeated draws with static depth_bias.enable hit the fast path. */
         const uint32_t calls0 = cs.stats.calls;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         hk_CmdDraw(cb, 9, 1, 0, 0);
         CHECK(cs.stats.calls == calls0 + 2);
         CHECK(fast->valid);

         /* Mutating depth-bias dynamic state must decline the fast path. */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
         dyn->generation++;
         const void *cur_before = cs.current;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.current == cur_before);
         CHECK(cs.stats.calls == calls0 + 2);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;

         dyn->rs.depth_bias.enable = false;
         vk_dynamic_graphics_state_clear_dirty(dyn);
         cmd->state.gfx.dirty = 0;
         cmd->state.gfx.shaders_dirty = 0;
         cmd->state.gfx.linked_dirty = 0;
         hk_root_mark_clean(desc);
         cs.g17p_bind_tail.valid = true;
         cs.g17p_bind_tail.state_compact = fast->bind_tail_compact;
         cs.m5_ppp_emitted_valid = true;

         /* Non-ordered continued pass hits the fast path (bypasses
          * hk_flush_gfx_state()). */
         cs.m5_continued_pass = true;
         cs.m5_ordered = false;
         cs.m5_shader_writes_memory = false;
         cmd->state.gfx.shaders_write_memory = true;
         fast->dyn_generation = dyn->generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->valid = true;
         const uint32_t calls_cont = cs.stats.calls;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.stats.calls == calls_cont + 1);
         CHECK(!cs.m5_shader_writes_memory);
         CHECK(fast->valid);

         /* Ordered continuation must fall back to hk_draw_impl() so
          * hk_flush_gfx_state() runs hk_m5_ordered_draw_hazard() and refuses
          * to re-arm the fast path. */
         cs.m5_ordered = true;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cs.m5_shader_writes_memory);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;

         cmd->state.gfx.shaders_write_memory = false;
         cs.m5_shader_writes_memory = false;
         cs.m5_continued_pass = false;
         cs.m5_ordered = false;
      }

      if (chips[i].chip == AGX_CHIP_G15S)
         check_g15_indexed_fast_draw(f, &cs, &linked_vs);

      /* 4. Dynamic UBO offset bypass (HK_ROOT_DIRTY_DYNBUF): patches root
       * dynamic_buffers[] Ioto addresses across distinct offsets matching
       * hk_agx3_try_push_only_vs_program() byte-for-byte, respects FS/VS root
       * read masks, and falls back atomically on null/misaligned/OOB/overflow
       * descriptors. */
      {
         struct hk_shader dyn_vs = saved_vs;
         dyn_vs.info.stage = MESA_SHADER_VERTEX;
         dyn_vs.b.info.stage = MESA_SHADER_VERTEX;
         dyn_vs.info.agx3_uses_root = false;
         dyn_vs.info.agx3_root_uniform = 8;
         dyn_vs.info.set_count = 0;
         dyn_vs.b.info.agx3_root_uniform_usage_valid = true;
         dyn_vs.b.info.agx3_main_uses_root_uniform = false;
         dyn_vs.b.info.agx3_uniform_dma_count = 1;
         dyn_vs.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_BUFFER,
            .pointer = dyn_vs.info.agx3_root_uniform,
            .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
            .offset_B = 16,
            .dest = 16,
            .halfs = 8, /* 16 bytes inside dynamic_buffers[0] */
         };
         dyn_vs.agx3_vdm_state_update.source_layout =
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

         struct hk_linked_shader dyn_linked_vs = {0};
         dyn_linked_vs.b.bo = &shader_bo;
         dyn_linked_vs.b.entry_offset = 0x80;
         dyn_linked_vs.b.size = 256;
         dyn_linked_vs.b.nr_gprs = 16;
         dyn_linked_vs.b.g17p_compiler_d_valid = true;
         dyn_linked_vs.b.g17p_compiler_d = 16;

         reset(f);
         cmd->vk.record_result = VK_SUCCESS;
         cmd->ioto = (struct hk_ioto_arena){
            .bo = &arena_bo,
            .map = ioto_map,
            .base = arena_va.addr,
            .capacity = ioto_capacity,
         };
         cmd->state.gfx.root = 0x800000;
         cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
            .tile_size = 32 * 32,
            .sample_size_B = 8,
            .nr_samples = 1,
            .max_sample_size_B = 64,
            .max_samples_per_tile = 2048,
            .max_bytes_per_tile = 32768,
         };

         bind(f, 0, VK_SHADER_STAGE_ALL_GRAPHICS);
         hk_root_mark_clean(desc);
         const uint64_t pd0 = hk_upload_usc_words(cmd, &dyn_vs, &dyn_linked_vs);
         CHECK(pd0 != 0 && cmd->vk.record_result == VK_SUCCESS);

         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, &dyn_vs, &dyn_linked_vs,
                                                fast));
         CHECK(fast->dynbuf_bypass_ready);
         CHECK(fast->dynbuf_range_count == 1);
         CHECK(fast->dynbuf_reloc_count >= 1);
         CHECK(fast->push_range_count == 0);
         CHECK(fast->push_reloc_count == 0);

         struct hk_cs dcs = {0};
         dcs.type = HK_CS_VDM;
         dcs.start = vdm_buf;
         dcs.current = vdm_buf;
         dcs.end = vdm_buf + 16384;
         dcs.chunk.cpu = vdm_buf;
         dcs.chunk.gpu = 0x910000;
         dcs.g17p_bind_tail.valid = true;
         dcs.g17p_bind_tail.state_compact = 0x22340;
         dcs.m5_ppp_emitted_valid = true;
         dcs.g17p_primitive_bound = 16;
         cmd->current_cs.gfx = &dcs;

         fast->cs = &dcs;
         fast->cs_chunk_gpu = dcs.chunk.gpu;
         fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->vertex_buffer_generation =
            cmd->state.gfx.vertex_buffer_generation;
         fast->root = cmd->state.gfx.root;
         fast->sync_epoch = cmd->sync.epoch;
         fast->bind_tail_compact = dcs.g17p_bind_tail.state_compact;
         fast->is_native_agx3 = agx_chip_native_agx3(chips[i].chip);
         fast->needs_bind_tail_on_vdm_update =
            fast->is_native_agx3 && !agx_chip_native_hal200(chips[i].chip);
         if (fast->needs_bind_tail_on_vdm_update)
            seed_g15_bind_tail(&cmd->state.gfx);
         fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
         fast->draw_header_word =
            (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
            ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
         fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
         fast->vdm_raw_template = 0;
         fast->valid = true;

         /* Distinct dynamic offsets 64 and 256 match reference Ioto bytes
          * byte-for-byte with zero main-pool upload. */
         const uint32_t offsets[] = {64u, 256u};
         for (unsigned oi = 0; oi < ARRAY_SIZE(offsets); ++oi) {
            bind(f, offsets[oi], VK_SHADER_STAGE_ALL_GRAPHICS);
            CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_DYNBUF);
            CHECK(!desc->root_change.bypass_launched);
            CHECK(desc->non_dynbuf_generation == fast->non_dynbuf_generation);

            const uint32_t saved_main_off = cmd->uploader.main.offset;
            const uint32_t saved_ioto_cur = cmd->ioto.cursor;
            const uint64_t saved_prog =
               cmd->state.gfx.g17p_ioto[0].loader_program;
            const uint64_t saved_addr =
               cmd->state.gfx.g17p_ioto[0]
                  .loader_ranges[fast->dynbuf_ranges[0].range]
                  .address;

            const uint64_t p_ref =
               hk_agx3_try_push_only_vs_program(cmd, &dyn_vs, &dyn_linked_vs);
            CHECK(p_ref != 0 && p_ref != saved_prog);
            uint8_t ref_ioto[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
            memcpy(ref_ioto, ioto_map + (p_ref - arena_va.addr),
                   fast->ioto_length);

            /* Rewind and run armed fast-path hk_CmdDraw. */
            cmd->uploader.main.offset = saved_main_off;
            cmd->ioto.cursor = saved_ioto_cur;
            cmd->state.gfx.g17p_ioto[0].loader_program = saved_prog;
            cmd->state.gfx.g17p_ioto[0]
               .loader_ranges[fast->dynbuf_ranges[0].range]
               .address = saved_addr;

            const uint32_t calls_before = dcs.stats.calls;
            const uint8_t *start = dcs.current;
            hk_CmdDraw(cb, 6, 1, 0, 0);
            CHECK(dcs.stats.calls == calls_before + 1);
            CHECK(fast->valid);
            if (fast->needs_bind_tail_on_vdm_update) {
               const uint8_t *record =
                  check_g15_vdm_prefix(start, fast->draw_state_offset);
               uint32_t words[4];
               CHECK((const uint8_t *)dcs.current == record + sizeof(words));
               memcpy(words, record, sizeof(words));
               CHECK(words[0] == fast->draw_header_word && words[1] == 6 &&
                     words[2] == 1 && words[3] == 0);
            }
            CHECK(cmd->uploader.main.offset == saved_main_off);
            CHECK(desc->root_change.dirty_mask == HK_ROOT_DIRTY_DYNBUF);
            CHECK(desc->root_change.bypass_launched);
            CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == p_ref);
            CHECK(cmd->state.gfx.g17p_ioto[0]
                     .loader_ranges[fast->dynbuf_ranges[0].range]
                     .address == 0x400000 + offsets[oi] + 16);
            CHECK(memcmp(ioto_map + (p_ref - arena_va.addr), ref_ioto,
                         fast->ioto_length) == 0);
         }

         /* Identical repeat draw skips VDM state update and Ioto allocation. */
         const uint32_t ioto_before_rep = cmd->ioto.programs;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(cmd->ioto.programs == ioto_before_rep);
         CHECK(fast->valid);

         /* FS reading a disjoint dynbuf slot (slot 1) still hits fast path. */
         fast->fs_dynbuf_reads = BITFIELD64_BIT(1);
         bind(f, 320, VK_SHADER_STAGE_ALL_GRAPHICS);
         const uint32_t calls_disjoint = dcs.stats.calls;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(dcs.stats.calls == calls_disjoint + 1);
         CHECK(fast->valid);

         /* FS reading the dirty dynbuf slot (slot 0) must fall back cleanly. */
         fast->fs_dynbuf_reads = BITFIELD64_BIT(0);
         bind(f, 384, VK_SHADER_STAGE_ALL_GRAPHICS);
         const uint32_t ioto_before_fs = cmd->ioto.cursor;
         const void *cur_before_fs = dcs.current;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(dcs.current == cur_before_fs);
         CHECK(cmd->ioto.cursor == ioto_before_fs);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;

         /* VS general root reading the dirty dynbuf slot must fall back. */
         vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
         cmd->state.gfx.dirty = 0;
         cmd->state.gfx.shaders_dirty = 0;
         cmd->state.gfx.linked_dirty = 0;
         dcs.g17p_bind_tail.valid = true;
         dcs.m5_ppp_emitted_valid = true;
         fast->fs_dynbuf_reads = 0;
         fast->vs_has_general_root = true;
         fast->vs_dynbuf_reads = BITFIELD64_BIT(0);
         fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->valid = true;
         bind(f, 448, VK_SHADER_STAGE_ALL_GRAPHICS);
         const uint32_t ioto_before_vs = cmd->ioto.cursor;
         const void *cur_before_vs = dcs.current;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(dcs.current == cur_before_vs);
         CHECK(cmd->ioto.cursor == ioto_before_vs);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;
         fast->vs_has_general_root = false;
         fast->vs_dynbuf_reads = 0;

         /* Null, misaligned, OOB, zero-size, and overflow descriptors must
          * fall back before emitting any bytes or advancing Ioto/main cursors. */
         const struct {
            uint64_t base_addr;
            uint32_t size;
            uint64_t range_offset;
         } bad_cases[] = {
            {0, 4096, 16},                         /* null base_addr */
            {0x400002, 4096, 16},                  /* misaligned base_addr */
            {0x400000, 28, 16},                    /* OOB: 28 < 16 + 16 */
            {AGX_ZERO_PAGE_ADDRESS, 0, 16},        /* zero size */
            {0x400000, 4096, 2},                   /* misaligned offset */
            {0x400000, 4096, UINT64_MAX - 8},      /* offset + span overflow */
            {UINT64_MAX - 15, 4096, 16},           /* base + end overflow */
         };
         for (unsigned bi = 0; bi < ARRAY_SIZE(bad_cases); ++bi) {
            vk_dynamic_graphics_state_clear_dirty(
               &cmd->vk.dynamic_graphics_state);
            cmd->state.gfx.dirty = 0;
            cmd->state.gfx.shaders_dirty = 0;
            cmd->state.gfx.linked_dirty = 0;
            dcs.g17p_bind_tail.valid = true;
            dcs.m5_ppp_emitted_valid = true;
            desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
               .base_addr = bad_cases[bi].base_addr,
               .size = bad_cases[bi].size,
            };
            hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
            fast->dynbuf_ranges[0].offset = bad_cases[bi].range_offset;
            fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
            fast->non_dynbuf_generation = desc->non_dynbuf_generation;
            fast->valid = true;

            const uint32_t ioto_cur = cmd->ioto.cursor;
            const uint32_t main_off = cmd->uploader.main.offset;
            const void *vdm_cur = dcs.current;
            const uint32_t calls_bad = dcs.stats.calls;
            hk_CmdDraw(cb, 6, 1, 0, 0);
            CHECK(dcs.current == vdm_cur);
            CHECK(dcs.stats.calls == calls_bad);
            CHECK(cmd->ioto.cursor == ioto_cur);
            CHECK(cmd->uploader.main.offset == main_off);
            CHECK(!desc->root_change.bypass_launched);
            CHECK(!fast->valid);
            cmd->vk.record_result = VK_SUCCESS;
         }

         cmd->current_cs.gfx = NULL;
         hk_g17p_linked_graphics_cache_finish(&f->dev, &dyn_linked_vs);
      }

      /* 5. Combined push-constant + dynamic-UBO bypass updates in one Ioto
       * template (simultaneous update, sticky push + dynbuf-only update,
       * sticky dynbuf + push-only update, and atomic fallback on bad dynbuf). */
      {
         struct hk_shader combo_vs = saved_vs;
         combo_vs.info.stage = MESA_SHADER_VERTEX;
         combo_vs.b.info.stage = MESA_SHADER_VERTEX;
         combo_vs.info.agx3_uses_root = false;
         combo_vs.info.agx3_root_uniform = 8;
         combo_vs.info.set_count = 0;
         combo_vs.b.info.agx3_root_uniform_usage_valid = true;
         combo_vs.b.info.agx3_main_uses_root_uniform = false;
         combo_vs.b.info.agx3_uniform_dma_count = 2;
         combo_vs.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_POINTER,
            .pointer = combo_vs.info.agx3_root_uniform,
            .offset_B = hk_root_descriptor_offset(push),
            .dest = 16,
            .halfs = 8, /* 16B push */
         };
         combo_vs.b.info.agx3_uniform_dma[1] = (struct agx3_uniform_dma_span){
            .source = AGX3_UNIFORM_DMA_BUFFER,
            .pointer = combo_vs.info.agx3_root_uniform,
            .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
            .offset_B = 16,
            .dest = 24,
            .halfs = 8, /* 16B dynamic UBO */
         };
         combo_vs.agx3_vdm_state_update.source_layout =
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

         struct hk_linked_shader combo_linked_vs = {0};
         combo_linked_vs.b.bo = &shader_bo;
         combo_linked_vs.b.entry_offset = 0x80;
         combo_linked_vs.b.size = 256;
         combo_linked_vs.b.nr_gprs = 16;
         combo_linked_vs.b.g17p_compiler_d_valid = true;
         combo_linked_vs.b.g17p_compiler_d = 16;

         reset(f);
         cmd->vk.record_result = VK_SUCCESS;
         cmd->ioto = (struct hk_ioto_arena){
            .bo = &arena_bo,
            .map = ioto_map,
            .base = arena_va.addr,
            .capacity = ioto_capacity,
         };
         cmd->state.gfx.root = 0x800000;
         cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
            .tile_size = 32 * 32,
            .sample_size_B = 8,
            .nr_samples = 1,
            .max_sample_size_B = 64,
            .max_samples_per_tile = 2048,
            .max_bytes_per_tile = 32768,
         };

         bind(f, 0, VK_SHADER_STAGE_ALL_GRAPHICS);
         hk_root_mark_clean(desc);
         const uint64_t pc0 =
            hk_upload_usc_words(cmd, &combo_vs, &combo_linked_vs);
         CHECK(pc0 != 0 && cmd->vk.record_result == VK_SUCCESS);

         /* Establish bypass_loader via reference path. */
         const uint32_t cpush_a[4] = {1u, 2u, 3u, 4u};
         hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 16,
                             cpush_a);
         const uint64_t pc_ref0 =
            hk_agx3_try_push_only_vs_program(cmd, &combo_vs, &combo_linked_vs);
         CHECK(pc_ref0 != 0);
         hk_root_mark_bypass_launched(desc);

         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, &combo_vs,
                                                &combo_linked_vs, fast));
         CHECK(fast->push_bypass_ready && fast->dynbuf_bypass_ready);
         CHECK(fast->push_range_count == 1 && fast->dynbuf_range_count == 1);
         CHECK(fast->push_reloc_count >= 1 && fast->dynbuf_reloc_count >= 1);

         struct hk_cs ccs = {0};
         ccs.type = HK_CS_VDM;
         ccs.start = vdm_buf;
         ccs.current = vdm_buf;
         ccs.end = vdm_buf + 16384;
         ccs.chunk.cpu = vdm_buf;
         ccs.chunk.gpu = 0x920000;
         ccs.g17p_bind_tail.valid = true;
         ccs.g17p_bind_tail.state_compact = 0x32340;
         ccs.m5_ppp_emitted_valid = true;
         ccs.g17p_primitive_bound = 16;
         cmd->current_cs.gfx = &ccs;

         fast->cs = &ccs;
         fast->cs_chunk_gpu = ccs.chunk.gpu;
         fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->vertex_buffer_generation =
            cmd->state.gfx.vertex_buffer_generation;
         fast->root = cmd->state.gfx.root;
         fast->sync_epoch = cmd->sync.epoch;
         fast->bind_tail_compact = ccs.g17p_bind_tail.state_compact;
         fast->is_native_agx3 = agx_chip_native_agx3(chips[i].chip);
         fast->needs_bind_tail_on_vdm_update =
            fast->is_native_agx3 && !agx_chip_native_hal200(chips[i].chip);
         if (fast->needs_bind_tail_on_vdm_update)
            seed_g15_bind_tail(&cmd->state.gfx);
         fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
         fast->draw_header_word =
            (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
            ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
         fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
         fast->vdm_raw_template = 0;
         fast->valid = true;

         /* Sequence: (1) push + dynbuf together, (2) dynbuf-only with sticky
          * push, (3) push-only with sticky dynbuf. Every draw must match the
          * reference path byte-for-byte. */
         const struct {
            bool do_push;
            uint32_t push[4];
            bool do_dyn;
            uint32_t dyn_off;
            uint32_t expect_push[4];
            uint32_t expect_dyn_off;
         } steps[] = {
            {true, {0x11u, 0x22u, 0x33u, 0x44u}, true, 128u,
             {0x11u, 0x22u, 0x33u, 0x44u}, 128u},
            {false, {0}, true, 320u,
             {0x11u, 0x22u, 0x33u, 0x44u}, 320u},
            {true, {0x55u, 0x66u, 0x77u, 0x88u}, false, 0u,
             {0x55u, 0x66u, 0x77u, 0x88u}, 320u},
         };
         for (unsigned si = 0; si < ARRAY_SIZE(steps); ++si) {
            if (steps[si].do_push) {
               hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   16, steps[si].push);
            }
            if (steps[si].do_dyn)
               bind(f, steps[si].dyn_off, VK_SHADER_STAGE_ALL_GRAPHICS);

            CHECK(desc->root_change.dirty_mask ==
                  (HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_DYNBUF));
            CHECK(!desc->root_change.bypass_launched);

            const uint32_t saved_main_off = cmd->uploader.main.offset;
            const uint32_t saved_ioto_cur = cmd->ioto.cursor;
            const uint64_t saved_prog =
               cmd->state.gfx.g17p_ioto[0].loader_program;
            struct agx3_ioto_uniform_range
               saved_ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
            memcpy(saved_ranges, cmd->state.gfx.g17p_ioto[0].loader_ranges,
                   sizeof(saved_ranges));

            const uint64_t p_ref = hk_agx3_try_push_only_vs_program(
               cmd, &combo_vs, &combo_linked_vs);
            CHECK(p_ref != 0);
            uint8_t ref_ioto[HK_AGX3_G17P_GRAPHICS_PROGRAM_MAX_SIZE];
            memcpy(ref_ioto, ioto_map + (p_ref - arena_va.addr),
                   fast->ioto_length);

            cmd->uploader.main.offset = saved_main_off;
            cmd->ioto.cursor = saved_ioto_cur;
            cmd->state.gfx.g17p_ioto[0].loader_program = saved_prog;
            memcpy(cmd->state.gfx.g17p_ioto[0].loader_ranges, saved_ranges,
                   sizeof(saved_ranges));

            const uint32_t calls_before = ccs.stats.calls;
            hk_CmdDraw(cb, 6, 1, 0, 0);
            CHECK(ccs.stats.calls == calls_before + 1);
            CHECK(fast->valid);
            CHECK(desc->root_change.dirty_mask ==
                  (HK_ROOT_DIRTY_PUSH | HK_ROOT_DIRTY_DYNBUF));
            CHECK(desc->root_change.bypass_launched);
            CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == p_ref);
            CHECK(cmd->state.gfx.g17p_ioto[0]
                     .loader_ranges[fast->dynbuf_ranges[0].range]
                     .address == 0x400000 + steps[si].expect_dyn_off + 16);
            CHECK(memcmp((uint8_t *)cmd->uploader.main.map +
                            align(saved_main_off, 4),
                         steps[si].expect_push, 16) == 0);
            CHECK(memcmp(ioto_map + (p_ref - arena_va.addr), ref_ioto,
                         fast->ioto_length) == 0);
         }

         /* Combined push + invalid dynbuf must fall back atomically before
          * advancing cmd->uploader.main or cmd->ioto. */
         const uint32_t cpush_bad[4] = {0x99u, 0xaau, 0xbbu, 0xccu};
         hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 16,
                             cpush_bad);
         desc->root.dynamic_buffers[0].size = 12;
         hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
         const uint32_t main_before_bad = cmd->uploader.main.offset;
         const uint32_t ioto_before_bad = cmd->ioto.cursor;
         const void *vdm_before_bad = ccs.current;
         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(ccs.current == vdm_before_bad);
         CHECK(cmd->uploader.main.offset == main_before_bad);
         CHECK(cmd->ioto.cursor == ioto_before_bad);
         CHECK(!fast->valid);
         cmd->vk.record_result = VK_SUCCESS;

         cmd->current_cs.gfx = NULL;
         hk_g17p_linked_graphics_cache_finish(&f->dev, &combo_linked_vs);
      }

      cmd->current_cs.gfx = NULL;
      hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);

      if (chips[i].chip == AGX_CHIP_G15S)
         continue;

      /* 3. Push-only VS with 1..4 dwords (4B..16B) uses the zero-LDDEV inline
       * immediate Ioto path: 0 uploader.main traffic, compact Ioto size, and
       * byte-identical output between hk_agx3_try_push_only_vs_program() and
       * armed hk_CmdDraw() on both HAL200 and M5. */
      const unsigned imm_cases[] = {1, 4};
      for (unsigned c = 0; c < ARRAY_SIZE(imm_cases); ++c) {
         const unsigned dwords = imm_cases[c];
         const unsigned push_B = dwords * 4u;
         hw_vs->b.info.agx3_uniform_dma[0].dest = dwords == 1 ? 24 : 16;
         hw_vs->b.info.agx3_uniform_dma[0].halfs = dwords * 2u;

         reset(f);
         cmd->vk.record_result = VK_SUCCESS;
         cmd->ioto = (struct hk_ioto_arena){
            .bo = &arena_bo,
            .map = ioto_map,
            .base = arena_va.addr,
            .capacity = ioto_capacity,
         };
         cmd->state.gfx.root = 0x800000;
         cmd->state.gfx.render.tilebuffer = (struct agx_tilebuffer_layout){
            .tile_size = 32 * 32,
            .sample_size_B = 8,
            .nr_samples = 1,
            .max_sample_size_B = 64,
            .max_samples_per_tile = 2048,
            .max_bytes_per_tile = 32768,
         };

         const uint64_t ip0 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
         CHECK(ip0 != 0 && cmd->vk.record_result == VK_SUCCESS);

         const uint32_t imm_a[4] = {0xdeadbeefu, 0x00000040u, 0x12345678u,
                                    0x89abcdefu};
         const uint32_t main_before = cmd->uploader.main.offset;
         hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, push_B,
                             imm_a);
         const uint64_t ip_ref1 =
            hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs);
         CHECK(ip_ref1 != 0);
         CHECK(cmd->uploader.main.offset == main_before);
         hk_root_mark_bypass_launched(desc);

         memset(fast, 0, sizeof(*fast));
         CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
         CHECK(fast->push_inline_imm);
         CHECK(fast->push_inline_count == dwords);
         CHECK(fast->push_reloc_count == 0);
         const unsigned expected_len =
            (agx_chip_native_hal200(chips[i].chip)
                ? AGX_IOTO_G17P_NO_RESOURCE_PROGRAM_SIZE
                : AGX_IOTO_G17G_VERTEX_NO_RESOURCE_PROGRAM_SIZE) +
            dwords * 12u;
         CHECK(fast->ioto_length == expected_len);

         const uint32_t imm_b[4] = {0x00000042u, 0xfeedfaceu, 0xcafebabeu,
                                    0x76543210u};
         const uint32_t cur_before = cmd->ioto.cursor;
         hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, push_B,
                             imm_b);
         const uint64_t ip_ref2 =
            hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs);
         CHECK(ip_ref2 != 0);
         CHECK(cmd->uploader.main.offset == main_before);
         uint8_t imm_ref_bytes[256];
         CHECK(fast->ioto_length <= sizeof(imm_ref_bytes));
         memcpy(imm_ref_bytes, ioto_map + (ip_ref2 - arena_va.addr),
                fast->ioto_length);
         /* Verify each inline LDIMM carries the exact pushed dword. */
         for (unsigned k = 0; k < dwords; ++k) {
            uint8_t expected_ldimm[AGX_IOTO_LOAD_LDIMM_MAX_SIZE];
            agx_ioto_load_pack_ldimm_long(
               AGX3_INLINE_IMM_TEMP_BASE_HALF +
                  k * AGX3_INLINE_IMM_TEMP_STRIDE_HALFS,
               imm_b[k], expected_ldimm);
            CHECK(memcmp(imm_ref_bytes + 8u * k, expected_ldimm,
                         sizeof(expected_ldimm)) == 0);
         }

         /* Rewind and execute armed fast-path hk_CmdDraw(). */
         cmd->ioto.cursor = cur_before;
         cmd->state.gfx.g17p_ioto[0].loader_program = ip_ref1;
         memcpy(cmd->state.gfx.g17p_ioto[0].inline_push_values, imm_a, push_B);

         struct hk_cs ics = {0};
         ics.type = HK_CS_VDM;
         ics.start = vdm_buf;
         ics.current = vdm_buf;
         ics.end = vdm_buf + 16384;
         ics.chunk.cpu = vdm_buf;
         ics.chunk.gpu = 0x900000;
         ics.g17p_bind_tail.valid = true;
         ics.g17p_bind_tail.state_compact = 0x12340;
         ics.m5_ppp_emitted_valid = true;
         ics.g17p_primitive_bound = 16;
         cmd->current_cs.gfx = &ics;

         fast->cs = &ics;
         fast->cs_chunk_gpu = ics.chunk.gpu;
         fast->dyn_generation = cmd->vk.dynamic_graphics_state.generation;
         fast->non_dynbuf_generation = desc->non_dynbuf_generation;
         fast->vertex_buffer_generation =
            cmd->state.gfx.vertex_buffer_generation;
         fast->root = cmd->state.gfx.root;
         fast->sync_epoch = cmd->sync.epoch;
         fast->bind_tail_compact = ics.g17p_bind_tail.state_compact;
         fast->is_native_agx3 = agx_chip_native_agx3(chips[i].chip);
         fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
         fast->draw_header_word =
            (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
            ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
         fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
         fast->vdm_raw_template = 0;
         CHECK(fast->push_bypass_ready);
         fast->valid = true;

         hk_CmdDraw(cb, 6, 1, 0, 0);
         CHECK(ics.stats.calls == 1 && ics.stats.cmds == 1);
         CHECK(cmd->uploader.main.offset == main_before);
         CHECK(cmd->state.gfx.g17p_ioto[0].loader == NULL);
         CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == ip_ref2);
         CHECK(memcmp(ioto_map + (ip_ref2 - arena_va.addr), imm_ref_bytes,
                      fast->ioto_length) == 0);

         /* Launch replay after an inline draw deduplicates identical values
          * and re-emits when push data changes. */
         CHECK(hk_upload_usc_words(cmd, hw_vs, &linked_vs) == ip_ref2);
         const uint32_t imm_c[4] = {0x99999999u, 0x88888888u, 0x77777777u,
                                    0x66666666u};
         hk_CmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, push_B,
                             imm_c);
         const uint64_t ip_replay = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
         CHECK(ip_replay != 0 && ip_replay != ip_ref2);
         CHECK(cmd->uploader.main.offset == main_before);

         cmd->current_cs.gfx = NULL;
         hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
      }
      hw_vs->b.info.agx3_uniform_dma[0].dest = 16;
      hw_vs->b.info.agx3_uniform_dma[0].halfs = 10;
   }

   /* A remembered unsupported vertex program never outlives a full state
    * invalidation. */
   static const struct hk_linked_shader unsupported_vs;
   struct hk_agx3_direct_draw_fast *fast = &cmd->state.gfx.direct_draw_fast;
   fast->valid = true;
   fast->unsupported_linked_vs = &unsupported_vs;
   hk_cmd_buffer_dirty_all(cmd);
   CHECK(fast->unsupported_linked_vs == NULL);
   CHECK(!fast->valid);
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);

   util_dynarray_fini(&cmd->large_bos);
   free(cmd->retained_set);
   cmd->retained_set = NULL;
   cmd->retained_set_capacity = 0;
   cmd->retained_set_count = 0;
   cmd->retained_inline_count = 0;
   memset(cmd->recent_retained_bos, 0, sizeof(cmd->recent_retained_bos));
   memset(&cmd->ioto, 0, sizeof(cmd->ioto));
   *hw_vs = saved_vs;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.num_clusters_total = 0;
   f->dev.dev.shader_base = 0;
   f->pdev.vk.instance = saved_instance;
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   cmd->vk.record_result = VK_SUCCESS;
   free(vdm_buf);
   free(ioto_map);
   reset(f);
}

static void
agx2_indirect_multi_null_index_correctness(struct fixture *f)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G};
   uint8_t *vdm_buf = aligned_alloc(64, 16384);
   CHECK(vdm_buf != NULL);

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      reset(f);
      struct hk_cmd_buffer *cmd = &f->cmd;
      VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
      f->dev.dev.chip = chips[ci];

      struct hk_cs cs = {0};
      cs.type = HK_CS_VDM;
      cs.cmd = cmd;
      cs.start = vdm_buf;
      cs.current = vdm_buf;
      cs.end = vdm_buf + 16384;
      cs.chunk.cpu = vdm_buf;
      cs.chunk.gpu = 0x900000;
      cmd->current_cs.gfx = &cs;

      struct hk_graphics_state *gfx = &cmd->state.gfx;
      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      gfx->topology = AGX_PRIMITIVE_TRIANGLES;
      gfx->index.size = AGX_INDEX_SIZE_U32;
      gfx->index.buffer.addr = AGX_ZERO_PAGE_ADDRESS;
      gfx->index.buffer.range = 0;
      gfx->dirty = 0;
      gfx->shaders_dirty = 0;
      gfx->linked_dirty = 0;
      gfx->render.color_att_count = 1;
      gfx->render.tilebuffer.nr_samples = 1;
      dyn->ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      dyn->ia.primitive_restart_enable = false;
      dyn->rs.rasterizer_discard_enable = false;
      dyn->ms.rasterization_samples = 1;
      vk_dynamic_graphics_state_clear_dirty(dyn);
      hk_root_mark_clean(&gfx->descriptors);

      struct hk_buffer indirect_buf = {0};
      indirect_buf.vk.base.type = VK_OBJECT_TYPE_BUFFER;
      indirect_buf.vk.size = 1024;
      indirect_buf.vk.device_address = 0x500000;

      const uint32_t stride = 20;
      const uint32_t draw_count = 3;
      hk_CmdDrawIndexedIndirect(cb, hk_buffer_to_handle(&indirect_buf), 0,
                                draw_count, stride);
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK(cs.stats.calls == draw_count);

      /* Draw 0 went through hk_draw_impl(), draws 1..2 through
       * hk_agx2_emit_indirect_multi(). Verify every emitted VDM draw record
       * encodes the normalized 4-byte zero-page index range, never 0 bytes. */
      struct agx_draw ref_draw = agx_draw_indexed_indirect(
         indirect_buf.vk.device_address, AGX_ZERO_PAGE_ADDRESS, 4,
         AGX_INDEX_SIZE_U32, false);
      const enum agx_chip records = agx_vdm_index_list_record_chip(chips[ci]);
      const uint32_t rec_size = agx_vdm_draw_size(records, ref_draw);
      uint32_t ref_words[16];
      uint32_t bad_words[16];
      CHECK(rec_size <= sizeof(ref_words));
      struct agx_draw bad_draw = agx_draw_indexed_indirect(
         indirect_buf.vk.device_address, AGX_ZERO_PAGE_ADDRESS, 0,
         AGX_INDEX_SIZE_U32, false);

      const uint8_t *tail = (const uint8_t *)cs.current;
      CHECK((size_t)(tail - vdm_buf) >= (size_t)rec_size * 2);
      for (uint32_t d = 1; d < draw_count; ++d) {
         ref_draw.b.ptr = indirect_buf.vk.device_address + (uint64_t)d * stride;
         bad_draw.b.ptr = ref_draw.b.ptr;
         agx_vdm_draw(ref_words, records, ref_draw, AGX_PRIMITIVE_TRIANGLES, 0);
         agx_vdm_draw(bad_words, records, bad_draw, AGX_PRIMITIVE_TRIANGLES, 0);
         CHECK(memcmp(ref_words, bad_words, rec_size) != 0);
         const uint8_t *got = tail - (size_t)(draw_count - d) * rec_size;
         CHECK(memcmp(got, ref_words, rec_size) == 0);
      }
      cmd->current_cs.gfx = NULL;
   }

   f->dev.dev.chip = AGX_CHIP_G17P;
   free(vdm_buf);
   reset(f);
}

/* Native HAL200 armed hk_CmdDraw / hk_CmdDrawIndexed regression tests:
 * 1) Combined blend-constant, cull, and stencil-ref fast-path commit.
 * 2) Blend-constant A -> fast-path B -> restore A + slow-path byte-identical
 *    root reuse (verifies prepared tail invalidation and FS PPP re-emission).
 * 3) Combined PPP rollback on both fail_ppp_rollback (bad dynbuf after CULL +
 *    PRIMARY_FACE) and mid-transaction PPP failure (PRIMARY_FACE range fail
 *    after FS + CULL).
 * 4) Armed hk_CmdDrawIndexed primitive_restart_enable toggling. */
static void
g17p_fast_dyn_and_blend_restore_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const VkCommandBuffer cb = vk_command_buffer_to_handle(&cmd->vk);

   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_capacity = 64 * 1024;
   const size_t vdm_pool_capacity = 16 * 1024;
   uint8_t *ioto_map = calloc(1, ioto_capacity);
   uint8_t *vdm_pool = calloc(1, vdm_pool_capacity);
   uint8_t *vdm_buf = calloc(1, 16384);
   CHECK(ioto_map && vdm_pool && vdm_buf);

   struct agx_va arena_va = {.addr = shader_base + 0x20000, .size_B = ioto_capacity};
   struct agx_bo arena_bo = {
      .dev = &f->dev.dev,
      .va = &arena_va,
      .size = ioto_capacity,
      .refcnt = 1,
   };
   struct agx_va shader_va = {.addr = shader_base + 0x40000, .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 4096,
      .refcnt = 1,
   };

   struct vk_instance inst = {0};
   list_inithead(&inst.debug_utils.callbacks);
   list_inithead(&inst.debug_utils.instance_callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   struct vk_instance *const saved_instance = f->pdev.vk.instance;
   f->pdev.vk.instance = &inst;

   const enum agx_chip saved_chip = f->dev.dev.chip;
   const unsigned saved_clusters = f->dev.dev.params.num_clusters_total;
   const uint64_t saved_shader_base = f->dev.dev.shader_base;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.dev.shader_base = shader_base;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];
   const struct hk_shader saved_vs = *hw_vs;
   const struct hk_shader saved_fs = *fs;

   memset(hw_vs, 0, sizeof(*hw_vs));
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .offset_B = 16,
      .dest = 16,
      .halfs = 8,
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   memset(fs, 0, sizeof(*fs));
   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_root_uniform = 8;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 8;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 8;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &shader_bo;
   linked_fs.b.entry_offset = 0x200;
   linked_fs.b.size = 128;
   linked_fs.b.nr_gprs = 4;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 4;

   reset(f);
   cmd->vk.record_result = VK_SUCCESS;
   cmd->ioto = (struct hk_ioto_arena){
      .bo = &arena_bo,
      .map = ioto_map,
      .base = arena_va.addr,
      .capacity = ioto_capacity,
   };
   cmd->uploader.vdm = (struct hk_uploader){
      .map = vdm_pool,
      .base = 0x40000000,
      .vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000,
      .capacity = vdm_pool_capacity,
      .offset = 0,
   };
   list_inithead(&cmd->uploader.vdm.bos);
   cmd->used_ppp_record_cache = false;
   memset(cmd->ppp_record_cache, 0, sizeof(cmd->ppp_record_cache));

   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   memset(dyn, 0, sizeof(*dyn));
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.line.width = 1.0f;
   dyn->ms.rasterization_samples = 1;
   dyn->ds.stencil.test_enable = true;
   dyn->ds.stencil.front.reference = 0x12;
   dyn->ds.stencil.back.reference = 0x34;
   dyn->cb.attachment_count = 1;
   dyn->cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_CONSTANT_COLOR;
   const float blend_a[4] = {0.2f, 0.4f, 0.6f, 0.8f};
   const float blend_b[4] = {0.9f, 0.1f, 0.3f, 0.5f};
   const float blend_c[4] = {0.3f, 0.7f, 0.2f, 0.9f};
   memcpy(dyn->cb.blend_constants, blend_a, sizeof(blend_a));
   memcpy(desc->root.draw.blend_constant, blend_a, sizeof(blend_a));
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = 0x400000,
      .size = 4096,
   };

   /* Upload initial root_A (CPU-cached) so later restoration of blend_a hits
    * byte-identical root reuse in hk_cmd_buffer_upload_root_for_shader(). */
   const uint64_t root_a =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root_a != 0);
   gfx->root = root_a;
   CHECK(desc->uploaded_root.gpu == root_a);
   CHECK(desc->uploaded_root_cpu_cached);

   const uint64_t vs_prog0 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   const uint64_t fs_prog_a = hk_upload_usc_words(cmd, fs, &linked_fs);
   CHECK(vs_prog0 != 0 && fs_prog_a != 0);

   /* Prepare dynbuf bypass loader on VS so Case 3 can fail dynbuf after PPP. */
   desc->root.dynamic_buffers[0].base_addr = 0x400040;
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   CHECK(hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs) != 0);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
   CHECK(fast->dynbuf_bypass_ready);
   desc->root.dynamic_buffers[0].base_addr = 0x400000;
   hk_root_mark_clean(desc);

   /* Seed HAL200 bind-tail memo + prepared state matching initial Draw 1 (A). */
   struct agx_hal200_draw_state ds0 = {
      .fragment_program = fs_prog_a,
      .vertex_output_size = 4,
      .viewport_count = 1,
      .viewports = {{.min_x = 0, .min_y = 0, .max_x = 64, .max_y = 64,
                     .min_z_raw = 0, .max_z_raw = 0x3f800000u}},
      .scissor_enable = true,
      .stencil_test = true,
      .stencil_front = {.enabled = true, .reference = 0x12},
      .stencil_back = {.enabled = true, .reference = 0x34},
      .object_type = AGX_OBJECT_TYPE_TRIANGLE,
      .polygon_mode = AGX_POLYGON_MODE_FILL,
      .cull_mode = VK_CULL_MODE_BACK_BIT,
      .front_face_ccw = true,
   };
   struct agx_hal200_draw_state_packed packed0 = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &ds0, &packed0));
   CHECK(agx_hal200_draw_state_pack_bind_group(AGX_CHIP_G17P, &ds0, &packed0));

   uint32_t initial_cull = 0;
   CHECK(agx_ppp_hal200_cull_mode_pack(AGX_CHIP_G17P, dyn->rs.cull_mode, true,
                                       0, &initial_cull));
   const uint16_t initial_stencil =
      (uint16_t)(dyn->ds.stencil.front.reference |
                 ((uint16_t)dyn->ds.stencil.back.reference << 8));

   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.state_compact = 0x12340;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;
   gfx->g17p_bind_tail_memo.fs_fields = (struct agx_ppp_hal200_fragment_fields){
      .stage_program = fs_prog_a,
   };
   gfx->g17p_bind_tail_memo.cull_word = initial_cull;
   gfx->g17p_bind_tail_memo.stencil_ref = initial_stencil;
   memcpy(gfx->g17p_bind_tail_memo.primary_face_words, packed0.primary_face,
          sizeof(packed0.primary_face));

   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = root_a;
   gfx->g17p_bind_tail.fragment_shader = fs;
   gfx->g17p_bind_tail.fragment_program = fs_prog_a;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;
   gfx->g17p_bind_tail.cull_word = initial_cull;
   gfx->g17p_bind_tail.stencil_ref = initial_stencil;
   gfx->g17p_bind_tail.descriptor_generation = desc->generation;
   gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
      desc->non_dynbuf_generation;
   gfx->g17p_bind_tail.vertex_buffer_generation = gfx->vertex_buffer_generation;
   gfx->g17p_bind_tail.dynamic_generation = dyn->generation;
   gfx->g17p_bind_tail.viewport_count = 1;

   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.start = vdm_buf;
   cs.current = vdm_buf;
   cs.end = vdm_buf + 16384;
   cs.chunk.cpu = vdm_buf;
   cs.chunk.gpu = 0x900000;
   cs.g17p_bind_tail.valid = true;
   cs.g17p_bind_tail.state_compact = gfx->g17p_bind_tail_memo.state_compact;
   cs.g17p_bind_tail.fs_program = fs_prog_a;
   cs.g17p_bind_tail.cull_word = initial_cull;
   cs.g17p_bind_tail.stencil_ref = initial_stencil;
   cs.g17p_bind_tail.viewport_count = 1;
   cs.g17p_primitive_bound = 16;
   cmd->current_cs.gfx = &cs;

   fast->cs = &cs;
   fast->cs_chunk_gpu = cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = root_a;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->uses_blend_constant = true;
   fast->root_growth_ok = true;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word =
      (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->valid = true;

   /* 1. Combined cull + stencil_ref + blend_constants (A -> B) fast commit. */
   dyn->rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->ds.stencil.front.reference = 0x56;
   dyn->ds.stencil.back.reference = 0x78;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   memcpy(dyn->cb.blend_constants, blend_b, sizeof(blend_b));
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
   dyn->generation++;

   const uint8_t *vdm_before_commit = cs.current;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK(cs.stats.calls == 1);
   CHECK((size_t)((uint8_t *)cs.current - vdm_before_commit) ==
         3u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   const uint64_t fs_prog_b = cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog_b != 0 && fs_prog_b != fs_prog_a);
   CHECK(cs.g17p_bind_tail.cull_word != initial_cull);
   CHECK(cs.g17p_bind_tail.stencil_ref == 0x7856u);
   CHECK(desc->root_change.blend_const_launched);
   /* Narrow blend launch must invalidate prepared so restoring A on the slow
    * path cannot reuse prepared->fragment_program (= fs_prog_b) against root_a. */
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);

   /* 2. Blend-constant A -> fast B -> restore A + slow-path root reuse:
    * restoring blend_a hits byte-identical root reuse (root_a == gfx->root),
    * keeps prepared->valid false, and hk_upload_usc_words() publishes a
    * root-backed FS program reading root_a (never stale fs_prog_b). */
   memcpy(desc->root.draw.blend_constant, blend_a, sizeof(blend_a));
   hk_root_mark_blend_const_dirty(desc);
   const uint64_t reused_root =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(reused_root == root_a);
   CHECK(!gfx->g17p_bind_tail.valid);
   const uint64_t fs_prog_restored = hk_upload_usc_words(cmd, fs, &linked_fs);
   CHECK(fs_prog_restored != 0 && fs_prog_restored != fs_prog_b);
   bool found_root_blend_range = false;
   const uint64_t expect_blend_addr =
      root_a + hk_root_descriptor_offset(draw.blend_constant);
   for (unsigned r = 0; r < HK_AGX3_G17P_GRAPHICS_MAX_RANGES; ++r) {
      if (gfx->g17p_ioto[1].loader_ranges[r].address == expect_blend_addr)
         found_root_blend_range = true;
   }
   CHECK(found_root_blend_range);

   /* 2b. Un-armed flush_dynamic_state_fast() blend-constant narrow launch:
    * when direct_draw_fast is bypassed (e.g. indexed/non-indexed transition),
    * hk_g17p_flush_dynamic_state_fast() must also invalidate prepared->valid
    * on blend_needs_fs so restoring blend_a via slow-path byte-identical root
    * reuse (after hk_root_mark_dirty() clears blend_const_launched) cannot
    * reuse stale prepared->fragment_program (= fs_prog_b2) against root_a. */
   hk_root_mark_clean(desc);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = root_a;
   gfx->g17p_bind_tail.fragment_shader = fs;
   gfx->g17p_bind_tail.fragment_program = fs_prog_restored;
   gfx->g17p_bind_tail.linked_vs = &linked_vs;
   gfx->g17p_bind_tail.linked_fs = &linked_fs;
   gfx->g17p_bind_tail.render_samples = gfx->render.tilebuffer.nr_samples;
   gfx->g17p_bind_tail.render_color_count = gfx->render.color_att_count;
   gfx->g17p_bind_tail.render_view_mask = gfx->render.view_mask;
   gfx->g17p_bind_tail.cull_word = cs.g17p_bind_tail.cull_word;
   gfx->g17p_bind_tail.stencil_ref = cs.g17p_bind_tail.stencil_ref;
   gfx->g17p_bind_tail.dynamic_generation = dyn->generation;
   gfx->g17p_bind_tail_dyn.line_width_raw = 0x3f800000u; /* 1.0f */
   gfx->g17p_bind_tail_dyn.stencil_test_enable = dyn->ds.stencil.test_enable;
   gfx->g17p_bind_tail_dyn.rasterization_samples = dyn->ms.rasterization_samples;
   gfx->g17p_bind_tail_dyn.cull_mode = dyn->rs.cull_mode;
   gfx->g17p_bind_tail_dyn.front_face = dyn->rs.front_face;
   gfx->g17p_bind_tail_dyn.stencil_front = dyn->ds.stencil.front;
   gfx->g17p_bind_tail_dyn.stencil_back = dyn->ds.stencil.back;
   gfx->g17p_bind_tail_dyn.viewport_count = 1;
   gfx->g17p_bind_tail_dyn.scissor_count = 1;
   gfx->g17p_bind_tail_dyn.viewports[0] = dyn->vp.viewports[0];
   gfx->g17p_bind_tail_dyn.scissors[0] = dyn->vp.scissors[0];
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_vs.key.prolog.hw = true;
   gfx->fast_link_vs.key.prolog.adjacency = false;
   gfx->fast_link_fs.valid = true;
   gfx->fast_link_fs.key.prolog.statistics = false;
   cs.g17p_bind_tail.fs_program = fs_prog_restored;
   fast->valid = false;

   memcpy(dyn->cb.blend_constants, blend_b, sizeof(blend_b));
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
   dyn->generation++;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   const uint64_t fs_prog_b2 = cs.g17p_bind_tail.fs_program;
   CHECK(fs_prog_b2 != 0 && fs_prog_b2 != fs_prog_restored);
   CHECK(desc->root_change.blend_const_launched);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);

   /* Slow-path restore of blend_a calls hk_root_mark_dirty(), which clears
    * blend_const_launched before hk_cmd_buffer_upload_root() hits byte-identical
    * reuse of root_a; prepared->valid must remain false. */
   memcpy(desc->root.draw.blend_constant, blend_a, sizeof(blend_a));
   hk_root_mark_dirty(desc);
   CHECK(!desc->root_change.blend_const_launched);
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         root_a);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);
   gfx->fast_link_vs.valid = false;
   gfx->fast_link_fs.valid = false;

   /* Belt-and-suspenders guard in hk_cmd_buffer_upload_root_for_shader():
    * reusing root_a while blend_const_launched is still set also invalidates
    * prepared->valid. */
   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   desc->root_change.dirty_mask = HK_ROOT_DIRTY_BLEND_CONST;
   desc->root_change.blend_const_launched = true;
   CHECK(hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS) ==
         root_a);
   CHECK(!gfx->g17p_bind_tail.valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);

   /* 3a. Armed CmdDraw rollback on fail_ppp_rollback (cull + stencil_ref emit
    * PPP updates into local out, then invalid dynbuf forces rollback). Keep
    * linked[VERTEX] NULL so fallback hk_draw_impl() exits without advancing cs. */
   hk_root_mark_clean(desc);
   gfx->linked[MESA_SHADER_VERTEX] = NULL;
   cs.g17p_bind_tail.fs_program = fs_prog_restored;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->valid = true;

   const void *vdm_rb1 = cs.current;
   const uint64_t fs_rb1 = cs.g17p_bind_tail.fs_program;
   const uint32_t cull_rb1 = cs.g17p_bind_tail.cull_word;
   const uint16_t stencil_rb1 = cs.g17p_bind_tail.stencil_ref;
   const uint32_t ppp_rb1 = cs.anatomy_ppp;

   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->ds.stencil.front.reference = 0xaa;
   dyn->ds.stencil.back.reference = 0xbb;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   dyn->generation++;
   desc->root.dynamic_buffers[0].size = 12; /* OOB -> fails dynbuf check */
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));

   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid);
   CHECK(cs.current == vdm_rb1);
   CHECK(cs.g17p_bind_tail.fs_program == fs_rb1);
   CHECK(cs.g17p_bind_tail.cull_word == cull_rb1);
   CHECK(cs.g17p_bind_tail.stencil_ref == stencil_rb1);
   CHECK(cs.anatomy_ppp == ppp_rb1);
   cmd->vk.record_result = VK_SUCCESS;

   /* 3b. Armed CmdDraw mid-PPP rollback: blend + cull + stencil_ref all change,
    * FS (+0) and CULL (+64) succeed, and PRIMARY_FACE (+128) fails
    * agx_g17p_draw_state_range_valid() -> all three roll back atomically. */
   desc->root.dynamic_buffers[0].size = 4096;
   hk_root_mark_clean(desc);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   cmd->used_ppp_record_cache = false;
   memset(cmd->ppp_record_cache, 0, sizeof(cmd->ppp_record_cache));
   cmd->uploader.vdm.offset = 0;
   cmd->uploader.vdm.vdm_alias =
      AGX_G17P_VDM_USER_BASE + AGX_G17P_VDM_ALIAS_OFFSET_END - 136u;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->valid = true;

   const void *vdm_rb2 = cs.current;
   const uint64_t fs_rb2 = cs.g17p_bind_tail.fs_program;
   const uint32_t cull_rb2 = cs.g17p_bind_tail.cull_word;
   const uint16_t stencil_rb2 = cs.g17p_bind_tail.stencil_ref;
   const uint32_t ppp_rb2 = cs.anatomy_ppp;

   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->ds.stencil.front.reference = 0x11;
   dyn->ds.stencil.back.reference = 0x22;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
   memcpy(dyn->cb.blend_constants, blend_c, sizeof(blend_c));
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_CONSTANTS);
   dyn->generation++;

   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid);
   CHECK(cs.current == vdm_rb2);
   CHECK(cs.g17p_bind_tail.fs_program == fs_rb2);
   CHECK(cs.g17p_bind_tail.cull_word == cull_rb2);
   CHECK(cs.g17p_bind_tail.stencil_ref == stencil_rb2);
   CHECK(cs.anatomy_ppp == ppp_rb2);
   cmd->vk.record_result = VK_SUCCESS;

   /* 4. Armed hk_CmdDrawIndexed primitive_restart_enable toggle (false -> true -> false). */
   cmd->uploader.vdm.offset = 0;
   cmd->uploader.vdm.vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000;
   hk_root_mark_clean(desc);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   gfx->index.buffer = (struct hk_addr_range){.addr = 0x500000, .range = 1024};
   gfx->index.size = AGX_INDEX_SIZE_U32;
   cs.restart_index_set = true;
   cs.restart_index = UINT32_MAX;
   fast->indexed = true;
   fast->restart_enable = false;
   fast->restart_index = UINT32_MAX;
   fast->index_size = AGX_INDEX_SIZE_U32;
   fast->index_buffer = gfx->index.buffer;
   fast->draw_header_word =
      UINT32_C(0x61f00000) | ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8) |
      ((uint32_t)AGX_INDEX_SIZE_U32 << 17);
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->valid = true;

   dyn->ia.primitive_restart_index = UINT32_MAX;
   dyn->ia.primitive_restart_enable = true;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   dyn->generation++;
   const uint8_t *idx_before = cs.current;
   hk_CmdDrawIndexed(cb, 6, 1, 0, 0, 0);
   CHECK(fast->valid && fast->restart_enable);
   CHECK((fast->draw_header_word & (UINT32_C(1) << 16)) != 0);
   uint32_t hdr_on = 0;
   memcpy(&hdr_on, idx_before, sizeof(hdr_on));
   CHECK(hdr_on == fast->draw_header_word);

   dyn->ia.primitive_restart_enable = false;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   dyn->generation++;
   const uint8_t *idx_before2 = cs.current;
   hk_CmdDrawIndexed(cb, 6, 1, 0, 0, 0);
   CHECK(fast->valid && !fast->restart_enable);
   CHECK((fast->draw_header_word & (UINT32_C(1) << 16)) == 0);
   uint32_t hdr_off = 0;
   memcpy(&hdr_off, idx_before2, sizeof(hdr_off));
   CHECK(hdr_off == fast->draw_header_word);

   /* Mismatched custom primitive_restart_index must decline the fast path. */
   dyn->ia.primitive_restart_index = 0x1234u;
   dyn->ia.primitive_restart_enable = true;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   dyn->generation++;
   const void *idx_before3 = cs.current;
   hk_CmdDrawIndexed(cb, 6, 1, 0, 0, 0);
   CHECK(!fast->valid && cs.current == idx_before3);
   cmd->vk.record_result = VK_SUCCESS;

   cmd->current_cs.gfx = NULL;
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_fs);
   *hw_vs = saved_vs;
   *fs = saved_fs;
   f->dev.dev.chip = saved_chip;
   f->dev.dev.params.num_clusters_total = saved_clusters;
   f->dev.dev.shader_base = saved_shader_base;
   f->pdev.vk.instance = saved_instance;
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   free(ioto_map);
   free(vdm_pool);
   free(vdm_buf);
   reset(f);
}

/* Native AGX3 fast base_vertex/base_instance (draw_params) regression tests:
 * 1. Path A (inline LDIMM push + draw_params): same params elide Ioto/VDM
 *    state; changed params patch LDIMM with zero main-uploader traffic and
 *    clear g17p_draw_params_host_valid; simultaneous push + draw_params and
 *    indexed negative vertexOffset work; indirect draw (!host_valid) skips
 *    inline_push_loader and falls back to LDDEV launch->loader.
 * 2. Path B (general reloc template with HK_ROOT_READS_ADDRESS): same params
 *    elide; changed params upload 8 B, patch reloc, and sync loader_ranges;
 *    main-uploader exhaustion triggers atomic fail_ppp_rollback. */
static void
g17p_fast_base_instance_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_capacity = 64 * 1024;
   const size_t vdm_pool_capacity = 16 * 1024;
   uint8_t *ioto_map = calloc(1, ioto_capacity);
   uint8_t *vdm_pool = calloc(1, vdm_pool_capacity);
   uint8_t *vdm_buf = calloc(1, 16384);
   CHECK(ioto_map && vdm_pool && vdm_buf);

   struct agx_va arena_va = {.addr = shader_base + 0x20000, .size_B = ioto_capacity};
   struct agx_bo arena_bo = {
      .dev = &f->dev.dev,
      .va = &arena_va,
      .size = ioto_capacity,
      .refcnt = 1,
   };
   struct agx_va shader_va = {.addr = shader_base + 0x40000, .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 4096,
      .refcnt = 1,
   };

   struct vk_instance inst = {0};
   list_inithead(&inst.debug_utils.callbacks);
   list_inithead(&inst.debug_utils.instance_callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   struct vk_instance *const saved_instance = f->pdev.vk.instance;
   f->pdev.vk.instance = &inst;

   const enum agx_chip saved_chip = f->dev.dev.chip;
   const unsigned saved_clusters = f->dev.dev.params.num_clusters_total;
   const uint64_t saved_shader_base = f->dev.dev.shader_base;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.dev.shader_base = shader_base;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];
   const struct hk_shader saved_vs = *hw_vs;
   const struct hk_shader saved_fs = *fs;

   /* --- Part 1: Path A (inline LDIMM push constants + draw_params) --- */
   memset(hw_vs, 0, sizeof(*hw_vs));
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.uses_base_param = true;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .offset_B = hk_root_descriptor_offset(push),
      .dest = 24,
      .halfs = 8,
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   memset(fs, 0, sizeof(*fs));
   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_root_uniform = 8;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 8;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 8;
   linked_vs.b.uses_base_param = true;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &shader_bo;
   linked_fs.b.entry_offset = 0x200;
   linked_fs.b.size = 128;
   linked_fs.b.nr_gprs = 4;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 4;

   reset(f);
   cmd->vk.record_result = VK_SUCCESS;
   cmd->ioto = (struct hk_ioto_arena){
      .bo = &arena_bo,
      .map = ioto_map,
      .base = arena_va.addr,
      .capacity = ioto_capacity,
   };
   cmd->uploader.vdm = (struct hk_uploader){
      .map = vdm_pool,
      .base = 0x40000000,
      .vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000,
      .capacity = vdm_pool_capacity,
      .offset = 0,
   };
   list_inithead(&cmd->uploader.vdm.bos);

   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };
   memset(dyn, 0, sizeof(*dyn));
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.line.width = 1.0f;
   dyn->ms.rasterization_samples = 1;

   uint32_t push0[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
   memcpy(desc->root.push, push0, sizeof(push0));
   const uint64_t root0 =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root0 != 0);
   gfx->root = root0;
   hk_root_mark_clean(desc);
   hk_cmd_upload_draw_params(cmd, 0, 0);
   CHECK(gfx->draw_params != 0 && gfx->g17p_draw_params_host_valid);

   const uint64_t vs_prog0 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &linked_fs);
   CHECK(vs_prog0 != 0 && fs_prog0 != 0);

   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
   CHECK(fast->push_inline_imm && fast->draw_params_inline_imm &&
         fast->draw_params_ready && fast->push_bypass_ready &&
         fast->push_inline_count == 4);

   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.start = vdm_buf;
   cs.current = vdm_buf;
   cs.end = vdm_buf + 16384;
   cs.chunk.cpu = vdm_buf;
   cs.chunk.gpu = 0x900000;
   cs.g17p_bind_tail.valid = true;
   cs.g17p_bind_tail.state_compact = 0x12340;
   cs.g17p_bind_tail.fs_program = fs_prog0;
   cs.g17p_bind_tail.viewport_count = 1;
   cs.g17p_primitive_bound = 16;
   cmd->current_cs.gfx = &cs;

   fast->cs = &cs;
   fast->cs_chunk_gpu = cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = root0;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->root_growth_ok = true;
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word =
      (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->valid = true;

   /* 1a. Identical (0, 0) draw elides Ioto + VDM State Update (16 B only). */
   const uint8_t *v0 = cs.current;
   const uint32_t progs0 = cmd->ioto.programs;
   const uint32_t up0 = cmd->uploader.main.offset;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - v0) == 16u);
   CHECK(cmd->ioto.programs == progs0);
   CHECK(cmd->uploader.main.offset == up0);

   /* 1b. Changed firstInstance=5 patches inline LDIMM with 0 uploader bytes. */
   const uint8_t *v1 = cs.current;
   hk_CmdDraw(cb, 6, 1, 0, 5);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - v1) ==
         AGX_VDM_STATE_UPDATE_LENGTH + 16u);
   CHECK(cmd->ioto.programs == progs0 + 1u);
   CHECK(cmd->uploader.main.offset == up0);
   CHECK(fast->last_base_vertex == 0 && fast->last_base_instance == 5);
   CHECK(!gfx->g17p_draw_params_host_valid);
   CHECK(gfx->g17p_ioto[0].inline_push_loader == fast->inline_push_loader);
   CHECK(gfx->g17p_ioto[0].inline_draw_params[0] == 0 &&
         gfx->g17p_ioto[0].inline_draw_params[1] == 5);

   /* 1c. Simultaneous push + (firstVertex=3, firstInstance=9) update. */
   uint32_t push1[4] = {0xaaaa0001u, 0xbbbb0002u, 0xcccc0003u, 0xdddd0004u};
   memcpy(desc->root.push, push1, sizeof(push1));
   hk_root_mark_push_dirty(desc);
   const uint8_t *v2 = cs.current;
   hk_CmdDraw(cb, 6, 1, 3, 9);
   CHECK(fast->valid && desc->root_change.bypass_launched);
   CHECK((size_t)((uint8_t *)cs.current - v2) ==
         AGX_VDM_STATE_UPDATE_LENGTH + 16u);
   CHECK(cmd->uploader.main.offset == up0);
   CHECK(memcmp(gfx->g17p_ioto[0].inline_push_values, push1, sizeof(push1)) == 0);
   CHECK(gfx->g17p_ioto[0].inline_draw_params[0] == 3 &&
         gfx->g17p_ioto[0].inline_draw_params[1] == 9);

   /* 1d. Subsequent draw_params-only change keeps updated push1 in cache. */
   hk_CmdDraw(cb, 6, 1, 3, 12);
   CHECK(fast->valid);
   CHECK(memcmp(gfx->g17p_ioto[0].inline_push_values, push1, sizeof(push1)) == 0);
   CHECK(gfx->g17p_ioto[0].inline_draw_params[0] == 3 &&
         gfx->g17p_ioto[0].inline_draw_params[1] == 12);

   /* 1e. Indexed draw with negative vertexOffset=-3 and firstInstance=17. */
   gfx->index.buffer = (struct hk_addr_range){.addr = 0x500000, .range = 1024};
   gfx->index.size = AGX_INDEX_SIZE_U32;
   cs.restart_index_set = true;
   cs.restart_index = UINT32_MAX;
   fast->indexed = true;
   fast->index_buffer = gfx->index.buffer;
   fast->index_size = AGX_INDEX_SIZE_U32;
   fast->restart_index = UINT32_MAX;
   fast->restart_enable = false;
   fast->draw_header_word =
      UINT32_C(0x61f00000) | ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8) |
      ((uint32_t)AGX_INDEX_SIZE_U32 << 17);
   hk_CmdDrawIndexed(cb, 6, 1, 0, -3, 17);
   CHECK(fast->valid);
   CHECK(fast->last_base_vertex == (uint32_t)-3 && fast->last_base_instance == 17);
   CHECK(gfx->g17p_ioto[0].inline_draw_params[0] == (uint32_t)-3 &&
         gfx->g17p_ioto[0].inline_draw_params[1] == 17);

   /* 1f. Indirect draw (!host_valid) skips inline_push_loader -> LDDEV loader. */
   gfx->draw_params = 0x700000;
   gfx->g17p_draw_params_host_valid = false;
   const uint64_t indirect_prog = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   CHECK(indirect_prog != 0);
   CHECK(gfx->g17p_ioto[0].inline_push_loader == NULL);
   CHECK(gfx->g17p_ioto[0].loader != NULL);

   /* --- Part 2: Path B (general reloc with HK_ROOT_READS_ADDRESS) --- */
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
   memset(&linked_vs, 0, sizeof(linked_vs));
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 8;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 8;
   linked_vs.b.uses_base_param = true;

   memset(hw_vs, 0, sizeof(*hw_vs));
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.uses_base_param = true;
   hw_vs->info.agx3_uses_root = true;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->info.agx3_root_reads = HK_ROOT_READS_ADDRESS;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = true;
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   hk_root_mark_clean(desc);
   gfx->g17p_ioto[0] = (struct hk_g17p_graphics_ioto_cache_entry){0};
   memset(gfx->g17p_launch[0], 0, sizeof(gfx->g17p_launch[0]));
   hk_cmd_upload_draw_params(cmd, 0, 0);
   CHECK(hk_upload_usc_words(cmd, hw_vs, &linked_vs) != 0);

   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
   CHECK(!fast->push_inline_imm && !fast->draw_params_inline_imm &&
         !fast->push_bypass_ready && fast->draw_params_ready &&
         fast->draw_params_reloc_count > 0);

   uint32_t cull0 = 0;
   CHECK(agx_ppp_hal200_cull_mode_pack(AGX_CHIP_G17P, dyn->rs.cull_mode, true,
                                       0, &cull0));
   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.state_compact = cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.cull_word = cull0;
   cs.g17p_bind_tail.cull_word = cull0;

   fast->cs = &cs;
   fast->cs_chunk_gpu = cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = root0;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->root_growth_ok = true;
   fast->uses_base_param = true;
   fast->last_base_vertex = 0;
   fast->last_base_instance = 0;
   fast->indexed = false;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word =
      (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->valid = true;

   /* 2a. Identical (0, 0) draw elides Ioto + uploader (16 B). */
   const uint8_t *b0 = cs.current;
   const uint32_t up_b0 = cmd->uploader.main.offset;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid && (size_t)((uint8_t *)cs.current - b0) == 16u &&
         cmd->uploader.main.offset == up_b0);

   /* 2b. Changed (2, 11) uploads 8 B, patches reloc, syncs loader_ranges. */
   const uint8_t *b1 = cs.current;
   const uint64_t dp_before = gfx->draw_params;
   hk_CmdDraw(cb, 6, 1, 2, 11);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - b1) ==
         AGX_VDM_STATE_UPDATE_LENGTH + 16u);
   CHECK(gfx->draw_params != dp_before && gfx->g17p_draw_params_host_valid);
   CHECK(gfx->g17p_draw_params_value[0] == 2 &&
         gfx->g17p_draw_params_value[1] == 11);
   CHECK(gfx->g17p_ioto[0].loader_ranges[fast->draw_params_range].address ==
         gfx->draw_params);
   const uint32_t *uploaded_dp =
      (const uint32_t *)((const uint8_t *)f->main_map +
                         (gfx->draw_params - cmd->uploader.main.base));
   CHECK(uploaded_dp[0] == 2 && uploaded_dp[1] == 11);

   /* 2c. Main-uploader exhaustion triggers atomic fail_ppp_rollback. */
   gfx->linked[MESA_SHADER_VERTEX] = NULL;
   cmd->uploader.main.offset = cmd->uploader.main.capacity - 4u;
   const void *rb_cur = cs.current;
   const uint32_t rb_cull = cs.g17p_bind_tail.cull_word;
   const uint32_t rb_up = cmd->uploader.main.offset;
   const uint64_t rb_dp = gfx->draw_params;
   dyn->rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE);
   dyn->generation++;
   hk_CmdDraw(cb, 6, 1, 2, 19);
   CHECK(!fast->valid);
   CHECK(cs.current == rb_cur);
   CHECK(cs.g17p_bind_tail.cull_word == rb_cull);
   CHECK(cmd->uploader.main.offset == rb_up);
   CHECK(gfx->draw_params == rb_dp);
   CHECK(fast->last_base_instance == 11);
   cmd->vk.record_result = VK_SUCCESS;

   cmd->current_cs.gfx = NULL;
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_fs);
   *hw_vs = saved_vs;
   *fs = saved_fs;
   f->dev.dev.chip = saved_chip;
   f->dev.dev.params.num_clusters_total = saved_clusters;
   f->dev.dev.shader_base = saved_shader_base;
   f->pdev.vk.instance = saved_instance;
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   free(ioto_map);
   free(vdm_pool);
   free(vdm_buf);
   reset(f);
}


/* Native AGX3 fast viewport + scissor PPP update regression tests:
 * 1. Viewport update with new clipped scissor emits VIEWPORT + DRAW_STATE_SELECTOR
 *    PPP records (2 * 8 B) + direct draw, appends scissor/depth_bias, and clears
 *    memo.viewport_valid and prepared->fs_record_in_tail_valid.
 * 2. Viewport update whose clipped scissor matches the tail emits only VIEWPORT
 *    PPP (1 * 8 B) without growing cs.scissor or cs.depth_bias.
 * 3. Scissor-only update emits VIEWPORT (updated Region Clip) + selector PPP.
 * 4. Changes affecting root (height -> line_y_bias, depth -> fs_depth_clamp) or
 *    raster_control (scissor_enable) decline without mutating stream state.
 * 5. Post-PPP failure (OOB dynbuf) rolls back cs.scissor, cs.depth_bias,
 *    cs.g17p_bind_tail.{scissor,depth_bias}_size, and cs.g17p_draw_state.
 * 6. After a fast viewport update, clearing cs.g17p_bind_tail.valid (VDM chunk
 *    rollover) declines rather than republishing stale prepared->tail. */
static void
g17p_fast_viewport_scissor_correctness(struct fixture *f)
{
   struct hk_cmd_buffer *cmd = &f->cmd;
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   const size_t ioto_capacity = 1u << 16;
   uint8_t *ioto_map = aligned_alloc(64, ioto_capacity);
   const size_t vdm_pool_capacity = 1u << 16;
   uint8_t *vdm_pool = aligned_alloc(64, vdm_pool_capacity);
   uint8_t *vdm_buf = aligned_alloc(64, 16384);
   CHECK(ioto_map && vdm_pool && vdm_buf);
   memset(ioto_map, 0, ioto_capacity);
   memset(vdm_pool, 0, vdm_pool_capacity);
   memset(vdm_buf, 0, 16384);

   const uint64_t shader_base = UINT64_C(0x1000000000);
   struct agx_va arena_va = {.addr = shader_base + 0x20000, .size_B = ioto_capacity};
   struct agx_bo arena_bo = {
      .dev = &f->dev.dev,
      .va = &arena_va,
      .size = ioto_capacity,
      .refcnt = 1,
   };
   struct agx_va shader_va = {.addr = shader_base + 0x40000, .size_B = 4096};
   struct agx_bo shader_bo = {
      .dev = &f->dev.dev,
      .va = &shader_va,
      .size = 4096,
      .refcnt = 1,
   };

   struct vk_instance inst = {0};
   list_inithead(&inst.debug_utils.callbacks);
   list_inithead(&inst.debug_utils.instance_callbacks);
   mtx_init(&inst.debug_utils.callbacks_mutex, mtx_plain);
   struct vk_instance *const saved_instance = f->pdev.vk.instance;
   f->pdev.vk.instance = &inst;

   const enum agx_chip saved_chip = f->dev.dev.chip;
   const unsigned saved_clusters = f->dev.dev.params.num_clusters_total;
   const uint64_t saved_shader_base = f->dev.dev.shader_base;
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.params.num_clusters_total = 1;
   f->dev.dev.shader_base = shader_base;

   struct hk_shader *hw_vs = &f->vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = &f->fs_api->variants[0];
   const struct hk_shader saved_vs = *hw_vs;
   const struct hk_shader saved_fs = *fs;

   memset(hw_vs, 0, sizeof(*hw_vs));
   hw_vs->compiled = true;
   hw_vs->info.stage = MESA_SHADER_VERTEX;
   hw_vs->b.info.stage = MESA_SHADER_VERTEX;
   hw_vs->info.agx3_uses_root = false;
   hw_vs->info.agx3_root_uniform = 8;
   hw_vs->b.info.agx3_root_uniform_usage_valid = true;
   hw_vs->b.info.agx3_main_uses_root_uniform = false;
   hw_vs->b.info.agx3_uniform_dma_count = 1;
   hw_vs->b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_BUFFER,
      .pointer = hw_vs->info.agx3_root_uniform,
      .descriptor_B = hk_root_descriptor_offset(dynamic_buffers),
      .offset_B = 16,
      .dest = 16,
      .halfs = 8,
   };
   hw_vs->agx3_vdm_state_update.source_layout =
      AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT;

   memset(fs, 0, sizeof(*fs));
   fs->compiled = true;
   fs->info.stage = MESA_SHADER_FRAGMENT;
   fs->b.info.stage = MESA_SHADER_FRAGMENT;
   fs->info.agx3_root_uniform = 8;
   fs->b.info.agx3_root_uniform_usage_valid = true;
   fs->b.info.agx3_main_uses_root_uniform = false;

   struct hk_linked_shader linked_vs = {0};
   linked_vs.b.bo = &shader_bo;
   linked_vs.b.entry_offset = 0x80;
   linked_vs.b.size = 256;
   linked_vs.b.nr_gprs = 8;
   linked_vs.b.g17p_compiler_d_valid = true;
   linked_vs.b.g17p_compiler_d = 8;

   struct hk_linked_shader linked_fs = {0};
   linked_fs.b.bo = &shader_bo;
   linked_fs.b.entry_offset = 0x200;
   linked_fs.b.size = 128;
   linked_fs.b.nr_gprs = 4;
   linked_fs.b.g17p_compiler_d_valid = true;
   linked_fs.b.g17p_compiler_d = 4;

   reset(f);
   cmd->vk.record_result = VK_SUCCESS;
   cmd->ioto = (struct hk_ioto_arena){
      .bo = &arena_bo,
      .map = ioto_map,
      .base = arena_va.addr,
      .capacity = ioto_capacity,
   };
   cmd->uploader.vdm = (struct hk_uploader){
      .map = vdm_pool,
      .base = 0x40000000,
      .vdm_alias = AGX_G17P_VDM_ALIAS_BASE + 0x1000,
      .capacity = vdm_pool_capacity,
      .offset = 0,
   };
   list_inithead(&cmd->uploader.vdm.bos);
   cmd->used_ppp_record_cache = false;
   memset(cmd->ppp_record_cache, 0, sizeof(cmd->ppp_record_cache));

   gfx->linked[MESA_SHADER_VERTEX] = &linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = &linked_fs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   gfx->object_type = AGX_OBJECT_TYPE_TRIANGLE;
   gfx->render.area = (VkRect2D){{0, 0}, {64, 64}};
   gfx->render.cr.width = 64;
   gfx->render.cr.height = 64;
   gfx->render.layer_count = 1;
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.tilebuffer = (struct agx_tilebuffer_layout){
      .tile_size = 32 * 32,
      .sample_size_B = 8,
      .nr_samples = 1,
      .max_sample_size_B = 64,
      .max_samples_per_tile = 2048,
      .max_bytes_per_tile = 32768,
   };

   memset(dyn, 0, sizeof(*dyn));
   dyn->vp.viewport_count = 1;
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 32.0f, 32.0f, 0.0f, 1.0f};
   dyn->vp.scissor_count = 1;
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->rs.cull_mode = VK_CULL_MODE_NONE;
   dyn->rs.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   dyn->rs.line.width = 1.0f;
   dyn->ms.rasterization_samples = 1;
   desc->root.line_y_bias = 1.0f / (32.0f * 32.0f);
   desc->root.fs_depth_clamp[0] = 0.0f;
   desc->root.fs_depth_clamp[1] = 1.0f;
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = 0x400000,
      .size = 4096,
   };

   const uint64_t root0 =
      hk_cmd_buffer_upload_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(root0 != 0);
   gfx->root = root0;

   const uint64_t vs_prog0 = hk_upload_usc_words(cmd, hw_vs, &linked_vs);
   const uint64_t fs_prog0 = hk_upload_usc_words(cmd, fs, &linked_fs);
   CHECK(vs_prog0 != 0 && fs_prog0 != 0);

   desc->root.dynamic_buffers[0].base_addr = 0x400040;
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   CHECK(hk_agx3_try_push_only_vs_program(cmd, hw_vs, &linked_vs) != 0);
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   memset(fast, 0, sizeof(*fast));
   CHECK(hk_agx3_push_bypass_ioto_prepare(cmd, hw_vs, &linked_vs, fast));
   CHECK(fast->dynbuf_bypass_ready);
   desc->root.dynamic_buffers[0].base_addr = 0x400000;
   hk_root_mark_clean(desc);

   struct agx_hal200_draw_state vp_state0 = {
      .viewport_count = 1,
      .depth_clip = true,
      .scissor_enable = true,
      .viewports = {{.min_x = 0, .min_y = 0, .max_x = 32, .max_y = 32,
                     .min_z_raw = 0, .max_z_raw = 0x3f800000u}},
   };
   struct agx_hal200_draw_state_packed packed0 = {0};
   CHECK(agx_hal200_draw_state_pack_viewports(AGX_CHIP_G17P, &vp_state0,
                                              &packed0));

   struct hk_cs cs = {0};
   cs.type = HK_CS_VDM;
   cs.start = vdm_buf;
   cs.current = vdm_buf;
   cs.end = vdm_buf + 16384;
   cs.chunk.cpu = vdm_buf;
   cs.chunk.gpu = 0x900000;
   util_dynarray_init(&cs.scissor, NULL);
   util_dynarray_init(&cs.depth_bias, NULL);
   memcpy(util_dynarray_grow_bytes(&cs.scissor, 1, AGX_SCISSOR_LENGTH),
          packed0.scissors, AGX_SCISSOR_LENGTH);
   memcpy(util_dynarray_grow_bytes(&cs.depth_bias, 1, AGX_DEPTH_BIAS_LENGTH),
          packed0.depth_bias, AGX_DEPTH_BIAS_LENGTH);
   cs.g17p_draw_state.offset = 0x1000;
   cs.g17p_draw_state.scissor_size = cs.scissor.size;
   cs.g17p_draw_state.depth_bias_size = cs.depth_bias.size;
   cs.g17p_draw_state.viewport_count = 1;
   cs.g17p_bind_tail.valid = true;
   cs.g17p_bind_tail.state_compact = 0x12340;
   cs.g17p_bind_tail.fs_program = fs_prog0;
   cs.g17p_bind_tail.scissor_size = cs.scissor.size;
   cs.g17p_bind_tail.depth_bias_size = cs.depth_bias.size;
   cs.g17p_bind_tail.viewport_count = 1;
   cs.g17p_primitive_bound = 16;
   cmd->current_cs.gfx = &cs;

   gfx->g17p_bind_tail_memo.valid = true;
   gfx->g17p_bind_tail_memo.viewport_valid = true;
   gfx->g17p_bind_tail_memo.state_compact = cs.g17p_bind_tail.state_compact;
   gfx->g17p_bind_tail_memo.fs = fs;
   gfx->g17p_bind_tail_memo.hw_vs = hw_vs;
   gfx->g17p_bind_tail_memo.fs_fields.stage_program = fs_prog0;
   gfx->g17p_bind_tail_memo.raster_fragment_control = packed0.raster_control;
   gfx->g17p_bind_tail_dyn.viewports[0] = dyn->vp.viewports[0];
   gfx->g17p_bind_tail_dyn.scissors[0] = dyn->vp.scissors[0];

   gfx->g17p_bind_tail.valid = true;
   gfx->g17p_bind_tail.fs_record_in_tail_valid = true;
   gfx->g17p_bind_tail.root = root0;
   gfx->g17p_bind_tail.fragment_shader = fs;
   gfx->g17p_bind_tail.fragment_program = fs_prog0;
   gfx->g17p_bind_tail.fragment_dma_set_index = -1;
   gfx->g17p_bind_tail.descriptor_generation = desc->generation;
   gfx->g17p_bind_tail.non_dynbuf_descriptor_generation =
      desc->non_dynbuf_generation;
   gfx->g17p_bind_tail.vertex_buffer_generation = gfx->vertex_buffer_generation;
   gfx->g17p_bind_tail.dynamic_generation = dyn->generation;
   gfx->g17p_bind_tail.viewport_count = 1;
   memcpy(gfx->g17p_bind_tail.scissors, packed0.scissors, AGX_SCISSOR_LENGTH);
   memcpy(gfx->g17p_bind_tail.depth_bias, packed0.depth_bias,
          AGX_DEPTH_BIAS_LENGTH);

   fast->cs = &cs;
   fast->cs_chunk_gpu = cs.chunk.gpu;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->vertex_buffer_generation = gfx->vertex_buffer_generation;
   fast->root = root0;
   fast->sync_epoch = cmd->sync.epoch;
   fast->bind_tail_compact = cs.g17p_bind_tail.state_compact;
   fast->is_native_agx3 = true;
   fast->root_growth_ok = true;
   fast->topology = (uint8_t)AGX_PRIMITIVE_TRIANGLES;
   fast->draw_header_word =
      (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
      ((uint32_t)AGX_PRIMITIVE_TRIANGLES << 8);
   fast->vdm_words[0] = AGX_VDM_STATE_UPDATE_HEADER;
   fast->valid = true;

   /* 1. Fast viewport update (new clipped scissor -> 2 PPP records + draw). */
   dyn->vp.viewports[0] = (VkViewport){32.0f, 32.0f, 32.0f, 32.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   const uint8_t *vdm0 = cs.current;
   const size_t sc0_sz = cs.scissor.size;
   const size_t db0_sz = cs.depth_bias.size;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - vdm0) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   CHECK(cs.scissor.size == sc0_sz + AGX_SCISSOR_LENGTH);
   CHECK(cs.depth_bias.size == db0_sz + AGX_DEPTH_BIAS_LENGTH);
   CHECK(cs.g17p_bind_tail.scissor_size == cs.scissor.size);
   CHECK(cs.g17p_bind_tail.depth_bias_size == cs.depth_bias.size);
   CHECK(gfx->g17p_bind_tail_dyn.viewports[0].x == 32.0f);
   CHECK(!gfx->g17p_bind_tail_memo.viewport_valid);
   CHECK(!gfx->g17p_bind_tail.fs_record_in_tail_valid);

   /* 2. Scissor-only fast update (2 PPP records + draw). */
   dyn->vp.scissors[0] = (VkRect2D){{40, 40}, {16, 16}};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   const uint8_t *vdm1 = cs.current;
   const size_t sc1_sz = cs.scissor.size;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - vdm1) ==
         2u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   CHECK(cs.scissor.size == sc1_sz + AGX_SCISSOR_LENGTH);
   CHECK(gfx->g17p_bind_tail_dyn.scissors[0].offset.x == 40);

   /* 3. Viewport-only update with unchanged clipped scissor (same_tail = true):
    * emits only 1 PPP record (VIEWPORT) without growing cs.scissor/depth_bias. */
   dyn->vp.viewports[0] = (VkViewport){24.0f, 32.0f, 32.0f, 32.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   const uint8_t *vdm2 = cs.current;
   const size_t sc2_sz = cs.scissor.size;
   const size_t db2_sz = cs.depth_bias.size;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(fast->valid);
   CHECK((size_t)((uint8_t *)cs.current - vdm2) ==
         1u * AGX_VDM_PPP_STATE_CORE_LENGTH + 16u);
   CHECK(cs.scissor.size == sc2_sz);
   CHECK(cs.depth_bias.size == db2_sz);
   CHECK(gfx->g17p_bind_tail_dyn.viewports[0].x == 24.0f);

   /* Keep linked[VERTEX] NULL so fallback hk_draw_impl() exits cleanly without
    * advancing cs when the fast path declines. */
   gfx->linked[MESA_SHADER_VERTEX] = NULL;

   /* 4a. Height change (changes root.line_y_bias) must decline cleanly. */
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 32.0f, 16.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   const void *vdm_rej = cs.current;
   const size_t sc_rej = cs.scissor.size;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid && cs.current == vdm_rej && cs.scissor.size == sc_rej);
   cmd->vk.record_result = VK_SUCCESS;

   /* 4b. Depth range change (changes root.fs_depth_clamp) must decline. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 32.0f, 32.0f, 0.25f, 0.75f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   fast->dyn_generation = dyn->generation - 1;
   fast->valid = true;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid && cs.current == vdm_rej && cs.scissor.size == sc_rej);
   cmd->vk.record_result = VK_SUCCESS;

   /* 4c. raster_control mismatch must decline cleanly. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   dyn->vp.viewports[0] = (VkViewport){0.0f, 0.0f, 32.0f, 32.0f, 0.0f, 1.0f};
   const uint32_t saved_rc = gfx->g17p_bind_tail_memo.raster_fragment_control;
   gfx->g17p_bind_tail_memo.raster_fragment_control = ~saved_rc;
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   dyn->generation++;
   fast->dyn_generation = dyn->generation - 1;
   fast->valid = true;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid && cs.current == vdm_rej && cs.scissor.size == sc_rej);
   gfx->g17p_bind_tail_memo.raster_fragment_control = saved_rc;
   cmd->vk.record_result = VK_SUCCESS;

   /* 5. Combined viewport (same_tail = false) + post-PPP dynbuf failure rolls
    * back scissor, depth_bias, bind_tail sizes, and g17p_draw_state atomically. */
   vk_dynamic_graphics_state_clear_dirty(dyn);
   dyn->vp.scissors[0] = (VkRect2D){{0, 0}, {64, 64}};
   dyn->vp.viewports[0] = (VkViewport){16.0f, 16.0f, 32.0f, 32.0f, 0.0f, 1.0f};
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_SCISSORS);
   dyn->generation++;
   desc->root.dynamic_buffers[0].size = 12; /* OOB -> forces fail_ppp_rollback */
   hk_root_mark_dynbuf_dirty(desc, BITFIELD64_BIT(0));
   fast->dyn_generation = dyn->generation - 1;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->valid = true;

   const void *rb_cur = cs.current;
   const size_t rb_sc = cs.scissor.size;
   const size_t rb_db = cs.depth_bias.size;
   const uint32_t rb_bt_sc = cs.g17p_bind_tail.scissor_size;
   const uint32_t rb_bt_db = cs.g17p_bind_tail.depth_bias_size;
   const uint32_t rb_ds_off = cs.g17p_draw_state.offset;
   const uint32_t rb_ds_sc = cs.g17p_draw_state.scissor_size;
   const uint32_t rb_ds_db = cs.g17p_draw_state.depth_bias_size;
   const uint8_t rb_ds_vp = cs.g17p_draw_state.viewport_count;

   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid);
   CHECK(cs.current == rb_cur);
   CHECK(cs.scissor.size == rb_sc);
   CHECK(cs.depth_bias.size == rb_db);
   CHECK(cs.g17p_bind_tail.scissor_size == rb_bt_sc);
   CHECK(cs.g17p_bind_tail.depth_bias_size == rb_bt_db);
   CHECK(cs.g17p_draw_state.offset == rb_ds_off);
   CHECK(cs.g17p_draw_state.scissor_size == rb_ds_sc);
   CHECK(cs.g17p_draw_state.depth_bias_size == rb_ds_db);
   CHECK(cs.g17p_draw_state.viewport_count == rb_ds_vp);
   cmd->vk.record_result = VK_SUCCESS;

   /* 6. After fast viewport update invalidated fs_record_in_tail_valid, a VDM
    * chunk rollover (cs.g17p_bind_tail.valid = false) must decline rather than
    * republishing stale prepared->tail containing the pre-update viewport. */
   desc->root.dynamic_buffers[0].size = 4096;
   hk_root_mark_clean(desc);
   vk_dynamic_graphics_state_clear_dirty(dyn);
   cs.g17p_bind_tail.valid = false;
   fast->dyn_generation = dyn->generation;
   fast->non_dynbuf_generation = desc->non_dynbuf_generation;
   fast->valid = true;
   hk_CmdDraw(cb, 6, 1, 0, 0);
   CHECK(!fast->valid && cs.current == rb_cur);
   cmd->vk.record_result = VK_SUCCESS;

   cmd->current_cs.gfx = NULL;
   util_dynarray_fini(&cs.scissor);
   util_dynarray_fini(&cs.depth_bias);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_vs);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &linked_fs);
   *hw_vs = saved_vs;
   *fs = saved_fs;
   f->dev.dev.chip = saved_chip;
   f->dev.dev.params.num_clusters_total = saved_clusters;
   f->dev.dev.shader_base = saved_shader_base;
   f->pdev.vk.instance = saved_instance;
   mtx_destroy(&inst.debug_utils.callbacks_mutex);
   free(ioto_map);
   free(vdm_pool);
   free(vdm_buf);
   reset(f);
}


int
main(int argc, char **argv)
{
   unsigned batches = argc > 1 ? strtoul(argv[1], NULL, 10) : 1000;
   CHECK(batches && batches <= 1000000);
   struct fixture *f = fixture();
   correctness(f);
   descriptor_rebind_invalidation(f);
   reuse_correctness(f);
   graphics_launch_replay_correctness(f);
   vertex_input_elision_correctness(f);
   xfer_clean_isolation_correctness(f);
   combined_sampler_retention_correctness(f);
   cached_root_snapshot_elision_correctness(f);
   direct_draw_fast_path_correctness(f);
   g17p_fast_dyn_and_blend_restore_correctness(f);
   g17p_fast_base_instance_correctness(f);
   g17p_fast_viewport_scissor_correctness(f);
   agx2_indirect_multi_null_index_correctness(f);
   run(f, "identical", 16, batches);
   run(f, "change_every_4", 4, batches);
   run(f, "change_every_draw", 1, batches);
   free(f->vs_api);
   free(f->fs_api);
   free(f->set);
   free(f->main_map);
   free(f->root_map);
   free(f);
   return 0;
}
