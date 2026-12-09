/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Unit tests for G17P native mesh/object Ioto loader caching and per-CB reuse
 * in hk_upload_native_mesh_program():
 *   1. Mesh shader program caching on linked->g17p_gfx_loaders (including
 *      threadgroup_memory_size_B, scratch_size, root + rodata ranges), exact
 *      per-CB reuse on unchanged ranges, in-place patching on moved root, and
 *      byte-for-byte parity with agx3_g17p_graphics_program_generate().
 *   2. Object shader program caching on obj_linked->g17p_gfx_loaders, reuse of
 *      the 8-byte uniform0 object_params pointer upload, g17p_ioto[2] slot
 *      isolation from g17p_ioto[0], and clean command-buffer reset.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx3_graphics_program.h"
#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_vdm_stream_link_core.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

/* Keep assert() active in NDEBUG builds, while letting NIR headers above see
 * the build's NDEBUG so nir_validate_shader() matches libnir (inline no-op
 * when NDEBUG is defined). */
#undef NDEBUG
#include <assert.h>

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
   struct agx_va arena_va;
   struct agx_bo arena_bo;
   struct agx_va main_va;
   struct agx_bo main_bo;
   struct agx_va mesh_code_va;
   struct agx_bo mesh_code_bo;
   struct agx_va mesh_linked_va;
   struct agx_bo mesh_linked_bo;
   struct agx_va obj_code_va;
   struct agx_bo obj_code_bo;
   struct agx_va obj_linked_va;
   struct agx_bo obj_linked_bo;
   uint8_t *ioto_map;
   uint8_t *main_map;
   struct hk_shader mesh_s;
   struct hk_linked_shader mesh_linked;
   struct hk_shader obj_s;
   struct hk_linked_shader obj_linked;
};

static unsigned
count_loaders(const struct hk_linked_shader *linked)
{
   unsigned n = 0;
   for (struct hk_g17p_gfx_loader *it = linked->g17p_gfx_loaders; it;
        it = *(struct hk_g17p_gfx_loader **)it)
      n++;
   return n;
}

static void
fixture_init(struct test_fixture *f)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);
   const size_t ioto_cap = 64 * 1024;
   const size_t main_cap = 64 * 1024;

   f->ioto_map = calloc(1, ioto_cap);
   f->main_map = calloc(1, main_cap);
   CHECK(f->ioto_map && f->main_map);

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
   f->dev.rodata.mesh_launch_indices = UINT64_C(0x1000080000);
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

   f->arena_va = (struct agx_va){.addr = shader_base + 0x20000, .size_B = ioto_cap};
   f->arena_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->arena_va, .size = ioto_cap, .refcnt = 1};
   f->main_va = (struct agx_va){.addr = UINT64_C(0x50000000), .size_B = main_cap};
   f->main_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->main_va, .size = main_cap, .refcnt = 1};

   f->mesh_code_va = (struct agx_va){.addr = shader_base + 0x40000, .size_B = 4096};
   f->mesh_code_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->mesh_code_va, .size = 4096, .refcnt = 1};
   f->mesh_linked_va = (struct agx_va){.addr = shader_base + 0x42000, .size_B = 4096};
   f->mesh_linked_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->mesh_linked_va, .size = 4096, .refcnt = 1};

   f->obj_code_va = (struct agx_va){.addr = shader_base + 0x44000, .size_B = 4096};
   f->obj_code_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->obj_code_va, .size = 4096, .refcnt = 1};
   f->obj_linked_va = (struct agx_va){.addr = shader_base + 0x46000, .size_B = 4096};
   f->obj_linked_bo = (struct agx_bo){
      .dev = &f->dev.dev, .va = &f->obj_linked_va, .size = 4096, .refcnt = 1};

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

   /* Native G17P mesh shader with threadgroup memory, scratch, root, and rodata. */
   f->mesh_s.bo = &f->mesh_code_bo;
   f->mesh_s.info.stage = MESA_SHADER_MESH;
   f->mesh_s.b.info.stage = MESA_SHADER_MESH;
   f->mesh_s.b.info.binary_size = 512;
   f->mesh_s.b.info.scratch_size = 128;
   f->mesh_s.b.info.local_size = 4096;
   f->mesh_s.b.info.rodata.base_uniform = 64;
   f->mesh_s.b.info.rodata.size_16 = 8;
   f->mesh_s.b.info.rodata.offset = 64;
   f->mesh_s.info.agx3_uses_root = true;
   f->mesh_s.info.agx3_root_uniform = 4;
   f->mesh_s.info.set_count = 2;

   f->mesh_linked.b.bo = &f->mesh_linked_bo;
   f->mesh_linked.b.entry_offset = 0x80;
   f->mesh_linked.b.size = 512;
   f->mesh_linked.b.scratch_size = 64;
   f->mesh_linked.b.nr_gprs = 32;
   f->mesh_linked.b.g17p_compiler_d_valid = true;
   f->mesh_linked.b.g17p_compiler_d = 32;

   /* Native G17P predicated object shader with rodata. */
   f->obj_s.bo = &f->obj_code_bo;
   f->obj_s.info.stage = MESA_SHADER_TASK;
   f->obj_s.b.info.stage = MESA_SHADER_TASK;
   f->obj_s.b.info.binary_size = 256;
   f->obj_s.b.info.local_size = 0;
   f->obj_s.b.info.rodata.base_uniform = 16;
   f->obj_s.b.info.rodata.size_16 = 4;
   f->obj_s.b.info.rodata.offset = 32;

   f->obj_linked.b.bo = &f->obj_linked_bo;
   f->obj_linked.b.entry_offset = 0x80;
   f->obj_linked.b.size = 256;
   f->obj_linked.b.nr_gprs = 16;
   f->obj_linked.b.g17p_compiler_d_valid = true;
   f->obj_linked.b.g17p_compiler_d = 16;
}

static void
fixture_fini(struct test_fixture *f)
{
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->mesh_linked);
   hk_g17p_linked_graphics_cache_finish(&f->dev, &f->obj_linked);
   util_dynarray_fini(&f->cmd.large_bos);
   free(f->cmd.retained_set);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free(f->ioto_map);
   free(f->main_map);
}

static void
assert_matches_fresh(const struct test_fixture *f, uint64_t va,
                     uint32_t emitted_len, const struct hk_shader *s,
                     const struct hk_linked_shader *linked,
                     const struct agx3_ioto_uniform_range *ranges,
                     size_t range_count, bool object, bool patchable)
{
   CHECK(va >= f->arena_va.addr &&
         va + emitted_len <= f->arena_va.addr + f->arena_va.size_B);
   const struct agx3_g17p_graphics_program_desc d = {
      .usc_clusters = f->dev.dev.params.num_clusters_total,
      .program_va = va,
      .shader_va = linked->b.bo->va->addr + linked->b.entry_offset,
      .uniform_ranges = ranges,
      .uniform_range_count = range_count,
      .shader_binary_size = linked->b.size,
      .scratch_size = MAX3(linked->b.scratch_size, s->b.info.scratch_size,
                           linked->b.agx3_spectpr_scratch_size),
      .nr_gprs = linked->b.nr_gprs,
      .compiler_d_valid = linked->b.g17p_compiler_d_valid,
      .compiler_d = linked->b.g17p_compiler_d,
      .threadgroup_memory_size_B = object ? 0 : s->b.info.local_size,
      .patchable = patchable,
   };
   struct agx3_g17p_graphics_program fresh;
   CHECK(agx3_g17p_graphics_program_generate(f->dev.dev.chip, &d, &fresh));
   CHECK(fresh.length == emitted_len);
   const uint8_t *got = f->ioto_map + (va - f->arena_va.addr);
   CHECK(memcmp(got, fresh.bytes, fresh.length) == 0);
}

static void
test_mesh_and_object_loader_caching(void)
{
   struct test_fixture f;
   fixture_init(&f);
   struct hk_cmd_buffer *cmd = &f.cmd;

   /* 1. Initial mesh program publish creates 1 cached loader and writes into
    *    cmd->ioto with byte-for-byte parity against fresh generation. */
   const uint64_t root0 = UINT64_C(0x60000000);
   cmd->state.gfx.root = root0;
   const uint64_t m_va0 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0 != 0);
   CHECK(cmd->ioto.programs == 1);
   CHECK(cmd->g17p_gfx_caches_used);
   CHECK(cmd->used_gfx);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len0 = cmd->ioto.cursor - (uint32_t)(m_va0 - f.arena_va.addr);
   struct agx3_ioto_uniform_range m_ranges[3] = {
      {.start_halfs = 0, .size_halfs = 2,
       .address = f.dev.rodata.mesh_launch_indices},
      {.start_halfs = 4, .size_halfs = 12, .address = root0},
      {.start_halfs = 64, .size_halfs = 8,
       .address = f.mesh_code_va.addr + f.mesh_s.b.info.rodata.offset},
   };
   assert_matches_fresh(&f, m_va0, m_len0, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);

   /* 2. Exact reuse on unchanged root emits 0 new Ioto bytes. */
   const uint32_t cursor_after_m0 = cmd->ioto.cursor;
   const uint64_t m_va0_dup = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0_dup == m_va0);
   CHECK(cmd->ioto.programs == 1);
   CHECK(cmd->ioto.cursor == cursor_after_m0);
   CHECK(count_loaders(&f.mesh_linked) == 1);

   /* 3. Object program uses g17p_ioto[2], caches loader on obj_linked, and
    *    caches the 8-byte uniform0 pointer upload. */
   const uint64_t params0 = UINT64_C(0x50001000);
   cmd->state.gfx.mesh.object_params = params0;
   const uint32_t main_off_before_o0 = cmd->uploader.main.offset;
   const uint64_t o_va0 = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va0 != 0);
   CHECK(cmd->ioto.programs == 2);
   CHECK(cmd->uploader.main.offset > main_off_before_o0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_src == params0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_va != 0);
   CHECK(count_loaders(&f.obj_linked) == 1);
   const uint32_t o_len0 = cmd->ioto.cursor - (uint32_t)(o_va0 - f.arena_va.addr);
   struct agx3_ioto_uniform_range o_ranges[2] = {
      {.start_halfs = 0, .size_halfs = 4,
       .address = cmd->state.gfx.mesh.last_object_ptr_va},
      {.start_halfs = 16, .size_halfs = 4,
       .address = f.obj_code_va.addr + f.obj_s.b.info.rodata.offset},
   };
   assert_matches_fresh(&f, o_va0, o_len0, &f.obj_s, &f.obj_linked,
                        o_ranges, 2, true, false);

   /* 4. Repeated object program with identical object_params reuses BOTH the
    *    8-byte pointer upload and g17p_ioto[2] (0 bytes uploaded/emitted). */
   const uint32_t main_off_after_o0 = cmd->uploader.main.offset;
   const uint32_t cursor_after_o0 = cmd->ioto.cursor;
   const uint64_t o_va0_dup = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va0_dup == o_va0);
   CHECK(cmd->uploader.main.offset == main_off_after_o0);
   CHECK(cmd->ioto.programs == 2);
   CHECK(cmd->ioto.cursor == cursor_after_o0);

   /* 5. Mesh slot g17p_ioto[0] was NOT clobbered by object slot [2]. */
   const uint64_t m_va0_still = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va0_still == m_va0);
   CHECK(cmd->ioto.programs == 2);

   /* 6. Moved object_params uploads a new 8-byte pointer and patches the
    *    existing cached object loader in-place without rebuilding. */
   const uint64_t params1 = UINT64_C(0x50001040);
   cmd->state.gfx.mesh.object_params = params1;
   const uint64_t o_va1 = hk_upload_native_mesh_program(
      cmd, &f.obj_s, &f.obj_linked, true, false);
   CHECK(o_va1 != 0 && o_va1 != o_va0);
   CHECK(cmd->ioto.programs == 3);
   CHECK(count_loaders(&f.obj_linked) == 1);
   const uint32_t o_len1 = cmd->ioto.cursor - (uint32_t)(o_va1 - f.arena_va.addr);
   o_ranges[0].address = cmd->state.gfx.mesh.last_object_ptr_va;
   assert_matches_fresh(&f, o_va1, o_len1, &f.obj_s, &f.obj_linked,
                        o_ranges, 2, true, false);

   /* 7. Moved mesh root patches existing cached mesh loader in-place. */
   const uint64_t root1 = root0 + 0x400;
   cmd->state.gfx.root = root1;
   const uint64_t m_va1 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va1 != 0 && m_va1 != m_va0);
   CHECK(cmd->ioto.programs == 4);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len1 = cmd->ioto.cursor - (uint32_t)(m_va1 - f.arena_va.addr);
   m_ranges[1].address = root1;
   assert_matches_fresh(&f, m_va1, m_len1, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);

   /* 7b. Advancing mesh.launch patches the cached mesh loader in-place without
    *     rebuilding or touching the descriptor root. */
   cmd->state.gfx.mesh.launch = 1;
   const uint64_t m_va2 = hk_upload_native_mesh_program(
      cmd, &f.mesh_s, &f.mesh_linked, false, false);
   CHECK(m_va2 != 0 && m_va2 != m_va1);
   CHECK(cmd->ioto.programs == 5);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   const uint32_t m_len2 = cmd->ioto.cursor - (uint32_t)(m_va2 - f.arena_va.addr);
   m_ranges[0].address = f.dev.rodata.mesh_launch_indices + 4;
   assert_matches_fresh(&f, m_va2, m_len2, &f.mesh_s, &f.mesh_linked,
                        m_ranges, 3, false, false);
   cmd->state.gfx.mesh.launch = 0;

   /* 8. Command-buffer reset clears all 3 g17p_ioto slots and mesh upload
    *    caches cleanly, while cached loaders on linked shaders survive. */
   hk_reset_cmd_buffer_quiesced(cmd, 0, true);
   CHECK(!cmd->g17p_gfx_caches_used);
   CHECK(cmd->state.gfx.g17p_ioto[0].loader_program == 0);
   CHECK(cmd->state.gfx.g17p_ioto[2].loader_program == 0);
   CHECK(cmd->state.gfx.mesh.last_object_ptr_va == 0);
   CHECK(cmd->state.gfx.mesh.last_g17p_params.va == 0);
   CHECK(count_loaders(&f.mesh_linked) == 1);
   CHECK(count_loaders(&f.obj_linked) == 1);

   fixture_fini(&f);
   printf("PASS test_mesh_and_object_loader_caching\n");
}

static void
count_cf_ops(struct exec_list *cf_list, unsigned *alu_out, unsigned *div_out)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *block = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            (*alu_out)++;
            if (alu->op == nir_op_udiv || alu->op == nir_op_umod ||
                alu->op == nir_op_frcp)
               (*div_out)++;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count_cf_ops(&nif->then_list, alu_out, div_out);
         count_cf_ops(&nif->else_list, alu_out, div_out);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         count_cf_ops(&loop->body, alu_out, div_out);
      }
   }
}

static void
assert_object_whole_fastpath(nir_shader *nir, const char *name)
{
   CHECK(nir != NULL);
   nir_validate_shader(nir, name);

   /* Find the deepest dont_flatten if/else whose else branch holds the
    * multi-launch division fallback while then holds the whole-grid path. */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool found_whole_split = false;
   nir_foreach_block(block, impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (!next || next->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(next);
      unsigned then_alu = 0, then_div = 0;
      unsigned else_alu = 0, else_div = 0;
      count_cf_ops(&nif->then_list, &then_alu, &then_div);
      count_cf_ops(&nif->else_list, &else_alu, &else_div);
      if (else_div > 0) {
         CHECK(nif->control == nir_selection_control_dont_flatten);
         CHECK(then_div == 0);
         CHECK(then_alu < else_alu);
         found_whole_split = true;
      }
   }
   CHECK(found_whole_split);
   ralloc_free(nir);
}

static void
test_g17p_mesh_object_nir_fastpath(void)
{
   assert_object_whole_fastpath(
      hk_build_predicated_mesh_object(AGX_CHIP_G17P),
      "predicated_mesh_object_g17p");
   assert_object_whole_fastpath(
      hk_build_task_mesh_object(AGX_CHIP_G17P),
      "task_mesh_object_g17p");

   /* Non-gen1 mesh chips keep a valid passthrough predicated object. */
   nir_shader *m5 = hk_build_predicated_mesh_object(AGX_CHIP_G17S);
   CHECK(m5 != NULL);
   nir_validate_shader(m5, "predicated_mesh_object_g17s");
   ralloc_free(m5);

   printf("PASS test_g17p_mesh_object_nir_fastpath\n");
}

static void
test_vdm_mesh_state_elision(void)
{
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));

   struct agx_vdm_mesh_state_info info = {
      .raw_prefix = {4u | (5u << 8), 0x30u, 0, 0},
      .object_pipeline = UINT64_C(0x1000040000),
      .mesh_pipeline = UINT64_C(0x1000040100),
      .raw_object_template = 0,
      .raw_mesh_template = 0x40,
      .raw_tail = {0, 63u | ((63u >> 4) << 16), 32u | (1u << 11) | (1u << 22), 0, 0},
   };
   CHECK(agx_vdm_m5_mesh_set_output_limits(&info, 64, 64, 4));

   uint8_t mesh_a[AGX_VDM_MESH_STATE_LENGTH];
   uint8_t mesh_b[AGX_VDM_MESH_STATE_LENGTH];
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &info, mesh_a));

   /* 1. First mesh state emits; identical repeat elides. */
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_a, sizeof(mesh_a)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_a, sizeof(mesh_a)));

   /* 2. Changing object_pipeline forces emission; repeat elides. */
   info.object_pipeline += 0x40;
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17P, &info, mesh_b));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   /* 3. Interleaving a 28-byte VDM vertex state invalidates the 56-byte mesh
    *    state cleanly (and vice versa). */
   uint8_t vs_state[AGX_VDM_STATE_UPDATE_LENGTH];
   memset(vs_state, 0x5a, sizeof(vs_state));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, vs_state, sizeof(vs_state)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, vs_state, sizeof(vs_state)));
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));
   CHECK(!hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   /* 4. Explicit stream invalidation forces re-emission. */
   hk_cs_invalidate_vdm_vertex_state(&cs);
   CHECK(hk_cs_should_emit_agx3_vdm_vs(&cs, mesh_b, sizeof(mesh_b)));

   printf("PASS test_vdm_mesh_state_elision\n");
}

static void
test_mesh_skip_marks_stream_linked_and_patch_bo(void)
{
   struct test_fixture f;
   fixture_init(&f);

   uint8_t *stream_mem = calloc(1, 32768);
   CHECK(stream_mem);

   struct hk_cmd_bo stream_bo;
   memset(&stream_bo, 0, sizeof(stream_bo));
   stream_bo.map = stream_mem;
   stream_bo.addr = AGX_G17P_VDM_USER_BASE + 0x100000ULL;
   stream_bo.size = 32768;
   stream_bo.stream_only = true;
   list_addtail(&stream_bo.link, &f.cmd.uploader.main.bos);

   struct hk_cs cs, pre_cs;
   memset(&cs, 0, sizeof(cs));
   memset(&pre_cs, 0, sizeof(pre_cs));
   cs.cmd = &f.cmd;
   cs.type = HK_CS_VDM;
   cs.start = stream_mem;
   cs.current = stream_mem + 256;
   cs.end = stream_mem + 32768;
   cs.chunk.cpu = stream_mem;
   cs.chunk.gpu = stream_bo.addr;
   cs.g17p_bind_tail.valid = true;
   cs.restart_index_set = true;
   cs.agx3_vdm_vs_emitted_valid = true;

   pre_cs.cmd = &f.cmd;
   pre_cs.type = HK_CS_CDM;
   f.cmd.current_cs.gfx = &cs;
   f.cmd.current_cs.pre_gfx = &pre_cs;

   uint8_t *patch_cpu = cs.current;
   const uint64_t patch_addr = hk_cs_current_addr(&cs);
   const uint32_t orig[2] = {UINT32_C(0x40000d2c), UINT32_C(0x11223344)};
   memcpy(patch_cpu, orig, sizeof(orig));
   cs.current += 9 * (AGX_VDM_MESH_STATE_LENGTH + AGX_VDM_MESH_DISPATCH_LENGTH);

   CHECK(!cs.stream_linked);
   CHECK(!stream_bo.stream_linked);

   hk_g17p_queue_mesh_skip_link(&f.cmd, &cs, patch_cpu, patch_addr,
                                UINT64_C(0x500000), 0, 0, 7, 0);

   CHECK(!vk_command_buffer_has_error(&f.cmd.vk));
   CHECK(cs.stream_linked);
   CHECK(stream_bo.stream_linked);
   CHECK(!cs.g17p_bind_tail.valid);
   CHECK(!cs.restart_index_set);
   CHECK(!cs.agx3_vdm_vs_emitted_valid);
   CHECK(pre_cs.g17p_mesh_skip_pending.count == 1);

   const struct libagx_g17p_mesh_skip_job *job =
      pre_cs.g17p_mesh_skip_pending.jobs.cpu;
   CHECK(job->patch_addr == patch_addr);
   CHECK(job->orig_w0 == orig[0] && job->orig_w1 == orig[1]);
   CHECK((job->skip_w0 & AGX_VDM_STREAM_LINK_CORE_HEADER_MASK) ==
         AGX_VDM_STREAM_LINK_CORE_HEADER);

   list_del(&stream_bo.link);
   free(stream_mem);
   fixture_fini(&f);
   printf("PASS test_mesh_skip_marks_stream_linked_and_patch_bo\n");
}

static void
test_mesh_skip_decision_logic(void)
{
   const uint32_t orig_w0 = UINT32_C(0x40000d2c), orig_w1 = UINT32_C(0x11223344);
   const uint32_t skip_w0 = UINT32_C(0x30000000), skip_w1 = UINT32_C(0x55667788);
   uint32_t target[2] = {0, 0};

   struct {
      uint32_t grid[3];
      bool has_count;
      uint32_t draw_id, draw_count;
      bool has_pred;
      uint32_t pred, inverted;
      bool expect_tail;
   } cases[] = {
      /* Fits in launch 0 (<= 524287 and y <= 65535) -> patch skip link. */
      {{1, 1, 1}, false, 0, 0, false, 0, 0, false},
      {{524287, 1, 1}, false, 0, 0, false, 0, 0, false},
      {{1, 65535, 1}, false, 0, 0, false, 0, 0, false},
      {{8, 65535, 1}, false, 0, 0, false, 0, 0, false}, /* 524280 */
      /* Exceeds launch 0 -> restore orig words. */
      {{524288, 1, 1}, false, 0, 0, false, 0, 0, true},
      {{1, 65536, 1}, false, 0, 0, false, 0, 0, true},
      {{8, 65536, 1}, false, 0, 0, false, 0, 0, true},
      /* 32-bit overflow in y*z or x*(y*z) -> must still detect needs_tail. */
      {{1, 0x10000u, 0x10000u}, false, 0, 0, false, 0, 0, true},
      {{0x10000u, 0x10000u, 1}, false, 0, 0, false, 0, 0, true},
      /* Zero dimension -> disabled/skip even when another axis > 65535. */
      {{0, 65536, 1}, false, 0, 0, false, 0, 0, false},
      {{524288, 0, 1}, false, 0, 0, false, 0, 0, false},
      {{524288, 1, 0}, false, 0, 0, false, 0, 0, false},
      /* Indirect count enabled vs disabled. */
      {{524288, 1, 1}, true, 2, 3, false, 0, 0, true},
      {{524288, 1, 1}, true, 3, 3, false, 0, 0, false},
      /* Predicated (normal & inverted). */
      {{524288, 1, 1}, false, 0, 0, true, 1, 0, true},
      {{524288, 1, 1}, false, 0, 0, true, 0, 0, false},
      {{524288, 1, 1}, false, 0, 0, true, 0, 1, true},
      {{524288, 1, 1}, false, 0, 0, true, 1, 1, false},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      uint32_t grid[3] = {cases[i].grid[0], cases[i].grid[1], cases[i].grid[2]};
      uint32_t count = cases[i].draw_count;
      uint32_t pred = cases[i].pred;
      struct libagx_g17p_mesh_skip_job job = {
         .patch_addr = (uintptr_t)target,
         .grid_addr = (uintptr_t)grid,
         .count_addr = cases[i].has_count ? (uintptr_t)&count : 0,
         .pred_addr = cases[i].has_pred ? (uintptr_t)&pred : 0,
         .draw_id = cases[i].draw_id,
         .inverted = cases[i].inverted,
         .orig_w0 = orig_w0,
         .orig_w1 = orig_w1,
         .skip_w0 = skip_w0,
         .skip_w1 = skip_w1,
      };
      target[0] = target[1] = 0;
      libagx_g17p_patch_mesh_skip_one(&job);
      CHECK(target[0] == (cases[i].expect_tail ? orig_w0 : skip_w0));
      CHECK(target[1] == (cases[i].expect_tail ? orig_w1 : skip_w1));
   }

   /* Disabled by count_addr or pred_addr must NOT dereference grid_addr
    * (passing NULL catches any out-of-bounds indirect-buffer read). */
   uint32_t zero_count = 0, zero_pred = 0;
   struct libagx_g17p_mesh_skip_job oob_count_job = {
      .patch_addr = (uintptr_t)target,
      .grid_addr = 0,
      .count_addr = (uintptr_t)&zero_count,
      .draw_id = 0,
      .orig_w0 = orig_w0,
      .orig_w1 = orig_w1,
      .skip_w0 = skip_w0,
      .skip_w1 = skip_w1,
   };
   libagx_g17p_patch_mesh_skip_one(&oob_count_job);
   CHECK(target[0] == skip_w0 && target[1] == skip_w1);

   struct libagx_g17p_mesh_skip_job oob_pred_job = {
      .patch_addr = (uintptr_t)target,
      .grid_addr = 0,
      .pred_addr = (uintptr_t)&zero_pred,
      .inverted = 0,
      .orig_w0 = orig_w0,
      .orig_w1 = orig_w1,
      .skip_w0 = skip_w0,
      .skip_w1 = skip_w1,
   };
   libagx_g17p_patch_mesh_skip_one(&oob_pred_job);
   CHECK(target[0] == skip_w0 && target[1] == skip_w1);

   printf("PASS test_mesh_skip_decision_logic\n");
}

int
main(void)
{
   test_mesh_and_object_loader_caching();
   test_g17p_mesh_object_nir_fastpath();
   test_vdm_mesh_state_elision();
   test_mesh_skip_marks_stream_linked_and_patch_bo();
   test_mesh_skip_decision_logic();
   return 0;
}
