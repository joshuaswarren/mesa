/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_shader.h"
#include "agx_abi.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>

enum desc_uniformity {
   DESC_UNIFORM_CONST,
   DESC_NONUNIFORM_LANE,
   DESC_NONUNIFORM_SUBGROUP,
};

static nir_phi_instr *
create_scalar_phi(nir_shader *shader)
{
   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   return phi;
}

static bool
run_case(const char *name, enum desc_uniformity kind, bool expect_versioned)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   /* Descriptor table entry: { u64 base, u32 size } (16 bytes per SSBO). */
   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc_off = NULL;
   switch (kind) {
   case DESC_UNIFORM_CONST:
      desc_off = nir_imm_int(&b, 0);
      break;
   case DESC_NONUNIFORM_LANE: {
      /* Lanes select distinct SSBO array elements (e.g. 64- vs 68-byte
       * descriptors). Defined outside the loop so it is loop-invariant,
       * but per-invocation divergent. */
      nir_def *lane = nir_load_local_invocation_index(&b);
      desc_off = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1), 4);
      break;
   }
   case DESC_NONUNIFORM_SUBGROUP: {
      /* Subgroups within the same workgroup select distinct SSBO array
       * elements. Subgroup-uniform, but NOT workgroup-uniform. */
      nir_def *sg = nir_load_subgroup_id(&b);
      desc_off = nir_ishl_imm(&b, nir_iand_imm(&b, sg, 1), 4);
      break;
   }
   }

   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, desc_off, .access = ACCESS_CAN_SPECULATE, .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_iadd_imm(&b, desc_off, 8),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 4);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 8)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* 5 adjacent 4-byte fields inside a 32-byte AoS record (saves 4 checks). */
   nir_def *rec_off = nir_amul(&b, iv, nir_imm_int(&b, 32));
   nir_def *sum = zero;
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }

   /* Exercise both subgroup-convergent and workgroup-convergent ops inside
    * the loop body. */
   if (kind == DESC_NONUNIFORM_LANE) {
      sum = nir_reduce(&b, sum, .reduction_op = nir_op_iadd);
   } else if (kind == DESC_NONUNIFORM_SUBGROUP) {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }

   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before aligned robust loop");

   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);

   nir_validate_shader(b.shader, "after aligned robust loop");

   unsigned top_ifs = 0, top_loops = 0;
   unsigned bounded_loads = 0, unbounded_loads = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
      else if (node->type == nir_cf_node_loop)
         top_loops++;
   }
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_bounded)
            bounded_loads++;
         else if (intr->intrinsic == nir_intrinsic_load_global)
            unbounded_loads++;
      }
   }

   bool ok = true;
   if (changed != expect_versioned) {
      fprintf(stderr, "FAIL %s: changed=%d expected=%d\n", name, changed,
              expect_versioned);
      ok = false;
   }
   if (expect_versioned) {
      if (top_ifs != 1 || top_loops != 0 || unbounded_loads != 5 ||
          bounded_loads != 5) {
         fprintf(stderr,
                 "FAIL %s: expected versioned fast+slow loops "
                 "(top_ifs=%u top_loops=%u unbounded=%u bounded=%u)\n",
                 name, top_ifs, top_loops, unbounded_loads, bounded_loads);
         ok = false;
      }
   } else {
      if (top_ifs != 0 || top_loops != 1 || unbounded_loads != 0 ||
          bounded_loads != 5) {
         fprintf(stderr,
                 "FAIL %s: expected intact loop "
                 "(top_ifs=%u top_loops=%u unbounded=%u bounded=%u)\n",
                 name, top_ifs, top_loops, unbounded_loads, bounded_loads);
         ok = false;
      }
   }

   ralloc_free(b.shader);
   return ok;
}

static bool
has_zero_page_const(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_load_const)
            continue;
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         if (lc->def.bit_size == 64 && lc->def.num_components == 1 &&
             lc->value[0].u64 == AGX_ZERO_PAGE_ADDRESS)
            return true;
      }
   }
   return false;
}

static unsigned
count_intrinsics(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == op)
            n++;
      }
   }
   return n;
}

static bool
run_soft_fault_bounded_read_invocation(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "soft_fault_bounded_read_invocation");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Subgroup-uniform bounded index through read_invocation(iand(x, 0x7ff)). */
   nir_def *raw = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, idx_ptr, nir_u2u64(&b, nir_ishl_imm(&b, iv, 2))),
                                  .align_mul = 4);
   nir_def *masked = nir_iand_imm(&b, raw, 0x7ff);
   nir_def *ib = nir_read_invocation(&b, masked, zero);
   nir_def *rec_off = nir_ishl_imm(&b, ib, 7); /* stride = 128 */
   nir_def *sum = zero;
   for (unsigned f = 0; f < 9; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before soft_fault_bounded_read_invocation");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after soft_fault_bounded_read_invocation");

   /* 9 rewritten struct loads in fast loop + 1 pre-loop limit load + 2 cloned
    * index loads (fast and slow loops) = 12 load_global intrinsics total. */
   unsigned unb = count_intrinsics(b.shader, nir_intrinsic_load_global);
   unsigned bnd = count_intrinsics(b.shader, nir_intrinsic_load_global_bounded);
   bool zpage = has_zero_page_const(b.shader);
   bool ok = changed && unb == 12 && bnd == 9 && !zpage;
   if (!ok) {
      fprintf(stderr,
              "FAIL soft_fault_bounded_read_invocation: changed=%d unb=%u "
              "bnd=%u zpage=%d\n",
              changed, unb, bnd, zpage);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_soft_fault_escaping_nested_and_distributed(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "soft_fault_escaping_nested_distributed");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *lane = nir_load_local_invocation_index(&b);

   /* Nested inside an outer uniform if, with an escaping accumulator and
    * distributed amul(ior(ishl(ib, 4), word_idx), 4) addressing. */
   nir_push_if(&b, nir_ine_imm(&b, bound, 0));

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr *acc_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_phi_instr_add_src(acc_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 8)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *ib = nir_iand_imm(&b, nir_iadd(&b, iv, lane), 0x3ff);
   nir_def *word_base = nir_ishl_imm(&b, ib, 4); /* 16 words = 64 B stride */
   nir_def *sum = acc;
   for (unsigned f = 0; f < 9; f++) {
      nir_def *word_off = nir_ior_imm(&b, word_base, f);
      nir_def *byte_off = nir_amul(&b, word_off, nir_imm_int(&b, 4));
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, byte_off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_phi_instr_add_src(acc_phi, latch, sum);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_builder_instr_insert(&b, &acc_phi->instr);
   nir_pop_loop(&b, loop);

   /* Escaping use of acc outside the loop. */
   nir_store_global(&b, acc, out_ptr, .align_mul = 4);
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before soft_fault_escaping_nested");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after soft_fault_escaping_nested");

   unsigned unb = count_intrinsics(b.shader, nir_intrinsic_load_global);
   unsigned bnd = count_intrinsics(b.shader, nir_intrinsic_load_global_bounded);
   bool zpage = has_zero_page_const(b.shader);
   bool ok = changed && unb == 9 && bnd == 9 && !zpage;
   if (!ok) {
      fprintf(stderr,
              "FAIL soft_fault_escaping_nested_distributed: changed=%d unb=%u "
              "bnd=%u zpage=%d\n",
              changed, unb, bnd, zpage);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_soft_fault_ufind_msb_uses_vbase(bool pad_large, bool expect_versioned)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options,
      pad_large ? "soft_fault_large_unbounded_skipped"
                : "soft_fault_ufind_msb_vbase");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *lane = nir_load_local_invocation_index(&b);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 8)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* ufind_msb(0) == 0xffffffff, so it is NOT statically bounded; must use
    * vbase/zero-page fallback on small loops and be skipped on >450-instr loops. */
   nir_def *msb = nir_ufind_msb(&b, nir_iadd(&b, iv, lane));
   nir_def *ib = nir_read_invocation(&b, msb, zero);
   nir_def *rec_off = nir_ishl_imm(&b, ib, 6); /* stride = 64 */
   nir_def *sum = zero;
   for (unsigned f = 0; f < 9; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   if (pad_large) {
      for (unsigned k = 0; k < 460; k++)
         sum = nir_ixor(&b, sum, iv);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before soft_fault_ufind_msb");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after soft_fault_ufind_msb");

   bool zpage = has_zero_page_const(b.shader);
   bool ok = changed == expect_versioned && (expect_versioned ? zpage : !zpage);
   if (!ok) {
      fprintf(stderr,
              "FAIL soft_fault_ufind_msb(pad_large=%d): changed=%d expected=%d "
              "zpage=%d\n",
              pad_large, changed, expect_versioned, zpage);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_non_pot_stride_case(bool bounded_ib, bool expect_versioned)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options,
      bounded_ib ? "non_pot_bounded_versions" : "non_pot_unbounded_rejected");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_imm_int(&b, 8),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 4);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *raw_ib = nir_load_global(&b, 1, 32,
                                     nir_iadd(&b, idx_ptr, nir_u2u64(&b, nir_ishl_imm(&b, iv, 2))),
                                     .align_mul = 4);
   nir_def *ib = bounded_ib ? nir_iand_imm(&b, raw_ib, 0xff) : raw_ib;
   nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, 48));
   nir_def *sum = zero;
   for (unsigned f = 0; f < 9; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before non_pot_stride");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after non_pot_stride");

   bool ok = changed == expect_versioned;
   if (!ok) {
      fprintf(stderr,
              "FAIL non_pot_stride(bounded=%d): changed=%d expected=%d\n",
              bounded_ib, changed, expect_versioned);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_soft_fault_min_saved_checks(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "soft_fault_min_saved_checks");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_imm_int(&b, 8),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 4);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Only 5 loads (4 saved checks): below soft_fault's 8-check threshold. */
   nir_def *raw_ib = nir_load_global(&b, 1, 32,
                                     nir_iadd(&b, idx_ptr, nir_u2u64(&b, nir_ishl_imm(&b, iv, 2))),
                                     .align_mul = 4);
   nir_def *ib = nir_iand_imm(&b, raw_ib, 0xff);
   nir_def *rec_off = nir_ishl_imm(&b, ib, 6);
   nir_def *sum = zero;
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   bool ok = !changed;
   if (!ok) {
      fprintf(stderr, "FAIL soft_fault_min_saved_checks: expected skipped\n");
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_u2u32_narrowing_ushr64_unbounded(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "u2u32_narrowing_ushr64_unbounded");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* 64-bit load shifted right by 16 then narrowed to 32-bit can exceed 65535
    * (e.g. (1ull << 32) >> 16 == 65536). Must not take the zero-vbase bound
    * fast path; must fall back to bound % stride == 0 with zero-page vbase. */
   nir_def *raw64 = nir_load_global(
      &b, 1, 64,
      nir_iadd(&b, idx_ptr, nir_u2u64(&b, nir_ishl_imm(&b, iv, 3))),
      .align_mul = 8);
   nir_def *ib = nir_u2u32(&b, nir_ushr_imm(&b, raw64, 16));
   nir_def *rec_off = nir_ishl_imm(&b, ib, 6); /* stride = 64 */
   nir_def *sum = zero;
   for (unsigned f = 0; f < 9; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before u2u32_narrowing_ushr64");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after u2u32_narrowing_ushr64");

   bool zpage = has_zero_page_const(b.shader);
   bool ok = changed && zpage;
   if (!ok) {
      fprintf(stderr,
              "FAIL u2u32_narrowing_ushr64_unbounded: changed=%d zpage=%d\n",
              changed, zpage);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_chained_load_supplies_index(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "chained_load_supplies_index");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc0 = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base0 = nir_pack_64_2x32_split(&b, nir_channel(&b, desc0, 0),
                                           nir_channel(&b, desc0, 1));
   nir_def *bound0 = nir_channel(&b, desc0, 2);

   nir_def *desc1 = nir_load_global_constant_offset(
      &b, 4, 32, ds, nir_imm_int(&b, 16),
      .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base1 = nir_pack_64_2x32_split(&b, nir_channel(&b, desc1, 0),
                                           nir_channel(&b, desc1, 1));
   nir_def *bound1 = nir_channel(&b, desc1, 2);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Group 1: 5 loads; the first load supplies the anchor/index for Group 2. */
   nir_def *raw = nir_load_global(
      &b, 1, 32,
      nir_iadd(&b, idx_ptr, nir_u2u64(&b, nir_ishl_imm(&b, iv, 2))),
      .align_mul = 4);
   nir_def *ib0 = nir_iand_imm(&b, raw, 0xff);
   nir_def *off0 = nir_ishl_imm(&b, ib0, 6);
   nir_def *idx_from_g1 = nir_load_global_bounded(&b, 1, 32, base0, off0,
                                                  bound0, .align_mul = 4);
   nir_def *sum = idx_from_g1;
   for (unsigned f = 1; f < 5; f++) {
      nir_def *v = nir_load_global_bounded(
         &b, 1, 32, base0, nir_iadd_imm(&b, off0, f * 4), bound0,
         .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }

   /* Group 2: 5 loads anchored directly at Group 1's rewritten load. */
   nir_def *off1 = nir_ishl_imm(&b, idx_from_g1, 6);
   for (unsigned f = 0; f < 5; f++) {
      nir_def *o = f ? nir_iadd_imm(&b, off1, f * 4) : off1;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base1, o, bound1,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before chained_load_supplies_index");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after chained_load_supplies_index");

   /* 10 rewritten struct loads + 1 limit + 2 cloned raw loads = 13 total. */
   unsigned unb = count_intrinsics(b.shader, nir_intrinsic_load_global);
   unsigned bnd = count_intrinsics(b.shader, nir_intrinsic_load_global_bounded);
   bool ok = changed && unb == 13 && bnd == 10;
   if (!ok) {
      fprintf(stderr,
              "FAIL chained_load_supplies_index: changed=%d unb=%u bnd=%u\n",
              changed, unb, bnd);
   }
   ralloc_free(b.shader);
   return ok;
}

static bool
run_nested_loop_hoisted_vec4_and_cross_block(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "nested_loop_hoisted_vec4_cross_block");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *desc_off = nir_imm_int(&b, 32);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *idx_ptr = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *limit = nir_load_global(&b, 1, 32, idx_ptr, .align_mul = 4);
   nir_def *lane = nir_load_local_invocation_index(&b);

   /* Outer loop containing an inner loop with an escaping accumulator,
    * a loop-local invariant vec4 descriptor load (hoisted bound), and
    * loads split across two blocks (cross-block anchor_def grouping). */
   nir_loop *outer = nir_push_loop(&b);
   nir_block *outer_pre = nir_loop_predecessor_block(outer);
   nir_block *outer_hdr = nir_loop_first_block(outer);
   nir_phi_instr *oi_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(oi_phi, outer_pre, zero);
   nir_def *oi = &oi_phi->def;

   nir_push_if(&b, nir_uge(&b, oi, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_loop *inner = nir_push_loop(&b);
   nir_block *inner_pre = nir_loop_predecessor_block(inner);
   nir_block *inner_hdr = nir_loop_first_block(inner);
   nir_phi_instr *ii_phi = create_scalar_phi(b.shader);
   nir_phi_instr *acc_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(ii_phi, inner_pre, zero);
   nir_phi_instr_add_src(acc_phi, inner_pre, zero);
   nir_def *ii = &ii_phi->def;
   nir_def *acc = &acc_phi->def;

   nir_push_if(&b, nir_uge(&b, ii, limit));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Loop-local descriptor load whose base/offset are loop-invariant. */
   nir_def *desc = nir_load_global_constant_offset(
      &b, 4, 32, ds, desc_off, .access = ACCESS_CAN_SPECULATE, .align_mul = 16);
   nir_def *base = nir_pack_64_2x32_split(&b, nir_channel(&b, desc, 0),
                                          nir_channel(&b, desc, 1));
   nir_def *bound = nir_channel(&b, desc, 2);

   nir_def *ib = nir_iand_imm(&b, nir_iadd(&b, ii, lane), 0xff);
   nir_def *rec_off = nir_ishl_imm(&b, ib, 6);
   nir_def *sum = acc;
   /* 5 loads in header-post block, 4 loads inside a nested if block. */
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_push_if(&b, nir_ine_imm(&b, lane, 0));
   nir_def *sub = sum;
   for (unsigned f = 5; f < 9; f++) {
      nir_def *v = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, rec_off, f * 4), bound,
         .align_mul = 4);
      sub = nir_iadd(&b, sub, v);
   }
   nir_pop_if(&b, NULL);
   nir_def *next_acc = nir_if_phi(&b, sub, sum);

   nir_def *ii_next = nir_iadd_imm(&b, ii, 1);
   nir_block *inner_latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(ii_phi, inner_latch, ii_next);
   nir_phi_instr_add_src(acc_phi, inner_latch, next_acc);
   b.cursor = nir_before_block(inner_hdr);
   nir_builder_instr_insert(&b, &ii_phi->instr);
   nir_builder_instr_insert(&b, &acc_phi->instr);
   nir_pop_loop(&b, inner);

   /* Escaping use of inner loop's accumulator inside outer loop. */
   nir_store_global(&b, acc, out_ptr, .align_mul = 4);

   nir_def *oi_next = nir_iadd_imm(&b, oi, 1);
   nir_block *outer_latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(oi_phi, outer_latch, oi_next);
   b.cursor = nir_before_block(outer_hdr);
   nir_builder_instr_insert(&b, &oi_phi->instr);
   nir_pop_loop(&b, outer);

   nir_validate_shader(b.shader, "before nested_loop_hoisted_vec4");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after nested_loop_hoisted_vec4");

   /* Inner loop versioned (9 struct loads + 1 limit = 10 load_global);
    * outer loop must NOT also be cloned (only 9 bounded loads remain). */
   unsigned unb = count_intrinsics(b.shader, nir_intrinsic_load_global);
   unsigned bnd = count_intrinsics(b.shader, nir_intrinsic_load_global_bounded);
   bool zpage = has_zero_page_const(b.shader);
   bool ok = changed && unb == 10 && bnd == 9 && !zpage;
   if (!ok) {
      fprintf(stderr,
              "FAIL nested_loop_hoisted_vec4_cross_block: changed=%d unb=%u "
              "bnd=%u zpage=%d\n",
              changed, unb, bnd, zpage);
   }
   ralloc_free(b.shader);
   return ok;
}

/* Verify struct fast-loop bounds checking for wrapping block indices:
 * - Unbounded non-POT strides (e.g. stride=48, ib=0x05555556) are rejected at
 *   extraction time by g16_extract_struct_load().
 * - For POT strides (e.g. stride=32, bound=64), 32-bit unsigned wrapping
 *   (ib << 5) < bound preserves exact GLSL/SPIR-V semantics: ib=0x08000000
 *   wraps to byte offset 0 < 64 and reads base[0..19], while ib=2 gives byte
 *   offset 64 >= 64 and folds onto AGX_ZERO_PAGE_ADDRESS. */
static bool
run_wrap_ib_case(const char *name, uint32_t stride, uint32_t bound_val,
                 uint32_t wrap_ib, bool expect_versioned, bool expect_in_bounds)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 8);
   nir_def *bound = nir_imm_int(&b, bound_val);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *zero = nir_imm_int(&b, 0);

   /* Load ib from memory so g16_try_version_bounded_loop cannot prove an upper
    * bound and the struct fast-loop path handles this loop. */
   nir_def *idx_buf = nir_imm_int64(&b, 0x300000000ULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(iv_phi, preheader, zero);
   nir_def *iv = &iv_phi->def;

   nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Load ib directly from memory so g16_try_version_bounded_loop skips this
    * loop and the struct fast-loop path versions it. After versioning we plug
    * in wrap_ib for raw_ib to evaluate the emitted fast-loop bounds check. */
   nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
   nir_def *rec_off = util_is_power_of_two_nonzero(stride)
                         ? nir_ishl_imm(&b, ib, ffs(stride) - 1)
                         : nir_imul_imm(&b, ib, stride);
   nir_def *sum = zero;
   for (unsigned f = 0; f < 5; f++) {
      nir_def *off = f ? nir_iadd_imm(&b, rec_off, f * 4) : rec_off;
      nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                           .align_mul = 4);
      sum = nir_iadd(&b, sum, v);
   }
   nir_store_global(&b, sum, out_ptr, .align_mul = 4);

   nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   b.cursor = nir_before_block(header);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before wrap_ib");
   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
   nir_validate_shader(b.shader, "after wrap_ib");

   if (!expect_versioned) {
      bool ok = !changed;
      if (!ok)
         fprintf(stderr, "FAIL %s: expected unbounded non-POT stride rejected\n", name);
      ralloc_free(b.shader);
      return ok;
   }

   /* Plug in wrap_ib for the runtime index load inside the versioned fast loop,
    * then fold constants/algebraic to evaluate the fast-loop check. */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *top_if = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         top_if = nir_cf_node_as_if(node);
         break;
      }
   }
   if (!top_if) {
      fprintf(stderr, "FAIL %s: missing versioned if\n", name);
      ralloc_free(b.shader);
      return false;
   }
   foreach_list_typed(nir_cf_node, cn, node, &top_if->then_list) {
      nir_foreach_block_in_cf_node(blk, cn) {
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global &&
                intr->src[0].ssa == idx_buf) {
               nir_builder rb = nir_builder_at(nir_before_instr(instr));
               nir_def_replace(&intr->def, nir_imm_int(&rb, wrap_ib));
            }
         }
      }
   }

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_validate_shader(b.shader, "after wrap_ib fold");

   bool ok = changed;
   nir_scalar cond = nir_scalar_resolved(top_if->condition.ssa, 0);
   if (!nir_scalar_is_const(cond) || !nir_scalar_as_bool(cond)) {
      fprintf(stderr, "FAIL %s: expected aligned guard to fold TRUE\n", name);
      ok = false;
   }

   /* Inside the fast (then) loop, check whether each lowered load_global reads
    * base + f*4 (in-bounds) or folds onto AGX_ZERO_PAGE_ADDRESS (OOB). */
   unsigned fast_raw = 0;
   uint32_t seen_offsets_mask = 0;
   foreach_list_typed(nir_cf_node, cn, node, &top_if->then_list) {
      nir_foreach_block_in_cf_node(blk, cn) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global)
               continue;
            fast_raw++;
            nir_scalar addr = nir_scalar_resolved(intr->src[0].ssa, 0);
            if (expect_in_bounds) {
               if (nir_scalar_is_const(addr) &&
                   nir_scalar_as_uint(addr) >= AGX_ZERO_PAGE_ADDRESS &&
                   nir_scalar_as_uint(addr) <
                      AGX_ZERO_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE) {
                  fprintf(stderr,
                          "FAIL %s: in-bounds wrapped POT load folded to zero page\n",
                          name);
                  ok = false;
               } else if (addr.def == base) {
                  seen_offsets_mask |= (1u << 0);
               } else if (nir_scalar_is_alu(addr) &&
                          nir_scalar_alu_op(addr) == nir_op_iadd) {
                  nir_scalar a0 = nir_scalar_chase_alu_src(addr, 0);
                  nir_scalar a1 = nir_scalar_chase_alu_src(addr, 1);
                  nir_scalar c = a0.def == base ? a1 : (a1.def == base ? a0 : (nir_scalar){0});
                  if (c.def && nir_scalar_is_const(c) &&
                      nir_scalar_as_uint(c) <= 16 &&
                      (nir_scalar_as_uint(c) % 4) == 0) {
                     seen_offsets_mask |= (1u << (nir_scalar_as_uint(c) / 4));
                  } else {
                     fprintf(stderr,
                             "FAIL %s: in-bounds wrapped POT load has unexpected address\n",
                             name);
                     ok = false;
                  }
               } else {
                  fprintf(stderr,
                          "FAIL %s: in-bounds wrapped POT load not based on descriptor base\n",
                          name);
                  ok = false;
               }
            } else if (!nir_scalar_is_const(addr) ||
                       nir_scalar_as_uint(addr) < AGX_ZERO_PAGE_ADDRESS ||
                       nir_scalar_as_uint(addr) >=
                          AGX_ZERO_PAGE_ADDRESS + AGX_ZERO_PAGE_SIZE) {
               fprintf(stderr,
                       "FAIL %s: OOB load did not fold to zero page "
                       "(is_const=%d val=0x%llx)\n",
                       name, nir_scalar_is_const(addr),
                       nir_scalar_is_const(addr)
                          ? (unsigned long long)nir_scalar_as_uint(addr)
                          : 0ULL);
               ok = false;
            }
         }
      }
   }
   if (fast_raw != 5 || (expect_in_bounds && seen_offsets_mask != 0x1fu)) {
      fprintf(stderr,
              "FAIL %s: expected 5 fast raw loads (offsets=0x1f), got %u (0x%x)\n",
              name, fast_raw, seen_offsets_mask);
      ok = false;
   }

   ralloc_free(b.shader);
   return ok;
}

/* Verify that clearing the ranges hash table after nir_index_ssa_defs()
 * prevents a stale small upper bound from an earlier loop from leaking onto an
 * unrelated SSA def with the same index in a second loop. */
static bool
run_two_loops_ranges_reset_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "two_loops_ranges_reset");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *ds = nir_load_descriptor_set_agx(&b, .desc_set = 0);
   nir_def *base = nir_load_global_constant_offset(
      &b, 1, 64, ds, nir_imm_int(&b, 0), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 8);
   nir_def *bound = nir_load_global_constant_offset(
      &b, 1, 32, ds, nir_imm_int(&b, 8), .access = ACCESS_CAN_SPECULATE,
      .align_mul = 4);
   nir_def *idx_buf = nir_imm_int64(&b, 0x300000000ULL);
   nir_def *out_ptr = nir_imm_int64(&b, 0x200000000ULL);
   nir_def *zero = nir_imm_int(&b, 0);

   /* Loop 1: struct-versioned loop with a bounded local term (ib*32 + (x&3)*4). */
   {
      nir_loop *loop = nir_push_loop(&b);
      nir_block *preheader = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(iv_phi, preheader, zero);
      nir_def *iv = &iv_phi->def;

      nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *small_local = nir_ishl_imm(&b, nir_iand_imm(&b, ib, 3), 2);
      nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, 32));
      nir_def *sum = zero;
      for (unsigned f = 0; f < 5; f++) {
         nir_def *off =
            nir_iadd(&b, rec_off,
                     f == 0 ? small_local : nir_imm_int(&b, f * 4));
         nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                              .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
      }
      nir_store_global(&b, sum, out_ptr, .align_mul = 4);

      nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      b.cursor = nir_before_block(header);
      nir_builder_instr_insert(&b, &iv_phi->instr);
      nir_pop_loop(&b, loop);
   }

   /* Loop 2: loads with an UNBOUNDED local term (raw load_global) added to
    * amul(ib, 32). None of these loads may be classified as fitting inside
    * stride=32 even after loop 1 cloning renumbers SSA defs. */
   {
      nir_loop *loop = nir_push_loop(&b);
      nir_block *preheader = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);
      nir_phi_instr *iv_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(iv_phi, preheader, zero);
      nir_def *iv = &iv_phi->def;

      nir_push_if(&b, nir_uge(&b, iv, nir_imm_int(&b, 4)));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ib = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *unbounded_local = nir_load_global(&b, 1, 32, idx_buf, .align_mul = 4);
      nir_def *rec_off = nir_amul(&b, ib, nir_imm_int(&b, 32));
      nir_def *sum = zero;
      for (unsigned f = 0; f < 5; f++) {
         nir_def *off = nir_iadd(&b, rec_off, unbounded_local);
         nir_def *v = nir_load_global_bounded(&b, 1, 32, base, off, bound,
                                              .align_mul = 4);
         sum = nir_iadd(&b, sum, v);
      }
      nir_store_global(&b, sum, out_ptr, .align_mul = 4);

      nir_def *iv_next = nir_iadd_imm(&b, iv, 1);
      nir_phi_instr_add_src(iv_phi, nir_cursor_current_block(b.cursor), iv_next);
      b.cursor = nir_before_block(header);
      nir_builder_instr_insert(&b, &iv_phi->instr);
      nir_pop_loop(&b, loop);
   }

   nir_validate_shader(b.shader, "before two_loops");
   bool changed = hk_nir_g16_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
   nir_validate_shader(b.shader, "after two_loops");

   unsigned top_ifs = 0, top_loops = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         top_ifs++;
      else if (node->type == nir_cf_node_loop)
         top_loops++;
   }

   bool ok = changed && top_ifs == 1 && top_loops == 1;
   if (!ok) {
      fprintf(stderr,
              "FAIL two_loops_ranges_reset: changed=%d top_ifs=%u top_loops=%u "
              "(want 1, 1, 1)\n",
              changed, top_ifs, top_loops);
   }
   ralloc_free(b.shader);
   return ok;
}

int
main(void)
{
   bool ok = true;
   ok &= run_case("uniform_descriptor_versions_loop", DESC_UNIFORM_CONST, true);
   ok &= run_case("nonuniform_lane_descriptor_intact", DESC_NONUNIFORM_LANE,
                  false);
   ok &= run_case("nonuniform_subgroup_descriptor_intact",
                  DESC_NONUNIFORM_SUBGROUP, false);
   ok &= run_soft_fault_bounded_read_invocation();
   ok &= run_soft_fault_escaping_nested_and_distributed();
   ok &= run_soft_fault_ufind_msb_uses_vbase(false, true);
   ok &= run_soft_fault_ufind_msb_uses_vbase(true, false);
   ok &= run_non_pot_stride_case(false, false);
   ok &= run_non_pot_stride_case(true, true);
   ok &= run_soft_fault_min_saved_checks();
   ok &= run_u2u32_narrowing_ushr64_unbounded();
   ok &= run_chained_load_supplies_index();
   ok &= run_nested_loop_hoisted_vec4_and_cross_block();
   ok &= run_wrap_ib_case("nonpow2_stride48_wrap_ib_rejected", 48, 48,
                          0x05555556u, false, false);
   ok &= run_wrap_ib_case("pow2_stride32_wrap_ib_in_bounds", 32, 64,
                          0x08000000u, true, true);
   ok &= run_wrap_ib_case("pow2_stride32_oob_ib_zero_page", 32, 64,
                          2u, true, false);
   ok &= run_two_loops_ranges_reset_case();
   if (!ok)
      return 1;
   printf("hk_aligned_robust_loop_test: PASS (17/17 cases)\n");
   return 0;
}
