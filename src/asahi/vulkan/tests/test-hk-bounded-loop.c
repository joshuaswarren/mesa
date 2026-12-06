/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_shader.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>

static nir_phi_instr *
create_scalar_phi(nir_shader *shader)
{
   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   return phi;
}

/* Build a compute loop modeling q4_K's bounded loads:
 *   - 4 adjacent 4-byte loads at block_base + {0, 4, 8, 12} (uadd_sat)
 *   - 1 load at (block_base + 16) + (((((idx & 0x3f) << 1) & 0xffffffe0) +
 *                                      ((((idx & 0x3f) << 1) & 0xf) << 1)) >> 2 << 2)
 * When const_k_bound == true, K and bound are compile-time constants so
 * nir_opt_constant_folding collapses the emitted guard to a constant boolean.
 */
static bool
run_case(const char *name, bool const_k_bound, uint32_t k_val, uint32_t bound_val,
         bool wrap_base, bool expect_versioned, bool expect_const_cond,
         bool expect_cond_val)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *k_lim = const_k_bound
                       ? nir_imm_int(&b, k_val)
                       : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *bound = const_k_bound
                       ? nir_imm_int(&b, bound_val)
                       : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *idx = nir_iadd(&b, &k_phi->def, nir_iand_imm(&b, lid, 0x1f));
   nir_def *blk = nir_ushr_imm(&b, idx, 6);
   nir_def *blk_off = wrap_base ? nir_imul_imm(&b, &k_phi->def, 0x10000000u)
                                : nir_imul_imm(&b, blk, 144u);

   /* 4 header word loads sharing blk_off (exercises (base, max_const_off) dedup). */
   nir_def *v0 = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, blk_off, bound,
                                                  .align_mul = 16, .align_offset = 0);
   nir_def *v1 = nir_load_global_constant_bounded(&b, 1, 32, base_ptr,
                                                  nir_uadd_sat(&b, blk_off, nir_imm_int(&b, 4)),
                                                  bound, .align_mul = 16, .align_offset = 4);
   nir_def *v2 = nir_load_global_constant_bounded(&b, 1, 32, base_ptr,
                                                  nir_uadd_sat(&b, blk_off, nir_imm_int(&b, 8)),
                                                  bound, .align_mul = 16, .align_offset = 8);
   nir_def *v3 = nir_load_global_constant_bounded(&b, 1, 32, base_ptr,
                                                  nir_uadd_sat(&b, blk_off, nir_imm_int(&b, 12)),
                                                  bound, .align_mul = 16, .align_offset = 12);

   /* q4_K high-bit alignment mask pattern: ((idx & 0x3f) << 1) & 0xffffffe0. */
   nir_def *s597 = nir_iand_imm(&b, idx, 0x3fu);
   nir_def *s598 = nir_ishl_imm(&b, s597, 1);
   nir_def *s605 = nir_iand_imm(&b, s598, 0xfu);
   nir_def *s606 = nir_ishl_imm(&b, s605, 1);
   nir_def *s608 = nir_iand_imm(&b, s598, 0xffffffe0u);
   nir_def *s609 = nir_iadd(&b, s608, s606);
   nir_def *s671 = nir_ishl_imm(&b, nir_ushr_imm(&b, s609, 2), 2);
   nir_def *qs_off = nir_iadd(&b, nir_iadd_imm(&b, blk_off, 16u), s671);
   nir_def *v4 = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, qs_off, bound,
                                                  .align_mul = 4, .align_offset = 0);

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, nir_iadd(&b, v2, v3), v4));
   nir_store_global(&b, sum, base_ptr, .align_mul = 4);

   nir_def *next = nir_iadd_imm(&b, &k_phi->def, 32u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before bounded loop versioning");
   bool versioned = hk_nir_g16_version_aligned_robust_loops(
      b.shader,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT);
   nir_validate_shader(b.shader, "after bounded loop versioning");

   if (versioned != expect_versioned) {
      fprintf(stderr, "FAIL %s: versioned=%d != expected %d\n", name, versioned,
              expect_versioned);
      ralloc_free(b.shader);
      return false;
   }

   if (!versioned) {
      ralloc_free(b.shader);
      return true;
   }

   /* Inspect the top-level guard if before constant folding removes the dead branch. */
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after fold+dce");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *guard = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         guard = nir_cf_node_as_if(n);
         break;
      }
   }
   if (!guard) {
      fprintf(stderr, "FAIL %s: missing versioned guard if\n", name);
      ralloc_free(b.shader);
      return false;
   }

   nir_scalar c = nir_scalar_resolved(guard->condition.ssa, 0);
   if (expect_const_cond) {
      if (!nir_scalar_is_const(c) || nir_scalar_as_bool(c) != expect_cond_val) {
         fprintf(stderr, "FAIL %s: expected const cond=%d, got is_const=%d val=%d\n",
                 name, expect_cond_val, nir_scalar_is_const(c),
                 nir_scalar_is_const(c) ? nir_scalar_as_bool(c) : -1);
         ralloc_free(b.shader);
         return false;
      }
   } else {
      if (nir_scalar_is_const(c) && !nir_scalar_as_bool(c)) {
         fprintf(stderr, "FAIL %s: guard collapsed to constant FALSE!\n", name);
         ralloc_free(b.shader);
         return false;
      }
      /* Verify 0 umax ops in b0 (dedup) and 0 poisoned 0xfffffffc constants. */
      nir_block *b0 = nir_start_block(impl);
      unsigned umax_cnt = 0;
      nir_foreach_instr(instr, b0) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_umax)
            umax_cnt++;
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size == 64 &&
                (lc->value[0].u64 == 0xfffffffcULL ||
                 lc->value[0].u64 == 0xfffffffeULL)) {
               fprintf(stderr, "FAIL %s: poisoned 64-bit constant 0x%llx in b0!\n",
                       name, (unsigned long long)lc->value[0].u64);
               ralloc_free(b.shader);
               return false;
            }
         }
      }
      if (umax_cnt != 0) {
         fprintf(stderr, "FAIL %s: expected 0 umax in b0 after dedup, got %u\n",
                 name, umax_cnt);
         ralloc_free(b.shader);
         return false;
      }
      /* Fast branch must have 0 bounded loads and 5 raw global loads. */
      unsigned fast_bnd = 0, fast_raw = 0;
      foreach_list_typed(nir_cf_node, cn, node, &guard->then_list) {
         nir_foreach_block_in_cf_node(blk_node, cn) {
            nir_foreach_instr(instr, blk_node) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_op iop = nir_instr_as_intrinsic(instr)->intrinsic;
               if (iop == nir_intrinsic_load_global_constant_bounded ||
                   iop == nir_intrinsic_load_global_bounded)
                  fast_bnd++;
               else if (iop == nir_intrinsic_load_global_constant ||
                        iop == nir_intrinsic_load_global)
                  fast_raw++;
            }
         }
      }
      if (fast_bnd != 0 || fast_raw != 5) {
         fprintf(stderr, "FAIL %s: fast loop bounded=%u raw=%u (want 0, 5)\n",
                 name, fast_bnd, fast_raw);
         ralloc_free(b.shader);
         return false;
      }
   }

   ralloc_free(b.shader);
   return true;
}

/* Verify soft_fault=true versions large (> 450 instrs) bounded compute loops
 * while leaving small loops unversioned by g16_try_version_bounded_loop(). */
static bool
run_soft_fault_threshold_case(const char *name, unsigned extra_alu,
                              bool expect_versioned)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "%s", name);
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *k_lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *bound = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *idx = nir_iadd(&b, &k_phi->def, nir_iand_imm(&b, lid, 0x1f));
   nir_def *blk = nir_ushr_imm(&b, idx, 6);
   nir_def *blk_off = nir_imul_imm(&b, blk, 144u);
   nir_def *acc = zero;
   for (unsigned f = 0; f < 4; f++) {
      nir_def *off = nir_uadd_sat(&b, blk_off, nir_imm_int(&b, f * 4u));
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off, bound,
                                                    .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   for (unsigned i = 0; i < extra_alu; i++)
      acc = nir_ixor(&b, acc, nir_imm_int(&b, i + 1u));
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);

   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 32u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before soft_fault_threshold");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, true);
   nir_validate_shader(b.shader, "after soft_fault_threshold");
   if (changed != expect_versioned) {
      fprintf(stderr, "FAIL %s: changed=%d expected=%d\n",
              name, changed, expect_versioned);
      ralloc_free(b.shader);
      return false;
   }
   if (expect_versioned) {
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_if *guard = NULL;
      foreach_list_typed(nir_cf_node, cn, node, &impl->body) {
         if (cn->type == nir_cf_node_if) {
            guard = nir_cf_node_as_if(cn);
            break;
         }
      }
      if (!guard) {
         fprintf(stderr, "FAIL %s: expected guard if\n", name);
         ralloc_free(b.shader);
         return false;
      }
      unsigned fast_bnd = 0, fast_raw = 0;
      foreach_list_typed(nir_cf_node, cn, node, &guard->then_list) {
         nir_foreach_block_in_cf_node(blk_node, cn) {
            nir_foreach_instr(instr, blk_node) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_op iop = nir_instr_as_intrinsic(instr)->intrinsic;
               if (iop == nir_intrinsic_load_global_constant_bounded ||
                   iop == nir_intrinsic_load_global_bounded)
                  fast_bnd++;
               else if (iop == nir_intrinsic_load_global_constant ||
                        iop == nir_intrinsic_load_global)
                  fast_raw++;
            }
         }
      }
      if (fast_bnd != 0 || fast_raw != 4) {
         fprintf(stderr, "FAIL %s: fast loop bounded=%u raw=%u (want 0, 4)\n",
                 name, fast_bnd, fast_raw);
         ralloc_free(b.shader);
         return false;
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* Soundness bug 1: in a top-tested loop, a bounded load placed in header
 * BEFORE `if (k >= limit) break;` executes on the exiting iteration with
 * k == limit > ub64 and MUST remain bounded in the fast loop. */
static bool
run_top_tested_header_load_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "top_tested_header_load");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *k_lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *bound = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_def *hdr_v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr,
                                                     nir_imul_imm(&b, &k_phi->def, 4u),
                                                     bound, .align_mul = 4);
   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *acc = hdr_v;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_imul_imm(&b, &k_phi->def, 4u), i * 4u);
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off, bound,
                                                    .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 4u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before top_tested_header_load");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after top_tested_header_load");
   if (!changed) {
      fprintf(stderr, "FAIL top_tested_header_load: expected versioned\n");
      ralloc_free(b.shader);
      return false;
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *guard = NULL;
   foreach_list_typed(nir_cf_node, cn, node, &impl->body) {
      if (cn->type == nir_cf_node_if) {
         guard = nir_cf_node_as_if(cn);
         break;
      }
   }
   unsigned fast_bnd = 0, fast_raw = 0;
   foreach_list_typed(nir_cf_node, cn, node, &guard->then_list) {
      nir_foreach_block_in_cf_node(blk_node, cn) {
         nir_foreach_instr(instr, blk_node) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op iop = nir_instr_as_intrinsic(instr)->intrinsic;
            if (iop == nir_intrinsic_load_global_constant_bounded ||
                iop == nir_intrinsic_load_global_bounded)
               fast_bnd++;
            else if (iop == nir_intrinsic_load_global_constant ||
                     iop == nir_intrinsic_load_global)
               fast_raw++;
         }
      }
   }
   ralloc_free(b.shader);
   if (fast_bnd != 1 || fast_raw != 4) {
      fprintf(stderr, "FAIL top_tested_header_load: fast bnd=%u raw=%u (want 1, 4)\n",
              fast_bnd, fast_raw);
      return false;
   }
   return true;
}

/* Soundness bug 2: loop whose sole backedge comes from an explicit `continue`
 * inside an `if`, bypassing a trailing `if (k >= limit) break;` before
 * nir_loop_last_block(loop). The loop is unbounded and MUST NOT be versioned. */
static bool
run_non_latch_last_block_rejected_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "non_latch_last_block");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *k_lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *bound = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *flag = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_def *acc = zero;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_imul_imm(&b, &k_phi->def, 4u), i * 4u);
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off, bound,
                                                    .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 4u);

   /* Conditional break inside else branch can be bypassed when flag != 0,
    * making the loop unbounded: MUST NOT be versioned. */
   nir_if *skip = nir_push_if(&b, nir_ine_imm(&b, flag, 0));
   nir_push_else(&b, skip);
   nir_push_if(&b, nir_uge(&b, k_next, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, skip);

   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before non_latch_last_block");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after non_latch_last_block");
   ralloc_free(b.shader);
   if (changed) {
      fprintf(stderr, "FAIL non_latch_last_block: unbounded continue loop was versioned!\n");
      return false;
   }
   return true;
}

/* Soundness bug 3: chaining iadd of a >32-bit imul/iadd result `a` with a
 * u32-bounded constant `c` must still emit a u32 no-wrap check on `a` so
 * 64-bit wrap cannot bypass `max_end64 <= bound`. */
static bool
run_iadd_u64_wrap_guard_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "iadd_u64_wrap_guard");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *k_lim = nir_imm_int(&b, 0x80000001u);
   nir_def *bound = nir_imm_int(&b, 0x1000u);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *big = nir_imul_imm(&b, &k_phi->def, 0xffffffffu);
   nir_def *twice = nir_iadd(&b, big, big);
   nir_def *acc = zero;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_iadd_imm(&b, twice, 0xfffffff0u), i * 4u);
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off, bound,
                                                    .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before iadd_u64_wrap_guard");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after iadd_u64_wrap_guard");
   if (changed) {
      nir_opt_constant_folding(b.shader);
      nir_opt_dce(b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_if *guard = NULL;
      foreach_list_typed(nir_cf_node, cn, node, &impl->body) {
         if (cn->type == nir_cf_node_if) {
            guard = nir_cf_node_as_if(cn);
            break;
         }
      }
      nir_scalar c = nir_scalar_resolved(guard->condition.ssa, 0);
      if (!nir_scalar_is_const(c) || nir_scalar_as_bool(c)) {
         fprintf(stderr, "FAIL iadd_u64_wrap_guard: wrapping 64-bit iadd passed guard!\n");
         ralloc_free(b.shader);
         return false;
      }
   }
   ralloc_free(b.shader);
   return true;
}

/* Soundness bug 4: workgroup-uniform imul(u, 4) wraps in 32 bits (e.g.
 * u = 0x40000001u -> off = 4u <= bound = 0x1000u). Because g16_build_ub64()
 * evaluates workgroup-uniform offsets as u2u64(off) without proving u * 4 does
 * not wrap u32, g16_emit_unbounded_addr() must NOT widen imul(u, 4) into
 * base + (u2u64(u) << 2) (which would read 4 GiB OOB at base + 0x100000004). */
static bool
run_uniform_wrapping_imul_case(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "uniform_wrapping_imul");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.workgroup_size_variable = false;

   nir_def *base_ptr = nir_imm_int64(&b, 0x100000000ULL);
   nir_def *u = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 0, .range = 4);
   nir_def *u_off = nir_imul_imm(&b, u, 4u);
   nir_def *bound = nir_imm_int(&b, 0x1000u);
   nir_def *k_lim = nir_imm_int(&b, 16u);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *acc = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, u_off,
                                                   bound, .align_mul = 4);
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_imul_imm(&b, &k_phi->def, 16u), i * 4u);
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off,
                                                    bound, .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before uniform_wrapping_imul");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after uniform_wrapping_imul");
   if (!changed) {
      fprintf(stderr, "FAIL uniform_wrapping_imul: expected loop versioning\n");
      ralloc_free(b.shader);
      return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_if *guard = NULL;
   foreach_list_typed(nir_cf_node, cn, node, &impl->body) {
      if (cn->type == nir_cf_node_if) {
         guard = nir_cf_node_as_if(cn);
         break;
      }
   }
   bool found_u_load = false;
   bool widened_u = false;
   foreach_list_typed(nir_cf_node, cn, node, &guard->then_list) {
      nir_foreach_block_in_cf_node(blk, cn) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            nir_scalar addr = nir_scalar_resolved(intr->src[0].ssa, 0);
            if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_iadd)
               continue;
            nir_scalar rhs = nir_scalar_chase_alu_src(addr, 1);
            if (nir_scalar_is_alu(rhs) && nir_scalar_alu_op(rhs) == nir_op_ishl) {
               nir_scalar inner = nir_scalar_chase_alu_src(rhs, 0);
               if (nir_scalar_is_alu(inner) && nir_scalar_alu_op(inner) == nir_op_u2u64 &&
                   nir_scalar_chase_alu_src(inner, 0).def == u)
                  widened_u = true;
            } else if (nir_scalar_is_alu(rhs) && nir_scalar_alu_op(rhs) == nir_op_u2u64 &&
                       nir_scalar_chase_alu_src(rhs, 0).def == u_off) {
               found_u_load = true;
            }
         }
      }
   }
   ralloc_free(b.shader);
   if (widened_u || !found_u_load) {
      fprintf(stderr, "FAIL uniform_wrapping_imul: widened_u=%d found_u_load=%d\n",
              widened_u, found_u_load);
      return false;
   }
   return true;
}

/* Regression: a failed u32 wrap check while analyzing one load must never
 * leave a poisoned entry in ctx->ub_cache that a later load reuses after
 * ctx.failed is reset. */
static bool
run_ub_cache_poisoning_case(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "ub_cache_poisoning");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bound = nir_imm_int(&b, 0x1000u);
   nir_def *u = nir_imm_int(&b, 0x80000000u);
   nir_def *k_lim = nir_imm_int(&b, 8u);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_def *big1 = nir_iadd_imm(&b, lid, 0xffffffc1u);
   nir_def *big2 = nir_iadd_imm(&b, nir_ushr_imm(&b, lid, 1), 0xffffffe1u);
   nir_def *big3 = nir_iadd(&b, big1, big2);
   nir_def *wrapped = nir_imul(&b, u, big3);

   nir_block *preheader = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *acc = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, wrapped,
                                                   bound, .align_mul = 4);
   for (unsigned i = 1; i <= 4; i++) {
      nir_def *off = nir_uadd_sat(&b, wrapped, nir_imm_int(&b, i * 4u));
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off,
                                                    bound, .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before ub_cache_poisoning");
   bool changed = hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after ub_cache_poisoning");
   ralloc_free(b.shader);
   if (changed) {
      fprintf(stderr, "FAIL ub_cache_poisoning: poisoned ub_cache versioned wrapping loads\n");
      return false;
   }
   return true;
}

/* Regression: a vector workgroup-uniform loop limit (e.g. gl_WorkGroupID.x)
 * must not create a vec3 guard condition that fails NIR validation. */
static bool
run_vector_limit_case(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "vector_limit");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *base_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *bound = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *wgid = nir_load_workgroup_id(&b);
   nir_def *k_lim = nir_channel(&b, wgid, 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *preheader = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, preheader, zero);
   b.cursor = nir_after_phis(header);

   nir_push_if(&b, nir_uge(&b, &k_phi->def, k_lim));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *acc = zero;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_imul_imm(&b, &k_phi->def, 16u), i * 4u);
      nir_def *v = nir_load_global_constant_bounded(&b, 1, 32, base_ptr, off,
                                                    bound, .align_mul = 4);
      acc = nir_iadd(&b, acc, v);
   }
   nir_store_global(&b, acc, base_ptr, .align_mul = 4);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1u);
   nir_phi_instr_add_src(k_phi, nir_cursor_current_block(b.cursor), k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before vector_limit");
   (void)hk_nir_version_aligned_robust_loops(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false);
   nir_validate_shader(b.shader, "after vector_limit");
   ralloc_free(b.shader);
   return true;
}

int
main(void)
{
   bool ok = true;
   /* 1. Dynamic K & bound: high-bit iand(0xffffffe0) preserves tight ub64,
    *    guard is not constant false, 0 umax in b0, 5/5 raw loads in fast loop. */
   ok &= run_case("high_mask_iand_dynamic", false, 0, 0, false, true, false, false);
   /* 2. Exact bound for K=2048: max block = (2016 + 31) >> 6 = 31 ->
    *    end = 31 * 144 + 144 = 4608 bytes -> guard MUST fold to TRUE! */
   ok &= run_case("high_mask_iand_exact_true", true, 2048, 4608, false, true, true, true);
   /* 3. Buffer 1 byte too short (4607 < 4608) -> guard MUST fold to FALSE! */
   ok &= run_case("high_mask_iand_short_false", true, 2048, 4607, false, true, true, false);
   /* 4. 32-bit wrapping offset (k * 0x10000000 overflows u32) -> must NOT enter fast path! */
   ok &= run_case("wrapping_offset_rejected", true, 2048, 0xffffffffu, true, true, true, false);
   /* 5. soft_fault=true: small loop skipped; large (451..4000 instrs) versioned. */
   ok &= run_soft_fault_threshold_case("soft_fault_small_skipped", 0, false);
   ok &= run_soft_fault_threshold_case("soft_fault_large_versioned", 460, true);
   ok &= run_soft_fault_threshold_case("soft_fault_very_large_versioned", 1300, true);
   /* 6. Soundness regressions: header load in top-tested loop, bypassed
    *    last-block break with continue latch, 64-bit iadd wrap guard,
    *    workgroup-uniform wrapping imul, ub_cache poisoning, and vector limit. */
   ok &= run_top_tested_header_load_case();
   ok &= run_non_latch_last_block_rejected_case();
   ok &= run_iadd_u64_wrap_guard_case();
   ok &= run_uniform_wrapping_imul_case();
   ok &= run_ub_cache_poisoning_case();
   ok &= run_vector_limit_case();
   if (!ok)
      return 1;
   printf("PASS: hk_bounded_loop (13/13 cases)\n");
   return 0;
}
