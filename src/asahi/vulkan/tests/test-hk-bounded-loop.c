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
   if (!ok)
      return 1;
   printf("PASS: hk_bounded_loop (4/4 cases)\n");
   return 0;
}
