/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static void
check_modifier(bool g17p, bool widen)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "uniform modifiers");
   nir_def *value = agx_test_load_preamble(&b, 1, widen ? 16 : 32, 4);
   value = widen ? nir_f2f32(&b, value) : nir_fabs(&b, value);
   nir_def *x = nir_channel(&b, nir_load_frag_coord(&b), 0);
   nir_def *result = nir_fmul(&b, x, value);
   agx_test_store_output(&b, nir_vec4(&b, result, result, result, result),
                         nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);
   unsigned sizes[3] = {16, 0, 0};
   bool progress = agx_nir_opt_preamble(b.shader, sizes, g17p, false, NULL);
   const bool hoisted = g17p && !widen;
   if (hoisted) {
      EXPECT_TRUE(progress);
   }
   unsigned modifiers = 0, exported = 0;
   nir_function_impl *main = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(instr)->op;
            modifiers += op == (widen ? nir_op_f2f32 : nir_op_fabs);
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            exported += intr->intrinsic == nir_intrinsic_load_preamble &&
                        nir_intrinsic_base(intr) >= 16;
         }
      }
   }
   EXPECT_EQ(modifiers, hoisted ? 0u : 1u);
   EXPECT_EQ(exported, hoisted ? 1u : 0u);
   if (hoisted) {
      EXPECT_EQ(sizes[0], 18u);
   }
   ralloc_free(b.shader);
}

TEST(PreambleModifiers, HoistsUniformAbsoluteValueOnAGX3B)
{
   check_modifier(true, false);
   check_modifier(false, false);
}

TEST(PreambleModifiers, PreservesFreeUniformHalfWidening)
{
   check_modifier(true, true);
   check_modifier(false, true);
}

TEST(PreambleModifiers, CancelsDoubleFnegAcrossPreamble)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cancel preamble fneg");

   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   b.impl->preamble = pre_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *raw = agx_test_load_preamble(&pb, 1, 32, 4);
   nir_def *neg = nir_fneg(&pb, raw);
   agx_test_store_preamble(&pb, neg, 12);

   b.cursor = nir_before_impl(b.impl);
   nir_def *u = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *uneg = nir_fneg(&b, u);
   nir_def *uabs = nir_fabs(&b, u);
   nir_def *sum = nir_fadd(&b, uneg, uabs);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   EXPECT_TRUE(agx_nir_cancel_preamble_fneg(b.shader, 8));
   nir_validate_shader(b.shader, "after agx_nir_cancel_preamble_fneg");

   unsigned main_fnegs = 0, main_fabs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(instr)->op;
            main_fnegs += op == nir_op_fneg;
            main_fabs += op == nir_op_fabs;
         }
      }
   }
   EXPECT_EQ(main_fnegs, 0u);
   EXPECT_EQ(main_fabs, 1u);

   /* Preamble store now writes raw directly instead of fneg(raw). */
   nir_intrinsic_instr *st = NULL;
   nir_foreach_instr(instr, nir_start_block(pre_impl)) {
      if (instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_store_preamble)
         st = nir_instr_as_intrinsic(instr);
   }
   ASSERT_NE(st, nullptr);
   EXPECT_EQ(st->src[0].ssa, raw);

   ralloc_free(b.shader);
}

TEST(PreambleModifiers, CancelPreambleFnegRejectsDirectUse)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "keep preamble fneg");

   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   b.impl->preamble = pre_fn;

   nir_builder pb = nir_builder_at(nir_before_impl(pre_impl));
   nir_def *raw = agx_test_load_preamble(&pb, 1, 32, 4);
   agx_test_store_preamble(&pb, nir_fneg(&pb, raw), 12);

   b.cursor = nir_before_impl(b.impl);
   nir_def *u = agx_test_load_preamble(&b, 1, 32, 12);
   nir_def *sum = nir_fadd(&b, nir_fneg(&b, u), u);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   EXPECT_FALSE(agx_nir_cancel_preamble_fneg(b.shader, 8));
   ralloc_free(b.shader);
}

TEST(PreambleModifiers, ReassociatesLoopInvariantEquality)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "reassociate loop eq");

   nir_def *inv = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *init = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);
   nir_phi_instr_add_src(j_phi, pre, init);

   nir_def *j = &j_phi->def;
   /* Top-tested loop: body sits after `if (j >= 4096) break`, so the body
    * block does not dominate the loop successor. Reassociation must hoist
    * `inv - 32` directly into the preheader without relying on nir_opt_licm. */
   nir_push_if(&b, nir_uge_imm(&b, j, 4096));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *j32 = nir_iadd_imm(&b, j, 32);
   nir_def *ne = nir_ine(&b, j32, inv);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, nir_b2i32(&b, ne), nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   nir_def *j_next = nir_iadd_imm(&b, j, 128);
   nir_phi_instr_add_src(j_phi, nir_loop_last_block(loop), j_next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                    &j_phi->instr);
   nir_pop_loop(&b, loop);

   EXPECT_TRUE(agx_nir_reassociate_loop_invariant_eq(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_reassociate_loop_invariant_eq");

   /* Only the loop increment iadd(+128) remains inside the loop; inv - 32 is
    * hoisted directly into the preheader. */
   unsigned pre_iadds = 0, loop_iadds = 0;
   nir_foreach_instr(instr, pre) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_iadd)
         pre_iadds++;
   }
   nir_foreach_block_in_cf_node(blk, &loop->cf_node) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_iadd)
            loop_iadds++;
      }
   }
   EXPECT_EQ(pre_iadds, 1u);
   EXPECT_EQ(loop_iadds, 1u);

   ralloc_free(b.shader);
}

static void
add_empty_preamble(nir_shader *shader)
{
   nir_function *pre = nir_function_create(shader, "preamble");
   pre->is_preamble = true;
   nir_function_impl_create(pre);
}

TEST(PreambleModifiers, ReassociatesLoopInvariantEqualityPreservesPreambleMetadata)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "reassociate loop eq preamble");
   add_empty_preamble(b.shader);

   nir_def *inv = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *init = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);
   nir_phi_instr_add_src(j_phi, pre, init);

   nir_def *j = &j_phi->def;
   nir_push_if(&b, nir_uge_imm(&b, j, 4096));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *j32 = nir_iadd_imm(&b, j, 32);
   nir_def *ne = nir_ine(&b, j32, inv);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, nir_b2i32(&b, ne), nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   nir_def *j_next = nir_iadd_imm(&b, j, 128);
   nir_phi_instr_add_src(j_phi, nir_loop_last_block(loop), j_next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                    &j_phi->instr);
   nir_pop_loop(&b, loop);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_reassociate_loop_invariant_eq);
   EXPECT_TRUE(progress);

   ralloc_free(b.shader);
}

TEST(PreambleModifiers, CoalesceSampleMaskPreservesPreambleMetadata)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "coalesce sample mask preamble");
   add_empty_preamble(b.shader);

   nir_def *cov = nir_load_sample_mask_in(&b);
   cov = nir_u2u16(&b, cov);
   nir_def *live = nir_imm_intN_t(&b, 0xf, 16);
   nir_intrinsic_instr *m0 =
      nir_sample_mask_agx(&b, nir_iand_imm(&b, cov, 0x3), live);
   nir_intrinsic_set_flags(m0, AGX_SAMPLE_MASK_SUBSET_FULL_OR_KILL);
   nir_intrinsic_instr *m1 =
      nir_sample_mask_agx(&b, nir_iand_imm(&b, cov, 0xc), live);
   nir_intrinsic_set_flags(m1, AGX_SAMPLE_MASK_SUBSET_FULL_OR_KILL);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_coalesce_sample_mask_updates, 4);
   EXPECT_TRUE(progress);

   ralloc_free(b.shader);
}

TEST(PreambleModifiers, NarrowU8FaddTreePreservesEmptyPreambleMetadata)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "narrow u8 fadd empty preamble");
   add_empty_preamble(b.shader);

   nir_def *addr = nir_imm_int64(&b, 0x1000);
   nir_def *a = nir_u2f32(&b, nir_load_global(&b, 1, 8, addr));
   nir_def *c = nir_u2f32(&b, nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 1)));
   nir_def *sum = nir_fadd(&b, a, c);
   nir_intrinsic_instr *gst = nir_store_global(&b, sum, addr);
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_opt_narrow_u8_fadd_tree);
   EXPECT_TRUE(progress);

   ralloc_free(b.shader);
}

/* When a loop's predecessor block ends in a jump, the loop is unreachable and
 * values defined inside a sibling branch outside the loop do not dominate the
 * predecessor block. Hoisting `inv - C` before the jump would violate SSA
 * dominance and execute dead-loop arithmetic on live paths. */
TEST(PreambleModifiers, ReassociateLoopEqJumpPreheaderDoesNotViolateDominance)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "reassociate loop eq jump preheader");

   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   nir_def *inv = nir_iadd_imm(&b, wgid, 7);
   nir_pop_if(&b, NULL);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_jump(&b, nir_jump_return);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);

   nir_def *j = &j_phi->def;
   nir_push_if(&b, nir_uge_imm(&b, j, 4096));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *j32 = nir_iadd_imm(&b, j, 32);
   nir_def *ne = nir_ine(&b, j32, inv);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, nir_b2i32(&b, ne), nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   nir_def *j_next = nir_iadd_imm(&b, j, 128);
   nir_phi_instr_add_src(j_phi, nir_loop_last_block(loop), j_next);
   nir_instr_insert(nir_before_block(hdr), &j_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "reassociate jump preheader setup");

   EXPECT_FALSE(agx_nir_reassociate_loop_invariant_eq(b.shader));
   nir_validate_shader(b.shader, "reassociate jump preheader post");

   unsigned pre_iadds = 0;
   nir_foreach_instr(instr, pre) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_iadd)
         pre_iadds++;
   }
   EXPECT_EQ(pre_iadds, 0u);
   ralloc_free(b.shader);
}

/* A loop whose preheader is unreachable (after an if/else whose both arms
 * return) must be skipped by agx_nir_reassociate_loop_invariant_eq. */
TEST(PreambleModifiers, ReassociateLoopEqUnreachablePreheaderRefused)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "reassociate loop eq unreachable preheader");

   nir_def *inv = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *init = nir_channel(&b, nir_load_local_invocation_id(&b), 0);

   nir_push_if(&b, nir_ieq_imm(&b, init, 0));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);
   nir_phi_instr_add_src(j_phi, pre, init);

   nir_def *j = &j_phi->def;
   nir_push_if(&b, nir_uge_imm(&b, j, 4096));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *j32 = nir_iadd_imm(&b, j, 32);
   nir_def *ne = nir_ine(&b, j32, inv);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, nir_b2i32(&b, ne), nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   nir_def *j_next = nir_iadd_imm(&b, j, 128);
   nir_phi_instr_add_src(j_phi, nir_loop_last_block(loop), j_next);
   nir_instr_insert(nir_before_block(hdr), &j_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "reassociate unreachable preheader setup");

   EXPECT_FALSE(agx_nir_reassociate_loop_invariant_eq(b.shader));
   nir_validate_shader(b.shader, "reassociate unreachable preheader post");
   ralloc_free(b.shader);
}

/* A loop whose preheader ends in a jump must not be hoisted by agx_nir_opt_licm
 * (nir_opt_licm inserts via nir_instr_insert_after_block, which would place
 * hoisted instructions after the jump and fail NIR validation). */
TEST(PreambleModifiers, LicmJumpPreheaderDoesNotInsertAfterJump)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "licm jump preheader");

   nir_def *inv = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_jump(&b, nir_jump_return);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *j_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&j_phi->instr, &j_phi->def, 1, 32);

   nir_def *j = &j_phi->def;
   nir_push_if(&b, nir_uge_imm(&b, j, 4096));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *hoistable = nir_imul(&b, inv, inv);
   nir_def *val = nir_iadd(&b, j, hoistable);
   nir_intrinsic_instr *gst =
      nir_store_global(&b, val, nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(gst, 4, 0);
   nir_intrinsic_set_write_mask(gst, 1);

   nir_def *j_next = nir_iadd_imm(&b, j, 1);
   nir_phi_instr_add_src(j_phi, nir_loop_last_block(loop), j_next);
   nir_instr_insert(nir_before_block(hdr), &j_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "licm jump preheader setup");

   EXPECT_FALSE(agx_nir_opt_licm(b.shader, 64, false));
   nir_validate_shader(b.shader, "licm jump preheader post");
   ralloc_free(b.shader);
}

/* agx_nir_opt_sink_past_loops must not sink or rematerialize pre-loop defs
 * into an unreachable post-region block (where nir_block_dominates(after, ub)
 * holds vacuously for unreachable blocks). */
TEST(PreambleModifiers, SinkPastLoopsUnreachableAfterRefused)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sink past loops unreachable after");

   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *epilogue_v = nir_iadd_imm(&b, wgid, 11);

   /* Build a high-peak loop (>= 96 half-registers live) with no exit break,
    * leaving the block after the loop unreachable. */
   nir_loop *loop = nir_push_loop(&b);
   nir_def *vals[56];
   for (unsigned i = 0; i < 56; ++i)
      vals[i] = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000 + i * 4));
   nir_def *sum = vals[0];
   for (unsigned i = 1; i < 56; ++i)
      sum = nir_iadd(&b, sum, vals[i]);
   nir_intrinsic_instr *lst =
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x2000));
   nir_intrinsic_set_align(lst, 4, 0);
   nir_intrinsic_set_write_mask(lst, 1);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *est =
      nir_store_global(&b, epilogue_v, nir_imm_int64(&b, 0x3000));
   nir_intrinsic_set_align(est, 4, 0);
   nir_intrinsic_set_write_mask(est, 1);

   nir_validate_shader(b.shader, "sink past loops unreachable after setup");

   EXPECT_FALSE(agx_nir_opt_sink_past_loops(b.shader));
   nir_validate_shader(b.shader, "sink past loops unreachable after post");
   ralloc_free(b.shader);
}

/* An unreachable block inside a live loop may legally reference an SSA value
 * defined in an earlier non-dominating sibling branch (dominance holds
 * vacuously for unreachable blocks). agx_nir_opt_licm must never hoist such an
 * instruction into the live loop preheader where its source does not dominate. */
TEST(PreambleModifiers, LicmUnreachableBodyBlockDoesNotViolateDominance)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "licm unreachable body block dominance");

      nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *cond = nir_ine_imm(&b, wgid, 0);
      nir_def *inv = NULL;
      nir_push_if(&b, cond);
      inv = nir_iadd_imm(&b, wgid, 7);
      nir_pop_if(&b, NULL);

      nir_loop *loop = nir_push_loop(&b);
      nir_loop_add_continue_construct(loop);
      if (mode == 0) {
         nir_push_if(&b, nir_ieq_imm(&b, wgid, 1));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }

      /* Live hoistable op so LICM runs on the loop. */
      nir_def *live_inv = nir_imul(&b, wgid, wgid);
      nir_intrinsic_instr *lst =
         nir_store_global(&b, live_inv, nir_imm_int64(&b, 0x1000));
      nir_intrinsic_set_align(lst, 4, 0);
      nir_intrinsic_set_write_mask(lst, 1);

      /* Both arms continue, leaving the trailing block inside the loop
       * unreachable while the loop preheader itself is reachable. */
      nir_push_if(&b, nir_ieq_imm(&b, wgid, 2));
      nir_jump(&b, nir_jump_continue);
      nir_push_else(&b, NULL);
      nir_jump(&b, nir_jump_continue);
      nir_pop_if(&b, NULL);

      nir_def *bad = nir_imul(&b, inv, inv);
      nir_intrinsic_instr *dst =
         nir_store_global(&b, bad, nir_imm_int64(&b, 0x2000));
      nir_intrinsic_set_align(dst, 4, 0);
      nir_intrinsic_set_write_mask(dst, 1);
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "licm unreachable body setup");

      (void)agx_nir_opt_licm(b.shader, 64, false);
      nir_validate_shader(b.shader, "licm unreachable body post");
      ralloc_free(b.shader);
   }
}

/* A shader containing both a live loop and a dead loop whose preheader is
 * unreachable (non-jump, after if/else both returning) must be skipped cleanly
 * rather than letting nir_opt_licm hoist out of the dead loop. */
TEST(PreambleModifiers, LicmLiveLoopWithDeadUnreachablePreheaderLoopRefused)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "licm live plus dead unreachable preheader loop");

   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   /* Live loop with hoistable invariant. */
   nir_loop *live_loop = nir_push_loop(&b);
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 1));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_def *live_inv = nir_imul(&b, wgid, wgid);
   nir_intrinsic_instr *lst =
      nir_store_global(&b, live_inv, nir_imm_int64(&b, 0x1000));
   nir_intrinsic_set_align(lst, 4, 0);
   nir_intrinsic_set_write_mask(lst, 1);
   nir_pop_loop(&b, live_loop);

   /* Both branches return, leaving the merge block unreachable (non-jump). */
   nir_push_if(&b, nir_ine_imm(&b, wgid, 0));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);

   nir_loop *dead_loop = nir_push_loop(&b);
   nir_def *dead_inv = nir_iadd_imm(&b, wgid, 13);
   nir_intrinsic_instr *dst =
      nir_store_global(&b, dead_inv, nir_imm_int64(&b, 0x2000));
   nir_intrinsic_set_align(dst, 4, 0);
   nir_intrinsic_set_write_mask(dst, 1);
   nir_pop_loop(&b, dead_loop);

   nir_validate_shader(b.shader, "licm dead unreachable preheader setup");

   EXPECT_FALSE(agx_nir_opt_licm(b.shader, 64, false));
   nir_validate_shader(b.shader, "licm dead unreachable preheader post");
   ralloc_free(b.shader);
}

/* Under high register pressure (> 48 halves live across the loop, budget = 128),
 * agx_nir_opt_licm falls back to LICM_SPEC_NONE (nir_opt_licm(shader, NULL)).
 * In a live no-exit loop, nir_loop_successor_block() is unreachable so every
 * unreachable block inside the loop vacuously dominates the exit; LICM_SPEC_NONE
 * must refuse the loop so neither a non-dominating-source op nor a faulting
 * dominating-source op (e.g. udiv by 0) in dead code is hoisted into live pre. */
TEST(PreambleModifiers, LicmSpecNoneNoExitUnreachableBodyRefused)
{
   /* mode 0: control without unreachable block (proves LICM_SPEC_NONE runs and
    *         hoists live_inv);
    * mode 1: unreachable block with non-dominating SSA source;
    * mode 2: unreachable block with dominating-source faulting udiv. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options,
         "licm spec none no-exit unreachable body");

      nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *inv = NULL;
      nir_push_if(&b, nir_ine_imm(&b, wgid, 0));
      inv = nir_iadd_imm(&b, wgid, 7);
      nir_pop_if(&b, NULL);

      /* Exceed LICM_SPEC_ALL's 48-half cap (32 * 32-bit = 64 halves live across
       * the loop) while staying well inside budget = 128 so LICM_SPEC_NONE runs. */
      nir_def *live[32];
      for (unsigned i = 0; i < 32; ++i)
         live[i] = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x4000 + i * 4));

      nir_loop *loop = nir_push_loop(&b);
      nir_loop_add_continue_construct(loop);

      nir_def *live_inv = nir_imul(&b, wgid, wgid);
      nir_def *sum = live_inv;
      for (unsigned i = 0; i < 32; ++i)
         sum = nir_iadd(&b, sum, live[i]);
      nir_intrinsic_instr *lst =
         nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));
      nir_intrinsic_set_align(lst, 4, 0);
      nir_intrinsic_set_write_mask(lst, 1);

      nir_def *dead_def = NULL;
      if (mode != 0) {
         nir_push_if(&b, nir_ieq_imm(&b, wgid, 2));
         nir_jump(&b, nir_jump_continue);
         nir_push_else(&b, NULL);
         nir_jump(&b, nir_jump_continue);
         nir_pop_if(&b, NULL);

         if (mode == 1)
            dead_def = nir_imul(&b, inv, inv);
         else
            dead_def = nir_udiv(&b, wgid, nir_imm_int(&b, 0));
         nir_intrinsic_instr *dst =
            nir_store_global(&b, dead_def, nir_imm_int64(&b, 0x2000));
         nir_intrinsic_set_align(dst, 4, 0);
         nir_intrinsic_set_write_mask(dst, 1);
      }
      nir_pop_loop(&b, loop);

      nir_validate_shader(b.shader, "licm spec none no-exit setup");

      bool progress = agx_nir_opt_licm(b.shader, 128, false);
      if (mode == 0) {
         EXPECT_TRUE(progress);
      } else {
         EXPECT_FALSE(progress);
         EXPECT_NE(nir_def_block(dead_def), nir_loop_predecessor_block(loop));
      }
      nir_validate_shader(b.shader, "licm spec none no-exit post");
      ralloc_free(b.shader);
   }
}

/* agx_nir_reassociate_loop_invariant_eq must skip unreachable blocks inside a
 * live loop so dead unreachable blocks neither rewrite invalid orderings nor
 * hoist dead computations into the live loop preheader. */
TEST(PreambleModifiers, ReassociateLoopEqUnreachableBodyRefused)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "reassociate eq unreachable body");

   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *inv = nir_iadd_imm(&b, wgid, 9);

   nir_loop *loop = nir_push_loop(&b);
   nir_loop_add_continue_construct(loop);
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 1));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Terminate live loop body so the trailing top-level block is unreachable. */
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 2));
   nir_jump(&b, nir_jump_continue);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_continue);
   nir_pop_if(&b, NULL);

   nir_def *x = nir_iadd_imm(&b, wgid, 1);
   nir_def *add = nir_iadd_imm(&b, x, 32);
   nir_def *ne = nir_ine(&b, add, inv);
   nir_intrinsic_instr *dst =
      nir_store_global(&b, nir_b2i32(&b, ne), nir_imm_int64(&b, 0x2000));
   nir_intrinsic_set_align(dst, 4, 0);
   nir_intrinsic_set_write_mask(dst, 1);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "reassociate eq unreachable body setup");

   EXPECT_FALSE(agx_nir_reassociate_loop_invariant_eq(b.shader));
   nir_validate_shader(b.shader, "reassociate eq unreachable body post");
   ralloc_free(b.shader);
}

/* agx_nir_opt_sink_past_loops must ignore unreachable pre-region blocks and
 * unreachable uses (where nir_block_dominates(after, ub) holds vacuously). */
TEST(PreambleModifiers, SinkPastLoopsUnreachablePreRegionRefused)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "sink past loops unreachable pre-region");

   nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   /* Unreachable pre-region blocks: b1 defines %a, unreachable b2 uses %a.
    * Since b2 is unreachable, nir_block_dominates(after, b2) holds vacuously;
    * Pass B must not rematerialize dead %a into live after. */
   nir_push_if(&b, nir_ine_imm(&b, wgid, 0));
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 2));
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);
   nir_def *a = nir_iadd_imm(&b, wgid, 1);
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 3));
   nir_def *b_def = nir_iadd_imm(&b, a, 2);
   nir_intrinsic_instr *dead_st =
      nir_store_global(&b, b_def, nir_imm_int64(&b, 0x4000));
   nir_intrinsic_set_align(dead_st, 4, 0);
   nir_intrinsic_set_write_mask(dead_st, 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   /* High-peak live loop (>= 96 half-registers) with reachable after block. */
   nir_loop *loop = nir_push_loop(&b);
   nir_push_if(&b, nir_ieq_imm(&b, wgid, 1));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_def *vals[56];
   for (unsigned i = 0; i < 56; ++i)
      vals[i] = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000 + i * 4));
   nir_def *sum = vals[0];
   for (unsigned i = 1; i < 56; ++i)
      sum = nir_iadd(&b, sum, vals[i]);
   nir_intrinsic_instr *lst =
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x2000));
   nir_intrinsic_set_align(lst, 4, 0);
   nir_intrinsic_set_write_mask(lst, 1);
   nir_pop_loop(&b, loop);

   /* Reachable after block so Pass A and Pass B run (use a constant so Pass B
    * has no legitimate reachable pre-region def to rematerialize). */
   nir_intrinsic_instr *est =
      nir_store_global(&b, nir_imm_int(&b, 42), nir_imm_int64(&b, 0x3000));
   nir_intrinsic_set_align(est, 4, 0);
   nir_intrinsic_set_write_mask(est, 1);

   nir_validate_shader(b.shader, "sink past loops unreachable pre-region setup");

   EXPECT_FALSE(agx_nir_opt_sink_past_loops(b.shader));
   nir_validate_shader(b.shader, "sink past loops unreachable pre-region post");
   ralloc_free(b.shader);
}
