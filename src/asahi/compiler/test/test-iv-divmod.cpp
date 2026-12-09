/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
#include "agx_compiler.h"
}

static inline nir_builder
make_compute_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static inline nir_def *
make_desc_base(nir_builder *b, int preamble_base)
{
   nir_def *set = nir_load_preamble(b, 1, 64, .base = preamble_base);
   nir_def *desc = nir_load_global_constant(
      b, 4, 32, set,
      .access = (gl_access_qualifier)ACCESS_CAN_SPECULATE,
      .align_mul = 16);
   return nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                 nir_channel(b, desc, 1));
}

static inline unsigned
count_alu_op(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

TEST(IvDivMod, IvDivModStrengthReduction)
{
   /* Unit-stepped 0-based loop with runtime loop-invariant divisor `D` lowers
    * idiv/imod into a running (q, r) recurrence (zero sign fixup when D > 0 is
    * guarded, exact fixup otherwise), while step != 1 stays untouched. */
   for (int mode = 0; mode < 3; ++mode) {
      /* mode 0: guarded D > 0, step 1; mode 1: unknown-sign D, step 1;
       * mode 2: step 2 (must not match). */
      nir_builder b = make_compute_shader(mode == 0 ? "iv-divmod-pos" :
                                          mode == 1 ? "iv-divmod-any" :
                                                      "iv-divmod-step2");
      nir_def *out = make_desc_base(&b, 8);
      nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);

      nir_if *guard = NULL;
      if (mode == 0)
         guard = nir_push_if(&b, nir_ilt(&b, nir_imm_int(&b, 0), d));

      nir_def *iv_init = nir_imm_int(&b, 0);
      nir_def *acc_init = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *q = nir_idiv(&b, &iv_phi->def, d);
      nir_def *r = nir_imod(&b, &iv_phi->def, d);
      nir_def *sum = nir_iadd(&b, &acc_phi->def, nir_iadd(&b, q, r));
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, mode == 2 ? 2 : 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, sum);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
      if (guard)
         nir_pop_if(&b, guard);
      nir_validate_shader(b.shader, "iv-divmod setup");

      bool changed = agx_nir_opt_iv_divmod(b.shader);
      nir_validate_shader(b.shader, "iv-divmod lowered");
      if (mode < 2) {
         EXPECT_TRUE(changed);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), 0u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_imod), 0u);
         if (mode == 0)
            EXPECT_EQ(count_alu_op(b.shader, nir_op_ineg), 0u);
      } else {
         EXPECT_FALSE(changed);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), 1u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_imod), 1u);
      }
      ralloc_free(b.shader);
   }
}

TEST(IvDivMod, FixedWidthBoundInputLanesMustAllBeInvariant)
{
   /* The loop bound pack_32_2x16(vec2(u2u16(n), u2u16(iv))) has an invariant
    * first lane and a varying second lane, so it varies across iterations and
    * the div/mod must survive. The plain invariant bound `n` is the control. */
   for (bool fixed_width : {false, true}) {
      nir_builder b = make_compute_shader("iv-divmod-fixed-width-bound");
      nir_def *out = make_desc_base(&b, 8);
      nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *iv_init = nir_imm_int(&b, 0);
      nir_def *acc_init = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, iv_init);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, acc_init);

      nir_def *bound = fixed_width
         ? nir_pack_32_2x16(&b, nir_vec2(&b, nir_u2u16(&b, n),
                                          nir_u2u16(&b, &iv_phi->def)))
         : n;
      nir_push_if(&b, nir_ige(&b, &iv_phi->def, bound));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *q = nir_idiv(&b, &iv_phi->def, d);
      nir_def *r = nir_imod(&b, &iv_phi->def, d);
      nir_def *sum = nir_iadd(&b, &acc_phi->def, nir_iadd(&b, q, r));
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, sum);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
      nir_validate_shader(b.shader, "iv-divmod fixed-width setup");

      bool changed = agx_nir_opt_iv_divmod(b.shader);
      nir_validate_shader(b.shader, "iv-divmod fixed-width lowered");
      EXPECT_EQ(changed, !fixed_width) << "fixed_width=" << fixed_width;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), fixed_width ? 1u : 0u)
         << "fixed_width=" << fixed_width;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_imod), fixed_width ? 1u : 0u)
         << "fixed_width=" << fixed_width;
      ralloc_free(b.shader);
   }
}

TEST(IvDivMod, UnreachableBodyBlockWithNonDominatingDivisorRefused)
{
   /* An unreachable block inside a reachable loop may validly cite a divisor
    * defined in a sibling if-branch outside the loop. def_outside_loop() must
    * not materialize that non-dominating divisor in the reachable preheader. */
   nir_builder b = make_compute_shader("iv-divmod-unreach-nondom");
   nir_def *out = make_desc_base(&b, 8);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *flag =
      nir_ine_imm(&b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16), 0);

   nir_push_if(&b, flag);
   nir_def *non_dom_d =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
   nir_pop_if(&b, NULL);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_if(&b, flag);
   {
      nir_push_loop(&b);
      nir_pop_loop(&b, NULL);
      nir_def *q = nir_idiv(&b, &iv_phi->def, non_dom_d);
      nir_store_global(&b, q, out, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "iv-divmod unreach-nondom setup");
   bool changed = agx_nir_opt_iv_divmod(b.shader);
   nir_validate_shader(b.shader, "iv-divmod unreach-nondom lowered");
   EXPECT_FALSE(changed);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), 1u);
   ralloc_free(b.shader);
}

TEST(IvDivMod, UnreachablePreheaderRefused)
{
   /* A loop after a no-exit loop has an unreachable preheader (still a valid
    * CFG predecessor of the header) and must be left untouched. */
   nir_builder b = make_compute_shader("iv-divmod-unreach-preheader");
   nir_def *out = make_desc_base(&b, 8);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_push_loop(&b);
   nir_pop_loop(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *q = nir_idiv(&b, &iv_phi->def, d);
   nir_def *sum = nir_iadd(&b, &acc_phi->def, q);
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_phi_instr_add_src(acc_phi, latch, sum);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
   nir_validate_shader(b.shader, "iv-divmod unreach-preheader setup");

   bool changed = agx_nir_opt_iv_divmod(b.shader);
   nir_validate_shader(b.shader, "iv-divmod unreach-preheader lowered");
   EXPECT_FALSE(changed);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), 1u);
   ralloc_free(b.shader);
}

TEST(IvDivMod, JumpInHeaderWithUnreachableLatchRefused)
{
   /* When header ends in break, the following exit if and latch are
    * unreachable, yet latch still supplies a CFG back-edge to header
    * (num_preds(header) == 2). match_zero_unit_loop() must reject it. */
   nir_builder b = make_compute_shader("iv-divmod-jump-header");
   nir_def *out = make_desc_base(&b, 8);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_phi_instr_add_src(iv_phi, pre, zero);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero);

   nir_def *cond = nir_ige(&b, &iv_phi->def, n);
   nir_jump(&b, nir_jump_break);

   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *q = nir_idiv(&b, &iv_phi->def, d);
   nir_def *sum = nir_iadd(&b, &acc_phi->def, q);
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(iv_phi, latch, iv_next);
   nir_phi_instr_add_src(acc_phi, latch, sum);
   nir_instr_insert(nir_before_block(header), &iv_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
   nir_validate_shader(b.shader, "iv-divmod jump-header setup");

   bool changed = agx_nir_opt_iv_divmod(b.shader);
   nir_validate_shader(b.shader, "iv-divmod jump-header lowered");
   EXPECT_FALSE(changed);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), 1u);
   ralloc_free(b.shader);
}

TEST(IvDivMod, RootConstantDivisorRequiresSpeculatableNonVolatile)
{
   /* In-loop load_global_constant(load_root_agx() + off) is hoisted to the
    * preheader unconditionally; only ACCESS_CAN_SPECULATE without
    * ACCESS_VOLATILE/ACCESS_COHERENT/ACCESS_ATOMIC may be hoisted. */
   for (int mode = 0; mode < 3; ++mode) {
      /* mode 0: ACCESS_CAN_SPECULATE (positive control, must hoist);
       * mode 1: access=0 (non-speculatable, must refuse);
       * mode 2: ACCESS_CAN_SPECULATE | ACCESS_VOLATILE (must refuse). */
      nir_builder b = make_compute_shader("iv-divmod-root-spec");
      nir_def *out = make_desc_base(&b, 8);
      nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *guard =
         nir_ine_imm(&b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16), 0);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_block *header = nir_loop_first_block(loop);

      nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
      nir_phi_instr_add_src(iv_phi, pre, zero);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
      nir_phi_instr_add_src(acc_phi, pre, zero);

      nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      gl_access_qualifier acc =
         mode == 0 ? ACCESS_CAN_SPECULATE :
         mode == 1 ? (gl_access_qualifier)0 :
                     (gl_access_qualifier)(ACCESS_CAN_SPECULATE | ACCESS_VOLATILE);
      nir_if *cif = nir_push_if(&b, guard);
      nir_def *root_addr = nir_iadd_imm(&b, nir_load_root_agx(&b), 64);
      nir_def *d = nir_load_global_constant(&b, 1, 32, root_addr,
                                            .access = acc, .align_mul = 4);
      nir_def *q = nir_idiv(&b, &iv_phi->def, d);
      nir_def *hit = nir_iadd(&b, &acc_phi->def, q);
      nir_pop_if(&b, cif);
      nir_def *sum = nir_if_phi(&b, hit, &acc_phi->def);
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      nir_block *latch = nir_loop_last_block(loop);
      nir_phi_instr_add_src(iv_phi, latch, iv_next);
      nir_phi_instr_add_src(acc_phi, latch, sum);
      nir_instr_insert(nir_before_block(header), &iv_phi->instr);
      nir_instr_insert(nir_before_block(header), &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, &acc_phi->def, out, .align_mul = 4);
      nir_validate_shader(b.shader, "iv-divmod root-spec setup");

      bool changed = agx_nir_opt_iv_divmod(b.shader);
      nir_validate_shader(b.shader, "iv-divmod root-spec lowered");
      EXPECT_EQ(changed, mode == 0) << "mode=" << mode;
      EXPECT_EQ(count_alu_op(b.shader, nir_op_idiv), mode == 0 ? 0u : 1u)
         << "mode=" << mode;
      ralloc_free(b.shader);
   }
}
