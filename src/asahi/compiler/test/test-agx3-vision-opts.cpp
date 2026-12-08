/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <cmath>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include <functional>
#include <unordered_map>
#include <vector>
#include "util/format/u_format.h"
extern "C" {
#include "agx_nir.h"
}

static nir_builder
make_compute_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static nir_def *
make_buffer_addr(nir_builder *b, nir_def *base_u64, nir_def *byte_offset)
{
   return nir_iadd(b, base_u64, nir_u2u64(b, byte_offset));
}

static nir_def *
make_desc_base(nir_builder *b, int preamble_base)
{
   nir_def *set = nir_load_preamble(b, 1, 64);
   nir_intrinsic_set_base(nir_def_as_intrinsic(set), preamble_base);
   nir_def *desc = nir_load_global_constant(b, 4, 32, set);
   nir_intrinsic_instr *load = nir_def_as_intrinsic(desc);
   nir_intrinsic_set_access(load, (gl_access_qualifier)(ACCESS_CAN_SPECULATE |
                                                        ACCESS_BUFFER_BINDING_AGX));
   nir_intrinsic_set_align(load, 16, 0);
   return nir_pack_64_2x32_split(b, nir_channel(b, desc, 0),
                                 nir_channel(b, desc, 1));
}

static nir_def *
load_push_word(nir_builder *b, unsigned offset, unsigned range)
{
   nir_def *v = nir_load_push_constant(b, 1, 32, nir_imm_int(b, offset));
   nir_intrinsic_set_range(nir_def_as_intrinsic(v), range);
   return v;
}

static nir_def *
load_readonly_byte(nir_builder *b, nir_def *addr)
{
   nir_def *v = nir_load_global(b, 1, 8, addr);
   nir_intrinsic_set_access(nir_def_as_intrinsic(v),
                            (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
   return v;
}

static nir_def *
load_u32_agx(nir_builder *b, nir_def *base, nir_def *index,
             gl_access_qualifier access = (gl_access_qualifier)0)
{
   nir_def *v = nir_load_agx(b, 1, 32, base, index);
   nir_intrinsic_set_format(nir_def_as_intrinsic(v), PIPE_FORMAT_R32_UINT);
   nir_intrinsic_set_access(nir_def_as_intrinsic(v), access);
   return v;
}

static void
store_u32_agx(nir_builder *b, nir_def *v, nir_def *base, nir_def *index)
{
   nir_intrinsic_set_format(nir_store_agx(b, v, base, index), PIPE_FORMAT_R32_UINT);
}

static unsigned
count_intrinsics(nir_shader *shader, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op)
               n++;
         }
      }
   }
   return n;
}

static unsigned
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

static unsigned
count_ifs(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(block->cf_node.parent);
            if (nir_if_first_then_block(nif) == block)
               n++;
         }
      }
   }
   return n;
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent->type == nir_cf_node_loop &&
             nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent)) == block)
            n++;
      }
   }
   return n;
}

/* --- Commit 1: agx_nir_merge_global_words --- */

TEST(AGX3VisionOpts, RuntimeUnrollWorkgroupStride)
{
   struct {
      int step;
      bool nested;
      bool negated_add;
   } cases[] = {{1, true, false}, {32, false, false}, {32, true, false},
                {-32, true, false}, {-32, true, true}};
   for (auto c : cases) {
      int step = c.step;
      nir_builder b = make_compute_shader("workgroup-stride");
      nir_def *bound = load_push_word(&b, 0, 16);
      nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_int_type(), "i");
      nir_loop *outer = c.nested ? nir_push_loop(&b) : NULL;
      nir_def *start = lane;
      if (step < 0)
         start = c.negated_add ? nir_iadd(&b, bound, nir_ineg(&b, lane))
                               : nir_isub(&b, bound, lane);
      nir_store_var(&b, iv, start, 1);
      nir_def *base = make_desc_base(&b, 4);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, step > 0 ? nir_ige(&b, i, bound)
                                : nir_ilt(&b, i, nir_imm_int(&b, 0)));
      nir_store_global(&b, i, make_buffer_addr(&b, base, nir_ishl_imm(&b, i, 2)));
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, step), 1);
      nir_pop_loop(&b, loop);
      if (outer) {
         nir_break_if(&b, nir_ieq_imm(&b, bound, 0));
         nir_pop_loop(&b, outer);
      }
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      EXPECT_EQ(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL), step == 1 || !c.nested);
      nir_validate_shader(b.shader, "workgroup-stride");
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, MergeGlobalWordsNarrowU8AndSignedDuplicates)
{
   nir_builder b = make_compute_shader("merge-u8-signed");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *idx = load_push_word(&b, 0, 16);
   nir_def *out = make_desc_base(&b, 8);

   /* Signed offsets {-4, 0, +4, +4} of 32-bit loads -> single vec3 load + CSE. */
   nir_def *l0 = nir_load_global(&b, 1, 32, make_buffer_addr(&b, base, nir_iadd_imm(&b, idx, -4)));
   nir_def *l1 = nir_load_global(&b, 1, 32, make_buffer_addr(&b, base, idx));
   nir_def *l2 = nir_load_global(&b, 1, 32, make_buffer_addr(&b, base, nir_iadd_imm(&b, idx, 4)));
   nir_def *l3 = nir_load_global(&b, 1, 32, make_buffer_addr(&b, base, nir_iadd_imm(&b, idx, 4)));
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, l0, l1), nir_iadd(&b, l2, l3));
   nir_store_global(&b, sum, out);

   ASSERT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 4u);
   EXPECT_TRUE(agx_nir_merge_global_words(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "merge signed duplicates");
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 1u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, MergeGlobalWordsU8LoopFreeUnpackGate)
{
   for (bool free_unpack : {true, false}) {
      nir_builder b = make_compute_shader(free_unpack ? "merge-u8-free" : "merge-u8-nonfree");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *n = load_push_word(&b, 0, 16);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *acc = nir_local_variable_create(b.impl, free_unpack ? glsl_float_type() : glsl_uint16_t_type(), "acc");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, free_unpack ? nir_imm_float(&b, 0.0f) : nir_imm_intN_t(&b, 0, 16), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_break_if(&b, nir_ige(&b, i, n));
         nir_def *cur = nir_load_var(&b, acc);
         for (unsigned k = 0; k < 4; ++k) {
            nir_def *v = load_readonly_byte(&b, make_buffer_addr(&b, base, nir_iadd_imm(&b, i, k)));
            if (free_unpack)
               cur = nir_fadd(&b, cur, nir_u2f32(&b, v));
            else
               cur = nir_iadd(&b, cur, nir_ishl_imm(&b, nir_u2u16(&b, v), 1));
         }
         nir_store_var(&b, acc, cur, 1);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 4), 1);
      }
      nir_pop_loop(&b, loop);
      nir_def *res = nir_load_var(&b, acc);
      nir_store_global(&b, free_unpack ? res : nir_u2u32(&b, res), out);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      ASSERT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 4u);

      bool changed = agx_nir_merge_global_words(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "merge u8 loop gate");
      EXPECT_EQ(changed, free_unpack);
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global),
                free_unpack ? 1u : 4u);
      ralloc_free(b.shader);
   }
}

/* --- Commit 2: agx_nir_reassoc_const_offsets, u8_absdiff_fp, unroll_and_jam --- */

TEST(AGX3VisionOpts, ReassocConstOffsetsRespectsSingleUse)
{
   for (bool multi_use : {false, true}) {
      nir_builder b = make_compute_shader(multi_use ? "reassoc-multi" : "reassoc-single");
      nir_def *a = load_push_word(&b, 0, 16);
      nir_def *c = load_push_word(&b, 4, 16);
      nir_def *out = make_desc_base(&b, 4);

      nir_def *ap4 = nir_iadd_imm(&b, a, 4);
      nir_def *cp8 = nir_iadd_imm(&b, c, 8);
      nir_def *sum = nir_iadd(&b, ap4, cp8);
      nir_store_global(&b, sum, out);
      if (multi_use) {
         nir_store_global(&b, ap4, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));
         nir_store_global(&b, cp8, make_buffer_addr(&b, out, nir_imm_int(&b, 8)));
      }

      bool changed = agx_nir_reassoc_const_offsets(b.shader);
      nir_validate_shader(b.shader, "reassoc");
      EXPECT_EQ(changed, !multi_use);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, U8AbsdiffFpTransformsReusedAndIsBitExact)
{
   for (bool reused : {true, false}) {
      nir_builder b = make_compute_shader(reused ? "absdiff-reused" : "absdiff-unique");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);

      nir_def *a[4], *c[4];
      for (unsigned i = 0; i < 4; ++i) {
         a[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, i)));
         c[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 16 + i)));
      }

      /* Chain 1: sum_i |a[i] - c[i]|. Chain 2 (when reused): sum_i |a[i] - c[(i+1)&3]|. */
      nir_def *acc1 = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *d = nir_isub(&b, nir_u2u32(&b, a[i]), nir_u2u32(&b, c[i]));
         acc1 = nir_iadd(&b, acc1, nir_iabs(&b, d));
      }
      nir_store_global(&b, acc1, out);

      if (reused) {
         nir_def *acc2 = nir_imm_int(&b, 0);
         for (unsigned i = 0; i < 4; ++i) {
            nir_def *d = nir_isub(&b, nir_u2u32(&b, a[i]), nir_u2u32(&b, c[(i + 1) & 3]));
            acc2 = nir_iadd(&b, acc2, nir_iabs(&b, d));
         }
         nir_store_global(&b, acc2, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));
      }

      bool changed = agx_nir_opt_u8_absdiff_fp(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "u8 absdiff fp");
      EXPECT_EQ(changed, reused);
      if (reused) {
         EXPECT_GT(count_alu_op(b.shader, nir_op_u2f32), 0u);
         EXPECT_GT(count_alu_op(b.shader, nir_op_f2u32), 0u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_iabs), 0u);
      }
      ralloc_free(b.shader);
   }

   /* Run the actual pass on known u8 values, then replace loads with constants
    * and fold with nir_opt_constant_folding to verify the rewritten NIR produces
    * the exact integer sum. */
   {
      nir_builder b = make_compute_shader("absdiff-eval");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      const uint8_t av[4] = {0, 255, 13, 200};
      const uint8_t cv[4] = {255, 1, 200, 13};
      nir_def *a[4], *c[4];
      for (unsigned i = 0; i < 4; ++i) {
         a[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, i)));
         c[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 16 + i)));
      }
      nir_def *acc1 = nir_imm_int(&b, 0);
      nir_def *acc2 = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; ++i) {
         acc1 = nir_iadd(&b, acc1, nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]), nir_u2u32(&b, c[i]))));
         acc2 = nir_iadd(&b, acc2, nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]), nir_u2u32(&b, c[(i + 1) & 3]))));
      }
      nir_intrinsic_instr *st1 = nir_store_global(&b, acc1, out);
      nir_intrinsic_instr *st2 = nir_store_global(&b, acc2, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));

      ASSERT_TRUE(agx_nir_opt_u8_absdiff_fp(b.shader));
      nir_validate_shader(b.shader, "u8 absdiff fp eval");
      /* Substitute constant u8 values into the rewritten NIR and constant-fold. */
      b.cursor = nir_before_impl(b.impl);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def_replace(a[i], nir_imm_intN_t(&b, av[i], 8));
         nir_def_replace(c[i], nir_imm_intN_t(&b, cv[i], 8));
      }
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dce);
      uint32_t exp1 = 0, exp2 = 0;
      for (unsigned i = 0; i < 4; ++i) {
         exp1 += (uint32_t)std::abs((int)av[i] - (int)cv[i]);
         exp2 += (uint32_t)std::abs((int)av[i] - (int)cv[(i + 1) & 3]);
      }
      ASSERT_TRUE(nir_src_is_const(st1->src[0]));
      ASSERT_TRUE(nir_src_is_const(st2->src[0]));
      EXPECT_EQ(nir_src_as_uint(st1->src[0]), exp1);
      EXPECT_EQ(nir_src_as_uint(st2->src[0]), exp2);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, UnrollAndJam2DNestedLoopAndBarrierRejection)
{
   for (bool with_barrier : {false, true}) {
      nir_builder b = make_compute_shader(with_barrier ? "jam-barrier" : "jam-2d");
      nir_def *left_base = make_desc_base(&b, 4);
      nir_def *right_base = make_desc_base(&b, 8);
      nir_def *out_base = make_desc_base(&b, 12);
      nir_def *max_d = load_push_word(&b, 0, 32);
      nir_def *width = load_push_word(&b, 4, 32);
      nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      nir_variable *dv = nir_local_variable_create(b.impl, glsl_int_type(), "d");
      nir_variable *best_cost = nir_local_variable_create(b.impl, glsl_uint_type(), "best_cost");
      nir_variable *best_d = nir_local_variable_create(b.impl, glsl_int_type(), "best_d");
      nir_store_var(&b, dv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, best_cost, nir_imm_int(&b, 0xffffffffu), 1);
      nir_store_var(&b, best_d, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *d = nir_load_var(&b, dv);

         if (with_barrier)
            nir_intrinsic_set_execution_scope(nir_barrier(&b), SCOPE_WORKGROUP);

         nir_variable *kv = nir_local_variable_create(b.impl, glsl_int_type(), "k");
         nir_variable *sad = nir_local_variable_create(b.impl, glsl_uint_type(), "sad");
         nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, sad, nir_imm_int(&b, 0), 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *k = nir_load_var(&b, kv);
            nir_break_if(&b, nir_ige(&b, k, width));
            nir_def *l = load_readonly_byte(&b, make_buffer_addr(&b, left_base, nir_iadd(&b, x, k)));
            nir_def *r = load_readonly_byte(&b, make_buffer_addr(&b, right_base, nir_isub(&b, nir_iadd(&b, x, k), d)));
            nir_def *diff = nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, l), nir_u2u32(&b, r)));
            nir_store_var(&b, sad, nir_iadd(&b, nir_load_var(&b, sad), diff), 1);
            nir_store_var(&b, kv, nir_iadd_imm(&b, k, 1), 1);
         }
         nir_pop_loop(&b, inner);

         nir_def *cost = nir_load_var(&b, sad);
         nir_def *cur_best = nir_load_var(&b, best_cost);
         nir_def *better = nir_ult(&b, cost, cur_best);
         nir_store_var(&b, best_cost, nir_bcsel(&b, better, cost, cur_best), 1);
         nir_store_var(&b, best_d, nir_bcsel(&b, better, d, nir_load_var(&b, best_d)), 1);
         nir_def *next_d = nir_iadd_imm(&b, d, 1);
         nir_store_var(&b, dv, next_d, 1);
         nir_break_if(&b, nir_ige(&b, next_d, max_d));
      }
      nir_pop_loop(&b, outer);

      nir_store_global(&b, nir_load_var(&b, best_d), out_base);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      ASSERT_EQ(count_loops(b.shader), 2u);

      unsigned widest = 0;
      bool jammed = agx_nir_unroll_and_jam(b.shader, 8, &widest);
      nir_validate_shader(b.shader, "unroll and jam");
      EXPECT_EQ(jammed, !with_barrier);
      if (!with_barrier) {
         EXPECT_GT(count_loops(b.shader), 2u);
         EXPECT_GE(widest, 2u);
      }
      ralloc_free(b.shader);
   }
}

/* --- Commit 3: guard_selected_loads, forward_merge_loads, fuse_selects --- */

TEST(AGX3VisionOpts, GuardSelectedLoadsRequiresReadonlyChain)
{
   struct {
      bool readonly;
      bool chain;
      bool expect_guard;
   } cases[] = {{true, true, true}, {false, true, false}, {true, false, false}};
   for (auto test : cases) {
      nir_builder b = make_compute_shader(test.readonly ? "guard-ro" : "guard-rw");
      nir_def *base_ptr = make_desc_base(&b, 4);
      nir_def *out_ptr = make_desc_base(&b, 8);
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *center = load_push_word(&b, 0, 16);

      enum gl_access_qualifier acc =
         test.readonly ? (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER)
                  : (enum gl_access_qualifier)0;
      nir_def *n0 = load_u32_agx(&b, base_ptr, nir_iadd_imm(&b, idx, -1), acc);
      nir_def *n1 = load_u32_agx(&b, base_ptr, nir_iadd_imm(&b, idx, 1), acc);
      nir_def *c0 = nir_uge(&b, center, n0);
      nir_def *c1 = nir_uge(&b, center, n1);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *res = test.chain
                        ? nir_bcsel(&b, c1, nir_bcsel(&b, c0, center, zero), zero)
                        : nir_bcsel(&b, nir_iand(&b, c0, c1), center, zero);
      store_u32_agx(&b, res, out_ptr, idx);

      ASSERT_EQ(count_ifs(b.shader), 0u);
      bool changed = agx_nir_opt_guard_selected_loads(b.shader);
      nir_validate_shader(b.shader, "guard selected loads");
      EXPECT_EQ(changed, test.expect_guard);
      EXPECT_EQ(count_ifs(b.shader), test.expect_guard ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, ForwardMergeLoadsEliminatesRoundTrip)
{
   nir_builder b = make_compute_shader("forward-merge");
   nir_def *ptr = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *cond = nir_ine_imm(&b, idx, 0);
   nir_def *va = load_push_word(&b, 0, 16);
   nir_def *vb = load_push_word(&b, 4, 16);

   nir_push_if(&b, cond);
   store_u32_agx(&b, va, ptr, idx);
   nir_push_else(&b, NULL);
   store_u32_agx(&b, vb, ptr, idx);
   nir_pop_if(&b, NULL);

   nir_def *reread = load_u32_agx(&b, ptr, idx);
   store_u32_agx(&b, reread, out, idx);

   ASSERT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
   EXPECT_TRUE(agx_nir_opt_forward_merge_loads(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "forward merge loads");
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 0u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, FuseSelectsCollapsesSharedPredicateMultiUse)
{
   nir_builder b = make_compute_shader("fuse-selects-shared");
   nir_def *out = make_desc_base(&b, 4);
   nir_def *p0 = load_push_word(&b, 0, 32);
   nir_def *p1 = load_push_word(&b, 4, 32);
   nir_def *v0 = load_push_word(&b, 8, 32);
   nir_def *v1 = load_push_word(&b, 12, 32);
   nir_def *v2 = load_push_word(&b, 16, 32);

   nir_def *a = nir_ine_imm(&b, p0, 0);
   nir_def *c = nir_ine_imm(&b, p1, 0);
   nir_def *both = nir_ior(&b, a, c);
   /* Two selects both collapse `both` so `ior` becomes completely dead. */
   nir_def *r0 = nir_bcsel(&b, both, nir_bcsel(&b, a, v0, v1), v2);
   nir_def *r1 = nir_bcsel(&b, both, nir_bcsel(&b, a, v1, v2), v0);
   nir_store_global(&b, nir_iadd(&b, r0, r1), out);

   ASSERT_EQ(count_alu_op(b.shader, nir_op_ior), 1u);
   EXPECT_TRUE(agx_nir_fuse_selects(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "fuse selects shared");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ior), 0u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, MergeGlobalWordsSkipsRobustBoundedNegativeOffset)
{
   /* Soft-fault robust 32-bit storage loads with negative lowest offset
    * {X-4, X, X+4}: at X = 0, X-4 wraps to 0xFFFFFFFC so merging into one
    * vec3 load at base + u2u64(X-4) would read channel 1 from base + 2^32. */
   for (bool is_u8 : {false, true}) {
      nir_builder b = make_compute_shader(is_u8 ? "robust-neg-u8" : "robust-neg-u32");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *idx = load_push_word(&b, 0, 16);
      nir_def *bound = load_push_word(&b, 4, 16);
      const unsigned bits = is_u8 ? 8 : 32;
      const unsigned stride = bits / 8;

      nir_def *vals[3];
      for (int k = -1; k <= 1; ++k) {
         nir_def *off = k == 0 ? idx : nir_iadd_imm(&b, idx, (uint32_t)(k * (int)stride));
         nir_def *ld = nir_load_global(&b, 1, bits, make_buffer_addr(&b, base, off));
         nir_def *end = nir_uadd_sat(&b, off, nir_imm_int(&b, stride));
         if (is_u8) {
            vals[k + 1] = nir_u2u32(&b, nir_bcsel(&b, nir_uge(&b, bound, end), ld,
                                                  nir_imm_intN_t(&b, 0, 8)));
         } else {
            vals[k + 1] = nir_bounds_agx(&b, ld, end, bound);
         }
      }
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, vals[0], vals[1]), vals[2]);
      nir_store_global(&b, sum, out);

      ASSERT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 3u);
      EXPECT_FALSE(agx_nir_merge_global_words(b.shader));
      nir_validate_shader(b.shader, "merge robust negative offset");
      EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 3u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, UnrollAndJamRejectsOuterReductionUsedInInnerLoop)
{
   nir_builder b = make_compute_shader("jam-red-in-inner");
   nir_def *left_base = make_desc_base(&b, 4);
   nir_def *right_base = make_desc_base(&b, 8);
   nir_def *out_base = make_desc_base(&b, 12);
   nir_def *max_d = load_push_word(&b, 0, 32);
   nir_def *width = load_push_word(&b, 4, 32);
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_variable *dv = nir_local_variable_create(b.impl, glsl_int_type(), "d");
   nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, dv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc, nir_imm_int(&b, 7), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *d = nir_load_var(&b, dv);
      nir_def *cur_acc = nir_load_var(&b, acc);

      nir_variable *kv = nir_local_variable_create(b.impl, glsl_int_type(), "k");
      nir_variable *sad = nir_local_variable_create(b.impl, glsl_uint_type(), "sad");
      nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, sad, nir_imm_int(&b, 0), 1);

      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, kv);
         nir_break_if(&b, nir_ige(&b, k, width));
         nir_def *l = load_readonly_byte(&b, make_buffer_addr(&b, left_base, nir_iadd(&b, x, k)));
         nir_def *r = load_readonly_byte(&b, make_buffer_addr(&b, right_base, nir_isub(&b, nir_iadd(&b, x, k), d)));
         /* Cross-lane dependency: inner loop reads outer reduction phi cur_acc. */
         nir_def *term = nir_iadd(&b, nir_u2u32(&b, l), nir_iadd(&b, nir_u2u32(&b, r), cur_acc));
         nir_store_var(&b, sad, nir_iadd(&b, nir_load_var(&b, sad), term), 1);
         nir_store_var(&b, kv, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, inner);

      nir_store_var(&b, acc, nir_iadd(&b, cur_acc, nir_load_var(&b, sad)), 1);
      nir_def *next_d = nir_iadd_imm(&b, d, 1);
      nir_store_var(&b, dv, next_d, 1);
      nir_break_if(&b, nir_ige(&b, next_d, max_d));
   }
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_load_var(&b, acc), out_base);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);

   unsigned widest = 0;
   EXPECT_FALSE(agx_nir_unroll_and_jam(b.shader, 8, &widest));
   nir_validate_shader(b.shader, "unroll and jam reject inner red");
   EXPECT_EQ(count_loops(b.shader), 2u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, UnrollAndJamSlidingWindowInnerLoop)
{
   for (int non_sliding = 0; non_sliding <= 1; ++non_sliding) {
      nir_builder b = make_compute_shader(non_sliding ? "jam-non-sliding"
                                                      : "jam-sliding");
      nir_def *left_base = make_desc_base(&b, 4);
      nir_def *right_base = make_desc_base(&b, 8);
      nir_def *out_base = make_desc_base(&b, 12);
      nir_def *pc_base = make_desc_base(&b, 16);
      nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *w_m1 = load_push_word(&b, 0, 32);

      nir_variable *dv = nir_local_variable_create(b.impl, glsl_int_type(), "d");
      nir_variable *best_sad =
         nir_local_variable_create(b.impl, glsl_uint_type(), "best_sad");
      nir_variable *best_d =
         nir_local_variable_create(b.impl, glsl_uint_type(), "best_d");
      nir_store_var(&b, dv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, best_sad, nir_imm_int(&b, 0x7fffffff), 1);
      nir_store_var(&b, best_d, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *d = nir_load_var(&b, dv);
         nir_def *disp = nir_load_global_constant(
            &b, 1, 32, make_buffer_addr(&b, pc_base, nir_imm_int(&b, 4)),
            .access = ACCESS_CAN_SPECULATE);
         nir_break_if(&b, nir_ige(&b, d, disp));

         nir_variable *dyv =
            nir_local_variable_create(b.impl, glsl_int_type(), "dy");
         nir_variable *sad =
            nir_local_variable_create(b.impl, glsl_uint_type(), "sad");
         nir_store_var(&b, dyv, nir_imm_int(&b, -1), 1);
         nir_store_var(&b, sad, nir_imm_int(&b, 0), 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *dy = nir_load_var(&b, dyv);
            nir_def *row = nir_imul_imm(&b, nir_iadd_imm(&b, dy, 1), 64);
            nir_def *acc = nir_load_var(&b, sad);
            const int stride = non_sliding ? 10 : 1;
            for (int k = 0; k < 6; ++k) {
               nir_def *lx = nir_imin(
                  &b, nir_imax(&b, nir_iadd_imm(&b, x, k * stride), nir_imm_int(&b, 0)),
                  w_m1);
               nir_def *rx = nir_imin(
                  &b,
                  nir_imax(&b,
                           nir_iadd(&b, nir_iadd_imm(&b, x, k * stride),
                                    nir_ineg(&b, d)),
                           nir_imm_int(&b, 0)),
                  w_m1);
               nir_def *l = load_readonly_byte(
                  &b, make_buffer_addr(&b, left_base, nir_iadd(&b, row, lx)));
               nir_def *r = load_readonly_byte(
                  &b, make_buffer_addr(&b, right_base, nir_iadd(&b, row, rx)));
               acc = nir_iadd(&b, acc,
                              nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, l),
                                                    nir_u2u32(&b, r))));
            }
            nir_store_var(&b, sad, acc, 1);
            nir_def *next_dy = nir_iadd_imm(&b, dy, 1);
            nir_store_var(&b, dyv, next_dy, 1);
            nir_break_if(&b, nir_ilt(&b, nir_imm_int(&b, 1), next_dy));
         }
         nir_pop_loop(&b, inner);

         nir_def *cur_sad = nir_load_var(&b, sad);
         nir_def *cur_best = nir_load_var(&b, best_sad);
         nir_def *better = nir_ult(&b, cur_sad, cur_best);
         nir_store_var(&b, best_d,
                       nir_bcsel(&b, better, d, nir_load_var(&b, best_d)), 1);
         nir_store_var(&b, best_sad, nir_umin(&b, cur_best, cur_sad), 1);
         nir_store_var(&b, dv, nir_iadd_imm(&b, d, 1), 1);
      }
      nir_pop_loop(&b, outer);

      nir_store_global(&b, nir_iadd(&b, nir_load_var(&b, best_d),
                                    nir_load_var(&b, best_sad)),
                       out_base);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);

      unsigned widest = 0;
      bool jammed = agx_nir_unroll_and_jam(b.shader, 8, &widest);
      nir_validate_shader(b.shader, "unroll and jam sliding");
      EXPECT_EQ(jammed, !non_sliding);
      if (!non_sliding) {
         EXPECT_EQ(count_loops(b.shader), 4u);
         NIR_PASS(_, b.shader, agx_nir_reassoc_const_offsets);
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_algebraic);
         NIR_PASS(_, b.shader, nir_opt_cse);
         NIR_PASS(_, b.shader, nir_opt_dce);
         /* Jammed loop has 6 invariant + (6 + 4 - 1) = 9 variant loads = 15,
          * plus 12 in the scalar tail loop = 27 total (vs 6 + 24 + 12 = 42
          * without diagonal CSE). */
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_global), 27u);
      } else {
         EXPECT_EQ(count_loops(b.shader), 2u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, U8AbsdiffFpMatchesNarrowedR8LoadAgx)
{
   for (int mode = 0; mode < 3; ++mode) {
      /* mode 0: 16-bit load_agx R8_UINT unsigned -> matches
       * mode 1: 16-bit load_agx R16_UINT unsigned -> rejected
       * mode 2: 16-bit load_agx R8_UINT signed -> rejected */
      nir_builder b = make_compute_shader("absdiff-r8-load-agx");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *out = make_desc_base(&b, 8);
      const enum pipe_format fmt =
         mode == 1 ? PIPE_FORMAT_R16_UINT : PIPE_FORMAT_R8_UINT;
      const bool sext = (mode == 2);

      nir_def *a[4], *c[4];
      for (unsigned i = 0; i < 4; ++i) {
         a[i] = nir_load_agx(&b, 1, 16, base, nir_imm_int(&b, i),
                             .access = ACCESS_NON_WRITEABLE, .base = 0,
                             .format = fmt, .sign_extend = sext);
         c[i] = nir_load_agx(&b, 1, 16, base, nir_imm_int(&b, 16 + i),
                             .access = ACCESS_NON_WRITEABLE, .base = 0,
                             .format = fmt, .sign_extend = sext);
      }
      nir_def *acc1 = nir_imm_int(&b, 0);
      nir_def *acc2 = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 4; ++i) {
         acc1 = nir_iadd(
            &b, acc1,
            nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                  nir_u2u32(&b, c[i]))));
         acc2 = nir_iadd(
            &b, acc2,
            nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                  nir_u2u32(&b, c[(i + 1) & 3]))));
      }
      nir_store_global(&b, acc1, out);
      nir_store_global(&b, acc2,
                       make_buffer_addr(&b, out, nir_imm_int(&b, 4)));

      bool changed = agx_nir_opt_u8_absdiff_fp(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "u8 absdiff fp r8 load_agx");
      EXPECT_EQ(changed, mode == 0);
      if (mode == 0) {
         EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 8u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_f2u32), 2u);
         EXPECT_EQ(count_alu_op(b.shader, nir_op_iabs), 0u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, ForwardMergeLoadsChecksSignExtend)
{
   nir_builder b = make_compute_shader("forward-merge-sext");
   nir_def *ptr = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *cond = nir_ine_imm(&b, idx, 0);
   nir_def *va = load_push_word(&b, 0, 16);
   nir_def *vb = load_push_word(&b, 4, 16);

   nir_push_if(&b, cond);
   store_u32_agx(&b, va, ptr, idx);
   nir_push_else(&b, NULL);
   store_u32_agx(&b, vb, ptr, idx);
   nir_pop_if(&b, NULL);

   /* Load uses sign_extend=true while stores use sign_extend=false -> must not forward. */
   nir_def *reread = load_u32_agx(&b, ptr, idx);
   nir_intrinsic_set_sign_extend(nir_def_as_intrinsic(reread), true);
   store_u32_agx(&b, reread, out, idx);

   EXPECT_FALSE(agx_nir_opt_forward_merge_loads(b.shader));
   nir_validate_shader(b.shader, "forward merge sign_extend");
   EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, NarrowU8FaddTreeTransformsAndEvaluatesExact)
{
   nir_builder b = make_compute_shader("narrow-u8-fadd");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   const uint8_t vals[4] = {10, 200, 55, 255};
   nir_def *lds[4];
   nir_def *fsum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < 4; ++i) {
      lds[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, i)));
      nir_def *f = nir_u2f32(&b, lds[i]);
      fsum = (i == 0) ? f : nir_fadd(&b, fsum, f);
   }
   nir_intrinsic_instr *st = nir_store_global(&b, fsum, out);

   ASSERT_EQ(count_alu_op(b.shader, nir_op_u2f32), 4u);
   ASSERT_EQ(count_alu_op(b.shader, nir_op_fadd), 3u);
   EXPECT_TRUE(agx_nir_opt_narrow_u8_fadd_tree(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "narrow u8 fadd tree");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_u2f32), 0u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_i2f32), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_fadd), 0u);

   b.cursor = nir_before_impl(b.impl);
   for (unsigned i = 0; i < 4; ++i)
      nir_def_replace(lds[i], nir_imm_intN_t(&b, vals[i], 8));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   ASSERT_TRUE(nir_src_is_const(st->src[0]));
   EXPECT_FLOAT_EQ(nir_src_as_float(st->src[0]), 10.0f + 200.0f + 55.0f + 255.0f);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, FoldConstSelectAluEvaluatesExact)
{
   for (int cond_val : {0, 1}) {
      nir_builder b = make_compute_shader("fold-const-sel");
      nir_def *out = make_desc_base(&b, 4);
      nir_def *p = load_push_word(&b, 0, 16);
      nir_def *cond = nir_ine_imm(&b, p, 0);
      nir_def *sel = nir_bcsel(&b, cond, nir_imm_int(&b, 10), nir_imm_int(&b, 20));
      nir_def *res = nir_iadd(&b, sel, nir_imm_int(&b, 7));
      nir_intrinsic_instr *st = nir_store_global(&b, res, out);

      ASSERT_EQ(count_alu_op(b.shader, nir_op_iadd), 1u);
      EXPECT_TRUE(agx_nir_fold_const_select_alu(b.shader));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "fold const select alu");
      EXPECT_EQ(count_alu_op(b.shader, nir_op_iadd), 0u);

      b.cursor = nir_before_impl(b.impl);
      nir_def_replace(p, nir_imm_int(&b, cond_val));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dce);
      ASSERT_TRUE(nir_src_is_const(st->src[0]));
      EXPECT_EQ(nir_src_as_uint(st->src[0]), cond_val ? 17u : 27u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, FuseSelectsEvaluatesExactOnAllBooleanInputs)
{
   for (unsigned mask = 0; mask < 4; ++mask) {
      const bool av = mask & 1;
      const bool cv = (mask >> 1) & 1;
      nir_builder b = make_compute_shader("fuse-selects-eval");
      nir_def *out = make_desc_base(&b, 4);
      nir_def *pa = load_push_word(&b, 0, 16);
      nir_def *pc = load_push_word(&b, 4, 16);
      nir_def *a = nir_ine_imm(&b, pa, 0);
      nir_def *c = nir_ine_imm(&b, pc, 0);
      nir_def *r1 = nir_bcsel(&b, nir_ior(&b, a, c),
                              nir_bcsel(&b, a, nir_imm_int(&b, 11), nir_imm_int(&b, 22)),
                              nir_imm_int(&b, 33));
      nir_def *r2 = nir_bcsel(&b, a,
                              nir_bcsel(&b, a, nir_imm_int(&b, 44), nir_imm_int(&b, 55)),
                              nir_imm_int(&b, 66));
      nir_intrinsic_instr *st1 = nir_store_global(&b, r1, out);
      nir_intrinsic_instr *st2 = nir_store_global(&b, r2, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));

      EXPECT_TRUE(agx_nir_fuse_selects(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "fuse selects eval");

      b.cursor = nir_before_impl(b.impl);
      nir_def_replace(pa, nir_imm_int(&b, av ? 1 : 0));
      nir_def_replace(pc, nir_imm_int(&b, cv ? 1 : 0));
      NIR_PASS(_, b.shader, nir_opt_constant_folding);
      NIR_PASS(_, b.shader, nir_opt_dce);
      ASSERT_TRUE(nir_src_is_const(st1->src[0]));
      ASSERT_TRUE(nir_src_is_const(st2->src[0]));
      EXPECT_EQ(nir_src_as_uint(st1->src[0]), av ? 11u : (cv ? 22u : 33u));
      EXPECT_EQ(nir_src_as_uint(st2->src[0]), av ? 44u : 66u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, SmallWindowUnswitchExactThreeAndFour)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      /* mode 0: rad=2 (trip == 3, straight-line 3x, 0 inner loops)
       * mode 1: rad=4 (trip == 5, straight-line 4x + 1-iter remainder)
       * mode 2: rad=0 (trip == 1, scalar fallback)
       * mode 3: x0=INT32_MAX-2, bound=INT32_MAX (REL_LE wrap guard rejects exact-3) */
      nir_builder b = make_compute_shader("small-window-unswitch");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *rad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
      nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
      nir_def *xhi = nir_iadd(&b, x0, rad);
      nir_def *yhi = nir_iadd(&b, y0, rad);

      nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
      nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, y_var, y0, 1);
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, yex);

         nir_def *row_off = nir_imul(&b, y, stride);
         nir_store_var(&b, x_var, x0, 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, xex);

            nir_def *idx = nir_iadd(&b, row_off, x);
            nir_def *v = nir_load_agx(&b, 1, 8, base, idx,
                                      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                      .format = PIPE_FORMAT_R8_UINT);
            nir_store_var(&b, acc_var,
                          nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
         }
         nir_pop_loop(&b, inner);
         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
      }
      nir_pop_loop(&b, outer);
      nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
      for (unsigned r = 0; r < 4; ++r) {
         NIR_PASS(_, b.shader, nir_opt_copy_prop);
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_algebraic);
         NIR_PASS(_, b.shader, nir_opt_dead_cf);
         NIR_PASS(_, b.shader, nir_opt_dce);
      }
      nir_validate_shader(b.shader, "small window unswitch");

      b.cursor = nir_before_impl(b.impl);
      if (mode == 0) {
         nir_def_replace(rad, nir_imm_int(&b, 2));
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 1) {
         nir_def_replace(rad, nir_imm_int(&b, 4));
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 2) {
         nir_def_replace(rad, nir_imm_int(&b, 0));
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else {
         nir_def_replace(rad, nir_imm_int(&b, 2));
         nir_def_replace(x0, nir_imm_int(&b, INT32_MAX - 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      }
      for (unsigned r = 0; r < 6; ++r) {
         NIR_PASS(_, b.shader, nir_opt_copy_prop);
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_algebraic);
         NIR_PASS(_, b.shader, nir_opt_dead_cf);
         NIR_PASS(_, b.shader, nir_opt_dce);
      }
      nir_validate_shader(b.shader, "small window unswitch specialized");

      /* Compute maximum loop nesting depth and loop count after specialization. */
      unsigned loops = 0, max_depth = 0;
      nir_foreach_block(block, b.impl) {
         unsigned depth = 0;
         for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent)
            if (n->type == nir_cf_node_loop)
               depth++;
         if (depth > max_depth)
            max_depth = depth;
         if (block->cf_node.parent->type == nir_cf_node_loop &&
             block == nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent)))
            loops++;
      }

      if (mode == 0) {
         /* Exact 3x3 window: both inner and outer loops are completely peeled
          * into 9 straight-line loads with zero remaining loops. */
         EXPECT_EQ(max_depth, 0u);
         EXPECT_EQ(loops, 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 9u);
      } else if (mode == 1) {
         /* 5-tap: 4 straight-line loads + 1 in compact remainder loop. */
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 5u);
      } else if (mode == 2) {
         /* 1-tap: scalar fallback outer + inner loop. */
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
      } else {
         /* bound == INT32_MAX: exact-3 no-wrap guard rejects straight-line removal. */
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, SmallWindowUnswitchSkipsWide32BitLoop)
{
   nir_builder b = make_compute_shader("small-window-skip-32bit");
   nir_def *base = make_desc_base(&b, 0);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
   nir_def *rad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
   nir_def *xhi = nir_iadd(&b, x0, rad);
   nir_def *yhi = nir_iadd(&b, y0, rad);

   nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
   nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, y_var, y0, 1);
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *y = nir_load_var(&b, y_var);
      nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, yex);

      nir_def *row_off = nir_imul(&b, y, stride);
      nir_store_var(&b, x_var, x0, 1);

      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, x_var);
         nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, xex);

         nir_def *idx = nir_iadd(&b, row_off, x);
         nir_def *v = nir_load_agx(&b, 1, 32, base, idx,
                                   .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                   .format = PIPE_FORMAT_R32_UINT);
         nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), v), 1);
         nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
      }
      nir_pop_loop(&b, inner);
      nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
   }
   nir_pop_loop(&b, outer);
   nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
   nir_validate_shader(b.shader, "small window skip 32bit");

   /* Standard 2-arm unswitch only (main 8x + scalar tail = 5 loops total). */
   unsigned loops = 0;
   nir_foreach_block(block, b.impl) {
      if (block->cf_node.parent->type == nir_cf_node_loop &&
          block == nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent)))
         loops++;
   }
   EXPECT_EQ(loops, 5u);
   ralloc_free(b.shader);
}


static void
count_loop_shape(nir_function_impl *impl, unsigned *out_loops,
                 unsigned *out_max_depth)
{
   unsigned loops = 0, max_depth = 0;
   nir_foreach_block(block, impl) {
      unsigned depth = 0;
      for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent)
         if (n->type == nir_cf_node_loop)
            depth++;
      if (depth > max_depth)
         max_depth = depth;
      if (block->cf_node.parent->type == nir_cf_node_loop &&
          block == nir_loop_first_block(nir_cf_node_as_loop(block->cf_node.parent)))
         loops++;
   }
   *out_loops = loops;
   *out_max_depth = max_depth;
}

static void
fold_after_specialize(nir_shader *shader, const char *when)
{
   for (unsigned r = 0; r < 6; ++r) {
      NIR_PASS(_, shader, nir_opt_copy_prop);
      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_algebraic);
      NIR_PASS(_, shader, nir_opt_dead_cf);
      NIR_PASS(_, shader, nir_opt_dce);
   }
   nir_validate_shader(shader, when);
}

TEST(AGX3VisionOpts, SmallWindowUnswitchDecreasing)
{
   for (unsigned mode = 0; mode < 5; ++mode) {
      /* mode 0: strict > (REL_GT), x0=10, xlo=7 (trip == 3 -> exact-3)
       * mode 1: strict > (REL_GT), x0=10, xlo=5 (trip == 5 -> 4+1)
       * mode 2: strict > (REL_GT), x0=10, xlo=9 (trip == 1 -> scalar)
       * mode 3: inclusive >= (REL_GE), x0=10, xlo=8 (trip == 3 -> exact-3)
       * mode 4: inclusive >= (REL_GE), x0=INT32_MIN+2, xlo=INT32_MIN (wrap guard) */
      const bool inclusive = (mode >= 3);
      nir_builder b = make_compute_shader("small-window-decreasing");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *span = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
      nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
      nir_def *xlo = nir_isub(&b, x0, span);
      nir_def *yhi = nir_iadd(&b, y0, span);

      nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
      nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, y_var, y0, 1);
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, yex);

         nir_def *row_off = nir_imul(&b, y, stride);
         nir_store_var(&b, x_var, x0, 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_def *exit_cond = inclusive ? nir_ilt(&b, x, xlo)
                                           : nir_ige(&b, xlo, x);
            nir_if *xex = nir_push_if(&b, exit_cond);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, xex);

            nir_def *idx = nir_iadd(&b, row_off, x);
            nir_def *v = nir_load_agx(&b, 1, 8, base, idx,
                                      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                      .format = PIPE_FORMAT_R8_UINT);
            nir_store_var(&b, acc_var,
                          nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, -1), 1);
         }
         nir_pop_loop(&b, inner);
         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
      }
      nir_pop_loop(&b, outer);
      nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
      fold_after_specialize(b.shader, "small window decreasing");

      b.cursor = nir_before_impl(b.impl);
      if (mode == 0) {
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(span, nir_imm_int(&b, 3));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 1) {
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(span, nir_imm_int(&b, 5));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 2) {
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(span, nir_imm_int(&b, 1));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 3) {
         nir_def_replace(x0, nir_imm_int(&b, 10));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else {
         nir_def_replace(x0, nir_imm_int(&b, INT32_MIN + 2));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      }
      fold_after_specialize(b.shader, "small window decreasing specialized");

      unsigned loops = 0, max_depth = 0;
      count_loop_shape(b.impl, &loops, &max_depth);
      if (mode == 0) {
         /* Inner trip == 3 (exclusive span=3), outer trip == 4 (inclusive span=3):
          * inner peeled straight-line, outer remains a depth-1 loop. */
         EXPECT_EQ(max_depth, 1u);
         EXPECT_GE(count_intrinsics(b.shader, nir_intrinsic_load_agx), 3u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx) % 3u, 0u);
      } else if (mode == 3) {
         /* Exact 3x3 (inclusive span=2 on both axes): both loops peeled. */
         EXPECT_EQ(max_depth, 0u);
         EXPECT_EQ(loops, 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 9u);
      } else if (mode == 1) {
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 5u);
      } else {
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, SmallWindowUnswitchUnsigned)
{
   for (unsigned mode = 0; mode < 6; ++mode) {
      /* mode 0: unsigned <= (REL_LE), x0=0x80000000u, span=2 (trip == 3 -> exact-3)
       * mode 1: unsigned <= (REL_LE), x0=0x80000000u, span=4 (trip == 5 -> 4+1)
       * mode 2: unsigned <= (REL_LE), x0=UINT32_MAX-2, span=2 (wrap guard)
       * mode 3: unsigned >= (REL_GE), x0=0x80000005u, span=2 (trip == 3 -> exact-3)
       * mode 4: unsigned >= (REL_GE), x0=2u, span=2 (bound==0 wrap guard)
       * mode 5: unsigned <= (REL_LE), x0=0x80000000u, span=0 (trip == 1 -> scalar) */
      const bool dec = (mode == 3 || mode == 4);
      nir_builder b = make_compute_shader("small-window-unsigned");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *span = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
      nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
      nir_def *xbound = dec ? nir_isub(&b, x0, span) : nir_iadd(&b, x0, span);
      nir_def *yhi = nir_iadd(&b, y0, span);

      nir_variable *y_var = nir_local_variable_create(b.impl, glsl_uint_type(), "y");
      nir_variable *x_var = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, y_var, y0, 1);
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_if *yex = nir_push_if(&b, nir_ult(&b, yhi, y));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, yex);

         nir_def *row_off = nir_imul(&b, y, stride);
         nir_store_var(&b, x_var, x0, 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_def *exit_cond = dec ? nir_ult(&b, x, xbound)
                                     : nir_ult(&b, xbound, x);
            nir_if *xex = nir_push_if(&b, exit_cond);
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, xex);

            nir_def *idx = nir_iadd(&b, row_off, x);
            nir_def *v = nir_load_agx(&b, 1, 8, base, idx,
                                      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                      .format = PIPE_FORMAT_R8_UINT);
            nir_store_var(&b, acc_var,
                          nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, dec ? -1 : 1), 1);
         }
         nir_pop_loop(&b, inner);
         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
      }
      nir_pop_loop(&b, outer);
      nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
      fold_after_specialize(b.shader, "small window unsigned");

      b.cursor = nir_before_impl(b.impl);
      if (mode == 0) {
         nir_def_replace(x0, nir_imm_int(&b, (int)0x80000000u));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 1) {
         nir_def_replace(x0, nir_imm_int(&b, (int)0x80000000u));
         nir_def_replace(span, nir_imm_int(&b, 4));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 2) {
         nir_def_replace(x0, nir_imm_int(&b, (int)(UINT32_MAX - 2u)));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 3) {
         nir_def_replace(x0, nir_imm_int(&b, (int)0x80000005u));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else if (mode == 4) {
         nir_def_replace(x0, nir_imm_int(&b, 2));
         nir_def_replace(span, nir_imm_int(&b, 2));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      } else {
         nir_def_replace(x0, nir_imm_int(&b, (int)0x80000000u));
         nir_def_replace(span, nir_imm_int(&b, 0));
         nir_def_replace(y0, nir_imm_int(&b, 0));
      }
      fold_after_specialize(b.shader, "small window unsigned specialized");

      unsigned loops = 0, max_depth = 0;
      count_loop_shape(b.impl, &loops, &max_depth);
      if (mode == 0 || mode == 3) {
         EXPECT_EQ(max_depth, 0u);
         EXPECT_EQ(loops, 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 9u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_store_global), 1u);
      } else if (mode == 1) {
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 5u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_store_global), 1u);
      } else if (mode == 5) {
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_store_global), 1u);
      } else if (mode == 2) {
         /* bound == UINT32_MAX: exact-3 unsigned no-wrap guard rejects peeling. */
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
      } else {
         /* bound == 0u (REL_GE): exact-3 unsigned no-wrap guard sends to the
          * unchanged copy, where nir_opt_algebraic folds ult(x, 0) -> false. */
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 0u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, SmallWindowUnswitchExactThreeLiveOutIV)
{
   nir_builder b = make_compute_shader("small-window-live-out-iv");
   nir_def *base = make_desc_base(&b, 0);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *out_iv = make_desc_base(&b, 16);
   nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
   nir_def *rad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
   nir_def *xhi = nir_iadd(&b, x0, rad);
   nir_def *yhi = nir_iadd(&b, y0, rad);

   nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
   nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, y_var, y0, 1);
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *y = nir_load_var(&b, y_var);
      nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, yex);

      nir_def *row_off = nir_imul(&b, y, stride);
      nir_store_var(&b, x_var, x0, 1);

      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, x_var);
         nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, xex);

         nir_def *idx = nir_iadd(&b, row_off, x);
         nir_def *v = nir_load_agx(&b, 1, 8, base, idx,
                                   .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                   .format = PIPE_FORMAT_R8_UINT);
         nir_store_var(&b, acc_var,
                       nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
         nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
      }
      nir_pop_loop(&b, inner);

      /* Read the inner induction variable after the loop exits (should equal
       * x0 + 3 on the exact-3 path because of the final exiting header run). */
      nir_store_agx(&b, nir_load_var(&b, x_var), out_iv, y,
                    .access = ACCESS_NON_READABLE,
                    .format = PIPE_FORMAT_R32_UINT);
      nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
   }
   nir_pop_loop(&b, outer);
   nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_dce);
   EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
   fold_after_specialize(b.shader, "small window live-out iv");

   b.cursor = nir_before_impl(b.impl);
   nir_def_replace(x0, nir_imm_int(&b, 10));
   nir_def_replace(rad, nir_imm_int(&b, 2));
   nir_def_replace(y0, nir_imm_int(&b, 0));
   fold_after_specialize(b.shader, "small window live-out iv specialized");

   unsigned loops = 0, max_depth = 0;
   count_loop_shape(b.impl, &loops, &max_depth);
   EXPECT_EQ(max_depth, 0u);
   EXPECT_EQ(loops, 0u);

   unsigned iv_stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_agx)
            continue;
         ASSERT_TRUE(nir_src_is_const(intr->src[0]));
         EXPECT_EQ(nir_src_as_uint(intr->src[0]), 13u);
         iv_stores++;
      }
   }
   EXPECT_GE(iv_stores, 1u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, SmallWindowUnswitchInnerStore)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      /* mode 0: rad=2 (trip == 3 -> exact 3 stores, exiting header runs no 4th store)
       * mode 1: rad=4 (trip == 5 -> 4 peeled stores + 1 in remainder loop) */
      nir_builder b = make_compute_shader("small-window-inner-store");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *dst = make_desc_base(&b, 8);
      nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *rad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
      nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);
      nir_def *xhi = nir_iadd(&b, x0, rad);
      nir_def *yhi = nir_iadd(&b, y0, rad);

      nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
      nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
      nir_store_var(&b, y_var, y0, 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, yex);

         nir_def *row_off = nir_imul(&b, y, stride);
         nir_store_var(&b, x_var, x0, 1);

         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, xex);

            nir_def *idx = nir_iadd(&b, row_off, x);
            nir_def *v = nir_load_agx(&b, 1, 8, base, idx,
                                      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                      .format = PIPE_FORMAT_R8_UINT);
            nir_store_agx(&b, v, dst, idx,
                          .access = ACCESS_NON_READABLE,
                          .format = PIPE_FORMAT_R8_UINT);
            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
         }
         nir_pop_loop(&b, inner);
         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
      }
      nir_pop_loop(&b, outer);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
      fold_after_specialize(b.shader, "small window inner store");

      b.cursor = nir_before_impl(b.impl);
      nir_def_replace(x0, nir_imm_int(&b, 10));
      nir_def_replace(rad, nir_imm_int(&b, mode == 0 ? 2 : 4));
      nir_def_replace(y0, nir_imm_int(&b, 0));
      fold_after_specialize(b.shader, "small window inner store specialized");

      unsigned loops = 0, max_depth = 0;
      count_loop_shape(b.impl, &loops, &max_depth);
      const unsigned n_loads = count_intrinsics(b.shader, nir_intrinsic_load_agx);
      const unsigned n_stores = count_intrinsics(b.shader, nir_intrinsic_store_agx);
      if (mode == 0) {
         EXPECT_EQ(max_depth, 0u);
         EXPECT_EQ(loops, 0u);
         EXPECT_EQ(n_stores, 9u);
         EXPECT_EQ(n_loads, 9u);
      } else {
         EXPECT_EQ(max_depth, 2u);
         EXPECT_EQ(loops, 2u);
         EXPECT_EQ(n_loads, 5u);
         EXPECT_EQ(n_stores, 5u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, FoldW8WordUnpackThreeComponentsAGX3B)
{
   nir_builder b = make_compute_shader("fold-w8-word-unpack-3comp");
   nir_def *base = make_desc_base(&b, 0);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *v = nir_load_agx(&b, 3, 8, base, gid,
                             .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                             .format = PIPE_FORMAT_R8_UINT);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, nir_channel(&b, v, 0)),
                                        nir_u2u32(&b, nir_channel(&b, v, 1))),
                           nir_u2u32(&b, nir_channel(&b, v, 2)));
   nir_store_agx(&b, sum, out, gid, .access = ACCESS_NON_READABLE,
                 .format = PIPE_FORMAT_R32_UINT);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17P;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.no_preamble = true;
   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   EXPECT_EQ(part.info.scratch_size, 0u);
   EXPECT_EQ(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, SameBlockStoreLoadForward)
{
   for (unsigned mode = 0; mode < 8; ++mode) {
      /* mode 0: same-block store_agx -> matching load_agx forwards value
       * mode 1: intervening store_agx to another index blocks forwarding
       * mode 2: ACCESS_COHERENT blocks forwarding
       * mode 3: intervening barrier blocks forwarding
       * mode 4: intervening global atomic blocks forwarding
       * mode 5: mismatched SIGN_EXTEND blocks forwarding
       * mode 6: mismatched BASE shift blocks forwarding
       * mode 7: converting format (R16_UNORM with 16-bit value) blocks forwarding */
      nir_builder b = make_compute_shader("same-block-store-load-fwd");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *val32 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);

      const bool unorm = mode == 7;
      enum pipe_format fmt = unorm ? PIPE_FORMAT_R16_UNORM : PIPE_FORMAT_R32_UINT;
      unsigned bits = unorm ? 16u : 32u;
      nir_def *val = unorm ? nir_u2u16(&b, val32) : val32;
      gl_access_qualifier acc = mode == 2 ? ACCESS_COHERENT : (gl_access_qualifier)0;

      nir_store_agx(&b, val, base, idx, .access = acc, .base = 0,
                    .format = fmt, .sign_extend = false);
      if (mode == 1) {
         nir_store_agx(&b, nir_imm_int(&b, 7), base, nir_iadd_imm(&b, idx, 1),
                       .access = (gl_access_qualifier)0, .format = PIPE_FORMAT_R32_UINT);
      } else if (mode == 3) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_DEVICE,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_ssbo);
      } else if (mode == 4) {
         nir_global_atomic(&b, 32, base, nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
      }
      nir_def *ld = nir_load_agx(&b, 1, bits, base, idx, .access = acc,
                                 .base = mode == 6 ? 2 : 0,
                                 .format = fmt,
                                 .sign_extend = mode == 5);
      nir_def *res = unorm ? nir_u2u32(&b, ld) : nir_iadd_imm(&b, ld, 1);
      nir_store_global(&b, res, out, .align_mul = 4);

      bool progress = agx_nir_opt_forward_merge_loads(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "same block store load fwd");

      if (mode == 0) {
         EXPECT_TRUE(progress);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 0u);
      } else {
         EXPECT_FALSE(progress);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 1u);
      }
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, Exact3x3OuterPeelAndGuards)
{
   for (unsigned mode = 0; mode < 7; ++mode) {
      /* mode 0: 3x6 window (inner == 3, outer == 6) -> inner peeled, outer stays loop
       * mode 1: 3x3 with two inner loops -> outer stays loop (count_nested_loops guard)
       * mode 2: 3x3 with barrier in outer body -> outer stays loop (outer_peelable guard)
       * mode 3: 3x2 window (inner == 3, outer == 2) -> inner peeled, outer stays loop
       * mode 4: 3x4 window (inner == 3, outer == 4) -> inner peeled, outer stays loop
       * mode 5: 3x3 with outer REL_LE bound at INT32_MAX -> no-wrap guard keeps outer loop
       * mode 6: exact 3x3 window -> both outer and inner peel completely (9 loads, 0 loops) */
      nir_builder b = make_compute_shader("exact-3x3-outer-guards");
      nir_def *base = make_desc_base(&b, 0);
      nir_def *out = make_desc_base(&b, 8);
      nir_def *x0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 20);
      nir_def *y0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 20);
      nir_def *xrad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 20);
      nir_def *yrad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 20);
      nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16), .range = 20);
      nir_def *xhi = nir_iadd(&b, x0, xrad);
      nir_def *yhi = nir_iadd(&b, y0, yrad);

      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_variable *y_var = nir_local_variable_create(b.impl, glsl_int_type(), "y");
      nir_variable *x_var = nir_local_variable_create(b.impl, glsl_int_type(), "x");
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, y_var, y0, 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *y = nir_load_var(&b, y_var);
         nir_if *yex = nir_push_if(&b, nir_ilt(&b, yhi, y));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, yex);

         nir_def *row_off = nir_imul(&b, y, stride);
         nir_store_var(&b, x_var, x0, 1);
         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *x = nir_load_var(&b, x_var);
            nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, xex);

            nir_def *v = nir_load_agx(&b, 1, 8, base, nir_iadd(&b, row_off, x),
                                      .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                      .format = PIPE_FORMAT_R8_UINT);
            nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
            nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
         }
         nir_pop_loop(&b, inner);

         if (mode == 1) {
            nir_store_var(&b, x_var, x0, 1);
            nir_loop *inner2 = nir_push_loop(&b);
            {
               nir_def *x = nir_load_var(&b, x_var);
               nir_if *xex = nir_push_if(&b, nir_ilt(&b, xhi, x));
               nir_jump(&b, nir_jump_break);
               nir_pop_if(&b, xex);

               nir_def *v = nir_load_agx(&b, 1, 8, base, nir_iadd(&b, row_off, x),
                                         .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                         .format = PIPE_FORMAT_R8_UINT);
               nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), nir_u2u32(&b, v)), 1);
               nir_store_var(&b, x_var, nir_iadd_imm(&b, x, 1), 1);
            }
            nir_pop_loop(&b, inner2);
         } else if (mode == 2) {
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
         }
         nir_store_var(&b, y_var, nir_iadd_imm(&b, y, 1), 1);
      }
      nir_pop_loop(&b, outer);
      nir_store_global(&b, nir_load_var(&b, acc_var), out, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
      EXPECT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 96, NULL));
      fold_after_specialize(b.shader, "exact 3x3 outer guards");

      b.cursor = nir_before_impl(b.impl);
      nir_def_replace(x0, nir_imm_int(&b, 10));
      nir_def_replace(xrad, nir_imm_int(&b, 2));
      const int y0_val = mode == 5 ? (INT32_MAX - 2) : 0;
      int yrad_val = 2;
      if (mode == 0)
         yrad_val = 5;
      else if (mode == 3)
         yrad_val = 1;
      else if (mode == 4)
         yrad_val = 3;
      nir_def_replace(y0, nir_imm_int(&b, y0_val));
      nir_def_replace(yrad, nir_imm_int(&b, yrad_val));
      fold_after_specialize(b.shader, "exact 3x3 outer guards specialized");

      unsigned loops = 0, max_depth = 0;
      count_loop_shape(b.impl, &loops, &max_depth);
      if (mode == 6) {
         EXPECT_EQ(max_depth, 0u);
         EXPECT_EQ(loops, 0u);
         EXPECT_EQ(count_intrinsics(b.shader, nir_intrinsic_load_agx), 9u);
      } else {
         EXPECT_GE(max_depth, 1u);
         EXPECT_GE(count_intrinsics(b.shader, nir_intrinsic_load_agx), 3u);
      }
      ralloc_free(b.shader);
   }
}


static unsigned
compute_loads_before_first_use(enum agx_chip chip, unsigned extra_live_32,
                               bool allocate = false)
{
   void *mem = ralloc_context(NULL);
   struct agx_shader_key key = {};
   key.dev.encoding = agx_chip_isa_encoding(chip);
   key.dev.chip = chip;

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, agx_shader_info);
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   body->loop_header = true;
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(latch, body);
   agx_block_add_successor(body, exit);

   agx_index base = agx_uniform(4, AGX_SIZE_64);
   agx_index off = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index acc = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index held[AGX3B_NUM_REGS / 2];
   assert(extra_live_32 <= ARRAY_SIZE(held));
   for (unsigned i = 0; i < extra_live_32; ++i)
      held[i] = agx_mov_imm(b, 32, 100 + i);

   /* Emit 8 independent device_loads in pressure order (load, immediate use). */
   b->cursor = agx_after_block(body);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index addr_off = agx_iadd(b, off, agx_immediate(i * 4), 0);
      agx_index val = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ld = agx_device_load_to(
         b, val, base, addr_off, AGX_FORMAT_I32, 0x1, 0, 0);
      ld->memory_can_reorder = true;
      acc = agx_fadd(b, acc, val);
   }
   for (unsigned i = 0; i < extra_live_32; ++i)
      acc = agx_iadd(b, acc, held[i], 0);
   agx_device_store(b, acc, agx_uniform(8, AGX_SIZE_64), off, AGX_FORMAT_I32,
                    0x1, 0, 0);

   agx_ilp_schedule(b->shader);

   if (allocate) {
      agx_ra(b->shader);
      EXPECT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(b->shader->scratch_size_B, 0u);
      EXPECT_EQ(agx_occupancy_for_register_count(b->shader->max_reg + 1)
                   .max_threads, 1024u);
   }
   unsigned loads_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         if (allocate)
            EXPECT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         ++loads_before_first_fadd;
      }
   }
   ralloc_free(mem);
   return loads_before_first_fadd;
}

TEST(AGX3VisionOpts, Agx3bComputeDeviceLoadIlpWideWindow)
{
   EXPECT_EQ(compute_loads_before_first_use(AGX_CHIP_G17P, 0), 8u);
   EXPECT_EQ(compute_loads_before_first_use(AGX_CHIP_G17P, AGX3B_NUM_REGS / 2),
             1u);
   /* M5 compute loops with occupancy headroom also take the wide window,
    * while falling back when headroom inside the occupancy step is exhausted. */
   EXPECT_EQ(compute_loads_before_first_use(AGX_CHIP_G17S, 0), 8u);
   EXPECT_LE(compute_loads_before_first_use(AGX_CHIP_G17S, 45), 4u);
}

TEST(AGX3VisionOpts, Agx3bDeviceLoadWindowAfterRegisterAllocation)
{
   /* Holding one more 32-bit value across the same eight loads leaves room
    * for six ahead of the first use. Check both allocated schedules, including
    * their scratch usage and register-count tier. */
   EXPECT_EQ(compute_loads_before_first_use(AGX_CHIP_G16G, 38, true), 8u);
   EXPECT_EQ(compute_loads_before_first_use(AGX_CHIP_G16G, 39, true), 6u);
}

TEST(AGX3VisionOpts, Top2MinPositiveAndNegative)
{
   /* Positive: classic argmin2 recurrence initialized with init(b1) <= init(b2)
    * collapses bit-exactly to b1' = min(d, b1), b2' = min(max(d, b1), b2).
    * Negative: violated invariant init(b1) > init(b2) must not transform. */
   for (int neg = 0; neg < 2; ++neg) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, neg ? "top2_neg" : "top2_pos");
      b.shader->info.workgroup_size[0] = 32;
      nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
      nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);

      nir_variable *vi = nir_local_variable_create(b.impl, glsl_int_type(), "i");
      nir_variable *vb1 = nir_local_variable_create(b.impl, glsl_int_type(), "b1");
      nir_variable *vb2 = nir_local_variable_create(b.impl, glsl_int_type(), "b2");
      nir_variable *vidx = nir_local_variable_create(b.impl, glsl_int_type(), "idx");
      nir_store_var(&b, vi, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, vb1, nir_imm_int(&b, neg ? 100 : INT32_MAX), 1);
      nir_store_var(&b, vb2, nir_imm_int(&b, neg ? 50 : INT32_MAX), 1);
      nir_store_var(&b, vidx, nir_imm_int(&b, -1), 1);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, vi);
         nir_push_if(&b, nir_ige(&b, i, n));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *d = nir_load_global(
            &b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2))),
            .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
         nir_def *b1 = nir_load_var(&b, vb1);
         nir_def *b2 = nir_load_var(&b, vb2);
         nir_push_if(&b, nir_ilt(&b, d, b1));
         {
            nir_store_var(&b, vb2, b1, 1);
            nir_store_var(&b, vb1, d, 1);
            nir_store_var(&b, vidx, i, 1);
         }
         nir_push_else(&b, NULL);
         {
            nir_push_if(&b, nir_ilt(&b, d, b2));
            nir_store_var(&b, vb2, d, 1);
            nir_pop_if(&b, NULL);
         }
         nir_pop_if(&b, NULL);
         nir_store_var(&b, vi, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_store_global(
         &b, nir_vec3(&b, nir_load_var(&b, vb1), nir_load_var(&b, vb2), nir_load_var(&b, vidx)),
         base, .write_mask = 7);
      nir_lower_vars_to_ssa(b.shader);
      nir_opt_peephole_select_options ps_opts = {};
      ps_opts.limit = 16;
      ps_opts.indirect_load_ok = true;
      ps_opts.expensive_alu_ok = true;
      nir_opt_peephole_select(b.shader, &ps_opts);
      nir_opt_algebraic(b.shader);
      nir_opt_dce(b.shader);

      bool changed = agx_nir_opt_top2_min(b.shader);
      nir_validate_shader(b.shader, "top2_min");
      if (neg)
         EXPECT_FALSE(changed);
      else
         EXPECT_TRUE(changed);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, Top2MinNestedOuterIfFormD)
{
   /* Nested `if (d < b2) { if (d < b1) { b2 = b1; b1 = d; idx = i; } else b2 = d; }`
    * lowers via peephole_select + algebraic to `b1' = (d < min(b1, b2)) ? d : b1`,
    * `b2' = (d < b2) ? max(d, b1) : b2`, which collapses cleanly with b1 <= b2. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "top2_nested_form_d");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);

   nir_variable *vi = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_variable *vb1 = nir_local_variable_create(b.impl, glsl_int_type(), "b1");
   nir_variable *vb2 = nir_local_variable_create(b.impl, glsl_int_type(), "b2");
   nir_variable *vidx = nir_local_variable_create(b.impl, glsl_int_type(), "idx");
   nir_store_var(&b, vi, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, vb1, nir_imm_int(&b, INT32_MAX), 1);
   nir_store_var(&b, vb2, nir_imm_int(&b, INT32_MAX), 1);
   nir_store_var(&b, vidx, nir_imm_int(&b, -1), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, vi);
      nir_push_if(&b, nir_ige(&b, i, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *d = nir_load_global(
         &b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, i, 2))),
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
      nir_def *b1 = nir_load_var(&b, vb1);
      nir_def *b2 = nir_load_var(&b, vb2);
      nir_push_if(&b, nir_ilt(&b, d, b2));
      {
         nir_push_if(&b, nir_ilt(&b, d, b1));
         {
            nir_store_var(&b, vb2, b1, 1);
            nir_store_var(&b, vb1, d, 1);
            nir_store_var(&b, vidx, i, 1);
         }
         nir_push_else(&b, NULL);
         {
            nir_store_var(&b, vb2, d, 1);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, vi, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(
      &b, nir_vec3(&b, nir_load_var(&b, vb1), nir_load_var(&b, vb2), nir_load_var(&b, vidx)),
      base, .write_mask = 7);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_peephole_select_options ps_opts = {};
   ps_opts.limit = 16;
   ps_opts.indirect_load_ok = true;
   ps_opts.expensive_alu_ok = true;
   for (int iter = 0; iter < 4; ++iter) {
      nir_opt_peephole_select(b.shader, &ps_opts);
      nir_opt_copy_prop(b.shader);
      nir_opt_cse(b.shader);
      nir_opt_algebraic(b.shader);
      nir_opt_dce(b.shader);
   }

   EXPECT_TRUE(agx_nir_opt_top2_min(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "top2_min_form_d");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imin), 2u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 1u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, Top2MinLoopInvariantCandidate)
{
   /* When the candidate value `d` is defined outside the loop (e.g. a
    * loop-invariant load or constant), inserting the rewritten comparisons
    * after `d`'s defining instruction would place uses of the loop-header
    * phis `b1` and `b2` before the loop header. They must instead be emitted
    * after the header phis. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "top2_invariant_d");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 16);

   nir_variable *vi = nir_local_variable_create(b.impl, glsl_int_type(), "i");
   nir_variable *vb1 = nir_local_variable_create(b.impl, glsl_int_type(), "b1");
   nir_variable *vb2 = nir_local_variable_create(b.impl, glsl_int_type(), "b2");
   nir_variable *vidx = nir_local_variable_create(b.impl, glsl_int_type(), "idx");
   nir_store_var(&b, vi, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, vb1, nir_imm_int(&b, INT32_MAX), 1);
   nir_store_var(&b, vb2, nir_imm_int(&b, INT32_MAX), 1);
   nir_store_var(&b, vidx, nir_imm_int(&b, -1), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, vi);
      nir_push_if(&b, nir_ige(&b, i, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *b1 = nir_load_var(&b, vb1);
      nir_def *b2 = nir_load_var(&b, vb2);
      nir_push_if(&b, nir_ilt(&b, d, b1));
      {
         nir_store_var(&b, vb2, b1, 1);
         nir_store_var(&b, vb1, d, 1);
         nir_store_var(&b, vidx, i, 1);
      }
      nir_push_else(&b, NULL);
      {
         nir_push_if(&b, nir_ilt(&b, d, b2));
         nir_store_var(&b, vb2, d, 1);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, vi, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(
      &b, nir_vec3(&b, nir_load_var(&b, vb1), nir_load_var(&b, vb2), nir_load_var(&b, vidx)),
      base, .write_mask = 7);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_peephole_select_options ps_opts = {};
   ps_opts.limit = 16;
   ps_opts.indirect_load_ok = true;
   ps_opts.expensive_alu_ok = true;
   nir_opt_peephole_select(b.shader, &ps_opts);
   nir_opt_algebraic(b.shader);
   nir_opt_dce(b.shader);

   EXPECT_TRUE(agx_nir_opt_top2_min(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "top2_min_invariant_d");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_bcsel), 1u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imin), 2u);
   EXPECT_EQ(count_alu_op(b.shader, nir_op_imax), 1u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, Top2MinRejectsNonScalarCondition)
{
   /* A multi-component comparison consumed via a non-zero swizzle must not be
    * matched and rewritten with a 1-component `lt1`. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "top2_non_scalar_cond");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
   nir_def *init_max = nir_imm_int(&b, INT32_MAX);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *hdr = nir_loop_first_block(loop);

   nir_phi_instr *phi_i = nir_phi_instr_create(b.shader);
   nir_phi_instr *phi_b1 = nir_phi_instr_create(b.shader);
   nir_phi_instr *phi_b2 = nir_phi_instr_create(b.shader);
   nir_def_init(&phi_i->instr, &phi_i->def, 1, 32);
   nir_def_init(&phi_b1->instr, &phi_b1->def, 1, 32);
   nir_def_init(&phi_b2->instr, &phi_b2->def, 1, 32);
   nir_phi_instr_add_src(phi_i, pre, zero);
   nir_phi_instr_add_src(phi_b1, pre, init_max);
   nir_phi_instr_add_src(phi_b2, pre, init_max);
   nir_builder_instr_insert(&b, &phi_i->instr);
   nir_builder_instr_insert(&b, &phi_b1->instr);
   nir_builder_instr_insert(&b, &phi_b2->instr);

   nir_push_if(&b, nir_ige(&b, &phi_i->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *d = nir_load_global(
      &b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, nir_ishl_imm(&b, &phi_i->def, 2))),
      .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));

   /* 2-component ilt with scalar sources (broadcasted across both lanes),
    * consumed through component 1 in b1_next. */
   nir_alu_instr *lt_vec = nir_alu_instr_create(b.shader, nir_op_ilt);
   nir_def_init(&lt_vec->instr, &lt_vec->def, 2, 1);
   lt_vec->src[0].src = nir_src_for_ssa(d);
   lt_vec->src[0].swizzle[1] = 0;
   lt_vec->src[1].src = nir_src_for_ssa(&phi_b1->def);
   lt_vec->src[1].swizzle[1] = 0;
   nir_builder_instr_insert(&b, &lt_vec->instr);

   nir_alu_instr *b1_next = nir_alu_instr_create(b.shader, nir_op_bcsel);
   nir_def_init(&b1_next->instr, &b1_next->def, 1, 32);
   b1_next->src[0].src = nir_src_for_ssa(&lt_vec->def);
   b1_next->src[0].swizzle[0] = 1;
   b1_next->src[1].src = nir_src_for_ssa(d);
   b1_next->src[2].src = nir_src_for_ssa(&phi_b1->def);
   nir_builder_instr_insert(&b, &b1_next->instr);

   nir_def *b2_next = nir_bcsel(&b, nir_ilt(&b, d, &phi_b2->def),
                                nir_imax(&b, d, &phi_b1->def), &phi_b2->def);
   nir_def *i_next = nir_iadd_imm(&b, &phi_i->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_instr_remove(&phi_i->instr);
   nir_instr_remove(&phi_b1->instr);
   nir_instr_remove(&phi_b2->instr);
   nir_phi_instr_add_src(phi_i, latch, i_next);
   nir_phi_instr_add_src(phi_b1, latch, &b1_next->def);
   nir_phi_instr_add_src(phi_b2, latch, b2_next);
   nir_instr_insert(nir_before_block(hdr), &phi_i->instr);
   nir_instr_insert(nir_before_block(hdr), &phi_b1->instr);
   nir_instr_insert(nir_before_block(hdr), &phi_b2->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &phi_b1->def, &phi_b2->def), base, .write_mask = 3);
   nir_validate_shader(b.shader, "before_top2_non_scalar");

   EXPECT_FALSE(agx_nir_opt_top2_min(b.shader));
   nir_validate_shader(b.shader, "after_top2_non_scalar");
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, SharedIndexSortNegativeNonSort)
{
   /* A non-sort compute shader must remain untouched by agx_nir_opt_shared_index_sort. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                                  "shared_sort_neg");
   b.shader->info.workgroup_size[0] = 32;
   nir_def *addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *out = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8), .range = 16);
   nir_def *v = nir_load_global(&b, 1, 32, addr);
   nir_store_global(&b, v, out, .write_mask = 1);
   nir_lower_vars_to_ssa(b.shader);

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(b.shader));
   nir_validate_shader(b.shader, "shared_index_sort_neg");
   ralloc_free(b.shader);
}

enum shared_sort_j_guard_mode {
   SHARED_SORT_J_GUARD_NONE,
   SHARED_SORT_J_GUARD_VALID_NE0,
   SHARED_SORT_J_GUARD_VALID_K_GE2,
   SHARED_SORT_J_GUARD_ARBITRARY_FLAG,
   SHARED_SORT_J_GUARD_INVERTED_EQ0,
   SHARED_SORT_J_GUARD_WRONG_THRESHOLD_J_GE2,
   SHARED_SORT_J_GUARD_WRONG_THRESHOLD_K_GE4,
};

static nir_shader *
build_shared_index_sort_shader(bool escape_k_phi, bool jump_before_sort,
                               bool unary_swap_cmp, bool vec_bool_bcsel,
                               enum shared_sort_j_guard_mode j_guard =
                                  SHARED_SORT_J_GUARD_NONE)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "shared_sort");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *key_base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 24);
   nir_def *out_addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8), .range = 24);
   nir_def *n_def = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16), .range = 24);
   nir_def *guard_flag =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 20), .range = 24);
   nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   nir_if *p_ge2_if = NULL;
   nir_push_if(&b, nir_ieq_imm(&b, wg_x, 0));
   {
      nir_def *lid = nir_load_local_invocation_index(&b);

      /* P = next_pow2(N) via 5-step bit smear on N - 1 plus 1. */
      nir_def *t = nir_iadd_imm(&b, n_def, -1);
      t = nir_ior(&b, t, nir_ushr_imm(&b, t, 1));
      t = nir_ior(&b, t, nir_ushr_imm(&b, t, 2));
      t = nir_ior(&b, t, nir_ushr_imm(&b, t, 4));
      t = nir_ior(&b, t, nir_ushr_imm(&b, t, 8));
      t = nir_ior(&b, t, nir_ushr_imm(&b, t, 16));
      nir_def *p_def = nir_iadd_imm(&b, t, 1);

      /* init_loop: for (i = lid; i < N; i += 32) shared[i] = i; */
      nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "init_i");
      nir_store_var(&b, i_var, lid, 0x1);
      nir_loop *init_loop = nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, n_def));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_shared(&b, iv, nir_ishl_imm(&b, iv, 2), .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, iv, 32), 0x1);
      }
      nir_pop_loop(&b, init_loop);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      /* pad_loop: for (i = N + lid; i < P; i += 32) shared[i] = 0xffffffff; */
      nir_variable *pad_var = nir_local_variable_create(b.impl, glsl_uint_type(), "pad_i");
      nir_store_var(&b, pad_var, nir_iadd(&b, n_def, lid), 0x1);
      nir_loop *pad_loop = nir_push_loop(&b);
      {
         nir_def *iv = nir_load_var(&b, pad_var);
         nir_push_if(&b, nir_uge(&b, iv, p_def));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_shared(&b, nir_imm_int(&b, 0xffffffffu),
                          nir_ishl_imm(&b, iv, 2), .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
         nir_store_var(&b, pad_var, nir_iadd_imm(&b, iv, 32), 0x1);
      }
      nir_pop_loop(&b, pad_loop);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      /* k_loop: for (k = 2; k <= P; k <<= 1) */
      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
      nir_store_var(&b, k_var, nir_imm_int(&b, 2), 0x1);
      if (jump_before_sort)
         p_ge2_if = nir_push_if(&b, nir_uge_imm(&b, p_def, 2));
      nir_loop *k_loop = nir_push_loop(&b);
      {
         nir_def *kv = nir_load_var(&b, k_var);
         nir_push_if(&b, nir_ult(&b, p_def, kv));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* j_loop: for (j = k >> 1; j != 0; j >>= 1) */
         nir_variable *j_var = nir_local_variable_create(b.impl, glsl_uint_type(), "j");
         nir_def *j_init = nir_ushr_imm(&b, kv, 1);
         nir_store_var(&b, j_var, j_init, 0x1);
         nir_if *j_guard_if = NULL;
         if (j_guard != SHARED_SORT_J_GUARD_NONE) {
            nir_def *gcond = NULL;
            switch (j_guard) {
            case SHARED_SORT_J_GUARD_VALID_NE0:
               gcond = nir_ine_imm(&b, j_init, 0);
               break;
            case SHARED_SORT_J_GUARD_VALID_K_GE2:
               gcond = nir_uge_imm(&b, kv, 2);
               break;
            case SHARED_SORT_J_GUARD_ARBITRARY_FLAG:
               gcond = nir_ine_imm(&b, guard_flag, 0);
               break;
            case SHARED_SORT_J_GUARD_INVERTED_EQ0:
               gcond = nir_ieq_imm(&b, j_init, 0);
               break;
            case SHARED_SORT_J_GUARD_WRONG_THRESHOLD_J_GE2:
               gcond = nir_uge_imm(&b, j_init, 2);
               break;
            case SHARED_SORT_J_GUARD_WRONG_THRESHOLD_K_GE4:
               gcond = nir_uge_imm(&b, kv, 4);
               break;
            default:
               UNREACHABLE("invalid j_guard mode");
            }
            j_guard_if = nir_push_if(&b, gcond);
         }
         nir_loop *j_loop = nir_push_loop(&b);
         {
            nir_def *jv = nir_load_var(&b, j_var);
            nir_push_if(&b, nir_ieq_imm(&b, jv, 0));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            /* i_loop: for (i = lid; i < P; i += 32) */
            nir_variable *si_var = nir_local_variable_create(b.impl, glsl_uint_type(), "si");
            nir_store_var(&b, si_var, lid, 0x1);
            nir_loop *i_loop = nir_push_loop(&b);
            {
               nir_def *iv = nir_load_var(&b, si_var);
               nir_push_if(&b, nir_uge(&b, iv, p_def));
               nir_jump(&b, nir_jump_break);
               nir_pop_if(&b, NULL);

               nir_def *ixj = nir_ixor(&b, iv, jv);
               nir_push_if(&b, nir_ult(&b, iv, ixj));
               {
                  nir_def *a = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, iv, 2),
                                               .base = 0, .align_mul = 4);
                  nir_def *bv = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, ixj, 2),
                                                .base = 0, .align_mul = 4);

                  nir_def *def_key = nir_imm_int(&b, 0x7f800000u);
                  nir_push_if(&b, nir_ine_imm(&b, a, 0xffffffffu));
                  nir_def *ka_ld = nir_load_global(
                     &b, 1, 32,
                     nir_iadd(&b, key_base, nir_ishl_imm(&b, nir_u2u64(&b, a), 2)),
                     .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
                  nir_pop_if(&b, NULL);
                  nir_def *ka = nir_if_phi(&b, ka_ld, def_key);

                  nir_push_if(&b, nir_ine_imm(&b, bv, 0xffffffffu));
                  nir_def *kb_ld = nir_load_global(
                     &b, 1, 32,
                     nir_iadd(&b, key_base, nir_ishl_imm(&b, nir_u2u64(&b, bv), 2)),
                     .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
                  nir_pop_if(&b, NULL);
                  nir_def *kb = nir_if_phi(&b, kb_ld, def_key);

                  nir_def *dir0 = nir_ieq_imm(&b, nir_iand(&b, iv, kv), 0);
                  nir_def *dir1 = nir_ine_imm(&b, nir_iand(&b, iv, kv), 0);
                  nir_def *swap_cond;
                  if (unary_swap_cmp) {
                     nir_def *unary = nir_inot(&b, nir_ieq_imm(&b, ka, 0));
                     swap_cond = nir_ior(&b, nir_iand(&b, dir0, unary),
                                         nir_iand(&b, dir1, nir_flt(&b, kb, ka)));
                  } else if (vec_bool_bcsel) {
                     nir_const_value bvals[2] = {
                        nir_const_value_for_bool(false, 1),
                        nir_const_value_for_bool(true, 1),
                     };
                     nir_def *bvec = nir_build_imm(&b, 2, 1, bvals);
                     nir_alu_instr *or_sel = nir_alu_instr_create(b.shader, nir_op_bcsel);
                     nir_def_init(&or_sel->instr, &or_sel->def, 1, 1);
                     or_sel->src[0].src = nir_src_for_ssa(nir_iand(&b, dir0, nir_flt(&b, ka, kb)));
                     or_sel->src[1].src = nir_src_for_ssa(bvec);
                     or_sel->src[1].swizzle[0] = 1;
                     or_sel->src[2].src = nir_src_for_ssa(nir_iand(&b, dir1, nir_flt(&b, kb, ka)));
                     nir_builder_instr_insert(&b, &or_sel->instr);
                     swap_cond = &or_sel->def;
                  } else {
                     swap_cond = nir_ior(&b, nir_iand(&b, dir0, nir_flt(&b, ka, kb)),
                                         nir_iand(&b, dir1, nir_flt(&b, kb, ka)));
                  }
                  nir_push_if(&b, swap_cond);
                  {
                     nir_store_shared(&b, bv, nir_ishl_imm(&b, iv, 2),
                                      .base = 0, .write_mask = 0x1, .align_mul = 4);
                     nir_store_shared(&b, a, nir_ishl_imm(&b, ixj, 2),
                                      .base = 0, .write_mask = 0x1, .align_mul = 4);
                  }
                  nir_pop_if(&b, NULL);
               }
               nir_pop_if(&b, NULL);

               nir_store_var(&b, si_var, nir_iadd_imm(&b, iv, 32), 0x1);
            }
            nir_pop_loop(&b, i_loop);

            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
            nir_store_var(&b, j_var, nir_ushr_imm(&b, jv, 1), 0x1);
         }
         nir_pop_loop(&b, j_loop);
         if (j_guard_if)
            nir_pop_if(&b, j_guard_if);

         nir_store_var(&b, k_var, nir_ishl_imm(&b, kv, 1), 0x1);
      }
      nir_pop_loop(&b, k_loop);
      if (p_ge2_if)
         nir_pop_if(&b, p_ge2_if);

      nir_def *res = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, lid, 2),
                                     .base = 0, .align_mul = 4);
      if (escape_k_phi)
         res = nir_iadd(&b, res, nir_load_var(&b, k_var));
      nir_store_global(&b, res, out_addr, .write_mask = 0x1, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   if (jump_before_sort) {
      nir_block *sort_pre =
         nir_cf_node_as_block(nir_cf_node_prev(&p_ge2_if->cf_node));
      nir_builder jb = nir_builder_at(nir_after_block(sort_pre));
      nir_jump(&jb, nir_jump_return);
   }
   nir_validate_shader(b.shader, "build_shared_index_sort");
   return b.shader;
}

TEST(AGX3VisionOpts, SharedIndexSortPositiveRewritesValidSort)
{
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   EXPECT_TRUE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_pos");
   EXPECT_EQ(s->info.shared_size, 512u);
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortVectorConstWgCond)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "sort_vec_wg");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_const_value vals[2] = {
      nir_const_value_for_uint(0, 32),
      nir_const_value_for_uint(1, 32),
   };
   nir_def *vec = nir_build_imm(&b, 2, 32, vals);

   nir_alu_instr *cmp = nir_alu_instr_create(b.shader, nir_op_ieq);
   nir_def_init(&cmp->instr, &cmp->def, 1, 1);
   cmp->src[0].src = nir_src_for_ssa(wg_x);
   cmp->src[1].src = nir_src_for_ssa(vec);
   cmp->src[1].swizzle[0] = 1;
   nir_builder_instr_insert(&b, &cmp->instr);

   nir_push_if(&b, &cmp->def);
   nir_pop_if(&b, NULL);

   nir_validate_shader(b.shader, "before_sort_vec_wg");
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(b.shader));
   nir_validate_shader(b.shader, "after_sort_vec_wg");
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, SharedIndexSortContinueConstructLoop)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "sort_cont");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;

   nir_def *n_def = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 8);
   nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   nir_push_if(&b, nir_ieq_imm(&b, wg_x, 0));
   {
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, i_var, lid, 0x1);

      nir_loop *init_loop = nir_push_loop(&b);
      nir_loop_add_continue_construct(init_loop);
      {
         nir_def *iv = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, iv, n_def));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_store_shared(&b, iv, nir_ishl_imm(&b, iv, 2), .base = 0,
                          .write_mask = 0x1, .align_mul = 4);
      }
      nir_push_continue(&b, init_loop);
      {
         nir_store_var(&b, i_var, nir_iadd_imm(&b, nir_load_var(&b, i_var), 32), 0x1);
      }
      nir_pop_loop(&b, init_loop);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_loop *pad_loop = nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, pad_loop);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_loop *sort_loop = nir_push_loop(&b);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, sort_loop);
   }
   nir_pop_if(&b, NULL);

   nir_lower_vars_to_ssa(b.shader);
   nir_validate_shader(b.shader, "before_sort_cont");
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(b.shader));
   nir_validate_shader(b.shader, "after_sort_cont");
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, SharedIndexSortEscapingSortDef)
{
   nir_shader *s = build_shared_index_sort_shader(true, false, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_escape");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortJumpBeforeSort)
{
   nir_shader *s = build_shared_index_sort_shader(false, true, false, false);
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_jump");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortUnarySwapCompare)
{
   nir_shader *s = build_shared_index_sort_shader(false, false, true, false);
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_unary_cmp");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortBoolBcselVectorConst)
{
   nir_shader *s = build_shared_index_sort_shader(false, false, false, true);
   EXPECT_TRUE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_vec_bcsel");
   EXPECT_EQ(s->info.shared_size, 512u);
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortMergePhiAfterSort)
{
   /* A merge phi in after_sort_blk referencing only pre-sort constants across
    * p_ge2_if must reject the rewrite instead of being turned into undef by
    * nir_cf_node_remove(sort_outer_node). */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);

   nir_loop *k_loop = NULL;
   nir_def *p_def = NULL;
   nir_intrinsic_instr *store_global = NULL;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_global)
            store_global = nir_instr_as_intrinsic(instr);
      }
   }
   ASSERT_NE(store_global, nullptr);
   unsigned loop_idx = 0;
   foreach_list_typed(nir_cf_node, n, node, &wg0_if->then_list) {
      if (n->type == nir_cf_node_loop) {
         if (loop_idx == 2)
            k_loop = nir_cf_node_as_loop(n);
         loop_idx++;
      }
   }
   ASSERT_NE(k_loop, nullptr);
   /* Extract p_def from the k_loop break condition (ult(p_def, kv)). */
   foreach_list_typed(nir_cf_node, n, node, &k_loop->body) {
      if (n->type == nir_cf_node_if) {
         nir_alu_instr *cmp =
            nir_instr_as_alu(nir_def_instr(nir_cf_node_as_if(n)->condition.ssa));
         p_def = cmp->src[0].src.ssa;
         break;
      }
   }
   ASSERT_NE(p_def, nullptr);

   /* Wrap k_loop in `if (P >= 2)` and attach a merge phi of pre-sort constants. */
   nir_builder b = nir_builder_at(nir_before_cf_node(&k_loop->cf_node));
   nir_def *c_one = nir_imm_int(&b, 1);
   nir_def *c_zero = nir_imm_int(&b, 0);
   nir_if *p_ge2 = nir_push_if(&b, nir_uge_imm(&b, p_def, 2));
   nir_pop_if(&b, p_ge2);
   nir_cf_list extracted;
   nir_cf_extract(&extracted, nir_before_cf_node(&k_loop->cf_node),
                  nir_after_cf_node(&k_loop->cf_node));
   nir_cf_reinsert(&extracted, nir_before_cf_list(&p_ge2->then_list));
   b.cursor = nir_after_cf_node(&p_ge2->cf_node);
   nir_def *did_sort = nir_if_phi(&b, c_one, c_zero);
   b.cursor = nir_before_instr(&store_global->instr);
   nir_src_rewrite(&store_global->src[0],
                   nir_iadd(&b, store_global->src[0].ssa, did_sort));
   nir_validate_shader(s, "shared_index_sort_merge_phi_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_merge_phi_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortUnaryBreakCond)
{
   /* A 1-source unary ALU op (i2b) as the init_loop break condition must be
    * rejected before reading alu->src[1]. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_loop *init_loop = NULL;
   foreach_list_typed(nir_cf_node, n, node, &wg0_if->then_list) {
      if (n->type == nir_cf_node_loop) {
         init_loop = nir_cf_node_as_loop(n);
         break;
      }
   }
   ASSERT_NE(init_loop, nullptr);
   nir_block *hdr = nir_loop_first_block(init_loop);
   nir_if *brk_if = nir_cf_node_as_if(nir_cf_node_next(&hdr->cf_node));
   nir_phi_instr *iv = nir_instr_as_phi(nir_block_first_instr(hdr));
   nir_builder b = nir_builder_at(nir_after_block(hdr));
   nir_src_rewrite(&brk_if->condition, nir_i2b(&b, &iv->def));
   nir_validate_shader(s, "shared_index_sort_unary_break_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_unary_break_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortSwizzledExtLoadOffset)
{
   /* Post-sort load_shared with ishl(local_invocation_id.y, 2) (swizzled vector
    * ALU source) must be rejected so swizzle[0] is not dropped and a vector is
    * not installed on scalar load_shared->src[0]. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_intrinsic_instr *ext_load = NULL;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_shared)
            ext_load = nir_instr_as_intrinsic(instr);
      }
   }
   ASSERT_NE(ext_load, nullptr);
   nir_builder b = nir_builder_at(nir_before_instr(&ext_load->instr));
   nir_def *lid3 = nir_load_local_invocation_id(&b);
   nir_alu_instr *shl = nir_alu_instr_create(s, nir_op_ishl);
   nir_def_init(&shl->instr, &shl->def, 1, 32);
   shl->src[0].src = nir_src_for_ssa(lid3);
   shl->src[0].swizzle[0] = 1;
   shl->src[1].src = nir_src_for_ssa(nir_imm_int(&b, 2));
   nir_builder_instr_insert(&b, &shl->instr);
   nir_src_rewrite(&ext_load->src[0], &shl->def);
   nir_validate_shader(s, "shared_index_sort_swizzled_ext_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_swizzled_ext_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortVectorBoundInInitLoop)
{
   /* Comparing init_loop iv against a swizzled vector ALU source (u32x4.y)
    * must be rejected so a vector n_def is never passed to nir_push_if. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_loop *init_loop = NULL;
   foreach_list_typed(nir_cf_node, n, node, &wg0_if->then_list) {
      if (n->type == nir_cf_node_loop) {
         init_loop = nir_cf_node_as_loop(n);
         break;
      }
   }
   ASSERT_NE(init_loop, nullptr);
   nir_block *hdr = nir_loop_first_block(init_loop);
   nir_if *brk_if = nir_cf_node_as_if(nir_cf_node_next(&hdr->cf_node));
   nir_phi_instr *iv = nir_instr_as_phi(nir_block_first_instr(hdr));
   nir_builder b = nir_builder_at(nir_after_block(hdr));
   nir_def *vec4 = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0), .range = 24);
   nir_alu_instr *cmp = nir_alu_instr_create(s, nir_op_uge);
   nir_def_init(&cmp->instr, &cmp->def, 1, 1);
   cmp->src[0].src = nir_src_for_ssa(&iv->def);
   cmp->src[1].src = nir_src_for_ssa(vec4);
   cmp->src[1].swizzle[0] = 1;
   nir_builder_instr_insert(&b, &cmp->instr);
   nir_src_rewrite(&brk_if->condition, &cmp->def);
   nir_validate_shader(s, "shared_index_sort_vec_bound_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_vec_bound_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortReturnInsideSort)
{
   /* An unexpected nir_jump_return inside sort_outer_node must reject the
    * rewrite instead of being silently deleted by nir_cf_node_remove(). */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_loop *k_loop = NULL;
   unsigned loop_idx = 0;
   foreach_list_typed(nir_cf_node, n, node, &wg0_if->then_list) {
      if (n->type == nir_cf_node_loop) {
         if (loop_idx == 2)
            k_loop = nir_cf_node_as_loop(n);
         loop_idx++;
      }
   }
   ASSERT_NE(k_loop, nullptr);
   nir_block *k_last = nir_loop_last_block(k_loop);
   nir_builder b = nir_builder_at(nir_after_block(k_last));
   nir_jump(&b, nir_jump_return);
   nir_validate_shader(s, "shared_index_sort_return_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_return_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortJumpInInitHeader)
{
   /* A break-terminated init_loop header makes init_body unreachable and must
    * be rejected by match_simple_shared_fill_loop(). */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_loop *init_loop = NULL;
   foreach_list_typed(nir_cf_node, n, node, &wg0_if->then_list) {
      if (n->type == nir_cf_node_loop) {
         init_loop = nir_cf_node_as_loop(n);
         break;
      }
   }
   ASSERT_NE(init_loop, nullptr);
   nir_block *hdr = nir_loop_first_block(init_loop);
   nir_builder b = nir_builder_at(nir_after_block(hdr));
   nir_jump(&b, nir_jump_break);
   nir_validate_shader(s, "shared_index_sort_init_hdr_jump_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_init_hdr_jump_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortSwizzledWgIdAndInot)
{
   /* inot(ieq(wg_id, 0).y) checks wg_id.y != 0, not wg_id.x != 0; stripping
    * inot across a swizzled vector must be rejected. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_builder b = nir_builder_at(nir_before_cf_node(&wg0_if->cf_node));
   nir_def *wg3 = nir_load_workgroup_id(&b);
   nir_def *vne = nir_ine_imm(&b, wg3, 0);
   nir_alu_instr *inv = nir_alu_instr_create(s, nir_op_inot);
   nir_def_init(&inv->instr, &inv->def, 1, 1);
   inv->src[0].src = nir_src_for_ssa(vne);
   inv->src[0].swizzle[0] = 1;
   nir_builder_instr_insert(&b, &inv->instr);
   nir_src_rewrite(&wg0_if->condition, &inv->def);
   nir_validate_shader(s, "shared_index_sort_wg_y_inot_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_wg_y_inot_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortSwizzledWgIdMovY)
{
   /* ieq(mov(wg_id.xy).y, 0) checks wg_id.y == 0; match_sysval_alu_src must
    * resolve asrc->swizzle[0] instead of matching component 0. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_if *wg0_if = NULL;
   foreach_list_typed(nir_cf_node, n, node, &impl->body) {
      if (n->type == nir_cf_node_if) {
         wg0_if = nir_cf_node_as_if(n);
         break;
      }
   }
   ASSERT_NE(wg0_if, nullptr);
   nir_builder b = nir_builder_at(nir_before_cf_node(&wg0_if->cf_node));
   nir_def *wg3 = nir_load_workgroup_id(&b);
   nir_alu_instr *mxy = nir_alu_instr_create(s, nir_op_mov);
   nir_def_init(&mxy->instr, &mxy->def, 2, 32);
   mxy->src[0].src = nir_src_for_ssa(wg3);
   mxy->src[0].swizzle[0] = 0;
   mxy->src[0].swizzle[1] = 1;
   nir_builder_instr_insert(&b, &mxy->instr);

   nir_alu_instr *eq = nir_alu_instr_create(s, nir_op_ieq);
   nir_def_init(&eq->instr, &eq->def, 1, 1);
   eq->src[0].src = nir_src_for_ssa(&mxy->def);
   eq->src[0].swizzle[0] = 1;
   eq->src[1].src = nir_src_for_ssa(nir_imm_int(&b, 0));
   nir_builder_instr_insert(&b, &eq->instr);
   nir_src_rewrite(&wg0_if->condition, &eq->def);
   nir_validate_shader(s, "shared_index_sort_wg_mov_y_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_wg_mov_y_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortPack64SwizzleMismatch)
{
   /* exprs_isomorphic_in_idx() must compare all input components of
    * pack_64_2x32 (2 components) rather than aa->def.num_components (1). */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_intrinsic_instr *loads[2] = {NULL, NULL};
   unsigned nloads = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_global &&
             nloads < 2)
            loads[nloads++] = nir_instr_as_intrinsic(instr);
      }
   }
   ASSERT_EQ(nloads, 2u);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *vec3 = nir_load_push_constant(&b, 3, 32, nir_imm_int(&b, 0), .range = 24);
   for (unsigned k = 0; k < 2; k++) {
      b.cursor = nir_before_instr(&loads[k]->instr);
      nir_alu_instr *pk = nir_alu_instr_create(s, nir_op_pack_64_2x32);
      nir_def_init(&pk->instr, &pk->def, 1, 64);
      pk->src[0].src = nir_src_for_ssa(vec3);
      pk->src[0].swizzle[0] = 0;
      pk->src[0].swizzle[1] = k == 0 ? 1 : 2;
      nir_builder_instr_insert(&b, &pk->instr);
      nir_src_rewrite(&loads[k]->src[0],
                      nir_iadd(&b, loads[k]->src[0].ssa, &pk->def));
   }
   nir_validate_shader(s, "shared_index_sort_pack64_before");

   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_pack64_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortSplatMovInAddressClone)
{
   /* strip_mov() must not strip a multi-component splat mov(%a.xx) -> u32x2
    * feeding pack_64_2x32, which would fail nir_validate_shader on clone. */
   nir_shader *s = build_shared_index_sort_shader(false, false, false, false);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_intrinsic_instr *loads[2] = {NULL, NULL};
   unsigned nloads = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_global &&
             nloads < 2)
            loads[nloads++] = nir_instr_as_intrinsic(instr);
      }
   }
   ASSERT_EQ(nloads, 2u);
   for (unsigned k = 0; k < 2; k++) {
      /* Extract scalar index from load_global address (key_base + (u2u64(idx) << 2)). */
      nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(loads[k]->src[0].ssa));
      nir_alu_instr *shl = nir_instr_as_alu(nir_def_instr(add->src[1].src.ssa));
      nir_alu_instr *u2u = nir_instr_as_alu(nir_def_instr(shl->src[0].src.ssa));
      nir_def *idx = u2u->src[0].src.ssa;
      nir_builder b = nir_builder_at(nir_before_instr(&loads[k]->instr));
      nir_alu_instr *splat = nir_alu_instr_create(s, nir_op_mov);
      nir_def_init(&splat->instr, &splat->def, 2, 32);
      splat->src[0].src = nir_src_for_ssa(idx);
      splat->src[0].swizzle[0] = 0;
      splat->src[0].swizzle[1] = 0;
      nir_builder_instr_insert(&b, &splat->instr);
      nir_alu_instr *pk = nir_alu_instr_create(s, nir_op_pack_64_2x32);
      nir_def_init(&pk->instr, &pk->def, 1, 64);
      pk->src[0].src = nir_src_for_ssa(&splat->def);
      pk->src[0].swizzle[0] = 0;
      pk->src[0].swizzle[1] = 1;
      nir_builder_instr_insert(&b, &pk->instr);
      nir_src_rewrite(&loads[k]->src[0],
                      nir_iadd(&b, loads[k]->src[0].ssa, &pk->def));
   }
   nir_validate_shader(s, "shared_index_sort_splat_mov_before");

   EXPECT_TRUE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_splat_mov_after");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortValidJGuardRewrites)
{
   for (enum shared_sort_j_guard_mode mode :
        {SHARED_SORT_J_GUARD_VALID_NE0, SHARED_SORT_J_GUARD_VALID_K_GE2}) {
      SCOPED_TRACE(mode);
      nir_shader *s = build_shared_index_sort_shader(false, false, false, false, mode);
      EXPECT_TRUE(agx_nir_opt_shared_index_sort(s));
      nir_validate_shader(s, "shared_index_sort_valid_j_guard");
      EXPECT_EQ(s->info.shared_size, 512u);
      ralloc_free(s);
   }
}

TEST(AGX3VisionOpts, SharedIndexSortArbitraryJGuardRefused)
{
   /* An optional if wrapping j_loop whose condition is an unrelated predicate
    * rather than (k >> 1) != 0 must not be dropped by the rewrite. */
   nir_shader *s = build_shared_index_sort_shader(
      false, false, false, false, SHARED_SORT_J_GUARD_ARBITRARY_FLAG);
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_arbitrary_j_guard");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortInvertedJGuardRefused)
{
   /* An inverted guard `if ((k >> 1) == 0) { j_loop }` must be refused. */
   nir_shader *s = build_shared_index_sort_shader(
      false, false, false, false, SHARED_SORT_J_GUARD_INVERTED_EQ0);
   EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
   nir_validate_shader(s, "shared_index_sort_inverted_j_guard");
   ralloc_free(s);
}

TEST(AGX3VisionOpts, SharedIndexSortWrongThresholdJGuardRefused)
{
   /* Tighter thresholds like `(k >> 1) >= 2` or `k >= 4` skip the k == 2 sort
    * stage and are not equivalent to `(k >> 1) != 0`. */
   for (enum shared_sort_j_guard_mode mode :
        {SHARED_SORT_J_GUARD_WRONG_THRESHOLD_J_GE2,
         SHARED_SORT_J_GUARD_WRONG_THRESHOLD_K_GE4}) {
      SCOPED_TRACE(mode);
      nir_shader *s = build_shared_index_sort_shader(false, false, false, false, mode);
      EXPECT_FALSE(agx_nir_opt_shared_index_sort(s));
      nir_validate_shader(s, "shared_index_sort_wrong_threshold_j_guard");
      ralloc_free(s);
   }
}

TEST(AGX3VisionOpts, FoldAlignedLowMaskAndDisjointMaskSum)
{
   /* Collapse ((row * 100 + cx) & ~3) + ((row * 100 + cx) & 3) and the
    * reassociated (cx & 124) + (row * 100 + ((row * 100 + (cx & 127)) & 3))
    * into single imadshl_agx address computations with zero remaining iands. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                                  "aligned_mask_fold");
   b.shader->info.workgroup_size[0] = 64;
   nir_def *addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *row = nir_channel(&b, lid, 1);
   nir_def *raw = nir_channel(&b, lid, 0);
   nir_def *cx = nir_iand_imm(&b, raw, 127);

   /* Form 1: (cx & ~3) + ((row * 100 + cx) & 3) + row * 100 */
   nir_def *row100 = nir_imul_imm(&b, row, 100);
   nir_def *sum1 = nir_iadd(&b, row100, cx);
   nir_def *addr1 = nir_iadd(&b, nir_iadd(&b, nir_iand_imm(&b, cx, ~3u),
                                          nir_iand_imm(&b, sum1, 3)),
                             row100);

   /* Form 2: (raw & 124) + (row * 132 + ((row * 132 + (raw & 127)) & 3)) */
   nir_def *row132 = nir_imul_imm(&b, row, 132);
   nir_def *sum2 = nir_iadd(&b, row132, cx);
   nir_def *addr2 = nir_iadd(&b, nir_iand_imm(&b, raw, 124),
                             nir_iadd(&b, row132, nir_iand_imm(&b, sum2, 3)));

   /* Negative control: stride 101 is not a multiple of 4, so the mask must stay. */
   nir_def *row101 = nir_imul_imm(&b, row, 101);
   nir_def *odd_mod = nir_iand_imm(&b, nir_iadd(&b, row101, raw), 3);

   nir_store_global(&b, nir_vec3(&b, addr1, addr2, odd_mod), addr, .write_mask = 7);
   nir_lower_vars_to_ssa(b.shader);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, agx_nir_fold_aligned_masks);
      if (progress) {
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_dce);
         NIR_PASS(_, b.shader, nir_opt_cse);
      }
   } while (progress);
   do {
      progress = false;
      NIR_PASS(progress, b.shader, agx_nir_fuse_algebraic_late);
      if (progress) {
         NIR_PASS(_, b.shader, nir_opt_dce);
         NIR_PASS(_, b.shader, nir_opt_cse);
      }
   } while (progress);

   nir_validate_shader(b.shader, "aligned_mask_fold");
   /* Only the original `raw & 127` and the odd-stride `odd_mod` iands remain. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_iand), 2u);
   EXPECT_GE(count_alu_op(b.shader, nir_op_imadshl_agx), 2u);
   ralloc_free(b.shader);
}


TEST(AGX3VisionOpts, FoldAlignedHighMasksAndShiftRoundtrips)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                                  "aligned_mask_shift_fold");
   b.shader->info.workgroup_size[0] = 64;
   nir_def *addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0), .range = 16);
   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, lid, 0);
   nir_def *y = nir_channel(&b, lid, 1);

   /* Aligned multiples of 32/64/128/256 drop under masks 31/63/127/255. */
   nir_def *m32 = nir_iand_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, x, 5), y), 31);
   nir_def *m64 = nir_iand_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, x, 6), y), 63);
   nir_def *m128 = nir_iand_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, x, 7), y), 127);
   nir_def *m256 = nir_iand_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, x, 8), y), 255);

   /* Aligned shift roundtrips: ((4*x) >> 2) << 1 -> (4*x) >> 1;
    * ((4*x) >> 1) & ~1 -> (4*x) >> 1; ((2*x) >> 1) << 1 -> 2*x. */
   nir_def *x4 = nir_ishl_imm(&b, x, 2);
   nir_def *x2 = nir_ishl_imm(&b, x, 1);
   nir_def *s0 = nir_ishl_imm(&b, nir_ushr_imm(&b, x4, 2), 1);
   nir_def *s1 = nir_iand_imm(&b, nir_ushr_imm(&b, x4, 1), 0xfffffffe);
   nir_def *s2 = nir_ishl_imm(&b, nir_ushr_imm(&b, x2, 1), 1);

   /* Negative controls: non-multiple of 4 keeps its shift and mask. */
   nir_def *neg_sh = nir_ishl_imm(&b, nir_ushr_imm(&b, y, 2), 1);
   nir_def *neg_m = nir_iand_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, x, 4), y), 31);

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, m32, m64), nir_iadd(&b, m128, m256));
   nir_def *sh_sum = nir_iadd(&b, nir_iadd(&b, s0, s1), s2);
   nir_store_global(&b, nir_vec4(&b, sum, sh_sum, neg_sh, neg_m), addr, .write_mask = 15);
   nir_lower_vars_to_ssa(b.shader);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, agx_nir_fold_aligned_masks);
      if (progress) {
         NIR_PASS(_, b.shader, nir_opt_constant_folding);
         NIR_PASS(_, b.shader, nir_opt_dce);
         NIR_PASS(_, b.shader, nir_opt_cse);
      }
   } while (progress);

   nir_validate_shader(b.shader, "aligned_mask_shift_fold");
   /* Aligned addends dropped (only neg_m keeps its iadd with x<<4; plus 5 sum iadds). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_iadd), 6u);
   /* Only the 4 folded low masks (y & 31/63/127/255) and neg_m keep iand; s1 dropped its & ~1. */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_iand), 5u);
   /* s0 and s1 share CSEd ushr(x4, 1); neg_sh keeps its ushr(y, 2). */
   EXPECT_EQ(count_alu_op(b.shader, nir_op_ushr), 2u);
   ralloc_free(b.shader);
}

/* Runtime-loop interpreter and fixture adapted from 13a65a6e86b0. */
namespace {

struct NirExecResult {
   uint32_t out_sum = 0;
   uint32_t iters = 0;
   bool hit_step_limit = false;
};

/* Minimal structured-CF NIR interpreter for testing runtime loop unrolling
 * across arbitrary runtime inputs in the first three push words. */
static NirExecResult
exec_loop_nir(nir_shader *shader, uint32_t start_val, uint32_t bound_val,
              unsigned max_iters = 512, uint32_t third_word = 0)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   std::unordered_map<nir_def *, uint64_t> vals;
   std::unordered_map<nir_def *, uint64_t> regs;
   NirExecResult res;
   nir_block *prev_block = NULL;

   auto get_val = [&](nir_def *d) -> uint64_t {
      auto it = vals.find(d);
      EXPECT_NE(it, vals.end()) << "missing SSA value";
      return it != vals.end() ? it->second : 0;
   };

   std::function<bool(struct exec_list *)> run_list =
      [&](struct exec_list *list) -> bool {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (res.hit_step_limit)
            return true;
         switch (node->type) {
         case nir_cf_node_block: {
            nir_block *blk = nir_cf_node_as_block(node);
            std::vector<std::pair<nir_def *, uint64_t>> phi_updates;
            nir_foreach_instr(instr, blk) {
               if (instr->type == nir_instr_type_phi) {
                  nir_phi_instr *phi = nir_instr_as_phi(instr);
                  nir_phi_src *ps = nir_phi_get_src_from_block(phi, prev_block);
                  EXPECT_NE(ps, nullptr);
                  if (ps)
                     phi_updates.push_back({&phi->def, get_val(ps->src.ssa)});
                  continue;
               }
               if (!phi_updates.empty()) {
                  for (auto &kv : phi_updates)
                     vals[kv.first] = kv.second;
                  phi_updates.clear();
               }
               switch (instr->type) {
               case nir_instr_type_load_const: {
                  nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                  vals[&lc->def] = nir_const_value_as_uint(lc->value[0], lc->def.bit_size);
                  break;
               }
               case nir_instr_type_undef: {
                  nir_undef_instr *u = nir_instr_as_undef(instr);
                  vals[&u->def] = 0;
                  break;
               }
               case nir_instr_type_alu: {
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  const nir_op_info *info = &nir_op_infos[alu->op];
                  nir_const_value src_arr[4][NIR_MAX_VEC_COMPONENTS] = {};
                  nir_const_value *srcs[4];
                  for (unsigned i = 0; i < info->num_inputs; ++i) {
                     unsigned bs = alu->src[i].src.ssa->bit_size;
                     src_arr[i][0] = nir_const_value_for_uint(get_val(alu->src[i].src.ssa), bs);
                     srcs[i] = src_arr[i];
                  }
                  unsigned eval_bs = 0;
                  if (!nir_alu_type_get_type_size(info->output_type)) {
                     eval_bs = alu->def.bit_size;
                  } else {
                     for (unsigned i = 0; i < info->num_inputs; ++i) {
                        if (!nir_alu_type_get_type_size(info->input_types[i])) {
                           eval_bs = alu->src[i].src.ssa->bit_size;
                           break;
                        }
                     }
                     if (!eval_bs)
                        eval_bs = alu->def.bit_size;
                  }
                  nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {};
                  uint16_t poison = 0;
                  nir_eval_const_opcode(alu->op, dest, &poison, 1, eval_bs, srcs, 0);
                  vals[&alu->def] = nir_const_value_as_uint(dest[0], alu->def.bit_size);
                  break;
               }
               case nir_instr_type_intrinsic: {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  switch (intr->intrinsic) {
                  case nir_intrinsic_load_push_constant: {
                     uint32_t off = (uint32_t)get_val(intr->src[0].ssa) + nir_intrinsic_base(intr);
                     const uint32_t words[] = {start_val, bound_val, third_word};
                     EXPECT_LT(off / 4, ARRAY_SIZE(words));
                     vals[&intr->def] = off / 4 < ARRAY_SIZE(words) ? words[off / 4] : 0;
                     break;
                  }
                  case nir_intrinsic_load_preamble: {
                     vals[&intr->def] = 0;
                     break;
                  }
                  case nir_intrinsic_decl_reg: {
                     regs[&intr->def] = 0;
                     break;
                  }
                  case nir_intrinsic_load_reg: {
                     vals[&intr->def] = regs[intr->src[0].ssa];
                     break;
                  }
                  case nir_intrinsic_store_reg: {
                     regs[intr->src[1].ssa] = get_val(intr->src[0].ssa);
                     break;
                  }
                  case nir_intrinsic_load_agx: {
                     /* Deterministic per-index payload: (idx * 2654435761u) ^ 0x5a5a5a5au. */
                     uint32_t idx = (uint32_t)get_val(intr->src[1].ssa);
                     res.iters++;
                     if (res.iters > max_iters) {
                        res.hit_step_limit = true;
                        return true;
                     }
                     uint32_t payload = (idx * 2654435761u) ^ 0x5a5a5a5au;
                     vals[&intr->def] = intr->def.bit_size == 8 ? payload & 0xffu : payload;
                     break;
                  }
                  case nir_intrinsic_store_agx: {
                     res.out_sum = (uint32_t)get_val(intr->src[0].ssa);
                     break;
                  }
                  default:
                     ADD_FAILURE() << "unexpected intrinsic " << nir_intrinsic_infos[intr->intrinsic].name;
                     break;
                  }
                  break;
               }
               case nir_instr_type_jump: {
                  nir_jump_instr *j = nir_instr_as_jump(instr);
                  EXPECT_EQ(j->type, nir_jump_break);
                  prev_block = blk;
                  return true;
               }
               default:
                  ADD_FAILURE() << "unexpected instr type";
                  break;
               }
            }
            for (auto &kv : phi_updates)
               vals[kv.first] = kv.second;
            prev_block = blk;
            break;
         }
         case nir_cf_node_if: {
            nir_if *nif = nir_cf_node_as_if(node);
            bool cond = (get_val(nif->condition.ssa) & 1u) != 0;
            bool broke = run_list(cond ? &nif->then_list : &nif->else_list);
            if (broke)
               return true;
            break;
         }
         case nir_cf_node_loop: {
            nir_loop *lp = nir_cf_node_as_loop(node);
            while (!res.hit_step_limit) {
               if (run_list(&lp->body))
                  break;
            }
            break;
         }
         default:
            break;
         }
      }
      return false;
   };

   run_list(&impl->body);
   return res;
}

enum class CountedSumGuard { None, LowerBound, Unary };

static nir_shader *
build_counted_sum_shader(bool is_unsigned, bool inclusive, int step,
                         bool const_bound, uint32_t bound_imm,
                         bool const_start, uint32_t start_imm,
                         CountedSumGuard guard = CountedSumGuard::None)
{
   nir_builder b = make_compute_shader("bin-tail-exec");
   nir_def *in = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *start = const_start
                       ? nir_imm_int(&b, start_imm)
                       : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *tag = NULL;
   nir_def *bound = const_bound
                       ? nir_imm_int(&b, bound_imm)
                       : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, i_var, start, 1);
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

   auto make_break_cond = [&](nir_def *v) -> nir_def * {
      if (step > 0) {
         if (inclusive)
            return is_unsigned ? nir_ult(&b, bound, v) : nir_ilt(&b, bound, v);
         return is_unsigned ? nir_uge(&b, v, bound) : nir_ige(&b, v, bound);
      } else {
         if (inclusive)
            return is_unsigned ? nir_ult(&b, v, bound) : nir_ilt(&b, v, bound);
         return is_unsigned ? nir_uge(&b, bound, v) : nir_ige(&b, bound, v);
      }
   };

   nir_if *enclosing = NULL;
   if (guard == CountedSumGuard::LowerBound) {
      nir_def *condition = is_unsigned
                             ? nir_uge_imm(&b, bound, 7)
                             : nir_ige_imm(&b, bound, INT32_MIN + 7);
      enclosing = nir_push_if(&b, condition);
   } else if (guard == CountedSumGuard::Unary) {
      enclosing = nir_push_if(&b, nir_b2b1(&b, nir_ine32(&b, bound, nir_imm_int(&b, 0))));
   }

   nir_loop *lp = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      tag = nir_ixor(&b, bound, nir_imm_int(&b, 0x9e3779b9u));
      nir_def *v = nir_load_agx(
         &b, 1, 32, in, i,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *next_acc = nir_iadd(&b, nir_imul_imm(&b, nir_load_var(&b, acc_var), 3), v);
      nir_def *next_i = nir_iadd_imm(&b, i, step);
      nir_store_var(&b, acc_var, next_acc, 1);
      nir_store_var(&b, i_var, next_i, 1);
      nir_break_if(&b, make_break_cond(next_i));
   }
   nir_pop_loop(&b, lp);

   nir_def *sum = nir_iadd(&b, nir_load_var(&b, acc_var), tag);
   nir_store_agx(&b, sum, out, nir_imm_int(&b, 0),
                 .access = ACCESS_NON_READABLE, .base = 0,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);

   if (enclosing)
      nir_pop_if(&b, enclosing);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   return b.shader;
}

} /* namespace */


TEST(AGX3VisionOpts, RuntimeLoopUsesEnclosingBoundProof)
{
   for (bool is_unsigned : {false, true}) {
      auto selects_after_unroll = [=](CountedSumGuard guard) {
         nir_shader *reference = build_counted_sum_shader(
            is_unsigned, false, 1, false, 0, true, 0, guard);
         nir_shader *candidate = nir_shader_clone(NULL, reference);
         EXPECT_TRUE(agx_nir_unroll_runtime_loops(candidate, 8, 320, NULL));
         nir_validate_shader(candidate, "runtime loop enclosing condition");
         for (uint32_t bound : {0u, 1u, 6u, 7u, 8u, 16u, 63u}) {
            NirExecResult base = exec_loop_nir(reference, 0, bound);
            NirExecResult head = exec_loop_nir(candidate, 0, bound);
            EXPECT_FALSE(base.hit_step_limit);
            EXPECT_FALSE(head.hit_step_limit);
            EXPECT_EQ(base.iters, head.iters);
            EXPECT_EQ(base.out_sum, head.out_sum);
         }

         unsigned selects = 0;
         nir_foreach_function_impl(impl, candidate) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu &&
                      nir_instr_as_alu(instr)->op == nir_op_bcsel)
                     selects++;
               }
            }
         }
         ralloc_free(reference);
         ralloc_free(candidate);
         return selects;
      };

      const unsigned unguarded = selects_after_unroll(CountedSumGuard::None);
      EXPECT_LT(selects_after_unroll(CountedSumGuard::LowerBound), unguarded);
      EXPECT_EQ(selects_after_unroll(CountedSumGuard::Unary), unguarded);
   }
}

namespace {

enum class ExactTailGuard {
   None,
   StrictContinue,
   NonStrictContinue,
   WrongSignStrict,
   BoundGeImm,
   BoundLeImm,
   BoundNeZero,
};

static unsigned
count_ieq_instrs(nir_shader *shader)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_ieq)
               n++;
         }
      }
   }
   return n;
}

static nir_shader *
build_exact_tail_guarded_shader(bool is_unsigned, bool inclusive, int step,
                                bool const_start, uint32_t start_imm,
                                ExactTailGuard guard, uint32_t guard_imm = 0)
{
   nir_builder b = make_compute_shader("exact-tail-enclosing");
   nir_def *in = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *out = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *start = const_start
                       ? nir_imm_int(&b, start_imm)
                       : nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
   nir_def *bound =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
   nir_store_var(&b, i_var, start, 1);
   nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

   auto make_break_cond = [&](nir_def *v) -> nir_def * {
      if (step > 0) {
         if (inclusive)
            return is_unsigned ? nir_ult(&b, bound, v) : nir_ilt(&b, bound, v);
         return is_unsigned ? nir_uge(&b, v, bound) : nir_ige(&b, v, bound);
      } else {
         if (inclusive)
            return is_unsigned ? nir_ult(&b, v, bound) : nir_ilt(&b, v, bound);
         return is_unsigned ? nir_uge(&b, bound, v) : nir_ige(&b, bound, v);
      }
   };

   nir_if *enclosing = NULL;
   nir_def *cond = NULL;
   switch (guard) {
   case ExactTailGuard::None:
      break;
   case ExactTailGuard::StrictContinue:
      if (step > 0)
         cond = is_unsigned ? nir_ult(&b, start, bound) : nir_ilt(&b, start, bound);
      else
         cond = is_unsigned ? nir_ult(&b, bound, start) : nir_ilt(&b, bound, start);
      break;
   case ExactTailGuard::NonStrictContinue:
      if (step > 0)
         cond = is_unsigned ? nir_uge(&b, bound, start) : nir_ige(&b, bound, start);
      else
         cond = is_unsigned ? nir_uge(&b, start, bound) : nir_ige(&b, start, bound);
      break;
   case ExactTailGuard::WrongSignStrict:
      if (step > 0)
         cond = is_unsigned ? nir_ilt(&b, start, bound) : nir_ult(&b, start, bound);
      else
         cond = is_unsigned ? nir_ilt(&b, bound, start) : nir_ult(&b, bound, start);
      break;
   case ExactTailGuard::BoundGeImm:
      cond = is_unsigned ? nir_uge_imm(&b, bound, guard_imm)
                         : nir_ige_imm(&b, bound, (int32_t)guard_imm);
      break;
   case ExactTailGuard::BoundLeImm:
      cond = is_unsigned ? nir_uge(&b, nir_imm_int(&b, guard_imm), bound)
                         : nir_ige(&b, nir_imm_int(&b, guard_imm), bound);
      break;
   case ExactTailGuard::BoundNeZero:
      cond = nir_ine_imm(&b, bound, 0);
      break;
   }
   if (cond)
      enclosing = nir_push_if(&b, cond);

   nir_loop *lp = nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_def *v = nir_load_agx(
         &b, 1, 32, in, i,
         .access = (enum gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
         .base = 0, .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_def *next_acc = nir_iadd(&b, nir_imul_imm(&b, nir_load_var(&b, acc_var), 3), v);
      nir_def *next_i = nir_iadd_imm(&b, i, step);
      nir_store_var(&b, acc_var, next_acc, 1);
      nir_store_var(&b, i_var, next_i, 1);
      nir_break_if(&b, make_break_cond(next_i));
   }
   nir_pop_loop(&b, lp);

   nir_store_agx(&b, nir_load_var(&b, acc_var), out, nir_imm_int(&b, 0),
                 .access = ACCESS_NON_READABLE, .base = 0,
                 .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);

   if (enclosing)
      nir_pop_if(&b, enclosing);

   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   return b.shader;
}

} /* namespace */

TEST(AGX3VisionOpts, ExactTailEnclosingPredicateElision)
{
   /* Valid enclosing predicates elide the exact-tail `v == iv0` check in both
    * binary-tail (factor 8, constant start) and scalar exact-tail (factor 4 or
    * runtime start / inclusive bound) paths, while matching reference semantics
    * on zero-trip (skipped), single-trip, and multi-trip inputs. */
   for (bool is_unsigned : {false, true}) {
      for (int step : {-1, 1}) {
         for (bool inclusive : {false, true}) {
            for (bool const_start : {false, true}) {
               for (unsigned factor : {4u, 8u}) {
                  const ExactTailGuard valid_guard =
                     inclusive ? ExactTailGuard::NonStrictContinue
                               : ExactTailGuard::StrictContinue;
                  nir_shader *ref = build_exact_tail_guarded_shader(
                     is_unsigned, inclusive, step, const_start, 40, valid_guard);
                  nir_shader *opt = nir_shader_clone(NULL, ref);
                  SCOPED_TRACE(::testing::Message()
                               << "unsigned=" << is_unsigned << " step=" << step
                               << " inclusive=" << inclusive
                               << " const_start=" << const_start
                               << " factor=" << factor);
                  ASSERT_EQ(count_ieq_instrs(ref), 0u);
                  ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, factor, 320, NULL));
                  nir_validate_shader(opt, "exact tail elision");
                  EXPECT_EQ(count_ieq_instrs(opt), 0u);

                  /* Zero-trip (guard false), single-trip, exact factor, and tail cases. */
                  const uint32_t start = 40;
                  for (int delta : {-2, -1, 0, 1, 2, 3, 4, 7, 8, 9, 16, 17}) {
                     const uint32_t bound = start + (uint32_t)(step * delta);
                     NirExecResult a = exec_loop_nir(ref, start, bound);
                     NirExecResult b = exec_loop_nir(opt, start, bound);
                     EXPECT_FALSE(a.hit_step_limit);
                     EXPECT_FALSE(b.hit_step_limit);
                     EXPECT_EQ(a.iters, b.iters);
                     EXPECT_EQ(a.out_sum, b.out_sum);
                  }
                  ralloc_free(ref);
                  ralloc_free(opt);
               }
            }
         }
      }
   }

   /* Constant-start threshold proofs: `iv0 == 0` with `bound >= 1` (signed &
    * unsigned) and `bound != 0` (unsigned only) elide the fallback check. */
   for (bool is_unsigned : {false, true}) {
      nir_shader *ref = build_exact_tail_guarded_shader(
         is_unsigned, false, 1, true, 0, ExactTailGuard::BoundGeImm, 1);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "exact tail bound >= 1");
      EXPECT_EQ(count_ieq_instrs(opt), 0u);
      for (uint32_t bound : {0u, 1u, 2u, 7u, 8u, 9u, 17u, (uint32_t)-1}) {
         NirExecResult a = exec_loop_nir(ref, 0, bound);
         NirExecResult b = exec_loop_nir(opt, 0, bound);
         EXPECT_EQ(a.iters, b.iters);
         EXPECT_EQ(a.out_sum, b.out_sum);
      }
      ralloc_free(ref);
      ralloc_free(opt);
   }
   {
      nir_shader *ref = build_exact_tail_guarded_shader(
         true, false, 1, true, 0, ExactTailGuard::BoundNeZero);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "exact tail unsigned bound != 0");
      EXPECT_EQ(count_ieq_instrs(opt), 0u);
      for (uint32_t bound : {0u, 1u, 7u, 8u, 15u}) {
         NirExecResult a = exec_loop_nir(ref, 0, bound);
         NirExecResult b = exec_loop_nir(opt, 0, bound);
         EXPECT_EQ(a.iters, b.iters);
         EXPECT_EQ(a.out_sum, b.out_sum);
      }
      ralloc_free(ref);
      ralloc_free(opt);
   }
}

TEST(AGX3VisionOpts, ExactTailEnclosingPredicateControls)
{
   /* 1. Zero-trip / single-trip controls where the enclosing predicate does NOT
    * prove the strict continuation condition: `v == iv0` MUST be retained. */
   for (bool is_unsigned : {false, true}) {
      for (int step : {-1, 1}) {
         for (ExactTailGuard guard :
              {ExactTailGuard::None, ExactTailGuard::NonStrictContinue}) {
            nir_shader *ref = build_exact_tail_guarded_shader(
               is_unsigned, false, step, true, 40, guard);
            nir_shader *opt = nir_shader_clone(NULL, ref);
            ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
            nir_validate_shader(opt, "exact tail retained control");
            EXPECT_EQ(count_ieq_instrs(opt), 1u);

            /* At bound == start, bottom-tested loop runs 1 iteration. */
            for (int delta : {-1, 0, 1, 8, 9}) {
               const uint32_t bound = 40u + (uint32_t)(step * delta);
               NirExecResult a = exec_loop_nir(ref, 40, bound);
               NirExecResult b = exec_loop_nir(opt, 40, bound);
               EXPECT_EQ(a.iters, b.iters);
               EXPECT_EQ(a.out_sum, b.out_sum);
            }
            ralloc_free(ref);
            ralloc_free(opt);
         }
      }
   }

   /* Signed `bound != 0` and signed `bound >= INT32_MIN + 7` do NOT prove
    * `0 < bound` (negative bounds still enter the enclosing if!). */
   {
      nir_shader *ref = build_exact_tail_guarded_shader(
         false, false, 1, true, 0, ExactTailGuard::BoundNeZero);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "signed bound != 0 retains check");
      EXPECT_EQ(count_ieq_instrs(opt), 1u);
      for (uint32_t bound : {(uint32_t)-1, (uint32_t)INT32_MIN, 0u, 1u, 8u}) {
         NirExecResult a = exec_loop_nir(ref, 0, bound);
         NirExecResult b = exec_loop_nir(opt, 0, bound);
         EXPECT_EQ(a.iters, b.iters);
         EXPECT_EQ(a.out_sum, b.out_sum);
      }
      ralloc_free(ref);
      ralloc_free(opt);
   }
   {
      nir_shader *ref = build_exact_tail_guarded_shader(
         false, false, 1, true, 0, ExactTailGuard::BoundGeImm,
         (uint32_t)(INT32_MIN + 7));
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "signed bound >= INT32_MIN + 7 retains check");
      EXPECT_EQ(count_ieq_instrs(opt), 1u);
      for (uint32_t bound : {(uint32_t)-10, 0u, 1u, 8u}) {
         NirExecResult a = exec_loop_nir(ref, 0, bound);
         NirExecResult b = exec_loop_nir(opt, 0, bound);
         EXPECT_EQ(a.iters, b.iters);
         EXPECT_EQ(a.out_sum, b.out_sum);
      }
      ralloc_free(ref);
      ralloc_free(opt);
   }

   /* 2. Signed/unsigned wrap-boundary controls:
    * - Wrong-signedness enclosing guard MUST retain `v == iv0`. */
   {
      nir_shader *ref = build_exact_tail_guarded_shader(
         true, false, 1, false, 0, ExactTailGuard::WrongSignStrict);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 4, 320, NULL));
      nir_validate_shader(opt, "wrong-sign unsigned loop retains check");
      EXPECT_EQ(count_ieq_instrs(opt), 1u);
      /* Signed -1 < 0 is true, unsigned UINT32_MAX < 0 is false; loop runs 1 iter. */
      NirExecResult a = exec_loop_nir(ref, UINT32_MAX, 0u);
      NirExecResult b = exec_loop_nir(opt, UINT32_MAX, 0u);
      EXPECT_EQ(a.iters, 1u);
      EXPECT_EQ(a.iters, b.iters);
      EXPECT_EQ(a.out_sum, b.out_sum);
      ralloc_free(ref);
      ralloc_free(opt);
   }
   {
      nir_shader *ref = build_exact_tail_guarded_shader(
         false, false, 1, false, 0, ExactTailGuard::WrongSignStrict);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 4, 320, NULL));
      nir_validate_shader(opt, "wrong-sign signed loop retains check");
      EXPECT_EQ(count_ieq_instrs(opt), 1u);
      /* Unsigned 0 < 0x80000000 is true, signed 0 < INT32_MIN is false; loop runs 1 iter. */
      NirExecResult a = exec_loop_nir(ref, 0u, (uint32_t)INT32_MIN);
      NirExecResult b = exec_loop_nir(opt, 0u, (uint32_t)INT32_MIN);
      EXPECT_EQ(a.iters, 1u);
      EXPECT_EQ(a.iters, b.iters);
      EXPECT_EQ(a.out_sum, b.out_sum);
      ralloc_free(ref);
      ralloc_free(opt);
   }

   /* Extreme-value threshold controls: `iv0 == extreme` with non-strict bound
    * at the same extreme MUST retain `v == iv0`. */
   struct {
      bool is_unsigned;
      int step;
      uint32_t start;
      ExactTailGuard guard;
      uint32_t guard_imm;
   } extreme_retain[] = {
      {true, 1, UINT32_MAX, ExactTailGuard::BoundGeImm, UINT32_MAX},
      {true, -1, 0u, ExactTailGuard::BoundLeImm, 0u},
      {false, 1, (uint32_t)INT32_MAX, ExactTailGuard::BoundGeImm, (uint32_t)INT32_MAX},
      {false, -1, (uint32_t)INT32_MIN, ExactTailGuard::BoundLeImm, (uint32_t)INT32_MIN},
   };
   for (auto c : extreme_retain) {
      nir_shader *ref = build_exact_tail_guarded_shader(
         c.is_unsigned, false, c.step, true, c.start, c.guard, c.guard_imm);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "extreme threshold retains check");
      EXPECT_EQ(count_ieq_instrs(opt), 1u);
      ralloc_free(ref);
      ralloc_free(opt);
   }

   /* Extreme-value valid strict-continue wrap boundaries (single-trip and
    * underflow/overflow guard boundaries): check elided and exact execution. */
   struct {
      bool is_unsigned;
      int step;
      uint32_t start;
      uint32_t bound;
   } extreme_valid[] = {
      {true, 1, UINT32_MAX - 1, UINT32_MAX},
      {true, 1, 0u, 1u},
      {true, -1, 1u, 0u},
      {true, -1, UINT32_MAX, UINT32_MAX - 1},
      {false, 1, (uint32_t)INT32_MIN, (uint32_t)(INT32_MIN + 1)},
      {false, 1, (uint32_t)(INT32_MAX - 1), (uint32_t)INT32_MAX},
      {false, -1, (uint32_t)(INT32_MIN + 1), (uint32_t)INT32_MIN},
      {false, -1, (uint32_t)INT32_MAX, (uint32_t)(INT32_MAX - 1)},
   };
   for (auto c : extreme_valid) {
      for (unsigned factor : {4u, 8u}) {
         nir_shader *ref = build_exact_tail_guarded_shader(
            c.is_unsigned, false, c.step, false, 0, ExactTailGuard::StrictContinue);
         nir_shader *opt = nir_shader_clone(NULL, ref);
         ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, factor, 320, NULL));
         nir_validate_shader(opt, "extreme valid strict continue");
         EXPECT_EQ(count_ieq_instrs(opt), 0u);
         NirExecResult a = exec_loop_nir(ref, c.start, c.bound);
         NirExecResult b = exec_loop_nir(opt, c.start, c.bound);
         EXPECT_EQ(a.iters, 1u);
         EXPECT_EQ(a.iters, b.iters);
         EXPECT_EQ(a.out_sum, b.out_sum);
         ralloc_free(ref);
         ralloc_free(opt);
      }
   }
}

TEST(AGX3VisionOpts, BinaryTailExactLiveOuts)
{
   for (bool is_unsigned : {false, true}) {
      for (int step : {-1, 1}) {
         for (bool inclusive : {false, true}) {
            for (uint32_t trips : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
                                   8u, 9u, 15u, 16u, 17u, 33u}) {
               const uint32_t start = 40;
               const uint32_t bound = start + step * trips;
               nir_shader *ref = build_counted_sum_shader(is_unsigned, inclusive,
                   step, inclusive, bound, true, start);
               nir_shader *opt = nir_shader_clone(NULL, ref);
               SCOPED_TRACE(::testing::Message() << "unsigned=" << is_unsigned
                            << " step=" << step << " inclusive=" << inclusive
                            << " bound=" << bound);
               ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
               nir_validate_shader(opt, "exact binary tail with two live-outs");
               EXPECT_EQ(count_loops(opt), 1u);
               NirExecResult a = exec_loop_nir(ref, start, bound);
               NirExecResult b = exec_loop_nir(opt, start, bound);
               EXPECT_FALSE(a.hit_step_limit);
               EXPECT_FALSE(b.hit_step_limit);
               EXPECT_EQ(a.iters, b.iters);
               EXPECT_EQ(a.out_sum, b.out_sum);
               ralloc_free(ref);
               ralloc_free(opt);
            }
         }
      }
   }
}

TEST(AGX3VisionOpts, BinaryTailRetainsUnprovenFallback)
{
   struct {
      bool is_unsigned;
      int step;
      uint32_t start;
      uint32_t bound;
      bool const_start;
   } cases[] = {
      {true, 1, UINT32_MAX, 5, true},
      {true, -1, 0, UINT32_MAX - 5, true},
      {false, 1, INT32_MAX, (uint32_t)INT32_MIN + 5, true},
      {false, -1, (uint32_t)INT32_MIN, INT32_MAX - 5, true},
      {true, 1, 40, 47, false},
      {true, -1, 40, 33, false},
   };
   for (auto c : cases) {
      nir_shader *ref = build_counted_sum_shader(c.is_unsigned, false, c.step,
                                                 false, 0,
                                                 c.const_start, c.start);
      nir_shader *opt = nir_shader_clone(NULL, ref);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
      nir_validate_shader(opt, "unproven exact tail");
      EXPECT_EQ(count_loops(opt), 2u);
      NirExecResult a = exec_loop_nir(ref, c.start, c.bound);
      NirExecResult b = exec_loop_nir(opt, c.start, c.bound);
      EXPECT_FALSE(a.hit_step_limit);
      EXPECT_FALSE(b.hit_step_limit);
      EXPECT_EQ(a.iters, b.iters);
      EXPECT_EQ(a.out_sum, b.out_sum);
      ralloc_free(ref);
      ralloc_free(opt);
   }
}

TEST(AGX3VisionOpts, BinaryTailRetainsInclusiveBoundFallback)
{
   for (bool is_unsigned : {false, true}) {
      for (int step : {-1, 1}) {
         const uint32_t extreme =
            step > 0 ? (is_unsigned ? UINT32_MAX : INT32_MAX)
                     : (is_unsigned ? 0 : (uint32_t)INT32_MIN);
         const uint32_t start = extreme - 5 * step;
         for (bool const_bound : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "unsigned=" << is_unsigned
                         << " step=" << step << " const_bound=" << const_bound);
            nir_shader *ref = build_counted_sum_shader(
               is_unsigned, true, step, const_bound, extreme, true, start);
            nir_shader *opt = nir_shader_clone(NULL, ref);
            ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, NULL));
            nir_validate_shader(opt, "inclusive bound keeps scalar tail");
            EXPECT_EQ(count_loops(opt), 2u);

            /* At the directional extreme, the inclusive test always
             * continues. Check that both shaders continue past wrap. */
            NirExecResult a = exec_loop_nir(ref, start, extreme, 64);
            NirExecResult b = exec_loop_nir(opt, start, extreme, 64);
            EXPECT_TRUE(a.hit_step_limit);
            EXPECT_TRUE(b.hit_step_limit);
            EXPECT_EQ(a.iters, b.iters);

            if (!const_bound) {
               const uint32_t finite_bound = start + 3 * step;
               a = exec_loop_nir(ref, start, finite_bound);
               b = exec_loop_nir(opt, start, finite_bound);
               EXPECT_FALSE(a.hit_step_limit);
               EXPECT_FALSE(b.hit_step_limit);
               EXPECT_EQ(a.iters, 4u);
               EXPECT_EQ(a.iters, b.iters);
               EXPECT_EQ(a.out_sum, b.out_sum);
            }
            ralloc_free(ref);
            ralloc_free(opt);
         }
      }
   }
}

TEST(AGX3VisionOpts, Rotated8BitInnerNonZeroStart)
{
   /* Exercise the f >= 8 && loop_has_8bit_load(inner) small-window split on a
    * rotated 8-bit inner loop with a runtime non-zero start iv0 (both positive
    * and negative starts, iv0 >= bound single-iteration rotated edge cases, and
    * near-INT32_MIN/MAX boundaries) across trip counts 1..10. */
   auto build_rot8_nonzero = [&]() {
      nir_builder b = make_compute_shader("rot8_nonzero_start");
      nir_def *kh = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 16);
      nir_def *kx0 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 16);
      nir_def *kx_end = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 16);
      nir_def *src = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

      nir_if *pos = nir_push_if(&b, nir_igt_imm(&b, kh, 0));
      {
         nir_variable *ky = nir_local_variable_create(b.impl, glsl_uint_type(), "ky");
         nir_store_var(&b, ky, nir_imm_int(&b, 0), 1);
         nir_loop *yloop = nir_push_loop(&b);
         {
            nir_def *yv = nir_load_var(&b, ky);
            nir_variable *kx = nir_local_variable_create(b.impl, glsl_uint_type(), "kx");
            nir_store_var(&b, kx, kx0, 1);
            nir_loop *xloop = nir_push_loop(&b);
            {
               nir_def *xv = nir_load_var(&b, kx);
               nir_def *idx = nir_iadd(&b, nir_imul_imm(&b, yv, 32), xv);
               nir_def *b8 = nir_load_agx(
                  &b, 1, 8, src, idx,
                  .access = (gl_access_qualifier)(ACCESS_NON_WRITEABLE |
                                                  ACCESS_CAN_REORDER),
                  .format = PIPE_FORMAT_R8_UINT);
               nir_def *v = nir_u2u32(&b, b8);
               nir_def *mix = nir_ixor(&b, nir_imul_imm(&b, v, 7), nir_iadd(&b, yv, xv));
               nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), mix), 1);

               nir_def *xnext = nir_iadd_imm(&b, xv, 1);
               nir_store_var(&b, kx, xnext, 1);
               nir_if *xex = nir_push_if(&b, nir_ige(&b, xnext, kx_end));
               nir_jump(&b, nir_jump_break);
               nir_pop_if(&b, xex);
            }
            nir_pop_loop(&b, xloop);

            nir_def *ynext = nir_iadd_imm(&b, yv, 1);
            nir_store_var(&b, ky, ynext, 1);
            nir_if *yex = nir_push_if(&b, nir_ige(&b, ynext, kh));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, yex);
         }
         nir_pop_loop(&b, yloop);
      }
      nir_pop_if(&b, pos);

      nir_store_agx(&b, nir_load_var(&b, acc), dst, nir_imm_int(&b, 0),
                    .access = ACCESS_NON_READABLE, .format = PIPE_FORMAT_R32_UINT);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "build_rot8_nonzero");
      return b.shader;
   };

   nir_shader *ref = build_rot8_nonzero();
   nir_shader *opt = nir_shader_clone(NULL, ref);
   unsigned widest = 0;
   ASSERT_TRUE(agx_nir_unroll_runtime_loops(opt, 8, 320, &widest));
   nir_opt_dead_cf(opt);
   nir_opt_copy_prop(opt);
   nir_opt_constant_folding(opt);
   nir_opt_dce(opt);
   nir_validate_shader(opt, "after rotated 8-bit non-zero start peel");
   EXPECT_EQ(widest, 8u);

   /* Verify a straight-line 3x3 8-bit branch was emitted (9+ 8-bit loads, no loop). */
   bool found_3x3 = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(opt);
   std::function<unsigned(struct exec_list *, bool *)> scan =
      [&](struct exec_list *list, bool *has_loop) -> unsigned {
      unsigned loads = 0;
      foreach_list_typed(nir_cf_node, n, node, list) {
         if (n->type == nir_cf_node_block) {
            nir_foreach_instr(instr, nir_cf_node_as_block(n)) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_agx &&
                   nir_instr_as_intrinsic(instr)->def.bit_size == 8)
                  loads++;
            }
         } else if (n->type == nir_cf_node_loop) {
            *has_loop = true;
         } else if (n->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(n);
            bool tl = false, el = false;
            unsigned tloads = scan(&nif->then_list, &tl);
            unsigned eloads = scan(&nif->else_list, &el);
            if (!tl && tloads >= 9)
               found_3x3 = true;
            if (tl || el)
               *has_loop = true;
            loads += tloads + eloads;
         }
      }
      return loads;
   };
   bool top_loop = false;
   scan(&impl->body, &top_loop);
   EXPECT_TRUE(found_3x3);

   struct Case {
      int32_t kh, kx0, kx_end;
   };
   std::vector<Case> cases;
   for (int32_t kh : {1, 3, 4}) {
      for (int32_t trip = 1; trip <= 10; ++trip) {
         cases.push_back({kh, 2, 2 + trip});
         cases.push_back({kh, -3, -3 + trip});
      }
   }
   cases.push_back({3, 5, 5});
   cases.push_back({3, 5, 2});
   cases.push_back({3, -1, -4});
   cases.push_back({3, INT32_MIN, INT32_MIN + 3});
   cases.push_back({3, INT32_MIN, INT32_MIN + 5});
   cases.push_back({3, INT32_MAX - 3, INT32_MAX});
   cases.push_back({3, INT32_MAX - 5, INT32_MAX});
   cases.push_back({3, INT32_MAX - 1, INT32_MAX});

   for (const auto &c : cases) {
      auto r_ref = exec_loop_nir(ref, c.kh, c.kx0, 2048, c.kx_end);
      auto r_opt = exec_loop_nir(opt, c.kh, c.kx0, 2048, c.kx_end);
      EXPECT_FALSE(r_ref.hit_step_limit);
      EXPECT_FALSE(r_opt.hit_step_limit);
      EXPECT_EQ(r_opt.out_sum, r_ref.out_sum)
         << "kh=" << c.kh << " kx0=" << c.kx0 << " kx_end=" << c.kx_end;
      EXPECT_EQ(r_opt.iters, r_ref.iters)
         << "kh=" << c.kh << " kx0=" << c.kx0 << " kx_end=" << c.kx_end;
   }
   ralloc_free(ref);
   ralloc_free(opt);
}

/* --- Wave 8: AGX3B subgroup ballot/lt-mask & ufind_msb, signed pow2 idiv,
 * store_global vectorization, dominating bound guard & single-arm loop unswitch --- */

TEST(AGX3VisionOpts, Wave8BallotRankUsesProducerMaskAndLowWord)
{
   enum class CountForm { Lowered, Exclusive, Inclusive };
   for (CountForm form : {CountForm::Lowered, CountForm::Exclusive,
                          CountForm::Inclusive}) {
      SCOPED_TRACE(static_cast<unsigned>(form));
      for (unsigned word : {0u, 1u}) {
         SCOPED_TRACE(word);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_ballot_rank");
         nir_def *lane = nir_load_subgroup_invocation(&b);
         nir_def *ballot = nir_ballot(&b, 4, 32, nir_imm_true(&b));
         nir_block *ballot_block = nir_def_instr(ballot)->block;
         nir_def *mask_word = nir_channel(&b, ballot, word);

         nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0));
         nir_def *count;
         if (form == CountForm::Lowered) {
            nir_def *lt_mask =
               nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, -1), lane));
            count = nir_bit_count(&b, nir_iand(&b, mask_word, lt_mask));
         } else {
            nir_def *zero = nir_imm_int(&b, 0);
            nir_def *mask = nir_vec4(&b, mask_word, zero, zero, zero);
            count = form == CountForm::Exclusive
                     ? nir_ballot_bit_count_exclusive(&b, mask)
                     : nir_ballot_bit_count_inclusive(&b, mask);
         }
         nir_store_global(&b, count, nir_imm_int64(&b, 0x1000), .align_mul = 4);
         nir_pop_if(&b, NULL);

         agx_nir_lower_subgroups_g17p(b.shader);
         NIR_PASS(_, b.shader, nir_opt_dce);
         nir_validate_shader(b.shader, "wave8 ballot rank");

         unsigned ranks = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_active_subgroup_invocation_agx) {
                  EXPECT_EQ(block, ballot_block);
                  ranks++;
               }
            }
         }
         EXPECT_EQ(ranks, word == 0 ? 1u : 0u);
         ralloc_free(b.shader);
      }
   }
}

TEST(AGX3VisionOpts, Wave8InclusiveCountReusedRankAfterIf)
{
   /* The inclusive count after the if reuses the rank in front of ballot A.
    * The count of ballot B inside the if is rewritten first and leaves the
    * builder cursor in the then-block, so the +1 has to be placed at the
    * inclusive count or it does not dominate its use. The rank rewrite runs
    * on compute shaders for every target.
    */
   for (unsigned target = 0; target < 3; ++target) {
      SCOPED_TRACE(target);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_inclusive_rank_reuse");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *ballot_a = nir_ballot(&b, 4, 32, nir_imm_true(&b));
      nir_def *mask_a =
         nir_vec4(&b, nir_channel(&b, ballot_a, 0), zero, zero, zero);
      nir_store_global(&b, nir_ballot_bit_count_exclusive(&b, mask_a),
                       nir_imm_int64(&b, 0x1000), .align_mul = 4);

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0));
      nir_def *ballot_b = nir_ballot(&b, 4, 32, nir_imm_true(&b));
      nir_def *mask_b =
         nir_vec4(&b, nir_channel(&b, ballot_b, 0), zero, zero, zero);
      nir_store_global(&b, nir_ballot_bit_count_exclusive(&b, mask_b),
                       nir_imm_int64(&b, 0x2000), .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_intrinsic_instr *store =
         nir_store_global(&b, nir_ballot_bit_count_inclusive(&b, mask_a),
                          nir_imm_int64(&b, 0x3000), .align_mul = 4);

      if (target == 0)
         agx_nir_lower_subgroups(b.shader);
      else if (target == 1)
         agx_nir_lower_subgroups_g17p(b.shader);
      else
         agx_nir_lower_subgroups_m5(b.shader, true, true);

      /* nir_validate_shader() is a no-op without asserts, so check the
       * dominance of the stored value directly as well.
       */
      nir_metadata_require(b.impl, nir_metadata_dominance);
      bool dominated = nir_block_dominates(nir_def_block(store->src[0].ssa),
                                           store->instr.block);
      EXPECT_TRUE(dominated);
      if (!dominated) {
         ralloc_free(b.shader);
         continue;
      }
      nir_validate_shader(b.shader, "wave8 inclusive rank reuse");

      /* One rank per ballot: the inclusive count reused ballot A's. */
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned ranks = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            ranks += instr->type == nir_instr_type_intrinsic &&
                     nir_instr_as_intrinsic(instr)->intrinsic ==
                        nir_intrinsic_load_active_subgroup_invocation_agx;
         }
      }
      EXPECT_EQ(ranks, 2u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, Wave8Agx3bSubgroupBallotLtMaskAndFirstInv)
{
   /* Compute shader: bit_count(ballot(true) & ~(0xffffffff << (lane & 31)))
    * and bit_count(ballot(true) & ((1 << (lane & 31)) - 1)) must lower to
    * load_active_subgroup_invocation_agx with zero remaining ballots. */
   for (unsigned form = 0; form < 2; form++) {
      SCOPED_TRACE(form);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_ballot_lt");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *lane_m = nir_iand_imm(&b, lane, 31);
      nir_def *lt_mask = form == 0
         ? nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, -1), lane_m))
         : nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), lane_m), -1);
      nir_def *bal = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *cnt = nir_bit_count(&b, nir_iand(&b, bal, lt_mask));
      nir_store_global(&b, cnt, nir_imm_int64(&b, 0x1000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 ballot lt compute");

      unsigned ballots = 0, active_inv = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            ballots += (op == nir_intrinsic_ballot);
            active_inv += (op == nir_intrinsic_load_active_subgroup_invocation_agx);
         }
      }
      EXPECT_EQ(ballots, 0u);
      EXPECT_EQ(active_inv, 1u);
      ralloc_free(b.shader);
   }

   /* Negative: fragment shader (helper lanes may exist) MUST NOT trigger. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "wave8_ballot_lt_fs");
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *lt_mask = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, -1), lane));
      nir_def *bal = nir_ballot(&b, 1, 32, nir_imm_true(&b));
      nir_def *cnt = nir_bit_count(&b, nir_iand(&b, bal, lt_mask));
      nir_store_global(&b, cnt, nir_imm_int64(&b, 0x1000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 ballot lt fragment");

      unsigned ballots = 0, active_inv = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            ballots += (op == nir_intrinsic_ballot);
            active_inv += (op == nir_intrinsic_load_active_subgroup_invocation_agx);
         }
      }
      EXPECT_EQ(ballots, 1u);
      EXPECT_EQ(active_inv, 0u);
      ralloc_free(b.shader);
   }

   /* AGX3B emulates_ufind_msb=true: first_invocation and vote_ieq lower via
    * bit_count(first_bit - 1) with zero ufind_msb/find_lsb ops. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_first_inv_agx3b");
      nir_def *v = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_def *first = nir_read_first_invocation(&b, v);
      nir_def *eq = nir_b2i32(&b, nir_vote_ieq(&b, 1, v));
      nir_store_global(&b, nir_iadd(&b, first, eq), nir_imm_int64(&b, 0x2000), .align_mul = 4);

      agx_nir_lower_subgroups_g17p(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 first_inv agx3b");

      unsigned ufind = 0, bit_counts = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            ufind += (op == nir_op_ufind_msb || op == nir_op_find_lsb);
            bit_counts += (op == nir_op_bit_count);
         }
      }
      EXPECT_EQ(ufind, 0u);
      EXPECT_GE(bit_counts, 2u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, Wave8FoldSignedPow2Idiv)
{
   /* Test folding imul(imin(imax(a, -1), 1), ushr(iabs(a), k)) for k in [1, 30]
    * and verify exactness across boundary values including INT32_MIN. */
   const int32_t samples[] = {
      INT32_MIN, INT32_MIN + 1, -1025, -1024, -257, -256, -255,
      -3, -2, -1, 0, 1, 2, 3, 255, 256, 257, 1024, INT32_MAX - 1, INT32_MAX
   };

   for (unsigned k : {1u, 4u, 8u, 16u, 30u}) {
      SCOPED_TRACE(k);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_signed_pow2_idiv");
      nir_def *a = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_def *sgn = nir_imin(&b, nir_imax(&b, a, nir_imm_int(&b, -1)), nir_imm_int(&b, 1));
      nir_def *mag = nir_ushr_imm(&b, nir_iabs(&b, a), k);
      nir_def *res = nir_imul(&b, sgn, mag);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x2000), .align_mul = 4);

      EXPECT_TRUE(agx_nir_fuse_algebraic_late(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 signed pow2 idiv");

      unsigned imuls = 0, iabses = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            imuls += (op == nir_op_imul);
            iabses += (op == nir_op_iabs);
         }
      }
      EXPECT_EQ(imuls, 0u);
      EXPECT_EQ(iabses, 0u);

      /* Algebraic oracle: (a + ((a >> 31) >>> (32 - k))) >> k == sign(a) * (|a| >> k) */
      for (int32_t v : samples) {
         int32_t sgn_v = v < 0 ? -1 : (v > 0 ? 1 : 0);
         uint32_t abs_v = v == INT32_MIN ? 0x80000000u : (uint32_t)(v < 0 ? -v : v);
         int32_t ref_v = (int32_t)((uint32_t)sgn_v * (abs_v >> k));
         uint32_t bias = ((uint32_t)(v >> 31)) >> (32u - k);
         int32_t folded_v = ((int32_t)((uint32_t)v + bias)) >> k;
         EXPECT_EQ(folded_v, ref_v) << "v=" << v << " k=" << k;
      }
      ralloc_free(b.shader);
   }

   /* Negative: k = 31 must NOT fold (32 - 31 = 1, INT32_MIN + 0x7fffffff overflows). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_signed_pow2_idiv_k31");
      nir_def *a = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000), .align_mul = 4);
      nir_def *sgn = nir_imin(&b, nir_imax(&b, a, nir_imm_int(&b, -1)), nir_imm_int(&b, 1));
      nir_def *mag = nir_ushr_imm(&b, nir_iabs(&b, a), 31);
      nir_def *res = nir_imul(&b, sgn, mag);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x2000), .align_mul = 4);

      agx_nir_fuse_algebraic_late(b.shader);
      NIR_PASS(_, b.shader, nir_opt_dce);
      unsigned imuls = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_imul)
               imuls++;
         }
      }
      EXPECT_EQ(imuls, 1u);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, Wave8SwarW8ByteSumWithVectorAddends)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_swar_vector_addends");
   nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
   nir_def *index = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *bytes = nir_load_agx(&b, 4, 8, base, index,
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
   nir_def *words = nir_load_global(&b, 4, 32, base, .align_mul = 4);
   nir_def *sum = nir_channel(&b, words, 0);
   for (unsigned c = 1; c < 4; ++c)
      sum = nir_iadd(&b, sum, nir_channel(&b, words, c));
   for (unsigned c = 0; c < 4; ++c)
      sum = nir_iadd(&b, sum, nir_u2u32(&b, nir_channel(&b, bytes, c)));
   nir_intrinsic_instr *store = nir_store_global(&b, sum, base, .align_mul = 4);

   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   EXPECT_TRUE(agx_nir_fold_w8_byte_sum(b.shader));
   EXPECT_EQ(store->src[0].ssa->num_components, 1u);
   if (store->src[0].ssa->num_components == 1) {
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 SWAR vector addends");
   }
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, Wave8SwarW8ByteSum)
{
   /* Positive 1: two u8x4 R8_UINT loads summed into an accumulator -> SWAR. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_swar_u8x4");
      nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
      nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
      nir_def *acc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12));

      nir_def *l0 = nir_load_agx(&b, 4, 8, base, idx,
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
      nir_def *l1 = nir_load_agx(&b, 4, 8, base, nir_iadd_imm(&b, idx, 4),
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, l0, c)));
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, l1, c)));
      nir_store_global(&b, acc, base, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      EXPECT_TRUE(agx_nir_fold_w8_byte_sum(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 swar u8x4");

      unsigned packed_loads = 0, old_u8_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_agx)
               continue;
            if (intr->def.bit_size == 32 && intr->def.num_components == 1 &&
                ((nir_intrinsic_base(intr) & AGX_NIR_MEMORY_PACKED_COUNT_MASK) >>
                 AGX_NIR_MEMORY_PACKED_COUNT_SHIFT) == 4)
               packed_loads++;
            else if (intr->def.bit_size == 8)
               old_u8_loads++;
         }
      }
      EXPECT_EQ(packed_loads, 2u);
      EXPECT_EQ(old_u8_loads, 0u);
      ralloc_free(b.shader);
   }

   /* Positive 2: two u8x3 R8_UINT loads summed without initial acc -> SWAR. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_swar_u8x3");
      nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
      nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));

      nir_def *l0 = nir_load_agx(&b, 3, 8, base, idx,
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
      nir_def *l1 = nir_load_agx(&b, 3, 8, base, nir_iadd_imm(&b, idx, 16),
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
      nir_def *sum = nir_iadd(&b, nir_u2u32(&b, nir_channel(&b, l0, 0)),
                                  nir_u2u32(&b, nir_channel(&b, l0, 1)));
      sum = nir_iadd(&b, sum, nir_u2u32(&b, nir_channel(&b, l0, 2)));
      for (unsigned c = 0; c < 3; ++c)
         sum = nir_iadd(&b, sum, nir_u2u32(&b, nir_channel(&b, l1, c)));
      nir_store_global(&b, sum, base, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      EXPECT_TRUE(agx_nir_fold_w8_byte_sum(b.shader));
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "wave8 swar u8x3");

      unsigned packed_loads = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_agx &&
                   ((nir_intrinsic_base(intr) & AGX_NIR_MEMORY_PACKED_COUNT_MASK) >>
                    AGX_NIR_MEMORY_PACKED_COUNT_SHIFT) == 3)
                  packed_loads++;
            }
         }
      }
      EXPECT_EQ(packed_loads, 2u);
      ralloc_free(b.shader);
   }

   /* Negative: single u8x3 load, coherent u8x4 load, or partial lane use must stay intact. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "wave8_swar_neg");
      nir_def *base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0));
      nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));

      nir_def *s3 = nir_load_agx(&b, 3, 8, base, idx,
                                 .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                 .format = PIPE_FORMAT_R8_UINT);
      nir_def *coh = nir_load_agx(&b, 4, 8, base, nir_iadd_imm(&b, idx, 4),
                                  .access = ACCESS_COHERENT,
                                  .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                  .format = PIPE_FORMAT_R8_UINT);
      nir_def *part = nir_load_agx(&b, 4, 8, base, nir_iadd_imm(&b, idx, 8),
                                   .base = AGX_NIR_MEMORY_INDEX_BYTES,
                                   .format = PIPE_FORMAT_R8_UINT);
      nir_def *acc = nir_u2u32(&b, nir_channel(&b, s3, 0));
      acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, s3, 1)));
      acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, s3, 2)));
      for (unsigned c = 0; c < 4; ++c)
         acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, coh, c)));
      acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, part, 0)));
      acc = nir_iadd(&b, acc, nir_u2u32(&b, nir_channel(&b, part, 1)));
      nir_store_global(&b, acc, base, .align_mul = 4);

      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      EXPECT_FALSE(agx_nir_fold_w8_byte_sum(b.shader));
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, MergeWordLoadsSkipsCoherent)
{
   auto make_load = [](agx_builder *b, agx_index base, agx_index idx,
                       int32_t byte_off, bool coherent) {
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *I = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32, 1,
                                        2, coherent);
      I->memory_byte_offset = byte_off;
      return dst;
   };

   /* Coherent (including SPIR-V volatile) loads must never be merged. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx = agx_mov_imm(b, 32, 3);
      agx_index l0 = make_load(b, base, idx, 0, true);
      agx_index l1 = make_load(b, base, idx, 4, true);
      agx_unit_test(b, agx_iadd(b, l0, l1, 0));

      EXPECT_FALSE(agx3_merge_m5_word_loads(b->shader));

      unsigned loads = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            loads++;
            EXPECT_EQ(I->mask, 1u);
            EXPECT_TRUE(I->coherent);
         }
      }
      EXPECT_EQ(loads, 2u);
      ralloc_free(mem);
   }

   /* Non-coherent consecutive scalar loads on AGX3C fragment still merge. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx = agx_mov_imm(b, 32, 3);
      agx_index l0 = make_load(b, base, idx, 0, false);
      agx_index l1 = make_load(b, base, idx, 4, false);
      agx_unit_test(b, agx_iadd(b, l0, l1, 0));

      EXPECT_TRUE(agx3_merge_m5_word_loads(b->shader));

      unsigned loads = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            loads++;
            EXPECT_EQ(I->mask, 0x3u);
            EXPECT_FALSE(I->coherent);
         }
      }
      EXPECT_EQ(loads, 1u);
      ralloc_free(mem);
   }
}

TEST(AGX3VisionOpts, MergeWordLoadsVectorsAndAcrossIcmpsel)
{
   auto make_vec_load = [](agx_builder *b, agx_index base, agx_index idx,
                           int32_t byte_off, unsigned comps) {
      agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, comps);
      agx_instr *I = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                        BITFIELD_MASK(comps), 2, false);
      I->memory_byte_offset = byte_off;
      return dst;
   };

   /* 0: xy + xy across ICMPSEL bounds checks -> xyzw (mask 0xf).
    * 1: xy + x -> xyz (mask 0x7).
    * 2: xyz + x -> xyzw (mask 0xf).
    * 3: xy + xy separated by store -> stays 2 loads (mask 0x3 each).
    * 4: xy + xy separated by >8 non-bounds ALU ops -> stays 2 loads.
    * 5: emit_agx3d (G18G) keeps existing scalar-only merging -> stays 2 loads. */
   for (unsigned mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.emit_agx3d = (mode == 5);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx = agx_mov_imm(b, 32, 3);
      agx_index bound = agx_mov_imm(b, 32, 64);

      const unsigned c0 = mode == 2 ? 3 : 2;
      const unsigned c1 = (mode == 1 || mode == 2) ? 1 : 2;
      agx_index l0 = make_vec_load(b, base, idx, 0, c0);
      agx_instr *sp0 = agx_split(b, c0, l0);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned c = 0; c < c0; ++c) {
         sp0->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
         if (mode == 0) {
            /* Intervening bounds ICMPSELs must not block merging. */
            for (unsigned rep = 0; rep < 4; ++rep) {
               agx_index clamped = agx_temp(b->shader, AGX_SIZE_32);
               agx_icmpsel_to(b, clamped, idx, bound, sp0->dest[c],
                              agx_zero(), AGX_ICOND_ULT);
               acc = clamped;
            }
         }
      }

      if (mode == 3) {
         agx_device_store(b, sp0->dest[0], base, idx, AGX_FORMAT_I32, 1, 2,
                          false);
      } else if (mode == 4) {
         for (unsigned k = 0; k < 20; ++k)
            acc = agx_iadd(b, acc, sp0->dest[0], 0);
      }

      agx_index l1 = make_vec_load(b, base, idx, 4 * (int32_t)c0, c1);
      if (c1 > 1) {
         agx_instr *sp1 = agx_split(b, c1, l1);
         for (unsigned c = 0; c < c1; ++c) {
            sp1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
            acc = agx_iadd(b, acc, sp1->dest[c], 0);
         }
      } else {
         acc = agx_iadd(b, acc, l1, 0);
      }
      agx_unit_test(b, agx_iadd(b, acc, sp0->dest[0], 0));

      const bool expect_merge = mode < 3;
      EXPECT_EQ(agx3_merge_m5_word_loads(b->shader), expect_merge);
      if (expect_merge) {
         agx_opt_collect_split(b->shader);
         agx_dce(b->shader, true);
      }

      unsigned loads = 0;
      unsigned mask_seen = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            loads++;
            mask_seen = I->mask;
         }
      }
      EXPECT_EQ(loads, expect_merge ? 1u : 2u);
      if (expect_merge)
         EXPECT_EQ(mask_seen, mode == 1 ? 0x7u : 0xfu);
      agx_validate(b->shader, "merge word loads");
      ralloc_free(mem);
   }
}

TEST(AGX3VisionOpts, MergeWordLoadsPreservesScalarG18gDistance)
{
   for (bool emit_agx3d : {false, true}) {
      SCOPED_TRACE(emit_agx3d);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.emit_agx3d = emit_agx3d;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index idx = agx_mov_imm(b, 32, 3);
      auto load_word = [&](int32_t byte_offset) {
         agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *load =
            agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32, 1, 2, false);
         load->memory_byte_offset = byte_offset;
         return dst;
      };

      agx_index acc = load_word(0);
      /* The first pair spans five instructions. G18G stops there, while the
       * full four-word run fits M5's distance budget. */
      for (unsigned i = 0; i < 4; ++i)
         acc = agx_iadd(b, acc, idx, 0);
      agx_index word1 = load_word(4);
      agx_index word2 = load_word(8);
      agx_index word3 = load_word(12);
      acc = agx_iadd(b, acc, word1, 0);
      acc = agx_iadd(b, acc, word2, 0);
      agx_unit_test(b, agx_iadd(b, acc, word3, 0));

      EXPECT_TRUE(agx3_merge_m5_word_loads(b->shader));
      std::vector<unsigned> masks;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            masks.push_back(I->mask);
      }

      const std::vector<unsigned> expected =
         emit_agx3d ? std::vector<unsigned>{0x1, 0x3, 0x1}
                    : std::vector<unsigned>{0xf};
      EXPECT_EQ(masks, expected);
      agx_validate(b->shader, "merge word load distances");
      ralloc_free(mem);
   }
}

TEST(AGX3VisionOpts, MergeWordLoadsAgx3bVertexComputeOccupancyGuard)
{
   for (mesa_shader_stage stage : {MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE}) {
      /* With ample headroom inside the 104-half occupancy step, four
       * consecutive scalar word loads merge into a single vec4 load. */
      {
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         b->shader->key = &key;
         b->shader->stage = stage;

         agx_index base = agx_uniform(0, AGX_SIZE_64);
         agx_index idx = agx_mov_imm(b, 32, 3);
         auto load_word = [&](int32_t off) {
            agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_instr *I = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                              1, 2, false);
            I->memory_byte_offset = off;
            return dst;
         };

         agx_index l0 = load_word(0);
         agx_index l1 = load_word(4);
         agx_index l2 = load_word(8);
         agx_index l3 = load_word(12);
         agx_index sum = agx_iadd(b, agx_iadd(b, l0, l1, 0),
                                  agx_iadd(b, l2, l3, 0), 0);
         agx_unit_test(b, sum);

         EXPECT_TRUE(agx3_merge_m5_word_loads(b->shader));
         unsigned loads = 0;
         agx_foreach_instr_global(b->shader, I) {
            if (I->op == AGX_OPCODE_DEVICE_LOAD) {
               loads++;
               EXPECT_EQ(I->mask, 0xfu);
            }
         }
         EXPECT_EQ(loads, 1u);
         agx_validate(b->shader, "agx3b vs/cs word load merge");
         ralloc_free(mem);
      }

      /* Right at the 104-half occupancy ceiling (102 halves live across
       * sequential word loads), merging into a wider vector must not push
       * register demand past the baseline ceiling. */
      {
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         b->shader->key = &key;
         b->shader->stage = stage;

         agx_index base = agx_uniform(0, AGX_SIZE_64);
         agx_index idx = agx_mov_imm(b, 32, 3);
         std::vector<agx_index> held;
         for (unsigned i = 0; i < 48; ++i)
            held.push_back(agx_mov_imm(b, 32, 100 + i));

         auto load_word = [&](int32_t off) {
            agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
            agx_instr *I = agx_device_load_to(b, dst, base, idx, AGX_FORMAT_I32,
                                              1, 2, false);
            I->memory_byte_offset = off;
            return dst;
         };

         agx_index acc = load_word(0);
         acc = agx_iadd(b, acc, load_word(4), 0);
         acc = agx_iadd(b, acc, load_word(8), 0);
         acc = agx_iadd(b, acc, load_word(12), 0);
         for (agx_index h : held)
            acc = agx_iadd(b, acc, h, 0);
         agx_unit_test(b, acc);

         agx_compute_liveness(b->shader);
         const unsigned before_demand =
            agx_calc_register_demand(b->shader, false);
         ASSERT_GE(before_demand, 100u);
         ASSERT_LE(before_demand, 104u);

         agx3_merge_m5_word_loads(b->shader);
         agx_validate(b->shader, "agx3b vs/cs word load occ guard");
         agx_compute_liveness(b->shader);
         EXPECT_LE(agx_calc_register_demand(b->shader, false), before_demand);
         ralloc_free(mem);
      }
   }
}

TEST(AGX3VisionOpts, BinaryTailChunksSkippedLocallyWithoutDontFlatten)
{
   nir_shader *shader =
      build_counted_sum_shader(true, false, 1, false, 0, true, 0);

   ASSERT_TRUE(agx_nir_unroll_runtime_loops(shader, 8, 320, NULL));
   nir_validate_shader(shader, "after unroll");

   unsigned tail_ifs = 0;
   unsigned dont_flatten_ifs = 0;
   nir_foreach_function_impl(impl, shader) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            tail_ifs++;
            if (nif->control == nir_selection_control_dont_flatten)
               dont_flatten_ifs++;
         }
      }
   }
   EXPECT_GE(tail_ifs, 3u);
   EXPECT_EQ(dont_flatten_ifs, 0u);
   EXPECT_FALSE(agx_nir_opt_flatten_loads(shader, 64, 4));

   unsigned remaining_ifs = 0;
   nir_foreach_function_impl(impl, shader) {
      foreach_list_typed(nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if)
            remaining_ifs++;
      }
   }
   EXPECT_EQ(remaining_ifs, tail_ifs);
   ralloc_free(shader);
}

TEST(AGX3VisionOpts, MergeGlobalWordsStoresAndHazards)
{
   /* Positive 1: 4 contiguous 8-bit, 16-bit, and 32-bit stores in forward,
    * reverse, and permuted program order coalesce into one vec4 store_global. */
   for (unsigned bits : {8u, 16u, 32u}) {
      const unsigned elem_bytes = bits / 8u;
      const unsigned orders[3][4] = {
         {0, 1, 2, 3},
         {3, 2, 1, 0},
         {2, 0, 3, 1},
      };
      for (unsigned ord = 0; ord < 3; ++ord) {
         SCOPED_TRACE(bits);
         SCOPED_TRACE(ord);
         nir_builder b = make_compute_shader("merge_global_stores_pos");
         nir_def *base = make_desc_base(&b, 4);
         nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *off = nir_imul_imm(&b, idx, elem_bytes * 4u);
         for (unsigned k = 0; k < 4; ++k) {
            unsigned lane = orders[ord][k];
            nir_def *v32 = nir_iadd_imm(&b, idx, lane + 10);
            nir_def *val = bits == 8    ? nir_u2u8(&b, v32)
                           : bits == 16 ? nir_u2u16(&b, v32)
                                        : v32;
            nir_def *addr = make_buffer_addr(
               &b, base, nir_iadd_imm(&b, off, lane * elem_bytes));
            nir_intrinsic_instr *st = nir_store_global(&b, val, addr);
            nir_intrinsic_set_write_mask(st, 1);
            nir_intrinsic_set_access(st, ACCESS_NON_READABLE);
            nir_intrinsic_set_align(st, elem_bytes, 0);
         }

         EXPECT_TRUE(agx_nir_merge_global_words(b.shader));
         nir_validate_shader(b.shader, "merge global stores pos");

         unsigned stores = 0, vec4 = 0;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_global) {
                  stores++;
                  if (nir_src_num_components(intr->src[0]) == 4 &&
                      nir_src_bit_size(intr->src[0]) == bits)
                     vec4++;
               }
            }
         }
         EXPECT_EQ(stores, 1u);
         EXPECT_EQ(vec4, 1u);
         ralloc_free(b.shader);
      }
   }

   /* Positive 2: runtime-unrolled counted loop with a runtime-biased 32-bit
    * offset retains 8 scalar stores after unrolling (no non-wrap proof for
    * nir_opt_load_store_vectorize); agx_nir_merge_global_words coalesces them
    * into 2 vec4 stores and compiles cleanly on AGX3B and AGX3C. */
   for (unsigned bits : {8u, 32u}) {
      SCOPED_TRACE(bits);
      const unsigned elem_bytes = bits / 8u;
      nir_builder b = make_compute_shader("merge_unrolled_loop_stores");
      nir_def *src_base = make_desc_base(&b, 4);
      nir_def *dst_base = make_desc_base(&b, 6);
      nir_def *bias = load_push_word(&b, 0, 16);
      nir_def *n = load_push_word(&b, 4, 16);

      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_loop *lp = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, iv);
         nir_break_if(&b, nir_uge(&b, i, n));
         nir_def *elem = nir_iadd(&b, bias, i);
         nir_def *boff =
            elem_bytes == 1 ? elem : nir_imul_imm(&b, elem, elem_bytes);
         nir_def *v = nir_load_global(&b, 1, bits, make_buffer_addr(&b, src_base, boff));
         nir_intrinsic_instr *ld = nir_def_as_intrinsic(v);
         nir_intrinsic_set_access(
            ld, (gl_access_qualifier)(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER));
         nir_intrinsic_set_align(ld, elem_bytes, 0);
         nir_def *outv = nir_ixor(&b, v, nir_imm_intN_t(&b, 0x5a, bits));
         nir_intrinsic_instr *st =
            nir_store_global(&b, outv, make_buffer_addr(&b, dst_base, boff));
         nir_intrinsic_set_write_mask(st, 1);
         nir_intrinsic_set_access(st, ACCESS_NON_READABLE);
         nir_intrinsic_set_align(st, elem_bytes, 0);
         nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, lp);

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);

      ASSERT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
      NIR_PASS(_, b.shader, nir_opt_algebraic);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(_, b.shader, nir_opt_dce);
      ASSERT_TRUE(agx_nir_merge_global_words(b.shader));
      nir_validate_shader(b.shader, "merge unrolled loop stores");

      unsigned vec4_stores = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_global &&
                   nir_src_num_components(intr->src[0]) == 4 &&
                   nir_src_bit_size(intr->src[0]) == bits)
                  vec4_stores++;
            }
         }
      }
      EXPECT_GE(vec4_stores, 2u);
      ralloc_free(b.shader);
   }

   /* Negative 1: intervening mutable load_global (RAW hazard) MUST NOT merge. */
   {
      nir_builder b = make_compute_shader("merge_store_raw_hazard");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *a0 = make_buffer_addr(&b, base, idx);
      nir_def *a1 = make_buffer_addr(&b, base, nir_iadd_imm(&b, idx, 1));
      nir_intrinsic_instr *s0 = nir_store_global(&b, nir_imm_intN_t(&b, 1, 8), a0);
      nir_intrinsic_set_write_mask(s0, 1);
      nir_intrinsic_set_align(s0, 1, 0);
      nir_def *ld = nir_load_global(&b, 1, 8, a0);
      nir_intrinsic_set_align(nir_def_as_intrinsic(ld), 1, 0);
      nir_intrinsic_instr *s1 = nir_store_global(&b, ld, a1);
      nir_intrinsic_set_write_mask(s1, 1);
      nir_intrinsic_set_align(s1, 1, 0);

      EXPECT_FALSE(agx_nir_merge_global_words(b.shader));
      nir_validate_shader(b.shader, "merge store raw hazard");
      ralloc_free(b.shader);
   }

   /* Negative 2:
    * 0: intervening workgroup barrier
    * 1: duplicate offset (0, 0)
    * 2: trailing duplicate offset (0, 1, 1)
    * 3: ACCESS_COHERENT
    * 4: ACCESS_VOLATILE
    * 5: intervening store_global to another (potentially aliasing) base
    * 6: intervening terminate_if */
   for (unsigned mode = 0; mode < 7; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = make_compute_shader("merge_store_neg");
      nir_def *base = make_desc_base(&b, 4);
      nir_def *other_base = make_desc_base(&b, 6);
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      gl_access_qualifier acc =
         mode == 3   ? (gl_access_qualifier)(ACCESS_NON_READABLE | ACCESS_COHERENT)
         : mode == 4 ? (gl_access_qualifier)(ACCESS_NON_READABLE | ACCESS_VOLATILE)
                     : ACCESS_NON_READABLE;
      nir_def *a0 = make_buffer_addr(&b, base, idx);
      nir_def *a1 =
         make_buffer_addr(&b, base, nir_iadd_imm(&b, idx, mode == 1 ? 0 : 1));
      nir_intrinsic_instr *s0 = nir_store_global(&b, nir_imm_intN_t(&b, 7, 8), a0);
      nir_intrinsic_set_write_mask(s0, 1);
      nir_intrinsic_set_access(s0, acc);
      nir_intrinsic_set_align(s0, 1, 0);

      if (mode == 0) {
         nir_intrinsic_set_execution_scope(nir_barrier(&b), SCOPE_WORKGROUP);
      } else if (mode == 5) {
         nir_intrinsic_instr *alias = nir_store_global(
            &b, nir_imm_intN_t(&b, 3, 8), make_buffer_addr(&b, other_base, idx));
         nir_intrinsic_set_write_mask(alias, 1);
         nir_intrinsic_set_access(alias, ACCESS_NON_READABLE);
         nir_intrinsic_set_align(alias, 1, 0);
      } else if (mode == 6) {
         nir_terminate_if(&b, nir_ieq_imm(&b, idx, 0));
      }

      nir_intrinsic_instr *s1 = nir_store_global(&b, nir_imm_intN_t(&b, 9, 8), a1);
      nir_intrinsic_set_write_mask(s1, 1);
      nir_intrinsic_set_access(s1, acc);
      nir_intrinsic_set_align(s1, 1, 0);

      if (mode == 2) {
         nir_intrinsic_instr *s2 = nir_store_global(&b, nir_imm_intN_t(&b, 11, 8), a1);
         nir_intrinsic_set_write_mask(s2, 1);
         nir_intrinsic_set_access(s2, acc);
         nir_intrinsic_set_align(s2, 1, 0);
      }

      EXPECT_FALSE(agx_nir_merge_global_words(b.shader));
      nir_validate_shader(b.shader, "merge store neg");
      ralloc_free(b.shader);
   }
}

static unsigned
count_loops_in_cf_list(struct exec_list *list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         n++;
         n += count_loops_in_cf_list(&nir_cf_node_as_loop(node)->body);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_loops_in_cf_list(&nif->then_list);
         n += count_loops_in_cf_list(&nif->else_list);
      }
   }
   return n;
}

static unsigned
count_nested_inner_loops(struct exec_list *list, unsigned depth = 0)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         if (depth > 0)
            n++;
         n += count_nested_inner_loops(&nir_cf_node_as_loop(node)->body,
                                       depth + 1);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_nested_inner_loops(&nif->then_list, depth);
         n += count_nested_inner_loops(&nif->else_list, depth);
      }
   }
   return n;
}

TEST(AGX3VisionOpts, SingleArmLoopUnswitchNeverDuplicatesInnerLoop)
{
   /* Test both arm polarities: one arm is a compact border fast-path (<= 16
    * ops) and the opposite arm contains the sole nested inner loop (>= 8 ops).
    * Use a data-dependent inner loop step so runtime loop unrolling leaves
    * the inner loop intact, proving unswitch_uniform_ifs() never duplicates
    * the inner loop and immediately eliminates its dead copy. */
   for (bool inner_in_else : {true, false}) {
      SCOPED_TRACE(inner_in_else);
      nir_builder b = make_compute_shader("single_arm_unswitch_nodup");
      nir_def *border = nir_ieq_imm(&b, load_push_word(&b, 0, 16), 0);
      nir_def *w = load_push_word(&b, 4, 16);
      nir_def *ksize = load_push_word(&b, 8, 16);
      nir_def *src = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 6);

      nir_variable *xv = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, xv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, xv);
         nir_break_if(&b, nir_uge(&b, x, w));
         auto emit_small = [&]() {
            nir_store_var(&b, acc, nir_iadd_imm(&b, nir_load_var(&b, acc), 1), 1);
         };
         auto emit_inner = [&]() {
            nir_variable *kv = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
            nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
            nir_loop *inner = nir_push_loop(&b);
            {
               nir_def *k = nir_load_var(&b, kv);
               nir_break_if(&b, nir_uge(&b, k, ksize));
               nir_def *t1 = nir_imul_imm(&b, k, 3);
               nir_def *t2 = nir_iadd(&b, t1, x);
               nir_def *t3 = nir_ixor(&b, t2, ksize);
               nir_def *v = load_u32_agx(&b, src, t3);
               nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
               /* Data-dependent step keeps analyze_loop from unrolling inner. */
               nir_def *step = nir_iadd_imm(&b, nir_iand_imm(&b, v, 3), 1);
               nir_store_var(&b, kv, nir_iadd(&b, k, step), 1);
            }
            nir_pop_loop(&b, inner);
         };

         nir_if *nif = nir_push_if(&b, border);
         if (inner_in_else)
            emit_small();
         else
            emit_inner();
         nir_push_else(&b, nif);
         if (inner_in_else)
            emit_inner();
         else
            emit_small();
         nir_pop_if(&b, nif);

         /* Data-dependent outer step keeps the outer loop un-unrolled too. */
         nir_def *xstep = nir_iadd_imm(&b, nir_iand_imm(&b, nir_load_var(&b, acc), 1), 1);
         nir_store_var(&b, xv, nir_iadd(&b, x, xstep), 1);
      }
      nir_pop_loop(&b, outer);
      store_u32_agx(&b, nir_load_var(&b, acc), dst, nir_imm_int(&b, 0));

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);

      nir_shader *ref = nir_shader_clone(NULL, b.shader);
      ASSERT_TRUE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
      nir_validate_shader(b.shader, "single-arm unswitch no-dup");

      nir_if *top_if = NULL;
      unsigned top_ifs = 0;
      foreach_list_typed(nir_cf_node, node, node, &b.impl->body) {
         if (node->type == nir_cf_node_if) {
            top_if = nir_cf_node_as_if(node);
            top_ifs++;
         }
      }
      ASSERT_EQ(top_ifs, 1u);
      ASSERT_NE(top_if, nullptr);

      /* Exactly 3 loops total (two outer copies + ONE single inner loop),
       * with 0 inner loops in the fast-path arm and 1 in the loop arm. */
      struct exec_list *fast_list =
         inner_in_else ? &top_if->then_list : &top_if->else_list;
      struct exec_list *loop_list =
         inner_in_else ? &top_if->else_list : &top_if->then_list;
      EXPECT_EQ(count_loops_in_cf_list(fast_list), 1u);
      EXPECT_EQ(count_nested_inner_loops(fast_list), 0u);
      EXPECT_EQ(count_loops_in_cf_list(loop_list), 2u);
      EXPECT_EQ(count_nested_inner_loops(loop_list), 1u);

      /* Both arms must produce bit-identical results to baseline. */
      for (uint32_t border_val : {0u, 1u}) {
         for (uint32_t w_val : {0u, 1u, 5u, 12u}) {
            for (uint32_t k_val : {0u, 1u, 6u}) {
               auto r_ref = exec_loop_nir(ref, border_val, w_val, 2048, k_val);
               auto r_opt = exec_loop_nir(b.shader, border_val, w_val, 2048, k_val);
               EXPECT_FALSE(r_ref.hit_step_limit);
               EXPECT_FALSE(r_opt.hit_step_limit);
               EXPECT_EQ(r_opt.out_sum, r_ref.out_sum)
                  << "inner_in_else=" << inner_in_else
                  << " border=" << border_val << " w=" << w_val << " k=" << k_val;
            }
         }
      }

      ralloc_free(ref);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, SingleArmLoopUnswitchNegativeControls)
{
   /* 0: both arms contain nested loops
    * 1: sibling nested loop outside the candidate `if`
    * 2: loop-free arm exceeds 16 ops
    * 3: outer `break` inside the candidate `if`
    * 4: divergent condition */
   for (unsigned mode = 0; mode < 5; ++mode) {
      SCOPED_TRACE(mode);
      nir_builder b = make_compute_shader("single_arm_unswitch_neg");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *cond =
         mode == 4 ? nir_ieq_imm(&b, gid, 0)
                   : nir_ieq_imm(&b, load_push_word(&b, 0, 16), 0);
      nir_def *w = load_push_word(&b, 4, 16);
      nir_def *ksize = load_push_word(&b, 8, 16);
      nir_def *src = nir_load_preamble(&b, 1, 64, .base = 4);
      nir_def *dst = nir_load_preamble(&b, 1, 64, .base = 6);

      nir_variable *xv = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, xv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);

      auto emit_inner = [&](nir_def *x) {
         nir_variable *kv = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
         nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
         nir_loop *inner = nir_push_loop(&b);
         {
            nir_def *k = nir_load_var(&b, kv);
            nir_break_if(&b, nir_uge(&b, k, ksize));
            nir_def *t1 = nir_imul_imm(&b, k, 3);
            nir_def *t2 = nir_iadd(&b, t1, x);
            nir_def *t3 = nir_ixor(&b, t2, ksize);
            nir_def *v = load_u32_agx(&b, src, t3);
            nir_store_var(&b, acc, nir_iadd(&b, nir_load_var(&b, acc), v), 1);
            nir_def *step = nir_iadd_imm(&b, nir_iand_imm(&b, v, 3), 1);
            nir_store_var(&b, kv, nir_iadd(&b, k, step), 1);
         }
         nir_pop_loop(&b, inner);
      };

      nir_loop *outer = nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, xv);
         nir_break_if(&b, nir_uge(&b, x, w));
         nir_if *nif = nir_push_if(&b, cond);
         {
            if (mode == 0) {
               emit_inner(x);
            } else if (mode == 2) {
               nir_def *v = nir_load_var(&b, acc);
               for (unsigned i = 0; i < 20; ++i)
                  v = nir_ixor(&b, nir_iadd_imm(&b, v, i + 1), x);
               nir_store_var(&b, acc, v, 1);
            } else if (mode == 3) {
               nir_store_var(&b, acc, nir_iadd_imm(&b, nir_load_var(&b, acc), 1), 1);
               nir_jump(&b, nir_jump_break);
            } else {
               nir_store_var(&b, acc, nir_iadd_imm(&b, nir_load_var(&b, acc), 1), 1);
            }
         }
         nir_push_else(&b, nif);
         {
            emit_inner(x);
         }
         nir_pop_if(&b, nif);

         if (mode == 1)
            emit_inner(x);

         nir_def *xstep = nir_iadd_imm(&b, nir_iand_imm(&b, nir_load_var(&b, acc), 1), 1);
         nir_store_var(&b, xv, nir_iadd(&b, x, xstep), 1);
      }
      nir_pop_loop(&b, outer);
      store_u32_agx(&b, nir_load_var(&b, acc), dst, nir_imm_int(&b, 0));

      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_copy_prop);
      NIR_PASS(_, b.shader, nir_opt_dce);

      EXPECT_FALSE(agx_nir_unroll_runtime_loops(b.shader, 8, 320, NULL));
      nir_validate_shader(b.shader, "single-arm unswitch neg");
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, UniformDmaNoPreambleFoldsShortCircuitIf)
{
   /* When !form_preamble lowers a uniform-DMA load inside a compact
    * short-circuit branch into load_preamble, post-DMA peephole select must
    * fold the now-trivial branch into a select rather than leaving control
    * flow around load_preamble. */
   auto compile_once = [](enum agx_chip chip, bool dont_flatten, bool biased) {
      nir_builder b = make_compute_shader("uniform_dma_peephole");
      nir_def *raw_gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *gid = biased ? nir_iadd_imm(&b, raw_gid, -128) : raw_gid;
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_if *nif = nir_push_if(&b, nir_ige_imm(&b, gid, 0));
      if (dont_flatten)
         nif->control = nir_selection_control_dont_flatten;
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 8));
      nir_intrinsic_set_align(nir_def_as_intrinsic(limit), 4, 0);
      nir_def *oob = nir_ige(&b, gid, limit);
      nir_push_else(&b, nif);
      nir_def *t = nir_imm_true(&b);
      nir_pop_if(&b, nif);

      nir_def *oob_phi = nir_if_phi(&b, oob, t);
      nir_def *res = nir_bcsel(&b, oob_phi,
                               nir_imm_int(&b, 0x11111111u),
                               nir_imm_int(&b, 0x22222222u));
      nir_intrinsic_instr *st = nir_store_global(
         &b, res,
         nir_iadd(&b, out, nir_imul_imm(&b, nir_u2u64(&b, raw_gid), 4)));
      nir_intrinsic_set_align(st, 4, 0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.agx3_uniform_dma_count, 0u);
      std::vector<uint8_t> bin;
      if (part.binary)
         bin.assign((const uint8_t *)part.binary,
                    (const uint8_t *)part.binary + part.info.binary_size);
      free(part.binary);
      ralloc_free(b.shader);
      return bin;
   };

   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G17P}) {
      for (bool biased : {false, true}) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(biased);
         const std::vector<uint8_t> folded = compile_once(chip, false, biased);
         const std::vector<uint8_t> kept = compile_once(chip, true, biased);
         EXPECT_FALSE(folded.empty());
         EXPECT_FALSE(kept.empty());
         EXPECT_NE(folded, kept);
         EXPECT_LT(folded.size(), kept.size());
      }
   }
}

TEST(AGX3VisionOpts, UniformDmaNoPreamblePreservesScalarizedVecStore)
{
   /* Post-uniform-DMA peephole select and constant folding can introduce vector
    * bcsel or re-fold vec4 load_const values after agx_optimize_nir's final
    * scalarization pass. Ensure the !form_preamble uniform-DMA path re-runs
    * scalarization so vector SSBO/global stores never hit missing allocated_vec
    * entries in agx_recollect_vector. */
   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(chip);
      nir_builder b = make_compute_shader("uniform_dma_vec4_store");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_if *nif = nir_push_if(&b, nir_ige_imm(&b, gid, 0));
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 8));
      nir_intrinsic_set_align(nir_def_as_intrinsic(limit), 4, 0);
      nir_def *v_then = nir_vec4(&b, limit, nir_imm_int(&b, 2),
                                 nir_imm_int(&b, 3), nir_imm_int(&b, 4));
      nir_push_else(&b, nif);
      nir_def *v_else = nir_imm_ivec4(&b, 10, 20, 30, 40);
      nir_pop_if(&b, nif);

      nir_def *sel = nir_if_phi(&b, v_then, v_else);
      nir_def *cvec = nir_imm_ivec4(&b, 1, 2, 3, 4);
      nir_def *addr0 = nir_iadd(&b, out, nir_imul_imm(&b, nir_u2u64(&b, gid), 32));
      nir_def *addr1 = nir_iadd_imm(&b, addr0, 16);
      nir_intrinsic_instr *st0 = nir_store_global(&b, sel, addr0);
      nir_intrinsic_set_align(st0, 16, 0);
      nir_intrinsic_instr *st1 = nir_store_global(&b, cvec, addr1);
      nir_intrinsic_set_align(st1, 16, 0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.agx3_uniform_dma_count, 0u);
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(AGX3VisionOpts, UniformDmaNoPreambleKeepsExpensiveOrLargeBiasedGuard)
{
   /* Negative control for the narrowed post-DMA select fold: branches around
    * a promoted UBO read that also contain expensive ALU (mode 0: udiv) or
    * exceed the compact 16-op budget (mode 1) must stay branched. */
   auto compile_once = [](unsigned mode, bool dont_flatten) {
      nir_builder b = make_compute_shader("uniform_dma_narrow_neg");
      nir_def *raw_gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *gid = nir_iadd_imm(&b, raw_gid, -128);
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_if *nif = nir_push_if(&b, nir_ige_imm(&b, gid, 0));
      if (dont_flatten)
         nif->control = nir_selection_control_dont_flatten;
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 8));
      nir_intrinsic_set_align(nir_def_as_intrinsic(limit), 4, 0);
      nir_def *then_val;
      if (mode == 0) {
         then_val = nir_udiv(&b, gid, nir_ior_imm(&b, limit, 1));
      } else {
         nir_def *v = nir_ixor(&b, gid, limit);
         for (unsigned i = 0; i < 20; ++i)
            v = nir_ixor(&b, nir_iadd_imm(&b, v, i + 1), nir_ishl_imm(&b, v, 1));
         then_val = v;
      }
      nir_push_else(&b, nif);
      nir_def *else_val = nir_imm_int(&b, 0);
      nir_pop_if(&b, nif);

      nir_def *val = nir_if_phi(&b, then_val, else_val);
      nir_intrinsic_instr *st = nir_store_global(
         &b, val,
         nir_iadd(&b, out, nir_imul_imm(&b, nir_u2u64(&b, raw_gid), 4)));
      nir_intrinsic_set_align(st, 4, 0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G15G;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.agx3_uniform_dma_count, 0u);
      std::vector<uint8_t> bin;
      if (part.binary)
         bin.assign((const uint8_t *)part.binary,
                    (const uint8_t *)part.binary + part.info.binary_size);
      free(part.binary);
      ralloc_free(b.shader);
      return bin;
   };

   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode);
      const std::vector<uint8_t> normal = compile_once(mode, false);
      const std::vector<uint8_t> kept = compile_once(mode, true);
      EXPECT_FALSE(normal.empty());
      EXPECT_EQ(normal, kept);
   }
}

TEST(AGX3VisionOpts, UniformDmaNoPreambleKeepsDivergentBallot)
{
   /* Late post-DMA select folding must never hoist execution-mask-sensitive
    * subgroup intrinsics such as ballot out of a divergent branch, even when
    * uniform DMA makes the guarded constant-buffer load trivial or the if
    * carries nir_selection_control_flatten. */
   auto compile_once = [](enum agx_chip chip, nir_selection_control control) {
      nir_builder b = make_compute_shader("uniform_dma_ballot_neg");
      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_if *nif = nir_push_if(&b, nir_ult_imm(&b, gid, 16));
      nif->control = control;
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 8));
      nir_intrinsic_set_align(nir_def_as_intrinsic(limit), 4, 0);
      nir_def *pred = nir_ult(&b, gid, limit);
      nir_def *then_val = nir_ballot(&b, 1, 32, pred);
      nir_push_else(&b, nif);
      nir_def *else_val = nir_imm_int(&b, 0);
      nir_pop_if(&b, nif);

      nir_def *val = nir_if_phi(&b, then_val, else_val);
      nir_intrinsic_instr *st = nir_store_global(
         &b, val,
         nir_iadd(&b, out, nir_imul_imm(&b, nir_u2u64(&b, gid), 4)));
      nir_intrinsic_set_align(st, 4, 0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.agx3_uniform_dma_count, 0u);
      std::vector<uint8_t> bin;
      if (part.binary)
         bin.assign((const uint8_t *)part.binary,
                    (const uint8_t *)part.binary + part.info.binary_size);
      free(part.binary);
      ralloc_free(b.shader);
      return bin;
   };

   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(chip);
      const std::vector<uint8_t> normal =
         compile_once(chip, nir_selection_control_none);
      const std::vector<uint8_t> flatten =
         compile_once(chip, nir_selection_control_flatten);
      const std::vector<uint8_t> kept =
         compile_once(chip, nir_selection_control_dont_flatten);
      EXPECT_FALSE(normal.empty());
      EXPECT_EQ(normal, kept);
      EXPECT_EQ(flatten, kept);
   }
}

TEST(AGX3VisionOpts, UniformDmaNoPreambleKeepsFlattenHintedExpensiveOrLargeGuard)
{
   /* nir_selection_control_flatten must not override the late post-DMA pass's
    * cheap-ALU (mode 0: udiv) or <= 16-op (mode 1) caps. */
   auto compile_once = [](enum agx_chip chip, unsigned mode,
                          nir_selection_control control) {
      nir_builder b = make_compute_shader("uniform_dma_flatten_hint_neg");
      nir_def *raw_gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *gid = nir_iadd_imm(&b, raw_gid, -128);
      nir_def *root = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);

      nir_if *nif = nir_push_if(&b, nir_ige_imm(&b, gid, 0));
      nif->control = control;
      nir_def *limit =
         nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 8));
      nir_intrinsic_set_align(nir_def_as_intrinsic(limit), 4, 0);
      nir_def *then_val;
      if (mode == 0) {
         then_val = nir_udiv(&b, gid, nir_ior_imm(&b, limit, 1));
      } else {
         nir_def *v = nir_ixor(&b, gid, limit);
         for (unsigned i = 0; i < 20; ++i)
            v = nir_ixor(&b, nir_iadd_imm(&b, v, i + 1), nir_ishl_imm(&b, v, 1));
         then_val = v;
      }
      nir_push_else(&b, nif);
      nir_def *else_val = nir_imm_int(&b, 0);
      nir_pop_if(&b, nif);

      nir_def *val = nir_if_phi(&b, then_val, else_val);
      nir_intrinsic_instr *st = nir_store_global(
         &b, val,
         nir_iadd(&b, out, nir_imul_imm(&b, nir_u2u64(&b, raw_gid), 4)));
      nir_intrinsic_set_align(st, 4, 0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = chip;
      key.reserved_preamble = 8;
      key.no_preamble = true;
      key.g17p_uniform_dma = true;
      key.g17p_dma_root = 0;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.agx3_uniform_dma_count, 0u);
      std::vector<uint8_t> bin;
      if (part.binary)
         bin.assign((const uint8_t *)part.binary,
                    (const uint8_t *)part.binary + part.info.binary_size);
      free(part.binary);
      ralloc_free(b.shader);
      return bin;
   };

   for (enum agx_chip chip : {AGX_CHIP_G15G, AGX_CHIP_G17P}) {
      for (unsigned mode = 0; mode < 2; ++mode) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(mode);
         const std::vector<uint8_t> flatten =
            compile_once(chip, mode, nir_selection_control_flatten);
         const std::vector<uint8_t> kept =
            compile_once(chip, mode, nir_selection_control_dont_flatten);
         EXPECT_FALSE(flatten.empty());
         EXPECT_EQ(flatten, kept);
      }
   }
}

TEST(AGX3VisionOpts, U8AbsdiffFpHandlesSwizzledVectorBase)
{
   nir_builder b = make_compute_shader("absdiff-vec-base");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   const uint8_t av[4] = {10, 200, 35, 180};
   const uint8_t cv[4] = {25, 150, 90, 20};
   nir_def *a[4], *c[4];
   for (unsigned i = 0; i < 4; ++i) {
      a[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, i)));
      c[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 16 + i)));
   }

   /* Vector initial accumulator whose .y channel feeds the scalar iadd chain
    * directly through the ALU source swizzle (as left by copy propagation). */
   nir_def *init_vec =
      nir_load_global(&b, 2, 32, make_buffer_addr(&b, base, nir_imm_int(&b, 64)));
   nir_def *acc1 = nir_channel(&b, init_vec, 1);
   nir_def *acc2 = nir_channel(&b, init_vec, 0);
   for (unsigned i = 0; i < 4; ++i) {
      acc1 = nir_iadd(&b, acc1,
                      nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                            nir_u2u32(&b, c[i]))));
      acc2 = nir_iadd(&b, acc2,
                      nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                            nir_u2u32(&b, c[(i + 1) & 3]))));
   }
   nir_intrinsic_instr *st1 = nir_store_global(&b, acc1, out);
   nir_intrinsic_instr *st2 =
      nir_store_global(&b, acc2, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));

   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_dce);
   ASSERT_TRUE(agx_nir_opt_u8_absdiff_fp(b.shader));
   nir_validate_shader(b.shader, "absdiff-vec-base");

   b.cursor = nir_before_impl(b.impl);
   nir_def_replace(init_vec, nir_imm_ivec2(&b, 1000, 77));
   for (unsigned i = 0; i < 4; ++i) {
      nir_def_replace(a[i], nir_imm_intN_t(&b, av[i], 8));
      nir_def_replace(c[i], nir_imm_intN_t(&b, cv[i], 8));
   }
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   uint32_t exp1 = 77, exp2 = 1000;
   for (unsigned i = 0; i < 4; ++i) {
      exp1 += (uint32_t)std::abs((int)av[i] - (int)cv[i]);
      exp2 += (uint32_t)std::abs((int)av[i] - (int)cv[(i + 1) & 3]);
   }
   ASSERT_TRUE(nir_src_is_const(st1->src[0]));
   ASSERT_TRUE(nir_src_is_const(st2->src[0]));
   EXPECT_EQ(nir_src_as_uint(st1->src[0]), exp1);
   EXPECT_EQ(nir_src_as_uint(st2->src[0]), exp2);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, U8AbsdiffFpHandlesPhiByteOperandInSameBlock)
{
   nir_builder b = make_compute_shader("absdiff-phi-u8");
   nir_def *base = make_desc_base(&b, 4);
   nir_def *out = make_desc_base(&b, 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *a[4], *c[4];
   for (unsigned i = 0; i < 4; ++i) {
      c[i] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 16 + i)));
   }
   nir_def *a0_t, *a1_t, *a0_e, *a1_e;
   nir_push_if(&b, nir_ine_imm(&b, tid, 0));
   a0_t = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 0)));
   a1_t = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 1)));
   nir_push_else(&b, NULL);
   a0_e = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 2)));
   a1_e = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 3)));
   nir_pop_if(&b, NULL);

   /* Two 8-bit phis at the start of the merge block; inserting u2f32 directly
    * after a[0] places an ALU instruction before a[1]. */
   a[0] = nir_if_phi(&b, a0_t, a0_e);
   a[1] = nir_if_phi(&b, a1_t, a1_e);
   a[2] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 4)));
   a[3] = nir_load_global(&b, 1, 8, make_buffer_addr(&b, base, nir_imm_int(&b, 5)));

   nir_def *acc1 = nir_imm_int(&b, 0);
   nir_def *acc2 = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 4; ++i) {
      acc1 = nir_iadd(&b, acc1,
                      nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                            nir_u2u32(&b, c[i]))));
      acc2 = nir_iadd(&b, acc2,
                      nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, a[i]),
                                            nir_u2u32(&b, c[(i + 1) & 3]))));
   }
   nir_store_global(&b, acc1, out);
   nir_store_global(&b, acc2, make_buffer_addr(&b, out, nir_imm_int(&b, 4)));

   ASSERT_TRUE(agx_nir_opt_u8_absdiff_fp(b.shader));
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "absdiff-phi-u8");
   EXPECT_EQ(count_alu_op(b.shader, nir_op_iabs), 0u);
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, UnrollAndJamRejectsVectorIvPhi)
{
   nir_builder b = make_compute_shader("jam-vec-iv");
   nir_def *left_base = make_desc_base(&b, 4);
   nir_def *right_base = make_desc_base(&b, 8);
   nir_def *out_base = make_desc_base(&b, 12);
   nir_def *max_d = load_push_word(&b, 0, 32);
   nir_def *width = load_push_word(&b, 4, 32);
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_variable *dv = nir_local_variable_create(b.impl, glsl_ivec2_type(), "d2");
   nir_variable *best_cost = nir_local_variable_create(b.impl, glsl_uint_type(), "best_cost");
   nir_store_var(&b, dv, nir_imm_ivec2(&b, 0, 100), 3);
   nir_store_var(&b, best_cost, nir_imm_int(&b, 0xffffffffu), 1);

   nir_loop *outer = nir_push_loop(&b);
   {
      nir_def *d2 = nir_load_var(&b, dv);
      nir_def *d = nir_channel(&b, d2, 0);

      nir_variable *kv = nir_local_variable_create(b.impl, glsl_int_type(), "k");
      nir_variable *sad = nir_local_variable_create(b.impl, glsl_uint_type(), "sad");
      nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, sad, nir_imm_int(&b, 0), 1);

      nir_loop *inner = nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, kv);
         nir_break_if(&b, nir_ige(&b, k, width));
         nir_def *l = load_readonly_byte(&b, make_buffer_addr(&b, left_base, nir_iadd(&b, x, k)));
         nir_def *r = load_readonly_byte(&b, make_buffer_addr(&b, right_base, nir_isub(&b, nir_iadd(&b, x, k), d)));
         nir_def *diff = nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, l), nir_u2u32(&b, r)));
         nir_store_var(&b, sad, nir_iadd(&b, nir_load_var(&b, sad), diff), 1);
         nir_store_var(&b, kv, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, inner);

      nir_def *cost = nir_load_var(&b, sad);
      nir_def *cur_best = nir_load_var(&b, best_cost);
      nir_store_var(&b, best_cost, nir_umin(&b, cost, cur_best), 1);
      nir_def *next_d = nir_iadd_imm(&b, d, 1);
      nir_def *next_y = nir_iadd_imm(&b, nir_channel(&b, d2, 1), 2);
      nir_store_var(&b, dv, nir_vec2(&b, next_d, next_y), 3);
      nir_break_if(&b, nir_ige(&b, next_d, max_d));
   }
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_load_var(&b, best_cost), out_base);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "before jam-vec-iv");

   unsigned widest = 0;
   EXPECT_FALSE(agx_nir_unroll_and_jam(b.shader, 8, &widest));
   nir_validate_shader(b.shader, "after jam-vec-iv");
   ralloc_free(b.shader);
}

TEST(AGX3VisionOpts, UnrollAndJamRejectsUnreachableOuterPreheader)
{
   nir_builder b = make_compute_shader("jam-unreach-pre");
   nir_def *left_base = make_desc_base(&b, 4);
   nir_def *right_base = make_desc_base(&b, 8);
   nir_def *out_base = make_desc_base(&b, 12);
   nir_def *max_d = load_push_word(&b, 0, 32);
   nir_def *width = load_push_word(&b, 4, 32);
   nir_def *x = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *inf = nir_imm_int(&b, 0xffffffffu);

   /* Wrap in a loop whose both if-arms break so the preheader of `outer` is
    * unreachable without ending in a jump itself. Build SSA phis directly so
    * nir_lower_vars_to_ssa does not turn dead-region reads into undef. */
   nir_loop *wrapper = nir_push_loop(&b);
   nir_push_if(&b, nir_ult(&b, x, nir_imm_int(&b, 16)));
   nir_jump(&b, nir_jump_break);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_loop *outer = nir_push_loop(&b);
   nir_phi_instr *d_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&d_phi->instr, &d_phi->def, 1, 32);
   nir_phi_instr *best_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&best_phi->instr, &best_phi->def, 1, 32);
   nir_def *d = &d_phi->def;
   nir_def *cur_best = &best_phi->def;

   nir_loop *inner = nir_push_loop(&b);
   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr *sad_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&sad_phi->instr, &sad_phi->def, 1, 32);
   nir_def *k = &k_phi->def;
   nir_def *sad = &sad_phi->def;
   nir_break_if(&b, nir_ige(&b, k, width));
   nir_def *l = load_readonly_byte(&b, make_buffer_addr(&b, left_base, nir_iadd(&b, x, k)));
   nir_def *r = load_readonly_byte(&b, make_buffer_addr(&b, right_base, nir_isub(&b, nir_iadd(&b, x, k), d)));
   nir_def *diff = nir_iabs(&b, nir_isub(&b, nir_u2u32(&b, l), nir_u2u32(&b, r)));
   nir_def *sad_next = nir_iadd(&b, sad, diff);
   nir_def *k_next = nir_iadd_imm(&b, k, 1);
   nir_pop_loop(&b, inner);
   nir_block *inner_pre = nir_cf_node_as_block(nir_cf_node_prev(&inner->cf_node));
   nir_block *inner_hdr = nir_loop_first_block(inner);
   nir_block *inner_latch = nir_loop_last_block(inner);
   nir_phi_instr_add_src(k_phi, inner_pre, zero);
   nir_phi_instr_add_src(k_phi, inner_latch, k_next);
   nir_phi_instr_add_src(sad_phi, inner_pre, zero);
   nir_phi_instr_add_src(sad_phi, inner_latch, sad_next);
   nir_instr_insert(nir_before_block(inner_hdr), &k_phi->instr);
   nir_instr_insert(nir_before_block(inner_hdr), &sad_phi->instr);

   nir_def *best_next = nir_umin(&b, sad, cur_best);
   nir_def *d_next = nir_iadd_imm(&b, d, 1);
   nir_break_if(&b, nir_ige(&b, d_next, max_d));
   nir_pop_loop(&b, outer);
   nir_block *outer_pre = nir_cf_node_as_block(nir_cf_node_prev(&outer->cf_node));
   nir_block *outer_hdr = nir_loop_first_block(outer);
   nir_block *outer_latch = nir_loop_last_block(outer);
   nir_phi_instr_add_src(d_phi, outer_pre, zero);
   nir_phi_instr_add_src(d_phi, outer_latch, d_next);
   nir_phi_instr_add_src(best_phi, outer_pre, inf);
   nir_phi_instr_add_src(best_phi, outer_latch, best_next);
   nir_instr_insert(nir_before_block(outer_hdr), &d_phi->instr);
   nir_instr_insert(nir_before_block(outer_hdr), &best_phi->instr);

   nir_store_global(&b, best_next, out_base);
   nir_pop_loop(&b, wrapper);

   nir_validate_shader(b.shader, "before jam-unreach-pre");
   unsigned widest = 0;
   EXPECT_FALSE(agx_nir_unroll_and_jam(b.shader, 8, &widest));
   nir_validate_shader(b.shader, "after jam-unreach-pre");
   ralloc_free(b.shader);
}
