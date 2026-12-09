/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Tests for agx_nir_opt_factor_loop_mac:
 *  - loop-invariant additive address splitting across nested loops
 *  - loop-invariant integer MAC reduction factoring (`acc += inv * val`)
 *  - linear-IV MAC strength reduction (`m += iv * val` -> prefix-sum `w += s`)
 *  - multi-impl (`@preamble` + `main`) metadata hygiene
 *  - negative guards: non-unit step IV, in-loop accumulator use, nested if
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,   \
                 #cond);                                                     \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static nir_phi_instr *
make_phi(nir_builder *b, nir_block *pre, nir_def *init, unsigned bit_size)
{
   nir_phi_instr *phi = nir_phi_instr_create(b->shader);
   nir_def_init(&phi->instr, &phi->def, 1, bit_size);
   nir_phi_instr_add_src(phi, pre, init);
   nir_builder_instr_insert(b, &phi->instr);
   return phi;
}

static void
finish_phi(nir_phi_instr *phi, nir_block *latch, nir_def *next)
{
   nir_phi_src *ps = nir_phi_instr_add_src(phi, latch, next);
   list_addtail(&ps->src.use_link, &next->uses);
}

static unsigned
count_alu_op_in_block(nir_block *blk, nir_op op)
{
   unsigned n = 0;
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == op)
         n++;
   }
   return n;
}

/* 1. Nested 2D loop:
 *    - address: (y * stride + border + x) + v * stride + u
 *    - m01 += v * px (loop-invariant MAC -> sum += px, post-loop v * sum)
 *    - m10 += u * px (linear-IV MAC -> w += sum at top of body, post-loop
 *                     (u_exit - 1) * sum - w)
 */
static void
test_nested_2d_address_and_macs(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "nested_2d");

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *y = nir_channel(&b, gid, 1);
   nir_def *stride = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *border = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *limit = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *base_ptr = nir_imm_int64(&b, 0x10000);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *v_init = nir_imm_int(&b, -15);

   nir_block *outer_pre = nir_cursor_current_block(b.cursor);
   nir_loop *outer = nir_push_loop(&b);

   nir_phi_instr *v_phi = make_phi(&b, outer_pre, v_init, 32);
   nir_phi_instr *m01_outer = make_phi(&b, outer_pre, zero, 32);
   nir_phi_instr *m10_outer = make_phi(&b, outer_pre, zero, 32);

   nir_push_if(&b, nir_ilt(&b, limit, &v_phi->def));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *u_init = nir_imm_int(&b, -15);
   nir_block *inner_pre = nir_cursor_current_block(b.cursor);
   nir_loop *inner = nir_push_loop(&b);

   nir_phi_instr *u_phi = make_phi(&b, inner_pre, u_init, 32);
   nir_phi_instr *m01_inner = make_phi(&b, inner_pre, &m01_outer->def, 32);
   nir_phi_instr *m10_inner = make_phi(&b, inner_pre, &m10_outer->def, 32);

   nir_push_if(&b, nir_ilt(&b, limit, &u_phi->def));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *inner_body = nir_cursor_current_block(b.cursor);

   /* Address with mixed outer-invariant, row-invariant, and inner-variant terms:
    *   ((y + v) * stride) -> expanded via imadshl_agx(y, stride, border, 0) + x
    *   + imadshl_agx(v, stride, u, 0) */
   nir_def *a0 = nir_imadshl_agx(&b, y, stride, border, nir_imm_int(&b, 0));
   nir_def *a1 = nir_iadd(&b, a0, x);
   nir_def *a2 = nir_imadshl_agx(&b, &v_phi->def, stride, a1, nir_imm_int(&b, 0));
   nir_def *idx = nir_iadd(&b, a2, &u_phi->def);

   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, idx));
   nir_def *px = nir_u2u32(&b, nir_load_global(&b, 1, 8, addr, .align_mul = 1));

   nir_def *m01_next =
      nir_imadshl_agx(&b, &v_phi->def, px, &m01_inner->def, nir_imm_int(&b, 0));
   nir_def *m10_next =
      nir_imadshl_agx(&b, &u_phi->def, px, &m10_inner->def, nir_imm_int(&b, 0));
   nir_def *u_next = nir_iadd_imm(&b, &u_phi->def, 1);

   finish_phi(u_phi, inner_body, u_next);
   finish_phi(m01_inner, inner_body, m01_next);
   finish_phi(m10_inner, inner_body, m10_next);
   nir_pop_loop(&b, inner);

   nir_def *v_next = nir_iadd_imm(&b, &v_phi->def, 1);
   nir_block *outer_latch = nir_cursor_current_block(b.cursor);
   finish_phi(v_phi, outer_latch, v_next);
   finish_phi(m01_outer, outer_latch, &m01_inner->def);
   finish_phi(m10_outer, outer_latch, &m10_inner->def);
   nir_pop_loop(&b, outer);

   nir_store_global(&b, nir_vec2(&b, &m01_outer->def, &m10_outer->def),
                    nir_imm_int64(&b, 0x20000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before nested_2d");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after nested_2d");
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after nested_2d dce");

   /* Inner loop body must have ZERO imul and ZERO imadshl_agx remaining. */
   CHECK(count_alu_op_in_block(inner_body, nir_op_imul) == 0);
   CHECK(count_alu_op_in_block(inner_body, nir_op_imadshl_agx) == 0);

   /* Inner preheader must compute the row product (v * stride) while outer
    * preheader holds the outer-invariant (y * stride + border + x) product. */
   CHECK(count_alu_op_in_block(outer_pre, nir_op_imul) >= 1);
   CHECK(count_alu_op_in_block(inner_pre, nir_op_imul) >= 1);

   /* Inner exit (outer_latch) must have 2 imuls: v * sum and (u_exit-1) * sum. */
   CHECK(count_alu_op_in_block(outer_latch, nir_op_imul) == 2);

   ralloc_free(b.shader);
}

/* 2. Standalone 16-bit and 32-bit `acc += inv * val` using `iadd + imul`. */
static void
test_standalone_invariant_mac(unsigned bit_size)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "inv_mac");

   nir_def *inv = nir_load_preamble(&b, 1, bit_size, .base = 0);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *acc0 = nir_load_preamble(&b, 1, bit_size, .base = 4);
   nir_def *base = nir_imm_int64(&b, 0x30000);
   nir_def *zero32 = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *i_phi = make_phi(&b, pre, zero32, 32);
   nir_phi_instr *acc_phi = make_phi(&b, pre, acc0, bit_size);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, bit_size,
                                  nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def)),
                                  .align_mul = bit_size / 8);
   nir_def *acc_next = nir_iadd(&b, &acc_phi->def, nir_imul(&b, inv, val));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   finish_phi(i_phi, body, i_next);
   finish_phi(acc_phi, body, acc_next);
   nir_pop_loop(&b, loop);

   nir_block *exit_blk = nir_cursor_current_block(b.cursor);
   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0x40000),
                    .write_mask = 1, .align_mul = bit_size / 8);

   nir_validate_shader(b.shader, "before inv_mac");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after inv_mac");
   nir_opt_dce(b.shader);

   CHECK(count_alu_op_in_block(body, nir_op_imul) == 0);
   CHECK(count_alu_op_in_block(exit_blk, nir_op_imul) == 1);

   ralloc_free(b.shader);
}

/* 3. Pre-existing `sum += val` + `m += iv * val` (no inv*val MAC present). */
static void
test_preexisting_sum_with_linear_iv_mac(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "sum_lin");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *m0 = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base = nir_imm_int64(&b, 0x50000);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *iv_init = nir_imm_int(&b, -7);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);

   nir_phi_instr *iv_phi = make_phi(&b, pre, iv_init, 32);
   nir_phi_instr *sum_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *m_phi = make_phi(&b, pre, m0, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                  .align_mul = 4);
   nir_def *sum_next = nir_iadd(&b, &sum_phi->def, val);
   nir_def *m_next = nir_iadd(&b, &m_phi->def, nir_imul(&b, &iv_phi->def, val));
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

   finish_phi(iv_phi, body, iv_next);
   finish_phi(sum_phi, body, sum_next);
   finish_phi(m_phi, body, m_next);
   nir_pop_loop(&b, loop);

   nir_block *exit_blk = nir_cursor_current_block(b.cursor);
   nir_store_global(&b, nir_vec2(&b, &sum_phi->def, &m_phi->def),
                    nir_imm_int64(&b, 0x60000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before sum_lin");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after sum_lin");
   nir_opt_dce(b.shader);

   CHECK(count_alu_op_in_block(body, nir_op_imul) == 0);
   CHECK(count_alu_op_in_block(exit_blk, nir_op_imul) == 1);

   ralloc_free(b.shader);
}

/* 4. Multi-impl (`@preamble` + `main`) metadata hygiene. */
static void
test_multi_impl_with_preamble(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "multi_impl");

   nir_function *pre_fn = nir_function_create(b.shader, "preamble");
   pre_fn->is_preamble = true;
   nir_function_impl *pre_impl = nir_function_impl_create(pre_fn);
   nir_builder bp = nir_builder_at(nir_before_impl(pre_impl));
   nir_store_preamble(&bp, nir_imm_int(&bp, 42), .base = 0);

   nir_def *inv = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base = nir_imm_int64(&b, 0x70000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *acc_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def)),
                                  .align_mul = 4);
   nir_def *acc_next = nir_iadd(&b, &acc_phi->def, nir_imul(&b, inv, val));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   finish_phi(i_phi, body, i_next);
   finish_phi(acc_phi, body, acc_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0x80000),
                    .write_mask = 1, .align_mul = 4);

   nir_validate_shader(b.shader, "before multi_impl");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after multi_impl");

   ralloc_free(b.shader);
}

/* 5. Negative: non-unit step IV (`iv += 2`) must NOT strength-reduce `m += iv * val`. */
static void
test_negative_non_unit_step_iv(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "step2");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *base = nir_imm_int64(&b, 0x90000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *sum_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *m_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                  .align_mul = 4);
   nir_def *sum_next = nir_iadd(&b, &sum_phi->def, val);
   nir_def *m_next = nir_iadd(&b, &m_phi->def, nir_imul(&b, &iv_phi->def, val));
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 2);

   finish_phi(iv_phi, body, iv_next);
   finish_phi(sum_phi, body, sum_next);
   finish_phi(m_phi, body, m_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &sum_phi->def, &m_phi->def),
                    nir_imm_int64(&b, 0xa0000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before step2");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after step2");
   CHECK(count_alu_op_in_block(body, nir_op_imul) == 1);

   ralloc_free(b.shader);
}

/* 6. Negative: accumulator used inside loop body outside its own update. */
static void
test_negative_in_loop_acc_use(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "acc_use");

   nir_def *inv = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base = nir_imm_int64(&b, 0xb0000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *acc_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def)),
                                  .align_mul = 4);
   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0xc0000),
                    .write_mask = 1, .align_mul = 4);
   nir_def *acc_next = nir_iadd(&b, &acc_phi->def, nir_imul(&b, inv, val));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   finish_phi(i_phi, body, i_next);
   finish_phi(acc_phi, body, acc_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0xd0000),
                    .write_mask = 1, .align_mul = 4);

   nir_validate_shader(b.shader, "before acc_use");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after acc_use");

   ralloc_free(b.shader);
}

/* 7. Negative: loop body with nested `if` must NOT factor MAC reductions. */
static void
test_negative_nested_if_in_body(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "nested_if");

   nir_def *inv = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base = nir_imm_int64(&b, 0xe0000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *acc_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def)),
                                  .align_mul = 4);
   nir_push_if(&b, nir_ine_imm(&b, val, 0));
   nir_def *acc_then = nir_iadd(&b, &acc_phi->def, nir_imul(&b, inv, val));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *acc_next = nir_if_phi(&b, acc_then, &acc_phi->def);
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   nir_block *latch = nir_cursor_current_block(b.cursor);
   finish_phi(i_phi, latch, i_next);
   finish_phi(acc_phi, latch, acc_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0xf0000),
                    .write_mask = 1, .align_mul = 4);

   nir_validate_shader(b.shader, "before nested_if");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after nested_if");

   ralloc_free(b.shader);
}

/* 8. Regression: a zero-initialized `s += inv * val` phi is recorded in `sums`
 *    for `prod = inv * val`, then removed when Step 1 factors `s`. A second
 *    reduction over `prod` (in Step 1 or Step 2) must not reuse the removed
 *    `s` phi. Similarly, a zero-initialized `m1 += iv * val` removed in Step 2
 *    must not be reused by a second Step 2 reduction over `iv * val`. */
static void
test_factored_sum_phi_not_reused_after_removal(void)
{
   /* Case A: Step 1 removes `s`, then Step 1 (`acc2 += inv2 * prod`) and
    * Step 2 (`m += iv * prod`) both look up `prod` in `sums`. */
   {
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "dangling_step1");

      nir_def *inv = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *inv2 = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 4);
      nir_def *base = nir_imm_int64(&b, 0x10000);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *s_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *acc2_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *m_phi = make_phi(&b, pre, zero, 32);

      nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *body = nir_cursor_current_block(b.cursor);
      nir_def *val = nir_load_global(&b, 1, 32,
                                     nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                     .align_mul = 4);
      nir_def *prod = nir_imul(&b, inv, val);
      nir_def *s_next = nir_iadd(&b, &s_phi->def, prod);
      nir_def *acc2_next = nir_iadd(&b, &acc2_phi->def, nir_imul(&b, inv2, prod));
      nir_def *m_next = nir_iadd(&b, &m_phi->def, nir_imul(&b, &iv_phi->def, prod));
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      finish_phi(iv_phi, body, iv_next);
      finish_phi(s_phi, body, s_next);
      finish_phi(acc2_phi, body, acc2_next);
      finish_phi(m_phi, body, m_next);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_vec3(&b, &s_phi->def, &acc2_phi->def, &m_phi->def),
                       nir_imm_int64(&b, 0x20000), .write_mask = 7, .align_mul = 4);

      nir_validate_shader(b.shader, "before dangling_step1");
      CHECK(agx_nir_opt_factor_loop_mac(b.shader));
      nir_validate_shader(b.shader, "after dangling_step1");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after dangling_step1 dce");

      ralloc_free(b.shader);
   }

   /* Case B: Step 2 removes `m1 += iv * val`, then `m2 += iv * (iv * val)`
    * looks up `iv * val` in `sums`. */
   {
      nir_builder b =
         nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "dangling_step2");

      nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *base = nir_imm_int64(&b, 0x30000);
      nir_def *zero = nir_imm_int(&b, 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *sum_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *m1_phi = make_phi(&b, pre, zero, 32);
      nir_phi_instr *m2_phi = make_phi(&b, pre, zero, 32);

      nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_block *body = nir_cursor_current_block(b.cursor);
      nir_def *val = nir_load_global(&b, 1, 32,
                                     nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                     .align_mul = 4);
      nir_def *sum_next = nir_iadd(&b, &sum_phi->def, val);
      nir_def *iv_val = nir_imul(&b, &iv_phi->def, val);
      nir_def *m1_next = nir_iadd(&b, &m1_phi->def, iv_val);
      nir_def *m2_next = nir_iadd(&b, &m2_phi->def, nir_imul(&b, &iv_phi->def, iv_val));
      nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);

      finish_phi(iv_phi, body, iv_next);
      finish_phi(sum_phi, body, sum_next);
      finish_phi(m1_phi, body, m1_next);
      finish_phi(m2_phi, body, m2_next);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_vec3(&b, &sum_phi->def, &m1_phi->def, &m2_phi->def),
                       nir_imm_int64(&b, 0x40000), .write_mask = 7, .align_mul = 4);

      nir_validate_shader(b.shader, "before dangling_step2");
      CHECK(agx_nir_opt_factor_loop_mac(b.shader));
      nir_validate_shader(b.shader, "after dangling_step2");
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after dangling_step2 dce");

      ralloc_free(b.shader);
   }
}

/* Helper to build `iadd(lhs, vec.comp)` as a single scalar NIR ALU without an
 * intermediate `mov`, matching post-copy-prop NIR where iadd reads a swizzled
 * component of a vector def directly. */
static nir_def *
iadd_vec_comp(nir_builder *b, nir_def *lhs, nir_def *vec, uint8_t comp)
{
   nir_alu_instr *alu = nir_alu_instr_create(b->shader, nir_op_iadd);
   nir_def_init(&alu->instr, &alu->def, 1, 32);
   alu->src[0].src = nir_src_for_ssa(lhs);
   alu->src[0].swizzle[0] = 0;
   alu->src[1].src = nir_src_for_ssa(vec);
   alu->src[1].swizzle[0] = comp;
   nir_builder_instr_insert(b, &alu->instr);
   return &alu->def;
}

/* 9. Regression: unrolled 4-step Abel prefix-sum recurrence whose summands are
 *    swizzled components of a vector load (`vec4.x/.y/.z/.w`) must stay scalar
 *    and preserve component swizzles. */
static void
test_abel_chain_vector_summands(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "abel_vec");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *base = nir_imm_int64(&b, 0x50000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *w_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *s_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *vec0 = nir_load_global(&b, 4, 32,
                                   nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                   .align_mul = 16);
   nir_def *vec1 = nir_load_global(&b, 4, 32,
                                   nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, &iv_phi->def, 16))),
                                   .align_mul = 16);

   /* Step 0 uses vec0.x (swizzle 0 on a 4-component def), steps 1..3 use
    * vec0.y, vec1.x, vec1.z. */
   nir_def *w = &w_phi->def;
   nir_def *s = &s_phi->def;

   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, vec0, 0);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, vec0, 1);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, vec1, 0);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, vec1, 2);

   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 32);
   finish_phi(iv_phi, body, iv_next);
   finish_phi(w_phi, body, w);
   finish_phi(s_phi, body, s);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &w_phi->def, &s_phi->def),
                    nir_imm_int64(&b, 0x60000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before abel_vec");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after abel_vec");
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after abel_vec dce");

   /* Verify the balanced tree emitted two shifts and preserved swizzles
    * vec0.y and vec1.z. */
   CHECK(count_alu_op_in_block(body, nir_op_ishl) == 2);
   bool saw_vec0_y = false, saw_vec1_z = false;
   nir_foreach_instr(instr, body) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
         if (alu->src[s].src.ssa == vec0 && alu->src[s].swizzle[0] == 1)
            saw_vec0_y = true;
         if (alu->src[s].src.ssa == vec1 && alu->src[s].swizzle[0] == 2)
            saw_vec1_z = true;
      }
   }
   CHECK(saw_vec0_y);
   CHECK(saw_vec1_z);

   /* Also verify all-zero swizzle on 4-component vectors (triggers unfixed bug
    * directly even when every step uses .x). */
   ralloc_free(b.shader);

   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "abel_vec_x");
   n = nir_load_preamble(&b, 1, 32, .base = 0);
   base = nir_imm_int64(&b, 0x70000);
   zero = nir_imm_int(&b, 0);

   pre = nir_cursor_current_block(b.cursor);
   loop = nir_push_loop(&b);
   iv_phi = make_phi(&b, pre, zero, 32);
   w_phi = make_phi(&b, pre, zero, 32);
   s_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   body = nir_cursor_current_block(b.cursor);
   nir_def *v0 = nir_load_global(&b, 4, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, &iv_phi->def)),
                                 .align_mul = 16);
   nir_def *v1 = nir_load_global(&b, 4, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, &iv_phi->def, 16))),
                                 .align_mul = 16);
   nir_def *v2 = nir_load_global(&b, 4, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, &iv_phi->def, 32))),
                                 .align_mul = 16);
   nir_def *v3 = nir_load_global(&b, 4, 32,
                                 nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, &iv_phi->def, 48))),
                                 .align_mul = 16);
   w = &w_phi->def;
   s = &s_phi->def;
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, v0, 0);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, v1, 0);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, v2, 0);
   w = nir_iadd(&b, w, s);
   s = iadd_vec_comp(&b, s, v3, 0);

   iv_next = nir_iadd_imm(&b, &iv_phi->def, 64);
   finish_phi(iv_phi, body, iv_next);
   finish_phi(w_phi, body, w);
   finish_phi(s_phi, body, s);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &w_phi->def, &s_phi->def),
                    nir_imm_int64(&b, 0x80000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before abel_vec_x");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after abel_vec_x");

   ralloc_free(b.shader);
}

/* 10. Regression: unreachable loop preceded by a jump-terminated preheader
 *     must not abort in nir_instr_insert() when hoisting invariant iadd terms. */
static void
test_hoist_iadd_jump_preheader(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "jump_pre");

   nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *c = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_int(&b, 0);

   /* Preheader ends in return before an unreachable loop (valid NIR prior to
    * nir_opt_dead_cf). */
   nir_jump(&b, nir_jump_return);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_cursor_current_block(b.cursor);
   nir_phi_instr *iv_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&iv_phi->instr, &iv_phi->def, 1, 32);
   nir_builder_instr_insert(&b, &iv_phi->instr);
   (void)hdr;

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, a, c), &iv_phi->def);
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x90000),
                    .write_mask = 1, .align_mul = 4);
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
   finish_phi(iv_phi, body, iv_next);
   (void)zero;
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before jump_pre");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after jump_pre");

   ralloc_free(b.shader);
}

/* 11. Regression: imadshl_agx whose shift operand reads a swizzled component
 *     of a multi-component load_const must use nir_src_comp_as_uint() instead
 *     of asserting num_components == 1 in nir_src_as_uint(). */
static void
test_imadshl_vector_const_shift(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "imad_vec_sh");

   nir_def *inv = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *base = nir_imm_int64(&b, 0xa0000);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *sh_vec = nir_imm_ivec2(&b, 0, 1);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *acc_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *val = nir_load_global(&b, 1, 32,
                                  nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def)),
                                  .align_mul = 4);

   /* Build imadshl_agx(inv, val, acc_phi, sh_vec.y) where sh_vec.y == 1:
    * must NOT assert and must NOT be misclassified as shift == 0! */
   nir_alu_instr *imad = nir_alu_instr_create(b.shader, nir_op_imadshl_agx);
   nir_def_init(&imad->instr, &imad->def, 1, 32);
   imad->src[0].src = nir_src_for_ssa(inv);
   imad->src[1].src = nir_src_for_ssa(val);
   imad->src[2].src = nir_src_for_ssa(&acc_phi->def);
   imad->src[3].src = nir_src_for_ssa(sh_vec);
   imad->src[3].swizzle[0] = 1;
   nir_builder_instr_insert(&b, &imad->instr);

   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   finish_phi(i_phi, body, i_next);
   finish_phi(acc_phi, body, &imad->def);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0xb0000),
                    .write_mask = 1, .align_mul = 4);

   nir_validate_shader(b.shader, "before imad_vec_sh");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after imad_vec_sh");
   CHECK(count_alu_op_in_block(body, nir_op_imadshl_agx) == 1);

   /* Conversely, reading sh_vec.x (== 0) must cleanly match and factor. */
   imad->src[3].swizzle[0] = 0;
   nir_validate_shader(b.shader, "before imad_vec_sh0");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after imad_vec_sh0");
   nir_opt_dce(b.shader);
   CHECK(count_alu_op_in_block(body, nir_op_imadshl_agx) == 0);

   ralloc_free(b.shader);
}

/* 12. Regression: linear-IV MAC strength reduction inserts `w += sum` at the
 *     top of `body`; if `body` starts with a phi instruction (e.g. a degenerate
 *     1-pred phi after the exit `if`), inserting before phis aborts
 *     nir_validate_shader(). */
static void
test_linear_iv_mac_with_body_phi(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "body_phi");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *base = nir_imm_int64(&b, 0xc0000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *sum_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *m_phi = make_phi(&b, pre, zero, 32);

   nir_if *brk_if = nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, brk_if);

   nir_block *cont_blk = nir_if_last_else_block(brk_if);
   nir_block *body = nir_cursor_current_block(b.cursor);

   /* Degenerate 1-source phi at the top of `body` (valid NIR). */
   nir_phi_instr *body_phi = make_phi(&b, cont_blk, &i_phi->def, 32);

   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, &body_phi->def));
   nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *sum_next = nir_iadd(&b, &sum_phi->def, val);
   nir_def *m_next =
      nir_imadshl_agx(&b, &i_phi->def, val, &m_phi->def, nir_imm_int(&b, 0));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   finish_phi(i_phi, body, i_next);
   finish_phi(sum_phi, body, sum_next);
   finish_phi(m_phi, body, m_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &sum_phi->def, &m_phi->def),
                    nir_imm_int64(&b, 0xd0000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before body_phi");
   CHECK(agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after body_phi");
   nir_opt_dce(b.shader);
   CHECK(count_alu_op_in_block(body, nir_op_imadshl_agx) == 0);

   ralloc_free(b.shader);
}

/* 13. Regression: an unreachable top-level block inside a reachable loop
 *     (following a terminating if/else) must not hoist dead invariant `iadd`
 *     terms into the reachable loop preheader. */
static void
test_hoist_iadd_unreachable_body_block(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "unreach_body");

   nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *c = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 4), 0);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_break);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Unreachable top-level block inside the reachable loop. */
   nir_block *dead_blk = nir_cursor_current_block(b.cursor);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, a, c), &iv_phi->def);
   nir_store_global(&b, sum, nir_imm_int64(&b, 0xe0000),
                    .write_mask = 1, .align_mul = 4);
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
   finish_phi(iv_phi, dead_blk, iv_next);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before unreach_body");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after unreach_body");
   CHECK(count_alu_op_in_block(pre, nir_op_iadd) == 0);

   ralloc_free(b.shader);
}

/* 14. Regression: an unreachable loop (after a terminating if/else, so `pre`
 *     does not end in a jump) must not be transformed by
 *     factor_loop_mac_reductions(). */
static void
test_factor_mac_unreachable_loop(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "unreach_mac");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
   nir_def *base = nir_imm_int64(&b, 0xf0000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);

   /* Unreachable preheader with no jump instruction. */
   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_phi_instr *i_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *sum_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *m_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &i_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, &i_phi->def));
   nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   nir_def *sum_next = nir_iadd(&b, &sum_phi->def, val);
   nir_def *m_next =
      nir_imadshl_agx(&b, &i_phi->def, val, &m_phi->def, nir_imm_int(&b, 0));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);

   finish_phi(i_phi, body, i_next);
   finish_phi(sum_phi, body, sum_next);
   finish_phi(m_phi, body, m_next);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &sum_phi->def, &m_phi->def),
                    nir_imm_int64(&b, 0x100000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before unreach_mac");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after unreach_mac");

   ralloc_free(b.shader);
}

/* 15. Regression: an unreachable loop containing an unrolled Abel chain must
 *     not be transformed by reassoc_unrolled_abel_chain(). */
static void
test_abel_chain_unreachable_loop(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "unreach_abel");

   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_preamble(&b, 1, 32, .base = 2), 0);
   nir_def *base = nir_imm_int64(&b, 0x110000);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_push_if(&b, cond);
   nir_jump(&b, nir_jump_return);
   nir_push_else(&b, NULL);
   nir_jump(&b, nir_jump_return);
   nir_pop_if(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *w_phi = make_phi(&b, pre, zero, 32);
   nir_phi_instr *s_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *body = nir_cursor_current_block(b.cursor);
   nir_def *v[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *off = nir_iadd_imm(&b, &iv_phi->def, (int)(k * 4));
      v[k] = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off)),
                             .align_mul = 4);
   }
   nir_def *w = &w_phi->def;
   nir_def *s = &s_phi->def;
   for (unsigned k = 0; k < 4; ++k) {
      w = nir_iadd(&b, w, s);
      s = nir_iadd(&b, s, v[k]);
   }
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 16);
   finish_phi(iv_phi, body, iv_next);
   finish_phi(w_phi, body, w);
   finish_phi(s_phi, body, s);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, nir_vec2(&b, &w_phi->def, &s_phi->def),
                    nir_imm_int64(&b, 0x120000), .write_mask = 3, .align_mul = 4);

   nir_validate_shader(b.shader, "before unreach_abel");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after unreach_abel");

   ralloc_free(b.shader);
}

/* 16. Regression: loops with a continue construct must be rejected by
 *     hoist_loop_invariant_iadd_terms() and match_simple_top_tested_loop()
 *     rather than walking loop->continue_contents. */
static void
test_continue_construct_refused(void)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL, "cont_const");

   nir_def *a = nir_load_preamble(&b, 1, 32, .base = 0);
   nir_def *c = nir_load_preamble(&b, 1, 32, .base = 2);
   nir_def *n = nir_load_preamble(&b, 1, 32, .base = 4);
   nir_def *zero = nir_imm_int(&b, 0);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_loop_add_continue_construct(loop);
   nir_phi_instr *iv_phi = make_phi(&b, pre, zero, 32);

   nir_push_if(&b, nir_ige(&b, &iv_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_push_continue(&b, loop);
   nir_block *cont_blk = nir_cursor_current_block(b.cursor);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, a, c), &iv_phi->def);
   nir_store_global(&b, sum, nir_imm_int64(&b, 0x130000),
                    .write_mask = 1, .align_mul = 4);
   nir_def *iv_next = nir_iadd_imm(&b, &iv_phi->def, 1);
   finish_phi(iv_phi, cont_blk, iv_next);
   nir_pop_loop(&b, loop);

   nir_validate_shader(b.shader, "before cont_construct");
   CHECK(!agx_nir_opt_factor_loop_mac(b.shader));
   nir_validate_shader(b.shader, "after cont_construct");
   CHECK(count_alu_op_in_block(pre, nir_op_iadd) == 0);

   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   if (!only || strcmp(only, "nested_2d") == 0)
      test_nested_2d_address_and_macs();
   if (!only || strcmp(only, "inv_mac32") == 0)
      test_standalone_invariant_mac(32);
   if (!only || strcmp(only, "inv_mac16") == 0)
      test_standalone_invariant_mac(16);
   if (!only || strcmp(only, "sum_lin") == 0)
      test_preexisting_sum_with_linear_iv_mac();
   if (!only || strcmp(only, "multi_impl") == 0)
      test_multi_impl_with_preamble();
   if (!only || strcmp(only, "step2") == 0)
      test_negative_non_unit_step_iv();
   if (!only || strcmp(only, "acc_use") == 0)
      test_negative_in_loop_acc_use();
   if (!only || strcmp(only, "nested_if") == 0)
      test_negative_nested_if_in_body();
   if (!only || strcmp(only, "dangling_sum_phi") == 0)
      test_factored_sum_phi_not_reused_after_removal();
   if (!only || strcmp(only, "abel_vec") == 0)
      test_abel_chain_vector_summands();
   if (!only || strcmp(only, "jump_pre") == 0)
      test_hoist_iadd_jump_preheader();
   if (!only || strcmp(only, "imad_vec_sh") == 0)
      test_imadshl_vector_const_shift();
   if (!only || strcmp(only, "body_phi") == 0)
      test_linear_iv_mac_with_body_phi();
   if (!only || strcmp(only, "unreach_body") == 0)
      test_hoist_iadd_unreachable_body_block();
   if (!only || strcmp(only, "unreach_mac") == 0)
      test_factor_mac_unreachable_loop();
   if (!only || strcmp(only, "unreach_abel") == 0)
      test_abel_chain_unreachable_loop();
   if (!only || strcmp(only, "cont_construct") == 0)
      test_continue_construct_refused();

   if (failures) {
      fprintf(stderr, "%u test failure(s)\n", failures);
      return EXIT_FAILURE;
   }
   return EXIT_SUCCESS;
}
