/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned
count_loops_in_list(struct exec_list *cf_list)
{
   unsigned n = 0;
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         n++;
      else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         n += count_loops_in_list(&nif->then_list);
         n += count_loops_in_list(&nif->else_list);
      }
   }
   return n;
}

static unsigned
count_op_in_cf(nir_cf_node *root, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node(block, root) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == op)
            n++;
      }
   }
   return n;
}

static nir_if *
find_first_top_if(nir_function_impl *impl)
{
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if)
         return nir_cf_node_as_if(node);
   }
   return NULL;
}

static nir_loop *
find_first_loop_in_list(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

/* Positive test: fast copy drops ix compares, border copy keeps them. */
static void
test_basic_unswitch(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_basic");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *kw_bound = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *in_w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *pad = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, kw_bound));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ix = nir_isub(&b, nir_iadd(&b, ox, k), pad);
      nir_def *in_bounds = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                                    nir_ilt(&b, ix, in_w));
      nir_push_if(&b, in_bounds);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), val), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before basic unswitch");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_opt_dead_cf(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after basic unswitch");

   if (!progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL basic: expected 2 loops (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }

   nir_if *unswitch = find_first_top_if(b.impl);
   nir_loop *fast_loop = unswitch ? find_first_loop_in_list(&unswitch->then_list) : NULL;
   nir_loop *border_loop = unswitch ? find_first_loop_in_list(&unswitch->else_list) : NULL;
   if (!fast_loop || !border_loop) {
      fprintf(stderr, "FAIL basic: missing fast/border loop\n");
      exit(1);
   }
   if (count_op_in_cf(&fast_loop->cf_node, nir_op_ilt) != 0 ||
       count_op_in_cf(&border_loop->cf_node, nir_op_ilt) == 0) {
      fprintf(stderr, "FAIL basic: fast ilt=%u (want 0), border ilt=%u (want >0)\n",
              count_op_in_cf(&fast_loop->cf_node, nir_op_ilt),
              count_op_in_cf(&border_loop->cf_node, nir_op_ilt));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Folded check that is also live-out must produce valid IR and fold the phi src. */
static void
test_live_out_folded_check(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_live_out_check");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *ok_var = nir_local_variable_create(b.impl, glsl_bool_type(), "ok");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, ok_var, nir_imm_false(&b), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_def *ix = nir_iadd(&b, ox, k);
      nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                             nir_ilt(&b, ix, w));
      nir_store_var(&b, ok_var, ok, 1);
      nir_push_if(&b, ok);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_def *val = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var), val), 1);
      }
      nir_pop_if(&b, NULL);
      nir_def *k_next = nir_iadd_imm(&b, k, 1);
      nir_store_var(&b, k_var, k_next, 1);
      nir_push_if(&b, nir_ige(&b, k_next, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
   }
   nir_pop_loop(&b, NULL);

   nir_def *out = nir_bcsel(&b, nir_load_var(&b, ok_var),
                            nir_load_var(&b, acc_var), nir_imm_float(&b, 0.0f));
   nir_store_global(&b, out, base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before live_out check");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after live_out check");
   if (!progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL live_out_check: expected valid unswitch (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Two sibling loops in the same CF list must both be unswitched. */
static void
test_sibling_loops(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_siblings");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);

   for (int s = 0; s < 2; ++s) {
      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
      nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, k_var);
         nir_push_if(&b, nir_ige(&b, k, n));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_def *ix = nir_iadd(&b, ox, k);
         nir_push_if(&b, nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)), nir_ilt(&b, ix, w)));
         {
            nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
            nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                          nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
         }
         nir_pop_if(&b, NULL);
         nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
      }
      nir_pop_loop(&b, NULL);
   }

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after sibling loops");
   if (!progress || count_loops_in_list(&b.impl->body) != 4) {
      fprintf(stderr, "FAIL siblings: expected 4 loops (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Negative cases that must NOT transform: init != 0, step != 1, top-exit header check. */
static void
test_negative_shape(const char *name, int init_val, int step_val, bool check_in_header)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "%s", name);
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, init_val), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_def *hdr_ok = NULL;
      nir_def *hdr_ix = NULL;
      if (check_in_header) {
         hdr_ix = nir_iadd(&b, ox, k);
         hdr_ok = nir_iand(&b, nir_ige(&b, hdr_ix, nir_imm_int(&b, 0)),
                           nir_ilt(&b, hdr_ix, w));
         nir_store_global(&b, nir_bcsel(&b, hdr_ok, nir_imm_float(&b, 1.0f),
                                        nir_imm_float(&b, 0.0f)), base_ptr);
      }

      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *ix = check_in_header ? hdr_ix : nir_iadd(&b, ox, k);
      nir_def *ok = check_in_header
         ? hdr_ok
         : nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)), nir_ilt(&b, ix, w));
      nir_push_if(&b, ok);
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, step_val), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, name);
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL %s: must not transform (progress=%d loops=%u)\n",
              name, progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Verify emitted guard rejects (n-1)*step overflow and unsigned limit >= 2^31. */
static void
test_guard_overflow_and_unsigned_limit(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_guard_edge");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *ix = nir_iadd(&b, ox, nir_ishl_imm(&b, k, 2));
      nir_push_if(&b, nir_ult(&b, ix, lim));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after guard edge unswitch");
   if (!progress) {
      fprintf(stderr, "FAIL guard_edge: expected transform\n");
      exit(1);
   }

   const struct { uint32_t ox_v, n_v, lim_v; bool expect; const char *desc; } cases[] = {
      { 0u, 4u, 100u, true, "safe_interior" },
      { 0u, 0x20000001u, 0x7fffffffu, false, "span_overflow" },
      { 0u, 4u, 0x80000000u, false, "unsigned_lim_ge_2p31" },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_shader *cl = nir_shader_clone(NULL, b.shader);
      nir_function_impl *impl = nir_shader_get_entrypoint(cl);
      nir_builder cb = nir_builder_create(impl);
      nir_foreach_block(blk, impl) {
         nir_foreach_instr_safe(ins, blk) {
            if (ins->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(ins);
            if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
               cb.cursor = nir_before_instr(ins);
               nir_def_replace(&intr->def, nir_imm_ivec3(&cb, (int)cases[c].ox_v, 0, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant &&
                       intr->def.bit_size == 32) {
               uint32_t off = nir_src_as_uint(intr->src[0]);
               cb.cursor = nir_before_instr(ins);
               uint32_t val = off == 0 ? cases[c].n_v : cases[c].lim_v;
               nir_def_replace(&intr->def, nir_imm_int(&cb, (int)val));
            }
         }
      }
      bool p2;
      do {
         p2 = false;
         p2 |= nir_opt_constant_folding(cl);
         p2 |= nir_opt_copy_prop(cl);
         p2 |= nir_opt_dce(cl);
      } while (p2);
      nir_if *unsw = find_first_top_if(impl);
      if (!unsw || !nir_src_is_const(unsw->condition) ||
          nir_src_as_bool(unsw->condition) != cases[c].expect) {
         fprintf(stderr, "FAIL guard_edge %s: cond did not fold to %d\n",
                 cases[c].desc, cases[c].expect);
         exit(1);
      }
      ralloc_free(cl);
   }
   ralloc_free(b.shader);
}

/* Regression: depth-11 uniform invariant chain multiplying the IV (`inv11 * k`)
 * must not cause analyze_affine_cached() and emit_affine() to disagree and
 * rematerialize the loop header phi `k` into the preheader. */
static void
test_deep_invariant_imul_factor(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_deep_imul");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Build a depth-11 pure uniform invariant chain inside the loop body. */
      nir_def *inv = stride;
      for (unsigned i = 0; i < 11; ++i)
         inv = nir_iadd(&b, inv, stride);

      nir_def *ix = nir_iadd(&b, ox, nir_imul(&b, inv, k));
      nir_push_if(&b, nir_ult(&b, ix, w));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before deep_imul");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after deep_imul");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL deep_imul: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a depth-10 invariant node cached in `inv_cache` must not allow a
 * depth-11 non-affine consumer (`iand(inv10, stride)`) to pass analysis and
 * then fail fresh `safe_invariant(..., 10)` in `emit_affine()`, hitting
 * UNREACHABLE("unexpected affine op"). */
static void
test_cached_invariant_depth_mismatch(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_cache_depth");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Depth-9 invariant chain inside the loop body, visited at remaining
       * depth 9 (succeeds and is cached as invariant in inv_cache), then fed
       * into a 2-level non-affine `iand` chain (true depth 11 > 10). */
      nir_def *inv9 = stride;
      for (unsigned i = 0; i < 9; ++i)
         inv9 = nir_iadd(&b, inv9, stride);
      nir_def *deep_and = nir_iand(&b, nir_iand(&b, inv9, stride), stride);

      nir_def *ix = nir_iadd(&b, inv9, nir_iadd(&b, ox, nir_iadd(&b, deep_and, k)));
      nir_push_if(&b, nir_ult(&b, ix, w));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                       nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "before cache_depth");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after cache_depth");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL cache_depth: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a loop whose predecessor block is unreachable (e.g. after a
 * no-exit loop) must not be unswitched. */
static void
test_unreachable_preheader(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_preheader");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   /* No-exit loop makes the following preheader block unreachable while
    * remaining a valid CFG predecessor of the second loop's header. */
   nir_push_loop(&b);
   nir_pop_loop(&b, NULL);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
   nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                          nir_ilt(&b, ix, w));
   nir_if *body_if = nir_push_if(&b, ok);
   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
   nir_def *acc_hit = nir_fadd(&b, &acc_phi->def,
                               nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   nir_pop_if(&b, body_if);
   nir_def *acc_next = nir_if_phi(&b, acc_hit, &acc_phi->def);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   nir_validate_shader(b.shader, "before unreach_preheader");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_preheader");
   if (progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL unreach_preheader: expected no transform (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: an unreachable block inside a reachable loop may validly cite an
 * outside def that does not dominate the loop preheader; def_outside_loop()
 * must not treat it as preheader-available and hoist it before the loop. */
static void
test_unreachable_check_non_dom_def(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_nondom");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *flag = nir_ine_imm(&b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4)), 0);
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));

   /* Uniform def living solely inside a sibling if-then block (does NOT
    * dominate the loop preheader). */
   nir_push_if(&b, flag);
   nir_def *non_dom_lim = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16));
   nir_pop_if(&b, NULL);

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   /* Inside a branch whose arm enters a no-exit inner loop, the block after
    * the inner loop is unreachable inside outer_loop. */
   nir_if *dead_guard = nir_push_if(&b, flag);
   {
      nir_loop *inf = nir_push_loop(&b);
      (void)inf;
      nir_pop_loop(&b, NULL);

      nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
      nir_push_if(&b, nir_ult(&b, ix, non_dom_lim));
      {
         nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
         nir_store_global(&b, nir_load_global(&b, 1, 32, addr, .align_mul = 4), base_ptr);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, dead_guard);

   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, &acc_phi->def);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   nir_validate_shader(b.shader, "before unreach_nondom");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_nondom");
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL unreach_nondom: expected no transform (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: a conditional in-loop def that does not dominate the loop exit
 * may still be referenced by an unreachable block after the loop; building a
 * reachable live-out merge phi for it violates SSA dominance on else_end. */
static void
test_unreachable_outside_use_liveout(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                  "unswitch_unreach_liveout");
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *w = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8));
   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *zero_f = nir_imm_float(&b, 0.0f);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&k_phi->instr, &k_phi->def, 1, 32);
   nir_phi_instr_add_src(k_phi, pre, zero_i);

   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);
   nir_phi_instr_add_src(acc_phi, pre, zero_f);

   nir_push_if(&b, nir_ige(&b, &k_phi->def, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_def *ix = nir_iadd(&b, ox, &k_phi->def);
   nir_def *ok = nir_iand(&b, nir_ige(&b, ix, nir_imm_int(&b, 0)),
                          nir_ilt(&b, ix, w));
   nir_if *body_if = nir_push_if(&b, ok);
   nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
   nir_def *cond_val = nir_fadd(&b, &acc_phi->def,
                                nir_load_global(&b, 1, 32, addr, .align_mul = 4));
   nir_pop_if(&b, body_if);
   nir_def *acc_next = nir_if_phi(&b, cond_val, &acc_phi->def);
   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   nir_instr_insert(nir_before_block(header), &acc_phi->instr);
   nir_pop_loop(&b, loop);

   nir_store_global(&b, &acc_phi->def, base_ptr);
   /* Unreachable block after a no-exit loop uses conditional in-loop `cond_val`. */
   nir_push_loop(&b);
   nir_pop_loop(&b, NULL);
   nir_store_global(&b, cond_val, base_ptr);

   nir_validate_shader(b.shader, "before unreach_liveout");

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, "after unreach_liveout");
   if (progress || count_loops_in_list(&b.impl->body) != 2) {
      fprintf(stderr, "FAIL unreach_liveout: expected safe bailout (progress=%d loops=%u)\n",
              progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

/* Regression: safe_invariant_height() must not speculatively hoist trapping
 * integer division (`idiv`/`udiv`/`imod`/`umod`/`irem`) or dynamically-indexed
 * `load_push_constant` out of a loop body / conditional guard before the loop. */
static void
test_no_speculative_div_or_dyn_pc(bool use_dyn_pc)
{
   const nir_shader_compiler_options opts = {0};
   const char *name = use_dyn_pc ? "unswitch_spec_dyn_pc" : "unswitch_spec_div";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts, "%s", name);
   nir_def *ox = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *a = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *d = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8));
   nir_def *base_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 16));

   nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_variable *k_var = nir_local_variable_create(b.impl, glsl_int_type(), "k");
   nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 1);
   nir_store_var(&b, k_var, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *k = nir_load_var(&b, k_var);
      nir_push_if(&b, nir_ige(&b, k, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      /* Guarded inside the loop body (never runs if n <= 0 or guard is false). */
      nir_push_if(&b, nir_ine_imm(&b, d, 0));
      {
         nir_def *lim = use_dyn_pc
            ? nir_load_push_constant(&b, 1, 32, nir_ishl_imm(&b, d, 2))
            : nir_idiv(&b, a, d);
         nir_def *ix = nir_iadd(&b, ox, k);
         nir_push_if(&b, nir_ult(&b, ix, lim));
         {
            nir_def *addr = nir_iadd(&b, base_ptr, nir_u2u64(&b, nir_imul_imm(&b, ix, 4)));
            nir_store_var(&b, acc_var, nir_fadd(&b, nir_load_var(&b, acc_var),
                          nir_load_global(&b, 1, 32, addr, .align_mul = 4)), 1);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
      nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_store_global(&b, nir_load_var(&b, acc_var), base_ptr);
   nir_lower_vars_to_ssa(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, name);

   bool progress = agx_nir_opt_unswitch_affine_bounds(b.shader);
   nir_validate_shader(b.shader, name);
   if (progress || count_loops_in_list(&b.impl->body) != 1) {
      fprintf(stderr, "FAIL %s: must not speculatively hoist (progress=%d loops=%u)\n",
              name, progress, count_loops_in_list(&b.impl->body));
      exit(1);
   }
   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   glsl_type_singleton_init_or_ref();
   if (!only || strcmp(only, "basic") == 0)
      test_basic_unswitch();
   if (!only || strcmp(only, "live_out") == 0)
      test_live_out_folded_check();
   if (!only || strcmp(only, "siblings") == 0)
      test_sibling_loops();
   if (!only || strcmp(only, "neg_init_nonzero") == 0)
      test_negative_shape("neg_init_nonzero", 1, 1, false);
   if (!only || strcmp(only, "neg_step_ne1") == 0)
      test_negative_shape("neg_step_ne1", 0, 2, false);
   if (!only || strcmp(only, "neg_header_check") == 0)
      test_negative_shape("neg_header_check", 0, 1, true);
   if (!only || strcmp(only, "guard_edge") == 0)
      test_guard_overflow_and_unsigned_limit();
   if (!only || strcmp(only, "deep_imul") == 0)
      test_deep_invariant_imul_factor();
   if (!only || strcmp(only, "cache_depth") == 0)
      test_cached_invariant_depth_mismatch();
   if (!only || strcmp(only, "unreach_preheader") == 0)
      test_unreachable_preheader();
   if (!only || strcmp(only, "unreach_nondom") == 0)
      test_unreachable_check_non_dom_def();
   if (!only || strcmp(only, "unreach_liveout") == 0)
      test_unreachable_outside_use_liveout();
   if (!only || strcmp(only, "spec_div") == 0)
      test_no_speculative_div_or_dyn_pc(false);
   if (!only || strcmp(only, "spec_dyn_pc") == 0)
      test_no_speculative_div_or_dyn_pc(true);
   glsl_type_singleton_decref();
   return 0;
}
