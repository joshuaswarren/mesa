#include <cstdint>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_constant_expressions.h"
extern "C" {
#include "agx_nir.h"
}

static nir_const_value
evaluate_minmax(nir_scalar value, nir_def *a, nir_def *b, uint64_t x,
                uint64_t y, unsigned mode)
{
   if (value.def == a || value.def == b)
      return nir_const_value_for_uint(value.def == a ? x : y,
                                      value.def->bit_size);
   if (nir_scalar_is_const(value))
      return nir_const_value_for_uint(nir_scalar_as_uint(value),
                                      value.def->bit_size);
   if (!nir_scalar_is_alu(value)) {
      ADD_FAILURE() << "Unexpected instruction";
      return {};
   }
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(value.def));
   const nir_op_info *info = &nir_op_infos[alu->op];
   nir_const_value sources[NIR_ALU_MAX_INPUTS] = {};
   nir_const_value *pointers[NIR_ALU_MAX_INPUTS] = {};
   unsigned bits = nir_alu_type_get_type_size(info->output_type) == 0
                   ? alu->def.bit_size : 0;
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      nir_scalar src = nir_scalar_chase_alu_src(value, i);
      sources[i] = evaluate_minmax(src, a, b, x, y, mode);
      pointers[i] = &sources[i];
      if (!bits && nir_alu_type_get_type_size(info->input_types[i]) == 0)
         bits = src.def->bit_size;
   }
   nir_const_value result = {};
   nir_eval_const_opcode(alu->op, &result, nullptr, 1, bits ? bits : 32,
                         pointers, mode);
   return result;
}

TEST(MinmaxCanonical, PreservesSpecialValuesAcrossWidthsAndFlushModes)
{
   for (unsigned bits : {16u, 32u, 64u}) {
      const unsigned fraction = bits == 16 ? 10 : bits == 32 ? 23 : 52;
      const uint64_t sign = uint64_t(1) << (bits - 1);
      const uint64_t mask = sign | (sign - 1);
      const uint64_t mantissa = (uint64_t(1) << fraction) - 1;
      const uint64_t exponent = (sign - 1) & ~mantissa;
      const unsigned ftz = bits == 16
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 : bits == 32
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32
         : FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP64;
      for (bool flush : {false, true}) {
         for (bool maximum : {false, true}) {
            nir_builder nb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "selected minmax result");
            nb.shader->info.float_controls_execution_mode = flush ? ftz : 0;
            nb.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
            nir_def *a = agx_test_load_preamble(&nb, 1, bits, 0);
            nir_def *b = agx_test_load_preamble(&nb, 1, bits, 4);
            nir_def *out = maximum ? nir_fmax(&nb, a, b) : nir_fmin(&nb, a, b);
            nir_def *keep = nir_mov(&nb, out);
            ASSERT_TRUE(nir_lower_alu(nb.shader));
            nir_scalar result = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
            auto canonical = [&](uint64_t word) {
               return flush && !(word & exponent) ? word & sign : word;
            };
            auto nan = [&](uint64_t word) {
               return (word & exponent) == exponent && (word & mantissa);
            };
            auto check = [&](uint64_t x, uint64_t y) {
               x &= mask; y &= mask;
               const uint64_t quiet = uint64_t(1) << (fraction - 1);
               if (bits == 64 && ((nan(x) && !(x & quiet)) ||
                                  (nan(y) && !(y & quiet))))
                  return;
               uint64_t cx = canonical(x), cy = canonical(y);
               nir_const_value actual = evaluate_minmax(
                  result, a, b, x, y, flush ? ftz : 0);
               uint64_t got = nir_const_value_as_uint(actual, bits);
               if (nan(cx) && nan(cy)) {
                  EXPECT_TRUE(nan(got));
                  return;
               }
               uint64_t expected;
               if (nan(cx)) expected = cy;
               else if (nan(cy)) expected = cx;
               else if (!(cx & ~sign) && !(cy & ~sign))
                  expected = maximum ? cx & cy : cx | cy;
               else {
                  uint64_t ox = cx & sign ? (~cx & mask) : cx | sign;
                  uint64_t oy = cy & sign ? (~cy & mask) : cy | sign;
                  expected = (maximum ? ox > oy : ox < oy) ? cx : cy;
               }
               EXPECT_EQ(got, expected) << bits << " " << flush << " "
                  << maximum << " " << x << " " << y;
            };
            const uint64_t edges[] = {0, sign, 1, sign | 1, mantissa,
               sign | mantissa, mantissa + 1, sign | (mantissa + 1),
               exponent - 1, sign | (exponent - 1), exponent, sign | exponent,
               exponent | 1, sign | exponent | 1, exponent | mantissa,
               sign | exponent | mantissa};
            for (uint64_t x : edges)
               for (uint64_t y : edges) check(x, y);
            uint64_t random = 0x987654321fedcbaULL;
            for (unsigned i = 0; i < 10000; ++i) {
               random ^= random << 13; random ^= random >> 7;
               random ^= random << 17;
               uint64_t x = random;
               random ^= random << 13; random ^= random >> 7;
               random ^= random << 17;
               check(x, random);
            }
            nir_validate_shader(nb.shader, "selected minmax result");
            ralloc_free(nb.shader);
         }
      }
   }
}

TEST(MinmaxCanonical, FmulzAbsMinRewriteIsBitExactAcrossSpecialValues)
{
   for (unsigned bits : {16u, 32u}) {
      const unsigned fraction = bits == 16 ? 10 : 23;
      const uint64_t sign = uint64_t(1) << (bits - 1);
      const uint64_t mask = sign | (sign - 1);
      const uint64_t mantissa = (uint64_t(1) << fraction) - 1;
      const uint64_t exponent = (sign - 1) & ~mantissa;
      const unsigned ftz = bits == 16
         ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16
         : FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      for (bool flush : {false, true}) {
         for (bool use_fneu : {false, true}) {
            nir_builder nb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz abs min");
            nb.shader->info.float_controls_execution_mode = flush ? ftz : 0;
            nb.fp_math_ctrl = nir_fp_preserve_inf | nir_fp_preserve_nan;
            nir_def *a = agx_test_load_preamble(&nb, 1, bits, 0);
            nir_def *b = agx_test_load_preamble(&nb, 1, bits, 4);
            nir_def *z = nir_imm_floatN_t(&nb, 0.0, bits);
            nir_def *aa = nir_fabs(&nb, a);
            nir_def *ab = nir_fabs(&nb, b);
            nir_def *mn = bits == 32 ? nir_fmin_agx(&nb, aa, ab)
                                     : nir_fmin(&nb, aa, ab);
            nir_def *prod = nir_fmul(&nb, a, b);
            nir_def *sel = use_fneu
               ? nir_bcsel(&nb, nir_fneu(&nb, mn, z), prod, z)
               : nir_bcsel(&nb, nir_feq(&nb, mn, z), z, prod);
            nir_def *keep = nir_mov(&nb, sel);
            nir_store_global(&nb, keep, nir_imm_int64(&nb, 0));

            nir_shader *ref = nir_shader_clone(NULL, nb.shader);
            ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
            NIR_PASS(_, nb.shader, nir_opt_dce);
            nir_validate_shader(nb.shader, "fmulz abs min");

            /* Confirm fabs and fmin[_agx] were eliminated while the 2-bcsel
             * cascade remains live. */
            unsigned fabs_cnt = 0, fmin_cnt = 0, bcsel_cnt = 0;
            nir_foreach_function_impl(impl, nb.shader) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type != nir_instr_type_alu)
                        continue;
                     nir_op op = nir_instr_as_alu(instr)->op;
                     if (op == nir_op_fabs)
                        fabs_cnt++;
                     if (op == nir_op_fmin || op == nir_op_fmin_agx)
                        fmin_cnt++;
                     if (op == nir_op_bcsel)
                        bcsel_cnt++;
                  }
               }
            }
            EXPECT_EQ(fabs_cnt, 0u);
            EXPECT_EQ(fmin_cnt, 0u);
            EXPECT_EQ(bcsel_cnt, 2u);

            nir_def *ref_a = NULL, *ref_b = NULL, *ref_keep = NULL;
            nir_foreach_function_impl(impl, ref) {
               nir_foreach_block(block, impl) {
                  nir_foreach_instr(instr, block) {
                     if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic == nir_intrinsic_load_preamble) {
                           if (nir_intrinsic_base(intr) == 0)
                              ref_a = &intr->def;
                           else
                              ref_b = &intr->def;
                        }
                     } else if (instr->type == nir_instr_type_alu &&
                                nir_instr_as_alu(instr)->op == nir_op_mov) {
                        ref_keep = &nir_instr_as_alu(instr)->def;
                     }
                  }
               }
            }
            ASSERT_NE(ref_a, nullptr);
            ASSERT_NE(ref_b, nullptr);
            ASSERT_NE(ref_keep, nullptr);

            nir_scalar opt_s = nir_scalar_chase_alu_src(nir_get_scalar(keep, 0), 0);
            nir_scalar ref_s = nir_scalar_chase_alu_src(nir_get_scalar(ref_keep, 0), 0);
            const uint64_t edges[] = {0, sign, 1, sign | 1, mantissa,
               sign | mantissa, mantissa + 1, sign | (mantissa + 1),
               exponent - 1, sign | (exponent - 1), exponent, sign | exponent,
               exponent | 1, sign | exponent | 1, exponent | mantissa,
               sign | exponent | mantissa};
            for (uint64_t x : edges) {
               for (uint64_t y : edges) {
                  uint64_t got = nir_const_value_as_uint(
                     evaluate_minmax(opt_s, a, b, x & mask, y & mask, flush ? ftz : 0), bits);
                  uint64_t exp_val = nir_const_value_as_uint(
                     evaluate_minmax(ref_s, ref_a, ref_b, x & mask, y & mask, flush ? ftz : 0), bits);
                  const bool got_nan = (got & exponent) == exponent && (got & mantissa);
                  const bool exp_nan = (exp_val & exponent) == exponent && (exp_val & mantissa);
                  if (got_nan && exp_nan)
                     continue;
                  EXPECT_EQ(got, exp_val) << bits << " " << flush << " " << use_fneu
                                          << " " << x << " " << y;
               }
            }
            ralloc_free(ref);
            ralloc_free(nb.shader);
         }
      }
   }
}

TEST(MinmaxCanonical, FmulzAbsMinEdgeCasesAndGuards)
{
   /* Negative non-zero constant must NOT be rewritten: min(|a|, -1.0) == 0.0
    * is always false, whereas a == 0.0 would be true when a == 0. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz neg const guard");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), nir_imm_float(&nb, -1.0f));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_FALSE(agx_nir_opt_fmulz_abs_min(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Positive subnormal constant must NOT be treated as positive non-zero
    * because under FTZ min(|a|, subnorm) flushes to 0 even when a != 0. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz subnorm const guard");
      nb.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *mn = nir_fmin_agx(&nb, nir_fabs(&nb, a), nir_imm_int(&nb, 1u));
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), a);
      nir_mov(&nb, sel);
      EXPECT_FALSE(agx_nir_opt_fmulz_abs_min(nb.shader));
      ralloc_free(nb.shader);
   }

   /* Same operand (a == b) and positive constant collapse to a single bcsel. */
   for (bool use_pos_const : {false, true}) {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fmulz single select");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *aa = nir_fabs(&nb, a);
      nir_def *rhs = use_pos_const ? nir_imm_float(&nb, 2.5f) : aa;
      nir_def *mn = nir_fmin_agx(&nb, aa, rhs);
      nir_def *sel = nir_bcsel(&nb, nir_feq(&nb, mn, nir_imm_float(&nb, 0.0f)),
                               nir_imm_float(&nb, 0.0f), nir_fmul(&nb, a, a));
      nir_store_global(&nb, sel, nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      NIR_PASS(_, nb.shader, nir_opt_dce);
      nir_validate_shader(nb.shader, "fmulz single select");
      unsigned bcsels = 0, fabs_cnt = 0;
      nir_foreach_function_impl(impl, nb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               bcsels += (op == nir_op_bcsel);
               fabs_cnt += (op == nir_op_fabs);
            }
         }
      }
      EXPECT_EQ(bcsels, 1u);
      EXPECT_EQ(fabs_cnt, 0u);
      ralloc_free(nb.shader);
   }

   /* Direct feq(fabs(x), 0.0) and fneu(fneg(x), 0.0) strip redundant modifiers. */
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zero cmp strip");
      nir_def *a = agx_test_load_preamble(&nb, 1, 32, 0);
      nir_def *eq = nir_feq(&nb, nir_fabs(&nb, a), nir_imm_float(&nb, 0.0f));
      nir_def *ne = nir_fneu(&nb, nir_fneg(&nb, a), nir_imm_float(&nb, 0.0f));
      nir_store_global(&nb, nir_b2i32(&nb, nir_ior(&nb, eq, ne)),
                       nir_imm_int64(&nb, 0));
      ASSERT_TRUE(agx_nir_opt_fmulz_abs_min(nb.shader));
      NIR_PASS(_, nb.shader, nir_opt_dce);
      nir_validate_shader(nb.shader, "zero cmp strip");
      unsigned mods = 0, cmps = 0;
      nir_foreach_function_impl(impl, nb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_op op = nir_instr_as_alu(instr)->op;
               mods += (op == nir_op_fabs || op == nir_op_fneg);
               cmps += (op == nir_op_feq || op == nir_op_fneu);
            }
         }
      }
      EXPECT_EQ(mods, 0u);
      EXPECT_EQ(cmps, 2u);
      ralloc_free(nb.shader);
   }
}
