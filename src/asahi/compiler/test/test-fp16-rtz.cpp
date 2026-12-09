/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static uint16_t
fold_u16_result(nir_shader *s)
{
   nir_opt_constant_folding(s);
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               EXPECT_TRUE(nir_src_is_const(st->src[0]));
               return (uint16_t)nir_src_as_uint(st->src[0]);
            }
         }
      }
   }
   ADD_FAILURE() << "missing store_global";
   return 0;
}

static uint16_t
eval_fadd_rtz(uint16_t a, uint16_t b_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_add");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_fadd(&b, nir_imm_intN_t(&b, a, 16),
                         nir_imm_intN_t(&b, b_bits, 16));
   nir_store_global(&b, r, p, .align_mul = 2);
   EXPECT_TRUE(agx_nir_lower_fp16_rtz(b.shader));
   nir_validate_shader(b.shader, "fp16_rtz_add");
   uint16_t out = fold_u16_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint16_t
eval_fmul_rtz(uint16_t a, uint16_t b_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_mul");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_fmul(&b, nir_imm_intN_t(&b, a, 16),
                         nir_imm_intN_t(&b, b_bits, 16));
   nir_store_global(&b, r, p, .align_mul = 2);
   EXPECT_TRUE(agx_nir_lower_fp16_rtz(b.shader));
   nir_validate_shader(b.shader, "fp16_rtz_mul");
   uint16_t out = fold_u16_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

static uint16_t
eval_ffma_rtz(uint16_t a, uint16_t b_bits, uint16_t c)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_fma");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *r = nir_ffma(&b, nir_imm_intN_t(&b, a, 16),
                         nir_imm_intN_t(&b, b_bits, 16),
                         nir_imm_intN_t(&b, c, 16));
   nir_store_global(&b, r, p, .align_mul = 2);
   EXPECT_TRUE(agx_nir_lower_fp16_rtz(b.shader));
   nir_validate_shader(b.shader, "fp16_rtz_fma");
   uint16_t out = fold_u16_result(b.shader);
   ralloc_free(b.shader);
   return out;
}

TEST(Fp16Rtz, NoOpWithoutExecutionMode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_no_rtz");
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *y = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 2), .align_mul = 2);
   nir_store_global(&b, nir_fadd(&b, x, y), nir_iadd_imm(&b, p, 4), .align_mul = 2);

   EXPECT_FALSE(agx_nir_lower_fp16_rtz(b.shader));
   nir_validate_shader(b.shader, "fp16_no_rtz");
   ralloc_free(b.shader);
}

TEST(Fp16Rtz, ExactAddMulFmaEdgeCases)
{
   /* 1.0h (0x3c00) + -min_denorm (0x8001): exact result < 1.0h, RTZ steps down
    * to 0x3bff (1.0h - 2^-11), whereas RTNE rounds back to 1.0h. */
   EXPECT_EQ(eval_fadd_rtz(0x3c00, 0x8001), 0x3bffu);
   /* 1.0h + +min_denorm (0x0001): exact result > 1.0h, RTZ stays 0x3c00. */
   EXPECT_EQ(eval_fadd_rtz(0x3c00, 0x0001), 0x3c00u);
   /* Overflow of finite sum: 65504.0h (0x7bff) + 16.0h (0x4c00) = 65520.0 ->
    * RTZ clamps to max finite 65504.0h (0x7bff), negative to 0xfbff. */
   EXPECT_EQ(eval_fadd_rtz(0x7bff, 0x4c00), 0x7bffu);
   EXPECT_EQ(eval_fadd_rtz(0xfbff, 0xcc00), 0xfbffu);
   /* +inf + 1.0h stays +inf (0x7c00). */
   EXPECT_EQ(eval_fadd_rtz(0x7c00, 0x3c00), 0x7c00u);
   /* 1.0h + (-1.0h) = +0.0h; -0.0h + -0.0h = -0.0h. */
   EXPECT_EQ(eval_fadd_rtz(0x3c00, 0xbc00), 0x0000u);
   EXPECT_EQ(eval_fadd_rtz(0x8000, 0x8000), 0x8000u);

   /* Mul overflow -> max finite; tiny product -> +0/-0. */
   EXPECT_EQ(eval_fmul_rtz(0x7bff, 0x4000), 0x7bffu);
   EXPECT_EQ(eval_fmul_rtz(0x0001, 0x3800), 0x0000u);
   EXPECT_EQ(eval_fmul_rtz(0x8001, 0x3800), 0x8000u);

   /* Fused FMA: (0x0001 * 0x8001) + 1.0h -> negative tiny product pulls 1.0h
    * down to 0x3bff; single-rounded. */
   EXPECT_EQ(eval_ffma_rtz(0x0001, 0x8001, 0x3c00), 0x3bffu);
}

TEST(Fp16Rtz, PreservesExplicitRtneOverrideAndLowersDefaultConvert)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_conv");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   /* 1.0f + 0.75 ULP_f16 = 1.0 + 3*2^-12 = 1.000732421875f:
    * RTNE -> 0x3c01, RTZ -> 0x3c00. */
   nir_def *v = nir_imm_float(&b, 1.000732421875f);
   nir_def *rtz_c = nir_f2f16(&b, v);
   nir_def *rtne_c = nir_f2f16_rtne(&b, v);
   nir_store_global(&b, rtz_c, p, .align_mul = 2);
   nir_store_global(&b, rtne_c, nir_iadd_imm(&b, p, 4), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_rtz(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_validate_shader(b.shader, "fp16_rtz_conv");

   unsigned found = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               ASSERT_TRUE(nir_src_is_const(st->src[0]));
               uint16_t got = (uint16_t)nir_src_as_uint(st->src[0]);
               if (found == 0)
                  EXPECT_EQ(got, 0x3c00u);
               else
                  EXPECT_EQ(got, 0x3c01u);
               ++found;
            }
         }
      }
   }
   EXPECT_EQ(found, 2u);
   ralloc_free(b.shader);
}

TEST(Fp16Rtz, IntToFp16ClampsOverflowAndRoundsTowardZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_i2f");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   /* 2049 = 0x801: exact fp16 neighbors are 2048 (0x6800) and 2050 (0x6801).
    * RTNE rounds 2049 to even 2048; 2051 rounds to 2052 in RTNE, 2050 in RTZ! */
   nir_def *r1 = nir_i2f16(&b, nir_imm_int(&b, 2051));
   nir_def *r2 = nir_i2f16(&b, nir_imm_int(&b, -100000));
   nir_def *r3 = nir_u2f16(&b, nir_imm_int(&b, 100000));
   nir_store_global(&b, r1, p, .align_mul = 2);
   nir_store_global(&b, r2, nir_iadd_imm(&b, p, 4), .align_mul = 2);
   nir_store_global(&b, r3, nir_iadd_imm(&b, p, 8), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp16_rtz(b.shader));
   nir_opt_constant_folding(b.shader);
   nir_validate_shader(b.shader, "fp16_rtz_i2f");

   const uint16_t expected[3] = {0x6801u, 0xfbffu, 0x7bffu};
   unsigned idx = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_store_global) {
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               ASSERT_TRUE(nir_src_is_const(st->src[0]));
               EXPECT_EQ((uint16_t)nir_src_as_uint(st->src[0]), expected[idx]);
               ++idx;
            }
         }
      }
   }
   EXPECT_EQ(idx, 3u);
   ralloc_free(b.shader);
}

TEST(Fp16Rtz, LowersFp16SubgroupFaddAndFmul)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_sg");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 16, p, .align_mul = 2);
   nir_def *r = nir_reduce(&b, x, .reduction_op = nir_op_fadd);
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_subgroups_g17p(b.shader));
   bool has_reduce = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_reduce)
               has_reduce = true;
         }
      }
   }
   EXPECT_FALSE(has_reduce);
   nir_validate_shader(b.shader, "fp16_rtz_sg");
   ralloc_free(b.shader);
}

TEST(Fp16Rtz, CompilesEndToEndAcrossEncodings)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G16G, AGX_CHIP_G17C}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp16_rtz_e2e");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *lane = nir_u2u64(&b, nir_load_local_invocation_index(&b));
      nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, lane, 4));

      nir_def *a = nir_load_global(&b, 1, 16, addr, .align_mul = 2);
      nir_def *c = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 2), .align_mul = 2);
      nir_def *d = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, addr, 4), .align_mul = 2);
      nir_def *f = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *i = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);

      nir_def *sum = nir_fadd(&b, a, c);
      nir_def *prod = nir_fmul(&b, sum, d);
      nir_def *fma = nir_ffma(&b, prod, a, nir_f2f16(&b, f));
      nir_def *out = nir_fadd(&b, fma, nir_i2f16(&b, i));
      nir_store_global(&b, out, nir_iadd_imm(&b, addr, 16), .align_mul = 2);

      agx_shader_key key = {};
      key.dev.chip = chip;
      key.dev.encoding = (chip == AGX_CHIP_G13G) ? AGX_ISA_ENCODING_AGX2
                       : (chip == AGX_CHIP_G17C) ? AGX_ISA_ENCODING_AGX3C
                                                 : AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      key.reserved_preamble = 32;

      if (chip == AGX_CHIP_G17C)
         agx_preprocess_nir_m5(b.shader);
      else if (chip == AGX_CHIP_G16G)
         agx_preprocess_nir_native(b.shader, chip);
      else
         agx_preprocess_nir(b.shader);

      agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_GT(part.info.main_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

} // namespace
