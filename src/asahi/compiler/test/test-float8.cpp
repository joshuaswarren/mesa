/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>

#include "agx_compiler.h"
#include "agx_test.h"

extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "util/float8.h"
#include "util/half_float.h"
#include "util/u_math.h"
}

namespace {

static uint32_t
eval_fp8_unop(nir_op op, uint32_t input, unsigned src_bits, unsigned dst_bits)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_eval");
   nir_def *src = nir_imm_intN_t(&b, input, src_bits);
   nir_def *res = nir_build_alu1(&b, op, src);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out,
      dst_bits == 8 ? glsl_uint8_t_type() : glsl_uint_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8");
   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint32_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = dst_bits == 8 ? cv[0].u8 : cv[0].u32;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f16_nan(uint16_t bits)
{
   return (bits & 0x7fffu) > 0x7c00u;
}

static uint16_t
eval_fp8_to_f16(nir_op fp8_op, nir_op f16_op, uint8_t input)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "float8_to_f16_eval");
   nir_def *src = nir_imm_intN_t(&b, input, 8);
   nir_def *f32 = nir_build_alu1(&b, fp8_op, src);
   nir_def *res = nir_build_alu1(&b, f16_op, f32);
   nir_variable *out = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_uint16_t_type(), "out");
   nir_store_var(&b, out, res, 1);

   EXPECT_TRUE(agx_nir_lower_float8(b.shader));
   nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp16");

   /* Ensure direct FP8->FP16 lowering fused away both f2f16 and 32-bit widening. */
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         EXPECT_NE(op, nir_op_f2f16);
         EXPECT_NE(op, nir_op_f2f16_rtne);
         EXPECT_NE(op, nir_op_f2f16_rtz);
         EXPECT_NE(op, nir_op_u2u32);
      }
   }

   nir_opt_constant_folding(b.shader);
   nir_opt_dce(b.shader);

   uint16_t folded = 0;
   bool found = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_const_value *cv = nir_src_as_const_value(intr->src[1]);
         EXPECT_NE(cv, nullptr);
         if (cv) {
            folded = cv[0].u16;
            found = true;
         }
      }
   }
   EXPECT_TRUE(found);
   ralloc_free(b.shader);
   return folded;
}

static bool
is_f32_nan(uint32_t bits)
{
   return (bits & 0x7fffffffu) > 0x7f800000u;
}

static bool
is_e4m3_nan(uint8_t bits)
{
   return (bits & 0x7fu) == 0x7fu;
}

static bool
is_e5m2_nan(uint8_t bits)
{
   return (bits & 0x7fu) > 0x7cu;
}

static const struct glsl_type *
make_cmat(unsigned size, enum glsl_base_type base, enum glsl_cmat_use use)
{
   struct glsl_cmat_description desc = {};
   desc.rows = size;
   desc.cols = size;
   desc.element_type = base;
   desc.scope = SCOPE_SUBGROUP;
   desc.use = use;
   return glsl_cmat_type(&desc);
}

} /* namespace */

TEST(AGXFloat8, E4M3ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e4m3fn2f, i, 8, 32);
      uint32_t exp = fui(_mesa_e4m3fn_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloatAll256)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t got = eval_fp8_unop(nir_op_e5m22f, i, 8, 32);
      uint32_t exp = fui(_mesa_e5m2_to_float(i));
      if (is_f32_nan(exp))
         EXPECT_TRUE(is_f32_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E4M3ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (nir_op f16_op : ops) {
      for (unsigned i = 0; i < 256; ++i) {
         uint16_t got = eval_fp8_to_f16(nir_op_e4m3fn2f, f16_op, i);
         uint16_t exp = _mesa_float_to_half(_mesa_e4m3fn_to_float(i));
         if (is_f16_nan(exp))
            EXPECT_TRUE(is_f16_nan(got)) << "op=" << f16_op << " i=" << i;
         else
            EXPECT_EQ(got, exp) << "op=" << f16_op << " i=" << i;
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, E5M2ToFloat16All256)
{
   glsl_type_singleton_init_or_ref();
   const nir_op ops[] = {nir_op_f2f16, nir_op_f2f16_rtne, nir_op_f2f16_rtz};
   for (nir_op f16_op : ops) {
      for (unsigned i = 0; i < 256; ++i) {
         uint16_t got = eval_fp8_to_f16(nir_op_e5m22f, f16_op, i);
         uint16_t exp = _mesa_float_to_half(_mesa_e5m2_to_float(i));
         if (is_f16_nan(exp))
            EXPECT_TRUE(is_f16_nan(got)) << "op=" << f16_op << " i=" << i;
         else
            EXPECT_EQ(got, exp) << "op=" << f16_op << " i=" << i;
      }
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE4M3RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e4m3fn_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(fbits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x3a800000, 0x3a800001, 0xba800000, 0xba800001,
      0x3b3fffff, 0x3b400000, 0x3ba00000, 0x3ba00001,
      0x3c700000, 0xbc700000, 0x4017ffff, 0x40180000,
      0x40080000, 0x40080001, 0x43e00000, 0xc3e00000,
      0x43e80000, 0x43e80001, 0xc3e80000, 0xc3e80001,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e4m3fn, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e4m3fn(uif(bits));
      if (is_e4m3_nan(exp))
         EXPECT_TRUE(is_e4m3_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e4m3fn_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e4m3fn_sat(uif(bits));
      if (is_e4m3_nan(exp_sat))
         EXPECT_TRUE(is_e4m3_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, FloatToE5M2RoundTripAndBorders)
{
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < 256; ++i) {
      uint32_t fbits = fui(_mesa_e5m2_to_float(i));
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, fbits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(fbits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << "i=" << i;
      else
         EXPECT_EQ(got, exp) << "i=" << i;
   }

   const uint32_t borders[] = {
      0x00000000, 0x80000000,
      0x37000000, 0x37000001, 0xb7000000, 0xb7000001,
      0x37bfffff, 0x37c00000, 0x38200000, 0x38200001,
      0x38600000, 0xb8600000, 0x402fffff, 0x40300000,
      0x40100000, 0x40100001, 0x47600000, 0xc7600000,
      0x476fffff, 0x47700000, 0xc76fffff, 0xc7700000,
      0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
   };
   for (uint32_t bits : borders) {
      uint8_t got = eval_fp8_unop(nir_op_f2e5m2, bits, 32, 8);
      uint8_t exp = _mesa_float_to_e5m2(uif(bits));
      if (is_e5m2_nan(exp))
         EXPECT_TRUE(is_e5m2_nan(got)) << std::hex << bits;
      else
         EXPECT_EQ(got, exp) << std::hex << bits;

      uint8_t got_sat = eval_fp8_unop(nir_op_f2e5m2_sat, bits, 32, 8);
      uint8_t exp_sat = _mesa_float_to_e5m2_sat(uif(bits));
      if (is_e5m2_nan(exp_sat))
         EXPECT_TRUE(is_e5m2_nan(got_sat)) << "sat " << std::hex << bits;
      else
         EXPECT_EQ(got_sat, exp_sat) << "sat " << std::hex << bits;
   }
   glsl_type_singleton_decref();
}

TEST(AGXFloat8, CmatLoweringValidates)
{
   glsl_type_singleton_init_or_ref();
   const struct {
      unsigned size;
      enum glsl_base_type a, b, c;
   } cases[] = {
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT},
      {16, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
      {16, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2, GLSL_TYPE_FLOAT_E5M2},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT},
      {8, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN, GLSL_TYPE_FLOAT_E4M3FN},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cmat_fp8_test");
      b.shader->info.cs.has_cooperative_matrix = true;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *va = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.a, GLSL_CMAT_USE_A), "a");
      nir_variable *vb = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.b, GLSL_CMAT_USE_B), "b");
      nir_variable *vc = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "c");
      nir_variable *vd = nir_local_variable_create(b.impl, make_cmat(tc.size, tc.c, GLSL_CMAT_USE_ACCUMULATOR), "d");
      nir_deref_instr *da = nir_build_deref_var(&b, va);
      nir_deref_instr *db = nir_build_deref_var(&b, vb);
      nir_deref_instr *dc = nir_build_deref_var(&b, vc);
      nir_deref_instr *dd = nir_build_deref_var(&b, vd);

      nir_cmat_construct(&b, &da->def, nir_imm_intN_t(&b, 0x38, 8));
      nir_cmat_construct(&b, &db->def, nir_imm_intN_t(&b, 0x38, 8));
      nir_cmat_construct(&b, &dc->def,
                         tc.c == GLSL_TYPE_FLOAT ? nir_imm_float(&b, 0.0f)
                                                 : nir_imm_intN_t(&b, 0, 8));
      nir_cmat_muladd(&b, &dd->def, &da->def, &db->def, &dc->def);
      nir_cmat_convert(&b, &da->def, &dd->def, .saturate = true);

      ASSERT_TRUE(agx_nir_lower_cmat(b.shader, false, false, false));
      nir_validate_shader(b.shader, "after agx_nir_lower_cmat fp8");
      /* Match agx_compile_shader_nir_internal: scalarize vector ALU before
       * agx_nir_lower_float8 (leaving vecN wrappers around e4m3fn2f/e5m22f). */
      nir_lower_alu_to_scalar(b.shader, NULL, NULL);
      ASSERT_TRUE(agx_nir_lower_float8(b.shader));
      nir_validate_shader(b.shader, "after agx_nir_lower_float8 fp8 cmat");
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            EXPECT_NE(op, nir_op_f2f16);
            EXPECT_NE(op, nir_op_f2f16_rtne);
            EXPECT_NE(op, nir_op_f2f16_rtz);
            if (tc.c == GLSL_TYPE_FLOAT) {
               EXPECT_NE(op, nir_op_u2f32);
            }
         }
      }
      ralloc_free(b.shader);
   }
   glsl_type_singleton_decref();
}
