/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_nir.h"
}

namespace {

const uint32_t values[] = {
   0x00000000, 0x80000000, /* +0, -0 */
   0x00000001, 0x80000001, /* smallest denormals */
   0x00000002, 0x80000002, /* distinct denormals of the same signs */
   0x3f800000, 0xbf800000, /* +1, -1 */
   0x7f800000, 0xff800000, /* infinities */
   0x7fc00000,             /* NaN */
};

bool
is_nan(uint32_t x)
{
   return (x & 0x7f800000u) == 0x7f800000u && (x & 0x007fffffu);
}

float
as_float(uint32_t x)
{
   float f;
   memcpy(&f, &x, 4);
   return f;
}

/* IEEE 754-2019 minimumNumber/maximumNumber: -0 < +0, a NaN loses. */
uint32_t
reference(uint32_t x, uint32_t y, bool is_max, bool ftz)
{
   if (ftz) {
      x = (x & 0x7f800000u) ? x : (x & 0x80000000u);
      y = (y & 0x7f800000u) ? y : (y & 0x80000000u);
   }
   if (is_nan(x))
      return y;
   if (is_nan(y))
      return x;
   if (as_float(x) == as_float(y)) {
      bool neg = is_max ? (x & y & 0x80000000u) : ((x | y) & 0x80000000u);
      return neg ? (x | 0x80000000u) : (x & 0x7fffffffu);
   }
   return (as_float(x) < as_float(y)) != is_max ? x : y;
}

unsigned
count(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_alu &&
              nir_instr_as_alu(instr)->op == op;
      }
   }
   return n;
}

/* Lower fmin/fmax(x, y), or (y, x) if swap, with signed zeros preserved, then
 * fold it for x, y. */
uint32_t
lowered(uint32_t x, uint32_t y, bool is_max, bool ftz, bool constant_y,
        bool swap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "signed zero minmax");
   if (ftz) {
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   }
   nir_def *a = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *c = constant_y ? nir_imm_int(&b, y)
                           : agx_test_load_preamble(&b, 1, 32, 2);
   b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
   nir_def *s0 = swap ? c : a, *s1 = swap ? a : c;
   nir_def *out = is_max ? nir_fmax(&b, s0, s1) : nir_fmin(&b, s0, s1);
   agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);

   EXPECT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
   EXPECT_EQ(count(b.shader, nir_op_fmin) + count(b.shader, nir_op_fmax), 0u);
   if (!constant_y) {
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 1u);
   } else if ((y & 0x7fffffffu) == 0) {
      EXPECT_EQ(count(b.shader, nir_op_bcsel) +
                   count(b.shader, nir_op_fmin_agx) +
                   count(b.shader, nir_op_fmax_agx),
                1u);
   }
   nir_validate_shader(b.shader, "signed zero minmax");

   b.cursor = nir_before_impl(nir_shader_get_entrypoint(b.shader));
   nir_def_rewrite_uses(a, nir_imm_int(&b, x));
   if (!constant_y)
      nir_def_rewrite_uses(c, nir_imm_int(&b, y));
   nir_opt_constant_folding(b.shader);

   uint32_t result = ~0u;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_store_output) {
            nir_src *src = &nir_instr_as_intrinsic(instr)->src[0];
            EXPECT_TRUE(nir_src_is_const(*src));
            result = nir_src_as_uint(*src);
         }
      }
   }
   ralloc_free(b.shader);
   return result;
}

} // namespace

TEST(FminmaxSignedZero, MatchesIEEE)
{
   for (bool swap : {false, true}) {
   for (bool constant_y : {false, true}) {
   for (bool ftz : {false, true}) {
      for (bool is_max : {false, true}) {
         for (uint32_t x : values) {
            for (uint32_t y : values) {
               SCOPED_TRACE(testing::Message()
                            << std::hex << x << " " << y << " max " << is_max
                            << " ftz " << ftz << " const " << constant_y
                            << " swap " << swap);
               uint32_t expected = reference(x, y, is_max, ftz);
               uint32_t got = lowered(x, y, is_max, ftz, constant_y, swap);
               if (is_nan(expected))
                  EXPECT_TRUE(is_nan(got));
               else
                  EXPECT_EQ(got, expected);
            }
         }
      }
   }
   }
   }
}

/* A tie with a nonzero constant is between identical bits: no tie select. */
TEST(FminmaxSignedZero, NonzeroConstantIsBare)
{
   for (bool is_max : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "constant minmax");
      nir_def *a = nir_fadd_imm(&b, agx_test_load_preamble(&b, 1, 32, 0), 1.0);
      b.fp_math_ctrl = nir_fp_preserve_sz_inf_nan;
      nir_def *k = nir_imm_float(&b, is_max ? -1.0 : 1.0);
      nir_def *out = is_max ? nir_fmax(&b, a, k) : nir_fmin(&b, a, k);
      agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
      EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_bcsel), 0u);
      nir_validate_shader(b.shader, "constant minmax");
      ralloc_free(b.shader);
   }
}

/* Without signed-zero preservation the generic path is kept. */
TEST(FminmaxSignedZero, IgnoresNoSignedZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "nsz minmax");
   b.fp_math_ctrl = 0;
   nir_def *out = nir_fmin(&b, agx_test_load_preamble(&b, 1, 32, 0),
                           agx_test_load_preamble(&b, 1, 32, 2));
   agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                         FRAG_RESULT_DATA0);
   EXPECT_FALSE(agx_nir_lower_fminmax_signed_zero(b.shader, true));
   ralloc_free(b.shader);
}

static uint32_t
eval_fminmax_agx(uint32_t a, uint32_t b, bool is_max)
{
   if (is_nan(a))
      return b;
   if (is_nan(b))
      return a;
   float fa = as_float(a), fb = as_float(b);
   if (fa == fb)
      return b;
   return (is_max ? (fa > fb) : (fa < fb)) ? a : b;
}

TEST(FminmaxSignedZero, PushOutNegBitExactAndSquaring)
{
   /* Verify bit-exact equivalence of fmax_agx(-x, c) vs -fmin_agx(x, -c)
    * (and fmin_agx(-x, c) vs -fmax_agx(x, -c)) across all IEEE-754 special
    * values including ±0, denormals, ±inf, and NaN, in both operand orders. */
   for (bool is_max : {false, true}) {
      for (bool swap : {false, true}) {
         for (uint32_t x : values) {
            for (uint32_t c : values) {
               if (is_nan(c))
                  continue;
               uint32_t nx = x ^ 0x80000000u;
               uint32_t nc = c ^ 0x80000000u;
               uint32_t orig = swap ? eval_fminmax_agx(c, nx, is_max)
                                    : eval_fminmax_agx(nx, c, is_max);
               uint32_t flipped =
                  (swap ? eval_fminmax_agx(nc, x, !is_max)
                        : eval_fminmax_agx(x, nc, !is_max)) ^
                  0x80000000u;
               EXPECT_EQ(flipped, orig);
               /* When c == +0.0 and result is squared, keeping +0.0 directly
                * produces identical squared bits for every input. */
               if (c == 0x00000000u) {
                  uint32_t keep_z = swap ? eval_fminmax_agx(0, x, !is_max)
                                         : eval_fminmax_agx(x, 0, !is_max);
                  float sq_orig = as_float(orig) * as_float(orig);
                  float sq_new = as_float(keep_z) * as_float(keep_z);
                  uint32_t bo, bn;
                  memcpy(&bo, &sq_orig, 4);
                  memcpy(&bn, &sq_new, 4);
                  EXPECT_EQ(bn, bo);
               }
            }
         }
      }
   }

   /* Squaring fmax_agx(fneg(x), 0.0) cancels both negations and keeps +0.0. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg square");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmax_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 0.0f));
      nir_def *sq = nir_fmul(&b, m, m);
      agx_test_store_output(&b, sq, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 0u);
      nir_validate_shader(b.shader, "fminmax neg square");
      ralloc_free(b.shader);
   }

   /* Every free-.neg consumer on AGX3C rewrites fmin_agx/fmax_agx and flips
    * the constant's sign bit (+0.0 -> -0.0, 1.0 -> -1.0). */
   const nir_op ops[] = {nir_op_fmul,        nir_op_ffma,   nir_op_fadd,
                         nir_op_frcp,        nir_op_fexp2,  nir_op_ffloor,
                         nir_op_fround_even, nir_op_ftrunc};
   for (nir_op op : ops) {
      for (bool is_max : {false, true}) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg fold");
         nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
         nir_def *y = agx_test_load_preamble(&b, 1, 32, 2);
         nir_def *c = nir_imm_float(&b, 0.0f);
         nir_def *m = is_max ? nir_fmax_agx(&b, nir_fneg(&b, x), c)
                             : nir_fmin_agx(&b, nir_fneg(&b, x), c);
         nir_def *out = nullptr;
         switch (op) {
         case nir_op_fmul: out = nir_fmul(&b, m, y); break;
         case nir_op_ffma: out = nir_ffma(&b, m, y, y); break;
         case nir_op_fadd: out = nir_fadd(&b, m, y); break;
         case nir_op_frcp: out = nir_frcp(&b, m); break;
         case nir_op_fexp2: out = nir_fexp2(&b, m); break;
         case nir_op_ffloor: out = nir_ffloor(&b, m); break;
         case nir_op_fround_even: out = nir_fround_even(&b, m); break;
         case nir_op_ftrunc: out = nir_ftrunc(&b, m); break;
         default: UNREACHABLE("unexpected");
         }
         agx_test_store_output(&b, out, nir_imm_int(&b, 0), nir_type_float32,
                               FRAG_RESULT_DATA0);
         ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
         nir_opt_dce(b.shader);
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmin_agx : nir_op_fmax_agx),
                   1u);
         EXPECT_EQ(count(b.shader, is_max ? nir_op_fmax_agx : nir_op_fmin_agx),
                   0u);
         /* Check constant sign bit: fexp2 keeps +0.0; all others get -0.0. */
         uint32_t got_const = 0xdeadbeefu;
         nir_foreach_block(block, b.impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *a = nir_instr_as_alu(instr);
               if (a->op == nir_op_fmin_agx || a->op == nir_op_fmax_agx) {
                  nir_scalar sc =
                     nir_scalar_chase_alu_src(nir_get_scalar(&a->def, 0), 1);
                  ASSERT_TRUE(nir_scalar_is_const(sc));
                  got_const = nir_scalar_as_uint(sc);
               }
            }
         }
         EXPECT_EQ(got_const, op == nir_op_fexp2 ? 0x00000000u : 0x80000000u);
         nir_validate_shader(b.shader, "fminmax neg fold");
         ralloc_free(b.shader);
      }
   }

   /* Non-foldable consumer (e.g. direct store_output) must not rewrite. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg nofold");
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmax_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 1.0f));
      agx_test_store_output(&b, m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      ralloc_free(b.shader);
   }

   /* In FP32 flush-to-zero mode, canceling fneg on -fmin_agx(-x, 1.0) would
    * return unflushed 0x00000001 instead of 0x00000000 for subnormal x. */
   {
      auto ftz = [](uint32_t bits) -> uint32_t {
         return ((bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0)
                   ? (bits & 0x80000000u)
                   : bits;
      };
      const uint32_t sub = 0x00000001u;
      const uint32_t one = 0x3f800000u;
      const uint32_t neg_one = 0xbf800000u;
      const uint32_t orig_bits =
         ftz(eval_fminmax_agx(ftz(sub) ^ 0x80000000u, one, false)) ^
         0x80000000u;
      const uint32_t bad_bits = eval_fminmax_agx(sub, neg_one, true);
      EXPECT_EQ(orig_bits, 0x00000000u);
      EXPECT_EQ(bad_bits, 0x00000001u);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg ftz");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
      nir_def *x = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *m = nir_fmin_agx(&b, nir_fneg(&b, x), nir_imm_float(&b, 1.0f));
      nir_def *neg_m = nir_fneg(&b, m);
      nir_def *sq = nir_fmul(&b, m, m);
      agx_test_store_output(&b, neg_m, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA0);
      agx_test_store_output(&b, sq, nir_imm_int(&b, 0), nir_type_float32,
                            FRAG_RESULT_DATA1);
      EXPECT_FALSE(agx_nir_opt_fminmax_neg(b.shader));
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 1u);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 2u);
      ralloc_free(b.shader);
   }

   /* Two back-to-back fneg(fmin_agx(fneg(x), c)) candidates in the same block
    * must both rewrite in a single pass (leaving the dead fneg linked until
    * DCE so nir_shader_alu_pass does not stop early). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fminmax neg consecutive");
      nir_def *x0 = agx_test_load_preamble(&b, 1, 32, 0);
      nir_def *x1 = agx_test_load_preamble(&b, 1, 32, 2);
      nir_def *m0 = nir_fmin_agx(&b, nir_fneg(&b, x0), nir_imm_float(&b, 1.0f));
      nir_def *n0 = nir_fneg(&b, m0);
      nir_def *m1 = nir_fmin_agx(&b, nir_fneg(&b, x1), nir_imm_float(&b, 2.0f));
      nir_def *n1 = nir_fneg(&b, m1);
      agx_test_store_output(&b, nir_fadd(&b, n0, n1), nir_imm_int(&b, 0),
                            nir_type_float32, FRAG_RESULT_DATA0);
      ASSERT_TRUE(agx_nir_opt_fminmax_neg(b.shader));
      nir_opt_dce(b.shader);
      EXPECT_EQ(count(b.shader, nir_op_fmax_agx), 2u);
      EXPECT_EQ(count(b.shader, nir_op_fmin_agx), 0u);
      EXPECT_EQ(count(b.shader, nir_op_fneg), 0u);
      nir_validate_shader(b.shader, "fminmax neg consecutive");
      ralloc_free(b.shader);
   }
}
