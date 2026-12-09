/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

namespace {

static uint32_t
f2u(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static float
u2f(uint32_t u)
{
   float f;
   memcpy(&f, &u, sizeof(f));
   return f;
}

static uint32_t
ftz32_bits(uint32_t u)
{
   if ((u & 0x7f800000u) == 0)
      return u & 0x80000000u;
   return u;
}

static float
ftz32_val(float f, bool ftz)
{
   return ftz ? u2f(ftz32_bits(f2u(f))) : f;
}

static bool
is_nan_u32(uint32_t u)
{
   return ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0);
}

/* Evaluate a single-block lowered NIR shader whose inputs come from
 * load_global at byte offsets 0, 4, 8 and whose output is written via
 * store_global. Models AGX hardware FTZ32 on every fp32 ALU input and output
 * when ftz32 is true, while keeping bitwise/integer ops bit-exact. */
static uint32_t
eval_lowered_shader(const nir_shader *s, const uint32_t *inputs, bool ftz32)
{
   std::unordered_map<unsigned, uint64_t> vals;
   uint32_t result = 0;
   bool stored = false;

   auto get_src = [&](const nir_src &src, unsigned comp = 0) -> uint64_t {
      unsigned idx = src.ssa->index;
      auto it = vals.find(idx);
      EXPECT_NE(it, vals.end()) << "missing SSA %" << idx;
      return it != vals.end() ? it->second : 0;
   };

   auto get_alu_u32 = [&](const nir_alu_src &src) -> uint32_t {
      return (uint32_t)get_src(src.src, src.swizzle[0]);
   };

   auto get_alu_f32 = [&](const nir_alu_src &src) -> float {
      return ftz32_val(u2f(get_alu_u32(src)), ftz32);
   };

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            switch (instr->type) {
            case nir_instr_type_load_const: {
               nir_load_const_instr *lc = nir_instr_as_load_const(instr);
               if (lc->def.bit_size == 1)
                  vals[lc->def.index] = lc->value[0].b ? 1 : 0;
               else if (lc->def.bit_size == 32)
                  vals[lc->def.index] = lc->value[0].u32;
               else if (lc->def.bit_size == 64)
                  vals[lc->def.index] = lc->value[0].u64;
               break;
            }
            case nir_instr_type_intrinsic: {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_preamble) {
                  vals[intr->def.index] = 0;
               } else if (intr->intrinsic == nir_intrinsic_load_global) {
                  uint64_t addr = get_src(intr->src[0]);
                  vals[intr->def.index] = inputs[addr / 4];
               } else if (intr->intrinsic == nir_intrinsic_store_global) {
                  result = (uint32_t)get_src(intr->src[0]);
                  stored = true;
               }
               break;
            }
            case nir_instr_type_alu: {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               uint64_t out = 0;
               switch (alu->op) {
               case nir_op_mov:
                  out = get_src(alu->src[0].src);
                  break;
               case nir_op_fadd: {
                  volatile float a = get_alu_f32(alu->src[0]);
                  volatile float b = get_alu_f32(alu->src[1]);
                  volatile float r = a + b;
                  out = f2u(ftz32_val(r, ftz32));
                  break;
               }
               case nir_op_fmul: {
                  volatile float a = get_alu_f32(alu->src[0]);
                  volatile float b = get_alu_f32(alu->src[1]);
                  volatile float r = a * b;
                  out = f2u(ftz32_val(r, ftz32));
                  break;
               }
               case nir_op_ffma:
               case nir_op_ffma_weak: {
                  float a = get_alu_f32(alu->src[0]);
                  float b = get_alu_f32(alu->src[1]);
                  float c = get_alu_f32(alu->src[2]);
                  out = f2u(ftz32_val(fmaf(a, b, c), ftz32));
                  /* The hardware FMA detects tininess before rounding, so
                   * it also flushes a result that RTNE rounds up to
                   * FLT_MIN. */
                  if (ftz32 && (out & 0x7fffffffu) == 0x00800000u) {
                     int saved = std::fegetround();
                     std::fesetround(FE_TOWARDZERO);
                     asm volatile("" ::: "memory");
                     volatile float va = a, vb = b, vc = c;
                     volatile float t = fmaf(va, vb, vc);
                     uint32_t tu = f2u(t);
                     asm volatile("" ::: "memory");
                     std::fesetround(saved);
                     if ((tu & 0x7f800000u) == 0)
                        out &= 0x80000000u;
                  }
                  break;
               }
               case nir_op_fneg:
                  out = get_alu_u32(alu->src[0]) ^ 0x80000000u;
                  break;
               case nir_op_fabs:
                  out = get_alu_u32(alu->src[0]) & 0x7fffffffu;
                  break;
               case nir_op_fmax: {
                  float a = get_alu_f32(alu->src[0]);
                  float b = get_alu_f32(alu->src[1]);
                  float r = std::isnan(a) ? b : (std::isnan(b) ? a : (a > b ? a : b));
                  out = f2u(ftz32_val(r, ftz32));
                  break;
               }
               case nir_op_feq:
                  out = (get_alu_f32(alu->src[0]) == get_alu_f32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_fneu:
                  out = (get_alu_f32(alu->src[0]) != get_alu_f32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_flt:
                  out = (get_alu_f32(alu->src[0]) < get_alu_f32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_fge:
                  out = (get_alu_f32(alu->src[0]) >= get_alu_f32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_iadd:
                  if (alu->def.bit_size == 64)
                     out = get_src(alu->src[0].src) + get_src(alu->src[1].src);
                  else
                     out = (uint32_t)(get_alu_u32(alu->src[0]) + get_alu_u32(alu->src[1]));
                  break;
               case nir_op_iabs: {
                  int32_t v = (int32_t)get_alu_u32(alu->src[0]);
                  out = (v < 0) ? (uint32_t)(0u - (uint32_t)v) : (uint32_t)v;
                  break;
               }
               case nir_op_iand:
                  out = (alu->def.bit_size == 1)
                           ? ((get_src(alu->src[0].src) & get_src(alu->src[1].src)) & 1)
                           : (get_alu_u32(alu->src[0]) & get_alu_u32(alu->src[1]));
                  break;
               case nir_op_ior:
                  out = (alu->def.bit_size == 1)
                           ? ((get_src(alu->src[0].src) | get_src(alu->src[1].src)) & 1)
                           : (get_alu_u32(alu->src[0]) | get_alu_u32(alu->src[1]));
                  break;
               case nir_op_ixor:
                  out = (alu->def.bit_size == 1)
                           ? ((get_src(alu->src[0].src) ^ get_src(alu->src[1].src)) & 1)
                           : (get_alu_u32(alu->src[0]) ^ get_alu_u32(alu->src[1]));
                  break;
               case nir_op_inot:
                  out = (alu->def.bit_size == 1) ? (get_src(alu->src[0].src) ^ 1)
                                                 : ~get_alu_u32(alu->src[0]);
                  break;
               case nir_op_ieq:
                  out = (get_alu_u32(alu->src[0]) == get_alu_u32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_ine:
                  out = (get_alu_u32(alu->src[0]) != get_alu_u32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_ult:
                  out = (get_alu_u32(alu->src[0]) < get_alu_u32(alu->src[1])) ? 1 : 0;
                  break;
               case nir_op_bcsel:
                  out = (get_src(alu->src[0].src) & 1) ? get_src(alu->src[1].src)
                                                       : get_src(alu->src[2].src);
                  break;
               case nir_op_u2f32: {
                  volatile uint32_t u = get_alu_u32(alu->src[0]);
                  volatile float r = (float)u;
                  out = f2u(r);
                  break;
               }
               case nir_op_i2f32: {
                  volatile int32_t i = (int32_t)get_alu_u32(alu->src[0]);
                  volatile float r = (float)i;
                  out = f2u(r);
                  break;
               }
               case nir_op_f2u32: {
                  float f = get_alu_f32(alu->src[0]);
                  if (std::isnan(f) || f <= 0.0f)
                     out = 0;
                  else if (f >= 4294967296.0f)
                     out = 0xffffffffu;
                  else
                     out = (uint32_t)f;
                  break;
               }
               default:
                  ADD_FAILURE() << "unhandled NIR ALU op " << nir_op_infos[alu->op].name;
                  break;
               }
               vals[alu->def.index] = out;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   EXPECT_TRUE(stored);
   return result;
}

static nir_shader *
build_lowered_op(nir_op op, unsigned exec_mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_eval");
   b.shader->info.float_controls_execution_mode = exec_mode;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *a = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *r = NULL;
   if (op == nir_op_u2f32) {
      r = nir_u2f32(&b, a);
   } else if (op == nir_op_i2f32) {
      r = nir_i2f32(&b, a);
   } else {
      nir_def *c = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 4), .align_mul = 4);
      if (op == nir_op_fadd) {
         r = nir_fadd(&b, a, c);
      } else if (op == nir_op_fsub) {
         r = nir_fsub(&b, a, c);
      } else if (op == nir_op_fmul) {
         r = nir_fmul(&b, a, c);
      } else {
         nir_def *d =
            nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 8), .align_mul = 4);
         r = nir_ffma(&b, a, c, d);
      }
   }
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 12), .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_eval");
   return b.shader;
}

static uint32_t
ref_op_rtz(nir_op op, uint32_t a, uint32_t b_bits, uint32_t c, bool ftz32)
{
   if (ftz32 && op != nir_op_u2f32 && op != nir_op_i2f32) {
      a = ftz32_bits(a);
      b_bits = ftz32_bits(b_bits);
      c = ftz32_bits(c);
   }

   int saved = std::fegetround();
   std::fesetround(FE_TOWARDZERO);
   asm volatile("" ::: "memory");

   uint32_t out = 0;
   if (op == nir_op_fadd) {
      volatile float va = u2f(a), vb = u2f(b_bits);
      volatile float r = va + vb;
      out = f2u(r);
   } else if (op == nir_op_fsub) {
      volatile float va = u2f(a), vb = u2f(b_bits);
      volatile float r = va - vb;
      out = f2u(r);
   } else if (op == nir_op_fmul) {
      volatile float va = u2f(a), vb = u2f(b_bits);
      volatile float r = va * vb;
      out = f2u(r);
   } else if (op == nir_op_ffma) {
      volatile float va = u2f(a), vb = u2f(b_bits), vc = u2f(c);
      volatile float r = fmaf(va, vb, vc);
      out = f2u(r);
   } else if (op == nir_op_u2f32) {
      volatile uint32_t vu = a;
      volatile float r = (float)vu;
      out = f2u(r);
   } else if (op == nir_op_i2f32) {
      volatile int32_t vi = (int32_t)a;
      volatile float r = (float)vi;
      out = f2u(r);
   }

   asm volatile("" ::: "memory");
   std::fesetround(saved);

   if (ftz32)
      out = ftz32_bits(out);
   return out;
}

static void
check_bits_equal(uint32_t got, uint32_t exp, const char *label, uint32_t a,
                 uint32_t b, uint32_t c, bool ftz32)
{
   if (is_nan_u32(exp)) {
      EXPECT_TRUE(is_nan_u32(got))
         << label << " ftz32=" << ftz32 << " a=0x" << std::hex << a << " b=0x"
         << b << " c=0x" << c << " got=0x" << got << " exp=NaN";
      return;
   }
   /* Under RTZ, exact cancellation of equal-magnitude opposite-sign operands
    * returns +0.0 (same as RTNE). Compare exact bit patterns including sign. */
   EXPECT_EQ(got, exp) << label << " ftz32=" << ftz32 << " a=0x" << std::hex
                       << a << " b=0x" << b << " c=0x" << c << " got=0x" << got
                       << " exp=0x" << exp;
}

struct Rng {
   uint64_t s = 0x9e3779b97f4a7c15ull;
   uint32_t next32()
   {
      uint64_t z = (s += 0x9e3779b97f4a7c15ull);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      return (uint32_t)(z ^ (z >> 31));
   }
   uint32_t make_f32(int exp_unbiased, uint32_t mant, bool neg)
   {
      uint32_t sign = neg ? 0x80000000u : 0u;
      if (exp_unbiased <= -127)
         return sign | (mant & 0x007fffffu);
      if (exp_unbiased >= 128)
         return sign | 0x7f800000u;
      return sign | ((uint32_t)(exp_unbiased + 127) << 23) | (mant & 0x007fffffu);
   }
   uint32_t rand_mant()
   {
      uint32_t r = next32();
      switch (r & 7u) {
      case 0: return 0u;
      case 1: return 1u;
      case 2: return 0x007fffffu;
      case 3: return 0x00400000u;
      case 4: return 0x00400001u;
      default: return (r >> 8) & 0x007fffffu;
      }
   }
};

TEST(Fp32Rtz, NoOpWithoutExecutionMode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_no_rtz");
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *y = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 4), .align_mul = 4);
   nir_store_global(&b, nir_fadd(&b, x, y), nir_iadd_imm(&b, p, 8), .align_mul = 4);

   EXPECT_FALSE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_no_rtz");
   ralloc_free(b.shader);
}

TEST(Fp32Rtz, DifferentialAddMulFmaAndIntWithFtz32Emulation)
{
   ASSERT_EQ(std::fegetround(), FE_TONEAREST);

   for (bool ftz32 : {false, true}) {
      unsigned mode = FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 |
                      (ftz32 ? FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32
                             : FLOAT_CONTROLS_DENORM_PRESERVE_FP32);

      nir_shader *s_add = build_lowered_op(nir_op_fadd, mode);
      nir_shader *s_sub = build_lowered_op(nir_op_fsub, mode);
      nir_shader *s_mul = build_lowered_op(nir_op_fmul, mode);
      nir_shader *s_fma = build_lowered_op(nir_op_ffma, mode);
      nir_shader *s_u2f = build_lowered_op(nir_op_u2f32, mode);
      nir_shader *s_i2f = build_lowered_op(nir_op_i2f32, mode);

      auto test_add = [&](uint32_t a, uint32_t b) {
         uint32_t in[3] = {a, b, 0};
         check_bits_equal(eval_lowered_shader(s_add, in, ftz32),
                          ref_op_rtz(nir_op_fadd, a, b, 0, ftz32), "fadd", a, b,
                          0, ftz32);
         check_bits_equal(eval_lowered_shader(s_sub, in, ftz32),
                          ref_op_rtz(nir_op_fsub, a, b, 0, ftz32), "fsub", a, b,
                          0, ftz32);
      };
      auto test_mul = [&](uint32_t a, uint32_t b) {
         uint32_t in[3] = {a, b, 0};
         check_bits_equal(eval_lowered_shader(s_mul, in, ftz32),
                          ref_op_rtz(nir_op_fmul, a, b, 0, ftz32), "fmul", a, b,
                          0, ftz32);
      };
      auto test_fma = [&](uint32_t a, uint32_t b, uint32_t c) {
         uint32_t in[3] = {a, b, c};
         check_bits_equal(eval_lowered_shader(s_fma, in, ftz32),
                          ref_op_rtz(nir_op_ffma, a, b, c, ftz32), "ffma", a, b,
                          c, ftz32);
      };

      /* Seeded adversarial fadd cases:
       * - Tiny normal residual: y = 1.5*2^-100 (0x0dc00000),
       *   x = 2^-123 - 2^-147 (exact residual -2^-147 flushes to 0 without
       *   TwoSum scaling, leaving RTNE 0x0dc00001 instead of RTZ 0x0dc00000).
       * - Overflow, inf, NaN, signed zero, FLT_MIN step-down, tiny normals. */
      uint32_t tiny_y = f2u(1.5f * 0x1p-100f);
      uint32_t tiny_x = f2u(0x1p-123f - 0x1p-147f);
      EXPECT_EQ(tiny_y, 0x0dc00000u);
      {
         uint32_t in[3] = {tiny_x, tiny_y, 0};
         EXPECT_EQ(eval_lowered_shader(s_add, in, ftz32), 0x0dc00000u);
         EXPECT_EQ(ref_op_rtz(nir_op_fadd, tiny_x, tiny_y, 0, ftz32), 0x0dc00000u);
      }
      test_add(tiny_x, tiny_y);
      test_add(tiny_y, tiny_x);
      test_add(tiny_x ^ 0x80000000u, tiny_y ^ 0x80000000u);
      test_add(tiny_x ^ 0x80000000u, tiny_y);
      test_add(0x3f800000u, 0xb0800000u);
      test_add(0x3f800000u, 0x30800000u);
      test_add(0x7f7fffffu, 0x7f7fffffu);
      test_add(0xff7fffffu, 0xff7fffffu);
      test_add(0x7f800000u, 0x3f800000u);
      test_add(0x3f800000u, 0xbf800000u);
      test_add(0x80000000u, 0x80000000u);
      test_add(0x00800000u, 0x80000001u); /* FLT_MIN - tiny subnormal */
      test_add(0x00800000u, 0x80800000u);
      /* mesa#2229: ties against FLT_MAX in [2^127, 2^128). */
      test_add(0x7ed408b7u, 0xff7fffffu);
      test_add(0xfed408b7u, 0x7f7fffffu);
      test_add(0xff7fffffu, 0x7ed408b7u);
      test_add(0x7ed408b5u, 0xff7ffffeu);

      /* Explicit |p| = 2^-83 in [2^-90, 2^-78]: (1 + 2^-23)*2^-42 * (2 - 2^-22)*2^-42
       * = 2^-83 - 2^-129 -> residual -2^-129 flushes under FTZ32 unless scaled!
       * RTNE is 0x16000000 (2^-83); RTZ must step back to 0x15ffffff. */
      {
         uint32_t in[3] = {0x2a800001u, 0x2afffffeu, 0};
         EXPECT_EQ(eval_lowered_shader(s_mul, in, ftz32), 0x15ffffffu);
         EXPECT_EQ(ref_op_rtz(nir_op_fmul, in[0], in[1], 0, ftz32), 0x15ffffffu);
      }
      /* Seeded adversarial fmul cases spanning |p| in [2^-149, 2^-70],
       * especially [2^-90, 2^-78] where unscaled err flushes under FTZ32. */
      for (int e = -95; e <= -70; e++) {
         int ea = e / 2;
         int eb = e - ea;
         uint32_t a1 = ((uint32_t)(ea + 127) << 23) | 0x00000001u;
         uint32_t b1 = ((uint32_t)(eb + 127) << 23) | 0x007ffffeu;
         uint32_t b2 = ((uint32_t)(eb + 127) << 23) | 0x007fffffu;
         test_mul(a1, b1);
         test_mul(a1, b2);
         test_mul(a1 ^ 0x80000000u, b1);
         test_mul(a1 ^ 0x80000000u, b2 ^ 0x80000000u);
      }
      test_mul(0x3f800001u, 0x3f800001u);
      test_mul(0x3f800001u, 0x3f7ffffeu);
      test_mul(0x7f7fffffu, 0x40000000u);
      test_mul(0xff7fffffu, 0x40000000u);
      /* Subnormal product rounding up under DenormPreserve / flushing under FTZ32. */
      test_mul(f2u(0x1p-70f * (1.0f + 0x1p-9f)), f2u(0x1p-70f * (1.0f + 0x1p-10f)));
      test_mul(0x00800000u, 0x3f7fffffu); /* FLT_MIN * (1 - 2^-24) */

      /* Seeded adversarial ffma cases:
       * - Tiny product against normal c (both scale_up and unscaled)
       * - Tiny residual TwoSum (same as fadd example via a=1, b=tiny_x, c=tiny_y)
       * - Huge canceling product (|a*b| >= 2^128 while r finite)
       * - Near-exact cancellation of a*b + c where t1 and e_p cancel. */
      test_fma(0x3f800000u, tiny_x, tiny_y);
      test_fma(0x3f800000u, tiny_y, tiny_x);
      test_fma(0x35800000u, 0xb5800000u, 0x3f800000u);
      test_fma(f2u(0x1p-126f), f2u(-0x1p-126f), f2u(0x1p-100f));
      test_fma(f2u(0x1p-126f), f2u(-0x1p-126f), f2u(0x1p-126f));
      test_fma(f2u(0x1p-120f), f2u(-0x1p-120f), 0x3f800000u);
      test_fma(0x7f7fffffu, 0x40000000u, 0xff7fffffu);
      test_fma(0x7f7fffffu, 0x40000000u, 0xff000000u);
      test_fma(0x7f7fffffu, 0x40000000u, 0x00800000u);
      /* Cancellation with small e_p and small c near 2^-120. */
      test_fma(f2u(0x1p-37f * (1.0f + 0x1p-23f)), f2u(0x1p-37f * (1.0f + 0x1p-23f)),
               f2u(-0x1p-120f - 0x1p-143f));
      test_fma(f2u(0x1p-75f), f2u(0x1p-75f), 0x00000001u);
      test_fma(f2u(0x1p-75f), f2u(-0x1p-75f), 0x00000001u);

      /* Randomized differential stress across all exponent regimes. */
      Rng rng;
      for (int i = 0; i < 4000; i++) {
         int ea, eb, ec;
         switch (i % 5) {
         case 0: /* Near-equal exponents (cancellation + TwoSum) */
            ea = (int)(rng.next32() % 253) - 126;
            eb = ea + (int)(rng.next32() % 5) - 2;
            break;
         case 1: /* 20..30 bit exponent gap (tiny residuals!) */
            ea = (int)(rng.next32() % 253) - 126;
            eb = ea - 20 - (int)(rng.next32() % 11);
            break;
         case 2: /* Low exponents near FLT_MIN [-126, -70] */
            ea = -126 + (int)(rng.next32() % 57);
            eb = -126 + (int)(rng.next32() % 57);
            break;
         case 3: /* High exponents near FLT_MAX [90, 127] */
            ea = 90 + (int)(rng.next32() % 38);
            eb = 90 + (int)(rng.next32() % 38);
            break;
         default: /* Wide mixed exponents including subnormals */
            ea = (int)(rng.next32() % 260) - 130;
            eb = (int)(rng.next32() % 260) - 130;
            break;
         }
         uint32_t a = rng.make_f32(ea, rng.rand_mant(), rng.next32() & 1);
         uint32_t b = rng.make_f32(eb, rng.rand_mant(), rng.next32() & 1);
         test_add(a, b);
         test_mul(a, b);

         /* Targeted ffma: half cancel a*b closely (testing t1/e_p cancellation
          * and huge-product cancellation), half use independent/tiny c. */
         uint32_t c;
         if ((i & 1) == 0) {
            int ep = ea + eb;
            int dc = (int)(rng.next32() % 5) - 2;
            if (ep > 127) {
               /* Huge canceling product: c opposite sign near FLT_MAX. */
               c = rng.make_f32(127, rng.rand_mant(), !(((a ^ b) >> 31) & 1));
            } else if ((rng.next32() & 3) == 0) {
               /* Exact-ish cancellation c ~= -(a*b) +- few ulps. */
               float p_approx = u2f(a) * u2f(b);
               uint32_t pu = f2u(-p_approx);
               if ((pu & 0x7f800000u) != 0x7f800000u) {
                  int delta = (int)(rng.next32() % 7) - 3;
                  c = (uint32_t)((int32_t)pu + delta);
               } else {
                  c = rng.make_f32(127, rng.rand_mant(), rng.next32() & 1);
               }
            } else {
               ec = ep + dc;
               c = rng.make_f32(ec, rng.rand_mant(), rng.next32() & 1);
            }
         } else {
            ec = (int)(rng.next32() % 260) - 130;
            c = rng.make_f32(ec, rng.rand_mant(), rng.next32() & 1);
         }
         test_fma(a, b, c);
      }

      /* Int32 -> fp32 edge cases + randomized stress. */
      const uint32_t u_edges[] = {
         0u, 1u, 0x00ffffffu, 0x01000000u, 16777217u, 16777218u, 16777219u,
         0x7fffffffu, 0x80000000u, 0xffffff7fu, 0xffffff80u, 0xffffffffu,
      };
      for (uint32_t u : u_edges) {
         uint32_t in[3] = {u, 0, 0};
         check_bits_equal(eval_lowered_shader(s_u2f, in, ftz32),
                          ref_op_rtz(nir_op_u2f32, u, 0, 0, ftz32), "u2f32", u,
                          0, 0, ftz32);
         check_bits_equal(eval_lowered_shader(s_i2f, in, ftz32),
                          ref_op_rtz(nir_op_i2f32, u, 0, 0, ftz32), "i2f32", u,
                          0, 0, ftz32);
      }
      for (int i = 0; i < 500; i++) {
         uint32_t u = rng.next32();
         uint32_t in[3] = {u, 0, 0};
         check_bits_equal(eval_lowered_shader(s_u2f, in, ftz32),
                          ref_op_rtz(nir_op_u2f32, u, 0, 0, ftz32), "u2f32", u,
                          0, 0, ftz32);
         check_bits_equal(eval_lowered_shader(s_i2f, in, ftz32),
                          ref_op_rtz(nir_op_i2f32, u, 0, 0, ftz32), "i2f32", u,
                          0, 0, ftz32);
      }

      ralloc_free(s_add);
      ralloc_free(s_sub);
      ralloc_free(s_mul);
      ralloc_free(s_fma);
      ralloc_free(s_u2f);
      ralloc_free(s_i2f);
   }
}

TEST(Fp32Rtz, LowersFp32SubgroupFaddAndFmul)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_sg");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *x = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *r = nir_reduce(&b, x, .reduction_op = nir_op_fadd);
   nir_store_global(&b, r, nir_iadd_imm(&b, p, 4), .align_mul = 4);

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
   nir_validate_shader(b.shader, "fp32_rtz_sg");
   ralloc_free(b.shader);
}

TEST(Fp32Rtz, CombinedRtz16AndRtz32LeavesFp16Untouched)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_plus_fp16");
   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16 |
      FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *p = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *a32 = nir_load_global(&b, 1, 32, p, .align_mul = 4);
   nir_def *b32 = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, p, 4), .align_mul = 4);
   nir_def *a16 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 8), .align_mul = 2);
   nir_def *b16 = nir_load_global(&b, 1, 16, nir_iadd_imm(&b, p, 10), .align_mul = 2);

   nir_def *sum32 = nir_fadd(&b, a32, b32);
   nir_def *sum16 = nir_fadd(&b, a16, b16);
   nir_store_global(&b, sum32, nir_iadd_imm(&b, p, 12), .align_mul = 4);
   nir_store_global(&b, sum16, nir_iadd_imm(&b, p, 16), .align_mul = 2);

   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));
   nir_validate_shader(b.shader, "fp32_rtz_plus_fp16");

   /* Verify the 16-bit fadd is preserved intact (so a subsequent fp16 RTZ pass
    * can lower it with RTNE fp32 TwoSum) while the 32-bit fadd was lowered. */
   unsigned fadd16_count = 0;
   bool has_step_back = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fadd && alu->def.bit_size == 16)
               fadd16_count++;
            if (alu->op == nir_op_iadd && alu->def.bit_size == 32 &&
                nir_src_is_const(alu->src[1].src) &&
                nir_src_as_int(alu->src[1].src) == -1)
               has_step_back = true;
         }
      }
   }
   EXPECT_EQ(fadd16_count, 1u);
   EXPECT_TRUE(has_step_back);

   agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G16G;
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.no_preamble = true;
   key.reserved_preamble = 32;
   agx_preprocess_nir_native(b.shader, AGX_CHIP_G16G);
   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.main_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(Fp32Rtz, CompilesEndToEndAcrossEncodings)
{
   for (enum agx_chip chip : {AGX_CHIP_G13G, AGX_CHIP_G16G, AGX_CHIP_G17C}) {
      SCOPED_TRACE(chip);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fp32_rtz_e2e");
      b.shader->info.float_controls_execution_mode =
         FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *lane = nir_u2u64(&b, nir_load_local_invocation_index(&b));
      nir_def *addr = nir_iadd(&b, base, nir_ishl_imm(&b, lane, 5));

      nir_def *a = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      nir_def *c = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4), .align_mul = 4);
      nir_def *d = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 8), .align_mul = 4);
      nir_def *i = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 12), .align_mul = 4);
      nir_def *u = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

      nir_def *sum = nir_fadd(&b, a, c);
      nir_def *prod = nir_fmul(&b, sum, d);
      nir_def *fma = nir_ffma(&b, prod, a, nir_i2f32(&b, i));
      nir_def *out = nir_fadd(&b, fma, nir_u2f32(&b, u));
      nir_store_global(&b, out, nir_iadd_imm(&b, addr, 20), .align_mul = 4);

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

/* Positive special values of VK-GL-CTS vktSpvAsmFmaTests.cpp (fp32), which
 * the opfma "directed" and "float_controls" cases combine with their
 * negations into every (a, b, c). */
static const float cts_fma_special[] = {
   std::numeric_limits<float>::quiet_NaN(),
   std::numeric_limits<float>::infinity(),
   std::numeric_limits<float>::max(),
   0x1.000002p64f, 0x1.0p64f, 0x1.fffffep63f, 0x1.000002p63f, 0x1.0p63f,
   0x1.fffffep62f, 0x1.800002p1f, 3.0f, 0x1.7ffffep1f, 2.5f, 2.0f, 1.75f,
   0x1.800002p0f, 1.5f, 0x1.7ffffep0f, 1.25f, 0x1.003p0f, 0x1.001p0f,
   0x1.000004p0f, 0x1.000002p0f, 1.0f, 0x1.fffffep-1f, 0x1.000002p-126f,
   std::numeric_limits<float>::min(),
   0x0.fffffep-126f, 0x0.000ffep-126f, 0x0.0000fep-126f, 0x0.00000ep-126f,
   0x0.00000cp-126f, 0x0.00000ap-126f, 0x0.000008p-126f, 0x0.000006p-126f,
   0x0.000004p-126f, 0x0.000002p-126f, 0.0f};

static bool
is_denorm_u32(uint32_t u)
{
   return (u & 0x7f800000u) == 0 && (u & 0x007fffffu) != 0;
}

static bool
is_inf_nan_u32(uint32_t u)
{
   return (u & 0x7f800000u) == 0x7f800000u;
}

static uint32_t
fma_rounded(uint32_t a, uint32_t b, uint32_t c, int round)
{
   int saved = std::fegetround();
   std::fesetround(round);
   asm volatile("" ::: "memory");
   volatile float va = u2f(a), vb = u2f(b), vc = u2f(c);
   volatile float r = fmaf(va, vb, vc);
   uint32_t out = f2u(r);
   asm volatile("" ::: "memory");
   std::fesetround(saved);
   return out;
}

enum cts_denorm_mode { CTS_DENORM_PRESERVE, CTS_DENORM_FLUSH, CTS_DENORM_NONE };

enum cts_verdict { CTS_PASS, CTS_FAIL, CTS_SKIP };

/* The acceptance rule of vktSpvAsmFmaTests.cpp (getRefValues() and
 * verifyResult()) for RoundingModeRTZ: unless DenormPreserve, any denormal
 * input may be flushed to either signed zero, and a result that may have
 * underflowed may be flushed to either signed zero. Without
 * SignedZeroInfNanPreserve, a zero result may take either sign, and cases
 * with an infinite or NaN input or result are not checked. */
static cts_verdict
cts_fma_rtz_verdict(uint32_t a, uint32_t b, uint32_t c, uint32_t got,
                    cts_denorm_mode d, bool sz_inf_nan)
{
   std::vector<uint32_t> in[3] = {{a}, {b}, {c}};
   for (auto &v : in) {
      if (is_denorm_u32(v[0]) && d != CTS_DENORM_PRESERVE) {
         v.push_back(0u);
         v.push_back(0x80000000u);
      }
   }

   std::vector<uint32_t> refs;
   for (uint32_t ia : in[0]) {
      for (uint32_t ib : in[1]) {
         for (uint32_t ic : in[2]) {
            uint32_t r = fma_rounded(ia, ib, ic, FE_TOWARDZERO);
            bool tiny_after = is_denorm_u32(r);
            uint32_t up = fma_rounded(ia, ib, ic, FE_UPWARD);
            uint32_t down = fma_rounded(ia, ib, ic, FE_DOWNWARD);
            bool tiny_before = is_denorm_u32(up) || is_denorm_u32(down);
            if (d != CTS_DENORM_FLUSH || !tiny_after)
               refs.push_back(r);
            if (d != CTS_DENORM_PRESERVE && tiny_before) {
               refs.push_back(0u);
               refs.push_back(0x80000000u);
            }
            if ((r & 0x7fffffffu) == 0 && !sz_inf_nan)
               refs.push_back(r ^ 0x80000000u);
         }
      }
   }

   if (!sz_inf_nan) {
      bool inf_nan =
         is_inf_nan_u32(a) || is_inf_nan_u32(b) || is_inf_nan_u32(c);
      for (uint32_t r : refs)
         inf_nan |= is_inf_nan_u32(r);
      if (inf_nan)
         return CTS_SKIP;
   }

   for (uint32_t r : refs) {
      if (got == r || (is_nan_u32(got) && is_nan_u32(r)))
         return CTS_PASS;
   }
   return CTS_FAIL;
}

/* dEQP-VK.spirv_assembly.instruction.compute.opfma.fp32.*.rtz.*: each
 * RoundingModeRTZ(32) denorm variant against the native operations this pass
 * builds on. The fp32 ALU flushes denormal operands and results with or
 * without DenormFlushToZero(32). Without any fp32 denorm mode, an ffma of
 * FLT_MAX, a denormal and -3.0 returned -3.0 stepped toward zero: the native
 * ffma had flushed the denormal factor, but the tiny-product sign test still
 * read it as nonzero. Under DenormPreserve(32), the native operations reach
 * this pass with normal or zero operands only, as
 * agx_nir_lower_denorm_preserve() has already taken the rest down its exact
 * path (DenormPreserveFMA.RoundTowardZero checks that composition); this
 * variant checks the pass alone with exact native operations. */
TEST(Fp32Rtz, CtsDirectedFmaAcrossDenormModes)
{
   ASSERT_EQ(std::fegetround(), FE_TONEAREST);

   std::vector<uint32_t> vals;
   for (float f : cts_fma_special) {
      vals.push_back(f2u(f));
      vals.push_back(f2u(f) ^ 0x80000000u);
   }

   const struct {
      const char *name;
      unsigned denorm_mode;
      cts_denorm_mode cts;
      bool hw_flushes;
   } variants[] = {
      {"denorm_preserve", FLOAT_CONTROLS_DENORM_PRESERVE_FP32,
       CTS_DENORM_PRESERVE, false},
      {"denorm_flush", FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32,
       CTS_DENORM_FLUSH, true},
      {"denorm_none", 0, CTS_DENORM_NONE, true},
   };

   for (const auto &v : variants) {
      SCOPED_TRACE(v.name);
      nir_shader *s = build_lowered_op(
         nir_op_ffma, FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 | v.denorm_mode);
      unsigned checked = 0, failed = 0;

      auto check = [&](uint32_t a, uint32_t b, uint32_t c) {
         uint32_t in[3] = {a, b, c};
         uint32_t got = eval_lowered_shader(s, in, v.hw_flushes);
         /* "directed" (no SignedZeroInfNanPreserve), then "float_controls". */
         for (bool sz_inf_nan : {false, true}) {
            cts_verdict verdict =
               cts_fma_rtz_verdict(a, b, c, got, v.cts, sz_inf_nan);
            if (verdict == CTS_SKIP)
               continue;
            checked++;
            if (verdict == CTS_FAIL && failed++ < 8) {
               ADD_FAILURE() << std::hexfloat << "sz_inf_nan=" << sz_inf_nan
                             << " fma(" << u2f(a) << ", " << u2f(b) << ", "
                             << u2f(c) << ") got " << u2f(got) << ", RTZ "
                             << u2f(fma_rounded(a, b, c, FE_TOWARDZERO));
            }
         }
      };

      for (uint32_t a : vals) {
         for (uint32_t b : vals) {
            for (uint32_t c : vals)
               check(a, b, c);
         }
      }

      /* The test's cancellation cases (a, b, -(a * b)) with a and b in
       * [0.0001, 10000]. */
      Rng rng;
      for (int i = 0; i < 4000; i++) {
         float a = 0.0001f + (rng.next32() / 4294967296.0f) * 10000.0f;
         float b = 0.0001f + (rng.next32() / 4294967296.0f) * 10000.0f;
         check(f2u(a), f2u(b), f2u(-(a * b)));
      }

      EXPECT_GT(checked, 800000u);
      EXPECT_EQ(failed, 0u) << "of " << checked;
      ralloc_free(s);
   }
}

/* Lower a constant fp32 fadd in the order agx_compile_shader_nir_internal()
 * runs the passes, agx_nir_lower_denorm_preserve() and then
 * agx_nir_lower_fp32_rtz(), and fold it the way the AGX3B and AGX3C fp32 ALU
 * computes: to nearest even, with denormal operands and results flushed
 * whatever the shader's denorm mode. */
static uint32_t
fold_lowered_fadd(uint32_t x, uint32_t y, unsigned exec_mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fp32 rtz fadd");
   b.shader->info.float_controls_execution_mode = exec_mode;
   nir_def *r = nir_fadd(&b, nir_imm_int(&b, x), nir_imm_int(&b, y));
   nir_intrinsic_instr *store = agx_test_store_output(
      &b, r, nir_imm_int(&b, 0), nir_type_float32, FRAG_RESULT_DATA0);
   agx_nir_lower_denorm_preserve(b.shader);
   EXPECT_TRUE(agx_nir_lower_fp32_rtz(b.shader));

   b.shader->info.float_controls_execution_mode =
      FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32;
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_copy_prop(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_dce(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "fp32 rtz fadd");

   uint32_t result = 0;
   EXPECT_TRUE(nir_src_is_const(store->src[0]));
   if (nir_src_is_const(store->src[0]))
      result = nir_src_as_uint(store->src[0]);
   ralloc_free(b.shader);
   return result;
}

/* mesa#2229: x + -FLT_MAX that falls exactly halfway between two floats in
 * [2^127, 2^128) and rounds to nearest away from zero. TwoSum's v = s - x is
 * then the tie FLT_MAX + 2^103, which rounds to infinity, and the residual is
 * NaN. Whether the NaN's sign hid the step back depends on the ALU's default
 * NaN, so both signs are checked, along with non-tie neighbours, other ties
 * near FLT_MAX, and large and far-apart operands. */
TEST(Fp32Rtz, FaddTieAgainstFltMax)
{
   ASSERT_EQ(std::fegetround(), FE_TONEAREST);

   EXPECT_EQ(fold_lowered_fadd(0x7ed408b7u, 0xff7fffffu,
                               FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32),
             0xff15fba3u);
   EXPECT_EQ(fold_lowered_fadd(0xfed408b7u, 0x7f7fffffu,
                               FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32),
             0x7f15fba3u);

   std::vector<std::pair<uint32_t, uint32_t>> cases = {
      {0x7ed408b7u, 0xff7fffffu}, /* mesa#2229: tie, nearest is away */
      {0x7ed408b5u, 0xff7fffffu}, /* tie, nearest is toward zero */
      {0x7ed408b6u, 0xff7fffffu}, /* exact neighbours */
      {0x7ed408b8u, 0xff7fffffu},
      {0x7ed408b5u, 0xff7ffffeu}, /* ties against FLT_MAX - 1 ulp */
      {0x7ed408b7u, 0xff7ffffeu},
      {0x7e800003u, 0xff7fffffu}, /* ties at the ends of x's binade */
      {0x7e800001u, 0xff7fffffu},
      {0x7ec00001u, 0xff7fffffu},
      {0x7e7fffffu, 0xff7fffffu},
      {0x7effffffu, 0xff7fffffu}, /* exact, a binade lower */
      {0x73000000u, 0xff7fffffu}, /* 2^103: tie */
      {0x72ffffffu, 0xff7fffffu},
      {0x75000000u, 0xff7fffffu},
      {0x7f000000u, 0xff7fffffu},
      {0x7f7fffffu, 0xff7fffffu},
      {0x7f7fffffu, 0x7f7fffffu},
      {0x7f7fffffu, 0x7f7ffffeu},
      {0x7f7fffffu, 0x73000000u}, /* FLT_MAX + 2^103: nearest overflows */
      {0x7f7fffffu, 0x3f800000u},
      {0x7f7fffffu, 0xbf800000u},
      {0x7f7fffffu, 0x80800000u},
      {0x7f7fffffu, 0x80000001u},
      {0x7f7fffffu, 0x807fffffu},
      {0x7f7fffffu, 0x00000001u},
      {0x7f7fffffu, 0x00000000u},
      {0x7f7fffffu, 0x80000000u},
      {0x7f7fffffu, 0x7f800000u},
      {0x7f7fffffu, 0xff800000u},
      {0x7f7fffffu, 0x7fc00000u},
      /* DifferentialAddMulFmaAndIntWithFtz32Emulation's fadd inputs. */
      {f2u(0x1p-123f - 0x1p-147f), 0x0dc00000u},
      {0x3f800000u, 0xb0800000u},
      {0x3f800000u, 0x30800000u},
      {0x7f800000u, 0x3f800000u},
      {0x3f800000u, 0xbf800000u},
      {0x80000000u, 0x80000000u},
      {0x00800000u, 0x80000001u},
      {0x00800000u, 0x80800000u},
   };

   /* Every exponent in which x can tie against FLT_MAX: x == 2^103 modulo
    * 2^104, so FLT_MAX - x is an odd multiple of 2^103 in [2^127, 2^128). */
   Rng rng;
   for (uint32_t e = 231; e <= 253; e++) {
      for (int i = 0; i < 8; i++) {
         uint32_t tie_bit = 1u << (253 - e);
         uint32_t m = (rng.next32() & 0x7fffffu & ~(2 * tie_bit - 1)) | tie_bit;
         uint32_t x = (e << 23) | m;
         cases.push_back({x, 0xff7fffffu});
         cases.push_back({x + 1, 0xff7fffffu});
         cases.push_back({x - 1, 0xff7fffffu});
      }
   }
   /* Large operands of both signs near FLT_MAX. */
   for (int i = 0; i < 300; i++) {
      uint32_t x =
         rng.make_f32(100 + (int)(rng.next32() % 28), rng.rand_mant(), false);
      uint32_t y =
         rng.make_f32(120 + (int)(rng.next32() % 8), rng.rand_mant(), true);
      cases.push_back({x, y});
   }

   const struct {
      const char *name;
      unsigned mode;
      bool flushes;
   } variants[] = {
      {"denorm_none", 0, true},
      {"denorm_flush", FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP32, true},
      {"denorm_preserve", FLOAT_CONTROLS_DENORM_PRESERVE_FP32, false},
   };

   for (const auto &v : variants) {
      SCOPED_TRACE(v.name);
      const unsigned mode = FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP32 | v.mode;
      unsigned failed = 0;
      for (const auto &c : cases) {
         /* Both operand orders and both signs. */
         for (uint32_t neg : {0u, 0x80000000u}) {
            const uint32_t x = c.first ^ neg, y = c.second ^ neg;
            for (const auto &in :
                 {std::make_pair(x, y), std::make_pair(y, x)}) {
               uint32_t got = fold_lowered_fadd(in.first, in.second, mode);
               uint32_t exp =
                  ref_op_rtz(nir_op_fadd, in.first, in.second, 0, v.flushes);
               bool ok = got == exp || (is_nan_u32(got) && is_nan_u32(exp));
               if (!ok && failed++ < 8) {
                  ADD_FAILURE()
                     << std::hex << "0x" << in.first << " + 0x" << in.second
                     << " got 0x" << got << ", RTZ 0x" << exp;
               }
            }
         }
      }
      EXPECT_EQ(failed, 0u) << "of " << cases.size() * 4;
   }
}

} // namespace
