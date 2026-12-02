/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"

/*
 * Lower VK_EXT_shader_float8 conversion opcodes to bit-exact NIR operations
 * matching util/float8.c:
 *  - e4m3fn2f, e5m22f
 *  - f2e4m3fn, f2e4m3fn_sat, f2e4m3fn_satfn
 *  - f2e5m2, f2e5m2_sat
 *
 * Uses integer bit manipulation for float->fp8 (and for normal/NaN/Inf
 * fp8->float, with an exact normal-range power-of-two multiply for fp8
 * subnormals), so results are independent of shader denorm or rounding modes.
 */

static nir_def *
lower_e4m3fn2f_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u32(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..15, mag in 0x08..0x7e): bias 7 -> 127 (+120). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 20), 120u << 23);

   /* Zero and subnormals (e == 0, m in 0..7): m * 2^-9.
    * 2^-9 (0x3b000000) is a normal f32, so the product is exact even under FTZ. */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 512.0f);
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_int(b, 0x08));
   nir_def *is_nan = nir_ieq_imm(b, mag, 0x7f);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000),
                            nir_bcsel(b, is_sub, subnorm, normal));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_e5m22f_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u32(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 24);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..30, mag in 0x04..0x7b): bias 15 -> 127 (+112). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 21), 112u << 23);

   /* Zero and subnormals (e == 0, m in 0..3): m * 2^-16.
    * 2^-16 (0x37800000) is a normal f32, so the product is exact even under FTZ. */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_fmul_imm(b, nir_u2f32(b, mag), 1.0f / 65536.0f);
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_int(b, 0x04));
   nir_def *is_inf = nir_ieq_imm(b, mag, 0x7c);
   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7c), mag);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc00000),
                  nir_bcsel(b, is_inf, nir_imm_int(b, 0x7f800000),
                  nir_bcsel(b, is_sub, subnorm, normal)));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_f2e4m3fn_scalar(nir_builder *b, nir_def *x, bool sat, bool satfn)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   /* Normal range: abs_u >= 0x3c800000 (2^-6). Shift right by 20 with RTNE. */
   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(120u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 20), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0x7ffff), lsb), 20);

   /* Subnormal range: 0x3a800000 < abs_u < 0x3c800000 (exp_raw in 117..120).
    * shift = 141 - exp_raw in 21..24; round (mant | 0x800000) >> shift RTNE. */
   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 141), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x3a800000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x3c800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                  nir_bcsel(b, is_sub, sub_mag, normal_mag));

   if (sat || satfn) {
      nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
      nir_def *is_inf = nir_ieq_imm(b, abs_u, 0x7f800000);
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x43e00000));
      nir_def *nan_cond = satfn ? nir_ior(b, is_nan, is_inf) : is_nan;
      mag = nir_bcsel(b, nan_cond, nir_imm_int(b, 0x7f),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7e), mag));
   } else {
      /* 0x43e80000 (464.0) rounds to even -> 0x7e (448.0); > 464.0 or NaN -> 0x7f. */
      nir_def *is_nan_or_over = nir_ult(b, nir_imm_int(b, 0x43e80000), abs_u);
      mag = nir_bcsel(b, is_nan_or_over, nir_imm_int(b, 0x7f), mag);
   }

   return nir_u2u8(b, nir_ior(b, sign, mag));
}

static nir_def *
lower_f2e5m2_scalar(nir_builder *b, nir_def *x, bool sat)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, x, 24), 0x80);
   nir_def *abs_u = nir_iand_imm(b, x, 0x7fffffff);

   /* Normal range: abs_u >= 0x38800000 (2^-14). Shift right by 21 with RTNE. */
   nir_def *biased = nir_iadd_imm(b, abs_u, -(int32_t)(112u << 23));
   nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, biased, 21), 1);
   nir_def *normal_mag =
      nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, biased, 0xfffff), lsb), 21);

   /* Subnormal range: 0x37000000 < abs_u < 0x38800000 (exp_raw in 110..112).
    * shift = 134 - exp_raw in 22..24. */
   nir_def *exp_raw = nir_ushr_imm(b, abs_u, 23);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 134), exp_raw);
   nir_def *m = nir_ior_imm(b, nir_iand_imm(b, abs_u, 0x7fffff), 0x800000);
   nir_def *q = nir_ushr(b, m, shift);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), shift), -1);
   nir_def *rem = nir_iand(b, m, mask);
   nir_def *half = nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1));
   nir_def *round_up = nir_ior(
      b, nir_ult(b, half, rem),
      nir_iand(b, nir_ieq(b, rem, half),
               nir_ine_imm(b, nir_iand_imm(b, q, 1), 0)));
   nir_def *sub_mag = nir_iadd(b, q, nir_b2i32(b, round_up));

   nir_def *is_zero = nir_uge(b, nir_imm_int(b, 0x37000000), abs_u);
   nir_def *is_sub = nir_ult(b, abs_u, nir_imm_int(b, 0x38800000));
   nir_def *mag = nir_bcsel(b, is_zero, nir_imm_int(b, 0),
                  nir_bcsel(b, is_sub, sub_mag, normal_mag));

   nir_def *is_nan = nir_ult(b, nir_imm_int(b, 0x7f800000), abs_u);
   if (sat) {
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x47600000));
      mag = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7e),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7b), mag));
   } else {
      /* 0x47700000 (61440.0) rounds to Inf (0x7c). */
      nir_def *is_over = nir_uge(b, abs_u, nir_imm_int(b, 0x47700000));
      mag = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7e),
            nir_bcsel(b, is_over, nir_imm_int(b, 0x7c), mag));
   }

   return nir_u2u8(b, nir_ior(b, sign, mag));
}

static nir_def *
lower_e4m3fn2f16_scalar(nir_builder *b, nir_def *x)
{
   nir_def *u = nir_u2u16(b, x);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u, 0x80), 8);
   nir_def *mag = nir_iand_imm(b, u, 0x7f);

   /* Normals (e in 1..15, mag in 0x08..0x7e): bias 7 -> 15 (+8 -> +0x2000). */
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, mag, 7), 0x2000);

   /* Zero and subnormals (e == 0, m in 0..7): normal = 2^-7 + m * 2^-10,
    * so fma(normal, 2.0, -2^-6) = m * 2^-9 exactly (normal f16 or +0.0,
    * immune to FTZ). */
   unsigned save = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *subnorm = nir_ffma(b, normal,
                               nir_imm_float16(b, 2.0f),
                               nir_imm_float16(b, -1.0f / 64.0f));
   b->fp_math_ctrl = save;

   nir_def *is_sub = nir_ult(b, mag, nir_imm_intN_t(b, 0x08, 16));
   nir_def *is_nan = nir_ieq_imm(b, mag, 0x7f);

   nir_def *res = nir_bcsel(b, is_nan, nir_imm_intN_t(b, 0x7e00, 16),
                            nir_bcsel(b, is_sub, subnorm, normal));
   return nir_ior(b, res, sign);
}

static nir_def *
lower_e5m22f16_scalar(nir_builder *b, nir_def *x)
{
   /* E5M2 shares FP16's 5-bit exponent (bias 15), so shifting left by 8 is
    * exact for every normal, subnormal, signed zero, infinity, and NaN. */
   return nir_ishl_imm(b, nir_u2u16(b, x), 8);
}

/* Follow mov/vecN chains (such as those left by nir_lower_alu_to_scalar
 * before copy propagation) to check whether (def, comp) comes directly from
 * an e4m3fn2f or e5m22f conversion. */
static bool
resolve_fp8_scalar_src(nir_def *def, unsigned comp, nir_op *fp8_op,
                       nir_def **fp8_def, unsigned *fp8_comp)
{
   for (unsigned depth = 0; depth < 4; ++depth) {
      nir_instr *instr = nir_def_instr(def);
      if (instr->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_e4m3fn2f || alu->op == nir_op_e5m22f) {
         *fp8_op = alu->op;
         *fp8_def = alu->src[0].src.ssa;
         *fp8_comp = alu->src[0].swizzle[comp];
         return true;
      }

      if (alu->op == nir_op_mov) {
         def = alu->src[0].src.ssa;
         comp = alu->src[0].swizzle[comp];
         continue;
      }

      if (nir_op_is_vec(alu->op)) {
         def = alu->src[comp].src.ssa;
         comp = alu->src[comp].swizzle[0];
         continue;
      }

      return false;
   }

   return false;
}

static bool
is_fp8_to_f16_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_f2f16 && alu->op != nir_op_f2f16_rtne &&
       alu->op != nir_op_f2f16_rtz)
      return false;

   if (alu->src[0].src.ssa->bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      nir_op fp8_op;
      nir_def *fp8_def;
      unsigned fp8_comp;
      if (!resolve_fp8_scalar_src(alu->src[0].src.ssa, alu->src[0].swizzle[c],
                                  &fp8_op, &fp8_def, &fp8_comp))
         return false;
   }

   return true;
}

static nir_def *
lower_fp8_to_f16_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      nir_op fp8_op;
      nir_def *fp8_def;
      unsigned fp8_comp;
      bool ok = resolve_fp8_scalar_src(alu->src[0].src.ssa,
                                       alu->src[0].swizzle[c], &fp8_op,
                                       &fp8_def, &fp8_comp);
      assert(ok);
      (void)ok;
      nir_def *sc = nir_channel(b, fp8_def, fp8_comp);
      if (fp8_op == nir_op_e4m3fn2f)
         comps[c] = lower_e4m3fn2f16_scalar(b, sc);
      else
         comps[c] = lower_e5m22f16_scalar(b, sc);
   }

   return nir_vec(b, comps, n);
}

static bool
is_float8_op(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_float8_op(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   unsigned n = alu->def.num_components;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0; c < n; ++c) {
      nir_def *sc = nir_channel(b, src, c);
      switch (alu->op) {
      case nir_op_e4m3fn2f:
         comps[c] = lower_e4m3fn2f_scalar(b, sc);
         break;
      case nir_op_e5m22f:
         comps[c] = lower_e5m22f_scalar(b, sc);
         break;
      case nir_op_f2e4m3fn:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, false, false);
         break;
      case nir_op_f2e4m3fn_sat:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, true, false);
         break;
      case nir_op_f2e4m3fn_satfn:
         comps[c] = lower_f2e4m3fn_scalar(b, sc, false, true);
         break;
      case nir_op_f2e5m2:
         comps[c] = lower_f2e5m2_scalar(b, sc, false);
         break;
      case nir_op_f2e5m2_sat:
         comps[c] = lower_f2e5m2_scalar(b, sc, true);
         break;
      default:
         UNREACHABLE("unexpected opcode");
      }
   }

   return nir_vec(b, comps, n);
}

bool
agx_nir_lower_float8(nir_shader *shader)
{
   bool progress = nir_shader_lower_instructions(shader, is_fp8_to_f16_op,
                                                 lower_fp8_to_f16_op, NULL);
   if (progress)
      nir_opt_dce(shader);

   progress |= nir_shader_lower_instructions(shader, is_float8_op,
                                             lower_float8_op, NULL);
   return progress;
}
