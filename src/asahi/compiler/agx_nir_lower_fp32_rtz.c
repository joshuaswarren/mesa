/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX fp32 arithmetic and 32-bit int->fp32 conversions round to nearest even
 * on every generation. When a shader declares RoundingModeRTZ(32), lower fp32
 * fadd/fsub/fmul/ffma and 32-bit i2f32/u2f32 in software:
 *
 * - fadd / fsub: Knuth TwoSum using fadd + fneg, larger magnitude first so no
 *   term overflows, computes exact residual err such that x + y == s + err
 *   for finite inputs with finite sum. When
 *   max(|x|, |y|) < 2^-32, both operands are scaled by 2^64 before TwoSum so
 *   every intermediate and err stays >= 2^-108 (well above FLT_MIN = 2^-126)
 *   and never flushes under hardware FTZ32; when max(|x|, |y|) >= 2^-32,
 *   either min(|x|, |y|) >= 2^-56 (so all TwoSum terms are multiples of
 *   >= 2^-79) or min < 0.5*ulp(max) (so s == larger and err == smaller).
 *   Step nonzero finite s back by 1 ULP on opposite-sign nonzero err, and
 *   finite overflow -> ±FLT_MAX.
 * - fmul: FMA TwoProd computes err = ffma(x, y, -p). When 0 < |p| < 2^-74,
 *   scale the smaller factor and p by 2^96 (min(|x|, |y|) < 2^-37, so scaled
 *   factor < 2^59 and scaled p < 2^22; nonzero err >= 2^-100 >> FLT_MIN even
 *   for subnormal p under DenormPreserve). When |p| >= 2^-74, nonzero err is
 *   a multiple of ulp(x)*ulp(y) >= 2^-120 >> FLT_MIN.
 * - ffma / ffma_weak: exact error sign of (x * y + z) - r around hardware
 *   r = ffma(x, y, z) using three disjoint scaling regimes (scale down by
 *   2^-32 when |x*y| >= 2^60, scale up by 2^80 when max(|x*y|, |z|) < 2^-20,
 *   unscaled otherwise), a direct sign shortcut when |x*y| << ulp(z) so r == z
 *   and error == x*y (zero when the ALU flushed a denormal x or y), and a
 *   4-TwoSum exact sign chain over (p_s, z_eff, -r_s, e_p) where at least one
 *   of (t2, u2) is zero by Sterbenz's lemma.
 * - u2f32 / i2f32 (32-bit int): convert via hardware RTNE and step back 1 ULP
 *   when the round-trip f2u32(r) exceeds the input (or r == 2^32); signed
 *   converts |i| as uint32 (handling INT32_MIN) and restores the sign bit.
 */

#include <math.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static nir_def *
fmax_nonneg_f32(nir_builder *b, nir_def *a, nir_def *c)
{
   /* Avoid emitting nir_op_fmax after agx_nir_lower_fminmax() under
    * nir_fp_no_fast_math (signed-zero-preserve triggers agx_fminmax_to's
    * assertion). Both inputs are fabs() magnitudes so signed zero cannot occur. */
   return nir_bcsel(b, nir_flt(b, a, c), c, a);
}

static nir_def *
is_finite_f32(nir_builder *b, nir_def *x)
{
   return nir_flt(b, nir_fabs(b, x), nir_imm_float(b, INFINITY));
}

static nir_def *
is_inf_f32(nir_builder *b, nir_def *x)
{
   return nir_feq(b, nir_fabs(b, x), nir_imm_float(b, INFINITY));
}

static nir_def *
is_nonzero_f32_bits(nir_builder *b, nir_def *x, bool denorm_is_zero)
{
   uint32_t mask = denorm_is_zero ? 0x7f800000u : 0x7fffffffu;
   return nir_ine_imm(b, nir_iand_imm(b, x, mask), 0);
}

static nir_def *
opposite_sign_nonzero(nir_builder *b, nir_def *r, nir_def *err)
{
   nir_def *r_nz = nir_ine_imm(b, nir_iand_imm(b, r, 0x7fffffffu), 0);
   nir_def *err_nz = nir_fneu(b, err, nir_imm_float(b, 0.0f));
   nir_def *opp =
      nir_ine_imm(b, nir_iand_imm(b, nir_ixor(b, r, err), 0x80000000u), 0);
   return nir_iand(b, nir_iand(b, r_nz, err_nz), opp);
}

static nir_def *
step_back_f32(nir_builder *b, nir_def *r, nir_def *cond)
{
   nir_def *stepped = nir_iadd_imm(b, r, -1);
   if (nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode,
                                   32)) {
      /* Stepping down from ±FLT_MIN (0x00800000 / 0x80800000) yields a
       * denormal; flush to signed zero when FTZ32 is also active. */
      nir_def *subnormal = nir_ieq_imm(b, nir_iand_imm(b, stepped, 0x7f800000u), 0);
      stepped = nir_bcsel(b, subnormal, nir_iand_imm(b, stepped, 0x80000000u),
                          stepped);
   }
   return nir_bcsel(b, cond, stepped, r);
}

static void
twosum_f32(nir_builder *b, nir_def *x, nir_def *y, nir_def **s_out,
           nir_def **err_out)
{
   /* Use fadd + fneg instead of fsub: lower_fsub has already run. */
   nir_def *s = nir_fadd(b, x, y);
   nir_def *v = nir_fadd(b, s, nir_fneg(b, x));
   nir_def *s_minus_v = nir_fadd(b, s, nir_fneg(b, v));
   nir_def *err = nir_fadd(b, nir_fadd(b, x, nir_fneg(b, s_minus_v)),
                           nir_fadd(b, y, nir_fneg(b, v)));
   *s_out = s;
   *err_out = err;
}

static nir_def *
twoprod_err_f32(nir_builder *b, nir_def *x, nir_def *y, nir_def *p)
{
   nir_def *abs_p = nir_fabs(b, p);
   /* Unscaled err = ffma(x, y, -p) is a multiple of ulp(x)*ulp(y) ~= |p|*2^-46.
    * Threshold 2^-74 keeps unscaled err >= 2^-120 >> FLT_MIN, while for
    * 0 < |p| < 2^-74 scaling the smaller factor and p by 2^96 keeps scaled
    * operands < 2^59, scaled p < 2^22, and nonzero err >= 2^-100 >> FLT_MIN
    * (including subnormal p under DenormPreserve). */
   nir_def *tiny = nir_iand(b, nir_flt(b, nir_imm_float(b, 0.0f), abs_p),
                            nir_flt(b, abs_p, nir_imm_float(b, 0x1p-74f)));
   nir_def *x_smaller = nir_flt(b, nir_fabs(b, x), nir_fabs(b, y));
   nir_def *scale = nir_imm_float(b, 0x1p96f);
   nir_def *xs =
      nir_bcsel(b, nir_iand(b, tiny, x_smaller), nir_fmul(b, x, scale), x);
   nir_def *ys = nir_bcsel(b, nir_iand(b, tiny, nir_inot(b, x_smaller)),
                           nir_fmul(b, y, scale), y);
   nir_def *ps = nir_bcsel(b, tiny, nir_fmul(b, p, scale), p);
   return nir_ffma(b, xs, ys, nir_fneg(b, ps));
}

static nir_def *
u2f32_rtz(nir_builder *b, nir_def *u)
{
   nir_def *r = nir_u2f32(b, u);
   /* Values >= 0xffffff80 round up to 2^32 (0x4f800000); all smaller RTNE
    * results convert back to uint32 exactly. */
   nir_def *ovf = nir_ieq_imm(b, r, 0x4f800000u);
   nir_def *back = nir_f2u32(b, r);
   nir_def *rounded_up = nir_ior(b, ovf, nir_ult(b, u, back));
   return nir_bcsel(b, rounded_up, nir_iadd_imm(b, r, -1), r);
}

static bool
lower_fp32_rtz_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->def.bit_size != 32)
      return false;

   const uint32_t saved_ctrl = b->fp_math_ctrl;
   /* The fp32 ALU flushes denormal operands to zero, with or without
    * DenormFlushToZero(32). Under DenormPreserve(32),
    * agx_nir_lower_denorm_preserve() has already run and took operations
    * with a denormal operand down its exact integer path, so the native
    * operations lowered here have normal or zero operands there. */
   const bool operand_flush =
      !nir_is_denorm_preserve(b->shader->info.float_controls_execution_mode,
                              32);
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_no_fast_math;

   nir_def *res = NULL;
   switch (alu->op) {
   case nir_op_u2f32: {
      if (nir_src_bit_size(alu->src[0].src) != 32)
         break;
      nir_def *u = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      res = u2f32_rtz(b, u);
      break;
   }

   case nir_op_i2f32: {
      if (nir_src_bit_size(alu->src[0].src) != 32)
         break;
      nir_def *i = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      /* nir_iabs(INT32_MIN) == 0x80000000u == 2^31 when interpreted as u32. */
      nir_def *mag = u2f32_rtz(b, nir_iabs(b, i));
      res = nir_ior(b, mag, nir_iand_imm(b, i, 0x80000000u));
      break;
   }

   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      if (alu->op == nir_op_fsub)
         y = nir_fneg(b, y);

      nir_def *s = nir_fadd(b, x, y);
      /* Scale both operands by 2^64 when max(|x|, |y|) < 2^-32 so TwoSum
       * residuals (which can be as small as 2^-149 for small normals) stay
       * >= 2^-85 and never flush under hardware FTZ32. */
      nir_def *max_xy = fmax_nonneg_f32(b, nir_fabs(b, x), nir_fabs(b, y));
      nir_def *scale_up = nir_flt(b, max_xy, nir_imm_float(b, 0x1p-32f));
      nir_def *scale = nir_imm_float(b, 0x1p64f);
      nir_def *xs = nir_bcsel(b, scale_up, nir_fmul(b, x, scale), x);
      nir_def *ys = nir_bcsel(b, scale_up, nir_fmul(b, y, scale), y);

      /* TwoSum's v = s - x rounds y + (s - (x + y)). With |y| == FLT_MAX and
       * s rounded half an ulp away from zero, that is a tie between FLT_MAX
       * and 2^128, so v overflows and err is NaN. With the larger magnitude
       * first, s - x is exact (as in Fast2Sum), so every term stays finite. */
      nir_def *y_big = nir_flt(b, nir_fabs(b, xs), nir_fabs(b, ys));
      nir_def *s_s, *err;
      twosum_f32(b, nir_bcsel(b, y_big, ys, xs), nir_bcsel(b, y_big, xs, ys),
                 &s_s, &err);

      nir_def *finite_ovf =
         nir_iand(b, nir_iand(b, is_finite_f32(b, x), is_finite_f32(b, y)),
                  is_inf_f32(b, s));
      nir_def *rounded_up =
         nir_iand(b, is_finite_f32(b, s), opposite_sign_nonzero(b, s, err));
      res = step_back_f32(b, s, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   case nir_op_fmul: {
      nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      nir_def *p = nir_fmul(b, x, y);
      nir_def *err = twoprod_err_f32(b, x, y, p);

      nir_def *finite_ovf =
         nir_iand(b, nir_iand(b, is_finite_f32(b, x), is_finite_f32(b, y)),
                  is_inf_f32(b, p));
      nir_def *rounded_up =
         nir_iand(b, is_finite_f32(b, p), opposite_sign_nonzero(b, p, err));
      res = step_back_f32(b, p, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   case nir_op_ffma:
   case nir_op_ffma_weak: {
      nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
      nir_def *z = nir_mov_alu(b, alu->src[2], alu->def.num_components);

      nir_def *r = nir_ffma(b, x, y, z);
      nir_def *all_finite =
         nir_iand(b, nir_iand(b, is_finite_f32(b, x), is_finite_f32(b, y)),
                  is_finite_f32(b, z));
      nir_def *finite_ovf = nir_iand(b, all_finite, is_inf_f32(b, r));

      nir_def *p_raw = nir_fmul(b, x, y);
      nir_def *abs_x = nir_fabs(b, x);
      nir_def *abs_y = nir_fabs(b, y);
      nir_def *abs_p = nir_fabs(b, p_raw);
      nir_def *abs_z = nir_fabs(b, z);
      nir_def *max_pz = fmax_nonneg_f32(b, abs_p, abs_z);

      /* Three disjoint scaling regimes keep every TwoProd/TwoSum intermediate
       * well above FLT_MIN (no FTZ32 flush) and below FLT_MAX (no overflow):
       * - scale_down (|x*y| >= 2^60, including |x*y| == inf): scale max(|x|,|y|),
       *   z, r by 2^-32; |p_s| in [2^28, 2^97), e_p multiple of >= 2^-18.
       * - scale_up (max(|x*y|, |z|) < 2^-20): scale min(|x|,|y|), z, r by
       *   2^80; min_s < 2^70, |p_s|,|z_s| < 2^60; when |p_s| >= 2^-71, every
       *   term (p_s, e_p, z_s, r_s) is a multiple of >= 2^-117 >> FLT_MIN.
       * - unscaled: when |x*y| >= 2^-46, p_s, e_p, r_s are multiples of >= 2^-92.
       */
      nir_def *scale_down = nir_fge(b, abs_p, nir_imm_float(b, 0x1p60f));
      nir_def *scale_up = nir_flt(b, max_pz, nir_imm_float(b, 0x1p-20f));
      nir_def *x_smaller = nir_flt(b, abs_x, abs_y);
      nir_def *down = nir_imm_float(b, 0x1p-32f);
      nir_def *up = nir_imm_float(b, 0x1p80f);

      nir_def *x_s = nir_bcsel(
         b, nir_iand(b, scale_down, nir_inot(b, x_smaller)),
         nir_fmul(b, x, down),
         nir_bcsel(b, nir_iand(b, scale_up, x_smaller), nir_fmul(b, x, up), x));
      nir_def *y_s = nir_bcsel(
         b, nir_iand(b, scale_down, x_smaller), nir_fmul(b, y, down),
         nir_bcsel(b, nir_iand(b, scale_up, nir_inot(b, x_smaller)),
                   nir_fmul(b, y, up), y));
      nir_def *z_s = nir_bcsel(
         b, scale_down, nir_fmul(b, z, down),
         nir_bcsel(b, scale_up, nir_fmul(b, z, up), z));
      nir_def *r_s = nir_bcsel(
         b, scale_down, nir_fmul(b, r, down),
         nir_bcsel(b, scale_up, nir_fmul(b, r, up), r));

      nir_def *p_s = nir_fmul(b, x_s, y_s);
      nir_def *e_p = nir_ffma(b, x_s, y_s, nir_fneg(b, p_s));

      /* When |x*y| < 0.25*ulp(z), r == z and the exact error is x*y itself,
       * whose sign is sign(x)^sign(y) whenever x and y are both nonzero. */
      nir_def *unscaled = nir_inot(b, nir_ior(b, scale_down, scale_up));
      nir_def *tiny_prod = nir_ior(
         b, nir_iand(b, scale_up, nir_flt(b, nir_fabs(b, p_s), nir_imm_float(b, 0x1p-71f))),
         nir_iand(b, unscaled,
                  nir_iand(b, nir_flt(b, abs_p, nir_imm_float(b, 0x1p-46f)),
                           nir_fge(b, abs_z, nir_imm_float(b, 0x1p-20f)))));

      /* In scale_down (|z| < 2^-70) and unscaled (|z| < 2^-98), |z| is far
       * smaller than both ulp(p_raw) and any nonzero |e_p|, so z can only
       * decide the error sign when (p_s - r_s) + e_p == 0. Zero z_eff in the
       * TwoSum chain to keep every term >= 2^-121, and fall back to unscaled z
       * when the chain evaluates to zero. */
      nir_def *tiny_z = nir_ior(
         b, nir_iand(b, scale_down, nir_flt(b, abs_z, nir_imm_float(b, 0x1p-70f))),
         nir_iand(b, unscaled, nir_flt(b, abs_z, nir_imm_float(b, 0x1p-98f))));
      nir_def *z_eff = nir_bcsel(b, tiny_z, nir_imm_float(b, 0.0f), z_s);

      /* Exact sign of E = p_s + z_eff - r_s + e_p:
       *   (t1, t2) = TwoSum(p_s, z_eff)
       *   (u1, u2) = TwoSum(t1, -r_s)
       * Either p_s + z_eff cancels (Sterbenz -> t2 == 0) or |t1| and |r_s|
       * are within 2x (Sterbenz -> u2 == 0), so s_tu = t2 + u2 is exact and
       * E == u1 + e_p + s_tu.
       *   (v1, v2) = TwoSum(u1, e_p)
       *   (w1, w2) = TwoSum(v1, s_tu)
       * Now E == w1 + w2 + v2. If v1 and s_tu cancel, w2 == 0 (Sterbenz) and
       * rn(w1 + v2) has the exact sign of w1 + v2; otherwise |w1| >= 0.5*|v1|
       * so |w2 + v2| <= 1.5*ulp(w1) << |w1| and rn(w1 + (w2 + v2)) has the
       * exact sign of w1 == sign(E). */
      nir_def *t1, *t2, *u1, *u2, *v1, *v2, *w1, *w2;
      twosum_f32(b, p_s, z_eff, &t1, &t2);
      twosum_f32(b, t1, nir_fneg(b, r_s), &u1, &u2);
      nir_def *s_tu = nir_fadd(b, t2, u2);
      twosum_f32(b, u1, e_p, &v1, &v2);
      twosum_f32(b, v1, s_tu, &w1, &w2);
      nir_def *err_sum = nir_fadd(b, w1, nir_fadd(b, w2, v2));

      nir_def *err_zero = nir_feq(b, err_sum, nir_imm_float(b, 0.0f));
      nir_def *err_chain = nir_bcsel(b, nir_iand(b, tiny_z, err_zero), z, err_sum);

      nir_def *r_nz = nir_ine_imm(b, nir_iand_imm(b, r, 0x7fffffffu), 0);
      /* r is the native ffma, which flushed a denormal x or y to zero: then
       * x * y contributed nothing to r and nothing to step back. */
      nir_def *xy_nz =
         nir_iand(b, is_nonzero_f32_bits(b, x, operand_flush),
                  is_nonzero_f32_bits(b, y, operand_flush));
      nir_def *tiny_opp = nir_iand(
         b, nir_iand(b, r_nz, xy_nz),
         nir_ine_imm(b,
                     nir_iand_imm(b, nir_ixor(b, nir_ixor(b, x, y), r),
                                  0x80000000u),
                     0));
      nir_def *chain_opp = opposite_sign_nonzero(b, r, err_chain);
      nir_def *opp = nir_bcsel(b, tiny_prod, tiny_opp, chain_opp);

      nir_def *rounded_up = nir_iand(b, is_finite_f32(b, r), opp);
      res = step_back_f32(b, r, nir_ior(b, finite_ovf, rounded_up));
      break;
   }

   default:
      break;
   }

   b->fp_math_ctrl = saved_ctrl;
   if (!res)
      return false;

   nir_def_replace(&alu->def, res);
   return true;
}

bool
agx_nir_lower_fp32_rtz(nir_shader *nir)
{
   if (!nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 32))
      return false;

   return nir_shader_alu_pass(nir, lower_fp32_rtz_alu,
                              nir_metadata_block_index | nir_metadata_dominance,
                              NULL);
}
