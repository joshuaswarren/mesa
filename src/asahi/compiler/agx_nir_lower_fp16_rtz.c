/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX fp16 arithmetic rounds to nearest even on every generation. When a
 * shader declares RoundingModeRTZ(16), lower fp16 arithmetic and conversions
 * to exact fp32 operations narrowed to fp16 with round-toward-zero:
 *
 * - f2f16 / f2fmp (from fp32; preserving explicit f2f16_rtne overrides):
 *   narrow via f2f16_rtne and step back one ULP when |rtne| > |x|.
 * - i2f16 / u2f16 (from 16/32-bit int): convert exact (clamping 32-bit ints
 *   to ±65536 so overflow maps to ±65504.0h) to fp32, then narrow RTZ.
 * - fmul (fp16): product of two fp16 values has <= 22 significant bits and
 *   exponent in [-48, 30], so f2f32(a) * f2f32(b) is exact in fp32; narrow RTZ.
 * - fadd / fsub / ffma (fp16): exact fp32 product (for ffma) + Knuth TwoSum
 *   in fp32 gives x + y == s + err with zero overflow/underflow in fp32
 *   (smallest nonzero error >= 2^-48 >> FLT_MIN); narrow (s, err) RTZ by
 *   stepping back one ULP when |rtne(s)| > |s| or when |rtne(s)| == |s|
 *   (finite) and err has the opposite sign to s.
 */

#include <math.h>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"

static nir_def *
maybe_flush_fp16(nir_builder *b, nir_def *h)
{
   if (!nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode,
                                    16))
      return h;

   /* Stepping down from ±2^-14 (0x0400 / 0x8400) or narrowing a subnormal-range
    * value yields an fp16 denormal via integer bcsel/iadd, which the subsequent
    * agx_nir_lower_fp16_ftz() pass will not see as a float op. Flush here. */
   nir_def *subnormal = nir_ieq_imm(b, nir_iand_imm(b, h, 0x7c00u), 0);
   return nir_bcsel(b, subnormal, nir_iand_imm(b, h, 0x8000u), h);
}

static nir_def *
f2f16_rtz_from_f32(nir_builder *b, nir_def *x)
{
   nir_def *r = nir_f2f16_rtne(b, x);
   nir_def *rf = nir_f2f32(b, r);
   nir_def *rounded_up = nir_flt(b, nir_fabs(b, x), nir_fabs(b, rf));
   nir_def *res = nir_bcsel(b, rounded_up, nir_iadd_imm(b, r, -1), r);
   return maybe_flush_fp16(b, res);
}

static nir_def *
f2f16_rtz_from_twosum(nir_builder *b, nir_def *x, nir_def *y)
{
   /* Use fadd + fneg instead of fsub: lower_fsub has already run before
    * agx_nir_lower_fp16_rtz(). */
   nir_def *s = nir_fadd(b, x, y);
   nir_def *v = nir_fadd(b, s, nir_fneg(b, x));
   nir_def *s_minus_v = nir_fadd(b, s, nir_fneg(b, v));
   nir_def *err = nir_fadd(b, nir_fadd(b, x, nir_fneg(b, s_minus_v)),
                           nir_fadd(b, y, nir_fneg(b, v)));

   nir_def *r = nir_f2f16_rtne(b, s);
   nir_def *rf = nir_f2f32(b, r);
   nir_def *abs_s = nir_fabs(b, s);
   nir_def *abs_rf = nir_fabs(b, rf);
   nir_def *rounded_up = nir_flt(b, abs_s, abs_rf);

   /* When s lands exactly on a finite fp16 value, a nonzero TwoSum error with
    * opposite sign to s means |s + err| < |rf|, so RTZ steps back one ULP. */
   nir_def *finite_exact =
      nir_iand(b, nir_feq(b, abs_s, abs_rf),
               nir_flt(b, abs_s, nir_imm_float(b, INFINITY)));
   nir_def *opp_sign =
      nir_ine_imm(b, nir_iand_imm(b, nir_ixor(b, s, err), 0x80000000u), 0);
   nir_def *err_pulls_back =
      nir_iand(b, finite_exact,
               nir_iand(b, nir_fneu(b, err, nir_imm_float(b, 0.0f)), opp_sign));

   nir_def *res = nir_bcsel(b, nir_ior(b, rounded_up, err_pulls_back),
                            nir_iadd_imm(b, r, -1), r);
   return maybe_flush_fp16(b, res);
}

static bool
lower_fp16_rtz_alu(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->def.bit_size != 16)
      return false;

   const uint32_t saved_ctrl = b->fp_math_ctrl;
   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = nir_fp_no_fast_math;

   nir_def *res = NULL;
   switch (alu->op) {
   case nir_op_f2f16:
   case nir_op_f2fmp: {
      if (nir_src_bit_size(alu->src[0].src) != 32)
         break;
      nir_def *src = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      res = f2f16_rtz_from_f32(b, src);
      break;
   }

   case nir_op_i2f16:
   case nir_op_u2f16: {
      const unsigned src_bits = nir_src_bit_size(alu->src[0].src);
      if (src_bits != 16 && src_bits != 32)
         break;
      nir_def *src = nir_mov_alu(b, alu->src[0], alu->def.num_components);
      nir_def *f32;
      if (alu->op == nir_op_i2f16) {
         if (src_bits == 32) {
            src = nir_imin(b, nir_imax(b, src, nir_imm_int(b, -65536)),
                           nir_imm_int(b, 65536));
         }
         f32 = nir_i2f32(b, src);
      } else {
         if (src_bits == 32)
            src = nir_umin(b, src, nir_imm_int(b, 65536));
         f32 = nir_u2f32(b, src);
      }
      res = f2f16_rtz_from_f32(b, f32);
      break;
   }

   case nir_op_fmul: {
      nir_def *x = nir_f2f32(b, nir_mov_alu(b, alu->src[0], alu->def.num_components));
      nir_def *y = nir_f2f32(b, nir_mov_alu(b, alu->src[1], alu->def.num_components));
      res = f2f16_rtz_from_f32(b, nir_fmul(b, x, y));
      break;
   }

   case nir_op_fadd:
   case nir_op_fsub: {
      nir_def *x = nir_f2f32(b, nir_mov_alu(b, alu->src[0], alu->def.num_components));
      nir_def *y = nir_f2f32(b, nir_mov_alu(b, alu->src[1], alu->def.num_components));
      if (alu->op == nir_op_fsub)
         y = nir_fneg(b, y);
      res = f2f16_rtz_from_twosum(b, x, y);
      break;
   }

   case nir_op_ffma:
   case nir_op_ffma_weak: {
      nir_def *a = nir_f2f32(b, nir_mov_alu(b, alu->src[0], alu->def.num_components));
      nir_def *c = nir_f2f32(b, nir_mov_alu(b, alu->src[1], alu->def.num_components));
      nir_def *d = nir_f2f32(b, nir_mov_alu(b, alu->src[2], alu->def.num_components));
      res = f2f16_rtz_from_twosum(b, nir_fmul(b, a, c), d);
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
agx_nir_lower_fp16_rtz(nir_shader *nir)
{
   if (!nir_is_rounding_mode_rtz(nir->info.float_controls_execution_mode, 16))
      return false;

   return nir_shader_alu_pass(nir, lower_fp16_rtz_alu,
                              nir_metadata_block_index | nir_metadata_dominance,
                              NULL);
}
