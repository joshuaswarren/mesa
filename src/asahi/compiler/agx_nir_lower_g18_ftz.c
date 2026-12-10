/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * G18G preserves fp32 denormals in hardware. When a shader requests
 * DenormFlushToZero(32), flush fp32 denormals to zero (preserving sign,
 * ±0, normals, ±inf, and NaNs bit-for-bit) in software:
 *
 * - Flush fp32 inputs to float-consuming ALU instructions (preserving raw
 *   bits for loads, stores, selects, and bitcasts).
 * - Flush fp32 results of float-producing ALU instructions and non-sparse,
 *   non-texelFetch texture instructions.
 * - For fabs and fneg, flush the output instead of the input so backend
 *   modifier folding cannot bypass the flush.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/set.h"
#include "agx_nir.h"

static bool
fp32_type(nir_alu_type type, unsigned bit_size)
{
   return bit_size == 32 &&
          nir_alu_type_get_base_type(type) == nir_type_float;
}

static bool
is_texel_fetch(nir_texop op)
{
   switch (op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txf_ms_fb:
   case nir_texop_fragment_fetch_amd:
   case nir_texop_fragment_mask_fetch_amd:
      return true;
   default:
      return false;
   }
}

static bool
is_const_without_fp32_denorm(nir_def *def)
{
   if (nir_def_instr(def)->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(def));
   for (unsigned c = 0; c < lc->def.num_components; ++c) {
      uint32_t bits = lc->value[c].u32;
      if ((bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0)
         return false;
   }
   return true;
}

/* Flush fp32 denormals to zero preserving sign bit. (x & 0x7f800000) == 0
 * matches ±0 and ±denorm; masking with 0x80000000 turns ±denorm into ±0 while
 * leaving ±0, normals, ±inf, and NaNs (including payload bits) untouched. */
static nir_def *
flush_fp32(nir_builder *b, nir_def *x)
{
   if (nir_def_instr(x)->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(x));
      nir_const_value vals[NIR_MAX_VEC_COMPONENTS];
      bool changed = false;
      for (unsigned c = 0; c < lc->def.num_components; ++c) {
         uint32_t bits = lc->value[c].u32;
         if ((bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0) {
            bits &= 0x80000000u;
            changed = true;
         }
         vals[c] = nir_const_value_for_uint(bits, 32);
      }
      return changed ? nir_build_imm(b, lc->def.num_components, 32, vals) : x;
   }

   nir_def *exp_zero = nir_ieq_imm(b, nir_iand_imm(b, x, 0x7f800000u), 0);
   return nir_bcsel(b, exp_zero, nir_iand_imm(b, x, 0x80000000u), x);
}

static bool
already_flushed(struct set *flushed, nir_def *def)
{
   return (flushed && _mesa_set_search(flushed, def) != NULL) ||
          is_const_without_fp32_denorm(def);
}

static void
mark_flushed(struct set *flushed, nir_def *def)
{
   if (flushed)
      _mesa_set_add(flushed, def);
}

static bool
op_output_cannot_be_denorm_with_flushed_inputs(nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_b2f32:
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ftrunc:
   case nir_op_fround_even:
   case nir_op_fsign:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_f2fmp:
   case nir_op_unpack_half_2x16:
   case nir_op_fquantize2f16:
      return true;
   case nir_op_f2f32:
      return nir_src_bit_size(alu->src[0].src) <= 16;
   default:
      return false;
   }
}

static bool
agx_lower_g18_ftz_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct set *flushed = data;
   bool progress = false;

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const nir_op_info *info = &nir_op_infos[alu->op];

      /* For fabs/fneg we flush the output instead of the input: one flush
       * instead of two, and keeping the integer select after fabs/fneg stops
       * backend modifier folding from bypassing the flush. */
      const bool sign_op = alu->op == nir_op_fabs || alu->op == nir_op_fneg;

      if (!sign_op) {
         for (unsigned i = 0; i < info->num_inputs; ++i) {
            if (!fp32_type(info->input_types[i],
                           nir_src_bit_size(alu->src[i].src)))
               continue;
            if (already_flushed(flushed, alu->src[i].src.ssa))
               continue;

            b->cursor = nir_before_instr(&alu->instr);
            unsigned num_comp = nir_ssa_alu_instr_src_components(alu, i);
            nir_def *src = nir_mov_alu(b, alu->src[i], num_comp);
            nir_def *f = flush_fp32(b, src);
            nir_src_rewrite(&alu->src[i].src, f);
            for (unsigned c = 0; c < num_comp; ++c)
               alu->src[i].swizzle[c] = c;
            progress = true;
         }
      }

      if (!fp32_type(info->output_type, alu->def.bit_size))
         return progress;

      if (sign_op && already_flushed(flushed, alu->src[0].src.ssa)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      if (!sign_op && op_output_cannot_be_denorm_with_flushed_inputs(alu)) {
         mark_flushed(flushed, &alu->def);
         return progress;
      }

      b->cursor = nir_after_instr(&alu->instr);
      nir_def *res = flush_fp32(b, &alu->def);
      mark_flushed(flushed, res);
      nir_def_rewrite_uses_after(&alu->def, res);
      return true;
   }

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (tex->is_sparse || is_texel_fetch(tex->op))
         return false;
      if (nir_alu_type_get_type_size(tex->dest_type) == tex->def.bit_size &&
          fp32_type(tex->dest_type, tex->def.bit_size)) {
         b->cursor = nir_after_instr(&tex->instr);
         nir_def *res = flush_fp32(b, &tex->def);
         mark_flushed(flushed, res);
         nir_def_rewrite_uses_after(&tex->def, res);
         return true;
      }
      return false;
   }

   return false;
}

bool
agx_nir_lower_g18_ftz(nir_shader *nir)
{
   struct set *flushed = _mesa_pointer_set_create(NULL);
   bool progress = nir_shader_instructions_pass(
      nir, agx_lower_g18_ftz_instr,
      nir_metadata_block_index | nir_metadata_dominance, flushed);
   if (flushed)
      _mesa_set_destroy(flushed, NULL);
   return progress;
}
