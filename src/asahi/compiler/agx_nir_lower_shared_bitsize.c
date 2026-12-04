/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "agx_compiler.h"
#include "agx_nir.h"
#include <stdlib.h>

static nir_def *divide_exact(nir_builder *b, nir_scalar s, unsigned shift,
                             unsigned depth);

/* Local memory instructions require 16-bit offsets, so we add conversions. */
static bool
pass(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_is_shared_access(intr))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *address = offset->ssa;

   /* AGX3 ldtg/sttg register indices count scalar elements, while AGX2's
    * local-memory base remains byte addressed. Keep atomics on their separate
    * byte-addressed encoding and convert only ordinary loads/stores. */
   const bool element_indices = *(const bool *)data;
   if (element_indices &&
       (intr->intrinsic == nir_intrinsic_load_shared ||
        intr->intrinsic == nir_intrinsic_store_shared)) {
      const unsigned bit_size =
         intr->intrinsic == nir_intrinsic_load_shared
            ? intr->def.bit_size
            : nir_src_bit_size(intr->src[0]);
      const unsigned shift = util_logbase2(bit_size / 8);
      /* Divide the byte arithmetic itself where that is exact, so a scaled
       * thread index becomes an element index without a shift per access. */
      nir_def *elements =
         shift ? divide_exact(b, nir_get_scalar(address, 0), shift, 4) : NULL;
      address = elements ? elements : nir_ushr_imm(b, address, shift);
   }

   if (address->bit_size != 16)
      address = nir_u2u16(b, address);

   if (address == offset->ssa)
      return false;

   nir_src_rewrite(offset, address);
   return true;
}

bool
agx_nir_lower_shared_bitsize(nir_shader *shader, bool element_indices)
{
   return nir_shader_intrinsics_pass(shader, pass, nir_metadata_control_flow,
                                     &element_indices);
}

/*
 * Divide `s` by 2^shift exactly, or return NULL when that cannot be done
 * without a shift instruction.  Every rewrite here is exact for every value of
 * the input: a constant divides only when it has no low bits, a left shift only
 * when it shifts at least as far, a multiply only when its constant factor is a
 * multiple of the divisor.  This is the fold nir_opt_algebraic would perform
 * had the conversion run before it -- doing it here keeps the pass usable after
 * the optimizer, where `ushr(ishl(a, 2), 2)` is instead rewritten into a mixed
 * width `iand` that the AGX3 encoder has no form for.
 */
static nir_def *
divide_exact(nir_builder *b, nir_scalar s, unsigned shift, unsigned depth)
{
   const uint64_t mask = (UINT64_C(1) << shift) - 1;

   if (nir_scalar_is_const(s)) {
      const uint64_t c = nir_scalar_as_uint(s);
      if (c & mask)
         return NULL;
      return nir_imm_intN_t(b, c >> shift, s.def->bit_size);
   }

   if (depth == 0 || !nir_scalar_is_alu(s))
      return NULL;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_ishl: {
      const nir_scalar amount = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(amount))
         return NULL;
      const uint64_t k = nir_scalar_as_uint(amount);
      if (k < shift)
         return NULL;
      const nir_scalar value = nir_scalar_chase_alu_src(s, 0);
      nir_def *kept = nir_channel(b, value.def, value.comp);
      return k == shift ? kept : nir_ishl_imm(b, kept, k - shift);
   }

   case nir_op_amul:
   case nir_op_imul: {
      for (unsigned i = 0; i < 2; ++i) {
         const nir_scalar factor = nir_scalar_chase_alu_src(s, i);
         if (!nir_scalar_is_const(factor))
            continue;
         const uint64_t f = nir_scalar_as_uint(factor);
         if (f & mask)
            return NULL;
         const nir_scalar value = nir_scalar_chase_alu_src(s, 1 - i);
         return nir_imul_imm(b, nir_channel(b, value.def, value.comp),
                             f >> shift);
      }
      return NULL;
   }

   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx: {
      /* (src0 * src1) +/- (src2 << src3): the shifted term divides when it
       * shifts at least as far, the product when either factor is a constant
       * multiple of the divisor (or zero). */
      const nir_scalar amount = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(amount))
         return NULL;
      const uint64_t k = nir_scalar_as_uint(amount);
      if (k < shift)
         return NULL;
      nir_scalar factor[2] = {nir_scalar_chase_alu_src(s, 0),
                              nir_scalar_chase_alu_src(s, 1)};
      nir_def *f[2] = {nir_channel(b, factor[0].def, factor[0].comp),
                       nir_channel(b, factor[1].def, factor[1].comp)};
      bool divided = false;
      for (unsigned i = 0; i < 2 && !divided; ++i) {
         if (!nir_scalar_is_const(factor[i]))
            continue;
         const uint64_t c = nir_scalar_as_uint(factor[i]);
         if (c & mask)
            continue;
         f[i] = nir_imm_intN_t(b, c >> shift, s.def->bit_size);
         divided = true;
      }
      if (!divided)
         return NULL;
      const nir_scalar value = nir_scalar_chase_alu_src(s, 2);
      nir_def *v = nir_channel(b, value.def, value.comp);
      nir_def *k_s = nir_imm_int(b, k - shift);
      return nir_scalar_alu_op(s) == nir_op_imadshl_agx
                ? nir_imadshl_agx(b, f[0], f[1], v, k_s)
                : nir_imsubshl_agx(b, f[0], f[1], v, k_s);
   }

   case nir_op_iadd: {
      nir_def *x =
         divide_exact(b, nir_scalar_chase_alu_src(s, 0), shift, depth - 1);
      if (!x)
         return NULL;
      nir_def *y =
         divide_exact(b, nir_scalar_chase_alu_src(s, 1), shift, depth - 1);
      return y ? nir_iadd(b, x, y) : NULL;
   }

   default:
      return NULL;
   }
}

/*
 * AGX3 ldtg/sttg address threadgroup memory as
 *
 *    base + (index << shift) + byte_offset
 *
 * where `shift` is the access width -- agx3_translate_local() sets
 * shift = width (agx3_pack_binary.c), grounded against Apple's own output.
 * The index register
 * therefore counts *scalar elements*, while NIR's shared offsets count bytes.
 * AGX2's local-memory base stays byte addressed and AGX3 threadgroup atomics
 * keep their own byte-addressed immediate field (agx_local_atomic_base), so
 * only ordinary AGX3 loads and stores convert.
 *
 * Getting this wrong is silent: the instruction encodes either way and the
 * hardware simply strides four times too far for a 32-bit element, so a kernel
 * can only use the first quarter of its threadgroup block.  That is what every
 * internal (libagx) kernel did on G17P, because the conversion used to live
 * behind agx_preprocess_nir_g17p() and asahi_clc -- which preprocesses one
 * shader for g13g, g13x and g17p at once -- cannot call it.
 */
static bool
element_index(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   const unsigned bit_size = intr->intrinsic == nir_intrinsic_load_shared
                                ? intr->def.bit_size
                                : nir_src_bit_size(intr->src[0]);
   const unsigned shift = util_logbase2(bit_size / 8);
   if (shift == 0)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   nir_def *address = offset->ssa;

   b->cursor = nir_before_instr(&intr->instr);

   /* agx_nir_lower_shared_bitsize() may already have narrowed the byte offset
    * to 16 bits.  Divide the value it was narrowed from, so the arithmetic
    * that produced the byte offset stays visible and the narrowing is applied
    * to the element index, exactly as when this conversion runs first. */
   nir_scalar narrow = nir_scalar_resolved(address, 0);
   if (nir_scalar_is_alu(narrow) && nir_scalar_alu_op(narrow) == nir_op_u2u16) {
      const nir_scalar wide = nir_scalar_chase_alu_src(narrow, 0);
      nir_def *elements = divide_exact(b, wide, shift, 4);
      if (!elements) {
         elements =
            nir_ushr_imm(b, nir_channel(b, wide.def, wide.comp), shift);
      }
      nir_src_rewrite(offset, nir_u2u16(b, elements));
      return true;
   }

   nir_def *elements = divide_exact(b, narrow, shift, 4);
   nir_src_rewrite(offset, elements ? elements
                                    : nir_ushr_imm(b, address, shift));
   return true;
}

bool
agx_nir_lower_shared_element_index(nir_shader *shader)
{
   /* Records that the conversion is now owned, so the backstop in
    * agx_compile_shader_nir() does not apply it a second time. */
   shader->info.shared_element_index_agx = true;
   return nir_shader_intrinsics_pass(shader, element_index,
                                     nir_metadata_control_flow, NULL);
}

struct scaled_term {
   nir_scalar base;
   uint32_t scale;
};

static bool
add_scaled_term(struct scaled_term *terms, unsigned *count, nir_scalar base,
                uint32_t scale)
{
   if (scale == 0)
      return true;
   for (unsigned i = 0; i < *count; ++i) {
      if (terms[i].base.def == base.def && terms[i].base.comp == base.comp) {
         terms[i].scale += scale;
         if (terms[i].scale == 0) {
            for (unsigned j = i + 1; j < *count; ++j)
               terms[j - 1] = terms[j];
            (*count)--;
         }
         return true;
      }
   }
   if (*count == 4)
      return false;
   terms[(*count)++] = (struct scaled_term){.base = base, .scale = scale};
   return true;
}

/* Flatten a 32-bit iadd tree into at most four non-constant terms and the sum
 * of its constants. */
static bool
gather_sum(nir_scalar s, unsigned depth, nir_scalar *terms, unsigned *count,
           uint64_t *constant, bool limit_u16)
{
   if (nir_scalar_is_const(s)) {
      *constant += nir_scalar_as_uint(s);
      return !limit_u16 || *constant <= UINT16_MAX;
   }
   if (depth && nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_iadd) {
      return gather_sum(nir_scalar_chase_alu_src(s, 0), depth - 1, terms, count,
                        constant, limit_u16) &&
             gather_sum(nir_scalar_chase_alu_src(s, 1), depth - 1, terms, count,
                        constant, limit_u16);
   }
   if (*count == 4)
      return false;
   terms[(*count)++] = s;
   return true;
}

/* Flatten a 32-bit affine index tree into at most four scaled non-constant
 * terms and a modular constant offset. */
static bool
gather_affine_sum(nir_scalar s, uint32_t mult, unsigned depth,
                  struct scaled_term *terms, unsigned *count,
                  uint64_t *constant)
{
   if (mult == 0)
      return true;
   if (nir_scalar_is_const(s)) {
      const uint64_t c = nir_scalar_as_uint(s);
      *constant = (uint32_t)(*constant + (uint32_t)(c * (uint64_t)mult));
      return true;
   }
   if (depth && nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         return gather_affine_sum(nir_scalar_chase_alu_src(s, 0), mult,
                                  depth - 1, terms, count, constant) &&
                gather_affine_sum(nir_scalar_chase_alu_src(s, 1), mult,
                                  depth - 1, terms, count, constant);
      }
      struct scaled_term saved_terms[4];
      memcpy(saved_terms, terms, *count * sizeof(saved_terms[0]));
      const unsigned saved_count = *count;
      const uint64_t saved_const = *constant;
      bool ok = false;
      bool merged_self = false;
      switch (op) {
      case nir_op_isub:
         ok = gather_affine_sum(nir_scalar_chase_alu_src(s, 0), mult,
                                depth - 1, terms, count, constant) &&
              gather_affine_sum(nir_scalar_chase_alu_src(s, 1),
                                (uint32_t)-(int32_t)mult, depth - 1, terms,
                                count, constant);
         break;
      case nir_op_ishl: {
         const nir_scalar amt = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(amt) && nir_scalar_as_uint(amt) < 32) {
            const unsigned k = nir_scalar_as_uint(amt);
            ok = gather_affine_sum(nir_scalar_chase_alu_src(s, 0), mult << k,
                                   depth - 1, terms, count, constant);
         }
         break;
      }
      case nir_op_imul:
      case nir_op_amul: {
         const nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         const nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(s0)) {
            ok = gather_affine_sum(s1, mult * (uint32_t)nir_scalar_as_uint(s0),
                                   depth - 1, terms, count, constant);
         } else if (nir_scalar_is_const(s1)) {
            ok = gather_affine_sum(s0, mult * (uint32_t)nir_scalar_as_uint(s1),
                                   depth - 1, terms, count, constant);
         }
         break;
      }
      case nir_op_imadshl_agx:
      case nir_op_imsubshl_agx: {
         const nir_scalar amt = nir_scalar_chase_alu_src(s, 3);
         if (nir_scalar_is_const(amt) && nir_scalar_as_uint(amt) < 32) {
            const nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
            const nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
            const nir_scalar s2 = nir_scalar_chase_alu_src(s, 2);
            const unsigned k = nir_scalar_as_uint(amt);
            const uint32_t s2_mult =
               op == nir_op_imsubshl_agx ? (uint32_t)-(int32_t)(mult << k)
                                         : (mult << k);
            if (nir_scalar_is_const(s0)) {
               const bool prod_var =
                  !nir_scalar_is_const(s1) && nir_scalar_as_uint(s0) != 0;
               ok = gather_affine_sum(s1,
                                      mult * (uint32_t)nir_scalar_as_uint(s0),
                                      depth - 1, terms, count, constant) &&
                    gather_affine_sum(s2, s2_mult, depth - 1, terms, count,
                                      constant);
               merged_self = prod_var && !nir_scalar_is_const(s2) &&
                             *count == saved_count + 1;
            } else if (nir_scalar_is_const(s1)) {
               const bool prod_var =
                  !nir_scalar_is_const(s0) && nir_scalar_as_uint(s1) != 0;
               ok = gather_affine_sum(s0,
                                      mult * (uint32_t)nir_scalar_as_uint(s1),
                                      depth - 1, terms, count, constant) &&
                    gather_affine_sum(s2, s2_mult, depth - 1, terms, count,
                                      constant);
               merged_self = prod_var && !nir_scalar_is_const(s2) &&
                             *count == saved_count + 1;
            }
         }
         break;
      }
      default:
         break;
      }
      /* Accept decomposition only if it extracted a constant, merged with
       * an existing term, or combined two variable operands of one
       * imadshl_agx into a single scaled term (e.g. x*1 + (x<<1) -> 3*x).
       * Otherwise keep the op opaque so already-computed scaled values
       * (e.g. imul(y, stride)) are reused directly without duplication. */
      if (ok &&
          (*constant != saved_const || *count <= saved_count || merged_self))
         return true;
      memcpy(terms, saved_terms, saved_count * sizeof(saved_terms[0]));
      *count = saved_count;
      *constant = saved_const;
   }
   return add_scaled_term(terms, count, s, mult);
}

/* nir_unsigned_upper_bound() with the AGX address multiply-add understood:
 * (src0 * src1) + (src2 << src3), bounded termwise across bitwise/shift/add
 * ops that may wrap imadshl_agx after AGX algebraic lowering. */
static uint64_t
term_upper_bound(nir_shader *shader, struct hash_table *ranges, nir_scalar s,
                 unsigned depth)
{
   if (depth && nir_scalar_is_alu(s)) {
      switch (nir_scalar_alu_op(s)) {
      case nir_op_imadshl_agx: {
         const nir_scalar amount = nir_scalar_chase_alu_src(s, 3);
         if (!nir_scalar_is_const(amount) || nir_scalar_as_uint(amount) > 31)
            return UINT32_MAX;
         const uint64_t x =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         const uint64_t y =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         const uint64_t z =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 2), depth - 1);
         const unsigned k = nir_scalar_as_uint(amount);
         if ((x && y > UINT32_MAX / x) || z > (UINT32_MAX >> k))
            return UINT32_MAX;
         return MIN2(x * y + (z << k), UINT32_MAX);
      }
      case nir_op_ior: {
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         const uint64_t b =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         const uint64_t u = a | b;
         if (!u)
            return 0;
         const unsigned bits = util_last_bit64(u);
         return bits >= 32 ? UINT32_MAX : (UINT64_C(1) << bits) - 1;
      }
      case nir_op_iand: {
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         const uint64_t b =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         return MIN2(a, b);
      }
      case nir_op_ishl: {
         const nir_scalar amount = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(amount) || nir_scalar_as_uint(amount) > 31)
            return UINT32_MAX;
         const unsigned k = nir_scalar_as_uint(amount);
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         return a > (UINT32_MAX >> k) ? UINT32_MAX : (a << k);
      }
      case nir_op_ushr: {
         const nir_scalar amount = nir_scalar_chase_alu_src(s, 1);
         if (!nir_scalar_is_const(amount) || nir_scalar_as_uint(amount) > 31)
            return UINT32_MAX;
         const unsigned k = nir_scalar_as_uint(amount);
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         return a >> k;
      }
      case nir_op_ubitfield_extract: {
         const nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
         if (!nir_scalar_is_const(bits))
            return UINT32_MAX;
         const uint64_t width = nir_scalar_as_uint(bits);
         return width >= 32 ? UINT32_MAX : (UINT64_C(1) << width) - 1;
      }
      case nir_op_imul:
      case nir_op_amul: {
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         const uint64_t b =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         return (a && b > UINT32_MAX / a) ? UINT32_MAX : (a * b);
      }
      case nir_op_iadd: {
         const uint64_t a =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
         const uint64_t b =
            term_upper_bound(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
         return (a > UINT32_MAX - b) ? UINT32_MAX : (a + b);
      }
      default:
         break;
      }
   }
   return nir_unsigned_upper_bound(shader, ranges, s);
}

static int
compare_scalars(const void *a, const void *b)
{
   const nir_scalar *x = a, *y = b;
   if (x->def->index != y->def->index)
      return x->def->index < y->def->index ? -1 : 1;
   return (int)x->comp - (int)y->comp;
}

static int
compare_scaled_terms(const void *a, const void *b)
{
   const struct scaled_term *x = a, *y = b;
   if (x->base.def->index != y->base.def->index)
      return x->base.def->index < y->base.def->index ? -1 : 1;
   if (x->base.comp != y->base.comp)
      return (int)x->base.comp - (int)y->base.comp;
   if (x->scale != y->scale)
      return x->scale < y->scale ? -1 : 1;
   return 0;
}

/* Factor an aligned byte displacement out of a shared address. Stencil taps
 * such as (row + C) + col can then share the same narrowed register base.
 * Moving C across u2u16 is valid only if the original sum cannot wrap. */
static bool
fold_g13x_shared_offset(nir_builder *b, nir_intrinsic_instr *intr, void *ranges)
{
   if ((intr->intrinsic != nir_intrinsic_load_shared &&
        intr->intrinsic != nir_intrinsic_store_shared) ||
       nir_intrinsic_base(intr) != 0)
      return false;

   unsigned bits = intr->intrinsic == nir_intrinsic_load_shared
                      ? intr->def.bit_size : nir_src_bit_size(intr->src[0]);
   const bool widen_16x2 =
      intr->intrinsic == nir_intrinsic_load_shared && bits == 16 &&
      intr->def.num_components == 2 && nir_intrinsic_align_mul(intr) >= 4 &&
      nir_intrinsic_align_offset(intr) == 0;
   nir_src *offset = nir_get_io_offset_src(intr);
   if ((bits != 32 && !widen_16x2) || nir_src_bit_size(*offset) != 16)
      return false;

   nir_scalar sum = nir_scalar_resolved(offset->ssa, 0);
   bool can_fold = true;
   if (!nir_scalar_is_const(sum)) {
      if (!nir_scalar_is_alu(sum) || nir_scalar_alu_op(sum) != nir_op_u2u16) {
         can_fold = false;
      } else {
         sum = nir_scalar_chase_alu_src(sum, 0);
         if (sum.def->bit_size != 32 || !nir_scalar_is_alu(sum) ||
             nir_scalar_alu_op(sum) != nir_op_iadd)
            can_fold = false;
      }
   }

   nir_scalar terms[4];
   unsigned count = 0;
   uint64_t add = 0;
   if (!can_fold || !gather_sum(sum, 3, terms, &count, &add, true) || !add ||
       add % G13X_I32_SHARED_INDEX_UNIT_B) {
      if (!widen_16x2)
         return false;
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *word = nir_load_shared(
         b, 1, 32, offset->ssa, .base = 0,
         .align_mul = nir_intrinsic_align_mul(intr), .align_offset = 0,
         .access = nir_intrinsic_access(intr));
      nir_def *pair = nir_vec2(b, nir_unpack_32_2x16_split_x(b, word),
                               nir_unpack_32_2x16_split_y(b, word));
      nir_def_replace(&intr->def, pair);
      return true;
   }

   uint64_t bound = add;
   for (unsigned t = 0; t < count; ++t)
      bound += term_upper_bound(b->shader, ranges, terms[t], 5);
   if (bound > UINT16_MAX)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base;
   if (count) {
      qsort(terms, count, sizeof(terms[0]), compare_scalars);
      base = nir_mov_scalar(b, terms[0]);
      for (unsigned t = 1; t < count; ++t)
         base = nir_iadd(b, base, nir_mov_scalar(b, terms[t]));
      base = nir_u2u16(b, base);
   } else {
      base = nir_imm_intN_t(b, 0, 16);
   }

   if (widen_16x2) {
      nir_def *word = nir_load_shared(
         b, 1, 32, base, .base = add,
         .align_mul = nir_intrinsic_align_mul(intr), .align_offset = 0,
         .access = nir_intrinsic_access(intr));
      nir_def *pair = nir_vec2(b, nir_unpack_32_2x16_split_x(b, word),
                               nir_unpack_32_2x16_split_y(b, word));
      nir_def_replace(&intr->def, pair);
      return true;
   }

   nir_src_rewrite(offset, base);
   nir_intrinsic_set_base(intr, add);
   return true;
}

bool
agx_nir_opt_g13x_shared_offsets(nir_shader *shader)
{
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   bool progress = nir_shader_intrinsics_pass(shader, fold_g13x_shared_offset,
                                              nir_metadata_control_flow, ranges);
   _mesa_hash_table_destroy(ranges, NULL);
   return progress;
}

struct elem_candidate {
   nir_intrinsic_instr *intr;
   nir_instr *u2u16_instr;
   nir_block *block;
   unsigned segment;
   nir_scalar sum;
   struct scaled_term terms[4];
   unsigned count;
   uint64_t elements;
   uint64_t e_hi;
   unsigned e_lo;
   unsigned shift;
   unsigned base;
   bool bounded;
   bool split_ok;
   bool rewritten;
};

static bool
same_terms(const struct elem_candidate *a, const struct elem_candidate *b)
{
   if (a->count != b->count)
      return false;
   for (unsigned t = 0; t < a->count; ++t) {
      if (a->terms[t].base.def != b->terms[t].base.def ||
          a->terms[t].base.comp != b->terms[t].base.comp ||
          a->terms[t].scale != b->terms[t].scale)
         return false;
   }
   return true;
}

static nir_def *
emit_scaled_term(nir_builder *b, struct scaled_term term)
{
   nir_def *v = nir_mov_scalar(b, term.base);
   if (term.scale == 1)
      return v;
   if (util_is_power_of_two_nonzero(term.scale))
      return nir_ishl_imm(b, v, ffs(term.scale) - 1);
   if (term.scale == 3)
      return nir_imadshl_agx(b, v, nir_imm_int(b, 1), v, nir_imm_int(b, 1));
   return nir_imul_imm(b, v, term.scale);
}

static nir_def *
emit_affine_expr(nir_builder *b, const struct scaled_term *terms,
                 unsigned count, uint32_t anchor_c)
{
   if (count == 1 && terms[0].scale > 1 && anchor_c > 0) {
      nir_def *v = nir_mov_scalar(b, terms[0].base);
      return nir_imadshl_agx(b, v, nir_imm_int(b, terms[0].scale),
                             nir_imm_int(b, anchor_c), nir_imm_int(b, 0));
   }

   /* Prefer starting with a term that cannot fold as the shifted addend of
    * imadshl_agx (non-power-of-two or shift > 4) so small power-of-two terms
    * ({2, 4, 8, 16}) stay available to fuse into imadshl_agx(acc, 1, base, k). */
   unsigned first = 0;
   for (unsigned t = 0; t < count; ++t) {
      const uint32_t sc = terms[t].scale;
      const bool small_pow2 =
         sc > 1 && util_is_power_of_two_nonzero(sc) && ffs(sc) - 1 <= 4;
      if (sc > 1 && !small_pow2) {
         first = t;
         break;
      }
   }
   if (anchor_c > 0 && terms[first].scale == 1) {
      for (unsigned t = 0; t < count; ++t) {
         if (terms[t].scale > 1) {
            first = t;
            break;
         }
      }
   }

   nir_def *variable;
   if (anchor_c > 0 && terms[first].scale > 1) {
      variable = nir_imadshl_agx(b, nir_mov_scalar(b, terms[first].base),
                                 nir_imm_int(b, terms[first].scale),
                                 nir_imm_int(b, anchor_c), nir_imm_int(b, 0));
      anchor_c = 0;
   } else {
      variable = emit_scaled_term(b, terms[first]);
   }

   for (unsigned t = 0; t < count; ++t) {
      if (t == first)
         continue;
      const uint32_t sc = terms[t].scale;
      if (sc > 1 && util_is_power_of_two_nonzero(sc) && ffs(sc) - 1 <= 4) {
         variable = nir_imadshl_agx(b, variable, nir_imm_int(b, 1),
                                    nir_mov_scalar(b, terms[t].base),
                                    nir_imm_int(b, ffs(sc) - 1));
      } else {
         variable = nir_iadd(b, variable, emit_scaled_term(b, terms[t]));
      }
   }
   if (anchor_c > 0)
      variable = nir_iadd_imm(b, variable, anchor_c);
   return variable;
}

static bool
expr_matches_canonical(nir_scalar sum, const struct scaled_term *terms,
                       unsigned count, uint32_t anchor_c)
{
   if (count == 1) {
      if (terms[0].scale == 1) {
         if (anchor_c == 0)
            return sum.def == terms[0].base.def &&
                   sum.comp == terms[0].base.comp;
         if (!nir_scalar_is_alu(sum) || nir_scalar_alu_op(sum) != nir_op_iadd)
            return false;
         const nir_scalar s0 = nir_scalar_chase_alu_src(sum, 0);
         const nir_scalar s1 = nir_scalar_chase_alu_src(sum, 1);
         return s0.def == terms[0].base.def && s0.comp == terms[0].base.comp &&
                nir_scalar_is_const(s1) &&
                nir_scalar_as_uint(s1) == anchor_c;
      }
      if (anchor_c > 0) {
         if (!nir_scalar_is_alu(sum) ||
             nir_scalar_alu_op(sum) != nir_op_imadshl_agx)
            return false;
         const nir_scalar s0 = nir_scalar_chase_alu_src(sum, 0);
         const nir_scalar s1 = nir_scalar_chase_alu_src(sum, 1);
         const nir_scalar s2 = nir_scalar_chase_alu_src(sum, 2);
         const nir_scalar s3 = nir_scalar_chase_alu_src(sum, 3);
         return s0.def == terms[0].base.def && s0.comp == terms[0].base.comp &&
                nir_scalar_is_const(s1) &&
                nir_scalar_as_uint(s1) == terms[0].scale &&
                nir_scalar_is_const(s2) &&
                nir_scalar_as_uint(s2) == anchor_c &&
                nir_scalar_is_const(s3) && nir_scalar_as_uint(s3) == 0;
      }
      return false;
   }
   if (count != 2 || anchor_c != 0 || terms[0].scale != 1 ||
       terms[1].scale != 1 || !nir_scalar_is_alu(sum) ||
       nir_scalar_alu_op(sum) != nir_op_iadd)
      return false;
   nir_scalar s0 = nir_scalar_chase_alu_src(sum, 0);
   nir_scalar s1 = nir_scalar_chase_alu_src(sum, 1);
   return s0.def == terms[0].base.def && s0.comp == terms[0].base.comp &&
          s1.def == terms[1].base.def && s1.comp == terms[1].base.comp;
}

static bool
analyze_elem_candidate(nir_shader *shader, struct hash_table *ranges,
                       nir_block *block, unsigned segment,
                       nir_intrinsic_instr *intr,
                       struct elem_candidate *out)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   const unsigned bits = intr->intrinsic == nir_intrinsic_load_shared
                            ? intr->def.bit_size
                            : nir_src_bit_size(intr->src[0]);
   if (bits != 16 && bits != 32)
      return false;

   const unsigned shift = util_logbase2(bits / 8);
   nir_src *offset = nir_get_io_offset_src(intr);
   nir_scalar s = nir_scalar_resolved(offset->ssa, 0);
   if (s.def->bit_size != 16 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_u2u16)
      return false;

   nir_instr *u2u16_instr = nir_def_instr(s.def);
   s = nir_scalar_chase_alu_src(s, 0);
   const unsigned base = nir_intrinsic_base(intr);
   const bool small_shared =
      shader->info.shared_size > 0 && shader->info.shared_size <= 32768;
   if (base > 255 || s.def->bit_size != 32)
      return false;

   const bool is_affine =
      nir_scalar_is_alu(s) &&
      (nir_scalar_alu_op(s) == nir_op_iadd ||
       nir_scalar_alu_op(s) == nir_op_isub ||
       nir_scalar_alu_op(s) == nir_op_ishl ||
       nir_scalar_alu_op(s) == nir_op_imul ||
       nir_scalar_alu_op(s) == nir_op_amul ||
       nir_scalar_alu_op(s) == nir_op_imadshl_agx ||
       nir_scalar_alu_op(s) == nir_op_imsubshl_agx);
   if (!is_affine && !small_shared)
      return false;

   unsigned count = 0;
   uint64_t elements = 0;
   if (!gather_affine_sum(s, 1, 5, out->terms, &count, &elements) || !count)
      return false;

   const unsigned max_lo = (255u - base) >> shift;
   uint64_t e_hi = 0;
   unsigned e_lo = 0;
   bool bounded = false;
   bool split_ok = true;
   if (is_affine && elements <= UINT16_MAX) {
      if (elements <= max_lo) {
         e_lo = elements;
      } else {
         const unsigned chunk = 256u >> shift;
         e_hi = (elements / chunk) * chunk;
         e_lo = elements - e_hi;
         if (e_lo > max_lo)
            split_ok = false;
      }
      uint64_t bound = 0;
      bool terms_ok = true;
      for (unsigned t = 0; t < count; ++t) {
         if (out->terms[t].scale > UINT16_MAX) {
            terms_ok = false;
            break;
         }
         const uint64_t ub =
            term_upper_bound(shader, ranges, out->terms[t].base, 5);
         if (ub > UINT16_MAX ||
             (uint64_t)out->terms[t].scale * ub > UINT16_MAX) {
            terms_ok = false;
            break;
         }
         bound += (uint64_t)out->terms[t].scale * ub;
      }
      bounded = terms_ok && bound <= UINT16_MAX - elements;
   } else {
      split_ok = false;
   }

   if (!bounded && !small_shared)
      return false;

   qsort(out->terms, count, sizeof(out->terms[0]), compare_scaled_terms);
   out->intr = intr;
   out->u2u16_instr = u2u16_instr;
   out->block = block;
   out->segment = segment;
   out->sum = s;
   out->count = count;
   out->elements = elements;
   out->e_hi = e_hi;
   out->e_lo = e_lo;
   out->shift = shift;
   out->base = base;
   out->bounded = bounded;
   out->split_ok = split_ok;
   out->rewritten = false;
   return true;
}

/* Element-index lowering leaves byte additions beneath the shift/narrowing:
 * u2u16((byte_address + constant) >> log2(element_size)).  Extract a small,
 * aligned constant into LDTG/STTG's byte offset.  Both the source addition and
 * the narrowed element index must be proven not to wrap: moving an add across
 * either wrap would change the accessed address. */
static bool
fold_shifted_byte_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   const unsigned bits = intr->intrinsic == nir_intrinsic_load_shared
                            ? intr->def.bit_size
                            : nir_src_bit_size(intr->src[0]);
   if (bits != 16 && bits != 32)
      return false;
   const unsigned shift = util_logbase2(bits / 8);
   nir_src *offset = nir_get_io_offset_src(intr);
   nir_scalar s = nir_scalar_resolved(offset->ssa, 0);
   if (s.def->bit_size != 16 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_u2u16)
      return false;
   nir_instr *u2u16_instr = nir_def_instr(s.def);
   s = nir_scalar_chase_alu_src(s, 0);
   const unsigned base = nir_intrinsic_base(intr);
   if (base > 255)
      return false;

   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_ushr)
      return false;
   nir_scalar amount = nir_scalar_chase_alu_src(s, 1);
   if (!nir_scalar_is_const(amount) || nir_scalar_as_uint(amount) != shift)
      return false;
   s = nir_scalar_chase_alu_src(s, 0);
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_iadd)
      return false;

   for (unsigned c = 0; c < 2; ++c) {
      nir_scalar constant = nir_scalar_chase_alu_src(s, c);
      if (!nir_scalar_is_const(constant))
         continue;
      const uint32_t add = nir_scalar_as_uint(constant);
      if (!add || add > 255 - base || (add & ((1u << shift) - 1)))
         continue;
      nir_scalar variable = nir_scalar_chase_alu_src(s, 1 - c);
      const uint32_t limit = ((UINT32_C(1) << (16 + shift)) - 1) - add;
      if (nir_unsigned_upper_bound(b->shader, data, variable) > limit)
         continue;

      b->cursor = nir_before_instr(u2u16_instr);
      nir_def *index = nir_ushr_imm(b, nir_mov_scalar(b, variable), shift);
      nir_src_rewrite(offset, nir_u2u16(b, index));
      nir_intrinsic_set_base(intr, base + add);
      return true;
   }
   return false;
}

/* Fold exact-divided element index sums into LDTG/STTG's 8-bit byte offset.
 * For clusters of accesses sharing the same variable terms across multiple
 * 256-byte windows (such as strided vertical stencil taps), split
 * elements = e_hi + e_lo into a shared chunk base (V + e_hi) plus immediate
 * byte offset (e_lo << shift) so up to 256 / elem_size taps share one add. */
static bool
fold_elem_offsets_impl(nir_function_impl *impl, struct hash_table *ranges)
{
   struct util_dynarray cands;
   util_dynarray_init(&cands, NULL);

   nir_shader *shader = impl->function->shader;
   const bool small_shared =
      shader->info.shared_size > 0 && shader->info.shared_size <= 32768;

   nir_foreach_block(block, impl) {
      unsigned segment = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_terminate ||
             intr->intrinsic == nir_intrinsic_terminate_if ||
             intr->intrinsic == nir_intrinsic_demote ||
             intr->intrinsic == nir_intrinsic_demote_if) {
            segment++;
            continue;
         }
         struct elem_candidate cand;
         if (analyze_elem_candidate(shader, ranges, block, segment, intr,
                                    &cand))
            util_dynarray_append(&cands, cand);
      }
   }

   const unsigned num_cands =
      util_dynarray_num_elements(&cands, struct elem_candidate);
   if (!num_cands) {
      util_dynarray_fini(&cands);
      return false;
   }

   struct elem_candidate *arr = cands.data;
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   /* Cross-block greedy min-anchor windowing for bounded affine clusters:
    * every member is proven non-wrapping in 16 bits, so accesses across
    * control-flow blocks (e.g. unrolled stencil taps straddling a 256-byte
    * chunk boundary) can share one minimum anchor base whenever greedy
    * windowing needs fewer anchor bases than fixed chunking or avoids
    * per-block fragmentation in small_shared mode. */
   {
      bool *visited = calloc(num_cands, sizeof(bool));
      for (unsigned i = 0; i < num_cands; ++i) {
         if (visited[i] || !arr[i].bounded)
            continue;
         unsigned members[512];
         unsigned m = 0;
         for (unsigned j = i; j < num_cands && m < ARRAY_SIZE(members); ++j) {
            if (visited[j] || !arr[j].bounded)
               continue;
            if (arr[j].shift != arr[i].shift || !same_terms(&arr[i], &arr[j]))
               continue;
            visited[j] = true;
            members[m++] = j;
         }
         if (m < 2)
            continue;

         /* Insertion sort ascending by elements. */
         for (unsigned a = 1; a < m; ++a) {
            unsigned idx = members[a];
            uint64_t el = arr[idx].elements;
            unsigned k = a;
            while (k > 0 && arr[members[k - 1]].elements > el) {
               members[k] = members[k - 1];
               k--;
            }
            members[k] = idx;
         }

         /* Count greedy windows, fixed chunks, and distinct blocks. */
         unsigned greedy_windows = 0;
         for (unsigned start = 0; start < m;) {
            const uint64_t anchor_el = arr[members[start]].elements;
            unsigned end = start + 1;
            while (end < m) {
               const struct elem_candidate *cand = &arr[members[end]];
               const uint64_t delta = cand->elements - anchor_el;
               if (delta > 255u ||
                   cand->base + ((unsigned)delta << cand->shift) > 255u)
                  break;
               end++;
            }
            greedy_windows++;
            start = end;
         }

         unsigned fixed_chunks = 0;
         uint64_t seen_hi[512];
         unsigned seen_hi_count = 0;
         nir_block *seen_blocks[512];
         unsigned num_blocks = 0;
         for (unsigned k = 0; k < m; ++k) {
            const struct elem_candidate *cand = &arr[members[k]];
            bool blk_found = false;
            for (unsigned bi = 0; bi < num_blocks; ++bi) {
               if (seen_blocks[bi] == cand->block) {
                  blk_found = true;
                  break;
               }
            }
            if (!blk_found)
               seen_blocks[num_blocks++] = cand->block;

            if (!cand->split_ok) {
               fixed_chunks++;
               continue;
            }
            bool hi_found = false;
            for (unsigned hi = 0; hi < seen_hi_count; ++hi) {
               if (seen_hi[hi] == cand->e_hi) {
                  hi_found = true;
                  break;
               }
            }
            if (!hi_found) {
               seen_hi[seen_hi_count++] = cand->e_hi;
               fixed_chunks++;
            }
         }

         const uint64_t min_el = arr[members[0]].elements;
         const uint64_t max_el = arr[members[m - 1]].elements;
         const unsigned chunk_elems = 256u >> arr[i].shift;
         bool any_nonzero_base = false;
         for (unsigned k = 0; k < m; ++k)
            any_nonzero_base |= arr[members[k]].base != 0;
         const bool all_same_el = min_el == max_el;
         const bool already_canonical =
            all_same_el && any_nonzero_base && min_el >= chunk_elems &&
            expr_matches_canonical(arr[members[0]].sum, arr[members[0]].terms,
                                   arr[members[0]].count, (uint32_t)min_el);
         if (already_canonical) {
            for (unsigned k = 0; k < m; ++k)
               arr[members[k]].rewritten = true;
            continue;
         }

         const bool prefer_greedy =
            min_el > 0 && max_el >= chunk_elems &&
            (greedy_windows < fixed_chunks ||
             (num_blocks > 1 && small_shared && greedy_windows < num_blocks));
         if (!prefer_greedy)
            continue;

         for (unsigned start = 0; start < m;) {
            const struct elem_candidate *anchor = &arr[members[start]];
            const uint64_t anchor_el = anchor->elements;
            unsigned end = start + 1;
            while (end < m) {
               const struct elem_candidate *cand = &arr[members[end]];
               const uint64_t delta = cand->elements - anchor_el;
               if (delta > 255u ||
                   cand->base + ((unsigned)delta << cand->shift) > 255u)
                  break;
               end++;
            }
            if (end - start >= 2) {
               const uint32_t anchor_c = (uint32_t)anchor_el;
               for (unsigned k = start; k < end; ++k) {
                  struct elem_candidate *cand = &arr[members[k]];
                  const unsigned delta = (unsigned)(cand->elements - anchor_el);
                  cand->rewritten = true;
                  if (delta == 0 &&
                      expr_matches_canonical(cand->sum, cand->terms,
                                             cand->count, anchor_c))
                     continue;
                  b.cursor = nir_before_instr(cand->u2u16_instr);
                  nir_def *variable = emit_affine_expr(
                     &b, cand->terms, cand->count, anchor_c);
                  nir_src_rewrite(nir_get_io_offset_src(cand->intr),
                                  nir_u2u16(&b, variable));
                  if (delta > 0)
                     nir_intrinsic_set_base(cand->intr,
                                            cand->base + (delta << cand->shift));
                  progress = true;
               }
            }
            start = end;
         }
      }
      free(visited);
   }

   /* When shared memory fits in 32 KiB, every in-bounds 16/32-bit element
    * index is strictly below 2^14 (shift >= 1), so signed 16-bit deltas
    * between same-block accesses sharing the same variable terms are exact
    * and anchor + delta cannot wrap 16 bits. Greedily anchor each 256-byte
    * window at its lowest executed member so offsets fold into LDTG/STTG.base
    * even when variable terms include preamble uniforms or subgroup IDs. */
   if (small_shared) {
      bool *visited = calloc(num_cands, sizeof(bool));
      for (unsigned i = 0; i < num_cands; ++i) {
         if (visited[i] || arr[i].rewritten)
            continue;
         unsigned members[512];
         int rel[512];
         unsigned m = 0;
         for (unsigned j = i; j < num_cands && m < ARRAY_SIZE(members); ++j) {
            if (visited[j] || arr[j].rewritten)
               continue;
            if (arr[j].block != arr[i].block ||
                arr[j].segment != arr[i].segment ||
                arr[j].shift != arr[i].shift ||
                !same_terms(&arr[i], &arr[j]))
               continue;
            visited[j] = true;
            rel[m] = (int16_t)(uint16_t)(arr[j].elements - arr[i].elements);
            members[m++] = j;
         }
         if (m < 2)
            continue;

         /* Insertion sort by relative offset ascending. */
         for (unsigned a = 1; a < m; ++a) {
            int r = rel[a];
            unsigned idx = members[a];
            unsigned k = a;
            while (k > 0 && rel[k - 1] > r) {
               rel[k] = rel[k - 1];
               members[k] = members[k - 1];
               k--;
            }
            rel[k] = r;
            members[k] = idx;
         }

         const int max_span = (int)(32768u >> arr[i].shift);
         if (rel[m - 1] - rel[0] >= max_span)
            continue;

         unsigned start = 0;
         while (start < m) {
            struct elem_candidate *anchor = &arr[members[start]];
            const int anchor_rel = rel[start];
            unsigned end = start + 1;
            while (end < m) {
               struct elem_candidate *cand = &arr[members[end]];
               const unsigned delta = (unsigned)(rel[end] - anchor_rel);
               if (cand->base + (delta << cand->shift) > 255u)
                  break;
               end++;
            }
            if (end - start >= 2) {
               const uint32_t anchor_c = (uint16_t)anchor->elements;
               for (unsigned k = start; k < end; ++k) {
                  struct elem_candidate *cand = &arr[members[k]];
                  const unsigned delta = (unsigned)(rel[k] - anchor_rel);
                  cand->rewritten = true;
                  if (delta == 0 &&
                      expr_matches_canonical(cand->sum, cand->terms,
                                             cand->count, anchor_c))
                     continue;
                  b.cursor = nir_before_instr(cand->u2u16_instr);
                  nir_def *variable = emit_affine_expr(
                     &b, cand->terms, cand->count, anchor_c);
                  nir_src_rewrite(nir_get_io_offset_src(cand->intr),
                                  nir_u2u16(&b, variable));
                  if (delta > 0)
                     nir_intrinsic_set_base(cand->intr,
                                            cand->base + (delta << cand->shift));
                  progress = true;
               }
            }
            start = end;
         }
      }
      free(visited);
   }

   for (unsigned i = 0; i < num_cands; ++i) {
      const struct elem_candidate *c = &arr[i];
      if (!c->bounded || !c->split_ok || c->rewritten)
         continue;
      unsigned var_uses = 0;
      unsigned bucket_uses = 0;
      for (unsigned j = 0; j < num_cands; ++j) {
         if (!arr[j].bounded || !arr[j].split_ok || arr[j].rewritten ||
             !same_terms(c, &arr[j]))
            continue;
         var_uses++;
         if (c->e_hi == arr[j].e_hi)
            bucket_uses++;
      }

      bool all_unit_scale = true;
      for (unsigned t = 0; t < c->count; ++t)
         all_unit_scale &= c->terms[t].scale == 1;

      bool rewrite = false;
      if (c->e_hi == 0) {
         if (c->e_lo > 0)
            rewrite = true;
         else if (all_unit_scale && c->count > 1 && var_uses >= 2 &&
                  !expr_matches_canonical(c->sum, c->terms, c->count, 0))
            rewrite = true;
      } else if (bucket_uses >= 2) {
         rewrite = true;
      }

      if (!rewrite)
         continue;

      /* Emit at the original u2u16 so post-LICM runs keep loop-invariant
       * shared-memory bases hoisted outside loops. Every term in c->terms
       * dominates c->u2u16_instr, which dominates c->intr. */
      b.cursor = nir_before_instr(c->u2u16_instr);
      nir_def *variable =
         emit_affine_expr(&b, c->terms, c->count, (uint32_t)c->e_hi);
      nir_src_rewrite(nir_get_io_offset_src(c->intr), nir_u2u16(&b, variable));
      if (c->e_lo > 0)
         nir_intrinsic_set_base(c->intr, c->base + (c->e_lo << c->shift));
      progress = true;
   }

   util_dynarray_fini(&cands);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
agx_nir_opt_shared_byte_offsets(nir_shader *shader)
{
   struct hash_table *ranges = _mesa_pointer_hash_table_create(NULL);
   bool progress = false;
   nir_foreach_function_impl(impl, shader)
      progress |= fold_elem_offsets_impl(impl, ranges);
   progress |= nir_shader_intrinsics_pass(shader, fold_shifted_byte_offset,
                                          nir_metadata_control_flow, ranges);
   _mesa_hash_table_destroy(ranges, NULL);
   return progress;
}

static uint32_t known_zero_bits_u32(nir_scalar s, unsigned depth);

static uint32_t
trailing_zeros_u32(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      uint32_t c = (uint32_t)nir_scalar_as_uint(s);
      return c == 0 ? 32u : (uint32_t)__builtin_ctz(c);
   }
   uint32_t kz = known_zero_bits_u32(s, depth);
   return ~kz == 0 ? 32u : (uint32_t)__builtin_ctz(~kz);
}

static uint32_t
known_zero_bits_u32(nir_scalar s, unsigned depth)
{
   if (s.def->bit_size != 32)
      return 0;
   if (nir_scalar_is_const(s))
      return ~(uint32_t)nir_scalar_as_uint(s);
   if (depth == 0 || !nir_scalar_is_alu(s))
      return 0;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_iand:
      return known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1) |
             known_zero_bits_u32(nir_scalar_chase_alu_src(s, 1), depth - 1);
   case nir_op_ior:
      return known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1) &
             known_zero_bits_u32(nir_scalar_chase_alu_src(s, 1), depth - 1);
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      uint32_t k = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      if (k == 0)
         return known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t low = (1u << k) - 1u;
      return (known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1) << k) |
             low;
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      uint32_t k = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      if (k == 0)
         return known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t high = ~((1u << (32u - k)) - 1u);
      return (known_zero_bits_u32(nir_scalar_chase_alu_src(s, 0), depth - 1) >> k) |
             high;
   }
   case nir_op_ubitfield_extract: {
      nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(bits))
         return 0;
      uint32_t n = (uint32_t)nir_scalar_as_uint(bits);
      return n < 32u ? ~((1u << n) - 1u) : 0;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint32_t tz = 0;
      for (unsigned i = 0; i < 2; i++) {
         nir_scalar op = nir_scalar_chase_alu_src(s, i);
         if (nir_scalar_is_const(op)) {
            uint32_t c = (uint32_t)nir_scalar_as_uint(op);
            if (c == 0)
               return ~0u;
            tz += __builtin_ctz(c);
         } else {
            uint32_t kz = known_zero_bits_u32(op, depth - 1);
            if (~kz == 0)
               return ~0u;
            tz += __builtin_ctz(~kz);
         }
      }
      return tz >= 32u ? ~0u : (tz ? ((1u << tz) - 1u) : 0);
   }
   case nir_op_u2u32: {
      nir_scalar src = nir_scalar_chase_alu_src(s, 0);
      return src.def->bit_size < 32u ? ~((1u << src.def->bit_size) - 1u) : 0;
   }
   case nir_op_imadshl_agx: {
      /* imadshl_agx(a, b, c, k) = (a * b) + (c << k). */
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(sh))
         return 0;
      uint32_t k = (uint32_t)nir_scalar_as_uint(sh) & 31u;
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      nir_scalar c = nir_scalar_chase_alu_src(s, 2);
      bool zero_prod =
         (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
         (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0);
      if (zero_prod) {
         if (k == 0)
            return known_zero_bits_u32(c, depth - 1);
         uint32_t low = (1u << k) - 1u;
         return (known_zero_bits_u32(c, depth - 1) << k) | low;
      }
      bool unit_mul =
         (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 1) ||
         (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1);
      if (unit_mul) {
         nir_scalar prod =
            (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 1) ? a : b;
         uint32_t kz_prod = known_zero_bits_u32(prod, depth - 1);
         uint32_t kz_c = known_zero_bits_u32(c, depth - 1);
         uint32_t kz_shifted = k == 0 ? kz_c : ((kz_c << k) | ((1u << k) - 1u));
         if ((~kz_prod & ~kz_shifted) == 0)
            return kz_prod & kz_shifted;
      }
      uint32_t tz_prod =
         trailing_zeros_u32(a, depth - 1) + trailing_zeros_u32(b, depth - 1);
      uint32_t tz_c = trailing_zeros_u32(c, depth - 1);
      if (tz_c < 32u)
         tz_c = MIN2(32u, tz_c + k);
      uint32_t tz = MIN2(tz_prod, tz_c);
      return tz >= 32u ? ~0u : (tz ? ((1u << tz) - 1u) : 0);
   }
   default:
      return 0;
   }
}

/* Split an affine constant out of (x + c) or disjoint (x | c) mod 2^32. */
static bool
peel_const_add_u32(nir_scalar s, nir_scalar *base_out, uint32_t *const_out)
{
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_ior)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      nir_scalar v = nir_scalar_chase_alu_src(s, 1 - i);
      if (!nir_scalar_is_const(c) || nir_scalar_is_const(v))
         continue;
      uint32_t cv = (uint32_t)nir_scalar_as_uint(c);
      if (cv == 0)
         continue;
      if (op == nir_op_ior && (known_zero_bits_u32(v, 5) & cv) != cv)
         continue;
      *base_out = v;
      *const_out = cv;
      return true;
   }
   return false;
}

struct sum_term {
   nir_scalar s;
   nir_scalar addend; /* valid when is_imadshl */
   uint32_t mul;      /* 1 = plain scalar, >1 = distribute s * mul */
   uint8_t sh;        /* valid when is_imadshl */
   bool is_amul;
   bool is_imadshl;
};

static bool
gather_sum_mod32(nir_scalar s, unsigned depth, struct sum_term *terms,
                 unsigned *count, uint32_t *constant, bool *distributed)
{
   if (nir_scalar_is_const(s)) {
      *constant += (uint32_t)nir_scalar_as_uint(s);
      return true;
   }
   if (depth && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         return gather_sum_mod32(nir_scalar_chase_alu_src(s, 0), depth - 1,
                                 terms, count, constant, distributed) &&
                gather_sum_mod32(nir_scalar_chase_alu_src(s, 1), depth - 1,
                                 terms, count, constant, distributed);
      }
      if (op == nir_op_ior) {
         nir_scalar base;
         uint32_t cv = 0;
         if (peel_const_add_u32(s, &base, &cv)) {
            *constant += cv;
            *distributed = true;
            return gather_sum_mod32(base, depth - 1, terms, count, constant,
                                    distributed);
         }
      }
      if (op == nir_op_imul || op == nir_op_amul) {
         for (unsigned i = 0; i < 2; i++) {
            nir_scalar k = nir_scalar_chase_alu_src(s, i);
            nir_scalar v = nir_scalar_chase_alu_src(s, 1 - i);
            if (!nir_scalar_is_const(k))
               continue;
            uint32_t kv = (uint32_t)nir_scalar_as_uint(k);
            nir_scalar inner;
            uint32_t cv = 0;
            if (kv > 1 && peel_const_add_u32(v, &inner, &cv)) {
               if (*count == 4)
                  return false;
               *constant += cv * kv;
               *distributed = true;
               terms[(*count)++] = (struct sum_term){
                  .s = inner,
                  .mul = kv,
                  .is_amul = op == nir_op_amul,
               };
               return true;
            }
         }
      }
      if (op == nir_op_imadshl_agx) {
         nir_scalar sh_s = nir_scalar_chase_alu_src(s, 3);
         if (nir_scalar_is_const(sh_s)) {
            uint32_t sh = (uint32_t)nir_scalar_as_uint(sh_s) & 31u;
            nir_scalar a = nir_scalar_chase_alu_src(s, 0);
            nir_scalar b = nir_scalar_chase_alu_src(s, 1);
            nir_scalar c = nir_scalar_chase_alu_src(s, 2);
            /* imadshl_agx(a, b, c, sh) = (a * b) + (c << sh): peel const from
             * a (if b const) or b (if a const). The peeled product cv * kv is
             * NOT shifted by sh. */
            if (sh <= 4) {
               for (unsigned i = 0; i < 2; i++) {
                  nir_scalar k = i == 0 ? b : a;
                  nir_scalar v = i == 0 ? a : b;
                  if (!nir_scalar_is_const(k))
                     continue;
                  uint32_t kv = (uint32_t)nir_scalar_as_uint(k);
                  nir_scalar inner;
                  uint32_t cv = 0;
                  if (kv > 0 && peel_const_add_u32(v, &inner, &cv)) {
                     if (*count == 4)
                        return false;
                     *constant += cv * kv;
                     *distributed = true;
                     terms[(*count)++] = (struct sum_term){
                        .s = inner,
                        .addend = c,
                        .mul = kv,
                        .sh = (uint8_t)sh,
                        .is_imadshl = true,
                     };
                     return true;
                  }
               }
            }
            /* Pure shift-left encoded as imadshl_agx(0, _, c, sh) = c << sh:
             * peel affine constants out of c (including nested imadshl_agx). */
            bool zero_prod =
               (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0) ||
               (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == 0);
            if (zero_prod && sh > 0 && sh < 31) {
               nir_scalar inner;
               uint32_t cv = 0;
               if (peel_const_add_u32(c, &inner, &cv)) {
                  if (*count == 4)
                     return false;
                  *constant += cv << sh;
                  *distributed = true;
                  terms[(*count)++] = (struct sum_term){
                     .s = inner,
                     .mul = 1u << sh,
                  };
                  return true;
               }
               if (nir_scalar_is_alu(c) &&
                   nir_scalar_alu_op(c) == nir_op_imadshl_agx) {
                  nir_scalar sh2_s = nir_scalar_chase_alu_src(c, 3);
                  if (nir_scalar_is_const(sh2_s)) {
                     uint32_t sh2 = (uint32_t)nir_scalar_as_uint(sh2_s) & 31u;
                     uint32_t tot_sh = sh + sh2;
                     /* (((inner + cv) * kv) + (c2 << sh2)) << sh
                      *   = (inner * (kv << sh) + (c2 << (sh + sh2))) +
                      *     ((cv * kv) << sh) */
                     if (tot_sh <= 4) {
                        nir_scalar a2 = nir_scalar_chase_alu_src(c, 0);
                        nir_scalar b2 = nir_scalar_chase_alu_src(c, 1);
                        nir_scalar c2 = nir_scalar_chase_alu_src(c, 2);
                        for (unsigned i = 0; i < 2; i++) {
                           nir_scalar k = i == 0 ? b2 : a2;
                           nir_scalar v = i == 0 ? a2 : b2;
                           if (!nir_scalar_is_const(k))
                              continue;
                           uint32_t kv = (uint32_t)nir_scalar_as_uint(k);
                           uint32_t scaled_mul = kv << sh;
                           if (scaled_mul > 0 &&
                               peel_const_add_u32(v, &inner, &cv)) {
                              if (*count == 4)
                                 return false;
                              *constant += (cv * kv) << sh;
                              *distributed = true;
                              terms[(*count)++] = (struct sum_term){
                                 .s = inner,
                                 .addend = c2,
                                 .mul = scaled_mul,
                                 .sh = (uint8_t)tot_sh,
                                 .is_imadshl = true,
                              };
                              return true;
                           }
                        }
                     }
                  }
               }
            }
         }
      }
      if (op == nir_op_ishl) {
         nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(sh)) {
            uint32_t k = (uint32_t)nir_scalar_as_uint(sh) & 31u;
            nir_scalar base_c = nir_scalar_chase_alu_src(s, 0);
            nir_scalar inner;
            uint32_t cv = 0;
            if (k > 0 && k < 31 && peel_const_add_u32(base_c, &inner, &cv)) {
               if (*count == 4)
                  return false;
               *constant += cv << k;
               *distributed = true;
               terms[(*count)++] = (struct sum_term){.s = inner, .mul = 1u << k};
               return true;
            }
            if (k > 0 && k <= 4 && nir_scalar_is_alu(base_c) &&
                nir_scalar_alu_op(base_c) == nir_op_imadshl_agx) {
               nir_scalar sh2_s = nir_scalar_chase_alu_src(base_c, 3);
               if (nir_scalar_is_const(sh2_s)) {
                  uint32_t sh2 = (uint32_t)nir_scalar_as_uint(sh2_s) & 31u;
                  uint32_t tot_sh = k + sh2;
                  if (tot_sh <= 4) {
                     nir_scalar a2 = nir_scalar_chase_alu_src(base_c, 0);
                     nir_scalar b2 = nir_scalar_chase_alu_src(base_c, 1);
                     nir_scalar c2 = nir_scalar_chase_alu_src(base_c, 2);
                     for (unsigned i = 0; i < 2; i++) {
                        nir_scalar kk = i == 0 ? b2 : a2;
                        nir_scalar vv = i == 0 ? a2 : b2;
                        if (!nir_scalar_is_const(kk))
                           continue;
                        uint32_t kv = (uint32_t)nir_scalar_as_uint(kk);
                        uint32_t scaled_mul = kv << k;
                        if (scaled_mul > 0 &&
                            peel_const_add_u32(vv, &inner, &cv)) {
                           if (*count == 4)
                              return false;
                           *constant += (cv * kv) << k;
                           *distributed = true;
                           terms[(*count)++] = (struct sum_term){
                              .s = inner,
                              .addend = c2,
                              .mul = scaled_mul,
                              .sh = (uint8_t)tot_sh,
                              .is_imadshl = true,
                           };
                           return true;
                        }
                     }
                  }
               }
            }
         }
      }
   }
   if (*count == 4)
      return false;
   terms[(*count)++] = (struct sum_term){.s = s, .mul = 1};
   return true;
}

static int
compare_sum_terms(const void *a, const void *b)
{
   const struct sum_term *x = a, *y = b;
   if (x->is_imadshl != y->is_imadshl)
      return x->is_imadshl < y->is_imadshl ? -1 : 1;
   if (x->mul != y->mul)
      return x->mul < y->mul ? -1 : 1;
   if (x->sh != y->sh)
      return x->sh < y->sh ? -1 : 1;
   int r = compare_scalars(&x->s, &y->s);
   if (r != 0 || !x->is_imadshl)
      return r;
   return compare_scalars(&x->addend, &y->addend);
}

static bool
is_canonical_var_sum(nir_scalar s, const struct sum_term *terms, unsigned count)
{
   if (count == 1)
      return terms[0].mul == 1 && s.def == terms[0].s.def &&
             s.comp == terms[0].s.comp;

   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iadd)
      return false;

   nir_scalar lhs = nir_scalar_chase_alu_src(s, 0);
   nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
   return terms[count - 1].mul == 1 &&
          rhs.def == terms[count - 1].s.def &&
          rhs.comp == terms[count - 1].s.comp &&
          is_canonical_var_sum(lhs, terms, count - 1);
}

/* Reassociate u2u16(iadd-tree) shared offsets into canonical
 * u2u16((sorted variable terms) + constant) form even when the constant
 * exceeds LDTG/STTG's 8-bit byte offset. Modular 32-bit addition truncated
 * to 16 bits is unconditionally associative and commutative, so this lets
 * nir_opt_cse share the variable base sum across accesses with different
 * constant offsets. Also peels affine constants out of disjoint ior(x, c)
 * and imul/ishl(x + c, k) terms so sibling row/col bases share one window. */
static bool
reassoc_shared_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_shared &&
       intr->intrinsic != nir_intrinsic_store_shared)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   nir_scalar s = nir_scalar_resolved(offset->ssa, 0);
   if (s.def->bit_size != 16 || !nir_scalar_is_alu(s) ||
       nir_scalar_alu_op(s) != nir_op_u2u16)
      return false;
   s = nir_scalar_chase_alu_src(s, 0);
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s))
      return false;
   nir_op root_op = nir_scalar_alu_op(s);
   if (root_op != nir_op_iadd && root_op != nir_op_ior &&
       root_op != nir_op_imul && root_op != nir_op_amul &&
       root_op != nir_op_ishl && root_op != nir_op_imadshl_agx)
      return false;

   struct sum_term terms[4];
   unsigned count = 0;
   uint32_t constant = 0;
   bool distributed = false;
   if (!gather_sum_mod32(s, 4, terms, &count, &constant, &distributed) ||
       count == 0)
      return false;
   if (!distributed && count < 2)
      return false;

   qsort(terms, count, sizeof(terms[0]), compare_sum_terms);

   if (!distributed) {
      if (constant == 0) {
         if (is_canonical_var_sum(s, terms, count))
            return false;
      } else {
         nir_scalar lhs = nir_scalar_chase_alu_src(s, 0);
         nir_scalar rhs = nir_scalar_chase_alu_src(s, 1);
         if (nir_scalar_is_const(rhs) &&
             (uint32_t)nir_scalar_as_uint(rhs) == constant &&
             is_canonical_var_sum(lhs, terms, count))
            return false;
      }
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *variable = NULL;
   for (unsigned t = 0; t < count; ++t) {
      nir_def *term = nir_mov_scalar(b, terms[t].s);
      if (terms[t].is_imadshl) {
         term = nir_imadshl_agx(b, term, nir_imm_int(b, terms[t].mul),
                                nir_mov_scalar(b, terms[t].addend),
                                nir_imm_int(b, terms[t].sh));
      } else if (terms[t].mul > 1) {
         if (util_is_power_of_two_nonzero(terms[t].mul))
            term = nir_ishl_imm(b, term, util_logbase2(terms[t].mul));
         else if (terms[t].is_amul)
            term = nir_amul(b, term, nir_imm_int(b, terms[t].mul));
         else
            term = nir_imul_imm(b, term, terms[t].mul);
      }
      variable = variable ? nir_iadd(b, variable, term) : term;
   }
   if (constant != 0)
      variable = nir_iadd_imm(b, variable, constant);
   nir_src_rewrite(offset, nir_u2u16(b, variable));
   return true;
}

bool
agx_nir_opt_shared_index_reassoc(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader, reassoc_shared_offset,
                                     nir_metadata_control_flow, NULL);
}

struct agx_bit_slice {
   bool valid;
   nir_scalar base;
   unsigned src_off;
   unsigned width;
   unsigned dst_off;
};

static bool
is_imadshl_add_shift(nir_scalar s, nir_scalar *a_out, nir_scalar *b_out,
                     unsigned *shift_out)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_imadshl_agx)
      return false;
   nir_scalar mul = nir_scalar_chase_alu_src(s, 1);
   nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
   if (!nir_scalar_is_const(mul) || nir_scalar_as_uint(mul) != 1 ||
       !nir_scalar_is_const(sh))
      return false;
   unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
   if (k >= 32)
      return false;
   *a_out = nir_scalar_chase_alu_src(s, 0);
   *b_out = nir_scalar_chase_alu_src(s, 2);
   *shift_out = k;
   return true;
}

static struct agx_bit_slice
parse_bit_slice_shifted(nir_scalar s, unsigned dst_off)
{
   struct agx_bit_slice out = {.valid = false};
   if (s.def->bit_size != 32 || !nir_scalar_is_alu(s) || dst_off >= 32)
      return out;

   if (nir_scalar_alu_op(s) == nir_op_ishl) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return out;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
      if (k == 0 || dst_off + k >= 32)
         return out;
      return parse_bit_slice_shifted(nir_scalar_chase_alu_src(s, 0),
                                     dst_off + k);
   }
   if (nir_scalar_alu_op(s) == nir_op_imul ||
       nir_scalar_alu_op(s) == nir_op_amul) {
      nir_scalar m0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar m1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar base, mc;
      if (nir_scalar_is_const(m1) && !nir_scalar_is_const(m0)) {
         base = m0;
         mc = m1;
      } else if (nir_scalar_is_const(m0) && !nir_scalar_is_const(m1)) {
         base = m1;
         mc = m0;
      } else {
         return out;
      }
      uint64_t mv = nir_scalar_as_uint(mc);
      if (mv < 2 || mv > (UINT64_C(1) << 31) ||
          !util_is_power_of_two_nonzero(mv))
         return out;
      unsigned k = ffsll((long long)mv) - 1;
      if (dst_off + k >= 32)
         return out;
      return parse_bit_slice_shifted(base, dst_off + k);
   }
   nir_scalar ma, mb;
   unsigned msh;
   if (is_imadshl_add_shift(s, &ma, &mb, &msh) && nir_scalar_is_const(ma) &&
       nir_scalar_as_uint(ma) == 0 && msh > 0 && dst_off + msh < 32) {
      return parse_bit_slice_shifted(mb, dst_off + msh);
   }

   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_ushr) {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return out;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
      if (k == 0 || k >= 32)
         return out;
      nir_scalar base = nir_scalar_chase_alu_src(s, 0);
      unsigned w = 32 - k;
      if (nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_iand) {
         nir_scalar a0 = nir_scalar_chase_alu_src(base, 0);
         nir_scalar a1 = nir_scalar_chase_alu_src(base, 1);
         nir_scalar x, cm;
         bool ok = false;
         if (nir_scalar_is_const(a1) && !nir_scalar_is_const(a0)) {
            x = a0;
            cm = a1;
            ok = true;
         } else if (nir_scalar_is_const(a0) && !nir_scalar_is_const(a1)) {
            x = a1;
            cm = a0;
            ok = true;
         }
         if (ok) {
            uint64_t shifted = nir_scalar_as_uint(cm) >> k;
            if (shifted > 0 && shifted < UINT32_MAX &&
                util_is_power_of_two_nonzero(shifted + 1)) {
               unsigned nw = ffsll((long long)(shifted + 1)) - 1;
               if (nw > 0 && k + nw <= 32) {
                  base = x;
                  w = nw;
               }
            }
         }
      }
      if (dst_off + w > 32)
         return out;
      return (struct agx_bit_slice){
         .valid = true,
         .base = base,
         .src_off = k,
         .width = w,
         .dst_off = dst_off,
      };
   }
   if (op == nir_op_ubitfield_extract) {
      nir_scalar off = nir_scalar_chase_alu_src(s, 1);
      nir_scalar bits = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(off) || !nir_scalar_is_const(bits))
         return out;
      unsigned o = (unsigned)nir_scalar_as_uint(off);
      unsigned w = (unsigned)nir_scalar_as_uint(bits);
      if (o >= 32 || w == 0 || o + w > 32 || dst_off + w > 32)
         return out;
      return (struct agx_bit_slice){
         .valid = true,
         .base = nir_scalar_chase_alu_src(s, 0),
         .src_off = o,
         .width = w,
         .dst_off = dst_off,
      };
   }
   if (op == nir_op_iand) {
      nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
      nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
      nir_scalar base, c;
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         base = s0;
         c = s1;
      } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
         base = s1;
         c = s0;
      } else {
         return out;
      }
      uint64_t mask = nir_scalar_as_uint(c);
      if (mask == 0 || mask >= UINT32_MAX ||
          !util_is_power_of_two_nonzero(mask + 1))
         return out;
      unsigned w = ffsll((long long)(mask + 1)) - 1;
      if (w == 0 || dst_off + w > 32)
         return out;
      unsigned src_off = 0;
      if (nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_ushr) {
         nir_scalar sh = nir_scalar_chase_alu_src(base, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
            if (k > 0 && k + w <= 32) {
               base = nir_scalar_chase_alu_src(base, 0);
               src_off = k;
            }
         }
      }
      return (struct agx_bit_slice){
         .valid = true,
         .base = base,
         .src_off = src_off,
         .width = w,
         .dst_off = dst_off,
      };
   }
   return out;
}

struct assoc_term {
   nir_scalar s;
   unsigned extra_shift;
};

static bool
collect_add_or_terms(nir_scalar s, bool is_add, unsigned depth,
                     struct assoc_term *terms, unsigned *count,
                     unsigned max_terms)
{
   if (depth > 0 && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if ((is_add && op == nir_op_iadd) || (!is_add && op == nir_op_ior)) {
         return collect_add_or_terms(nir_scalar_chase_alu_src(s, 0), is_add,
                                     depth - 1, terms, count, max_terms) &&
                collect_add_or_terms(nir_scalar_chase_alu_src(s, 1), is_add,
                                     depth - 1, terms, count, max_terms);
      }
      nir_scalar a, b;
      unsigned sh;
      if (is_add && is_imadshl_add_shift(s, &a, &b, &sh) &&
          !(nir_scalar_is_const(a) && nir_scalar_as_uint(a) == 0)) {
         if (!collect_add_or_terms(a, true, depth - 1, terms, count, max_terms))
            return false;
         if (*count >= max_terms)
            return false;
         terms[(*count)++] = (struct assoc_term){.s = b, .extra_shift = sh};
         return true;
      }
   }
   if (*count >= max_terms)
      return false;
   terms[(*count)++] = (struct assoc_term){.s = s, .extra_shift = 0};
   return true;
}

static nir_def *
emit_bit_slice(nir_builder *b, const struct agx_bit_slice *sl)
{
   nir_def *base = nir_mov_scalar(b, sl->base);
   nir_def *v;
   if (sl->src_off + sl->width == 32 && sl->src_off > 0)
      v = nir_ushr_imm(b, base, sl->src_off);
   else if (sl->src_off == 0 && sl->width < 32)
      v = nir_iand_imm(b, base, (uint32_t)((UINT64_C(1) << sl->width) - 1));
   else if (sl->src_off == 0 && sl->width == 32)
      v = base;
   else
      v = nir_ubitfield_extract_imm(b, base, sl->src_off, sl->width);
   return sl->dst_off ? nir_ishl_imm(b, v, sl->dst_off) : v;
}

static uint64_t
u32_upper_bound(nir_scalar s, unsigned depth)
{
   const unsigned bits = s.def->bit_size;
   if (bits != 16 && bits != 32)
      return UINT32_MAX;
   const uint64_t maxv = bits == 32 ? UINT32_MAX : UINT16_MAX;
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s) & maxv;
   if (depth == 0 || !nir_scalar_is_alu(s))
      return maxv;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_mov:
      return u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
   case nir_op_u2u16:
   case nir_op_u2u32: {
      uint64_t b = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      return b <= maxv ? b : maxv;
   }
   case nir_op_iand: {
      uint64_t b0 = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b1 = u32_upper_bound(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MIN2(b0, b1);
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return maxv;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & (bits - 1));
      return u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1) >> k;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return maxv;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & (bits - 1));
      uint64_t b = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      return b <= (maxv >> k) ? (b << k) : maxv;
   }
   case nir_op_iadd: {
      uint64_t b0 = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b1 = u32_upper_bound(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return b0 <= maxv - b1 ? b0 + b1 : maxv;
   }
   case nir_op_imul:
   case nir_op_amul: {
      uint64_t b0 = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b1 = u32_upper_bound(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return (b0 == 0 || b1 <= maxv / b0) ? b0 * b1 : maxv;
   }
   case nir_op_imadshl_agx: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 3);
      if (!nir_scalar_is_const(sh))
         return maxv;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & (bits - 1));
      uint64_t b0 = u32_upper_bound(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b1 = u32_upper_bound(nir_scalar_chase_alu_src(s, 1), depth - 1);
      uint64_t b2 = u32_upper_bound(nir_scalar_chase_alu_src(s, 2), depth - 1);
      if (b0 != 0 && b1 > maxv / b0)
         return maxv;
      uint64_t phi = b0 * b1;
      if (b2 > (maxv >> k))
         return maxv;
      uint64_t shi = b2 << k;
      return phi <= maxv - shi ? phi + shi : maxv;
   }
   case nir_op_ubitfield_extract: {
      nir_scalar w = nir_scalar_chase_alu_src(s, 2);
      if (!nir_scalar_is_const(w))
         return maxv;
      unsigned nbits = (unsigned)nir_scalar_as_uint(w);
      if (nbits == 0)
         return 0;
      return nbits < bits ? ((1ull << nbits) - 1ull) : maxv;
   }
   case nir_op_bcsel: {
      uint64_t b1 = u32_upper_bound(nir_scalar_chase_alu_src(s, 1), depth - 1);
      uint64_t b2 = u32_upper_bound(nir_scalar_chase_alu_src(s, 2), depth - 1);
      return MAX2(b1, b2);
   }
   default:
      return maxv;
   }
}
struct bitfield_slice_state {
   struct hash_table *ranges;
   nir_function_impl *impl;
};

/* nir_unsigned_upper_bound() caches by SSA index, which every implementation
 * numbers from zero, so each one starts with an empty table. Otherwise a bound
 * found in the main shader is used for an unrelated value of the preamble. */
static struct hash_table *
bitfield_slice_ranges(struct bitfield_slice_state *state,
                      nir_function_impl *impl)
{
   if (state->impl != impl) {
      _mesa_hash_table_clear(state->ranges, NULL);
      state->impl = impl;
   }
   return state->ranges;
}

/* Returns true if a byte-aligned ushr(y, k) (k in {8, 16, 24}) feeds a
 * byte-to-float conversion recognized by AGX3 byte unpack and normflt
 * byte-pair lowering (u2f32(ushr(y, 24)), u2f32(iand(ushr(y, k), 0xff)),
 * or u2f32/i2f*(u2u8/i2i8([iand(_, ...ff),] ushr(y, k)))). */
static bool
def_feeds_float_conv(const nir_def *def, bool allow_signed, unsigned depth)
{
   nir_foreach_use(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->op == nir_op_mov && depth > 0) {
         if (def_feeds_float_conv(&alu->def, allow_signed, depth - 1))
            return true;
      } else if (alu->op == nir_op_u2f32 ||
                 (allow_signed &&
                  (alu->op == nir_op_i2f32 || alu->op == nir_op_i2f16))) {
         return true;
      }
   }
   return false;
}

static bool
ushr_feeds_byte_to_float(const nir_def *def, bool allow_direct_u2f,
                         bool allow_iand, unsigned depth)
{
   nir_foreach_use(use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      switch (alu->op) {
      case nir_op_mov:
         if (depth > 0 && ushr_feeds_byte_to_float(&alu->def, allow_direct_u2f,
                                                   allow_iand, depth - 1))
            return true;
         break;
      case nir_op_u2f32:
         if (allow_direct_u2f)
            return true;
         break;
      case nir_op_u2u8:
      case nir_op_i2i8:
         if (def_feeds_float_conv(&alu->def, true, 2))
            return true;
         break;
      case nir_op_iand: {
         if (!allow_iand || alu->def.bit_size != 32 ||
             alu->def.num_components != 1)
            break;
         unsigned idx = (use == &alu->src[0].src) ? 0 : 1;
         nir_scalar other = nir_scalar_resolved(alu->src[1 - idx].src.ssa,
                                                alu->src[1 - idx].swizzle[0]);
         if (!nir_scalar_is_const(other))
            break;
         uint64_t m = nir_scalar_as_uint(other);
         if (m == 0xff && def_feeds_float_conv(&alu->def, false, 2))
            return true;
         if ((m & 0xff) == 0xff && depth > 0 &&
             ushr_feeds_byte_to_float(&alu->def, false, false, depth - 1))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static bool
opt_bitfield_slice_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct hash_table *ranges = bitfield_slice_ranges(data, b->impl);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   b->cursor = nir_before_instr(&alu->instr);

   /* 1. ushr(iand(x, mask), shift) -> ubitfield_extract(x, shift, width),
    *    and ushr(ishl/imadshl0(x, a), c) -> ishl(x, a - c) when x << a cannot wrap. */
   if (alu->op == nir_op_ushr) {
      nir_scalar sh = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (!nir_scalar_is_const(sh))
         return false;
      unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
      if (k == 0 || k >= 32)
         return false;

      nir_scalar src0 =
         nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      if (!nir_scalar_is_alu(src0))
         return false;

      if (nir_scalar_alu_op(src0) == nir_op_iand) {
         nir_scalar a0 = nir_scalar_chase_alu_src(src0, 0);
         nir_scalar a1 = nir_scalar_chase_alu_src(src0, 1);
         nir_scalar x, cm;
         if (nir_scalar_is_const(a1) && !nir_scalar_is_const(a0)) {
            x = a0;
            cm = a1;
         } else if (nir_scalar_is_const(a0) && !nir_scalar_is_const(a1)) {
            x = a1;
            cm = a0;
         } else {
            return false;
         }
         uint64_t shifted = nir_scalar_as_uint(cm) >> k;
         if (shifted == 0) {
            nir_def_replace(&alu->def, nir_imm_int(b, 0));
            return true;
         }
         /* Keep byte-aligned extracts from a shared masked word intact when
          * consumed by byte-to-float lowering (u2f32/i2f*): bypassing the
          * shared iand changes the source word and narrows the width below 8,
          * which prevents u2f32 byte unpack and AGX3 normflt byte-pair fusion
          * while leaving the shared iand alive for the other byte lanes. */
         if ((k == 8 || k == 16 || k == 24) &&
             !list_is_singular(&src0.def->uses) &&
             ushr_feeds_byte_to_float(&alu->def, k == 24, true, 2))
            return false;
         if (shifted < UINT32_MAX && util_is_power_of_two_nonzero(shifted + 1)) {
            unsigned w = ffsll((long long)(shifted + 1)) - 1;
            if (w > 0 && k + w <= 32) {
               nir_def *rep =
                  nir_ubitfield_extract_imm(b, nir_mov_scalar(b, x), k, w);
               nir_def_replace(&alu->def, rep);
               return true;
            }
         }
      } else if (nir_scalar_alu_op(src0) == nir_op_ishl) {
         nir_scalar x = nir_scalar_chase_alu_src(src0, 0);
         nir_scalar shl = nir_scalar_chase_alu_src(src0, 1);
         if (nir_scalar_is_const(shl)) {
            unsigned a = (unsigned)(nir_scalar_as_uint(shl) & 31);
            if (a >= k && a < 32 &&
                nir_unsigned_upper_bound(b->shader, ranges, x) <=
                   (UINT32_MAX >> a)) {
               nir_def *base = nir_mov_scalar(b, x);
               nir_def *rep = a > k ? nir_ishl_imm(b, base, a - k) : base;
               nir_def_replace(&alu->def, rep);
               return true;
            }
         }
      } else {
         nir_scalar ma, mb;
         unsigned a;
         if (is_imadshl_add_shift(src0, &ma, &mb, &a) &&
             nir_scalar_is_const(ma) && nir_scalar_as_uint(ma) == 0 &&
             a >= k && a < 32 &&
             nir_unsigned_upper_bound(b->shader, ranges, mb) <=
                (UINT32_MAX >> a)) {
            nir_def *base = nir_mov_scalar(b, mb);
            nir_def *rep = a > k ? nir_ishl_imm(b, base, a - k) : base;
            nir_def_replace(&alu->def, rep);
            return true;
         }
      }
      return false;
   }

   /* 1b. iand(ushr(x, k), (1<<w)-1) -> ubitfield_extract(x, k, w). */
   if (alu->op == nir_op_iand) {
      nir_scalar s0 = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
      nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      nir_scalar base, cm;
      if (nir_scalar_is_const(s1) && !nir_scalar_is_const(s0)) {
         base = s0;
         cm = s1;
      } else if (nir_scalar_is_const(s0) && !nir_scalar_is_const(s1)) {
         base = s1;
         cm = s0;
      } else {
         return false;
      }
      uint64_t mask = nir_scalar_as_uint(cm);
      if (mask > 0 && mask < UINT32_MAX &&
          util_is_power_of_two_nonzero(mask + 1) &&
          nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_ushr) {
         nir_scalar sh = nir_scalar_chase_alu_src(base, 1);
         if (nir_scalar_is_const(sh)) {
            unsigned k = (unsigned)(nir_scalar_as_uint(sh) & 31);
            unsigned w = ffsll((long long)(mask + 1)) - 1;
            if (k > 0 && w > 0 && k + w < 32) {
               nir_def *rep = nir_ubitfield_extract_imm(
                  b, nir_mov_scalar(b, nir_scalar_chase_alu_src(base, 0)), k, w);
               nir_def_replace(&alu->def, rep);
               return true;
            }
         }
      }
      return false;
   }

   /* 2. Merge adjacent bitfield slices in associative iadd / imadshl_agx / ior trees. */
   bool is_add = false;
   if (alu->op == nir_op_iadd) {
      is_add = true;
   } else if (alu->op == nir_op_imadshl_agx) {
      nir_scalar ma, mb;
      unsigned msh;
      if (!is_imadshl_add_shift(nir_get_scalar(&alu->def, 0), &ma, &mb, &msh) ||
          (nir_scalar_is_const(ma) && nir_scalar_as_uint(ma) == 0))
         return false;
      is_add = true;
   } else if (alu->op != nir_op_ior) {
      return false;
   }

   struct assoc_term terms[12];
   unsigned n = 0;
   if (!collect_add_or_terms(nir_get_scalar(&alu->def, 0), is_add, 6, terms,
                             &n, 12) ||
       n < 2)
      return false;

   struct agx_bit_slice slices[12];
   bool alive[12];
   for (unsigned i = 0; i < n; i++) {
      slices[i] = parse_bit_slice_shifted(terms[i].s, terms[i].extra_shift);
      alive[i] = true;
   }

   bool merged_any = false;
   bool changed;
   do {
      changed = false;
      for (unsigned i = 0; i < n && !changed; i++) {
         if (!alive[i] || !slices[i].valid)
            continue;
         for (unsigned j = 0; j < n && !changed; j++) {
            if (i == j || !alive[j] || !slices[j].valid)
               continue;
            if (slices[i].base.def != slices[j].base.def ||
                slices[i].base.comp != slices[j].base.comp)
               continue;
            /* Check if slice i sits immediately above slice j. */
            if (slices[i].src_off == slices[j].src_off + slices[j].width &&
                slices[i].dst_off == slices[j].dst_off + slices[j].width &&
                slices[j].dst_off + slices[j].width + slices[i].width <= 32) {
               slices[j].width += slices[i].width;
               alive[i] = false;
               changed = true;
               merged_any = true;
            }
         }
      }
   } while (changed);

   if (!merged_any)
      return false;

   nir_def *acc = NULL;
   for (unsigned i = 0; i < n; i++) {
      if (!alive[i])
         continue;
      nir_def *v;
      if (slices[i].valid) {
         v = emit_bit_slice(b, &slices[i]);
      } else {
         v = nir_mov_scalar(b, terms[i].s);
         if (terms[i].extra_shift)
            v = nir_ishl_imm(b, v, terms[i].extra_shift);
      }
      if (!acc)
         acc = v;
      else
         acc = is_add ? nir_iadd(b, acc, v) : nir_ior(b, acc, v);
   }
   nir_def_replace(&alu->def, acc);
   return true;
}

/* 3. Fuse disjoint ior(a, b << sh) (1 <= sh <= 4) into a single shifted add
 * imadshl_agx(a, 1, b, sh) when the shifted operand is single-use and the bit
 * positions cannot overlap. Runs after slice merging so inner ior nodes do not
 * hide adjacent bitfield slices from collect_add_or_terms(). */
static bool
opt_disjoint_ior_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   struct hash_table *ranges = bitfield_slice_ranges(data, b->impl);
   if (alu->op != nir_op_ior || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;

   b->cursor = nir_before_instr(&alu->instr);

   nir_scalar s[2] = {
      nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]),
      nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]),
   };
   for (unsigned side = 0; side < 2; side++) {
      nir_scalar sh_s = s[side];
      nir_scalar other = s[1 - side];
      if (!nir_scalar_is_alu(sh_s) || sh_s.def->num_components != 1 ||
          !list_is_singular(&sh_s.def->uses))
         continue;
      nir_scalar base;
      unsigned k = 0;
      nir_op sop = nir_scalar_alu_op(sh_s);
      /* 3b. Fuse disjoint ior(a, iand(ushr(x, s), ((1<<w)-1)<<tz)) with
       * 1 <= tz <= 4 into imadshl_agx(a, 1, ubfx(x, s + tz, w), tz)
       * when s + tz + w <= 32 is provably non-wrapping (eliminates the
       * separate mask instruction and fuses shift+or into shifted iadd). */
      if (sop == nir_op_iand) {
         nir_scalar a0 = nir_scalar_chase_alu_src(sh_s, 0);
         nir_scalar a1 = nir_scalar_chase_alu_src(sh_s, 1);
         nir_scalar inner, mc;
         if (nir_scalar_is_const(a1) && !nir_scalar_is_const(a0)) {
            inner = a0;
            mc = a1;
         } else if (nir_scalar_is_const(a0) && !nir_scalar_is_const(a1)) {
            inner = a1;
            mc = a0;
         } else {
            continue;
         }
         uint32_t mask = (uint32_t)nir_scalar_as_uint(mc);
         if (mask == 0)
            continue;
         unsigned tz = (unsigned)__builtin_ctz(mask);
         uint32_t low_mask = mask >> tz;
         if (tz < 1 || tz > 4 || low_mask >= UINT32_MAX ||
             !util_is_power_of_two_nonzero(low_mask + 1u))
            continue;
         unsigned w = (unsigned)(ffsll((long long)(low_mask + 1u)) - 1);
         if (w == 0 || tz + w >= 32)
            continue;
         if ((~known_zero_bits_u32(other, 5) & mask) != 0)
            continue;
         if (!nir_scalar_is_alu(inner) ||
             nir_scalar_alu_op(inner) != nir_op_ushr ||
             inner.def->num_components != 1 ||
             !list_is_singular(&inner.def->uses))
            continue;
         nir_scalar x = nir_scalar_chase_alu_src(inner, 0);
         nir_scalar shift_s = nir_scalar_chase_alu_src(inner, 1);
         uint64_t s_hi = MIN2(
            (uint64_t)nir_unsigned_upper_bound(b->shader, ranges, shift_s),
            u32_upper_bound(shift_s, 8));
         if (s_hi > 32u - (tz + w))
            continue;
         nir_def *off =
            nir_iadd_imm(b, nir_mov_scalar(b, shift_s), (int)tz);
         nir_def *ext = nir_ubitfield_extract(
            b, nir_mov_scalar(b, x), off, nir_imm_int(b, w));
         nir_def *rep = nir_imadshl_agx(
            b, nir_mov_scalar(b, other), nir_imm_int(b, 1), ext,
            nir_imm_int(b, tz));
         nir_def_replace(&alu->def, rep);
         return true;
      }
      if (sop == nir_op_ishl) {
         nir_scalar ks = nir_scalar_chase_alu_src(sh_s, 1);
         if (!nir_scalar_is_const(ks))
            continue;
         k = (unsigned)(nir_scalar_as_uint(ks) & 31);
         base = nir_scalar_chase_alu_src(sh_s, 0);
      } else {
         nir_scalar ma, mb;
         unsigned msh = 0;
         if (!is_imadshl_add_shift(sh_s, &ma, &mb, &msh) ||
             !nir_scalar_is_const(ma) || nir_scalar_as_uint(ma) != 0)
            continue;
         k = msh;
         base = mb;
      }
      if (k < 1 || k > 4)
         continue;
      uint32_t nz_other = ~known_zero_bits_u32(other, 5);
      uint32_t nz_shifted = (~known_zero_bits_u32(base, 5)) << k;
      if ((nz_other & nz_shifted) == 0) {
         nir_def *rep = nir_imadshl_agx(
            b, nir_mov_scalar(b, other), nir_imm_int(b, 1),
            nir_mov_scalar(b, base), nir_imm_int(b, k));
         nir_def_replace(&alu->def, rep);
         return true;
      }
   }
   return false;
}

bool
agx_nir_opt_bitfield_slices(nir_shader *shader)
{
   struct bitfield_slice_state state = {
      .ranges = _mesa_pointer_hash_table_create(NULL),
   };
   bool progress = false;
   for (unsigned pass = 0; pass < 2; pass++) {
      bool p = nir_shader_alu_pass(shader, opt_bitfield_slice_instr,
                                   nir_metadata_control_flow, &state);
      progress |= p;
      if (!p)
         break;
   }
   if (progress) {
      nir_opt_dce(shader);
      _mesa_hash_table_clear(state.ranges, NULL);
   }
   progress |= nir_shader_alu_pass(shader, opt_disjoint_ior_instr,
                                   nir_metadata_control_flow, &state);
   _mesa_hash_table_destroy(state.ranges, NULL);
   return progress;
}
