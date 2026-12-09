/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * AGX3 (AGX3B and AGX3C/M5) loads and stores add a signed 16-bit byte offset
 * to base + index. Move constant parts of buffer offsets there, in two cases
 * agx_nir_lower_address cannot see once agx_nir_fuse_lea has turned the offset
 * into a LEA:
 *
 * 1. An array element base + u2u64(amul(i + c, s)), as nir_lower_explicit_io
 *    emits for buf[i + c]. On M5 (INT32_MAX bindings) a valid access has
 *    0 <= i + c < 2^31 / s; on AGX3B (full_u32_range = true, UINT32_MAX
 *    bindings) 0 <= i + c < 2^32 / s, which still keeps sext(i) * s + c * s
 *    exact for s >= 4 (any sign) and for s == 2 with non-negative byte offsets
 *    (including all sibling groups anchored at cmin). The unrolled iterations
 *    of a loop over buf[i], buf[i + 1], ... all index with i.
 *
 * 2. Other offsets X + c, such as byte buffers addressed by the shader itself
 *    or array elements whose stride is not a power of two (the 18-byte blocks
 *    of a quantized matrix, read 16 bits at a time), indexed in bytes. On M5
 *    (INT32_MAX bindings), zext(X + c) = zext(X + c0) + (c - c0) unless X + c
 *    wraps between them; then one of the two offsets is past 2^32 - 2^16,
 *    outside every M5 buffer. When accesses at X + c0 and X + c run together
 *    (one block, nothing between them that ends the invocation), a shader that
 *    executes them on such offsets has undefined behaviour, so all of them may
 *    share the index X + c0 with byte offsets c - c0. On AGX3B (full_u32_range
 *    = true, UINT32_MAX bindings), fold byte-indexed siblings with a
 *    zero-extended shared index only when (uint64_t)(uint32_t)(X + c0) +
 *    (cmax - c0) <= UINT32_MAX is proven unconditionally (either via
 *    nir_unsigned_upper_bound() or a modular no-carry proof from power-of-two
 *    term alignment), guaranteeing zero 32-bit wrap even on speculative lanes.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"

#include "agx_nir_linear.h"

struct access {
   nir_intrinsic_instr *intr;
   nir_def *base, *offset;
   struct lin lin;
   /* An array element: offset = amul(index, 1 << log_stride). */
   bool array;
   nir_scalar index;
   unsigned log_stride;
};

/* base + u2u64(offset) with a 32-bit offset into a buffer binding (see
 * agx_lin_binding_base: the binding's range is what both cases below rely
 * on). */
static bool
split_address(nir_def *addr, nir_def **base, nir_def **offset)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64 || addr->num_components != 1 ||
       !agx_lin_is_op(s, nir_op_iadd))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar u = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (agx_lin_is_op(u, nir_op_u2u64) && !agx_lin_is_op(other, nir_op_u2u64) &&
          other.def->num_components == 1) {
         nir_scalar off = nir_scalar_chase_alu_src(u, 0);
         if (off.def->bit_size == 32 && off.def->num_components == 1 &&
             agx_lin_binding_base(other.def)) {
            *base = other.def;
            *offset = off.def;
            return true;
         }
      }
   }
   return false;
}

static unsigned
access_bit_size(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global
             ? nir_src_bit_size(intr->src[0])
             : intr->def.bit_size;
}

static unsigned
access_num_components(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global
             ? nir_src_num_components(intr->src[0])
             : intr->def.num_components;
}

static nir_src *
address_src(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global ? &intr->src[1]
                                                        : &intr->src[0];
}

static enum pipe_format
format_for(unsigned bit_size)
{
   switch (bit_size) {
   case 8:
      return PIPE_FORMAT_R8_UINT;
   case 16:
      return PIPE_FORMAT_R16_UINT;
   case 32:
      return PIPE_FORMAT_R32_UINT;
   default:
      UNREACHABLE("unsupported bit size");
   }
}

/* Replace an access by the native form base + index << shift + byte_offset. */
static void
emit_native(nir_builder *b, nir_intrinsic_instr *intr, nir_def *base,
            nir_def *index, unsigned shift, int32_t byte_offset, bool sext)
{
   const unsigned bit_size = access_bit_size(intr);
   const uint32_t mem_base =
      shift | ((uint32_t)(uint16_t)byte_offset << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
   const enum pipe_format format = format_for(bit_size);

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      nir_def_replace(&intr->def,
                      nir_load_agx(b, intr->def.num_components, bit_size, base,
                                   index, .access = nir_intrinsic_access(intr),
                                   .base = mem_base, .format = format,
                                   .sign_extend = sext));
      break;
   case nir_intrinsic_load_global_constant:
      nir_def_replace(&intr->def,
                      nir_load_constant_agx(b, intr->def.num_components,
                                            bit_size, base, index,
                                            .access = nir_intrinsic_access(intr),
                                            .base = mem_base, .format = format,
                                            .sign_extend = sext));
      break;
   default:
      nir_store_agx(b, intr->src[0].ssa, base, index,
                    .access = nir_intrinsic_access(intr), .base = mem_base,
                    .format = format, .sign_extend = sext);
      nir_instr_remove(&intr->instr);
      break;
   }
}

/* offset = amul(index, s) with a power-of-two stride the index scale covers. */
static bool
match_array(struct access *a)
{
   nir_scalar off = nir_scalar_chase_movs(nir_get_scalar(a->offset, 0));
   if (!agx_lin_is_op(off, nir_op_amul))
      return false;
   const unsigned format_shift = util_logbase2(access_bit_size(a->intr) / 8);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar stride = nir_scalar_chase_alu_src(off, i);
      nir_scalar index = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 1 - i));
      if (!nir_scalar_is_const(stride) || nir_scalar_is_const(index))
         continue;
      const uint64_t s = nir_scalar_as_uint(stride);
      if (!util_is_power_of_two_nonzero64(s))
         return false;
      const unsigned log_s = util_logbase2_64(s);
      if (log_s < format_shift || log_s > format_shift + 2)
         return false;
      a->array = true;
      a->index = index;
      a->log_stride = log_s;
      return true;
   }
   return false;
}

/* Case 1: base + u2u64(amul(iadd(i, #c), #s)).
 *
 * When full_u32_range is false (M5 2 GiB / INT32_MAX bindings), valid indices
 * satisfy 0 <= i + c < 2^31 / s:
 * - For s >= 2 (log_s >= 1), 0 <= i + c < 2^30 and |c| <= 16384, so i stays
 *   strictly within signed int32_t and sext(i) * s + c * s is exact for both
 *   positive and negative c.
 * - For s == 1 (log_s == 0), 0 <= i + c < 2^31, so sext(i) is exact whenever
 *   c >= 0 (i <= 2^31 - 1 and i >= -32767); negative c could wrap i to 2^31.
 *
 * When full_u32_range is true (AGX3B 4 GiB bindings), valid indices satisfy
 * 0 <= i + c < 2^32 / s:
 * - For s >= 4 (log_s >= 2), 0 <= i + c < 2^30 and |c| <= 8192, so i stays
 *   strictly within signed int32_t and sext(i) * s + c * s is exact for both
 *   positive and negative c.
 * - For s == 2 (log_s == 1), 0 <= i + c < 2^31, so sext(i) is exact whenever
 *   c >= 0 (i <= 2^31 - 1 and i >= -16384); negative c could wrap i to 2^31.
 * - For s == 1 (log_s == 0), valid i + c can reach 2^32 - 1, so skip. */
static bool
fold_array_element(nir_builder *b, struct access *a, bool full_u32_range)
{
   nir_scalar off = nir_scalar_chase_movs(nir_get_scalar(a->offset, 0));
   if (!agx_lin_is_op(off, nir_op_amul))
      return false;

   const unsigned bit_size = access_bit_size(a->intr);
   const unsigned format_shift = util_logbase2(bit_size / 8);

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar stride = nir_scalar_chase_alu_src(off, i);
      nir_scalar index = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 1 - i));
      if (!nir_scalar_is_const(stride) || !agx_lin_is_op(index, nir_op_iadd))
         continue;

      const uint64_t s = nir_scalar_as_uint(stride);
      if (!util_is_power_of_two_nonzero64(s))
         return false;
      const unsigned log_s = util_logbase2_64(s);
      if (log_s < format_shift || log_s > format_shift + 2)
         return false;
      if (full_u32_range && log_s == 0)
         return false;

      for (unsigned j = 0; j < 2; ++j) {
         nir_scalar k = nir_scalar_chase_alu_src(index, j);
         nir_scalar rest = nir_scalar_chase_alu_src(index, 1 - j);
         if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
            continue;
         const int64_t byte_offset = nir_scalar_as_int(k) * (int64_t)s;
         if (byte_offset < INT16_MIN || byte_offset > INT16_MAX)
            return false;
         if (byte_offset < 0 && (full_u32_range ? log_s == 1 : log_s == 0))
            return false;
         b->cursor = nir_before_instr(&a->intr->instr);
         emit_native(b, a->intr, a->base, nir_channel(b, rest.def, rest.comp),
                     log_s - format_shift, (int32_t)byte_offset, true);
         return true;
      }
      return false;
   }
   return false;
}

static bool
ends_invocation(nir_instr *instr)
{
   if (instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
      return true;
   default:
      return false;
   }
}

/* Largest power-of-two alignment 2^k (up to 2^31) guaranteed for 32-bit
 * scalar s in Z / 2^32 Z, or 1 if unaligned. */
static uint32_t
scalar_pow2_align(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return 1;
   if (nir_scalar_is_const(s)) {
      uint32_t c = (uint32_t)nir_scalar_as_uint(s);
      return c == 0 ? (1u << 31) : (c & (~c + 1u));
   }
   if (!depth || !nir_scalar_is_alu(s))
      return 1;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_amul:
   case nir_op_imul: {
      uint32_t a0 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      uint64_t prod = (uint64_t)a0 * (uint64_t)a1;
      return prod >= (1ull << 31) ? (1u << 31) : (uint32_t)prod;
   }
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 1;
      unsigned k = nir_scalar_as_uint(sh) & 31;
      uint32_t a0 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t shifted = (uint64_t)a0 << k;
      return shifted >= (1ull << 31) ? (1u << 31) : (uint32_t)shifted;
   }
   case nir_op_iand: {
      uint32_t a0 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MAX2(a0, a1);
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior: {
      uint32_t a0 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint32_t a1 = scalar_pow2_align(nir_scalar_chase_alu_src(s, 1), depth - 1);
      return MIN2(a0, a1);
   }
   default:
      return 1;
   }
}

/* Decompose additive 32-bit expression s (mod 2^32) into multiples of power-of-
 * two align plus an unsigned remainder bounded above by *rem_ub.
 * Since every multiple of align in Z / 2^32 Z is <= 2^32 - align, if the
 * accumulated remainder bound satisfies *rem_ub + span < align, then
 * (uint64_t)(uint32_t)(s) + span <= UINT32_MAX holds unconditionally for all
 * runtime inputs (zero carry across bit log2(align), hence zero 32-bit wrap). */
static bool
split_aligned_and_rem_ub(nir_shader *shader, struct hash_table *ranges,
                         nir_scalar s, uint32_t align, unsigned depth,
                         uint64_t *rem_ub)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s)) {
      uint32_t c = (uint32_t)nir_scalar_as_uint(s);
      *rem_ub += c & (align - 1);
      return true;
   }

   if (scalar_pow2_align(s, 8) >= align)
      return true;

   if (depth > 0 && nir_scalar_is_alu(s)) {
      nir_op op = nir_scalar_alu_op(s);
      if (op == nir_op_iadd) {
         return split_aligned_and_rem_ub(shader, ranges,
                                         nir_scalar_chase_alu_src(s, 0), align,
                                         depth - 1, rem_ub) &&
                split_aligned_and_rem_ub(shader, ranges,
                                         nir_scalar_chase_alu_src(s, 1), align,
                                         depth - 1, rem_ub);
      }
      if (op == nir_op_ior) {
         nir_scalar s0 = nir_scalar_chase_alu_src(s, 0);
         nir_scalar s1 = nir_scalar_chase_alu_src(s, 1);
         if (scalar_pow2_align(s0, 8) >= align) {
            uint32_t ub1 = nir_unsigned_upper_bound(shader, ranges, s1);
            if (ub1 < align) {
               *rem_ub += ub1;
               return true;
            }
         }
         if (scalar_pow2_align(s1, 8) >= align) {
            uint32_t ub0 = nir_unsigned_upper_bound(shader, ranges, s0);
            if (ub0 < align) {
               *rem_ub += ub0;
               return true;
            }
         }
      }
      if (op == nir_op_amul || op == nir_op_imul) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar sc = nir_scalar_chase_alu_src(s, i);
            nir_scalar idx = nir_scalar_chase_alu_src(s, 1 - i);
            if (!nir_scalar_is_const(sc))
               continue;
            uint64_t stride = nir_scalar_as_uint(sc);
            if (stride == 0)
               return true;
            uint32_t idx_ub = nir_unsigned_upper_bound(shader, ranges, idx);
            uint64_t prod = (uint64_t)idx_ub * stride;
            if (prod < align) {
               *rem_ub += prod;
               return true;
            }
            uint32_t s_align = (uint32_t)(stride & (~stride + 1ull));
            if (depth > 1 && s_align >= 2 && align >= s_align &&
                (align % s_align) == 0 && nir_scalar_is_alu(idx) &&
                nir_scalar_alu_op(idx) == nir_op_iadd) {
               uint32_t sub_align = align / s_align;
               if (sub_align == 1)
                  return true;
               uint64_t sub_rem = 0;
               if (split_aligned_and_rem_ub(shader, ranges, idx, sub_align,
                                            depth - 1, &sub_rem) &&
                   sub_rem <= UINT32_MAX / stride) {
                  uint64_t scaled = sub_rem * stride;
                  if (scaled < align) {
                     *rem_ub += scaled;
                     return true;
                  }
               }
            }
            return false;
         }
      }
   }

   uint32_t ub = nir_unsigned_upper_bound(shader, ranges, s);
   if (ub < align) {
      *rem_ub += ub;
      return true;
   }
   return false;
}

static uint64_t
scalar_u64_ub(nir_shader *shader, struct hash_table *ranges, nir_scalar s,
              unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return nir_scalar_as_uint(s);
   uint64_t ub = nir_unsigned_upper_bound(shader, ranges, s);
   if (ub < UINT32_MAX || !depth || !nir_scalar_is_alu(s))
      return ub;
   nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_amul || op == nir_op_imul) {
      uint64_t a = scalar_u64_ub(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b = scalar_u64_ub(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if (a == 0 || b == 0)
         return 0;
      if (a <= UINT32_MAX / b)
         return a * b;
   } else if (op == nir_op_iadd) {
      uint64_t a = scalar_u64_ub(shader, ranges, nir_scalar_chase_alu_src(s, 0), depth - 1);
      uint64_t b = scalar_u64_ub(shader, ranges, nir_scalar_chase_alu_src(s, 1), depth - 1);
      if (a <= UINT32_MAX - b)
         return a + b;
   }
   return UINT32_MAX;
}

/* Prove unconditionally that (uint64_t)(uint32_t)(off_min) + span <= UINT32_MAX
 * for every possible runtime value of off_min (even on speculative lanes and
 * full 4 GiB bindings). */
static bool
byte_offset_cannot_wrap(nir_shader *shader, struct hash_table *ranges,
                        nir_scalar off_min, uint64_t span)
{
   uint64_t ub = scalar_u64_ub(shader, ranges, off_min, 8);
   if (span <= UINT32_MAX && ub <= UINT32_MAX - span)
      return true;

   for (uint32_t align = 4; align <= 65536; align <<= 1) {
      if (span >= align)
         continue;
      uint64_t rem_ub = 0;
      if (split_aligned_and_rem_ub(shader, ranges, off_min, align, 8, &rem_ub) &&
          rem_ub + span < align)
         return true;
   }
   return false;
}

static bool
fold_block(nir_builder *b, nir_block *block, struct util_dynarray *list,
           struct hash_table *ranges, bool soft_fault, bool full_u32_range)
{
   bool progress = false;
   util_dynarray_clear(list);

   /* Accesses since the last instruction that can end the invocation. */
   unsigned segment = 0;
   struct util_dynarray segs;
   util_dynarray_init(&segs, NULL);

   nir_foreach_instr_safe(instr, block) {
      if (ends_invocation(instr)) {
         segment++;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_global &&
          intr->intrinsic != nir_intrinsic_load_global_constant &&
          intr->intrinsic != nir_intrinsic_store_global)
         continue;

      /* Native load_agx/store_agx only support 8/16/32-bit formats with 1..4
       * components and full-width stores (no write_mask). */
      const unsigned bit_size = access_bit_size(intr);
      const unsigned num_components = access_num_components(intr);
      if ((bit_size != 8 && bit_size != 16 && bit_size != 32) ||
          num_components == 0 || num_components > 4)
         continue;
      if (intr->intrinsic == nir_intrinsic_store_global &&
          nir_intrinsic_write_mask(intr) != nir_component_mask(num_components))
         continue;

      /* Without soft faults, a speculatable access may have been hoisted out
       * of the code that guarded it, so its offset need not be one the
       * program accesses. With soft faults (and unchecked offsets),
       * set_speculate() marks every access ACCESS_CAN_SPECULATE; folding
       * stays sound when byte-sibling groups sign-extend their shared index
       * (valid M5 buffer offsets lie in [0, 2^31), while full_u32_range skips
       * byte siblings entirely, so sext(X + cmin) + (c - cmin) == zext(X + c)
       * for every executed lane even if an earlier sibling was hoisted from a
       * guard, while soft faults absorb out-of-bounds reads on discarded
       * lanes). */
      if (!soft_fault && (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE))
         continue;

      struct access a = {.intr = intr};
      if (!split_address(address_src(intr)->ssa, &a.base, &a.offset))
         continue;

      a.lin = (struct lin){.valid = true};
      if (match_array(&a)) {
         lin_parse(&a.lin, a.index, 1, 8);
      } else {
         lin_parse(&a.lin, nir_get_scalar(a.offset, 0), 1, 8);
      }
      if (!a.lin.valid)
         continue;
      lin_normalize(&a.lin);
      if (a.lin.n == 0)
         continue;
      util_dynarray_append(list, a);
      util_dynarray_append(&segs, segment);
   }

   unsigned n = util_dynarray_num_elements(list, struct access);
   struct access *acc = list->data;
   unsigned *seg = segs.data;
   bool *done = calloc(n ? n : 1, sizeof(bool));

   for (unsigned i = 0; i < n; ++i) {
      if (done[i])
         continue;

      /* The group of i: same base and terms; array elements of one stride,
       * or byte-indexed offsets in one segment. */
      unsigned members[64], m = 0;
      uint32_t cmin = acc[i].lin.constant;
      for (unsigned j = i; j < n && m < ARRAY_SIZE(members); ++j) {
         if (done[j] || acc[j].base != acc[i].base ||
             acc[j].array != acc[i].array ||
             (acc[i].array ? acc[j].log_stride != acc[i].log_stride
                           : seg[j] != seg[i]) ||
             !lin_same_terms(&acc[i].lin, &acc[j].lin))
            continue;
         /* Keep the spread small enough for the byte offset. */
         int32_t d = (int32_t)(acc[j].lin.constant - acc[i].lin.constant);
         int64_t byte_d =
            acc[i].array ? (int64_t)d * (INT64_C(1) << acc[i].log_stride) : d;
         if (byte_d < -0x3fff || byte_d > 0x3fff)
            continue;
         members[m++] = j;
         if ((int32_t)(acc[j].lin.constant - cmin) < 0)
            cmin = acc[j].lin.constant;
      }
      for (unsigned k = 0; k < m; ++k)
         done[members[k]] = true;

      /* Replacing an earlier access of the block also replaced its result,
       * which may be what indexes this group (idx = a[i + 1]; b[idx] + b[idx + 3])
       * or a binding descriptor load that produced its base. Re-read the live
       * address and skip if the base or pattern no longer matches. */
      if (!split_address(address_src(acc[i].intr)->ssa, &acc[i].base,
                         &acc[i].offset) ||
          (acc[i].array && !match_array(&acc[i])))
         continue;

      bool distinct = false;
      for (unsigned k = 1; k < m; ++k)
         distinct |= acc[members[k]].lin.constant != acc[members[0]].lin.constant;
      if (m < 2 || !distinct) {
         /* A lone array element still folds its own constant addend. */
         if (acc[i].array && fold_array_element(b, &acc[i], full_u32_range))
            progress = true;
         continue;
      }

      if (acc[i].array) {
         /* Array elements X + c of one array, as unrolled iterations read
          * them: one index X + cmin, sign-extended, and non-negative byte
          * offsets (c - cmin) * stride. On full_u32_range (4 GiB bindings),
          * valid indices have 0 <= X + c < 2^32 / stride <= 2^31 whenever
          * log_stride >= 1, and X + cmin <= X + c keeps X + cmin in int32_t;
          * skip byte arrays (log_stride == 0) whose valid index can reach
          * 2^32 - 1. */
         if (full_u32_range && acc[i].log_stride == 0)
            continue;
         b->cursor = nir_before_instr(&acc[i].intr->instr);
         nir_def *index =
            nir_iadd_imm(b, nir_channel(b, acc[i].index.def, acc[i].index.comp),
                         (uint32_t)(cmin - acc[i].lin.constant));
         for (unsigned k = 0; k < m; ++k) {
            struct access *a = &acc[members[k]];
            const int64_t off =
               (int64_t)(int32_t)(a->lin.constant - cmin) *
               (INT64_C(1) << a->log_stride);
            const unsigned fs = util_logbase2(access_bit_size(a->intr) / 8);
            if (off < INT16_MIN || off > INT16_MAX)
               continue;
            emit_native(b, a->intr, acc[i].base, index, a->log_stride - fs,
                        (int32_t)off, true);
         }
         progress = true;
         continue;
      }

      bool any_speculative = false;
      for (unsigned k = 0; k < m; ++k)
         any_speculative |=
            (nir_intrinsic_access(acc[members[k]].intr) & ACCESS_CAN_SPECULATE) != 0;

      /* On full 4 GiB AGX3B bindings, byte-indexed siblings cannot be
       * sign-extended (valid offsets reach >= 2^31) and arbitrary wrapping
       * byte offsets (x + k) can cross 2^32. Fold them with a zero-extended
       * shared index only when the minimum sibling offset plus the group span
       * is unconditionally proven <= UINT32_MAX (no 32-bit carry possible). */
      if (full_u32_range) {
         uint64_t span = 0;
         int min_idx = -1;
         for (unsigned k = 0; k < m; ++k) {
            uint32_t disp = (uint32_t)(acc[members[k]].lin.constant - cmin);
            if (disp > span)
               span = disp;
            if (min_idx < 0 && acc[members[k]].lin.constant == cmin)
               min_idx = (int)members[k];
         }
         nir_def *min_base = NULL, *min_offset = NULL;
         if (min_idx < 0 ||
             !split_address(address_src(acc[min_idx].intr)->ssa, &min_base,
                            &min_offset) ||
             !byte_offset_cannot_wrap(b->shader, ranges,
                                      nir_get_scalar(min_offset, 0), span))
            continue;
      }

      /* The shared index X + cmin, computed at the first access (i): its
       * offset value dominates every later one in the block. On M5 (2 GiB
       * bindings), sign-extend the shared index when any member is speculatable
       * so a hoisted earlier sibling (e.g. X = -1 while X + 1 = 0 executes)
       * cannot wrap the executed lane past 2^32; under full_u32_range, the
       * modular/range check above guarantees zero 32-bit wrap unconditionally,
       * keeping the shared index zero-extended for all 4 GiB offsets. */
      b->cursor = nir_before_instr(&acc[i].intr->instr);
      nir_def *index = nir_iadd_imm(b, acc[i].offset,
                                    (uint32_t)(cmin - acc[i].lin.constant));
      for (unsigned k = 0; k < m; ++k) {
         struct access *a = &acc[members[k]];
         emit_native(b, a->intr, acc[i].base, index,
                     access_bit_size(a->intr) == 8 ? 0
                                                   : AGX_NIR_MEMORY_INDEX_BYTES,
                     (int32_t)(a->lin.constant - cmin),
                     full_u32_range ? false : any_speculative);
      }
      progress = true;
   }

   free(done);
   util_dynarray_fini(&segs);
   return progress;
}

bool
agx_nir_fold_m5_offsets_ex(nir_shader *shader, bool soft_fault,
                           bool full_u32_range)
{
   bool any = false;
   struct util_dynarray list;
   util_dynarray_init(&list, NULL);

   nir_foreach_function_impl(impl, shader) {
      nir_index_ssa_defs(impl);
      nir_builder b = nir_builder_create(impl);
      struct hash_table *ranges =
         full_u32_range ? _mesa_pointer_hash_table_create(NULL) : NULL;
      bool progress = false;
      nir_foreach_block(block, impl)
         progress |=
            fold_block(&b, block, &list, ranges, soft_fault, full_u32_range);
      if (ranges)
         _mesa_hash_table_destroy(ranges, NULL);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   util_dynarray_fini(&list);
   return any;
}

bool
agx_nir_fold_m5_offsets(nir_shader *shader, bool soft_fault)
{
   return agx_nir_fold_m5_offsets_ex(shader, soft_fault, false);
}
