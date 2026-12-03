/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
#include "nir.h"
#include "nir_intrinsics.h"
#include "nir_opcodes.h"

struct match {
   nir_scalar base, offset;
   bool sign_extend;
   uint8_t shift;
   int16_t byte_offset;
};

struct lower_address_options {
   bool byte_indices;
   bool byte_offsets;
   bool checked_offsets;
   bool full_u32_range;
   nir_shader *shader;
   struct hash_table *ranges;
};

/* Whether value = x << amount (or x * 2^amount), a 32-bit result, equals x
 * scaled by 2^amount in 64 bits after the access's extension: the product
 * must not wrap, unsigned for a zero-extended index or signed for a
 * sign-extended one. Either the instruction says so, or x is small enough.
 *
 * Where offsets are bounds-checked in software, the check tests value as it
 * is, wrapped or not, and the access must go where the check looked. A no-wrap
 * flag comes from the shader (SPIR-V NoUnsignedWrap/NoSignedWrap), and a
 * shader that breaks that promise must still not reach past its buffers, so
 * there only the range of x counts.
 */
static bool
scale_is_exact(const struct lower_address_options *options, nir_scalar value,
               nir_scalar x, unsigned amount, bool sign_extend)
{
   if (amount == 0)
      return true;

   nir_alu_instr *alu = nir_def_as_alu(value.def);
   if (!options->checked_offsets &&
       (sign_extend ? alu->no_signed_wrap : alu->no_unsigned_wrap))
      return true;

   /* A nonnegative x below 2^(31 - amount) also has no signed wrap. */
   const uint32_t limit = (sign_extend ? INT32_MAX : UINT32_MAX) >> amount;
   return nir_unsigned_upper_bound(options->shader, options->ranges, x) <=
          limit;
}

/* Take value = x << amount as an index at scale amount: x itself where that
 * is exact, and otherwise value >> amount, which is: the low amount bits of
 * value are zero, and a logical shift (arithmetic for a sign-extended index)
 * gives back ext(value) once the access scales it again. That costs one
 * 32-bit shift, shared by every access to value, instead of adding the
 * address in 64-bit ALU.
 */
static void
take_scaled(nir_builder *b, const struct lower_address_options *options,
            nir_scalar value, nir_scalar x, unsigned amount, bool sign_extend,
            bool allow_byte_index, nir_scalar *offset, uint8_t *shift)
{
   if (scale_is_exact(options, value, x, amount, sign_extend)) {
      *offset = x;
      *shift = amount;
   } else if (allow_byte_index && !sign_extend) {
      /* On AGX3, an unscaled byte index addresses base + zext(value) directly
       * without shifting value right by amount just to scale it back up. */
      *offset = value;
      *shift = 0;
   } else {
      nir_def *v = nir_channel(b, value.def, value.comp);
      *offset = nir_get_scalar(
         sign_extend ? nir_ishr_imm(b, v, amount) : nir_ushr_imm(b, v, amount),
         0);
      *shift = amount;
   }
}

static void
peel_scaled_u32(nir_builder *b, const struct lower_address_options *options,
                nir_scalar *offset, uint8_t *shift, unsigned max_shift,
                bool sign_extend, bool allow_byte_index)
{
   nir_scalar value = nir_scalar_chase_movs(*offset);
   if (!nir_scalar_is_alu(value))
      return;

   const nir_op op = nir_scalar_alu_op(value);
   if (op == nir_op_ishl) {
      nir_scalar amount = nir_scalar_chase_alu_src(value, 1);
      if (nir_scalar_is_const(amount) &&
          nir_scalar_as_uint(amount) <= max_shift)
         take_scaled(b, options, value, nir_scalar_chase_alu_src(value, 0),
                     nir_scalar_as_uint(amount), sign_extend, allow_byte_index,
                     offset, shift);
      return;
   }

   if (op != nir_op_imul)
      return;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar factor = nir_scalar_chase_alu_src(value, i);
      if (!nir_scalar_is_const(factor))
         continue;

      const uint64_t raw = nir_scalar_as_uint(factor);
      if (!util_is_power_of_two_nonzero(raw))
         continue;

      const unsigned amount = util_logbase2(raw);
      if (amount <= max_shift)
         take_scaled(b, options, value, nir_scalar_chase_alu_src(value, 1 - i),
                     amount, sign_extend, allow_byte_index, offset, shift);
      return;
   }
}

static nir_scalar
strip_zero_shift(nir_scalar value)
{
   value = nir_scalar_chase_movs(value);
   while (nir_scalar_is_alu(value) &&
          nir_scalar_alu_op(value) == nir_op_ishl) {
      nir_scalar amount = nir_scalar_chase_alu_src(value, 1);
      if (!nir_scalar_is_const(amount) || nir_scalar_as_uint(amount) != 0)
         break;
      value = nir_scalar_chase_alu_src(value, 0);
   }
   return value;
}

/* Recover the native 32-bit index from an address-sized zero extension.
 * agx_nir_fuse_lea may wrap this in a 64-bit LEA before this pass gets to
 * select the load's base-plus-index addressing mode.
 */
static bool
peel_u2u64_index(nir_builder *b, const struct lower_address_options *options,
                 nir_scalar wide, nir_scalar *narrow, uint8_t *shift,
                 unsigned max_shift, bool allow_byte_index)
{
   wide = strip_zero_shift(wide);
   if (!nir_scalar_is_alu(wide) || nir_scalar_alu_op(wide) != nir_op_u2u64)
      return false;

   *narrow = nir_scalar_chase_alu_src(wide, 0);
   if (narrow->def->bit_size != 32)
      return false;

   peel_scaled_u32(b, options, narrow, shift, max_shift, false,
                   allow_byte_index);
   return true;
}

/* An index o = x << a whose shift is beyond the access's scale (a vec4 of
 * words at x * 128, say) is not taken as an index, and the access then adds
 * the whole 64-bit address in ALU. Since the low a bits of o are zero, index
 * with o >> (max_shift - shift) at the full scale instead: one 32-bit shift,
 * shared by every access to o, in place of a 64-bit add per access.
 *
 * The extension happens to o itself, so shift o rather than x: o wraps at
 * 2^32 (and a signed o changes sign at 2^31) exactly where the shader's own
 * 32-bit arithmetic does, and a logical shift for a zero-extended index or an
 * arithmetic one for a sign-extended index gives back ext(o) once the access
 * scales it by max_shift - shift again.
 */
static bool
rescale_wide_shift(nir_builder *b, nir_scalar *offset, unsigned *shift,
                   unsigned max_shift, bool sign_extend)
{
   nir_scalar value = nir_scalar_chase_movs(*offset);
   if (value.def->bit_size != 32 || !nir_scalar_is_alu(value) ||
       nir_scalar_alu_op(value) != nir_op_ishl)
      return false;

   nir_scalar amount = nir_scalar_chase_alu_src(value, 1);
   if (!nir_scalar_is_const(amount))
      return false;

   const unsigned a = nir_scalar_as_uint(amount) & 31;
   if (*shift + a <= max_shift || *shift >= max_shift)
      return false;

   nir_def *o = nir_channel(b, value.def, value.comp);
   const unsigned rest = max_shift - *shift;
   nir_def *index =
      sign_extend ? nir_ishr_imm(b, o, rest) : nir_ushr_imm(b, o, rest);
   *offset = nir_get_scalar(index, 0);
   *shift = max_shift;
   return true;
}

/* nir_lower_explicit_io scales each array index by its stride with amul. A
 * valid access has a nonnegative array index, so every such product is
 * nonnegative, and since UBOs and SSBOs are limited to INT32_MAX bytes their
 * sum stays below 2^31 (see the relaxed lea rules in agx_nir_algebraic.py).
 * With checked offsets no amul is left (see agx_nir_lower_address), since an
 * access a software bounds check let through need not be valid.
 */
static bool
is_amul_sum(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 8 || !nir_scalar_is_alu(s))
      return false;

   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_amul)
      return true;

   return op == nir_op_iadd &&
          is_amul_sum(nir_scalar_chase_alu_src(s, 0), depth + 1) &&
          is_amul_sum(nir_scalar_chase_alu_src(s, 1), depth + 1);
}

static bool
instr_dominates(nir_instr *a, nir_instr *b)
{
   if (a->block != b->block)
      return nir_block_dominates(a->block, b->block);

   for (nir_instr *it = a; it != NULL; it = nir_instr_next(it)) {
      if (it == b)
         return true;
   }

   return false;
}

/* Whether value is an index some memory access is addressed with */
static bool
used_as_index(nir_def *value)
{
   nir_foreach_use(use, value) {
      nir_instr *user = nir_src_use_instr(use);
      if (user->type == nir_instr_type_alu) {
         nir_op op = nir_instr_as_alu(user)->op;
         if (op == nir_op_ulea_agx || op == nir_op_ilea_agx)
            return true;
      } else if (user->type == nir_instr_type_intrinsic) {
         switch (nir_instr_as_intrinsic(user)->intrinsic) {
         case nir_intrinsic_load_agx:
         case nir_intrinsic_load_constant_agx:
         case nir_intrinsic_store_agx:
            return true;
         default:
            break;
         }
      }
   }

   return false;
}

/*
 * The index scale has room for up to two doublings beyond the element size,
 * and the bounds that let a power-of-two stride move into the scale hold for
 * any power-of-two factor of the stride. So an access to an array element at
 * index * stride may as well use index * (stride >> t), scaled by t more:
 * accesses to one element at different alignments then share one index
 * register. Only take an index * (stride >> t) that the program computes
 * before this access to address memory with already. A new one would be
 * merged with any equal value, and another value could be one computed far
 * away for another purpose, which would then stay live all the way here.
 */
static bool
existing_index_multiple(nir_intrinsic_instr *access, nir_scalar index,
                        uint64_t stride, unsigned max_t, unsigned *t_out,
                        nir_scalar *out)
{
   for (unsigned t = MIN2(max_t, ffsll(stride) - 1); t > 0; --t) {
      const uint64_t k = stride >> t;

      if (k == 1) {
         *t_out = t;
         *out = index;
         return true;
      }

      nir_foreach_use(use, index.def) {
         nir_instr *user = nir_src_use_instr(use);
         if (user->type != nir_instr_type_alu)
            continue;

         nir_alu_instr *alu = nir_instr_as_alu(user);
         if ((alu->op != nir_op_amul && alu->op != nir_op_imul) ||
             alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;

         nir_scalar mul = nir_get_scalar(&alu->def, 0);
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar x = nir_scalar_chase_alu_src(mul, i);
            nir_scalar c = nir_scalar_chase_alu_src(mul, 1 - i);
            if (x.def == index.def && x.comp == index.comp &&
                nir_scalar_is_const(c) && nir_scalar_as_uint(c) == k &&
                used_as_index(&alu->def) &&
                instr_dominates(user, &access->instr)) {
               *t_out = t;
               *out = mul;
               return true;
            }
         }
      }
   }

   return false;
}

static bool
block_is_lone_break(const nir_block *block)
{
   const nir_instr *last = nir_block_last_instr((nir_block *)block);
   return last && last == nir_block_first_instr((nir_block *)block) &&
          last->type == nir_instr_type_jump &&
          nir_instr_as_jump(last)->type == nir_jump_break;
}

static bool
cf_list_is_lone_break(const struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   const nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head_const(list), node);
   return node->type == nir_cf_node_block &&
          block_is_lone_break(nir_cf_node_as_block(node));
}

static bool
cf_list_is_empty_block(const struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   const nir_cf_node *node =
      exec_node_data(nir_cf_node, exec_list_get_head_const(list), node);
   return node->type == nir_cf_node_block &&
          exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
}

static bool
scalars_equal(nir_scalar a, nir_scalar b)
{
   a = nir_scalar_chase_movs(a);
   b = nir_scalar_chase_movs(b);
   return a.def == b.def && a.comp == b.comp;
}

/* Match `bcsel(uge(N, K), iadd(N, -M), 0)` or `bcsel(ult(N, K), 0, iadd(N, -M))`
 * with `0 < M <= K`: when N >= K, N - M does not underflow and is at most
 * UINT32_MAX - M; when N < K, the result is 0. */
static bool u32_limit_upper_bound_rec(nir_scalar limit, unsigned depth,
                                      uint32_t *max_out);

static bool
u32_limit_upper_bound(nir_scalar limit, uint32_t *max_out)
{
   return u32_limit_upper_bound_rec(limit, 4, max_out);
}

static bool
u32_limit_upper_bound_rec(nir_scalar limit, unsigned depth, uint32_t *max_out)
{
   limit = nir_scalar_chase_movs(limit);
   if (limit.def->bit_size != 32)
      return false;

   if (nir_scalar_is_const(limit)) {
      *max_out = (uint32_t)nir_scalar_as_uint(limit);
      return true;
   }

   if (!depth || !nir_scalar_is_alu(limit))
      return false;

   const nir_op op = nir_scalar_alu_op(limit);
   if (op == nir_op_iand) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar k = nir_scalar_chase_alu_src(limit, i);
         if (nir_scalar_is_const(k)) {
            *max_out = (uint32_t)nir_scalar_as_uint(k);
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_umin) {
      uint32_t ub0 = UINT32_MAX, ub1 = UINT32_MAX;
      bool ok0 = u32_limit_upper_bound_rec(nir_scalar_chase_alu_src(limit, 0),
                                           depth - 1, &ub0);
      bool ok1 = u32_limit_upper_bound_rec(nir_scalar_chase_alu_src(limit, 1),
                                           depth - 1, &ub1);
      if (ok0 || ok1) {
         *max_out = MIN2(ub0, ub1);
         return true;
      }
      return false;
   }

   if (op == nir_op_imul) {
      uint32_t ub0, ub1;
      if (u32_limit_upper_bound_rec(nir_scalar_chase_alu_src(limit, 0),
                                    depth - 1, &ub0) &&
          u32_limit_upper_bound_rec(nir_scalar_chase_alu_src(limit, 1),
                                    depth - 1, &ub1)) {
         uint64_t prod = (uint64_t)ub0 * (uint64_t)ub1;
         if (prod <= UINT32_MAX) {
            *max_out = (uint32_t)prod;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_ishl) {
      nir_scalar sh = nir_scalar_chase_alu_src(limit, 1);
      uint32_t ub0;
      if (nir_scalar_is_const(sh) &&
          u32_limit_upper_bound_rec(nir_scalar_chase_alu_src(limit, 0),
                                    depth - 1, &ub0)) {
         unsigned k = (unsigned)nir_scalar_as_uint(sh) & 31u;
         if (ub0 <= (UINT32_MAX >> k)) {
            *max_out = ub0 << k;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_u2u32) {
      nir_scalar narrow = nir_scalar_chase_alu_src(limit, 0);
      if (narrow.def->bit_size < 32) {
         *max_out = (uint32_t)BITFIELD_MASK(narrow.def->bit_size);
         return true;
      }
      return false;
   }

   if (op == nir_op_ushr) {
      nir_scalar s = nir_scalar_chase_alu_src(limit, 1);
      if (nir_scalar_is_const(s)) {
         unsigned sh = (unsigned)nir_scalar_as_uint(s) & 31u;
         if (sh > 0) {
            *max_out = UINT32_MAX >> sh;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_usub_sat) {
      nir_scalar m = nir_scalar_chase_alu_src(limit, 1);
      if (nir_scalar_is_const(m)) {
         *max_out = UINT32_MAX - (uint32_t)nir_scalar_as_uint(m);
         return true;
      }
      return false;
   }

   if (op != nir_op_bcsel)
      return false;

   nir_scalar cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 0));
   nir_scalar tval = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 1));
   nir_scalar fval = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 2));
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op cop = nir_scalar_alu_op(cond);
   nir_scalar adj, zero;
   if (cop == nir_op_uge) {
      adj = tval;
      zero = fval;
   } else if (cop == nir_op_ult) {
      adj = fval;
      zero = tval;
   } else {
      return false;
   }

   if (!nir_scalar_is_const(zero) || nir_scalar_as_uint(zero) != 0)
      return false;

   nir_scalar n_cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar k_cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (n_cmp.def->bit_size != 32 || !nir_scalar_is_const(k_cmp) ||
       !nir_scalar_is_alu(adj) || nir_scalar_alu_op(adj) != nir_op_iadd)
      return false;

   const uint32_t k_val = (uint32_t)nir_scalar_as_uint(k_cmp);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar add_n = nir_scalar_chase_alu_src(adj, i);
      nir_scalar add_c = nir_scalar_chase_alu_src(adj, 1 - i);
      if (!scalars_equal(add_n, n_cmp) || !nir_scalar_is_const(add_c))
         continue;
      const int64_t add_signed = nir_scalar_as_int(add_c);
      if (add_signed < 0) {
         const uint64_t m_val = (uint64_t)(-add_signed);
         if (m_val > 0 && m_val <= k_val) {
            *max_out = UINT32_MAX - (uint32_t)m_val;
            return true;
         }
      }
   }
   return false;
}

static bool
s32_limit_upper_bound(nir_scalar limit, int32_t *max_out)
{
   limit = nir_scalar_chase_movs(limit);
   if (limit.def->bit_size != 32)
      return false;

   if (nir_scalar_is_const(limit)) {
      *max_out = (int32_t)nir_scalar_as_int(limit);
      return true;
   }

   if (!nir_scalar_is_alu(limit))
      return false;

   const nir_op op = nir_scalar_alu_op(limit);
   if (op == nir_op_ishr) {
      nir_scalar s = nir_scalar_chase_alu_src(limit, 1);
      if (nir_scalar_is_const(s)) {
         unsigned sh = (unsigned)nir_scalar_as_uint(s) & 31u;
         if (sh > 0) {
            *max_out = INT32_MAX >> sh;
            return true;
         }
      }
      return false;
   }

   if (op == nir_op_ushr) {
      nir_scalar s = nir_scalar_chase_alu_src(limit, 1);
      if (nir_scalar_is_const(s)) {
         unsigned sh = (unsigned)nir_scalar_as_uint(s) & 31u;
         if (sh > 0) {
            *max_out = (int32_t)(UINT32_MAX >> sh);
            return true;
         }
      }
      return false;
   }

   if (op != nir_op_bcsel)
      return false;

   nir_scalar cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 0));
   nir_scalar tval = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 1));
   nir_scalar fval = nir_scalar_chase_movs(nir_scalar_chase_alu_src(limit, 2));
   if (!nir_scalar_is_alu(cond))
      return false;

   nir_op cop = nir_scalar_alu_op(cond);
   nir_scalar adj, minv;
   if (cop == nir_op_ige) {
      adj = tval;
      minv = fval;
   } else if (cop == nir_op_ilt) {
      adj = fval;
      minv = tval;
   } else {
      return false;
   }

   if (!nir_scalar_is_const(minv) || nir_scalar_as_int(minv) != INT32_MIN)
      return false;

   nir_scalar n_cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar k_cmp = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   if (n_cmp.def->bit_size != 32 || !nir_scalar_is_const(k_cmp) ||
       !nir_scalar_is_alu(adj) || nir_scalar_alu_op(adj) != nir_op_iadd)
      return false;

   const int64_t k_bound = nir_scalar_as_int(k_cmp);
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar add_n = nir_scalar_chase_alu_src(adj, i);
      nir_scalar add_c = nir_scalar_chase_alu_src(adj, 1 - i);
      if (!scalars_equal(add_n, n_cmp) || !nir_scalar_is_const(add_c))
         continue;
      const int64_t add_signed = nir_scalar_as_int(add_c);
      if (add_signed < 0) {
         const int64_t m_val = -add_signed;
         if (m_val > 0 && k_bound >= (int64_t)INT32_MIN + m_val) {
            *max_out = (int32_t)((int64_t)INT32_MAX - m_val);
            return true;
         }
      }
   }
   return false;
}

static bool
loop_iv_nonneg_step(nir_loop *loop, nir_scalar rest, uint32_t *step_out)
{
   nir_block *header = nir_loop_first_block(loop);
   nir_instr *def_instr = nir_def_instr(rest.def);
   if (def_instr->type != nir_instr_type_phi || def_instr->block != header)
      return false;

   nir_phi_instr *phi = nir_instr_as_phi(def_instr);
   if (exec_list_length(&phi->srcs) != 2)
      return false;
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_src *init_src = nir_phi_get_src_from_block(phi, pre);
   nir_phi_src *back_src = nir_phi_get_src_from_block(phi, latch);
   if (!init_src || !back_src)
      return false;

   nir_scalar init =
      nir_scalar_chase_movs(nir_get_scalar(init_src->src.ssa, rest.comp));
   if (!nir_scalar_is_const(init) || nir_scalar_as_int(init) < 0)
      return false;

   nir_scalar back =
      nir_scalar_chase_movs(nir_get_scalar(back_src->src.ssa, rest.comp));
   if (!nir_scalar_is_alu(back) || nir_scalar_alu_op(back) != nir_op_iadd)
      return false;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar s_iv = nir_scalar_chase_alu_src(back, i);
      nir_scalar s_step = nir_scalar_chase_alu_src(back, 1 - i);
      if (scalars_equal(s_iv, rest) && nir_scalar_is_const(s_step)) {
         int64_t st = nir_scalar_as_int(s_step);
         if (st > 0 && st <= INT32_MAX) {
            *step_out = (uint32_t)st;
            return true;
         }
      }
   }
   return false;
}

static unsigned known_trailing_zeros(nir_scalar s, unsigned depth);

static unsigned
src_trailing_zeros(nir_scalar s, unsigned i, unsigned depth)
{
   nir_scalar src = nir_scalar_chase_alu_src(s, i);
   return src.def->bit_size == 32 ? known_trailing_zeros(src, depth - 1) : 0;
}

/* Unconditional lower bound on the trailing zero bits of a 32-bit scalar,
 * holding for every possible bit pattern including wrapping arithmetic. */
static unsigned
known_trailing_zeros(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s)) {
      uint32_t v = (uint32_t)nir_scalar_as_uint(s);
      return v ? (unsigned)(ffs((int)v) - 1) : 32u;
   }
   if (!depth || !nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return 0;

   switch (nir_scalar_alu_op(s)) {
   case nir_op_mov:
      return src_trailing_zeros(s, 0, depth);
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor:
      return MIN2(src_trailing_zeros(s, 0, depth),
                  src_trailing_zeros(s, 1, depth));
   case nir_op_iand:
      return MAX2(src_trailing_zeros(s, 0, depth),
                  src_trailing_zeros(s, 1, depth));
   case nir_op_imul:
      return MIN2(src_trailing_zeros(s, 0, depth) +
                     src_trailing_zeros(s, 1, depth),
                  32u);
   case nir_op_amul:
      return MIN2(MIN2(src_trailing_zeros(s, 0, depth), 24u) +
                     MIN2(src_trailing_zeros(s, 1, depth), 24u),
                  32u);
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      return MIN2(src_trailing_zeros(s, 0, depth) +
                     ((unsigned)nir_scalar_as_uint(sh) & 31u),
                  32u);
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(sh))
         return 0;
      unsigned bits = (unsigned)nir_scalar_as_uint(sh) & 31u;
      unsigned tz = src_trailing_zeros(s, 0, depth);
      return tz >= 32u ? 32u : (tz > bits ? tz - bits : 0u);
   }
   case nir_op_uadd_sat: {
      /* uadd_sat(a, const_k) cannot saturate if k fits in a's known zero low
       * bits, in which case it equals a + k and keeps min(tz(a), tz(k)). */
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
         return 0;
      nir_scalar rest = nir_scalar_is_const(a) ? b : a;
      uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      unsigned tz_r = rest.def->bit_size == 32 ? known_trailing_zeros(rest, depth - 1) : 0;
      if (tz_r >= 32u || (tz_r > 0 && k < (1u << tz_r)))
         return MIN2(tz_r, k ? (unsigned)(ffs((int)k) - 1) : 32u);
      return 0;
   }
   case nir_op_bcsel:
      return MIN2(src_trailing_zeros(s, 1, depth),
                  src_trailing_zeros(s, 2, depth));
   default:
      return 0;
   }
}

/* Prove that `(uint32_t)rest + uc` cannot wrap modulo 2^32 at `access`, so
 * `zext(rest + uc) * scale == zext(rest) * scale + uc * scale` holds even for
 * full 4 GiB (`UINT32_MAX`) buffer ranges without sign-extending `rest`.
 *
 * With checked offsets, only unconditional 32-bit arithmetic identities are
 * trusted (never untrusted SPIR-V no_unsigned_wrap flags or CFG guards that
 * could be violated by speculative execution). */
static bool
u32_add_no_wrap(const struct lower_address_options *options,
                nir_intrinsic_instr *access, nir_scalar add_scalar,
                nir_scalar rest, uint32_t uc)
{
   if (uc == 0)
      return true;

   if (!options->checked_offsets &&
       nir_def_as_alu(add_scalar.def)->no_unsigned_wrap)
      return true;

   uint32_t max_rest = 0;
   if (u32_limit_upper_bound(rest, &max_rest) && max_rest <= UINT32_MAX - uc)
      return true;

   /* Narrow unsigned extensions (u8/u16 -> u32) cannot wrap when adding small c. */
   if (nir_scalar_is_alu(rest) && nir_scalar_alu_op(rest) == nir_op_u2u32) {
      nir_scalar narrow = nir_scalar_chase_alu_src(rest, 0);
      if (narrow.def->bit_size < 32 &&
          BITFIELD_MASK(narrow.def->bit_size) <= UINT32_MAX - uc)
         return true;
   }

   /* Low zero bits guarantee rest <= UINT32_MAX - ((1u << tz) - 1), so adding
    * any uc < (1u << tz) cannot carry out of bit 31 for any 32-bit input. */
   const unsigned tz = known_trailing_zeros(rest, 6);
   if (tz >= 32u || (tz > 0 && uc < (1u << tz)))
      return true;

   if (options->checked_offsets)
      return false;

   /* Walk enclosing loops looking for a top-tested exit guard that bounds
    * `rest` below a limit guaranteeing `rest + uc <= UINT32_MAX`. */
   for (nir_cf_node *node = access->instr.block->cf_node.parent; node;
        node = node->parent) {
      if (node->type != nir_cf_node_loop)
         continue;

      nir_loop *loop = nir_cf_node_as_loop(node);
      nir_block *header = nir_loop_first_block(loop);
      if (access->instr.block == header)
         continue;

      nir_cf_node *first = nir_cf_node_next(&header->cf_node);
      if (!first || first->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(first);
      bool break_in_then;
      if (cf_list_is_lone_break(&nif->then_list) &&
          cf_list_is_empty_block(&nif->else_list))
         break_in_then = true;
      else if (cf_list_is_lone_break(&nif->else_list) &&
               cf_list_is_empty_block(&nif->then_list))
         break_in_then = false;
      else
         continue;

      /* Ensure `access` is not inside the break `if` itself. */
      bool in_break_if = false;
      for (nir_cf_node *p = &access->instr.block->cf_node; p && p != node;
           p = p->parent) {
         if (p == &nif->cf_node) {
            in_break_if = true;
            break;
         }
      }
      if (in_break_if)
         continue;

      nir_scalar cond = nir_scalar_resolved(nif->condition.ssa, 0);
      bool neg = false;
      while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
         neg = !neg;
         cond = nir_scalar_chase_alu_src(cond, 0);
      }
      if (!nir_scalar_is_alu(cond))
         continue;

      /* `continue_on_true`: loop body runs when `cond` is true. */
      const bool continue_on_true = (break_in_then == neg);
      const nir_op cop = nir_scalar_alu_op(cond);
      if (cop != nir_op_ult && cop != nir_op_uge && cop != nir_op_ilt &&
          cop != nir_op_ige)
         continue;
      nir_scalar lhs = nir_scalar_chase_alu_src(cond, 0);
      nir_scalar rhs = nir_scalar_chase_alu_src(cond, 1);

      /* Check unsigned `rest < limit`. */
      bool is_ult = (continue_on_true && cop == nir_op_ult) ||
                    (!continue_on_true && cop == nir_op_uge);
      if (is_ult && scalars_equal(lhs, rest)) {
         uint32_t max_limit = 0;
         if (u32_limit_upper_bound(rhs, &max_limit)) {
            if (max_limit == 0 || uc <= UINT32_MAX - (max_limit - 1u))
               return true;
         }
      }

      /* Check signed non-negative IV `0 <= rest < limit`. */
      bool is_ilt = (continue_on_true && cop == nir_op_ilt) ||
                    (!continue_on_true && cop == nir_op_ige);
      if (is_ilt && scalars_equal(lhs, rest)) {
         uint32_t step = 0;
         int32_t max_s32 = 0;
         if (loop_iv_nonneg_step(loop, rest, &step) &&
             s32_limit_upper_bound(rhs, &max_s32)) {
            if (max_s32 <= 0)
               return true;
            const int64_t max_rest = (int64_t)max_s32 - 1;
            if (max_rest + (int64_t)step <= INT32_MAX &&
                max_rest + (int64_t)uc <= INT32_MAX)
               return true;
         }
      }
   }

   return false;
}

/* Prove that the 32-bit sum rest + c does not overflow as a signed integer.
 * As in scale_is_exact(), a no-wrap flag counts only without checked offsets.
 */
static bool
s32_add_no_wrap(const struct lower_address_options *options,
                nir_scalar add_scalar, nir_scalar rest, int64_t c)
{
   if (!options->checked_offsets &&
       nir_def_as_alu(add_scalar.def)->no_signed_wrap)
      return true;

   /* A nonnegative rest only overflows upwards. */
   return nir_unsigned_upper_bound(options->shader, options->ranges, rest) <=
          INT32_MAX - MAX2(c, 0);
}

/* AGX3C loads and stores add a signed 16-bit byte offset after scaling the
 * index, so a constant addend in the index -- a struct member or a constant
 * array element -- needs no ALU. The split must not change any valid address:
 *
 * - A sign-extended index gives sext(x + c) = sext(x) + c unless x + c
 *   overflows. An index cast from unsigned arithmetic may overflow in a valid
 *   address, so fold only where s32_add_no_wrap() proves it does not.
 * - A zero-extended index gives zext(x + c) = zext(x) + c only if x + c does
 *   not wrap. An amul sum x is nonnegative and below 2^31 for a valid access,
 *   so this holds for c >= 0; likewise when u32_add_no_wrap() proves x + c
 *   cannot wrap 32-bit unsigned. Any other x may be negative (a reversed index
 *   N - i folds to c + -i), so leave it alone.
 * - An array index i + c scaled by amul is, for a valid access, nonnegative
 *   and below 2^31 / stride, so as signed integers (i + c) * stride equals
 *   sext(i) * stride + c * stride. The index becomes the 32-bit i * stride,
 *   which for c < 0 exceeds the valid offset by up to 32 KiB (the byte offset's
 *   range) and so can pass 2^31 in the last 32 KiB of a 2 GiB buffer, at any
 *   stride. Only where the access then scales the index (a 16-bit or wider
 *   element) is that product below 2^30 + 2^14, so require c >= 0 at a byte
 *   scale.
 *
 * The same bounds let a power-of-two stride move into the index scale.
 */
/* Strip `iand(inner, const_mask)` when every zero bit of const_mask is already
 * known zero in inner (e.g. ByteAddressBuffer's `off & ~3` on an aligned
 * offset). This is an unconditional 32-bit identity. */
static nir_scalar
strip_redundant_low_mask(nir_scalar s)
{
   while (s.def->bit_size == 32 && nir_scalar_is_alu(s) &&
          nir_scalar_alu_op(s) == nir_op_iand) {
      bool stripped = false;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar m = nir_scalar_chase_alu_src(s, i);
         nir_scalar inner = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1 - i));
         if (!nir_scalar_is_const(m))
            continue;
         uint32_t cleared = ~(uint32_t)nir_scalar_as_uint(m);
         unsigned tz = known_trailing_zeros(inner, 6);
         if (cleared == 0 || tz >= 32u || (tz > 0 && cleared < (1u << tz))) {
            s = inner;
            stripped = true;
            break;
         }
      }
      if (!stripped)
         break;
   }
   return s;
}

static void
fold_byte_offset(nir_builder *b, const struct lower_address_options *options,
                 nir_intrinsic_instr *access, struct match *match,
                 unsigned format_shift, unsigned max_shift)
{
   if (match->offset.def == NULL)
      return;

   const bool bytes = match->shift == AGX_NIR_MEMORY_INDEX_BYTES;
   const unsigned scale = bytes ? 0 : format_shift + match->shift;
   bool sign_extend = match->sign_extend;
   nir_scalar offset = nir_scalar_chase_movs(match->offset);
   if (!sign_extend)
      offset = strip_redundant_low_mask(offset);
   int64_t byte_offset = 0;

   if (offset.def->bit_size != 32 || !nir_scalar_is_alu(offset))
      return;

   if (nir_scalar_alu_op(offset) == nir_op_iadd ||
       nir_scalar_alu_op(offset) == nir_op_uadd_sat ||
       nir_scalar_alu_op(offset) == nir_op_ior) {
      const nir_op add_op = nir_scalar_alu_op(offset);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar k = nir_scalar_chase_alu_src(offset, i);
         nir_scalar rest = nir_scalar_chase_alu_src(offset, 1 - i);
         if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
            continue;

         const int64_t c = nir_scalar_as_int(k);
         if (add_op == nir_op_ior) {
            /* rest | uc == rest + uc (with no 32-bit wrap) when every set bit
             * of uc falls inside rest's known-zero low bits. */
            if (sign_extend || c < 0)
               return;
            const uint32_t uc = (uint32_t)c;
            const unsigned tz = known_trailing_zeros(rest, 6);
            if (!(tz >= 32u || (tz > 0 && uc < (1u << tz))))
               return;
         } else if (add_op == nir_op_uadd_sat) {
            /* uadd_sat(rest, uc) == rest + uc (no saturation or wrap) when
             * u32_add_no_wrap proves rest + uc <= UINT32_MAX. */
            if (sign_extend || c < 0 ||
                !u32_add_no_wrap(options, access, offset, rest, (uint32_t)c))
               return;
         } else if (sign_extend) {
            if (!s32_add_no_wrap(options, offset, rest, c))
               return;
         } else if (c < 0 ||
                    ((!options->checked_offsets ? !is_amul_sum(rest, 0)
                                                : true) &&
                     !u32_add_no_wrap(options, access, offset, rest,
                                      (uint32_t)c))) {
            return;
         }

         byte_offset = c * (INT64_C(1) << scale);
         offset = nir_scalar_chase_movs(rest);
         break;
      }
   }

   /* amul(i + c, stride) or amul(i, stride) */
   nir_scalar index = offset;
   uint64_t stride = 0;
   if (!options->checked_offsets && nir_scalar_is_alu(offset) &&
       nir_scalar_alu_op(offset) == nir_op_amul) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar d = nir_scalar_chase_alu_src(offset, i);
         if (nir_scalar_is_const(d) && nir_scalar_as_uint(d) <= 0x10000) {
            stride = nir_scalar_as_uint(d);
            index = nir_scalar_chase_movs(nir_scalar_chase_alu_src(offset, 1 - i));
            break;
         }
      }
   }

   bool index_folded = false;
   if (stride && nir_scalar_is_alu(index) &&
       nir_scalar_alu_op(index) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar k = nir_scalar_chase_alu_src(index, i);
         nir_scalar rest = nir_scalar_chase_alu_src(index, 1 - i);
         if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
            continue;

         const int64_t c = nir_scalar_as_int(k);
         if (c < 0 && (scale == 0 || (options->full_u32_range && scale == 1)))
            break;

         /* On AGX3B, storage bindings reach UINT32_MAX (4 GiB). At byte scale
          * (scale == 0), a valid offset >= 2 GiB has bit 31 set, so switching
          * the index to sign-extended would address 4 GiB too low. Keep it
          * zero-extended and fold only when rest + c provably cannot wrap. At
          * scale == 1 (16-bit elements), valid indices reach 2^31 - 1, so c < 0
          * could push rest * stride past 2^31 (rejected above), while c >= 0
          * keeps sext(rest * stride) + c * stride exact. */
         const bool zext =
            options->full_u32_range && scale == 0 && !sign_extend;
         if (zext &&
             !u32_add_no_wrap(options, access, index, rest, (uint32_t)c))
            break;

         byte_offset += c * (int64_t)stride * (INT64_C(1) << scale);
         index = nir_scalar_chase_movs(rest);
         if (!zext)
            sign_extend = true;
         index_folded = true;
         break;
      }
   }

   if (byte_offset < INT16_MIN || byte_offset > INT16_MAX)
      return;

   unsigned t = 0;
   nir_scalar multiple;
   const bool rescale =
      stride && !bytes && (index_folded || !sign_extend) &&
      existing_index_multiple(access, index, stride, max_shift - scale, &t,
                              &multiple);

   if (rescale) {
      /* Either the array index lost its constant and what is left must be
       * rescaled, or an unchanged amul is nonnegative and does not wrap.
       */
      match->shift += t;
      match->offset = multiple;
   } else if (index_folded) {
      nir_def *x = nir_channel(b, index.def, index.comp);
      match->offset = nir_get_scalar(nir_imul_imm(b, x, stride), 0);
   } else {
      match->offset = offset;
   }

   match->byte_offset = byte_offset;
   match->sign_extend = sign_extend;
}

static enum pipe_format
format_for_bitsize(unsigned bitsize)
{
   switch (bitsize) {
   case 8:
      return PIPE_FORMAT_R8_UINT;
   case 16:
      return PIPE_FORMAT_R16_UINT;
   case 32:
      return PIPE_FORMAT_R32_UINT;
   default:
      UNREACHABLE("should have been lowered");
   }
}

/* Return true if `iand(x, mask)` already exists in the same block as `access`
 * or in a block dominating `access` (e.g. a software bounds check computing
 * `off & ~3` right after the load). Rewriting `ushr(x, scale)` /
 * `ushr(iadd(x, c), scale)` to `iand(x, mask)` / `iadd(iand(x, mask), c)`
 * lets CSE merge the address mask and add with the bounds check. */
static bool
def_has_nearby_mask(nir_block *acc_blk, nir_def *cur, nir_scalar target,
                    uint32_t mask, unsigned depth)
{
   nir_foreach_use(use, cur) {
      nir_instr *user = nir_src_use_instr(use);
      if (user->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->op == nir_op_mov && alu->def.num_components == 1 && depth > 0) {
         if (def_has_nearby_mask(acc_blk, &alu->def, target, mask, depth - 1))
            return true;
         continue;
      }
      if (user->block != acc_blk && !nir_block_dominates(user->block, acc_blk))
         continue;
      if (alu->op != nir_op_iand || alu->def.num_components != 1 ||
          alu->def.bit_size != 32)
         continue;
      nir_scalar s = nir_get_scalar(&alu->def, 0);
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar a = nir_scalar_chase_alu_src(s, i);
         nir_scalar m = nir_scalar_chase_alu_src(s, 1 - i);
         if (a.def == target.def && a.comp == target.comp &&
             nir_scalar_is_const(m) &&
             (uint32_t)nir_scalar_as_uint(m) == mask)
            return true;
      }
   }
   return false;
}

static bool
has_nearby_mask(nir_intrinsic_instr *access, nir_scalar x, uint32_t mask)
{
   x = nir_scalar_chase_movs(x);
   return def_has_nearby_mask(access->instr.block, x.def, x, mask, 2);
}

static bool
pass(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global &&
       intr->intrinsic != nir_intrinsic_load_global_constant &&
       intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap &&
       intr->intrinsic != nir_intrinsic_store_global)
      return false;

   const struct lower_address_options *options = data;
   const bool byte_indices = options->byte_indices;
   b->cursor = nir_before_instr(&intr->instr);

   unsigned bitsize = intr->intrinsic == nir_intrinsic_store_global
                         ? nir_src_bit_size(intr->src[0])
                         : intr->def.bit_size;
   enum pipe_format format = format_for_bitsize(bitsize);
   unsigned format_shift = util_logbase2(util_format_get_blocksize(format));

   nir_src *orig_offset = nir_get_io_offset_src(intr);
   nir_scalar orig_base = nir_scalar_resolved(orig_offset->ssa, 0);
   nir_scalar base = orig_base;
   struct match match = {.base = orig_base};
   bool shift_must_match =
      (intr->intrinsic == nir_intrinsic_global_atomic) ||
      (intr->intrinsic == nir_intrinsic_global_atomic_swap);
   unsigned max_shift = format_shift + (shift_must_match ? 0 : 2);
   int64_t outer_byte_offset = 0;

   /* If algebraic reassociation placed a small 64-bit byte offset outside an
    * indexed sum ((p + i) + c), peel c before matching the indexed address so
    * it can fold into the hardware byte offset alongside the scaled index. */
   if (options->byte_offsets && !shift_must_match &&
       intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap &&
       base.def->bit_size == 64 && nir_scalar_is_alu(base) &&
       nir_scalar_alu_op(base) == nir_op_iadd) {
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar k = nir_scalar_chase_alu_src(base, i);
         nir_scalar inner = nir_scalar_chase_alu_src(base, 1 - i);
         if (!nir_scalar_is_const(k) || !nir_scalar_is_alu(inner))
            continue;
         const nir_op inner_op = nir_scalar_alu_op(inner);
         if (inner_op != nir_op_iadd && inner_op != nir_op_ulea_agx)
            continue;
         const int64_t c = nir_scalar_as_int(k);
         if (c >= INT16_MIN && c <= INT16_MAX) {
            outer_byte_offset = c;
            base = inner;
         }
         break;
      }
   }

match_base:
   if (nir_scalar_is_alu(base)) {
      nir_op op = nir_scalar_alu_op(base);
      if (op == nir_op_ulea_agx || op == nir_op_ilea_agx) {
         unsigned shift = nir_scalar_as_uint(nir_scalar_chase_alu_src(base, 2));
         if (shift <= max_shift) {
            nir_scalar offset = nir_scalar_chase_alu_src(base, 1);
            const bool allow_byte =
               byte_indices && !shift_must_match && shift == 0 &&
               op == nir_op_ulea_agx && offset.def->bit_size == 32;
            uint8_t extra_shift = 0;
            if (op != nir_op_ulea_agx ||
                !peel_u2u64_index(b, options, offset, &offset, &extra_shift,
                                  max_shift - shift, allow_byte))
               peel_scaled_u32(b, options, &offset, &extra_shift,
                               max_shift - shift, op == nir_op_ilea_agx,
                               allow_byte);

            unsigned total_shift = shift + extra_shift;
            /* Only an unpeeled offset is the value the access extends. */
            if (options->byte_offsets && !shift_must_match && !allow_byte &&
                total_shift < format_shift && extra_shift == 0)
               rescale_wide_shift(b, &offset, &total_shift, max_shift,
                                  op == nir_op_ilea_agx);
            if (total_shift >= format_shift ||
                (byte_indices && !shift_must_match && total_shift == 0 &&
                 op == nir_op_ulea_agx && offset.def->bit_size == 32)) {
               match = (struct match){
                  .base = nir_scalar_chase_alu_src(base, 0),
                  .offset = offset,
                  .shift = total_shift >= format_shift
                              ? total_shift - format_shift
                              : AGX_NIR_MEMORY_INDEX_BYTES,
                  .sign_extend = (op == nir_op_ilea_agx),
               };
            }
         }
      } else if (op == nir_op_iadd) {
         /* A load from base + u2u64(offset32 << shift) maps directly to AGX's
          * 64-bit base plus 32-bit register-index form when the scale covers
          * the element size. Keeping the add in 64-bit ALU form would
          * manufacture a carry chain that this address mode does not need.
          */
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar narrow;
            uint8_t shift = 0;
            const bool allow_byte = byte_indices && !shift_must_match;
            if (!peel_u2u64_index(b, options, nir_scalar_chase_alu_src(base, i),
                                  &narrow, &shift, max_shift, allow_byte))
               continue;
            if (options->byte_offsets && !shift_must_match && !allow_byte &&
                shift == 0) {
               unsigned wide = shift;
               if (rescale_wide_shift(b, &narrow, &wide, max_shift, false))
                  shift = wide;
            }
            if (shift < format_shift &&
                !(byte_indices && !shift_must_match && shift == 0))
               continue;

            match = (struct match){
               .base = nir_scalar_chase_alu_src(base, 1 - i),
               .offset = narrow,
               .shift = shift >= format_shift
                           ? shift - format_shift
                           : AGX_NIR_MEMORY_INDEX_BYTES,
            };
            break;
         }

         if (match.offset.def != NULL)
            goto matched;

         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar const_scalar = nir_scalar_chase_alu_src(base, i);
            if (!nir_scalar_is_const(const_scalar))
               continue;

            /* Put scalar into form (k*2^n), clamping n at the maximum hardware
             * shift.
             */
            int64_t raw_scalar = nir_scalar_as_uint(const_scalar);
            assert(raw_scalar != 0 && "must have been optimized out");

            uint32_t shift =
               MIN2((uint32_t)__builtin_ctzll((uint64_t)raw_scalar), max_shift);
            int64_t k = raw_scalar >> shift;

            /* See if the reduced scalar is from a sign extension. We must have
             * at least the format shift to avoid underflowing.
             */
            if (k > INT32_MAX || k < INT32_MIN || shift < format_shift)
               break;

            /* Match the constant */
            match = (struct match){
               .base = nir_scalar_chase_alu_src(base, 1 - i),
               .offset = nir_get_scalar(nir_imm_int(b, k), 0),
               .shift = shift - format_shift,
               .sign_extend = true,
            };

            break;
         }
      }
   }

matched:

   /* On AGX3 with byte indices, a zero-extended scaled index ushr(raw, scale)
    * computes base + zext(raw & ~((1 << scale) - 1)). When raw already has at
    * least scale known trailing zero bits, use raw directly as a byte index so
    * the right shift drops out and fold_byte_offset() can see through to raw.
    *
    * When raw is not known aligned but the shader already masks raw (or the
    * base of iadd(x, aligned_c)) with `mask = ~((1 << scale) - 1)` (e.g. for
    * bounds_agx), rewrite to `iand(x, mask)` (+ aligned_c) as a byte index so
    * CSE merges both the mask and constant add with the bounds check. */
   if (options->byte_indices && !shift_must_match && !match.sign_extend &&
       match.offset.def != NULL && match.shift != AGX_NIR_MEMORY_INDEX_BYTES) {
      const unsigned scale = format_shift + match.shift;
      nir_scalar off = nir_scalar_chase_movs(match.offset);
      if (scale > 0 && scale < 32 && off.def->bit_size == 32 &&
          nir_scalar_is_alu(off) && nir_scalar_alu_op(off) == nir_op_ushr) {
         nir_scalar sh = nir_scalar_chase_alu_src(off, 1);
         if (nir_scalar_is_const(sh) &&
             ((unsigned)nir_scalar_as_uint(sh) & 31u) == scale) {
            nir_scalar raw = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 0));
            const uint32_t low_mask = (1u << scale) - 1u;
            const uint32_t align_mask = ~low_mask;
            if (known_trailing_zeros(raw, 6) >= scale) {
               match.offset = raw;
               match.shift = AGX_NIR_MEMORY_INDEX_BYTES;
            } else if (options->checked_offsets &&
                       has_nearby_mask(intr, raw, align_mask)) {
               nir_def *masked =
                  nir_iand_imm(b, nir_channel(b, raw.def, raw.comp), align_mask);
               match.offset = nir_get_scalar(masked, 0);
               match.shift = AGX_NIR_MEMORY_INDEX_BYTES;
            } else if (options->checked_offsets && nir_scalar_is_alu(raw) &&
                       nir_scalar_alu_op(raw) == nir_op_iadd) {
               for (unsigned i = 0; i < 2; ++i) {
                  nir_scalar k = nir_scalar_chase_alu_src(raw, i);
                  nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(raw, 1 - i));
                  if (!nir_scalar_is_const(k) || nir_scalar_is_const(x))
                     continue;
                  uint32_t c = (uint32_t)nir_scalar_as_uint(k);
                  if ((c & low_mask) == 0 && has_nearby_mask(intr, x, align_mask)) {
                     nir_def *masked =
                        nir_iand_imm(b, nir_channel(b, x.def, x.comp), align_mask);
                     nir_def *sum = nir_iadd_imm(b, masked, c);
                     match.offset = nir_get_scalar(sum, 0);
                     match.shift = AGX_NIR_MEMORY_INDEX_BYTES;
                  }
                  break;
               }
            }
         }
      }
   }

   if (options->byte_offsets && !shift_must_match &&
       intr->intrinsic != nir_intrinsic_global_atomic &&
       intr->intrinsic != nir_intrinsic_global_atomic_swap) {
      fold_byte_offset(b, options, intr, &match, format_shift, max_shift);

      if (outer_byte_offset != 0) {
         const int64_t sum = match.byte_offset + outer_byte_offset;
         if (match.offset.def == NULL || sum < INT16_MIN || sum > INT16_MAX) {
            /* What is inside the constant is no indexed address, or has a byte
             * offset that leaves no room for the constant. Match the address
             * as it is, so that the constant still folds as an index.
             */
            match = (struct match){.base = orig_base};
            base = orig_base;
            outer_byte_offset = 0;
            goto match_base;
         }
         match.byte_offset = sum;
      }

      /* A constant added to the base, as to a pointer before it is indexed
       * ((p + 16) + i): the byte offset adds it after the index in the same
       * 64-bit sum, so the base needs no add of its own.
       */
      nir_scalar base_now = nir_scalar_chase_movs(match.base);
      if (match.offset.def != NULL && base_now.def->bit_size == 64 &&
          nir_scalar_is_alu(base_now) &&
          nir_scalar_alu_op(base_now) == nir_op_iadd) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar k = nir_scalar_chase_alu_src(base_now, i);
            if (!nir_scalar_is_const(k))
               continue;
            /* Compare before adding: the constant is any 64-bit value. */
            const int64_t c = nir_scalar_as_int(k);
            if (c >= INT16_MIN - (int64_t)match.byte_offset &&
                c <= INT16_MAX - (int64_t)match.byte_offset) {
               match.base = nir_scalar_chase_alu_src(base_now, 1 - i);
               match.byte_offset = match.byte_offset + c;
            }
            break;
         }
      }
   }

   const unsigned mem_base =
      match.shift | ((uint32_t)(uint16_t)match.byte_offset
                     << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);

   nir_def *offset = match.offset.def != NULL
                        ? nir_channel(b, match.offset.def, match.offset.comp)
                        : nir_imm_int(b, 0);

   nir_def *new_base = nir_channel(b, match.base.def, match.base.comp);

   nir_def *repl = NULL;
   bool has_dest = (intr->intrinsic != nir_intrinsic_store_global);
   unsigned num_components = has_dest ? intr->def.num_components : 0;
   unsigned bit_size = has_dest ? intr->def.bit_size : 0;

   if (intr->intrinsic == nir_intrinsic_load_global) {
      repl =
         nir_load_agx(b, num_components, bit_size, new_base, offset,
                      .access = nir_intrinsic_access(intr), .base = mem_base,
                      .format = format, .sign_extend = match.sign_extend);

   } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
      repl = nir_load_constant_agx(b, num_components, bit_size, new_base,
                                   offset, .access = nir_intrinsic_access(intr),
                                   .base = mem_base, .format = format,
                                   .sign_extend = match.sign_extend);
   } else if (intr->intrinsic == nir_intrinsic_global_atomic) {
      repl =
         nir_global_atomic_agx(b, bit_size, new_base, offset, intr->src[1].ssa,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = nir_intrinsic_atomic_op(intr),
                               .sign_extend = match.sign_extend);
   } else if (intr->intrinsic == nir_intrinsic_global_atomic_swap) {
      repl = nir_global_atomic_swap_agx(
         b, bit_size, new_base, offset, intr->src[1].ssa, intr->src[2].ssa,
         .access = nir_intrinsic_access(intr),
         .atomic_op = nir_intrinsic_atomic_op(intr),
         .sign_extend = match.sign_extend);
   } else {
      nir_store_agx(b, intr->src[0].ssa, new_base, offset,
                    .access = nir_intrinsic_access(intr), .base = mem_base,
                    .format = format, .sign_extend = match.sign_extend);
   }

   if (repl)
      nir_def_rewrite_uses(&intr->def, repl);

   nir_instr_remove(&intr->instr);
   return true;
}

/* amul promises that its product does not wrap, which only a valid access
 * keeps. A software bounds check tests the wrapped 32-bit offset instead, and
 * an index such as 0x40000001 into a uint[] passes it at offset 4. Where
 * offsets are checked, make every 32-bit amul the multiply the check saw, so
 * that the relaxed lea rules and the folds that rest on them cannot take the
 * unwrapped index: the access then stays at base + the checked offset. The
 * exact rules for imul and ishl (scale_is_exact) still take the index itself
 * wherever its range proves the product cannot wrap.
 */
static bool
amul_to_imul(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op != nir_op_amul || alu->def.bit_size != 32)
      return false;

   alu->op = nir_op_imul;
   return true;
}

bool
agx_nir_lower_address_ex(nir_shader *nir, bool byte_indices, bool byte_offsets,
                         bool checked_offsets, bool full_u32_range)
{
   struct lower_address_options options = {
      .byte_indices = byte_indices,
      .byte_offsets = byte_offsets,
      .checked_offsets = checked_offsets,
      .full_u32_range = full_u32_range,
      .shader = nir,
   };
   bool progress = false;

   if (checked_offsets) {
      NIR_PASS(progress, nir, nir_shader_alu_pass, amul_to_imul,
               nir_metadata_control_flow, NULL);
   }

   /* First, clean up as much as possible. This will make fusing more effective.
    */
   do {
      progress = false;
      NIR_PASS(progress, nir, agx_nir_cleanup_amul);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   /* Then, fuse as many lea as possible */
   NIR_PASS(progress, nir, agx_nir_fuse_lea);

   /* Next, lower load/store using the lea's. nir_unsigned_upper_bound()
    * caches by SSA index, which every implementation numbers from zero, so
    * each implementation gets a table of its own.
    */
   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      options.ranges = _mesa_pointer_hash_table_create(NULL);
      progress |= nir_function_intrinsics_pass(
         impl, pass, nir_metadata_control_flow, (void *)&options);
      _mesa_hash_table_destroy(options.ranges, NULL);
   }

   /* Finally, lower any leftover lea instructions back to ALU to let
    * nir_opt_algebraic simplify them from here.
    */
   NIR_PASS(progress, nir, agx_nir_lower_lea);
   NIR_PASS(progress, nir, nir_opt_dce);

   return progress;
}

bool
agx_nir_lower_address(nir_shader *nir, bool byte_indices, bool byte_offsets,
                      bool checked_offsets)
{
   return agx_nir_lower_address_ex(nir, byte_indices, byte_offsets,
                                   checked_offsets, false);
}

static bool
fold_agx_byte_offset_instr(struct nir_builder *b, nir_intrinsic_instr *intr,
                           void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_agx &&
       intr->intrinsic != nir_intrinsic_load_constant_agx &&
       intr->intrinsic != nir_intrinsic_store_agx)
      return false;

   if (nir_intrinsic_sign_extend(intr))
      return false;

   const uint32_t mem_base = nir_intrinsic_base(intr);
   const uint32_t flags = mem_base & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK;
   if (flags & AGX_NIR_MEMORY_PACKED_COUNT_MASK)
      return false;

   const struct lower_address_options *options = data;
   nir_src *off_src =
      intr->intrinsic == nir_intrinsic_store_agx ? &intr->src[2] : &intr->src[1];
   if (off_src->ssa->bit_size != 32 || off_src->ssa->num_components != 1)
      return false;

   const bool bytes = (flags & AGX_NIR_MEMORY_INDEX_BYTES) != 0;
   const unsigned format_shift =
      util_logbase2(util_format_get_blocksize(nir_intrinsic_format(intr)));
   unsigned scale = bytes ? 0u : (format_shift + (flags & 3u));
   uint32_t new_flags = flags;
   nir_scalar off = nir_scalar_resolved(off_src->ssa, 0);
   bool changed = false;

   if (!bytes && scale > 0 && scale < 32 && nir_scalar_is_alu(off) &&
       nir_scalar_alu_op(off) == nir_op_ushr) {
      nir_scalar sh = nir_scalar_chase_alu_src(off, 1);
      if (nir_scalar_is_const(sh) &&
          ((unsigned)nir_scalar_as_uint(sh) & 31u) == scale) {
         nir_scalar raw = nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 0));
         const uint32_t low_mask = (1u << scale) - 1u;
         const uint32_t align_mask = ~low_mask;
         if (known_trailing_zeros(raw, 6) >= scale) {
            off = raw;
            new_flags = (new_flags & ~3u) | AGX_NIR_MEMORY_INDEX_BYTES;
            scale = 0;
            changed = true;
         } else if (options->checked_offsets &&
                    has_nearby_mask(intr, raw, align_mask)) {
            b->cursor = nir_before_instr(&intr->instr);
            nir_def *masked =
               nir_iand_imm(b, nir_channel(b, raw.def, raw.comp), align_mask);
            off = nir_get_scalar(masked, 0);
            new_flags = (new_flags & ~3u) | AGX_NIR_MEMORY_INDEX_BYTES;
            scale = 0;
            changed = true;
         } else if (options->checked_offsets && nir_scalar_is_alu(raw) &&
                    nir_scalar_alu_op(raw) == nir_op_iadd) {
            for (unsigned i = 0; i < 2; ++i) {
               nir_scalar k = nir_scalar_chase_alu_src(raw, i);
               nir_scalar x =
                  nir_scalar_chase_movs(nir_scalar_chase_alu_src(raw, 1 - i));
               if (!nir_scalar_is_const(k) || nir_scalar_is_const(x))
                  continue;
               uint32_t c = (uint32_t)nir_scalar_as_uint(k);
               if ((c & low_mask) == 0 && has_nearby_mask(intr, x, align_mask)) {
                  b->cursor = nir_before_instr(&intr->instr);
                  nir_def *masked =
                     nir_iand_imm(b, nir_channel(b, x.def, x.comp), align_mask);
                  off = nir_get_scalar(nir_iadd_imm(b, masked, c), 0);
                  new_flags = (new_flags & ~3u) | AGX_NIR_MEMORY_INDEX_BYTES;
                  scale = 0;
                  changed = true;
               }
               break;
            }
         }
      }
   }

   off = strip_redundant_low_mask(off);
   int64_t cur_byte_offset =
      (int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);

   if (off.def->bit_size == 32 && nir_scalar_is_alu(off)) {
      const nir_op add_op = nir_scalar_alu_op(off);
      if (add_op == nir_op_iadd || add_op == nir_op_uadd_sat ||
          add_op == nir_op_ior) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar k = nir_scalar_chase_alu_src(off, i);
            nir_scalar rest =
               nir_scalar_chase_movs(nir_scalar_chase_alu_src(off, 1 - i));
            if (!nir_scalar_is_const(k) || nir_scalar_is_const(rest))
               continue;

            const int64_t c = nir_scalar_as_int(k);
            if (c <= 0)
               break;

            bool no_wrap = false;
            if (add_op == nir_op_ior) {
               const unsigned tz = known_trailing_zeros(rest, 6);
               no_wrap = tz >= 32u || (tz > 0 && (uint32_t)c < (1u << tz));
            } else {
               no_wrap = u32_add_no_wrap(options, intr, off, rest, (uint32_t)c);
            }
            if (!no_wrap)
               break;

            const int64_t next_byte_offset =
               cur_byte_offset + c * (INT64_C(1) << scale);
            if (next_byte_offset < INT16_MIN || next_byte_offset > INT16_MAX)
               break;

            cur_byte_offset = next_byte_offset;
            off = rest;
            changed = true;
            break;
         }
      }
   }

   if (!changed)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(off_src, nir_channel(b, off.def, off.comp));
   nir_intrinsic_set_base(
      intr, new_flags | ((uint32_t)(uint16_t)(int16_t)cur_byte_offset
                         << AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT));
   return true;
}

bool
agx_nir_fold_agx_byte_offsets(nir_shader *nir, bool checked_offsets)
{
   struct lower_address_options options = {
      .byte_indices = true,
      .byte_offsets = true,
      .checked_offsets = checked_offsets,
      .shader = nir,
   };
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      options.ranges = _mesa_pointer_hash_table_create(NULL);
      progress |= nir_function_intrinsics_pass(
         impl, fold_agx_byte_offset_instr, nir_metadata_control_flow,
         (void *)&options);
      _mesa_hash_table_destroy(options.ranges, NULL);
   }
   return progress;
}
