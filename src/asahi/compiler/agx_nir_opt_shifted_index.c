/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/*
 * Share one shifted array index between the unrolled iterations of a loop.
 *
 * A shader that reads buf[a + ((y + c) >> s)] for several constants c, as
 * the unrolled iterations of a loop over packed blocks do (llama.cpp reads
 * block (row * ncols + col) / 32 of a quantized matrix for col = i * 256 +
 * 8 * tid + 256 * k), computes every index from scratch: the constant sits
 * under the shift, where nothing can fold it into the access.
 *
 * Where c and c0 differ by a multiple of 2^s, (y + c) >> s is
 * ((y + c0) >> s) + ((c - c0) >> s) unless y + c and y + c0 lie on opposite
 * sides of a 2^32 wrap. Then the two indices differ by 2^(32 - s) elements,
 * less the small (c - c0) >> s. Every valid index of a buffer binding is
 * below max_binding_range / stride (2^31 on AGX3C/M5 where
 * maxStorageBufferRange <= INT32_MAX, 2^32 on AGX3B where it is UINT32_MAX;
 * see agx_lin_binding_base), so when 2^(32 - s) - |c - c0| / 2^s elements of
 * the stride span at least max_binding_range bytes, at most one of the two
 * accesses is in bounds. A shader that executes both, in one block with
 * nothing between them that can end the invocation, has undefined behaviour
 * whenever they are not adjacent this way, so the later index may be computed
 * from the earlier one with one add, and its constant then folds into the
 * access like any other array element addend.
 *
 * Accesses count only where the program performs them: this runs before
 * set_speculate() marks every access speculatable under soft faults, and
 * skips accesses that are already speculatable (they may have been hoisted
 * out of the code that guarded them) or bounds-checked.
 */

#include "agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

#include "agx_nir_linear.h"

struct cand {
   nir_alu_instr *shr;
   unsigned seg, order, s;
   uint32_t stride;
   uint32_t outer_const;
   uint32_t anchor_delta;
   /* The index without the shifted term, and the shifted operand. */
   struct lin rest, y;
};

static bool
split_address(nir_def *addr, nir_def **offset)
{
   nir_scalar s = nir_scalar_resolved(addr, 0);
   if (addr->bit_size != 64 || addr->num_components != 1 ||
       !agx_lin_is_op(s, nir_op_iadd))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      nir_scalar u = nir_scalar_chase_alu_src(s, i);
      nir_scalar other = nir_scalar_chase_alu_src(s, 1 - i);
      if (agx_lin_is_op(u, nir_op_u2u64) &&
          !agx_lin_is_op(other, nir_op_u2u64) &&
          other.def->num_components == 1) {
         nir_scalar off = nir_scalar_chase_alu_src(u, 0);
         if (off.def->bit_size == 32 && off.def->num_components == 1 &&
             agx_lin_binding_base(other.def)) {
            *offset = off.def;
            return true;
         }
      }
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

/* An instruction of this block in the given segment, numbered in block order. */
struct pos {
   unsigned seg, order;
};

static bool
lin_equal(const struct lin *a, const struct lin *b)
{
   return a->constant == b->constant && lin_same_terms(a, b);
}

/* amul(x, #stride) plus an optional constant byte offset (such as a struct
 * field or static header offset). Dynamic sibling terms outside amul() can
 * cancel a 32-bit wrap independently of the array index and are refused. */
static void
collect(struct util_dynarray *out, nir_scalar s, uint32_t outer_const,
        unsigned depth, nir_block *block, struct hash_table *pos, unsigned seg)
{
   s = nir_scalar_chase_movs(s);
   if (!depth || !nir_scalar_is_alu(s))
      return;

   if (agx_lin_is_op(s, nir_op_iadd)) {
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) && !nir_scalar_is_const(b)) {
         const uint64_t sum = (uint64_t)outer_const + nir_scalar_as_uint(a);
         if (sum <= UINT32_MAX)
            collect(out, b, (uint32_t)sum, depth - 1, block, pos, seg);
      } else if (nir_scalar_is_const(b) && !nir_scalar_is_const(a)) {
         const uint64_t sum = (uint64_t)outer_const + nir_scalar_as_uint(b);
         if (sum <= UINT32_MAX)
            collect(out, a, (uint32_t)sum, depth - 1, block, pos, seg);
      }
      return;
   }
   if (!agx_lin_is_op(s, nir_op_amul))
      return;

   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar k = nir_scalar_chase_alu_src(s, i);
      nir_scalar x = nir_scalar_chase_alu_src(s, 1 - i);
      if (!nir_scalar_is_const(k) || nir_scalar_is_const(x))
         continue;
      const uint64_t stride = nir_scalar_as_uint(k);
      if (stride == 0 || stride > INT32_MAX)
         return;

      struct lin idx = {.valid = true};
      lin_parse(&idx, x, 1, 8);
      if (!idx.valid)
         return;
      lin_normalize(&idx);

      for (unsigned t = 0; t < idx.n; ++t) {
         nir_scalar u = nir_scalar_chase_movs(idx.term[t]);
         if (idx.scale[t] != 1 || !agx_lin_is_op(u, nir_op_ushr) ||
             u.def->num_components != 1 || u.def->bit_size != 32)
            continue;
         nir_scalar sh = nir_scalar_chase_alu_src(u, 1);
         if (!nir_scalar_is_const(sh))
            continue;
         const unsigned shift = nir_scalar_as_uint(sh) & 31;
         nir_alu_instr *shr = nir_def_as_alu(u.def);
         if (shift == 0 || shr->instr.block != block)
            continue;
         struct hash_entry *he = _mesa_hash_table_search(pos, shr);
         if (!he)
            continue;
         const struct pos *p = he->data;
         if (p->seg != seg)
            continue;

         struct cand c = {
            .shr = shr, .seg = seg, .order = p->order, .s = shift,
            .stride = (uint32_t)stride, .outer_const = outer_const,
            .anchor_delta = 0, .rest = idx,
            .y = {.valid = true},
         };
         c.rest.term[t] = c.rest.term[--c.rest.n];
         c.rest.scale[t] = c.rest.scale[c.rest.n];
         lin_normalize(&c.rest);
         lin_parse(&c.y, nir_scalar_chase_alu_src(u, 0), 1, 8);
         if (!c.y.valid)
            continue;
         lin_normalize(&c.y);
         util_dynarray_append(out, c);
      }
      return;
   }
}

static bool
opt_block(nir_builder *b, nir_block *block, void *memctx,
          uint64_t max_binding_range)
{
   struct hash_table *pos = _mesa_pointer_hash_table_create(memctx);
   struct util_dynarray cands;
   util_dynarray_init(&cands, memctx);

   unsigned seg = 0, order = 0;
   nir_foreach_instr(instr, block) {
      if (ends_invocation(instr)) {
         seg++;
         continue;
      }
      struct pos *p = ralloc(memctx, struct pos);
      *p = (struct pos){seg, order++};
      _mesa_hash_table_insert(pos, instr, p);
   }

   seg = 0;
   nir_foreach_instr(instr, block) {
      if (ends_invocation(instr)) {
         seg++;
         continue;
      }
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      nir_src *addr;
      if (intr->intrinsic == nir_intrinsic_load_global ||
          intr->intrinsic == nir_intrinsic_load_global_constant)
         addr = &intr->src[0];
      else if (intr->intrinsic == nir_intrinsic_store_global)
         addr = &intr->src[1];
      else
         continue;
      if (nir_intrinsic_access(intr) & ACCESS_CAN_SPECULATE)
         continue;

      nir_def *offset;
      if (!split_address(addr->ssa, &offset))
         continue;
      collect(&cands, nir_get_scalar(offset, 0), 0, 8, block, pos, seg);
   }

   bool progress = false;
   unsigned n = util_dynarray_num_elements(&cands, struct cand);
   struct cand *c = cands.data;

   for (unsigned i = 0; i < n; ++i) {
      /* The anchor: the earliest shift of its group, which every later
       * shift of the group may then use. */
      struct cand *a = &c[i];
      bool earliest = true;
      for (unsigned j = 0; j < n && earliest; ++j) {
         if (c[j].order < a->order && c[j].seg == a->seg && c[j].s == a->s &&
             c[j].stride == a->stride && lin_equal(&c[j].rest, &a->rest) &&
             lin_same_terms(&c[j].y, &a->y))
            earliest = false;
      }
      if (!earliest)
         continue;

      for (unsigned j = 0; j < n; ++j) {
         struct cand *q = &c[j];
         if (q->shr == a->shr || q->order <= a->order || q->seg != a->seg ||
             q->s != a->s || q->stride != a->stride ||
             !lin_equal(&q->rest, &a->rest) || !lin_same_terms(&q->y, &a->y))
            continue;

         const int64_t d = (int32_t)(q->y.constant - a->y.constant);
         if (d == 0 || d <= -0x10000 || d >= 0x10000)
            continue;
         const uint64_t mag = (uint64_t)(d < 0 ? -d : d);
         if (mag & ((UINT64_C(1) << a->s) - 1))
            continue;

         /* Elements between the two indices across a wrap, in bytes. */
         const uint64_t apart = ((UINT64_C(1) << (32 - a->s)) - (mag >> a->s)) *
                                (uint64_t)a->stride;
         const uint64_t max_outer = MAX2(a->outer_const, q->outer_const);
         const uint64_t outer_diff =
            a->outer_const > q->outer_const ? a->outer_const - q->outer_const
                                            : q->outer_const - a->outer_const;
         if (max_outer >= max_binding_range)
            continue;
         if (apart < (UINT64_C(1) << 32)) {
            /* Largest non-overflowing 32-bit amul product m_hi < 2^32. */
            uint64_t max_m =
               ((uint64_t)UINT32_MAX / (uint64_t)a->stride) *
               (uint64_t)a->stride;
            if (a->rest.n == 0 && a->rest.constant == 0) {
               const uint64_t max_shift = (UINT64_C(1) << (32 - a->s)) - 1;
               if (max_shift <= (uint64_t)UINT32_MAX / (uint64_t)a->stride)
                  max_m = max_shift * (uint64_t)a->stride;
            }
            if (max_outer >= (UINT64_C(1) << 32) - max_m)
               continue;
         }
         if (apart <= outer_diff || apart - outer_diff < max_binding_range)
            continue;

         const uint32_t step_u = (uint32_t)(mag >> a->s);
         const uint32_t step = d < 0 ? -step_u : step_u;
         const uint32_t rel = a->anchor_delta + step - q->anchor_delta;

         nir_alu_instr *old_shr = q->shr;
         b->cursor = nir_after_instr(&old_shr->instr);
         nir_def *repl =
            rel ? nir_iadd_imm(b, &a->shr->def, rel) : &a->shr->def;
         nir_def_rewrite_uses(&old_shr->def, repl);
         /* Every candidate built on old_shr now reads the anchor with an
          * adjusted delta, preserving its true y.constant for later checks. */
         for (unsigned k = 0; k < n; ++k) {
            if (c[k].shr == old_shr) {
               c[k].shr = a->shr;
               c[k].order = a->order;
               c[k].anchor_delta += rel;
            }
         }
         progress = true;
      }
   }

   return progress;
}

bool
agx_nir_opt_shifted_index(nir_shader *shader, uint64_t max_binding_range)
{
   if (!shader || !max_binding_range)
      return false;

   bool any = false;
   void *memctx = ralloc_context(NULL);

   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool progress = false;
      nir_foreach_block(block, impl)
         progress |= opt_block(&b, block, memctx, max_binding_range);
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }

   ralloc_free(memctx);
   return any;
}
