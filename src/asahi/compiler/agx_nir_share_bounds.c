/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/u_math.h"
#include "util/u_dynarray.h"
#include "agx_nir.h"
#include "nir.h"

/*
 * Share the end computation of robust buffer reads at constant distances.
 *
 * A robust read keeps its value only when its exclusive end lies within the
 * descriptor's byte size:
 *
 *    bounds_agx(data, end, size) = end <= size ? data : 0
 *
 * The reads of one structure in a loop (a light record, a constant buffer
 * row) differ only by a constant field offset, and each computes its own end
 * as a constant > 255, an iadd.nuw chain, or (when the caller guarantees
 * size < UINT32_MAX) a uadd_sat chain:
 *
 *    end = uadd_sat(uadd_sat(X, c), n)   or   iadd.nuw(iadd.nuw(X, c), n)
 *
 * Plain wrapping iadd expressions are left intact so wrap-around semantics
 * are never altered. For the reads of one block with the same X and size,
 * partition the sorted offsets into 255-byte windows, take each window's
 * smallest c, and compute
 *
 *    base = uadd_sat(X, c_min)   (or iadd.nuw(X, c_min) when non-saturating)
 *    R = usub_sat(size, base)
 *
 * once, after which each read in the window checks the immediate
 * c - c_min + n <= 255 against R:
 *
 *    X + c + n <= size  <=>  c - c_min + n <= size - (X + c_min)
 *
 * when size >= base, and both sides are false otherwise (R = 0 while the
 * immediate is at least n > 0). Because saturating ends are matched only when
 * size < UINT32_MAX and wrapping inner adds are never peeled, this rewrite is
 * exact for every defined input.
 */

/* bounds_agx takes its end as an 8-bit immediate. */
#define SHARE_BOUNDS_MAX_IMM 255

struct bound_read {
   nir_alu_instr *alu;
   uint32_t c, n;
   bool saturating;
};

struct bound_group {
   nir_scalar x, size;
   struct util_dynarray reads;
};

static bool
scalar_const(nir_scalar s, uint32_t *value)
{
   if (!nir_scalar_is_const(s))
      return false;
   *value = nir_scalar_as_uint(s);
   return true;
}

struct share_low_bits {
   unsigned bits;
   uint32_t value;
};

static uint32_t
low_bits_mask(unsigned bits)
{
   return bits >= 32 ? UINT32_MAX : (1u << bits) - 1u;
}

static unsigned
low_bits_tz(struct share_low_bits lb)
{
   uint32_t v = lb.value & low_bits_mask(lb.bits);
   return v ? (unsigned)(ffs(v) - 1) : lb.bits;
}

static struct share_low_bits known_low_bits(nir_scalar s, unsigned depth);

static struct share_low_bits
src_low_bits(nir_scalar s, unsigned i, unsigned depth)
{
   nir_scalar src = nir_scalar_chase_alu_src(s, i);
   return src.def->bit_size == 32 ? known_low_bits(src, depth - 1)
                                  : (struct share_low_bits){0};
}

/* Low bits of a 32-bit scalar proven from SSA: congruent to `value` mod
 * 2^bits (bits == 32 means known constant). Covers aligned bases, record
 * fields like `64 * i + 16`, masked offsets, and simple 2-source loop
 * induction phis `phi(init, iadd(phi, step))`. amul may use only the low
 * 24 bits of its sources, which still fixes the low 24 bits of the product. */
static struct share_low_bits
known_low_bits(nir_scalar s, unsigned depth)
{
   if (nir_scalar_is_const(s))
      return (struct share_low_bits){32, (uint32_t)nir_scalar_as_uint(s)};
   if (!depth || s.def->bit_size != 32)
      return (struct share_low_bits){0};

   nir_instr *parent = nir_def_instr(s.def);
   if (parent->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(parent);
      if (exec_list_length(&phi->srcs) == 2 && s.def->num_components == 1) {
         nir_def *srcs[2];
         unsigned idx = 0;
         nir_foreach_phi_src(ps, phi)
            srcs[idx++] = ps->src.ssa;
         for (unsigned i = 0; i < 2; i++) {
            nir_scalar init = nir_scalar_resolved(srcs[i], 0);
            nir_scalar step_expr = nir_scalar_resolved(srcs[1 - i], 0);
            if (!nir_scalar_is_alu(step_expr) ||
                nir_scalar_alu_op(step_expr) != nir_op_iadd)
               continue;
            nir_scalar a = nir_scalar_chase_alu_src(step_expr, 0);
            nir_scalar b = nir_scalar_chase_alu_src(step_expr, 1);
            nir_scalar step;
            if (a.def == s.def)
               step = b;
            else if (b.def == s.def)
               step = a;
            else
               continue;
            struct share_low_bits il = known_low_bits(init, depth - 1);
            struct share_low_bits sl = known_low_bits(step, depth - 1);
            unsigned bits = MIN2(il.bits, low_bits_tz(sl));
            return (struct share_low_bits){bits,
                                           il.value & low_bits_mask(bits)};
         }
      }
      return (struct share_low_bits){0};
   }

   if (!nir_scalar_is_alu(s))
      return (struct share_low_bits){0};

   /* Sources are chased only for the opcodes handled below, which all take
    * per-component sources; chasing a source of an op such as pack_32_2x16
    * or fdot would trip nir_scalar_chase_alu_src()'s assertion. */
   const nir_op op = nir_scalar_alu_op(s);
   switch (op) {
   case nir_op_mov:
      return src_low_bits(s, 0, depth);
   case nir_op_bcsel: {
      struct share_low_bits x = src_low_bits(s, 1, depth);
      struct share_low_bits y = src_low_bits(s, 2, depth);
      unsigned bits = MIN2(x.bits, y.bits);
      uint32_t diff = (x.value ^ y.value) & low_bits_mask(bits);
      if (diff)
         bits = ffs(diff) - 1;
      return (struct share_low_bits){bits, x.value & low_bits_mask(bits)};
   }
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_iand: {
      struct share_low_bits x = src_low_bits(s, 0, depth);
      struct share_low_bits y = src_low_bits(s, 1, depth);
      unsigned bits = MIN2(x.bits, y.bits);
      uint32_t v = op == nir_op_iadd ? x.value + y.value :
                   op == nir_op_isub ? x.value - y.value :
                   op == nir_op_ior  ? x.value | y.value :
                   op == nir_op_ixor ? x.value ^ y.value : x.value & y.value;
      if (op == nir_op_iand) {
         bits = MAX2(bits, MAX2(low_bits_tz(x), low_bits_tz(y)));
      }
      return (struct share_low_bits){bits, v & low_bits_mask(bits)};
   }
   case nir_op_imul:
   case nir_op_amul: {
      struct share_low_bits x = src_low_bits(s, 0, depth);
      struct share_low_bits y = src_low_bits(s, 1, depth);
      const unsigned cap = op == nir_op_amul ? 24 : 32;
      if (x.bits == 32 && x.value == 0)
         return (struct share_low_bits){32, 0};
      if (y.bits == 32 && y.value == 0)
         return (struct share_low_bits){32, 0};
      if (x.bits == 32) {
         unsigned bits = MIN2(y.bits + (unsigned)(ffs(x.value) - 1), cap);
         return (struct share_low_bits){bits,
                                        (x.value * y.value) & low_bits_mask(bits)};
      }
      if (y.bits == 32) {
         unsigned bits = MIN2(x.bits + (unsigned)(ffs(y.value) - 1), cap);
         return (struct share_low_bits){bits,
                                        (x.value * y.value) & low_bits_mask(bits)};
      }
      unsigned tz0 = MIN2(low_bits_tz(x), cap);
      unsigned tz1 = MIN2(low_bits_tz(y), cap);
      return (struct share_low_bits){MIN2(tz0 + tz1, 32), 0};
   }
   case nir_op_ishl: {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(shift))
         return (struct share_low_bits){0};
      unsigned sh = nir_scalar_as_uint(shift) & 31;
      struct share_low_bits x = src_low_bits(s, 0, depth);
      unsigned bits = MIN2(x.bits + sh, 32);
      return (struct share_low_bits){bits,
                                     (x.value << sh) & low_bits_mask(bits)};
   }
   case nir_op_ushr: {
      nir_scalar shift = nir_scalar_chase_alu_src(s, 1);
      if (!nir_scalar_is_const(shift))
         return (struct share_low_bits){0};
      unsigned sh = nir_scalar_as_uint(shift) & 31;
      struct share_low_bits x = src_low_bits(s, 0, depth);
      if (x.bits <= sh)
         return (struct share_low_bits){0};
      unsigned bits = x.bits - sh;
      return (struct share_low_bits){bits,
                                     (x.value >> sh) & low_bits_mask(bits)};
   }
   default:
      return (struct share_low_bits){0};
   }
}

static bool
add_const_no_wrap(nir_shader *shader, struct hash_table *ranges,
                  nir_scalar x, uint32_t k)
{
   if (k == 0)
      return true;
   struct share_low_bits low = known_low_bits(x, 12);
   if (low.bits >= 32) {
      if ((uint64_t)low.value + k <= UINT32_MAX)
         return true;
   } else if ((uint64_t)low.value + k < (1ull << low.bits)) {
      return true;
   }
   if (ranges) {
      uint32_t ub = nir_unsigned_upper_bound(shader, ranges, x);
      if ((uint64_t)ub + k <= UINT32_MAX)
         return true;
   }
   return false;
}

/* Strip redundant masks iand(x, mask) whose cleared bits are already proven 0. */
static nir_scalar
strip_noop_iand(nir_scalar s)
{
   for (unsigned iter = 0; iter < 4; iter++) {
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_iand ||
          s.def->bit_size != 32)
         break;
      nir_scalar a = nir_scalar_chase_alu_src(s, 0);
      nir_scalar b = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
         break;
      uint32_t mask = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
      nir_scalar other = nir_scalar_is_const(a) ? b : a;
      uint32_t cleared = ~mask;
      if (!cleared) {
         s = other;
         continue;
      }
      struct share_low_bits low = known_low_bits(other, 12);
      if ((low.bits >= 32 || (cleared >> low.bits) == 0) &&
          (low.value & cleared) == 0) {
         s = other;
         continue;
      }
      break;
   }
   return s;
}

/* Whether a 32-bit iadd(x, k) or disjoint ior(x, k) cannot wrap. */
static bool
peel_const_add_step(nir_shader *shader, struct hash_table *ranges,
                    nir_scalar s, bool allow_sat,
                    nir_scalar *base_out, uint32_t *k_out, bool *is_sat_out)
{
   if (!nir_scalar_is_alu(s) || s.def->bit_size != 32)
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_ior &&
       !(allow_sat && op == nir_op_uadd_sat))
      return false;

   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(a) == nir_scalar_is_const(b))
      return false;

   uint32_t k = (uint32_t)nir_scalar_as_uint(nir_scalar_is_const(a) ? a : b);
   nir_scalar other = nir_scalar_is_const(a) ? b : a;

   if (op == nir_op_uadd_sat) {
      *base_out = other;
      *k_out = k;
      *is_sat_out = true;
      return true;
   }
   if (op == nir_op_iadd) {
      if (nir_instr_as_alu(nir_def_instr(s.def))->no_unsigned_wrap ||
          add_const_no_wrap(shader, ranges, other, k)) {
         *base_out = other;
         *k_out = k;
         *is_sat_out = false;
         return true;
      }
      return false;
   }
   /* nir_op_ior: exact non-wrapping addition iff all set bits of k are
    * statically proven zero in `other`. */
   struct share_low_bits low = known_low_bits(other, 12);
   if ((low.bits >= 32 || (k >> low.bits) == 0) && (low.value & k) == 0) {
      *base_out = other;
      *k_out = k;
      *is_sat_out = false;
      return true;
   }
   return false;
}

/* Match end = const > 255, iadd.nuw(X, k), iadd.nuw(iadd.nuw(X, c), n), or
 * (when size_below_u32_max guarantees size < UINT32_MAX so a saturated
 * UINT32_MAX end is always out of bounds) the uadd_sat equivalents. Inner
 * iadd is peeled only when proven non-wrapping so wrapping additions
 * are never turned into saturating bases. */
static bool
match_end(nir_shader *shader, struct hash_table *ranges,
          nir_scalar end, bool strict_lt, bool size_below_u32_max,
          nir_scalar *x, uint32_t *c, uint32_t *n, bool *saturating)
{
   uint32_t k = 0;
   if (scalar_const(end, &k)) {
      if (k <= SHARE_BOUNDS_MAX_IMM)
         return false;
      *x = (nir_scalar){0};
      *c = strict_lt ? k : k - 1;
      *n = 1;
      *saturating = false;
      return true;
   }

   if (strict_lt) {
      /* bounds_lt_agx(data, off, limit): off < limit <=> 1 <= usub_sat(limit, off).
       * Because UINT32_MAX < limit is always false for every uint32_t limit,
       * uadd_sat(X, c) < limit <=> c + 1 <= usub_sat(limit, X) holds even when
       * limit == UINT32_MAX. Peel chains of top-level uadd_sat, non-wrapping
       * iadd, disjoint ior, and no-op iand masks. */
      nir_scalar cur = strip_noop_iand(end);
      uint32_t acc = 0;
      bool any_sat = false;
      bool peeled_nonsat = false;
      for (unsigned depth = 0; depth < 6; depth++) {
         nir_scalar next;
         uint32_t step_k = 0;
         bool step_sat = false;
         if (!peel_const_add_step(shader, ranges, cur, !peeled_nonsat,
                                  &next, &step_k, &step_sat))
            break;
         if (UINT32_MAX - acc < step_k)
            break;
         acc += step_k;
         any_sat |= step_sat;
         if (!step_sat)
            peeled_nonsat = true;
         cur = strip_noop_iand(next);
      }
      *x = cur;
      *c = acc;
      *n = 1;
      *saturating = any_sat;
      return !nir_scalar_is_const(*x);
   }

   nir_scalar cur = strip_noop_iand(end);
   nir_scalar inner;
   uint32_t outer_n = 0;
   bool outer_sat = false;
   if (!peel_const_add_step(shader, ranges, cur, size_below_u32_max,
                            &inner, &outer_n, &outer_sat))
      return false;
   if (outer_n == 0)
      return false;

   *n = outer_n;
   uint32_t acc = 0;
   bool any_sat = outer_sat;
   bool peeled_nonsat = !outer_sat;
   inner = strip_noop_iand(inner);
   for (unsigned depth = 0; depth < 4; depth++) {
      nir_scalar next;
      uint32_t step_k = 0;
      bool step_sat = false;
      if (!peel_const_add_step(shader, ranges, inner,
                               size_below_u32_max && !peeled_nonsat,
                               &next, &step_k, &step_sat))
         break;
      if (UINT32_MAX - acc < step_k)
         break;
      acc += step_k;
      any_sat |= step_sat;
      if (!step_sat)
         peeled_nonsat = true;
      inner = strip_noop_iand(next);
   }

   *x = inner;
   *c = acc;
   if (*n > SHARE_BOUNDS_MAX_IMM) {
      if (*c == 0) {
         *c = *n - 1;
         *n = 1;
      } else {
         return false;
      }
   }

   *saturating = any_sat;
   return !nir_scalar_is_const(*x);
}

static uint32_t
group_hash(const void *key)
{
   const struct bound_group *g = key;
   uint32_t h = _mesa_hash_pointer(g->x.def) ^ (g->x.comp * 31);
   return h ^ (_mesa_hash_pointer(g->size.def) * 7) ^ g->size.comp;
}

static bool
group_equal(const void *a, const void *b)
{
   const struct bound_group *x = a, *y = b;
   return nir_scalar_equal(x->x, y->x) && nir_scalar_equal(x->size, y->size);
}

static int
bound_read_cmp(const void *pa, const void *pb)
{
   const struct bound_read *a = pa, *b = pb;
   if (a->c != b->c)
      return a->c < b->c ? -1 : 1;
   if (a->n != b->n)
      return a->n < b->n ? -1 : 1;
   return (a->alu->instr.index > b->alu->instr.index) -
          (a->alu->instr.index < b->alu->instr.index);
}

static bool
share_group(nir_builder *b, struct bound_group *g, void *mem_ctx)
{
   unsigned count = util_dynarray_num_elements(&g->reads, struct bound_read);
   if (count < 2)
      return false;

   struct bound_read *reads = g->reads.data;
   qsort(reads, count, sizeof(*reads), bound_read_cmp);

   BITSET_WORD *done = BITSET_RZALLOC(mem_ctx, count);
   unsigned *win = ralloc_array(mem_ctx, unsigned, count);
   bool progress = false;

   for (unsigned i = 0; i < count; i++) {
      if (BITSET_TEST(done, i))
         continue;

      uint32_t c_min = reads[i].c;
      unsigned win_count = 0;
      unsigned alu_reads = 0;
      bool any_sat = false;
      for (unsigned j = i; j < count; j++) {
         if (BITSET_TEST(done, j))
            continue;
         if ((uint64_t)reads[j].c - c_min >= SHARE_BOUNDS_MAX_IMM)
            break;
         if ((uint64_t)reads[j].c - c_min + reads[j].n <= SHARE_BOUNDS_MAX_IMM) {
            win[win_count++] = j;
            alu_reads +=
               reads[j].alu->op == nir_op_bounds_agx || reads[j].c > 0;
            any_sat |= reads[j].saturating;
         }
      }

      if (win_count < 2 || alu_reads < 2)
         continue;

      unsigned earliest = win[0];
      for (unsigned k = 1; k < win_count; k++) {
         if (reads[win[k]].alu->instr.index < reads[earliest].alu->instr.index)
            earliest = win[k];
      }

      b->cursor = nir_before_instr(&reads[earliest].alu->instr);

      nir_def *base;
      if (g->x.def) {
         nir_def *x = nir_mov_scalar(b, g->x);
         if (!c_min) {
            base = x;
         } else if (any_sat) {
            base = nir_uadd_sat(b, x, nir_imm_int(b, c_min));
         } else {
            base = nir_iadd_imm(b, x, c_min);
            nir_instr_as_alu(nir_def_instr(base))->no_unsigned_wrap = true;
         }
      } else {
         base = nir_imm_int(b, c_min);
      }
      nir_def *rest = nir_usub_sat(b, nir_mov_scalar(b, g->size), base);

      for (unsigned k = 0; k < win_count; k++) {
         unsigned idx = win[k];
         uint64_t imm = (uint64_t)reads[idx].c - c_min + reads[idx].n;
         b->cursor = nir_before_instr(&reads[idx].alu->instr);
         reads[idx].alu->op = nir_op_bounds_agx;
         nir_src_rewrite(&reads[idx].alu->src[1].src, nir_imm_int(b, imm));
         reads[idx].alu->src[1].swizzle[0] = 0;
         nir_src_rewrite(&reads[idx].alu->src[2].src, rest);
         reads[idx].alu->src[2].swizzle[0] = 0;
         BITSET_SET(done, idx);
      }

      progress = true;
   }

   return progress;
}

static bool
share_block(nir_builder *b, nir_block *block, bool size_below_u32_max,
            struct hash_table *ranges, void *mem_ctx)
{
   struct set *groups = _mesa_set_create(mem_ctx, group_hash, group_equal);
   struct util_dynarray order;
   util_dynarray_init(&order, mem_ctx);

   nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      const bool strict_lt = alu->op == nir_op_bounds_lt_agx;
      if ((alu->op != nir_op_bounds_agx && !strict_lt) ||
          alu->def.bit_size != 32 || alu->def.num_components != 1)
         continue;

      nir_scalar end = nir_scalar_resolved(alu->src[1].src.ssa,
                                           alu->src[1].swizzle[0]);
      nir_scalar size = nir_scalar_resolved(alu->src[2].src.ssa,
                                            alu->src[2].swizzle[0]);
      if (size.def->bit_size != 32)
         continue;

      struct bound_read read = {.alu = alu};
      nir_scalar x;
      if (!match_end(b->shader, ranges, end, strict_lt, size_below_u32_max, &x,
                     &read.c, &read.n, &read.saturating))
         continue;

      struct bound_group key = {.x = x, .size = size};
      bool found = false;
      struct set_entry *e = _mesa_set_search_or_add(groups, &key, &found);
      struct bound_group *g;
      if (!found) {
         g = ralloc(mem_ctx, struct bound_group);
         *g = key;
         util_dynarray_init(&g->reads, mem_ctx);
         e->key = g;
         util_dynarray_append(&order, g);
      } else {
         g = (struct bound_group *)e->key;
      }
      util_dynarray_append(&g->reads, read);
   }

   bool progress = false;
   util_dynarray_foreach(&order, struct bound_group *, g)
      progress |= share_group(b, *g, mem_ctx);

   return progress;
}

bool
agx_nir_share_bounds(nir_shader *s, bool size_below_u32_max)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct hash_table *ranges = _mesa_pointer_hash_table_create(mem_ctx);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_index_instrs(impl);

   nir_foreach_block(block, impl)
      progress |= share_block(&b, block, size_below_u32_max, ranges, mem_ctx);

   ralloc_free(mem_ctx);
   nir_foreach_function_impl(other, s) {
      if (other != impl)
         nir_no_progress(other);
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}
