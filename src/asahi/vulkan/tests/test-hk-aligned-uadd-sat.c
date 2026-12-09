/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

struct shader_counts {
   unsigned uadd_sat;
   unsigned iadd_nuw;
   unsigned usub_sat;
   unsigned bounds_agx;
   unsigned load_global;
   unsigned load_global_max_comps;
   unsigned load_global_bounded;
};

static struct shader_counts
count_ops(nir_shader *nir)
{
   struct shader_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_uadd_sat)
                  c.uadd_sat++;
               else if (alu->op == nir_op_iadd && alu->no_unsigned_wrap)
                  c.iadd_nuw++;
               else if (alu->op == nir_op_usub_sat)
                  c.usub_sat++;
               else if (alu->op == nir_op_bounds_agx)
                  c.bounds_agx++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global) {
                  c.load_global++;
                  if (intr->num_components > c.load_global_max_comps)
                     c.load_global_max_comps = intr->num_components;
               } else if (intr->intrinsic == nir_intrinsic_load_global_bounded) {
                  c.load_global_bounded++;
               }
            }
         }
      }
   }
   return c;
}

static nir_def *
make_input_u32(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 32,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 4);
}

static nir_def *
make_input_u64(nir_builder *b, unsigned offset)
{
   return nir_load_global_constant(b, 1, 64,
                                   nir_imm_int64(b, 0x100000000ull + offset),
                                   .align_mul = 8);
}

static void
store_at(nir_builder *b, uint64_t addr, nir_def *val)
{
   nir_store_global(b, val, nir_imm_int64(b, addr),
                    .align_mul = 4,
                    .write_mask = (1u << val->num_components) - 1);
}

static nir_intrinsic_instr *
find_store_at(nir_shader *nir, uint64_t addr)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_global)
               continue;
            nir_scalar a = nir_scalar_resolved(intr->src[1].ssa, 0);
            if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == addr)
               return intr;
         }
      }
   }
   return NULL;
}

static nir_def *
find_input_load(nir_shader *nir, unsigned offset)
{
   const uint64_t target = 0x100000000ull + offset;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            nir_scalar a = nir_scalar_resolved(intr->src[0].ssa, 0);
            if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == target)
               return &intr->def;
         }
      }
   }
   return NULL;
}

static bool
is_binop_with_const(nir_scalar s, nir_op op, bool require_nuw,
                    nir_scalar *other_out, uint32_t expected_const)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != op)
      return false;
   if (require_nuw && !nir_instr_as_alu(nir_def_instr(s.def))->no_unsigned_wrap)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar b = nir_scalar_chase_alu_src(s, 1);
   if (nir_scalar_is_const(a) && nir_scalar_as_uint(a) == expected_const) {
      *other_out = b;
      return true;
   }
   if (nir_scalar_is_const(b) && nir_scalar_as_uint(b) == expected_const) {
      *other_out = a;
      return true;
   }
   return false;
}

/* Aligned shifted/multiplied/masked/selected terms with k below the proven
 * alignment lower to iadd with no_unsigned_wrap. */
static void
test_aligned_lowers_to_iadd_nuw(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "aligned_lowers");
   nir_def *idx = make_input_u32(&b, 0);
   nir_def *cond = nir_ine_imm(&b, make_input_u32(&b, 4), 0);

   nir_def *shifted = nir_ishl_imm(&b, idx, 4);
   nir_def *r0 = nir_uadd_sat(&b, shifted, nir_imm_int(&b, 12));
   /* Constant on LHS commutes identically. */
   nir_def *r1 = nir_uadd_sat(&b, nir_imm_int(&b, 4), nir_iadd_imm(&b, shifted, 8));
   /* Multiplied by 16 is 16-byte aligned; +15 cannot carry out of bit 3. */
   nir_def *r2 = nir_uadd_sat(&b, nir_imul_imm(&b, idx, 16), nir_imm_int(&b, 15));
   /* Masked low bits and aligned bcsel arms both prove alignment. */
   nir_def *masked = nir_iand_imm(&b, idx, ~0x7u);
   nir_def *sel = nir_bcsel(&b, cond, masked, nir_ishl_imm(&b, idx, 3));
   nir_def *r3 = nir_uadd_sat(&b, sel, nir_imm_int(&b, 4));

   store_at(&b, 0x200000000ull, nir_vec4(&b, r0, r1, r2, r3));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_aligned_uadd_sat);
   CHECK(progress);
   nir_validate_shader(b.shader, "aligned_lowers");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.uadd_sat == 0);
   CHECK(c.iadd_nuw == 4);
   ralloc_free(b.shader);
}

/* Boundary and unaligned cases that could wrap must remain uadd_sat. */
static void
test_unaligned_and_boundary_stay_uadd_sat(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "unaligned_stays");
   nir_def *idx = make_input_u32(&b, 0);
   nir_def *cond = nir_ine_imm(&b, make_input_u32(&b, 4), 0);
   nir_def *shifted16 = nir_ishl_imm(&b, idx, 4);

   /* 16-byte aligned + 16 can overflow at 0xfffffff0 + 16. */
   nir_def *r0 = nir_uadd_sat(&b, shifted16, nir_imm_int(&b, 16));
   /* (idx << 4) + 12 is only 4-byte aligned, so +4 can overflow at 0xfffffffc + 4. */
   nir_def *r1 = nir_uadd_sat(&b, nir_iadd_imm(&b, shifted16, 12), nir_imm_int(&b, 4));
   /* One unaligned bcsel arm disqualifies the select. */
   nir_def *sel = nir_bcsel(&b, cond, shifted16, nir_ishl_imm(&b, idx, 2));
   nir_def *r2 = nir_uadd_sat(&b, sel, nir_imm_int(&b, 12));
   /* Top bit set in k (mask = UINT32_MAX) must not lower unknown (idx << 31). */
   nir_def *r3 = nir_uadd_sat(&b, nir_ishl_imm(&b, idx, 31),
                              nir_imm_int(&b, 0x80000000u));

   store_at(&b, 0x200000000ull, nir_vec4(&b, r0, r1, r2, r3));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_aligned_uadd_sat);
   CHECK(!progress);
   nir_validate_shader(b.shader, "unaligned_stays");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.uadd_sat == 4);
   CHECK(c.iadd_nuw == 0);
   ralloc_free(b.shader);
}

/* Edge cases: k == 0 simplifies directly to the exact non-constant operand;
 * swizzled vector lanes, two-constant, vector, and 16-bit uadd_sat preserve
 * their exact operands and opcodes. */
static void
test_edge_cases(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "edge_cases");
   nir_def *idx = make_input_u32(&b, 0);
   nir_def *other = make_input_u32(&b, 4);
   nir_def *shifted16 = nir_ishl_imm(&b, idx, 4);

   /* k == 0 replaces with other directly without emitting iadd. */
   nir_def *zero_add = nir_uadd_sat(&b, other, nir_imm_int(&b, 0));

   /* Swizzle into a vector must inspect the selected component, not .x. */
   nir_def *pair = nir_vec2(&b, shifted16, other);
   nir_def *bad_lane = nir_uadd_sat(&b, nir_channel(&b, pair, 1), nir_imm_int(&b, 4));
   nir_def *good_lane = nir_uadd_sat(&b, nir_channel(&b, pair, 0), nir_imm_int(&b, 12));

   /* Both constants: left to constant folding. */
   nir_def *both_const = nir_uadd_sat(&b, nir_imm_int(&b, 0xfffffff0u),
                                      nir_imm_int(&b, 16));

   /* Non-scalar, non-32-bit, and vector-input scalar ALU (pack_32_2x16) are
    * left untouched without asserting in m5_offset_aligned(). */
   nir_def *vec = nir_uadd_sat(&b, nir_vec2(&b, shifted16, shifted16),
                               nir_imm_ivec2(&b, 4, 4));
   nir_def *narrow = nir_uadd_sat(&b, nir_ishl_imm(&b, nir_u2u16(&b, idx), 4),
                                  nir_imm_intN_t(&b, 4, 16));
   nir_def *packed = nir_pack_32_2x16(&b, nir_vec2(&b, nir_u2u16(&b, idx),
                                                   nir_u2u16(&b, other)));
   nir_def *packed_add = nir_uadd_sat(&b, packed, nir_imm_int(&b, 4));

   store_at(&b, 0x200000000ull, zero_add);
   store_at(&b, 0x200000004ull, bad_lane);
   store_at(&b, 0x200000008ull, good_lane);
   store_at(&b, 0x20000000cull, both_const);
   store_at(&b, 0x200000010ull, vec);
   store_at(&b, 0x200000018ull, nir_u2u32(&b, narrow));
   store_at(&b, 0x20000001cull, packed_add);

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_aligned_uadd_sat);
   CHECK(progress);
   nir_validate_shader(b.shader, "edge_cases");

   nir_def *idx_after = find_input_load(b.shader, 0);
   nir_def *other_after = find_input_load(b.shader, 4);
   CHECK(idx_after && other_after);

   nir_intrinsic_instr *st_zero = find_store_at(b.shader, 0x200000000ull);
   nir_intrinsic_instr *st_bad = find_store_at(b.shader, 0x200000004ull);
   nir_intrinsic_instr *st_good = find_store_at(b.shader, 0x200000008ull);
   nir_intrinsic_instr *st_const = find_store_at(b.shader, 0x20000000cull);
   nir_intrinsic_instr *st_vec = find_store_at(b.shader, 0x200000010ull);
   nir_intrinsic_instr *st_narrow = find_store_at(b.shader, 0x200000018ull);
   nir_intrinsic_instr *st_packed = find_store_at(b.shader, 0x20000001cull);
   CHECK(st_zero && st_bad && st_good && st_const && st_vec && st_narrow &&
         st_packed);

   /* zero_add resolved to `other`, not `idx`. */
   nir_scalar s_zero = nir_scalar_resolved(st_zero->src[0].ssa, 0);
   CHECK(s_zero.def == other_after && s_zero.comp == 0);

   /* bad_lane stayed uadd_sat(other, 4). */
   nir_scalar bad_term;
   CHECK(is_binop_with_const(nir_scalar_resolved(st_bad->src[0].ssa, 0),
                             nir_op_uadd_sat, false, &bad_term, 4));
   CHECK(bad_term.def == other_after && bad_term.comp == 0);

   /* good_lane became iadd.nuw(idx << 4, 12). */
   nir_scalar good_term;
   CHECK(is_binop_with_const(nir_scalar_resolved(st_good->src[0].ssa, 0),
                             nir_op_iadd, true, &good_term, 12));
   CHECK(nir_scalar_is_alu(good_term) &&
         nir_scalar_alu_op(good_term) == nir_op_ishl);
   CHECK(nir_scalar_chase_alu_src(good_term, 0).def == idx_after);
   nir_scalar good_shift = nir_scalar_chase_alu_src(good_term, 1);
   CHECK(nir_scalar_is_const(good_shift) && nir_scalar_as_uint(good_shift) == 4);

   /* both_const, vec, narrow, and packed_add stayed uadd_sat. */
   nir_scalar s_const = nir_scalar_resolved(st_const->src[0].ssa, 0);
   CHECK(nir_scalar_is_alu(s_const) && nir_scalar_alu_op(s_const) == nir_op_uadd_sat);
   nir_alu_instr *vec_alu = nir_def_as_alu(st_vec->src[0].ssa);
   CHECK(vec_alu->op == nir_op_uadd_sat && vec_alu->def.num_components == 2);
   nir_scalar s_narrow = nir_scalar_resolved(st_narrow->src[0].ssa, 0);
   CHECK(nir_scalar_is_alu(s_narrow) && nir_scalar_alu_op(s_narrow) == nir_op_u2u32);
   nir_scalar narrow_src = nir_scalar_chase_alu_src(s_narrow, 0);
   CHECK(nir_scalar_is_alu(narrow_src) &&
         nir_scalar_alu_op(narrow_src) == nir_op_uadd_sat &&
         narrow_src.def->bit_size == 16);
   nir_scalar packed_term;
   CHECK(is_binop_with_const(nir_scalar_resolved(st_packed->src[0].ssa, 0),
                             nir_op_uadd_sat, false, &packed_term, 4));
   CHECK(nir_scalar_is_alu(packed_term) &&
         nir_scalar_alu_op(packed_term) == nir_op_pack_32_2x16);

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.uadd_sat == 5);
   CHECK(c.iadd_nuw == 1);
   ralloc_free(b.shader);
}

/* Lowering aligned uadd_sat to iadd.nuw feeds agx_nir_share_bounds even without
 * size_below_u32_max, producing exact immediates 4 and 12 against one shared
 * usub_sat(size, idx << 4). */
static void
test_feeds_share_bounds(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "feeds_share_bounds");
   nir_def *idx = make_input_u32(&b, 0);
   nir_def *size = make_input_u32(&b, 4);
   nir_def *d0 = make_input_u32(&b, 8);
   nir_def *d1 = make_input_u32(&b, 12);

   nir_def *base = nir_ishl_imm(&b, idx, 4);
   nir_def *end0 = nir_uadd_sat(&b, base, nir_imm_int(&b, 4));
   nir_def *off1 = nir_uadd_sat(&b, base, nir_imm_int(&b, 8));
   nir_def *end1 = nir_uadd_sat(&b, off1, nir_imm_int(&b, 4));

   nir_def *b0 = nir_bounds_agx(&b, d0, end0, size);
   nir_def *b1 = nir_bounds_agx(&b, d1, end1, size);
   store_at(&b, 0x200000000ull, b0);
   store_at(&b, 0x200000004ull, b1);

   bool p1 = false, p2 = false;
   NIR_PASS(p1, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(p2, b.shader, agx_nir_share_bounds, false);
   CHECK(p1 && p2);
   nir_validate_shader(b.shader, "feeds_share_bounds");

   nir_def *idx_after = find_input_load(b.shader, 0);
   nir_def *size_after = find_input_load(b.shader, 4);
   nir_def *d0_after = find_input_load(b.shader, 8);
   nir_def *d1_after = find_input_load(b.shader, 12);
   nir_intrinsic_instr *st0 = find_store_at(b.shader, 0x200000000ull);
   nir_intrinsic_instr *st1 = find_store_at(b.shader, 0x200000004ull);
   CHECK(idx_after && size_after && d0_after && d1_after && st0 && st1);

   nir_scalar s0 = nir_scalar_resolved(st0->src[0].ssa, 0);
   nir_scalar s1 = nir_scalar_resolved(st1->src[0].ssa, 0);
   CHECK(nir_scalar_is_alu(s0) && nir_scalar_alu_op(s0) == nir_op_bounds_agx);
   CHECK(nir_scalar_is_alu(s1) && nir_scalar_alu_op(s1) == nir_op_bounds_agx);

   CHECK(nir_scalar_chase_alu_src(s0, 0).def == d0_after);
   CHECK(nir_scalar_chase_alu_src(s1, 0).def == d1_after);
   nir_scalar imm0 = nir_scalar_chase_alu_src(s0, 1);
   nir_scalar imm1 = nir_scalar_chase_alu_src(s1, 1);
   CHECK(nir_scalar_is_const(imm0) && nir_scalar_as_uint(imm0) == 4);
   CHECK(nir_scalar_is_const(imm1) && nir_scalar_as_uint(imm1) == 12);

   nir_scalar rem0 = nir_scalar_chase_alu_src(s0, 2);
   nir_scalar rem1 = nir_scalar_chase_alu_src(s1, 2);
   CHECK(nir_scalar_equal(rem0, rem1));
   CHECK(nir_scalar_is_alu(rem0) && nir_scalar_alu_op(rem0) == nir_op_usub_sat);
   CHECK(nir_scalar_chase_alu_src(rem0, 0).def == size_after);
   nir_scalar sub_base = nir_scalar_chase_alu_src(rem0, 1);
   CHECK(nir_scalar_is_alu(sub_base) && nir_scalar_alu_op(sub_base) == nir_op_ishl);
   CHECK(nir_scalar_chase_alu_src(sub_base, 0).def == idx_after);
   nir_scalar sub_shift = nir_scalar_chase_alu_src(sub_base, 1);
   CHECK(nir_scalar_is_const(sub_shift) && nir_scalar_as_uint(sub_shift) == 4);

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.uadd_sat == 0);
   CHECK(c.usub_sat == 1);
   CHECK(c.bounds_agx == 2);
   ralloc_free(b.shader);
}

/* Regression: lowering uadd_sat(X, 12) to iadd.nuw must NOT let
 * hk_nir_merge_buffer_words merge it with wrapping iadd(X, 16) when X is only
 * 16-byte aligned (at X = 0xfffffff0 and size = 16, the second load wraps to
 * offset 0 and is in bounds, while a merged lane would compute end = UINT32_MAX
 * and zero it). */
static void
test_merge_rejects_wrapping_boundary(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_rejects_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *off0 = nir_uadd_sat(&b, x, nir_imm_int(&b, 12));
   nir_def *off1 = nir_iadd_imm(&b, x, 16);
   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base, off1, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, l0);
   store_at(&b, 0x200000004ull, l1);

   bool lowered = false, merged = false;
   NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(lowered);
   CHECK(!merged);
   nir_validate_shader(b.shader, "merge_rejects_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 2);
   CHECK(c.load_global == 0);
   CHECK(c.bounds_agx == 0);
   ralloc_free(b.shader);
}

/* Positive merge case: aligned uadd_sat structured-buffer offsets within the
 * same 16-byte record (X, uadd_sat(X, 4), uadd_sat(X, 8), uadd_sat(X, 12))
 * lower to iadd.nuw and merge into one vec4 load_global whose four words share
 * one usub_sat(size, X) remaining-bytes bound with immediates 4, 8, 12, 16. */
static void
test_merge_aligned_record_succeeds(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_aligned_record");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, x, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 4)),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l2 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 8)),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l3 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 12)),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec4(&b, l0, l1, l2, l3));

   bool lowered1 = false, merged = false;
   NIR_PASS(lowered1, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(lowered1 && merged);
   nir_validate_shader(b.shader, "merge_aligned_record");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 4);
   CHECK(c.bounds_agx == 4);
   CHECK(c.uadd_sat == 0);
   CHECK(c.usub_sat == 1);

   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
   CHECK(st);
   nir_scalar rem_first = {0};
   for (unsigned j = 0; j < 4; j++) {
      nir_scalar lane = nir_scalar_resolved(st->src[0].ssa, j);
      CHECK(nir_scalar_is_alu(lane) &&
            nir_scalar_alu_op(lane) == nir_op_bounds_agx);
      nir_scalar imm = nir_scalar_chase_alu_src(lane, 1);
      nir_scalar rem = nir_scalar_chase_alu_src(lane, 2);
      CHECK(nir_scalar_is_const(imm) && nir_scalar_as_uint(imm) == 4u * (j + 1));
      CHECK(nir_scalar_is_alu(rem) && nir_scalar_alu_op(rem) == nir_op_usub_sat);
      if (j == 0)
         rem_first = rem;
      else
         CHECK(nir_scalar_equal(rem, rem_first));
   }
   ralloc_free(b.shader);
}

/* Regression: merging an earlier group whose load supplies the bound of a
 * later mergeable group must rewrite the later group's bounds_agx to the
 * live merged value instead of a removed SSA definition. */
static void
test_merge_bound_from_earlier_group(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_chained_bound");
   nir_def *base0 = make_input_u64(&b, 0);
   nir_def *base1 = make_input_u64(&b, 8);
   nir_def *idx = make_input_u32(&b, 16);
   nir_def *size0 = make_input_u32(&b, 20);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   /* Group 0: two bounded words made mergeable by aligned uadd_sat lowering. */
   nir_def *a0 = nir_load_global_bounded(&b, 1, 32, base0, x, size0,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *a1 = nir_load_global_bounded(&b, 1, 32, base0,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 4)),
                                         size0, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);

   /* Group 1: uses a1 (from Group 0) as its descriptor bound. */
   nir_def *b0 = nir_load_global_bounded(&b, 1, 32, base1, x, a1,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *b1 = nir_load_global_bounded(&b, 1, 32, base1,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 4)),
                                         a1, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec4(&b, a0, a1, b0, b1));

   bool lowered = false, merged = false;
   NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(lowered && merged);
   nir_validate_shader(b.shader, "merge_chained_bound");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 2);
   CHECK(c.bounds_agx == 4);
   ralloc_free(b.shader);
}

/* Regression: constant-offset bounded loads at 0xfffffff8 and 0xfffffffc
 * must not merge because 0xfffffffc + 4 > UINT32_MAX returns zero in
 * separate lowering, whereas merged uadd_sat saturates to UINT32_MAX. */
static void
test_merge_rejects_const_end_overflow(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_const_end_overflow");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *size = make_input_u32(&b, 8);

   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_imm_int(&b, 0xfffffff8u), size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_imm_int(&b, 0xfffffffcu), size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   bool merged = false;
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(!merged);
   nir_validate_shader(b.shader, "merge_const_end_overflow");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 2);
   CHECK(c.load_global == 0);
   CHECK(c.bounds_agx == 0);
   ralloc_free(b.shader);
}

/* Shared-base iadd.nuw(base, k0) + iadd.nuw(base, k0 + 4) on a non-power-of-two
 * stride proves no wrap without power-of-two alignment and still merges. */
static void
test_merge_shared_base_iadd_nuw(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_shared_iadd_nuw");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *row = nir_imul_imm(&b, idx, 12);

   nir_def *off0 = nir_iadd(&b, row, nir_imm_int(&b, 4));
   nir_def_as_alu(off0)->no_unsigned_wrap = true;
   nir_def *off1 = nir_iadd(&b, row, nir_imm_int(&b, 8));
   nir_def_as_alu(off1)->no_unsigned_wrap = true;

   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base, off1, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   bool merged = false;
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(merged);
   nir_validate_shader(b.shader, "merge_shared_iadd_nuw");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 2);
   CHECK(c.bounds_agx == 2);
   ralloc_free(b.shader);
}

/* Regression: raw physical load_global at base + u2u64(off) and
 * base + u2u64(off + 4) must not merge without a no-wrap proof because
 * off = 0xfffffffc wraps the second 32-bit offset to 0, whereas a merged vec2
 * would read at base + 0x100000000. */
static void
test_merge_rejects_raw_global_wrap(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_raw_global_wrap");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *x = nir_ishl_imm(&b, idx, 4);

   nir_def *a0 = nir_iadd(&b, base, nir_u2u64(&b, nir_uadd_sat(&b, x, nir_imm_int(&b, 12))));
   nir_def *a1 = nir_iadd(&b, base, nir_u2u64(&b, nir_iadd_imm(&b, x, 16)));
   nir_def *l0 = nir_load_global(&b, 1, 32, a0, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global(&b, 1, 32, a1, .align_mul = 4,
                                 .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   bool lowered = false, merged = false;
   NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(lowered);
   CHECK(!merged);
   nir_validate_shader(b.shader, "merge_raw_global_wrap");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 2);
   CHECK(c.load_global_max_comps == 1);
   ralloc_free(b.shader);
}

/* A field of an indexed record: X = 64 * i + 40 is only 8-aligned, but its
 * low six bits are known, so X + k cannot wrap for k <= 23. Built both as a
 * shift and as the word-index multiply robust structured-buffer reads use. */
static void
test_record_field_lowers(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "record_field");
   nir_def *idx = make_input_u32(&b, 0);
   nir_def *shifted = nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 6), 40);
   nir_def *words = nir_amul_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 4), 10), 4);

   nir_def *r0 = nir_uadd_sat(&b, shifted, nir_imm_int(&b, 4));
   nir_def *r1 = nir_uadd_sat(&b, shifted, nir_imm_int(&b, 23));
   nir_def *r2 = nir_uadd_sat(&b, words, nir_imm_int(&b, 8));
   nir_def *r3 = nir_uadd_sat(&b, words, nir_imm_int(&b, 20));
   /* 64 * i + 40 + 24 wraps at i = 0x3ffffff. */
   nir_def *n0 = nir_uadd_sat(&b, shifted, nir_imm_int(&b, 24));
   nir_def *n1 = nir_uadd_sat(&b, words, nir_imm_int(&b, 24));
   /* amul may use 24-bit operands: only the low 24 bits of its product are
    * proven, so (i << 24) * 4 + 2^24 stays saturating, while the same imul
    * is a multiple of 2^26. */
   nir_def *big = nir_ishl_imm(&b, idx, 24);
   nir_def *n2 = nir_uadd_sat(&b, nir_amul_imm(&b, big, 4),
                              nir_imm_int(&b, 1u << 24));
   nir_def *r4 = nir_uadd_sat(&b, nir_imul_imm(&b, big, 4),
                              nir_imm_int(&b, 1u << 24));

   store_at(&b, 0x200000000ull, nir_vec4(&b, r0, r1, r2, r3));
   store_at(&b, 0x200000010ull, nir_vec4(&b, n0, n1, n2, r4));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_aligned_uadd_sat);
   CHECK(progress);
   nir_validate_shader(b.shader, "record_field");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.iadd_nuw == 5);
   CHECK(c.uadd_sat == 3);

   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000010ull);
   CHECK(st);
   for (unsigned i = 0; i < 3; i++) {
      nir_scalar lane = nir_scalar_resolved(st->src[0].ssa, i);
      CHECK(nir_scalar_is_alu(lane) &&
            nir_scalar_alu_op(lane) == nir_op_uadd_sat);
   }
   ralloc_free(b.shader);
}

/* Robust word reads of one record field, addressed as uadd_sat(X, 4) and
 * uadd_sat(X, 8) from X = 4 * (16 * i + 10), merge into one load. */
static void
test_merge_record_field_succeeds(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_record_field");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *idx = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);
   nir_def *x = nir_amul_imm(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 4), 10), 4);

   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, x, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 4)),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l2 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_uadd_sat(&b, x, nir_imm_int(&b, 8)),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec3(&b, l0, l1, l2));

   bool lowered = false, merged = false;
   NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   NIR_PASS(_, b.shader, hk_nir_lower_aligned_uadd_sat);
   CHECK(lowered && merged);
   nir_validate_shader(b.shader, "merge_record_field");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 1);
   CHECK(c.load_global_max_comps == 3);
   /* Every word keeps its own check against the descriptor size. */
   CHECK(c.bounds_agx == 3);
   CHECK(c.uadd_sat == 0);
   ralloc_free(b.shader);
}

/* Two merged vec4 units of one 64B-aligned record share one usub_sat(size, x)
 * with immediates 4..32; when x is only 16B-aligned (so x + 16 may wrap), each
 * unit keeps its own usub_sat(size, unit_x) with immediates 4..16. */
static void
test_merge_multi_unit_shared_rem(void)
{
   for (unsigned shift = 4; shift <= 6; shift += 2) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_multi_unit_rem");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_ishl_imm(&b, idx, shift);

      nir_def *words[8];
      for (unsigned k = 0; k < 8; k++) {
         nir_def *off = k ? nir_iadd_imm(&b, x, 4u * k) : x;
         words[k] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, words[0], words[1], words[2], words[3]));
      store_at(&b, 0x200000010ull, nir_vec4(&b, words[4], words[5], words[6], words[7]));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(merged);
      nir_validate_shader(b.shader, "merge_multi_unit_rem");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 2);
      CHECK(c.bounds_agx == 8);
      CHECK(c.uadd_sat == 0);
      CHECK(c.usub_sat == (shift == 6 ? 1u : 2u));

      nir_intrinsic_instr *st0 = find_store_at(b.shader, 0x200000000ull);
      nir_intrinsic_instr *st1 = find_store_at(b.shader, 0x200000010ull);
      CHECK(st0 && st1);
      nir_scalar rem0 = nir_scalar_chase_alu_src(nir_scalar_resolved(st0->src[0].ssa, 0), 2);
      nir_scalar rem1 = nir_scalar_chase_alu_src(nir_scalar_resolved(st1->src[0].ssa, 0), 2);
      CHECK(nir_scalar_equal(rem0, rem1) == (shift == 6));
      for (unsigned j = 0; j < 4; j++) {
         nir_scalar s0 = nir_scalar_resolved(st0->src[0].ssa, j);
         nir_scalar s1 = nir_scalar_resolved(st1->src[0].ssa, j);
         CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s0, 1)) == 4u * (j + 1));
         CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s1, 1)) ==
               (shift == 6 ? 16u : 0u) + 4u * (j + 1));
      }
      ralloc_free(b.shader);
   }
}

/* Constant-offset merged non-constant SSBO loads emit direct immediate ends
 * against the descriptor bound with neither uadd_sat nor usub_sat. */
static void
test_merge_const_offset_ssbo_immediates(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_const_ssbo");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *size = make_input_u32(&b, 8);
   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, nir_imm_int(&b, 16),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base, nir_imm_int(&b, 20),
                                         size, .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   bool merged = false;
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(merged);
   nir_validate_shader(b.shader, "merge_const_ssbo");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global == 1);
   CHECK(c.bounds_agx == 2);
   CHECK(c.uadd_sat == 0);
   CHECK(c.usub_sat == 0);

   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
   CHECK(st);
   nir_scalar s0 = nir_scalar_resolved(st->src[0].ssa, 0);
   nir_scalar s1 = nir_scalar_resolved(st->src[0].ssa, 1);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s0, 1)) == 20u);
   CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(s1, 1)) == 24u);
   ralloc_free(b.shader);
}

/* Two-term 2D/grid offsets such as ((row * stride) + col) << 4 and
 * (row << 6) + (col << 4) treat the sum as an opaque base term so all four
 * words merge into one vec4 load_global with one shared usub_sat bound, while
 * an unaligned two-term sum without no-wrap proof stays unmerged. */
static void
test_merge_2d_index_record(void)
{
   for (unsigned mode = 0; mode < 2; mode++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_2d_record");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *row = make_input_u32(&b, 8);
      nir_def *stride = make_input_u32(&b, 12);
      nir_def *col = make_input_u32(&b, 16);
      nir_def *size = make_input_u32(&b, 20);
      nir_def *x = mode == 0
         ? nir_ishl_imm(&b, nir_iadd(&b, nir_imul(&b, row, stride), col), 4)
         : nir_iadd(&b, nir_ishl_imm(&b, row, 6), nir_ishl_imm(&b, col, 4));

      nir_def *w[4];
      for (unsigned k = 0; k < 4; k++) {
         nir_def *off = k ? nir_uadd_sat(&b, x, nir_imm_int(&b, 4u * k)) : x;
         w[k] = nir_load_global_bounded(&b, 1, 32, base, off, size,
                                        .align_mul = 4,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, w[0], w[1], w[2], w[3]));

      bool lowered = false, merged = false;
      NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(lowered && merged);
      nir_validate_shader(b.shader, "merge_2d_record");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 4);
      CHECK(c.bounds_agx == 4);
      CHECK(c.uadd_sat == 0);
      CHECK(c.usub_sat == 1);

      nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
      CHECK(st);
      nir_scalar rem0 = nir_scalar_chase_alu_src(nir_scalar_resolved(st->src[0].ssa, 0), 2);
      for (unsigned j = 0; j < 4; j++) {
         nir_scalar lane = nir_scalar_resolved(st->src[0].ssa, j);
         CHECK(nir_scalar_is_alu(lane) &&
               nir_scalar_alu_op(lane) == nir_op_bounds_agx);
         CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(lane, 1)) == 4u * (j + 1));
         CHECK(nir_scalar_equal(nir_scalar_chase_alu_src(lane, 2), rem0));
      }
      ralloc_free(b.shader);
   }

   /* Unaligned two-term sum without no-wrap proof must stay unmerged. */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_2d_unaligned");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *row = make_input_u32(&b, 8);
   nir_def *col = make_input_u32(&b, 12);
   nir_def *size = make_input_u32(&b, 16);
   nir_def *x = nir_iadd(&b, row, col);
   nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base, x, size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                         nir_iadd_imm(&b, x, 4), size,
                                         .align_mul = 4,
                                         .access = ACCESS_CAN_REORDER);
   store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

   bool merged = false;
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   CHECK(!merged);
   nir_validate_shader(b.shader, "merge_2d_unaligned");
   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 2);
   CHECK(c.load_global == 0);
   ralloc_free(b.shader);
}

/* Verify 8-bit and 16-bit soft-fault bounded loads merge up to 16 B with one
 * shared usub_sat(size, x) and exact per-element byte-granular bounds checks,
 * while rejecting constant-end overflow and wrapping boundaries. */
static void
test_merge_narrow_16bit_and_8bit_bounded_loads(void)
{
   const struct {
      unsigned bits;
      unsigned count;
      unsigned shift;
      unsigned expect_load_bits;
      unsigned expect_load_comps;
   } cases[] = {
      {16, 4, 3, 16, 4},
      {16, 8, 4, 32, 4},
      {8, 4, 2, 32, 1},
      {8, 16, 4, 32, 4},
   };

   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ci++) {
      const unsigned bits = cases[ci].bits;
      const unsigned elem_B = bits / 8;
      const unsigned count = cases[ci].count;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_narrow_bounded");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_ishl_imm(&b, idx, cases[ci].shift);

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < count; k++) {
         nir_def *off =
            k ? nir_uadd_sat(&b, x, nir_imm_int(&b, k * elem_B)) : x;
         nir_def *ld = nir_load_global_bounded(&b, 1, bits, base, off, size,
                                               .align_mul = 1u << cases[ci].shift,
                                               .align_offset = (k * elem_B) & ((1u << cases[ci].shift) - 1),
                                               .access = ACCESS_CAN_REORDER);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, ld));
      }
      store_at(&b, 0x200000000ull, sum);

      bool lowered = false, merged = false;
      NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(lowered && merged);
      nir_validate_shader(b.shader, "merge_narrow_bounded");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.uadd_sat == 0);
      CHECK(c.usub_sat == 1);

      unsigned load_bits = 0, load_comps = 0, uge_checks = 0;
      uint32_t seen_imms = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_global) {
                  load_bits = in->def.bit_size;
                  load_comps = in->def.num_components;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_uge) {
                  nir_scalar rhs = nir_scalar_resolved(alu->src[1].src.ssa, 0);
                  CHECK(nir_scalar_is_const(rhs));
                  uint32_t need = nir_scalar_as_uint(rhs);
                  CHECK(need >= elem_B && need <= count * elem_B &&
                        (need % elem_B) == 0);
                  seen_imms |= 1u << (need / elem_B - 1u);
                  uge_checks++;
               }
            }
         }
      }
      CHECK(load_bits == cases[ci].expect_load_bits);
      CHECK(load_comps == cases[ci].expect_load_comps);
      CHECK(uge_checks == count);
      CHECK(seen_imms == BITFIELD_MASK(count));
      ralloc_free(b.shader);
   }

   /* Constant-offset 16-bit bounded loads at 0xfffffffa, 0xfffffffc, 0xfffffffe:
    * 0xfffffffe + 2 overflows 32 bits so only the first two merge. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_narrow_const_overflow");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *l0 = nir_load_global_bounded(&b, 1, 16, base,
                                            nir_imm_int(&b, 0xfffffffau), size,
                                            .align_mul = 2,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global_bounded(&b, 1, 16, base,
                                            nir_imm_int(&b, 0xfffffffcu), size,
                                            .align_mul = 2,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l2 = nir_load_global_bounded(&b, 1, 16, base,
                                            nir_imm_int(&b, 0xfffffffeu), size,
                                            .align_mul = 2,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull,
               nir_iadd(&b, nir_iadd(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)),
                        nir_u2u32(&b, l2)));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(merged);
      nir_validate_shader(b.shader, "merge_narrow_const_overflow");
      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_bounded == 1);
      ralloc_free(b.shader);
   }

   /* Wrapping 16-bit boundary: x is only 8B aligned, so x+6 and x+8 must not merge. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_narrow_wrap_reject");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *idx = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);
      nir_def *x = nir_ishl_imm(&b, idx, 3);
      nir_def *l0 = nir_load_global_bounded(&b, 1, 16, base,
                                            nir_uadd_sat(&b, x, nir_imm_int(&b, 6)),
                                            size, .align_mul = 2,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global_bounded(&b, 1, 16, base,
                                            nir_iadd_imm(&b, x, 8),
                                            size, .align_mul = 2,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull,
               nir_iadd(&b, nir_u2u32(&b, l0), nir_u2u32(&b, l1)));

      bool lowered = false, merged = false;
      NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
      NIR_PASS(_, b.shader, nir_opt_cse);
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(lowered && !merged);
      nir_validate_shader(b.shader, "merge_narrow_wrap_reject");
      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global == 0);
      CHECK(c.load_global_bounded == 2);
      ralloc_free(b.shader);
   }
}

/* Exercise hk_nir_pre_lower_vectorize() + nir_lower_explicit_io() end-to-end:
 * - Under robustness, adjacent 16-bit and 8-bit SSBO loads keep their original
 *   element bit size (no widening to 32-bit) and mixed-width u16 + u8vec2 loads
 *   never narrow u16 into u8vec4, preserving exact 1/2-byte bounds checks.
 * - With robustness disabled, widening adjacent 16-bit SSBO loads to 32-bit
 *   remains allowed. */
static void
test_pre_lower_vectorize_preserves_robust_ssbo_granularity(void)
{
   /* 1. Robust adjacent 16-bit (8x u16 = 16 B) and 8-bit (8x u8 = 8 B) SSBO
    * derefs keep their original element bit size (no widening to 32-bit). */
   const unsigned widths[] = {16, 8};
   for (unsigned wi = 0; wi < ARRAY_SIZE(widths); wi++) {
      const unsigned bits = widths[wi];
      const unsigned elem_B = bits / 8;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "pre_vec_robust_narrow");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *base2 = nir_unpack_64_2x32(&b, base);
      nir_def *desc = nir_vec4(&b, nir_channel(&b, base2, 0),
                               nir_channel(&b, base2, 1), size,
                               nir_imm_int(&b, 0));

      const struct glsl_type *elem_type =
         bits == 16 ? glsl_uint16_t_type() : glsl_uint8_t_type();
      const struct glsl_type *arr_type = glsl_array_type(elem_type, 0, elem_B);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      root->cast.align_mul = 16;
      root->cast.align_offset = 0;

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 8; k++) {
         nir_deref_instr *d = nir_build_deref_array_imm(&b, root, k);
         nir_def *ld = nir_load_deref_with_access(&b, d, ACCESS_CAN_REORDER);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, ld));
      }
      store_at(&b, 0x200000000ull, sum);

      NIR_PASS(_, b.shader, hk_nir_pre_lower_vectorize, nir_var_mem_ssbo,
               nir_var_mem_ssbo, false, true);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_bounded_global);
      nir_validate_shader(b.shader, "pre_vec_robust_narrow");

      unsigned bounded_same = 0, bounded_other = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global_bounded) {
               if (in->def.bit_size == bits && in->def.num_components == 1)
                  bounded_same++;
               else
                  bounded_other++;
            }
         }
      }
      CHECK(bounded_same == 8);
      CHECK(bounded_other == 0);
      ralloc_free(b.shader);
   }

   /* 2. Robust mixed-width u16@0 + u8vec2@2 must not narrow u16 into u8vec4
    * (whereas robustness-disabled control merges them). */
   for (unsigned robust = 0; robust < 2; robust++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "pre_vec_mixed");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *base2 = nir_unpack_64_2x32(&b, base);
      nir_def *desc = nir_vec4(&b, nir_channel(&b, base2, 0),
                               nir_channel(&b, base2, 1), size,
                               nir_imm_int(&b, 0));

      struct glsl_struct_field fields[2] = {
         {.type = glsl_uint16_t_type(), .name = "a", .offset = 0},
         {.type = glsl_vector_type(GLSL_TYPE_UINT8, 2), .name = "b", .offset = 2},
      };
      const struct glsl_type *st_type =
         glsl_struct_type_with_explicit_alignment(fields, 2, "mixed", false, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, st_type, 0);
      root->cast.align_mul = 4;
      root->cast.align_offset = 0;

      nir_def *ld16 = nir_load_deref_with_access(
         &b, nir_build_deref_struct(&b, root, 0), ACCESS_CAN_REORDER);
      nir_def *ld8x2 = nir_load_deref_with_access(
         &b, nir_build_deref_struct(&b, root, 1), ACCESS_CAN_REORDER);
      nir_def *sum = nir_iadd(
         &b, nir_u2u32(&b, ld16),
         nir_iadd(&b, nir_u2u32(&b, nir_channel(&b, ld8x2, 0)),
                  nir_u2u32(&b, nir_channel(&b, ld8x2, 1))));
      store_at(&b, 0x200000000ull, sum);

      NIR_PASS(_, b.shader, hk_nir_pre_lower_vectorize, nir_var_mem_ssbo,
               robust ? nir_var_mem_ssbo : 0, false, robust != 0);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
               robust ? nir_address_format_64bit_bounded_global
                      : nir_address_format_64bit_global_32bit_offset);
      nir_validate_shader(b.shader, "pre_vec_mixed");

      unsigned loads = 0, bounded_16 = 0, bounded_8 = 0, bounded_other = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global_bounded) {
               if (in->def.bit_size == 16 && in->def.num_components == 1)
                  bounded_16++;
               else if (in->def.bit_size == 8 && in->def.num_components == 1)
                  bounded_8++;
               else
                  bounded_other++;
            } else if (in->intrinsic == nir_intrinsic_load_global ||
                       in->intrinsic == nir_intrinsic_load_global_offset) {
               loads++;
            }
         }
      }
      if (robust) {
         CHECK(bounded_16 == 1);
         CHECK(bounded_8 == 2);
         CHECK(bounded_other == 0);
      } else {
         CHECK(loads == 1);
      }
      ralloc_free(b.shader);
   }

   /* 3. Robustness-disabled control: widening 8x adjacent u16 loads to 32-bit
    * (u32vec4) remains allowed. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "pre_vec_nonrobust_widen");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *base2 = nir_unpack_64_2x32(&b, base);
      nir_def *desc = nir_vec4(&b, nir_channel(&b, base2, 0),
                               nir_channel(&b, base2, 1), size,
                               nir_imm_int(&b, 0));

      const struct glsl_type *arr_type =
         glsl_array_type(glsl_uint16_t_type(), 0, 2);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      root->cast.align_mul = 16;
      root->cast.align_offset = 0;

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 8; k++) {
         nir_deref_instr *d = nir_build_deref_array_imm(&b, root, k);
         nir_def *ld = nir_load_deref_with_access(&b, d, ACCESS_CAN_REORDER);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, ld));
      }
      store_at(&b, 0x200000000ull, sum);

      NIR_PASS(_, b.shader, hk_nir_pre_lower_vectorize, nir_var_mem_ssbo,
               0, false, false);
      NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_global_32bit_offset);
      nir_validate_shader(b.shader, "pre_vec_nonrobust_widen");

      unsigned load_32 = 0, load_16 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_global ||
                in->intrinsic == nir_intrinsic_load_global_offset) {
               if (in->def.bit_size == 32 && in->def.num_components == 4)
                  load_32++;
               else if (in->def.bit_size == 16)
                  load_16++;
            }
         }
      }
      CHECK(load_32 == 1);
      CHECK(load_16 == 0);
      ralloc_free(b.shader);
   }
}

/* Word/element byte offsets from amul(ushr(x, s), 2^s) fold to iand(x, ~(2^s-1)),
 * letting nir_opt_algebraic push the mask past aligned constant adds so CSE
 * shares one masked base across field reads. Non-matching shifts/multipliers
 * stay untouched. */
static void
test_cleanup_amul_ushr_mask(void)
{
   /* 1. Matching shifts s in {1, 2, 4, 16, 31} fold; mismatches stay amul. */
   const unsigned shifts[] = {1, 2, 4, 16, 31};
   for (unsigned i = 0; i < ARRAY_SIZE(shifts); i++) {
      const unsigned s = shifts[i];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cleanup_amul_ushr");
      nir_def *x = make_input_u32(&b, 0);
      nir_def *folded = nir_amul_imm(&b, nir_ushr_imm(&b, x, s), 1u << s);
      nir_def *keep_shift =
         nir_amul_imm(&b, nir_ushr_imm(&b, x, 2), 8u);
      nir_def *keep_mul =
         nir_amul_imm(&b, nir_ushr_imm(&b, x, 2), 12u);
      store_at(&b, 0x200000000ull, nir_vec3(&b, folded, keep_shift, keep_mul));

      bool progress = false;
      NIR_PASS(progress, b.shader, agx_nir_cleanup_amul);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(progress);
      nir_validate_shader(b.shader, "cleanup_amul_ushr");

      nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
      CHECK(st);
      nir_scalar l0 = nir_scalar_resolved(st->src[0].ssa, 0);
      nir_scalar l1 = nir_scalar_resolved(st->src[0].ssa, 1);
      nir_scalar l2 = nir_scalar_resolved(st->src[0].ssa, 2);
      CHECK(nir_scalar_is_alu(l0) && nir_scalar_alu_op(l0) == nir_op_iand);
      nir_scalar m = nir_scalar_chase_alu_src(l0, 1);
      if (!nir_scalar_is_const(m))
         m = nir_scalar_chase_alu_src(l0, 0);
      CHECK(nir_scalar_is_const(m));
      CHECK(nir_scalar_as_uint(m) == (~((1u << s) - 1u)));
      CHECK(nir_scalar_is_alu(l1) && nir_scalar_alu_op(l1) == nir_op_amul);
      CHECK(nir_scalar_is_alu(l2) && nir_scalar_alu_op(l2) == nir_op_amul);
      ralloc_free(b.shader);
   }

   /* 2. Adjacent aligned byte offsets amul(ushr(iadd(x, 0x5c0/0x5c4), 2), 4)
    * collapse to one shared iand(x, ~3) base after algebraic + CSE. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "cleanup_amul_shared_base");
   nir_def *x = make_input_u32(&b, 0);
   nir_def *a =
      nir_amul_imm(&b, nir_ushr_imm(&b, nir_iadd_imm(&b, x, 0x5c0), 2), 4);
   nir_def *c =
      nir_amul_imm(&b, nir_ushr_imm(&b, nir_iadd_imm(&b, x, 0x5c4), 2), 4);
   store_at(&b, 0x200000000ull, nir_vec2(&b, a, c));

   bool progress = false;
   NIR_PASS(progress, b.shader, agx_nir_cleanup_amul);
   CHECK(progress);
   NIR_PASS(_, b.shader, nir_opt_algebraic);
   NIR_PASS(_, b.shader, nir_opt_cse);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "cleanup_amul_shared_base");

   unsigned amuls = 0, ushrs = 0, iands = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_op op = nir_instr_as_alu(instr)->op;
            amuls += op == nir_op_amul;
            ushrs += op == nir_op_ushr;
            iands += op == nir_op_iand;
         }
      }
   }
   CHECK(amuls == 0);
   CHECK(ushrs == 0);
   CHECK(iands == 1);
   ralloc_free(b.shader);
}

/* Unaligned bounded loads sharing a uadd_sat base (e.g. ByteAddressBuffer.Load4
 * or stride-12 float3 arrays where hk_nir_lower_aligned_uadd_sat cannot prove
 * alignment) merge into vec4 loads sharing one usub_sat(size, X) bound,
 * including chained uadd_sat(uadd_sat(X, c1), c2) offsets. */
static void
test_merge_unaligned_uadd_sat_same_base(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "merge_unaligned_uadd_sat");
   nir_def *base = make_input_u64(&b, 0);
   nir_def *x = make_input_u32(&b, 8);
   nir_def *size = make_input_u32(&b, 12);

   nir_def *off4 = nir_uadd_sat(&b, x, nir_imm_int(&b, 4));
   nir_def *off8 = nir_uadd_sat(&b, off4, nir_imm_int(&b, 4));
   nir_def *off12 = nir_uadd_sat(&b, x, nir_imm_int(&b, 12));
   nir_def *off16 = nir_uadd_sat(&b, x, nir_imm_int(&b, 16));
   nir_def *off20 = nir_uadd_sat(&b, off16, nir_imm_int(&b, 4));
   nir_def *off24 = nir_uadd_sat(&b, x, nir_imm_int(&b, 24));
   nir_def *off28 = nir_uadd_sat(&b, off24, nir_imm_int(&b, 4));

   nir_def *offs[8] = {x, off4, off8, off12, off16, off20, off24, off28};
   nir_def *w[8];
   for (unsigned i = 0; i < 8; i++) {
      w[i] = nir_load_global_bounded(&b, 1, 32, base, offs[i], size,
                                     .align_mul = 4,
                                     .access = ACCESS_CAN_REORDER);
   }
   store_at(&b, 0x200000000ull, nir_vec4(&b, w[0], w[1], w[2], w[3]));
   store_at(&b, 0x200000010ull, nir_vec4(&b, w[4], w[5], w[6], w[7]));

   bool merged = false;
   NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
   NIR_PASS(_, b.shader, nir_opt_dce);
   CHECK(merged);
   nir_validate_shader(b.shader, "merge_unaligned_uadd_sat");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.load_global_bounded == 0);
   CHECK(c.load_global == 2);
   CHECK(c.usub_sat == 1);
   CHECK(c.uadd_sat == 1);
   CHECK(c.bounds_agx == 8);

   nir_intrinsic_instr *st0 = find_store_at(b.shader, 0x200000000ull);
   nir_intrinsic_instr *st1 = find_store_at(b.shader, 0x200000010ull);
   CHECK(st0 && st1);
   nir_scalar rem0 =
      nir_scalar_chase_alu_src(nir_scalar_resolved(st0->src[0].ssa, 0), 2);
   CHECK(nir_scalar_is_alu(rem0) && nir_scalar_alu_op(rem0) == nir_op_usub_sat);
   for (unsigned j = 0; j < 4; j++) {
      nir_scalar l0 = nir_scalar_resolved(st0->src[0].ssa, j);
      nir_scalar l1 = nir_scalar_resolved(st1->src[0].ssa, j);
      CHECK(nir_scalar_is_alu(l0) && nir_scalar_alu_op(l0) == nir_op_bounds_agx);
      CHECK(nir_scalar_is_alu(l1) && nir_scalar_alu_op(l1) == nir_op_bounds_agx);
      CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(l0, 1)) == 4u * (j + 1));
      CHECK(nir_scalar_as_uint(nir_scalar_chase_alu_src(l1, 1)) ==
            16u + 4u * (j + 1));
      CHECK(nir_scalar_equal(nir_scalar_chase_alu_src(l0, 2), rem0));
      CHECK(nir_scalar_equal(nir_scalar_chase_alu_src(l1, 2), rem0));
   }
   ralloc_free(b.shader);
}

/* Non-zero starting uadd_sat offset + reverse program order + narrow 16-bit
 * elements, plus rejection of mixed uadd_sat and wrapping iadd on unaligned
 * bases. */
static void
test_merge_unaligned_uadd_sat_edges(void)
{
   /* 1. Reverse program order with nonzero sat_k0 = 8. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_sat_reverse");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *x = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);

      nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                            nir_uadd_sat(&b, x, nir_imm_int(&b, 12)),
                                            size, .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base,
                                            nir_uadd_sat(&b, x, nir_imm_int(&b, 8)),
                                            size, .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "merge_sat_reverse");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.usub_sat == 1);
      CHECK(c.uadd_sat == 1);
      CHECK(c.bounds_agx == 2);
      ralloc_free(b.shader);
   }

   /* 2. Narrow 16-bit unaligned uadd_sat loads merge to one 64-bit load. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_sat_16bit");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *x = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);

      nir_def *h[4];
      for (unsigned i = 0; i < 4; i++) {
         nir_def *off = i ? nir_uadd_sat(&b, x, nir_imm_int(&b, i * 2)) : x;
         h[i] = nir_load_global_bounded(&b, 1, 16, base, off, size,
                                        .align_mul = 2,
                                        .access = ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull,
               nir_pack_32_2x16_split(&b, nir_iadd(&b, h[0], h[1]),
                                      nir_iadd(&b, h[2], h[3])));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "merge_sat_16bit");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.usub_sat == 1);
      CHECK(c.uadd_sat == 0);
      unsigned uge_checks = 0;
      uint32_t seen_imms = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_uge) {
               nir_scalar s1 = nir_scalar_resolved(alu->src[1].src.ssa,
                                                   alu->src[1].swizzle[0]);
               CHECK(nir_scalar_is_const(s1));
               uint32_t imm = nir_scalar_as_uint(s1);
               CHECK(imm == 2 || imm == 4 || imm == 6 || imm == 8);
               seen_imms |= 1u << imm;
               uge_checks++;
            }
         }
      }
      CHECK(uge_checks == 4);
      CHECK(seen_imms == ((1u << 2) | (1u << 4) | (1u << 6) | (1u << 8)));
      ralloc_free(b.shader);
   }

   /* 3. Mixed uadd_sat and wrapping iadd must NOT merge without alignment. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_sat_mixed_reject");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *x = make_input_u32(&b, 8);
      nir_def *size = make_input_u32(&b, 12);

      nir_def *l0 = nir_load_global_bounded(&b, 1, 32, base,
                                            nir_uadd_sat(&b, x, nir_imm_int(&b, 4)),
                                            size, .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      nir_def *l1 = nir_load_global_bounded(&b, 1, 32, base,
                                            nir_iadd_imm(&b, x, 8), size,
                                            .align_mul = 4,
                                            .access = ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec2(&b, l0, l1));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(!merged);
      nir_validate_shader(b.shader, "merge_sat_mixed_reject");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* 4. Exhaustive boundary-equivalence check for shared usub_sat(size, x_min)
    * across near-overflow X, size == UINT32_MAX, and multi-unit deltas. */
   const uint32_t anchors[] = {0, 4, 16, UINT32_MAX - 24};
   const uint32_t deltas[] = {0, 16};
   const uint32_t elem_Bs[] = {1, 2, 4};
   for (unsigned a = 0; a < ARRAY_SIZE(anchors); a++) {
      const uint32_t sat_k_anchor = anchors[a];
      for (unsigned d = 0; d < ARRAY_SIZE(deltas); d++) {
         const uint32_t delta = deltas[d];
         if (sat_k_anchor > UINT32_MAX - delta)
            continue;
         const uint32_t sat_k_u = sat_k_anchor + delta;
         for (unsigned e = 0; e < ARRAY_SIZE(elem_Bs); e++) {
            const uint32_t elem_B = elem_Bs[e];
            const uint32_t count = 4;
            if (sat_k_u > UINT32_MAX - elem_B * (count - 1))
               continue;
            const uint32_t test_xs[] = {
               0, 1, 4, 8, UINT32_MAX - sat_k_u - 8,
               UINT32_MAX - sat_k_u - 4, UINT32_MAX - sat_k_u,
               UINT32_MAX - sat_k_anchor - 4, UINT32_MAX - sat_k_anchor,
               UINT32_MAX - 4, UINT32_MAX - 1, UINT32_MAX
            };
            const uint32_t test_sizes[] = {
               0, 1, 4, 16, 32, UINT32_MAX - 16, UINT32_MAX - 4,
               UINT32_MAX - 1, UINT32_MAX
            };
            for (unsigned xi = 0; xi < ARRAY_SIZE(test_xs); xi++) {
               const uint32_t X = test_xs[xi];
               const uint64_t x0_64 = (uint64_t)X + sat_k_anchor;
               const uint32_t x_min = x0_64 > UINT32_MAX ? UINT32_MAX : (uint32_t)x0_64;
               for (unsigned si = 0; si < ARRAY_SIZE(test_sizes); si++) {
                  const uint32_t sz = test_sizes[si];
                  const uint32_t rem = sz > x_min ? sz - x_min : 0;
                  for (unsigned j = 0; j < count; j++) {
                     const uint64_t off_64 = (uint64_t)X + sat_k_u + j * elem_B;
                     const uint32_t off = off_64 > UINT32_MAX ? UINT32_MAX : (uint32_t)off_64;
                     const bool scalar_ok = ((uint64_t)off + elem_B) <= sz;
                     const bool merged_ok = (delta + (j + 1) * elem_B) <= rem;
                     CHECK(scalar_ok == merged_ok);
                  }
               }
            }
         }
      }
   }
}

/* Redundant alignment masks, ByteAddressBuffer word-index roundtrips
 * amul(iadd(ushr(x, s), k), 1<<s), and upper-bound no-wrap uadd_sat. */
static void
test_redundant_iand_word_roundtrip_and_ub_uadd_sat(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options,
                                                  "iand_roundtrip_ub");
   nir_def *x = make_input_u32(&b, 0);
   nir_def *y = make_input_u32(&b, 4);

   /* Redundant iand on 16B-aligned value strips completely. */
   nir_def *aligned = nir_ishl_imm(&b, x, 4);
   nir_def *r0 = nir_iand_imm(&b, aligned, 0xfffffffcu);

   /* Non-redundant iand stays. */
   nir_def *r1 = nir_iand_imm(&b, y, 0xfffffffcu);

   /* Word-index roundtrip amul(iadd(ushr(x, 2), 3), 4) -> iadd(iand(x, ~3), 12). */
   nir_def *r2 =
      nir_amul_imm(&b, nir_iadd_imm(&b, nir_ushr_imm(&b, x, 2), 3), 4);

   /* Upper-bound no-wrap: iand(y, 0x7ff0) + 0x14 cannot overflow uint32_t. */
   nir_def *r3 =
      nir_uadd_sat(&b, nir_iand_imm(&b, y, 0x7ff0u), nir_imm_int(&b, 0x14));

   store_at(&b, 0x200000000ull, nir_vec4(&b, r0, r1, r2, r3));

   bool progress = false;
   NIR_PASS(progress, b.shader, hk_nir_lower_aligned_uadd_sat);
   NIR_PASS(_, b.shader, nir_opt_dce);
   CHECK(progress);
   nir_validate_shader(b.shader, "iand_roundtrip_ub");

   struct shader_counts c = count_ops(b.shader);
   CHECK(c.uadd_sat == 0);
   CHECK(c.iadd_nuw == 1);

   unsigned amuls = 0, ushrs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         amuls += op == nir_op_amul;
         ushrs += op == nir_op_ushr;
      }
   }
   CHECK(amuls == 0);
   CHECK(ushrs == 0);

   nir_intrinsic_instr *st = find_store_at(b.shader, 0x200000000ull);
   CHECK(st);
   nir_scalar l0 = nir_scalar_resolved(st->src[0].ssa, 0);
   CHECK(nir_scalar_is_alu(l0) && nir_scalar_alu_op(l0) == nir_op_ishl);
   nir_scalar l1 = nir_scalar_resolved(st->src[0].ssa, 1);
   CHECK(nir_scalar_is_alu(l1) && nir_scalar_alu_op(l1) == nir_op_iand);
   ralloc_free(b.shader);
}

/* Multi-term offsets, RW (non-reorderable) SSBO merging + duplicate load
 * deduplication, store-barrier safety, and shared rem_min with isolated
 * count==1 sibling units. */
static void
test_merge_multi_term_rw_ssbo_dedup_and_sibling(void)
{
   /* 1. 2-term RW SSBO loads + duplicate load at +4 + isolated sibling at +24. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_2term_rw_dedup");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *idx0 = make_input_u32(&b, 12);
      nir_def *idx1 = make_input_u32(&b, 16);

      /* 2-term 64-byte aligned base: (idx0 << 6) + (idx1 << 6). */
      nir_def *t0 = nir_ishl_imm(&b, idx0, 6);
      nir_def *t1 = nir_ishl_imm(&b, idx1, 6);
      nir_def *off0 = nir_iadd(&b, t0, t1);
      nir_def *off4 = nir_iadd_imm(&b, off0, 4);
      nir_def *off8 = nir_iadd_imm(&b, off0, 8);
      nir_def *off12 = nir_iadd_imm(&b, off0, 12);
      nir_def *off24 = nir_iadd_imm(&b, off0, 24);

      /* Non-reorderable RW SSBO loads (access = 0), including duplicate at +4
       * and isolated word at +24 within 255B of x_min. */
      nir_def *w0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                            .align_mul = 4);
      nir_def *w1 = nir_load_global_bounded(&b, 1, 32, base, off4, size,
                                            .align_mul = 4);
      nir_def *w1_dup = nir_load_global_bounded(&b, 1, 32, base, off4, size,
                                                .align_mul = 4);
      nir_def *w2 = nir_load_global_bounded(&b, 1, 32, base, off8, size,
                                            .align_mul = 4);
      nir_def *w3 = nir_load_global_bounded(&b, 1, 32, base, off12, size,
                                            .align_mul = 4);
      nir_def *w6 = nir_load_global_bounded(&b, 1, 32, base, off24, size,
                                            .align_mul = 4);

      store_at(&b, 0x200000000ull,
               nir_vec4(&b, w0, nir_iadd(&b, w1, w1_dup), w2, nir_iadd(&b, w3, w6)));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "merge_2term_rw_dedup");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 2); /* one vec4 + one scalar sibling at +24 */
      CHECK(c.load_global_max_comps == 4);
      CHECK(c.usub_sat == 1);    /* shared across vec4 and +24 sibling */
      CHECK(c.bounds_agx == 5);  /* dup reuses w1's checked result */
      ralloc_free(b.shader);
   }

   /* 2. An intervening store prevents merging RW (non-reorderable) loads across it. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "merge_rw_store_barrier");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *idx = make_input_u32(&b, 12);
      nir_def *off0 = nir_ishl_imm(&b, idx, 4);
      nir_def *off4 = nir_iadd_imm(&b, off0, 4);

      nir_def *w0 = nir_load_global_bounded(&b, 1, 32, base, off0, size,
                                            .align_mul = 4);
      store_at(&b, 0x200000000ull, w0);
      nir_def *w1 = nir_load_global_bounded(&b, 1, 32, base, off4, size,
                                            .align_mul = 4);
      store_at(&b, 0x200000004ull, w1);

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(!merged);
      nir_validate_shader(b.shader, "merge_rw_store_barrier");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* 3. Bounded reads with uadd_sat(x, 4) and wrapping iadd(x, 4) share the
    * same normalized term and offset.constant (4), but diverge when x + 4 wraps
    * 2^32. The duplicate pass must keep them distinct while still deduplicating
    * identical uadd_sat(x, 4) reads. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "dedup_distinct_sat_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = make_input_u32(&b, 12);

      nir_def *off_sat = nir_uadd_sat(&b, x, nir_imm_int(&b, 4));
      nir_def *off_wrap = nir_iadd_imm(&b, x, 4);

      nir_def *w_sat = nir_load_global_bounded(
         &b, 1, 32, base, off_sat, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w_wrap = nir_load_global_bounded(
         &b, 1, 32, base, off_wrap, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      store_at(&b, 0x200000000ull, nir_vec2(&b, w_sat, w_wrap));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(!merged);
      nir_validate_shader(b.shader, "dedup_distinct_sat_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }

   /* 4. Identical uadd_sat(x, 4) bounded reads (matching both offset.constant
    * and unsat_const) still deduplicate, while a wrapping iadd(x, 4) stays
    * separate. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "dedup_same_sat_keep_wrap");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = make_input_u32(&b, 12);

      nir_def *off_sat1 = nir_uadd_sat(&b, x, nir_imm_int(&b, 4));
      nir_def *off_sat2 = nir_uadd_sat(&b, x, nir_imm_int(&b, 4));
      nir_def *off_wrap = nir_iadd_imm(&b, x, 4);

      nir_def *w_sat1 = nir_load_global_bounded(
         &b, 1, 32, base, off_sat1, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w_sat2 = nir_load_global_bounded(
         &b, 1, 32, base, off_sat2, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w_wrap = nir_load_global_bounded(
         &b, 1, 32, base, off_wrap, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);

      store_at(&b, 0x200000000ull,
               nir_vec2(&b, nir_iadd(&b, w_sat1, w_sat2), w_wrap));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "dedup_same_sat_keep_wrap");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 2);
      CHECK(c.load_global == 0);
      ralloc_free(b.shader);
   }
}

static void
test_amul_ub_and_non_adjacent_rem_sharing(void)
{
   /* 1. amul(iand(idx, 0xff), 24) has exact upper bound 255*24 = 6120 (which
    *    cannot wrap when adding 12 even though stride 24 is only 8-byte
    *    aligned). Lower uadd_sat and merge all 4 words into a vec4. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "amul_ub_non_pow2");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *idx = nir_iand_imm(&b, make_input_u32(&b, 12), 0xff);
      nir_def *off0 = nir_amul_imm(&b, idx, 24);

      nir_def *w[4];
      for (unsigned j = 0; j < 4; j++) {
         nir_def *off = j ? nir_uadd_sat(&b, off0, nir_imm_int(&b, j * 4)) : off0;
         w[j] = nir_load_global_bounded(
            &b, 1, 32, base, off, size,
            .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, w[0], w[1], w[2], w[3]));

      bool lowered = false;
      NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
      CHECK(lowered);
      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "amul_ub_non_pow2");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.uadd_sat == 0);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 1);
      CHECK(c.load_global_max_comps == 4);
      CHECK(c.usub_sat == 1);
      ralloc_free(b.shader);
   }

   /* 2. Negative: unbounded amul(idx, 24) can wrap 2^32 when adding 12
    *    (24 is only 8-byte aligned), so uadd_sat(..., 12) must stay uadd_sat. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "amul_unbounded_wrap");
      nir_def *off0 = nir_amul_imm(&b, make_input_u32(&b, 12), 24);
      nir_def *sat12 = nir_uadd_sat(&b, off0, nir_imm_int(&b, 12));
      store_at(&b, 0x200000000ull, sat12);

      bool lowered = false;
      NIR_PASS(lowered, b.shader, hk_nir_lower_aligned_uadd_sat);
      CHECK(!lowered);
      struct shader_counts c = count_ops(b.shader);
      CHECK(c.uadd_sat == 1);
      ralloc_free(b.shader);
   }

   /* 3. Purely scalar non-adjacent sibling fields (x+0, x+12, x+24) with no
    *    merged vector unit stay load_global_bounded so soft-fault lowering can
    *    hoist uniform usub_sat(size, 3) into the preamble instead of emitting
    *    a dynamic per-thread usub_sat in the main program. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "scalar_only_keeps_bounded");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, make_input_u32(&b, 12), 6);

      nir_def *w0 = nir_load_global_bounded(
         &b, 1, 32, base, x, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w1 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 12), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w2 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 24), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec3(&b, w0, w1, w2));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(!merged);
      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 3);
      CHECK(c.usub_sat == 0);
      ralloc_free(b.shader);
   }

   /* 4. Multi-window rem sharing past 255 bytes: two 256-byte-separated groups
    *    of merged pairs (x+0/+4/+12/+16 and x+256/+260/+268/+272) share one
    *    rem per window (2 usub_sat instead of 4). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "multi_window_rem_sharing");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, make_input_u32(&b, 12), 9); /* 512B aligned */

      const uint32_t offs[8] = { 0, 4, 12, 16, 256, 260, 268, 272 };
      nir_def *w[8];
      for (unsigned j = 0; j < 8; j++) {
         nir_def *off = offs[j] ? nir_iadd_imm(&b, x, offs[j]) : x;
         w[j] = nir_load_global_bounded(
            &b, 1, 32, base, off, size,
            .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      }
      store_at(&b, 0x200000000ull, nir_vec4(&b, w[0], w[1], w[2], w[3]));
      store_at(&b, 0x200000010ull, nir_vec4(&b, w[4], w[5], w[6], w[7]));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "multi_window_rem_sharing");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 4);
      CHECK(c.usub_sat == 2);
      CHECK(c.bounds_agx == 8);
      ralloc_free(b.shader);
   }

   /* 4. A scalar unit BEFORE the first merged vector unit (x+0 scalar,
    *    x+8/x+12 vec2) shares the same rem = usub_sat(size, x). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "pre_merged_unit_shares_rem");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = nir_ishl_imm(&b, make_input_u32(&b, 12), 6);

      nir_def *w0 = nir_load_global_bounded(
         &b, 1, 32, base, x, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w1 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 8), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w2 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 12), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec3(&b, w0, w1, w2));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      NIR_PASS(_, b.shader, nir_opt_dce);
      CHECK(merged);
      nir_validate_shader(b.shader, "pre_merged_unit_shares_rem");

      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 0);
      CHECK(c.load_global == 2);
      CHECK(c.usub_sat == 1);
      CHECK(c.bounds_agx == 3);
      ralloc_free(b.shader);
   }

   /* 5. Negative: unaligned wrapping non-adjacent siblings must NOT share rem. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     &agx_nir_options,
                                                     "non_adj_wrap_rejected");
      nir_def *base = make_input_u64(&b, 0);
      nir_def *size = make_input_u32(&b, 8);
      nir_def *x = make_input_u32(&b, 12);

      nir_def *w0 = nir_load_global_bounded(
         &b, 1, 32, base, x, size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w1 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 12), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      nir_def *w2 = nir_load_global_bounded(
         &b, 1, 32, base, nir_iadd_imm(&b, x, 24), size,
         .align_mul = 4, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
      store_at(&b, 0x200000000ull, nir_vec3(&b, w0, w1, w2));

      bool merged = false;
      NIR_PASS(merged, b.shader, hk_nir_merge_buffer_words);
      CHECK(!merged);
      struct shader_counts c = count_ops(b.shader);
      CHECK(c.load_global_bounded == 3);
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_aligned_lowers_to_iadd_nuw();
   test_unaligned_and_boundary_stay_uadd_sat();
   test_edge_cases();
   test_feeds_share_bounds();
   test_merge_rejects_wrapping_boundary();
   test_merge_aligned_record_succeeds();
   test_merge_bound_from_earlier_group();
   test_merge_rejects_const_end_overflow();
   test_merge_shared_base_iadd_nuw();
   test_merge_rejects_raw_global_wrap();
   test_record_field_lowers();
   test_merge_record_field_succeeds();
   test_merge_multi_unit_shared_rem();
   test_merge_const_offset_ssbo_immediates();
   test_merge_2d_index_record();
   test_merge_narrow_16bit_and_8bit_bounded_loads();
   test_pre_lower_vectorize_preserves_robust_ssbo_granularity();
   test_cleanup_amul_ushr_mask();
   test_merge_unaligned_uadd_sat_same_base();
   test_merge_unaligned_uadd_sat_edges();
   test_redundant_iand_word_roundtrip_and_ub_uadd_sat();
   test_merge_multi_term_rw_ssbo_dedup_and_sibling();
   test_amul_ub_and_non_adjacent_rem_sharing();
   glsl_type_singleton_decref();
   return 0;
}
