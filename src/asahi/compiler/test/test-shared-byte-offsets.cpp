/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include <vector>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_match_gemm.h"
}

static void
check_offset(unsigned bits, unsigned add, int base, uint32_t mask,
             bool store, bool expected)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shared-byte-offset");
   nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   v = nir_iand_imm(&b, v, mask);
   nir_def *sum = nir_iadd_imm(&b, v, add);
   nir_def *index = nir_u2u16(&b, nir_ushr_imm(&b, sum, util_logbase2(bits / 8)));
   nir_intrinsic_instr *intr;
   if (store) {
      intr = nir_store_shared(&b, nir_imm_intN_t(&b, 0, bits), index,
                              .base = base, .align_mul = bits / 8);
   } else {
      nir_def *value = nir_load_shared(&b, 1, bits, index, .base = base,
                                        .align_mul = bits / 8);
      intr = nir_def_as_intrinsic(value);
   }
   EXPECT_EQ(agx_nir_opt_shared_byte_offsets(b.shader), expected);
   EXPECT_EQ(nir_intrinsic_base(intr), base + (expected ? add : 0));
   EXPECT_EQ(nir_get_io_offset_src(intr)->ssa == index, !expected);
   nir_validate_shader(b.shader, "shared-byte-offset result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, Load32) { check_offset(32, 12, 0, 4095, false, true); }
TEST(SharedByteOffsets, Store32) { check_offset(32, 56, 0, 4095, true, true); }
TEST(SharedByteOffsets, Load16) { check_offset(16, 14, 0, 4095, false, true); }
TEST(SharedByteOffsets, ExistingBase) { check_offset(32, 12, 16, 4095, false, true); }
TEST(SharedByteOffsets, ByteOffsetTooLarge) { check_offset(32, 256, 0, 4095, false, false); }
TEST(SharedByteOffsets, BaseOverflow) { check_offset(32, 16, 240, 4095, false, false); }
TEST(SharedByteOffsets, Misaligned) { check_offset(32, 3, 0, 4095, false, false); }
TEST(SharedByteOffsets, AdditionWrap) { check_offset(32, 12, 0, UINT32_MAX, false, false); }
TEST(SharedByteOffsets, NarrowingWrap) { check_offset(32, 12, 0, 262143, false, false); }
TEST(SharedByteOffsets, ExactBoundary) { check_offset(32, 12, 0, 262131, false, true); }

static nir_builder
workgroup_shader(const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "%s", name);
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   return b;
}

static unsigned
count_alu(nir_shader *shader, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            n += instr->type == nir_instr_type_alu &&
                 nir_instr_as_alu(instr)->op == op;
         }
      }
   }
   return n;
}

/* A byte offset that scales thread indices by multiples of the element size,
 * including through address multiplies, becomes an element index without a
 * shift per access. */
TEST(SharedByteOffsets, ExactElementIndex)
{
   nir_builder b = workgroup_shader("shared-exact-index");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_ishl_imm(&b, nir_channel(&b, id, 0), 1);
   nir_def *y = nir_ishl_imm(&b, nir_channel(&b, id, 1), 1);
   nir_def *offset = nir_iadd(&b, nir_amul(&b, x, nir_imm_int(&b, 72)),
                              nir_amul(&b, y, nir_imm_int(&b, 4)));
   nir_store_shared(&b, nir_imm_int(&b, 0), offset, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_shared_bitsize(b.shader, true));
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 0u);
   nir_validate_shader(b.shader, "shared-exact-index result");
   ralloc_free(b.shader);
}

/* An odd scale still needs the shift. */
TEST(SharedByteOffsets, InexactElementIndex)
{
   nir_builder b = workgroup_shader("shared-inexact-index");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *offset = nir_amul(&b, nir_channel(&b, id, 0), nir_imm_int(&b, 6));
   nir_store_shared(&b, nir_imm_int(&b, 0), offset, .align_mul = 4);
   EXPECT_TRUE(agx_nir_lower_shared_bitsize(b.shader, true));
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);
   ralloc_free(b.shader);
}

static void
check_element_addend(bool bounded, unsigned addend, unsigned expected_base)
{
   nir_builder b = workgroup_shader("shared-element-addend");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, id, 0);
   if (!bounded)
      x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *row = nir_imul_imm(&b, x, 36);
   nir_def *col = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                  nir_channel(&b, id, 1), nir_imm_int(&b, 1));
   nir_def *index =
      nir_u2u16(&b, nir_iadd(&b, nir_iadd_imm(&b, row, addend), col));
   nir_def *value = nir_load_shared(&b, 1, 32, index, .align_mul = 4);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(value);
   EXPECT_EQ(agx_nir_opt_shared_byte_offsets(b.shader), expected_base != 0);
   EXPECT_EQ(nir_intrinsic_base(intr), expected_base);
   if (expected_base) {
      /* The constant left the index: u2u16(row + col). */
      nir_scalar narrow = nir_scalar_resolved(intr->src[0].ssa, 0);
      ASSERT_TRUE(nir_scalar_is_alu(narrow));
      ASSERT_EQ(nir_scalar_alu_op(narrow), nir_op_u2u16);
      nir_scalar sum = nir_scalar_chase_alu_src(narrow, 0);
      ASSERT_TRUE(nir_scalar_is_alu(sum));
      ASSERT_EQ(nir_scalar_alu_op(sum), nir_op_iadd);
      for (unsigned s = 0; s < 2; ++s)
         EXPECT_FALSE(nir_scalar_is_const(nir_scalar_chase_alu_src(sum, s)));
   }
   nir_validate_shader(b.shader, "shared-element-addend result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, NestedElementAddend) { check_element_addend(true, 18, 72); }
TEST(SharedByteOffsets, NestedElementAddendTooLarge) { check_element_addend(true, 64, 0); }
TEST(SharedByteOffsets, NestedElementAddendUnbounded) { check_element_addend(false, 18, 0); }

enum class PairBoundary {
   None,
   WorkgroupScope,
   ImmediateBase,
   AliasingWrite,
   Volatile,
   Rendezvous,
   ShortAllocation,
   NarrowWrap,
};

static void
shared_pair_case(PairBoundary boundary)
{
   nir_builder b = workgroup_shader("shared-vec2");
   b.shader->info.shared_element_index_agx = true;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.shared_size = boundary == PairBoundary::ShortAllocation ? 32 : 128;
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_ishl_imm(&b, nir_channel(&b, id, 0), 1);
   nir_def *low = nir_u2u16(&b, x);
   const int high_base = boundary == PairBoundary::ImmediateBase ? 8 : 4;
   nir_def *high = boundary == PairBoundary::ImmediateBase ? low :
      nir_u2u16(&b, nir_iadd_imm(&b, x,
         boundary == PairBoundary::NarrowWrap ? 65537 : 1));
   auto fence = [&]() {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = boundary == PairBoundary::WorkgroupScope ?
                           SCOPE_WORKGROUP : SCOPE_DEVICE,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
   };

   fence();
   nir_def *a = nir_load_shared(&b, 1, 32, low, .base = 4, .align_mul = 4);
   if (boundary == PairBoundary::AliasingWrite)
      nir_store_shared(&b, nir_imm_int(&b, 41), high, .base = 4, .align_mul = 4);
   if (boundary == PairBoundary::Rendezvous)
      fence();
   nir_def *c = nir_load_shared(&b, 1, 32, high, .base = high_base, .align_mul = 4);
   if (boundary == PairBoundary::Volatile)
      nir_intrinsic_set_access(nir_def_as_intrinsic(c), ACCESS_VOLATILE);
   fence();
   nir_def *sum = nir_iadd(&b, a, c);
   nir_store_shared(&b, sum, low, .align_mul = 4);

   const bool expect = boundary == PairBoundary::None ||
                       boundary == PairBoundary::WorkgroupScope ||
                       boundary == PairBoundary::ImmediateBase;
   nir_divergence_analysis(b.shader);
   ASSERT_EQ(agx_nir_opt_shared_vec2(b.shader), expect);
   nir_validate_shader(b.shader, "shared-vec2 result");

   unsigned scalar = 0, vector = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shared)
               continue;
            scalar += intr->def.num_components == 1;
            vector += intr->def.num_components == 2;
            if (intr->def.num_components == 2) {
               EXPECT_EQ(intr->src[0].ssa, low);
               EXPECT_EQ(nir_intrinsic_base(intr), 4u);
            }
         }
      }
   }

   EXPECT_EQ(scalar, expect ? 0u : 2u);
   EXPECT_EQ(vector, expect ? 1u : 0u);
   if (expect) {
      nir_scalar a = nir_scalar_chase_alu_src(nir_get_scalar(sum, 0), 0);
      nir_scalar c = nir_scalar_chase_alu_src(nir_get_scalar(sum, 0), 1);
      EXPECT_EQ(a.def, c.def);
      EXPECT_EQ(a.comp, 0u);
      EXPECT_EQ(c.comp, 1u);
   }
   ralloc_free(b.shader);
}

TEST(SharedVec2, OddWordAddress) { shared_pair_case(PairBoundary::None); }
TEST(SharedVec2, WorkgroupBarrier) { shared_pair_case(PairBoundary::WorkgroupScope); }
TEST(SharedVec2, AliasingWrite) { shared_pair_case(PairBoundary::AliasingWrite); }
TEST(SharedVec2, Rendezvous) { shared_pair_case(PairBoundary::Rendezvous); }
TEST(SharedVec2, AllocationBound) { shared_pair_case(PairBoundary::ShortAllocation); }
TEST(SharedVec2, NarrowWrap) { shared_pair_case(PairBoundary::NarrowWrap); }
TEST(SharedVec2, MixedAddressUnits) { shared_pair_case(PairBoundary::ImmediateBase); }
TEST(SharedVec2, VolatileRead) { shared_pair_case(PairBoundary::Volatile); }

TEST(SharedVec2, GuardedReadOnlyIfDisjointOr)
{
   for (bool with_store : {false, true}) {
      nir_builder b = workgroup_shader("shared-vec2-guarded-if");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.shared_element_index_agx = true;
      b.shader->info.shared_size = 4100;

      auto fence = [&]() {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_shared);
      };

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *y = nir_ishl_imm(&b, nir_iand_imm(&b, lid, 7), 1);
      nir_def *x = nir_ishl_imm(&b, nir_ushr_imm(&b, lid, 3), 5);
      fence();
      nir_def *unused_undef = nir_undef(&b, 1, 32);
      (void)unused_undef;

      nir_push_if(&b, nir_ult_imm(&b, lid, 64));
      nir_def *base0 = nir_iadd(&b, y, x);
      nir_def *base1 = nir_iadd(&b, nir_ior_imm(&b, y, 1), x);
      nir_def *a = nir_load_shared(&b, 1, 32,
                                   nir_u2u16(&b, nir_iadd_imm(&b, base0, 0x101)),
                                   .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&b, 1, 32,
                                   nir_u2u16(&b, nir_iadd_imm(&b, base1, 0x101)),
                                   .base = 0, .align_mul = 4);
      nir_def *sum = nir_iadd(&b, a, c);
      if (with_store) {
         nir_store_shared(&b, sum, nir_u2u16(&b, base0), .base = 4,
                          .align_mul = 4);
      } else {
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_store_global(&b, sum, out, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
      fence();

      nir_divergence_analysis(b.shader);
      ASSERT_EQ(agx_nir_opt_shared_vec2(b.shader), !with_store);
      nir_validate_shader(b.shader, "shared-vec2-guarded-if");
      ralloc_free(b.shader);
   }
}

TEST(SharedVec2, Native16BitAddAndConstantOrBound)
{
   /* 1. Native 16-bit constant adds: iadd16(u2u16(lid), 1) and +2 in 40B. */
   {
      nir_builder b = workgroup_shader("shared-vec2-iadd16");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.shared_element_index_agx = true;
      b.shader->info.shared_size = 40;

      auto fence = [&]() {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_shared);
      };

      nir_def *x = nir_u2u16(&b, nir_load_local_invocation_index(&b));
      fence();
      nir_def *a = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, x, 1),
                                   .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, x, 2),
                                   .base = 0, .align_mul = 4);
      nir_def *sum = nir_iadd(&b, a, c);
      fence();
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_global(&b, sum, out, .align_mul = 4);

      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_shared_vec2(b.shader));
      nir_validate_shader(b.shader, "shared-vec2-iadd16");
      ralloc_free(b.shader);
   }

   /* 2. Constant OR bound precision: (lid & 7) | 0x100 has upper bound 263,
    * so bases 0 and 4 fit in 1060B (263*4 + 4 + 4 = 1060). */
   {
      nir_builder b = workgroup_shader("shared-vec2-const-or-bound");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.shared_element_index_agx = true;
      b.shader->info.shared_size = 1060;

      auto fence = [&]() {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_shared);
      };

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *idx =
         nir_u2u16(&b, nir_ior_imm(&b, nir_iand_imm(&b, lid, 7), 0x100));
      fence();
      nir_def *a = nir_load_shared(&b, 1, 32, idx, .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&b, 1, 32, idx, .base = 4, .align_mul = 4);
      nir_def *sum = nir_iadd(&b, a, c);
      fence();
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_global(&b, sum, out, .align_mul = 4);

      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_shared_vec2(b.shader));
      nir_validate_shader(b.shader, "shared-vec2-const-or-bound");
      ralloc_free(b.shader);
   }

   /* 3. Fused imadshl_agx(1, 1, y, 1) + x pairs with imadshl_agx(x, 1, y, 1). */
   {
      nir_builder b = workgroup_shader("shared-vec2-imadshl-fused");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.shared_element_index_agx = true;
      b.shader->info.shared_size = 4100;

      auto fence = [&]() {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                           .memory_scope = SCOPE_WORKGROUP,
                           .memory_semantics = NIR_MEMORY_ACQ_REL,
                           .memory_modes = nir_var_mem_shared);
      };

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *y = nir_iand_imm(&b, lid, 7);
      nir_def *x = nir_ishl_imm(&b, nir_ushr_imm(&b, lid, 3), 5);
      fence();

      nir_push_if(&b, nir_ult_imm(&b, lid, 64));
      nir_def *base0 = nir_imadshl_agx(&b, x, nir_imm_int(&b, 1), y,
                                       nir_imm_int(&b, 1));
      nir_def *base1 =
         nir_iadd(&b,
                  nir_imadshl_agx(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 1), y,
                                  nir_imm_int(&b, 1)),
                  x);
      nir_def *a = nir_load_shared(&b, 1, 32,
                                   nir_u2u16(&b, nir_iadd_imm(&b, base0, 0x101)),
                                   .base = 0, .align_mul = 4);
      nir_def *c = nir_load_shared(&b, 1, 32,
                                   nir_u2u16(&b, nir_iadd_imm(&b, base1, 0x101)),
                                   .base = 0, .align_mul = 4);
      nir_def *out = nir_load_preamble(&b, 1, 64, .base = 0);
      nir_store_global(&b, nir_iadd(&b, a, c), out, .align_mul = 4);
      nir_pop_if(&b, NULL);
      fence();

      nir_divergence_analysis(b.shader);
      ASSERT_TRUE(agx_nir_opt_shared_vec2(b.shader));
      nir_validate_shader(b.shader, "shared-vec2-imadshl-fused");
      ralloc_free(b.shader);
   }
}

enum class GemmMutation {
   None,
   NoContraction,
   OverlappingTiles,
   UninitializedTileSlot,
   UninitializedAccumulator,
   DivergentBreak,
   SharedAccessAfterLoop,
};

static nir_phi_instr *
create_scalar_phi(nir_shader *shader)
{
   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   return phi;
}

static nir_builder
build_gemm_shader(GemmMutation mutation)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "gemm-match");
   b.shader->info.io_lowered = true;
   b.shader->info.shared_element_index_agx = true;
   b.shader->info.workgroup_size[0] = AGX_GEMM_WIDTH;
   b.shader->info.workgroup_size[1] = AGX_GEMM_SUBGROUPS;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = AGX_GEMM_WIDTH;
   b.shader->info.max_subgroup_size = AGX_GEMM_WIDTH;
   b.shader->info.shared_size = 8 * AGX_GEMM_TILE_WORDS;

   const int a_bytes = 0;
   const int b_bytes = mutation == GemmMutation::OverlappingTiles ?
      2 * AGX_GEMM_TILE_WORDS : 4 * AGX_GEMM_TILE_WORDS;

   nir_def *n_tiles = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *cond = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *local = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, local, 0);
   nir_def *y8 = nir_ishl_imm(&b, nir_channel(&b, local, 1), 3);
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *k_zero = nir_imm_int(&b, 0);

   auto fence = [&]() {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
   };

   nir_if *guard = nir_push_if(&b, nir_ine_imm(&b, n_tiles, 0));
   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, k_zero);

   nir_phi_instr *initial[AGX_GEMM_ROWS_PER_LANE];
   nir_def *acc[AGX_GEMM_ROWS_PER_LANE];
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      initial[row] = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(initial[row], preheader, zero);
      acc[row] = &initial[row]->def;
   }

   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      nir_def *row_idx = nir_iadd_imm(&b, y8, row);
      nir_def *word = nir_u2u16(&b, nir_iadd(&b, nir_ishl_imm(&b, row_idx, 5), x));
      nir_store_shared(&b, one, word, .base = a_bytes, .align_mul = 4);
      if (mutation == GemmMutation::UninitializedTileSlot &&
          row == AGX_GEMM_ROWS_PER_LANE - 1) {
         nir_push_if(&b, nir_ine_imm(&b, cond, 0));
         nir_store_shared(&b, one, word, .base = b_bytes, .align_mul = 4);
         nir_pop_if(&b, NULL);
      } else {
         nir_store_shared(&b, one, word, .base = b_bytes, .align_mul = 4);
      }
   }

   fence();

   for (unsigned k = 0; k < AGX_GEMM_WIDTH; ++k) {
      nir_def *b_idx = nir_u2u16(&b, nir_iadd_imm(&b, x, k * AGX_GEMM_WIDTH));
      nir_def *b_val = nir_load_shared(&b, 1, 32, b_idx, .base = b_bytes, .align_mul = 4);
      for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
         nir_def *row_idx = nir_iadd_imm(&b, y8, row);
         nir_def *a_idx =
            nir_u2u16(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, row_idx, 5), k));
         nir_def *a_val =
            nir_load_shared(&b, 1, 32, a_idx, .base = a_bytes, .align_mul = 4);
         acc[row] = nir_ffma(&b, a_val, b_val, acc[row]);
         if (mutation == GemmMutation::NoContraction && k == 15 && row == 3) {
            nir_def_as_alu(acc[row])->fp_math_ctrl =
               (nir_fp_math_control)(nir_fp_no_contract | nir_fp_no_transform);
         }
      }
   }

   fence();

   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);
   nir_def *done = mutation == GemmMutation::DivergentBreak ?
      nir_ine_imm(&b, x, 0) : nir_uge(&b, k_next, n_tiles);
   nir_push_if(&b, done);
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      nir_phi_instr_add_src(initial[row], latch, acc[row]);
      nir_instr_insert(nir_before_block(header), &initial[row]->instr);
   }

   nir_pop_loop(&b, loop);

   nir_push_else(&b, guard);
   nir_def *skip_val = mutation == GemmMutation::UninitializedAccumulator ?
      nir_undef(&b, 1, 32) : zero;
   nir_pop_if(&b, guard);

   nir_block *after_loop = nir_if_last_then_block(guard);
   nir_block *else_block = nir_if_last_else_block(guard);

   nir_phi_instr *exit_phi[AGX_GEMM_ROWS_PER_LANE];
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      exit_phi[row] = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(exit_phi[row], after_loop, acc[row]);
      nir_phi_instr_add_src(exit_phi[row], else_block, row == 0 ? skip_val : zero);
      nir_builder_instr_insert(&b, &exit_phi[row]->instr);
   }

   nir_def *total = &exit_phi[0]->def;
   for (unsigned row = 1; row < AGX_GEMM_ROWS_PER_LANE; ++row)
      total = nir_fadd(&b, total, &exit_phi[row]->def);

   if (mutation == GemmMutation::SharedAccessAfterLoop) {
      nir_def *tail =
         nir_load_shared(&b, 1, 32, nir_imm_intN_t(&b, 0, 16), .base = 0, .align_mul = 4);
      total = nir_fadd(&b, total, tail);
   }

   nir_store_global(&b, total, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_validate_shader(b.shader, "gemm-match setup");
   return b;
}

static void
check_gemm_refusal(GemmMutation mutation)
{
   nir_builder b = build_gemm_shader(mutation);
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_block_index | nir_metadata_divergence |
                              nir_metadata_dominance);
   char *before = nir_shader_as_str(b.shader, b.shader);

   struct agx_gemm_match match = {};
   EXPECT_FALSE(agx_nir_match_gemm(b.shader, &match));
   nir_validate_shader(b.shader, "gemm-match refusal");

   char *after = nir_shader_as_str(b.shader, b.shader);
   EXPECT_STREQ(before, after);
   ralloc_free(b.shader);
}

TEST(GemmMatch, AcceptAndLower)
{
   nir_builder b = build_gemm_shader(GemmMutation::None);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_EQ(match.a_bytes, 0u);
   EXPECT_EQ(match.b_bytes, 4u * AGX_GEMM_TILE_WORDS);

   ASSERT_TRUE(agx_nir_lower_gemm(b.shader, &match));
   nir_validate_shader(b.shader, "gemm-match lowered");

   unsigned cmat_ops = 0;
   unsigned shared_barriers = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (agx_nir_is_shared_phase_barrier(instr))
               ++shared_barriers;
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_cmat_muladd_agx)
               ++cmat_ops;
         }
      }
   }

   EXPECT_EQ(cmat_ops, 16u);
   EXPECT_EQ(count_alu(b.shader, nir_op_ffma), 0u);
   EXPECT_EQ(shared_barriers, 3u);
   ralloc_free(b.shader);
}

TEST(GemmMatch, NoContraction) { check_gemm_refusal(GemmMutation::NoContraction); }
TEST(GemmMatch, OverlappingTiles) { check_gemm_refusal(GemmMutation::OverlappingTiles); }
TEST(GemmMatch, UninitializedTileSlot) { check_gemm_refusal(GemmMutation::UninitializedTileSlot); }
TEST(GemmMatch, UninitializedAccumulator) { check_gemm_refusal(GemmMutation::UninitializedAccumulator); }
TEST(GemmMatch, DivergentBreak) { check_gemm_refusal(GemmMutation::DivergentBreak); }
TEST(GemmMatch, SharedAccessAfterLoop) { check_gemm_refusal(GemmMutation::SharedAccessAfterLoop); }

enum class DirectGemmCase {
   UnguardedBC,
   GuardedClampC,
   DirectBExtraReader,
   DirectBWriteableLoad,
   DirectBInLoopExternalWrite,
   DirectCPreLoopWrite,
   DirectCPostLoopRead,
   DirectCNonAdjacentGuardedIfs,
};

static nir_builder
build_direct_gemm_shader(DirectGemmCase tc, bool sign_extend = false)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "gemm-direct");
   b.shader->info.io_lowered = true;
   b.shader->info.shared_element_index_agx = true;
   b.shader->info.workgroup_size[0] = AGX_GEMM_WIDTH;
   b.shader->info.workgroup_size[1] = AGX_GEMM_SUBGROUPS;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.min_subgroup_size = AGX_GEMM_WIDTH;
   b.shader->info.max_subgroup_size = AGX_GEMM_WIDTH;
   b.shader->info.shared_size = 8 * AGX_GEMM_TILE_WORDS;

   const int a_bytes = 0;
   const int b_bytes = 4 * AGX_GEMM_TILE_WORDS;

   nir_def *n_tiles = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *b_stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *c_stride = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   nir_def *m_limit = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 12), .range = 4);
   nir_def *n_limit = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 16), .range = 4);
   nir_def *b_base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 24), .range = 8);
   nir_def *c_base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 32), .range = 8);
   nir_def *aux_base = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 40), .range = 8);

   nir_def *local = nir_load_local_invocation_id(&b);
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *x = nir_channel(&b, local, 0);
   nir_def *y8 = nir_ishl_imm(&b, nir_channel(&b, local, 1), 3);
   nir_def *col_orig = nir_ishl_imm(&b, nir_channel(&b, wg, 0), 5);
   nir_def *col = nir_iadd(&b, col_orig, x);
   nir_def *row_orig = nir_ishl_imm(&b, nir_channel(&b, wg, 1), 5);
   nir_def *c_row_base = nir_iadd(&b, row_orig, y8);

   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *one = nir_imm_float(&b, 1.0f);
   nir_def *k_zero = nir_imm_int(&b, 0);

   auto fence = [&]() {
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
   };

   if (tc == DirectGemmCase::DirectCPreLoopWrite) {
      nir_store_agx(&b, zero, aux_base, col,
                    .access = (gl_access_qualifier)0, .base = 0,
                    .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
   }

   nir_if *guard = nir_push_if(&b, nir_ine_imm(&b, n_tiles, 0));
   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_block *header = nir_loop_first_block(loop);

   nir_phi_instr *k_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(k_phi, preheader, k_zero);

   nir_phi_instr *initial[AGX_GEMM_ROWS_PER_LANE];
   nir_def *acc[AGX_GEMM_ROWS_PER_LANE];
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      initial[row] = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(initial[row], preheader, zero);
      acc[row] = &initial[row]->def;
   }

   nir_def *k_base = nir_ishl_imm(&b, &k_phi->def, 5);
   const gl_access_qualifier b_access =
      tc == DirectGemmCase::DirectBWriteableLoad ?
         (gl_access_qualifier)0 : ACCESS_NON_WRITEABLE;

   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      nir_def *row_idx = nir_iadd_imm(&b, y8, row);
      nir_def *word = nir_u2u16(&b, nir_iadd(&b, nir_ishl_imm(&b, row_idx, 5), x));
      nir_store_shared(&b, one, word, .base = a_bytes, .align_mul = 4);

      nir_def *b_row = nir_iadd(&b, k_base, row_idx);
      nir_def *b_idx = nir_iadd(&b, nir_imul(&b, b_row, b_stride), col);
      nir_def *b_ld = nir_load_agx(&b, 1, 32, b_base, b_idx,
                                   .access = b_access, .base = 0,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .sign_extend = sign_extend);
      nir_store_shared(&b, b_ld, word, .base = b_bytes, .align_mul = 4);
   }

   fence();

   nir_def *extra_b = NULL;
   for (unsigned k = 0; k < AGX_GEMM_WIDTH; ++k) {
      nir_def *b_idx = nir_u2u16(&b, nir_iadd_imm(&b, x, k * AGX_GEMM_WIDTH));
      nir_def *b_val = nir_load_shared(&b, 1, 32, b_idx, .base = b_bytes, .align_mul = 4);
      if (tc == DirectGemmCase::DirectBExtraReader && k == 0)
         extra_b = nir_fadd(&b, b_val, one);
      for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
         nir_def *row_idx = nir_iadd_imm(&b, y8, row);
         nir_def *a_idx =
            nir_u2u16(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, row_idx, 5), k));
         nir_def *a_val =
            nir_load_shared(&b, 1, 32, a_idx, .base = a_bytes, .align_mul = 4);
         acc[row] = nir_ffma(&b, a_val, b_val, acc[row]);
      }
   }

   fence();

   if (tc == DirectGemmCase::DirectBExtraReader) {
      nir_store_scratch(&b, extra_b, nir_imm_int(&b, 0), .align_mul = 4);
   }

   if (tc == DirectGemmCase::DirectBInLoopExternalWrite) {
      nir_push_if(&b, nir_ine_imm(&b, m_limit, 0));
      nir_store_agx(&b, one, aux_base, col,
                    .access = (gl_access_qualifier)0, .base = 0,
                    .format = PIPE_FORMAT_R32_UINT, .sign_extend = false);
      nir_pop_if(&b, NULL);
   }

   nir_def *k_next = nir_iadd_imm(&b, &k_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, k_next, n_tiles));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_block *latch = nir_loop_last_block(loop);
   nir_phi_instr_add_src(k_phi, latch, k_next);
   nir_instr_insert(nir_before_block(header), &k_phi->instr);
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      nir_phi_instr_add_src(initial[row], latch, acc[row]);
      nir_instr_insert(nir_before_block(header), &initial[row]->instr);
   }

   nir_pop_loop(&b, loop);
   nir_push_else(&b, guard);
   nir_pop_if(&b, guard);

   nir_block *after_loop = nir_if_last_then_block(guard);
   nir_block *else_block = nir_if_last_else_block(guard);

   nir_phi_instr *exit_phi[AGX_GEMM_ROWS_PER_LANE];
   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      exit_phi[row] = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(exit_phi[row], after_loop, acc[row]);
      nir_phi_instr_add_src(exit_phi[row], else_block, zero);
      nir_builder_instr_insert(&b, &exit_phi[row]->instr);
   }

   const bool guarded =
      tc == DirectGemmCase::GuardedClampC ||
      tc == DirectGemmCase::DirectCNonAdjacentGuardedIfs;

   for (unsigned row = 0; row < AGX_GEMM_ROWS_PER_LANE; ++row) {
      nir_def *c_row = nir_iadd_imm(&b, c_row_base, row);
      nir_def *c_idx = nir_iadd(&b, nir_imul(&b, c_row, c_stride), col);
      nir_def *val = &exit_phi[row]->def;
      if (tc == DirectGemmCase::GuardedClampC) {
         val = nir_fmin_agx(&b, nir_fmax_agx(&b, val, nir_imm_float(&b, 0.0f)),
                            nir_imm_float(&b, 6.0f));
      }
      if (guarded) {
         nir_def *in_bounds = nir_iand(&b, nir_ilt(&b, c_row, m_limit),
                                       nir_ilt(&b, col, n_limit));
         nir_push_if(&b, in_bounds);
         nir_store_agx(&b, val, c_base, c_idx,
                       .access = (gl_access_qualifier)0, .base = 0,
                       .format = PIPE_FORMAT_R32_UINT, .sign_extend = sign_extend);
         nir_pop_if(&b, NULL);
         if (tc == DirectGemmCase::DirectCNonAdjacentGuardedIfs && row == 0) {
            nir_push_if(&b, nir_ine_imm(&b, m_limit, 0));
            nir_store_scratch(&b, one, nir_imm_int(&b, 0), .align_mul = 4);
            nir_pop_if(&b, NULL);
         }
      } else {
         nir_store_agx(&b, val, c_base, c_idx,
                       .access = (gl_access_qualifier)0, .base = 0,
                       .format = PIPE_FORMAT_R32_UINT, .sign_extend = sign_extend);
      }
   }

   if (tc == DirectGemmCase::DirectCPostLoopRead) {
      nir_def *rd = nir_load_agx(&b, 1, 32, c_base, col,
                                 .access = ACCESS_NON_WRITEABLE, .base = 0,
                                 .format = PIPE_FORMAT_R32_UINT,
                                 .sign_extend = false);
      nir_store_scratch(&b, rd, nir_imm_int(&b, 0), .align_mul = 4);
   }

   nir_validate_shader(b.shader, "gemm-direct input");
   nir_divergence_analysis(b.shader);
   return b;
}

TEST(GemmMatch, DirectBAndCUnguarded)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::UnguardedBC);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_TRUE(match.b_direct);
   EXPECT_TRUE(match.c_direct);
   ASSERT_TRUE(agx_nir_lower_gemm(b.shader, &match));
   nir_validate_shader(b.shader, "gemm-direct unguarded lowered");
   EXPECT_EQ(b.shader->info.shared_size, 4u * AGX_GEMM_TILE_WORDS);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectBAndCKeepSignedOffsets)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::UnguardedBC, true);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   ASSERT_TRUE(match.b_direct);
   ASSERT_TRUE(match.c_direct);
   ASSERT_TRUE(agx_nir_lower_gemm(b.shader, &match));
   nir_validate_shader(b.shader, "gemm-direct signed offsets");

   unsigned direct_loads = 0, direct_stores = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_agx)
            direct_loads++;
         else if (intr->intrinsic == nir_intrinsic_store_agx)
            direct_stores++;
         else
            continue;
         EXPECT_TRUE(nir_intrinsic_sign_extend(intr));
      }
   }
   EXPECT_GT(direct_loads, 0u);
   EXPECT_GT(direct_stores, 0u);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectCGuardedClamp)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::GuardedClampC);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_TRUE(match.b_direct);
   EXPECT_TRUE(match.c_direct);
   ASSERT_EQ(match.c_group_count, 1u);
   EXPECT_TRUE(match.c_groups[0].guarded);
   EXPECT_TRUE(match.c_groups[0].has_clamp);
   EXPECT_TRUE(match.c_groups[0].clamp_agx);
   ASSERT_TRUE(agx_nir_lower_gemm(b.shader, &match));
   nir_validate_shader(b.shader, "gemm-direct guarded clamp lowered");
   EXPECT_EQ(b.shader->info.shared_size, 4u * AGX_GEMM_TILE_WORDS);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectBRejectsExtraReader)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectBExtraReader);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_FALSE(match.b_direct);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectBRejectsWriteableLoad)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectBWriteableLoad);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_FALSE(match.b_direct);
   EXPECT_TRUE(match.c_direct);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectBRejectsInLoopExternalWrite)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectBInLoopExternalWrite);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_FALSE(match.b_direct);
   EXPECT_FALSE(match.c_direct);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectCRejectsPreLoopWrite)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectCPreLoopWrite);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_TRUE(match.b_direct);
   EXPECT_FALSE(match.c_direct);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectCRejectsPostLoopRead)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectCPostLoopRead);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_FALSE(match.c_direct);
   ralloc_free(b.shader);
}

TEST(GemmMatch, DirectCRejectsNonAdjacentGuardedIfs)
{
   nir_builder b = build_direct_gemm_shader(DirectGemmCase::DirectCNonAdjacentGuardedIfs);
   struct agx_gemm_match match = {};
   ASSERT_TRUE(agx_nir_match_gemm(b.shader, &match));
   EXPECT_TRUE(match.b_direct);
   EXPECT_FALSE(match.c_direct);
   ralloc_free(b.shader);
}

/* Lowering bit size first (as agx_preprocess_nir() and deferred AGX3 compute
 * lowering do) and then running agx_nir_lower_shared_element_index() must
 * chase through u2u16 in 32 bits so constant byte addends still fold into
 * .base without leaving a 16-bit ushr. */
TEST(SharedByteOffsets, NarrowedByteOffsetElementIndexFolds)
{
   nir_builder b = workgroup_shader("shared-narrowed-element-index");
   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_intrinsic_instr *store = nir_store_shared(
      &b, nir_imm_int(&b, 7), nir_iadd_imm(&b, nir_imul_imm(&b, tid, 8), 16),
      .align_mul = 8);

   nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   v = nir_iand_imm(&b, v, 4095);
   nir_def *loaded = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, v, 12),
                                     .align_mul = 4);
   nir_intrinsic_instr *load = nir_def_as_intrinsic(loaded);
   nir_store_global(&b, loaded, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_lower_shared_bitsize(b.shader, false));
   EXPECT_TRUE(agx_nir_lower_shared_element_index(b.shader));
   EXPECT_TRUE(b.shader->info.shared_element_index_agx);
   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_dce(b.shader);

   EXPECT_EQ(nir_intrinsic_base(store), 16);
   EXPECT_EQ(nir_intrinsic_base(load), 12);
   EXPECT_EQ(count_alu(b.shader, nir_op_ushr), 1u);

   nir_scalar narrow = nir_scalar_resolved(load->src[0].ssa, 0);
   ASSERT_TRUE(nir_scalar_is_alu(narrow));
   ASSERT_EQ(nir_scalar_alu_op(narrow), nir_op_u2u16);
   nir_scalar sh = nir_scalar_chase_alu_src(narrow, 0);
   ASSERT_TRUE(nir_scalar_is_alu(sh));
   EXPECT_EQ(sh.def->bit_size, 32u);
   EXPECT_EQ(nir_scalar_alu_op(sh), nir_op_ushr);

   nir_validate_shader(b.shader, "shared-narrowed-element-index result");
   ralloc_free(b.shader);
}

/* A strided cluster spanning multiple 256-byte windows splits each element
 * offset into a shared chunk base (V + 64*k) plus immediate byte offset
 * (0/64/128/192), letting CSE collapse 8 taps into 2 adds instead of 15. */
TEST(SharedByteOffsets, MultiChunkClusterSharesChunkBases)
{
   nir_builder b = workgroup_shader("shared-multichunk-cluster");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 16;
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, id, 0);
   nir_def *ly = nir_channel(&b, id, 1);
   nir_def *row = nir_ishl_imm(&b, ly, 4);

   nir_intrinsic_instr *loads[8];
   nir_def *sum = NULL;
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *row_t = t ? nir_iadd_imm(&b, row, t * 16) : row;
      nir_def *idx = nir_u2u16(&b, nir_iadd(&b, row_t, lx));
      nir_def *val = nir_load_shared(&b, 1, 32, idx, .align_mul = 4);
      loads[t] = nir_def_as_intrinsic(val);
      sum = sum ? nir_iadd(&b, sum, val) : val;
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   for (unsigned t = 0; t < 8; ++t)
      EXPECT_EQ(nir_intrinsic_base(loads[t]), (t % 4) * 64);

   /* First 4 taps share u2u16(V); next 4 share u2u16(V + 64). */
   for (unsigned t = 1; t < 4; ++t)
      EXPECT_EQ(loads[t]->src[0].ssa, loads[0]->src[0].ssa);
   for (unsigned t = 5; t < 8; ++t)
      EXPECT_EQ(loads[t]->src[0].ssa, loads[4]->src[0].ssa);
   EXPECT_NE(loads[0]->src[0].ssa, loads[4]->src[0].ssa);

   /* Only 2 address adds remain (V = lx + row, V + 64), plus 7 value adds. */
   EXPECT_EQ(count_alu(b.shader, nir_op_iadd), 9u);

   nir_validate_shader(b.shader, "shared-multichunk-cluster result");
   ralloc_free(b.shader);
}

/* Unbounded multi-chunk clusters must not split across a possible u16 wrap. */
TEST(SharedByteOffsets, MultiChunkClusterUnboundedDoesNotSplit)
{
   nir_builder b = workgroup_shader("shared-multichunk-unbounded");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *y = nir_channel(&b, nir_load_local_invocation_id(&b), 1);

   nir_intrinsic_instr *loads[2];
   for (unsigned t = 0; t < 2; ++t) {
      nir_def *idx = nir_u2u16(&b, nir_iadd(&b, nir_iadd_imm(&b, x, 64 + t * 16), y));
      loads[t] = nir_def_as_intrinsic(
         nir_load_shared(&b, 1, 32, idx, .align_mul = 4));
   }

   EXPECT_FALSE(agx_nir_opt_shared_byte_offsets(b.shader));
   EXPECT_EQ(nir_intrinsic_base(loads[0]), 0);
   EXPECT_EQ(nir_intrinsic_base(loads[1]), 0);
   nir_validate_shader(b.shader, "shared-multichunk-unbounded result");
   ralloc_free(b.shader);
}

static std::vector<uint32_t>
eval_shared_byte_addrs(const nir_shader *orig, uint32_t lx, uint32_t ly,
                       uint32_t pc)
{
   nir_shader *s = nir_shader_clone(NULL, orig);
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
               nir_def_replace(&intr->def, nir_imm_ivec3(&b, lx, ly, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_push_constant) {
               nir_def_replace(&intr->def, nir_imm_int(&b, pc));
            }
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dce(s);
   } while (progress);

   std::vector<uint32_t> addrs;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shared &&
                intr->intrinsic != nir_intrinsic_store_shared)
               continue;
            unsigned bits = intr->intrinsic == nir_intrinsic_load_shared
                               ? intr->def.bit_size
                               : nir_src_bit_size(intr->src[0]);
            unsigned shift = util_logbase2(bits / 8);
            nir_src *off = nir_get_io_offset_src(intr);
            EXPECT_TRUE(nir_src_is_const(*off));
            EXPECT_LE(nir_intrinsic_base(intr), 255u);
            uint32_t elem = nir_src_as_uint(*off) & 0xffffu;
            addrs.push_back((elem << shift) + nir_intrinsic_base(intr));
         }
      }
   }

   ralloc_free(s);
   return addrs;
}

/* Nonzero .base whose sum crosses a 256-byte chunk boundary: taps whose
 * base + (e_lo << shift) would exceed 255 stay untouched while in-range taps
 * fold cleanly into chunks, preserving every effective byte address. */
TEST(SharedByteOffsets, ValueEquivalenceNonzeroBaseCrossesChunk)
{
   nir_builder b = workgroup_shader("shared-nonzero-base-chunk");
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 16;
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, id, 0);
   nir_def *ly = nir_channel(&b, id, 1);
   nir_def *row = nir_ishl_imm(&b, ly, 4);

   const unsigned elems[] = {0, 16, 48, 60, 64, 80, 120, 124};
   nir_intrinsic_instr *loads[8];
   nir_def *sum = NULL;
   for (unsigned t = 0; t < 8; ++t) {
      nir_def *row_t = elems[t] ? nir_iadd_imm(&b, row, elems[t]) : row;
      nir_def *idx = nir_u2u16(&b, nir_iadd(&b, row_t, lx));
      nir_def *val = nir_load_shared(&b, 1, 32, idx, .base = 16, .align_mul = 4);
      loads[t] = nir_def_as_intrinsic(val);
      sum = sum ? nir_iadd(&b, sum, val) : val;
   }
   nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   const unsigned expected_base[] = {16, 80, 208, 16, 16, 80, 240, 16};
   for (unsigned t = 0; t < 8; ++t)
      EXPECT_EQ(nir_intrinsic_base(loads[t]), expected_base[t]);
   EXPECT_EQ(loads[4]->src[0].ssa, loads[5]->src[0].ssa);
   EXPECT_EQ(loads[4]->src[0].ssa, loads[6]->src[0].ssa);

   const uint32_t coords[][2] = {{0, 0}, {15, 0}, {0, 15}, {15, 15}, {7, 9}};
   for (const auto &c : coords) {
      EXPECT_EQ(eval_shared_byte_addrs(b.shader, c[0], c[1], 0),
                eval_shared_byte_addrs(orig, c[0], c[1], 0));
   }

   nir_validate_shader(b.shader, "shared-nonzero-base-chunk result");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

/* Multi-chunk split is accepted when variable upper bound + elements == 0xffff
 * and rejected when it reaches 0x10000. */
TEST(SharedByteOffsets, ValueEquivalenceExact0xffffBound)
{
   for (unsigned over = 0; over < 2; ++over) {
      nir_builder b = workgroup_shader("shared-exact-0xffff");
      nir_def *pc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                           .range = 4);
      uint32_t mask = (0xffffu - 80u) + over;
      nir_def *v = nir_iand_imm(&b, pc, mask);
      nir_def *z = nir_imm_int(&b, 0);

      const unsigned elems[] = {64, 80};
      nir_def *sum = NULL;
      for (unsigned t = 0; t < 2; ++t) {
         nir_def *idx = nir_u2u16(&b, nir_iadd(&b, nir_iadd_imm(&b, v, elems[t]), z));
         nir_def *val = nir_load_shared(&b, 1, 32, idx, .align_mul = 4);
         sum = sum ? nir_iadd(&b, sum, val) : val;
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_EQ(agx_nir_opt_shared_byte_offsets(b.shader), over == 0);
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);

      const uint32_t pcs[] = {0u, 1234u, mask, 0xffffffffu};
      for (uint32_t p : pcs) {
         EXPECT_EQ(eval_shared_byte_addrs(b.shader, 0, 0, p),
                   eval_shared_byte_addrs(orig, 0, 0, p));
      }

      nir_validate_shader(b.shader, "shared-exact-0xffff result");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }
}

/* 16-bit elements (shift = 1, 128 elements per 256-byte chunk) and
 * store_shared multi-chunk clustering preserve exact effective byte addresses. */
TEST(SharedByteOffsets, ValueEquivalence16BitElementsAndStoreShared)
{
   for (unsigned is_store = 0; is_store < 2; ++is_store) {
      nir_builder b = workgroup_shader("shared-16bit-multichunk");
      b.shader->info.workgroup_size[0] = 16;
      b.shader->info.workgroup_size[1] = 16;
      nir_def *id = nir_load_local_invocation_id(&b);
      nir_def *lx = nir_channel(&b, id, 0);
      nir_def *ly = nir_channel(&b, id, 1);
      nir_def *row = nir_ishl_imm(&b, ly, 4);

      nir_intrinsic_instr *intrs[8];
      nir_def *sum = NULL;
      for (unsigned t = 0; t < 8; ++t) {
         nir_def *row_t = t ? nir_iadd_imm(&b, row, t * 32) : row;
         nir_def *idx = nir_u2u16(&b, nir_iadd(&b, row_t, lx));
         if (is_store) {
            intrs[t] = nir_store_shared(&b, nir_imm_intN_t(&b, t, 16), idx,
                                        .base = 8, .align_mul = 2);
         } else {
            nir_def *val = nir_load_shared(&b, 1, 16, idx, .base = 8,
                                           .align_mul = 2);
            intrs[t] = nir_def_as_intrinsic(val);
            sum = sum ? nir_iadd(&b, sum, val) : val;
         }
      }
      if (!is_store)
         nir_store_global(&b, nir_u2u32(&b, sum), nir_imm_int64(&b, 0),
                          .align_mul = 4);

      nir_shader *orig = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);

      for (unsigned t = 0; t < 8; ++t)
         EXPECT_EQ(nir_intrinsic_base(intrs[t]), 8u + (t % 4) * 64u);
      for (unsigned t = 1; t < 4; ++t)
         EXPECT_EQ(nir_get_io_offset_src(intrs[t])->ssa,
                   nir_get_io_offset_src(intrs[0])->ssa);
      for (unsigned t = 5; t < 8; ++t)
         EXPECT_EQ(nir_get_io_offset_src(intrs[t])->ssa,
                   nir_get_io_offset_src(intrs[4])->ssa);
      EXPECT_NE(nir_get_io_offset_src(intrs[0])->ssa,
                nir_get_io_offset_src(intrs[4])->ssa);

      const uint32_t coords[][2] = {{0, 0}, {15, 0}, {0, 15}, {15, 15}};
      for (const auto &c : coords) {
         EXPECT_EQ(eval_shared_byte_addrs(b.shader, c[0], c[1], 0),
                   eval_shared_byte_addrs(orig, c[0], c[1], 0));
      }

      nir_validate_shader(b.shader, "shared-16bit-multichunk result");
      ralloc_free(orig);
      ralloc_free(b.shader);
   }
}

/* Same-block shared accesses in a <= 32 KiB allocation share greedy 256-byte
 * windows even when their variable terms have unknown 32-bit upper bounds
 * (such as preamble uniforms or subgroup IDs). */
TEST(SharedByteOffsets, SmallSharedGreedyAnchorUnbounded)
{
   nir_builder b = workgroup_shader("shared-small-greedy");
   b.shader->info.shared_size = 14336;
   nir_def *u = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *row = nir_imul_imm(&b, nir_iand_imm(&b, lane, 12), 40);
   nir_def *base_var = nir_iadd(&b, u, row);

   /* 2576 + {0, 40, 80, 120} crosses the 2688 multiple-of-128 boundary at
    * 2696, but fits in one 256-byte window (byte offsets 0, 80, 160, 240)
    * when anchored at 2576. */
   nir_intrinsic_instr *intrs[4];
   nir_def *sum = NULL;
   for (unsigned t = 0; t < 4; ++t) {
      nir_def *idx = nir_u2u16(&b, nir_iadd_imm(&b, base_var, 2576u + t * 40u));
      nir_def *val = nir_load_shared(&b, 2, 16, idx, .align_mul = 4);
      intrs[t] = nir_def_as_intrinsic(val);
      nir_def *x = nir_channel(&b, val, 0);
      sum = sum ? nir_iadd(&b, sum, x) : x;
   }
   nir_store_global(&b, nir_u2u32(&b, sum), nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   for (unsigned t = 0; t < 4; ++t) {
      EXPECT_EQ(nir_intrinsic_base(intrs[t]), (int)(t * 80u));
      EXPECT_EQ(nir_get_io_offset_src(intrs[t])->ssa,
                nir_get_io_offset_src(intrs[0])->ssa);
   }

   nir_validate_shader(b.shader, "shared-small-greedy result");
   ralloc_free(b.shader);
}

/* Allocations > 32 KiB must not use the 32 KiB no-wrap assumption. */
TEST(SharedByteOffsets, LargeSharedRejectsUnbounded)
{
   nir_builder b = workgroup_shader("shared-large-unbounded");
   b.shader->info.shared_size = 36864;
   nir_def *u = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);

   nir_def *a = nir_load_shared(&b, 2, 16, nir_u2u16(&b, u), .align_mul = 4);
   nir_def *c = nir_load_shared(&b, 2, 16, nir_u2u16(&b, nir_iadd_imm(&b, u, 40)),
                                .align_mul = 4);
   nir_store_global(&b, nir_u2u32(&b, nir_iadd(&b, nir_channel(&b, a, 0),
                                               nir_channel(&b, c, 0))),
                    nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_FALSE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_validate_shader(b.shader, "shared-large-unbounded result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, G13xDynamicByteOffset)
{
   const struct {
      unsigned bits, add, mask;
      bool fold;
   } cases[] = {
      {8, 16, 63, false}, {16, 16, 255, false}, {32, 64, 255, true},
      {32, 16, 65519, true}, {32, 16, 65535, false},
      {32, 4, 255, false}, {32, 12, 7, false}, {32, 65520, 15, true},
      {32, 65536, 7, false},
   };

   for (const auto &c : cases) {
      for (bool store : {false, true}) {
         SCOPED_TRACE(::testing::Message() << c.bits << " bits, offset " << c.add
                                           << ", mask " << c.mask << ", store " << store);
         nir_builder b = workgroup_shader("G13X shared byte offset");
         nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                             .range = 4);
         nir_def *variable = nir_iand_imm(&b, v, c.mask);
         nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, variable, c.add));
         nir_intrinsic_instr *intr = store
            ? nir_store_shared(&b, nir_imm_intN_t(&b, 0, c.bits), offset,
                               .align_mul = 1)
            : nir_def_as_intrinsic(nir_load_shared(&b, 1, c.bits, offset,
                                                    .align_mul = 1));
         EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), c.fold);
         EXPECT_EQ(nir_intrinsic_base(intr), c.fold ? c.add : 0);
         if (c.fold) {
            nir_def *base = nir_get_io_offset_src(intr)->ssa;
            ASSERT_TRUE(nir_def_is_alu(base));
            EXPECT_EQ(nir_def_as_alu(base)->op, nir_op_u2u16);
            EXPECT_EQ(nir_def_as_alu(base)->src[0].src.ssa, variable);
         } else {
            EXPECT_EQ(nir_get_io_offset_src(intr)->ssa, offset);
         }
         nir_validate_shader(b.shader, "G13X shared byte offset");
         ralloc_free(b.shader);
      }
   }
}

TEST(SharedByteOffsets, G13xFixedByteOffset)
{
   for (unsigned bytes : {0u, 12u, 16u, 1024u, 65520u, 65532u}) {
      SCOPED_TRACE(bytes);
      nir_builder b = workgroup_shader("G13X fixed byte offset");
      nir_def *offset = nir_imm_intN_t(&b, bytes, 16);
      nir_def *value = nir_load_shared(&b, 4, 32, offset, .align_mul = 4);
      nir_intrinsic_instr *store =
         nir_store_shared(&b, value, offset, .align_mul = 4);
      bool fold = bytes > 0 && bytes % 16 == 0;
      EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), fold);
      for (auto *intr : {nir_def_as_intrinsic(value), store}) {
         EXPECT_EQ(nir_intrinsic_base(intr), fold ? bytes : 0);
         EXPECT_EQ(nir_src_as_uint(*nir_get_io_offset_src(intr)), fold ? 0 : bytes);
      }
      EXPECT_FALSE(agx_nir_opt_g13x_shared_offsets(b.shader));
      nir_validate_shader(b.shader, "G13X fixed byte offset");
      ralloc_free(b.shader);
   }
}

/* Aligned 2x16-bit shared loads widen to one 32-bit shared load plus unpack,
 * both with and without a foldable G13X 16-byte displacement; unaligned 2x16
 * loads stay untouched. */
TEST(SharedByteOffsets, G13xWiden16x2Load)
{
   const struct {
      unsigned add;
      unsigned align_mul;
      bool expect_progress;
      unsigned expect_base;
   } cases[] = {
      {32, 4, true, 32},
      {4, 4, true, 0},
      {32, 2, false, 0},
   };

   for (const auto &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "add=" << c.add << " align=" << c.align_mul);
      nir_builder b = workgroup_shader("G13X widen 16x2");
      nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 4);
      nir_def *variable = nir_iand_imm(&b, v, 255);
      nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, variable, c.add));
      nir_def *pair = nir_load_shared(&b, 2, 16, offset,
                                      .align_mul = c.align_mul);
      nir_store_global(&b, pair, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_EQ(agx_nir_opt_g13x_shared_offsets(b.shader), c.expect_progress);
      nir_opt_dce(b.shader);

      unsigned load32 = 0, load16 = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_shared)
                  continue;
               if (intr->def.bit_size == 32) {
                  load32++;
                  EXPECT_EQ(nir_intrinsic_base(intr), c.expect_base);
               } else if (intr->def.bit_size == 16) {
                  load16++;
               }
            }
         }
      }
      EXPECT_EQ(load32, c.expect_progress ? 1u : 0u);
      EXPECT_EQ(load16, c.expect_progress ? 0u : 1u);
      nir_validate_shader(b.shader, "G13X widen 16x2 result");
      ralloc_free(b.shader);
   }
}

/* Deep bitwise/shift bounds around imadshl_agx still prove no u16 wrap so
 * G13X folds constant 16-byte displacements. */
TEST(SharedByteOffsets, G13xDeepBitwiseTermBound)
{
   nir_builder b = workgroup_shader("G13X deep bitwise bound");
   nir_def *v = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                       .range = 4);
   nir_def *lo = nir_ubitfield_extract_imm(&b, v, 0, 6);
   nir_def *hi = nir_ishl_imm(&b, nir_ushr_imm(&b, nir_iand_imm(&b, v, 0x3ff), 6), 6);
   nir_def *comb = nir_ior(&b, hi, lo);
   nir_def *scaled =
      nir_imadshl_agx(&b, comb, nir_imm_int(&b, 4), lo, nir_imm_int(&b, 2));
   nir_def *offset = nir_u2u16(&b, nir_iadd_imm(&b, scaled, 64));
   nir_intrinsic_instr *load =
      nir_def_as_intrinsic(nir_load_shared(&b, 1, 32, offset, .align_mul = 4));
   nir_store_global(&b, &load->def, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_g13x_shared_offsets(b.shader));
   EXPECT_EQ(nir_intrinsic_base(load), 64);
   nir_validate_shader(b.shader, "G13X deep bitwise bound result");
   ralloc_free(b.shader);
}

TEST(SharedByteOffsets, NestedImulIorImadshlBounds)
{
   nir_builder b = workgroup_shader("shared-imul-ior-imadshl");
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *lane = nir_iand_imm(&b, nir_channel(&b, id, 0), 31);
   nir_def *bit0 = nir_iand_imm(&b, lane, 1);
   nir_def *sh = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                 bit0, nir_imm_int(&b, 1));
   nir_def *bit2 = nir_iand_imm(&b, nir_ushr_imm(&b, lane, 1), 4);
   nir_def *row = nir_imul_imm(&b, nir_ior(&b, sh, bit2), 36);
   nir_def *col = nir_iand_imm(&b, nir_channel(&b, id, 1), 7);
   nir_def *index = nir_u2u16(&b, nir_iadd(&b, nir_iadd_imm(&b, row, 8), col));
   nir_def *value = nir_load_shared(&b, 1, 16, index, .align_mul = 2);
   nir_intrinsic_instr *intr = nir_def_as_intrinsic(value);

   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   EXPECT_EQ(nir_intrinsic_base(intr), 16u);
   nir_validate_shader(b.shader, "shared-imul-ior-imadshl result");
   ralloc_free(b.shader);
}

/* Affine strided offsets across control-flow blocks (e.g. store at
 * 256 + (x + (x << 1)) in block0 and conditional taps at (x +/- k)*3 + 256)
 * combine identical scaled terms and anchor the entire bounded cluster on one
 * minimum-offset imadshl_agx so CSE eliminates all per-tap address math. */
TEST(SharedByteOffsets, AffineStridedCrossBlockCluster)
{
   nir_builder b = workgroup_shader("shared-affine-strided-cross-block");
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.shared_size = 6144;
   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *x = nir_channel(&b, id, 0);
   nir_def *cond = nir_ine_imm(&b, nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4), 0);

   /* block0: 256 + (x * 1 + (x << 1)) = 3*x + 256 */
   nir_def *x3 = nir_imadshl_agx(&b, x, nir_imm_int(&b, 1), x, nir_imm_int(&b, 1));
   nir_def *idx0 = nir_u2u16(&b, nir_iadd_imm(&b, x3, 256));
   nir_intrinsic_instr *st0 =
      nir_store_shared(&b, nir_imm_ivec3(&b, 1, 2, 3), idx0, .align_mul = 4);

   nir_intrinsic_instr *ld_lo = NULL, *ld_hi = NULL;
   nir_if *nif = nir_push_if(&b, cond);
   {
      /* (x - 8) * 3 + 256 = 3*x + 232 */
      nir_def *xm8 = nir_iadd_imm(&b, x, (uint32_t)-8);
      nir_def *idx_lo = nir_u2u16(&b, nir_imadshl_agx(&b, xm8, nir_imm_int(&b, 3),
                                                      nir_imm_int(&b, 256),
                                                      nir_imm_int(&b, 0)));
      nir_def *v_lo = nir_load_shared(&b, 3, 32, idx_lo, .align_mul = 4);
      ld_lo = nir_def_as_intrinsic(v_lo);

      /* (x + 8) * 3 + 256 = 3*x + 280 */
      nir_def *xp8 = nir_iadd_imm(&b, x, 8);
      nir_def *idx_hi = nir_u2u16(&b, nir_imadshl_agx(&b, xp8, nir_imm_int(&b, 3),
                                                      nir_imm_int(&b, 256),
                                                      nir_imm_int(&b, 0)));
      nir_def *v_hi = nir_load_shared(&b, 3, 32, idx_hi, .align_mul = 4);
      ld_hi = nir_def_as_intrinsic(v_hi);
      nir_store_global(&b, nir_iadd(&b, nir_channel(&b, v_lo, 0),
                                    nir_channel(&b, v_hi, 0)),
                       nir_imm_int64(&b, 0), .align_mul = 4);
   }
   nir_pop_if(&b, nif);

   nir_shader *orig = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);

   /* Anchored at 232: store base=96, ld_lo base=0, ld_hi base=192, all sharing
    * the exact same u2u16(imadshl_agx(x, 3, 232, 0)) SSA value from block0. */
   EXPECT_EQ(nir_intrinsic_base(st0), 96);
   EXPECT_EQ(nir_intrinsic_base(ld_lo), 0);
   EXPECT_EQ(nir_intrinsic_base(ld_hi), 192);
   EXPECT_EQ(nir_get_io_offset_src(ld_lo)->ssa, nir_get_io_offset_src(st0)->ssa);
   EXPECT_EQ(nir_get_io_offset_src(ld_hi)->ssa, nir_get_io_offset_src(st0)->ssa);
   EXPECT_EQ(count_alu(b.shader, nir_op_imadshl_agx), 1u);

   /* Second run must be a strict no-op (idempotent). */
   EXPECT_FALSE(agx_nir_opt_shared_byte_offsets(b.shader));

   const uint32_t xs[] = {0u, 1u, 7u, 8u, 128u, 255u};
   for (uint32_t lx : xs) {
      EXPECT_EQ(eval_shared_byte_addrs(b.shader, lx, 0, 1),
                eval_shared_byte_addrs(orig, lx, 0, 1));
   }

   nir_validate_shader(b.shader, "shared-affine-strided-cross-block result");
   ralloc_free(orig);
   ralloc_free(b.shader);
}

/* Unbounded affine strided accesses without small_shared must not rewrite,
 * while bounded affine strided accesses fold even without small_shared. */
TEST(SharedByteOffsets, AffineStridedGuards)
{
   /* Unbounded variable without small_shared. */
   {
      nir_builder b = workgroup_shader("shared-affine-unbounded");
      nir_def *u = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *i0 = nir_u2u16(&b, nir_imadshl_agx(&b, nir_iadd_imm(&b, u, (uint32_t)-8),
                                                  nir_imm_int(&b, 3),
                                                  nir_imm_int(&b, 256),
                                                  nir_imm_int(&b, 0)));
      nir_def *i1 = nir_u2u16(&b, nir_imadshl_agx(&b, nir_iadd_imm(&b, u, 8),
                                                  nir_imm_int(&b, 3),
                                                  nir_imm_int(&b, 256),
                                                  nir_imm_int(&b, 0)));
      nir_def *v0 = nir_load_shared(&b, 1, 32, i0, .align_mul = 4);
      nir_def *v1 = nir_load_shared(&b, 1, 32, i1, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, v0, v1), nir_imm_int64(&b, 0), .align_mul = 4);
      EXPECT_FALSE(agx_nir_opt_shared_byte_offsets(b.shader));
      nir_validate_shader(b.shader, "shared-affine-unbounded result");
      ralloc_free(b.shader);
   }

   /* Bounded variable without small_shared folds cleanly. */
   {
      nir_builder b = workgroup_shader("shared-affine-bounded");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      nir_def *x = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *i0 = nir_u2u16(&b, nir_imadshl_agx(&b, nir_iadd_imm(&b, x, (uint32_t)-8),
                                                  nir_imm_int(&b, 3),
                                                  nir_imm_int(&b, 256),
                                                  nir_imm_int(&b, 0)));
      nir_def *i1 = nir_u2u16(&b, nir_imadshl_agx(&b, nir_iadd_imm(&b, x, 8),
                                                  nir_imm_int(&b, 3),
                                                  nir_imm_int(&b, 256),
                                                  nir_imm_int(&b, 0)));
      nir_def *v0 = nir_load_shared(&b, 1, 32, i0, .align_mul = 4);
      nir_def *v1 = nir_load_shared(&b, 1, 32, i1, .align_mul = 4);
      nir_store_global(&b, nir_iadd(&b, v0, v1), nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
      nir_validate_shader(b.shader, "shared-affine-bounded result");
      ralloc_free(b.shader);
   }
}

static std::vector<uint16_t>
eval_shared_u16_offsets(const nir_shader *orig, uint32_t x_val, uint32_t y_val)
{
   nir_shader *s = nir_shader_clone(NULL, orig);
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_index)
               nir_def_replace(&intr->def, nir_imm_int(&b, x_val));
            else if (intr->intrinsic == nir_intrinsic_load_subgroup_invocation)
               nir_def_replace(&intr->def, nir_imm_int(&b, y_val));
         }
      }
   }

   bool progress;
   do {
      progress = false;
      progress |= nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dce(s);
   } while (progress);

   std::vector<uint16_t> out;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shared &&
                intr->intrinsic != nir_intrinsic_store_shared)
               continue;
            nir_src *off = nir_get_io_offset_src(intr);
            EXPECT_TRUE(nir_src_is_const(*off));
            out.push_back((uint16_t)(nir_src_as_uint(*off) & 0xffffu));
         }
      }
   }

   ralloc_free(s);
   return out;
}

TEST(SharedByteOffsets, SharedIndexReassocDisjointOrAndNestedImadshl)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "reassoc-or-imadshl");
   nir_def *row = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 1);
   nir_def *col = nir_load_subgroup_invocation(&b);

   /* Disjoint ior(row, 1) inside * 40 -> (row * 40 + col) + 40 */
   nir_def *idx0 = nir_iadd(&b, nir_imul_imm(&b, row, 40), col);
   nir_def *idx1 =
      nir_iadd(&b, nir_imul_imm(&b, nir_ior_imm(&b, row, 1), 40), col);
   nir_def *v0 = nir_load_shared(&b, 1, 16, nir_u2u16(&b, idx0), .base = 0);
   nir_def *v1 = nir_load_shared(&b, 1, 16, nir_u2u16(&b, idx1), .base = 0);

   /* Nested imadshl_agx(0, 1, imadshl_agx(row + 16, 20, col, 0), 1)
    * = (((row + 16) * 20) + col) << 1
    * = (row * 40 + (col << 1)) + 640 = imadshl_agx(row, 40, col, 1) + 640 */
   nir_def *st0_in = nir_imadshl_agx(&b, row, nir_imm_int(&b, 20), col,
                                     nir_imm_int(&b, 0));
   nir_def *st0 = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                  st0_in, nir_imm_int(&b, 1));
   nir_def *st1_in = nir_imadshl_agx(&b, nir_iadd_imm(&b, row, 16),
                                     nir_imm_int(&b, 20), col,
                                     nir_imm_int(&b, 0));
   nir_def *st1 = nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                  st1_in, nir_imm_int(&b, 1));
   nir_store_shared(&b, v0, nir_u2u16(&b, st0), .base = 0);
   nir_store_shared(&b, v1, nir_u2u16(&b, st1), .base = 0);

   nir_shader *before = nir_shader_clone(NULL, b.shader);
   EXPECT_TRUE(agx_nir_opt_shared_index_reassoc(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "reassoc-or-imadshl");

   const uint32_t xs[] = {0, 1, 2, 7, 19, 127, 4095};
   const uint32_t ys[] = {0, 1, 3, 15, 31};
   for (uint32_t x : xs) {
      for (uint32_t y : ys)
         EXPECT_EQ(eval_shared_u16_offsets(before, x, y),
                   eval_shared_u16_offsets(b.shader, x, y));
   }

   unsigned iors = 0, imuls = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         if (op == nir_op_ior)
            iors++;
         else if (op == nir_op_imul)
            imuls++;
      }
   }
   /* Disjoint ior(row, 1) was distributed out and row * 40 CSEd to 1 imul. */
   EXPECT_EQ(iors, 0u);
   EXPECT_EQ(imuls, 1u);
   ralloc_free(before);
   ralloc_free(b.shader);
}

/* Verify exact imadshl_agx(a, b, c, k) = (a * b) + (c << k) value equivalence
 * with nonzero shifts for direct, nested ishl, nested zero-prod imadshl_agx,
 * odd-product ior negative case, and shift-domain (> 4) guard. */
TEST(SharedByteOffsets, SharedIndexReassocImadshlNonzeroShiftValueEquiv)
{
   /* 1. Direct + nested nonzero-shift rewrites must preserve exact values. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "reassoc-imadshl-nz");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_invocation(&b);

      /* Direct: imadshl_agx(x + 1, 2, y, 1) = (x*2 + (y<<1)) + 2 (NOT + 4). */
      nir_def *d_direct = nir_imadshl_agx(&b, nir_iadd_imm(&b, x, 1),
                                          nir_imm_int(&b, 2), y,
                                          nir_imm_int(&b, 1));
      /* Nested ishl: ishl(imadshl_agx(x + 1, 2, y, 1), 2)
       *   = imadshl_agx(x, 8, y, 3) + 8. */
      nir_def *d_ishl = nir_ishl_imm(
         &b, nir_imadshl_agx(&b, nir_iadd_imm(&b, x, 1), nir_imm_int(&b, 2), y,
                             nir_imm_int(&b, 1)),
         2);
      /* Nested zero-prod imadshl: imadshl_agx(0, 1, imadshl_agx(x + 1, 3, y, 1), 1)
       *   = imadshl_agx(x, 6, y, 2) + 6. */
      nir_def *d_nest = nir_imadshl_agx(
         &b, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
         nir_imadshl_agx(&b, nir_iadd_imm(&b, x, 1), nir_imm_int(&b, 3), y,
                         nir_imm_int(&b, 1)),
         nir_imm_int(&b, 1));

      nir_def *v0 = nir_load_shared(&b, 1, 16, nir_u2u16(&b, d_direct));
      nir_def *v1 = nir_load_shared(&b, 1, 16, nir_u2u16(&b, d_ishl));
      nir_def *v2 = nir_load_shared(&b, 1, 16, nir_u2u16(&b, d_nest));
      nir_store_global(&b, nir_iadd(&b, nir_iadd(&b, v0, v1), v2),
                       nir_imm_int64(&b, 0), .align_mul = 2);

      nir_shader *before = nir_shader_clone(NULL, b.shader);
      EXPECT_TRUE(agx_nir_opt_shared_index_reassoc(b.shader));
      nir_opt_cse(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "reassoc-imadshl-nz");

      /* Confirm all emitted imadshl_agx shifts obey hardware domain <= 4. */
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_imadshl_agx) {
               nir_scalar sh = nir_scalar_resolved(alu->src[3].src.ssa, 0);
               ASSERT_TRUE(nir_scalar_is_const(sh));
               EXPECT_LE(nir_scalar_as_uint(sh), 4u);
            }
         }
      }

      const uint32_t xs[] = {0, 1, 2, 3, 7, 15, 255, 1024, 65535};
      const uint32_t ys[] = {0, 1, 2, 5, 13, 31};
      for (uint32_t xv : xs) {
         for (uint32_t yv : ys)
            EXPECT_EQ(eval_shared_u16_offsets(before, xv, yv),
                      eval_shared_u16_offsets(b.shader, xv, yv));
      }

      ralloc_free(before);
      ralloc_free(b.shader);
   }

   /* 2. Odd-product imadshl_agx(x, 1, y, 1) can be odd when x is odd, so
    *    ior(..., 1) must NOT be peeled into +1. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "reassoc-imadshl-odd-or");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_invocation(&b);
      nir_def *mad = nir_imadshl_agx(&b, x, nir_imm_int(&b, 1), y,
                                     nir_imm_int(&b, 1));
      nir_def *idx = nir_ior_imm(&b, mad, 1);
      nir_def *v = nir_load_shared(&b, 1, 16, nir_u2u16(&b, idx));
      nir_store_global(&b, v, nir_imm_int64(&b, 0), .align_mul = 2);

      nir_shader *before = nir_shader_clone(NULL, b.shader);
      EXPECT_FALSE(agx_nir_opt_shared_index_reassoc(b.shader));
      for (uint32_t xv : {0u, 1u, 2u, 3u, 17u}) {
         for (uint32_t yv : {0u, 1u, 4u, 9u})
            EXPECT_EQ(eval_shared_u16_offsets(before, xv, yv),
                      eval_shared_u16_offsets(b.shader, xv, yv));
      }
      ralloc_free(before);
      ralloc_free(b.shader);
   }

   /* 3. Nested shift sum > 4 must not emit out-of-domain imadshl_agx shift. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "reassoc-imadshl-sh5");
      nir_def *x = nir_load_local_invocation_index(&b);
      nir_def *y = nir_load_subgroup_invocation(&b);
      nir_def *inner = nir_imadshl_agx(&b, nir_iadd_imm(&b, x, 1),
                                       nir_imm_int(&b, 2), y,
                                       nir_imm_int(&b, 3));
      nir_def *idx = nir_ishl_imm(&b, inner, 2);
      nir_def *v = nir_load_shared(&b, 1, 16, nir_u2u16(&b, idx));
      nir_store_global(&b, v, nir_imm_int64(&b, 0), .align_mul = 2);

      nir_shader *before = nir_shader_clone(NULL, b.shader);
      EXPECT_FALSE(agx_nir_opt_shared_index_reassoc(b.shader));
      EXPECT_EQ(eval_shared_u16_offsets(before, 5, 3),
                eval_shared_u16_offsets(b.shader, 5, 3));
      ralloc_free(before);
      ralloc_free(b.shader);
   }
}

/* ushr(iand(x, mask), k) folds to ubitfield_extract and adjacent slices merge. */
TEST(SharedByteOffsets, BitfieldSlicesMaskShiftAndMerge)
{
   nir_builder b = workgroup_shader("bitfield-slices-merge");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);

   nir_def *lo = nir_iand_imm(&b, x, 0x3);
   nir_def *hi = nir_ishl_imm(&b, nir_ushr_imm(&b, nir_iand_imm(&b, x, 0xc), 2), 2);
   nir_def *merged = nir_ior(&b, lo, hi);
   nir_store_global(&b, merged, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-merge result");

   unsigned iors = 0, iands = 0, ushrs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_ior)
            iors++;
         else if (alu->op == nir_op_iand)
            iands++;
         else if (alu->op == nir_op_ushr)
            ushrs++;
      }
   }
   EXPECT_EQ(iors, 0u);
   EXPECT_EQ(ushrs, 0u);
   EXPECT_EQ(iands, 1u);
   ralloc_free(b.shader);
}

/* ushr(ishl(x, a), k) cancels only when x << a cannot wrap 32 bits. */
TEST(SharedByteOffsets, BitfieldSlicesWrapGuard)
{
   nir_builder b = workgroup_shader("bitfield-slices-wrap");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *bounded = nir_iand_imm(&b, x, 0xff);
   nir_def *safe = nir_ushr_imm(&b, nir_ishl_imm(&b, bounded, 4), 2);
   nir_def *unsafe = nir_ushr_imm(&b, nir_ishl_imm(&b, x, 4), 2);
   nir_store_global(&b, nir_iadd(&b, safe, unsafe), nir_imm_int64(&b, 0),
                    .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-wrap result");

   unsigned ushrs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_ushr)
            ushrs++;
      }
   }
   EXPECT_EQ(ushrs, 1u);
   ralloc_free(b.shader);
}

static uint32_t
eval_u32_nir(nir_def *def, const uint32_t *push_vals)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return nir_instr_as_load_const(instr)->value[0].u32;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      EXPECT_EQ(intr->intrinsic, nir_intrinsic_load_push_constant);
      uint32_t off = nir_src_as_uint(intr->src[0]);
      return push_vals[off / 4];
   }
   EXPECT_EQ(instr->type, nir_instr_type_alu);
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   auto src = [&](unsigned i) {
      return eval_u32_nir(alu->src[i].src.ssa, push_vals);
   };
   switch (alu->op) {
   case nir_op_mov:
      return src(0);
   case nir_op_iadd:
      return src(0) + src(1);
   case nir_op_ior:
      return src(0) | src(1);
   case nir_op_iand:
      return src(0) & src(1);
   case nir_op_ishl:
      return src(0) << (src(1) & 31u);
   case nir_op_ushr:
      return src(0) >> (src(1) & 31u);
   case nir_op_ubitfield_extract: {
      uint32_t v = src(0), off = src(1), bits = src(2);
      return bits >= 32 ? v : ((v >> off) & ((1u << bits) - 1u));
   }
   case nir_op_imadshl_agx:
      return src(0) * src(1) + (src(2) << (src(3) & 31u));
   default:
      ADD_FAILURE() << "unexpected nir op " << nir_op_infos[alu->op].name;
      return 0;
   }
}

/* Over-budget (> 8 terms) associative tree with mergeable slices must abandon
 * the rewrite instead of dropping operands beyond the 8-term buffer. */
TEST(SharedByteOffsets, BitfieldSlicesOverBudgetPreservesValue)
{
   nir_builder b = workgroup_shader("bitfield-slices-over-budget-8");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *t[7];
   for (unsigned i = 0; i < 7; i++)
      t[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, (i + 1) * 4),
                                    .range = 4);

   /* 10-term tree (9 in left subtree + t7 at root, exceeding the 8-term
    * collector): s0 sits in l0 and s1 sits in l1 so no proper subtree holds
    * both slices. */
   nir_def *s0 = nir_iand_imm(&b, x, 0xfu);
   nir_def *s1 = nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, x, 4, 4), 4);
   nir_def *t7 = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 32), .range = 4);
   nir_def *l0 = nir_iadd(&b, nir_iadd(&b, s0, t[0]), nir_iadd(&b, t[1], t[2]));
   nir_def *l1 =
      nir_iadd(&b, nir_iadd(&b, nir_iadd(&b, t[3], t[4]), nir_iadd(&b, t[5], s1)),
               t[6]);
   nir_def *root = nir_iadd(&b, nir_iadd(&b, l0, l1), t7);
   nir_intrinsic_instr *st =
      nir_store_global(&b, root, nir_imm_int64(&b, 0), .align_mul = 4);

   uint32_t vals[9] = {
      0x12345678u, /* x */
      0x00010001u, 0x00020003u, 0x00040005u, 0x00060007u, 0x00080009u,
      0x000a000bu, 0x000c000du, 0x000e000fu,
   };
   const uint32_t expected = eval_u32_nir(st->src[0].ssa, vals);

   agx_nir_opt_bitfield_slices(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-over-budget-8 result");

   const uint32_t actual = eval_u32_nir(st->src[0].ssa, vals);
   EXPECT_EQ(actual, expected);
   ralloc_free(b.shader);
}

/* Every implementation numbers its SSA defs from zero and the range cache is
 * keyed by index, so a bound proven in the main shader must not answer for the
 * def with the same index in the preamble: ushr(ishl(x, 12), 4) of an unbounded
 * x would keep the bits that x << 12 drops. */
TEST(SharedByteOffsets, BitfieldSlicesRangesStayInTheirImpl)
{
   for (bool imadshl : {false, true}) {
      nir_builder b = workgroup_shader("bitfield-slices-two-impls");
      nir_builder p = nir_builder_at(
         nir_after_impl(nir_shader_get_preamble(b.shader)));

      auto build = [&](nir_builder *c, uint32_t mask) {
         nir_def *x = nir_load_push_constant(c, 1, 32, nir_imm_int(c, 0),
                                             .range = 4);
         nir_def *v = nir_iand_imm(c, x, mask);
         nir_def *shl = imadshl ? nir_imadshl_agx(c, nir_imm_int(c, 0),
                                                  nir_imm_int(c, 1), v,
                                                  nir_imm_int(c, 4))
                                : nir_ishl_imm(c, v, 12);
         return nir_store_global(c, nir_ushr_imm(c, shl, imadshl ? 2 : 4),
                                 nir_imm_int64(c, 0), .align_mul = 4);
      };
      nir_intrinsic_instr *main = build(&b, 0xffu);
      nir_intrinsic_instr *preamble = build(&p, 0x7fffffffu);

      const uint32_t x = 0xffffffffu;
      const uint32_t main_before = eval_u32_nir(main->src[0].ssa, &x);
      const uint32_t preamble_before = eval_u32_nir(preamble->src[0].ssa, &x);
      ASSERT_EQ(main->src[0].ssa->index, preamble->src[0].ssa->index);

      EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bitfield-slices-two-impls result");

      EXPECT_EQ(nir_def_as_alu(main->src[0].ssa)->op, nir_op_ishl);
      EXPECT_EQ(nir_def_as_alu(preamble->src[0].ssa)->op, nir_op_ushr);
      EXPECT_EQ(eval_u32_nir(main->src[0].ssa, &x), main_before);
      EXPECT_EQ(eval_u32_nir(preamble->src[0].ssa, &x), preamble_before);
      ralloc_free(b.shader);
   }
}

/* imadshl_agx(a, 1, b, k) and iand(ushr(x, k), mask) merge into one extract. */
TEST(SharedByteOffsets, BitfieldSlicesImadshlAndShiftedMask)
{
   nir_builder b = workgroup_shader("bitfield-slices-imadshl");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);

   nir_def *bit4 = nir_iand_imm(&b, nir_ushr_imm(&b, x, 4), 0x1);
   nir_def *hi = nir_ushr_imm(&b, x, 5);
   nir_def *comb =
      nir_imadshl_agx(&b, bit4, nir_imm_int(&b, 1), hi, nir_imm_int(&b, 1));
   nir_store_global(&b, comb, nir_imm_int64(&b, 0), .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-imadshl result");

   unsigned imadshls = 0, iands = 0, ushrs = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_imadshl_agx)
            imadshls++;
         else if (alu->op == nir_op_iand)
            iands++;
         else if (alu->op == nir_op_ushr)
            ushrs++;
      }
   }
   EXPECT_EQ(imadshls, 0u);
   EXPECT_EQ(iands, 0u);
   EXPECT_EQ(ushrs, 1u);
   ralloc_free(b.shader);
}

/* Pure epilogue-only defs sink past high-pressure compute loops. */
TEST(SharedByteOffsets, SinkEpilogueDefsPastHighPressureLoop)
{
   nir_builder b = workgroup_shader("sink-past-high-loop");
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *epilogue_off = nir_imul_imm(&b, nir_iadd_imm(&b, lid, 7), 12);

   nir_def *live[52];
   for (unsigned i = 0; i < 52; i++)
      live[i] = nir_iadd_imm(&b, n, i + 1);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *preheader = nir_loop_predecessor_block(loop);
   nir_phi_instr *idx_phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(idx_phi, preheader, zero);

   nir_def *acc = &idx_phi->def;
   for (unsigned i = 0; i < 52; i++)
      acc = nir_iadd(&b, acc, live[i]);
   nir_def *next = nir_iadd_imm(&b, &idx_phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_phi_instr_add_src(idx_phi, nir_loop_last_block(loop), next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                    &idx_phi->instr);
   nir_pop_loop(&b, loop);

   nir_block *after = nir_cursor_current_block(b.cursor);
   nir_store_global(&b, nir_iadd(&b, acc, epilogue_off), nir_imm_int64(&b, 0),
                    .align_mul = 4);

   EXPECT_TRUE(agx_nir_opt_sink_past_loops(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "sink-past-high-loop result");

   bool found_imul_after = false;
   nir_foreach_instr(instr, after) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_imul)
         found_imul_after = true;
   }
   EXPECT_TRUE(found_imul_after);
   ralloc_free(b.shader);
}

/* Two sequential high-pressure loops: Pass B on the first loop rematerializes
 * a pure tree into the between-loops block, allocating SSA IDs >= the initial
 * est.ssa_alloc. Pass B on the second loop must skip those out-of-range IDs
 * without reading past est.halves. */
TEST(SharedByteOffsets, SinkEpilogueTwoSequentialLoopsRematBounds)
{
   nir_builder b = workgroup_shader("sink-two-high-loops");
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *remat = nir_imul_imm(&b, nir_iadd_imm(&b, lid, 5), 3);

   nir_def *live[52];
   for (unsigned i = 0; i < 52; i++)
      live[i] = nir_iadd_imm(&b, n, i + 1);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_loop *loop1 = nir_push_loop(&b);
   nir_block *pre1 = nir_loop_predecessor_block(loop1);
   nir_phi_instr *phi1 = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(phi1, pre1, zero);
   nir_def *acc1 = nir_iadd(&b, &phi1->def, remat);
   for (unsigned i = 0; i < 52; i++)
      acc1 = nir_iadd(&b, acc1, live[i]);
   nir_def *next1 = nir_iadd_imm(&b, &phi1->def, 1);
   nir_push_if(&b, nir_uge(&b, next1, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_phi_instr_add_src(phi1, nir_loop_last_block(loop1), next1);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop1)),
                    &phi1->instr);
   nir_pop_loop(&b, loop1);

   nir_def *mid = nir_iadd(&b, acc1, remat);

   nir_loop *loop2 = nir_push_loop(&b);
   nir_block *pre2 = nir_loop_predecessor_block(loop2);
   nir_phi_instr *phi2 = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(phi2, pre2, zero);
   nir_def *acc2 = nir_iadd(&b, &phi2->def, mid);
   for (unsigned i = 0; i < 52; i++)
      acc2 = nir_iadd(&b, acc2, live[i]);
   nir_def *next2 = nir_iadd_imm(&b, &phi2->def, 1);
   nir_push_if(&b, nir_uge(&b, next2, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_phi_instr_add_src(phi2, nir_loop_last_block(loop2), next2);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop2)),
                    &phi2->instr);
   nir_pop_loop(&b, loop2);

   nir_store_global(&b, nir_iadd(&b, acc2, remat), nir_imm_int64(&b, 0),
                    .align_mul = 4);

   const unsigned orig_ssa_alloc = b.impl->ssa_alloc;
   EXPECT_TRUE(agx_nir_opt_sink_past_loops(b.shader));
   EXPECT_GT(b.impl->ssa_alloc, orig_ssa_alloc);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "sink-two-high-loops result");
   ralloc_free(b.shader);
}

/* Pass B must validate intrinsic sources on zero-reg remat leaves: a
 * load_push_constant whose offset comes from a non-rematerializable load_global
 * must not be cloned past a high-pressure loop. */
TEST(SharedByteOffsets, SinkEpilogueRejectsDynamicPushConstantOffset)
{
   nir_builder b = workgroup_shader("sink-dyn-push-const");
   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *dyn_off =
      nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000), .align_mul = 4);
   nir_def *pc = nir_load_push_constant(&b, 1, 32, dyn_off, .range = 64);
   nir_def *remat = nir_imul_imm(&b, pc, 3);

   nir_def *live[52];
   for (unsigned i = 0; i < 52; i++)
      live[i] = nir_iadd_imm(&b, n, i + 1);

   nir_def *zero = nir_imm_int(&b, 0);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_phi_instr *phi = create_scalar_phi(b.shader);
   nir_phi_instr_add_src(phi, pre, zero);
   nir_def *acc = nir_iadd(&b, &phi->def, remat);
   for (unsigned i = 0; i < 52; i++)
      acc = nir_iadd(&b, acc, live[i]);
   nir_def *next = nir_iadd_imm(&b, &phi->def, 1);
   nir_push_if(&b, nir_uge(&b, next, n));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), next);
   nir_instr_insert(nir_before_block(nir_loop_first_block(loop)), &phi->instr);
   nir_pop_loop(&b, loop);

   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   nir_store_global(&b, nir_iadd(&b, acc, remat), nir_imm_int64(&b, 0),
                    .align_mul = 4);

   agx_nir_opt_sink_past_loops(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "sink-dyn-push-const result");

   unsigned global_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_global)
            global_loads++;
      }
   }
   EXPECT_EQ(global_loads, 1u);

   bool cloned_into_after = false;
   nir_foreach_instr(instr, after) {
      if (instr->type == nir_instr_type_alu &&
          nir_instr_as_alu(instr)->op == nir_op_imul)
         cloned_into_after = true;
      if (instr->type == nir_instr_type_intrinsic &&
          (nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_push_constant ||
           nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_global))
         cloned_into_after = true;
   }
   EXPECT_FALSE(cloned_into_after);
   ralloc_free(b.shader);
}

/* Over-budget (> 12 terms) imadshl_agx tree with mergeable slices must never
 * drop its shifted right operand when the collector fills its 12-term buffer. */
TEST(SharedByteOffsets, BitfieldSlicesOverBudgetImadshlPreservesValue)
{
   nir_builder b = workgroup_shader("bitfield-slices-over-budget");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *t[10];
   for (unsigned i = 0; i < 10; i++)
      t[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, (i + 1) * 4),
                                    .range = 4);
   nir_def *y =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 44), .range = 4);
   nir_def *t10 =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 48), .range = 4);

   /* Place s0 in l0 and s1 in l2 so no proper subtree contains both slices.
    * left13 has 13 terms (t0..t10 + s0 + s1), exceeding the 12-term buffer
    * before the root imadshl_agx adds (y << 5). */
   nir_def *s0 = nir_iand_imm(&b, x, 0xfu);
   nir_def *s1 = nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, x, 4, 4), 4);

   nir_def *l0 = nir_iadd(&b, nir_iadd(&b, s0, t[0]), nir_iadd(&b, t[1], t[2]));
   nir_def *l1 = nir_iadd(&b, nir_iadd(&b, t[3], t[4]), nir_iadd(&b, t[5], t[6]));
   nir_def *l2 =
      nir_iadd(&b, nir_iadd(&b, t[7], t[8]), nir_iadd(&b, t[9], nir_iadd(&b, t10, s1)));
   nir_def *left13 = nir_iadd(&b, nir_iadd(&b, l0, l1), l2);

   nir_def *root =
      nir_imadshl_agx(&b, left13, nir_imm_int(&b, 1), y, nir_imm_int(&b, 5));
   nir_intrinsic_instr *st =
      nir_store_global(&b, root, nir_imm_int64(&b, 0), .align_mul = 4);

   uint32_t vals[13] = {
      0x12345678u, /* x */
      0x00010001u, 0x00020003u, 0x00040005u, 0x00060007u, 0x00080009u,
      0x000a000bu, 0x000c000du, 0x000e000fu, 0x00100011u, 0x00120013u,
      0x00000077u, /* y */
      0x00140015u, /* t10 */
   };
   const uint32_t expected = eval_u32_nir(st->src[0].ssa, vals);

   EXPECT_FALSE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-over-budget result");

   const uint32_t actual = eval_u32_nir(st->src[0].ssa, vals);
   EXPECT_EQ(actual, expected);
   ralloc_free(b.shader);
}

/* End-to-end compile gating: agx_nir_opt_sink_past_loops runs on AGX3B compute
 * shaders and is disabled on AGX3C. */
TEST(SharedByteOffsets, SinkEpilogueGatedToAgx3b)
{
   auto build_shader = []() {
      nir_builder b = workgroup_shader("sink-past-loops-agx3b-only");
      nir_def *base = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *n = agx_test_load_preamble(&b, 1, 32, 4);
      nir_def *lid3 = nir_load_local_invocation_id(&b);
      nir_def *tid =
         nir_iadd(&b, nir_channel(&b, lid3, 0),
                  nir_ishl_imm(&b, nir_channel(&b, lid3, 1), 3));
      nir_def *byte_off = nir_u2u64(&b, nir_ishl_imm(&b, tid, 2));
      nir_def *a =
         nir_load_global(&b, 1, 32, nir_iadd(&b, base, byte_off), .align_mul = 4);
      nir_def *c = nir_load_global(
         &b, 1, 32, nir_iadd_imm(&b, nir_iadd(&b, base, byte_off), 256),
         .align_mul = 4);
      nir_def *ep_val = nir_imul(&b, a, c);

      nir_def *live[52];
      for (unsigned i = 0; i < 52; i++) {
         nir_def *addr = nir_iadd_imm(
            &b, nir_iadd(&b, base, byte_off), (i + 2) * 256);
         live[i] = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
      }

      nir_def *zero = nir_imm_int(&b, 0);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *pre = nir_loop_predecessor_block(loop);
      nir_phi_instr *idx_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(idx_phi, pre, zero);
      nir_phi_instr *acc_phi = create_scalar_phi(b.shader);
      nir_phi_instr_add_src(acc_phi, pre, zero);

      nir_def *acc = &acc_phi->def;
      for (unsigned i = 0; i < 52; i++)
         acc = nir_iadd(&b, acc, nir_ixor(&b, &idx_phi->def, live[i]));
      nir_def *next = nir_iadd_imm(&b, &idx_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, next, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_phi_instr_add_src(idx_phi, nir_loop_last_block(loop), next);
      nir_phi_instr_add_src(acc_phi, nir_loop_last_block(loop), acc);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &idx_phi->instr);
      nir_instr_insert(nir_before_block(nir_loop_first_block(loop)),
                       &acc_phi->instr);
      nir_pop_loop(&b, loop);

      nir_store_global(&b, nir_ixor(&b, acc, ep_val),
                       nir_iadd(&b, base, byte_off), .align_mul = 4);
      return b.shader;
   };

   auto block_has_imul = [](nir_block *block) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->op == nir_op_imul)
            return true;
      }
      return false;
   };

   nir_shader *s_3b = build_shader();
   agx_preprocess_nir_native(s_3b, AGX_CHIP_G16G);
   struct agx_shader_key k_3b = {};
   k_3b.dev.chip = AGX_CHIP_G16G;
   k_3b.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   k_3b.reserved_preamble = 16;
   k_3b.no_preamble = true;
   struct agx_shader_part out_3b = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_3b, &k_3b, &out_3b));
   nir_function_impl *impl_3b = nir_shader_get_entrypoint(s_3b);
   EXPECT_FALSE(block_has_imul(nir_start_block(impl_3b)));
   EXPECT_TRUE(block_has_imul(nir_impl_last_block(impl_3b)));
   free(out_3b.binary);
   ralloc_free(s_3b);

   nir_shader *s_3c = build_shader();
   agx_preprocess_nir_m5_chip(s_3c, AGX_CHIP_G17C);
   struct agx_shader_key k_3c = {};
   k_3c.dev.chip = AGX_CHIP_G17C;
   k_3c.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   k_3c.reserved_preamble = 16;
   k_3c.no_preamble = true;
   struct agx_shader_part out_3c = {};
   ASSERT_TRUE(agx_compile_shader_nir(s_3c, &k_3c, &out_3c));
   nir_function_impl *impl_3c = nir_shader_get_entrypoint(s_3c);
   EXPECT_TRUE(block_has_imul(nir_start_block(impl_3c)));
   EXPECT_FALSE(block_has_imul(nir_impl_last_block(impl_3c)));
   free(out_3c.binary);
   ralloc_free(s_3c);
}

static uint32_t
eval_u32_def(nir_def *def, const uint32_t push[3])
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return nir_instr_as_load_const(instr)->value[0].u32;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      EXPECT_EQ(intr->intrinsic, nir_intrinsic_load_push_constant);
      unsigned off = nir_src_as_uint(intr->src[0]) / 4;
      EXPECT_LT(off, 3u);
      return off < 3u ? push[off] : 0u;
   }
   EXPECT_EQ(instr->type, nir_instr_type_alu);
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   auto src = [&](unsigned i) { return eval_u32_def(alu->src[i].src.ssa, push); };
   switch (alu->op) {
   case nir_op_mov:
      return src(0);
   case nir_op_iand:
      return src(0) & src(1);
   case nir_op_ior:
      return src(0) | src(1);
   case nir_op_ishl:
      return src(0) << (src(1) & 31u);
   case nir_op_ushr:
      return src(0) >> (src(1) & 31u);
   case nir_op_iadd:
      return src(0) + src(1);
   case nir_op_imul:
      return src(0) * src(1);
   case nir_op_ult:
      return src(0) < src(1) ? 1u : 0u;
   case nir_op_bcsel:
      return src(0) ? src(1) : src(2);
   case nir_op_ubitfield_extract: {
      uint32_t v = src(0), o = src(1), w = src(2);
      EXPECT_LT(o, 32u);
      if (w == 0 || o >= 32u)
         return 0u;
      uint32_t mask = w >= 32u ? ~0u : ((1u << w) - 1u);
      return (v >> o) & mask;
   }
   case nir_op_imadshl_agx:
      return (src(0) * src(1)) + (src(2) << (src(3) & 31u));
   default:
      ADD_FAILURE() << "Unexpected ALU op " << nir_op_infos[alu->op].name;
      return 0u;
   }
}

/* Disjoint ior(a, b << k) (1 <= k <= 4) and ior(a, (x >> s) & mask) with a
 * proven non-wrapping shift fuse into imadshl_agx(a, 1, ..., k); overlapping
 * bits or an unbounded shift that could wrap across 32 bits stay untouched. */
TEST(SharedByteOffsets, BitfieldSlicesDisjointIorShlAndShiftedMask)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "disjoint-ior-shl-mask");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *y = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);

   /* Case 1: (x & 0x0f0f) | ((y & 0x0303) << 4) -> imadshl_agx */
   nir_def *lo = nir_iand_imm(&b, x, 0x0f0fu);
   nir_def *hi = nir_ishl_imm(&b, nir_iand_imm(&b, y, 0x0303u), 4);
   nir_def *r1 = nir_ior(&b, lo, hi);

   /* Case 2: ubfx(x, 0, 4) | ((y >> s_safe) & 0x30) where s_safe <= 26 */
   nir_def *s_base = nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, idx, 0, 2), 3);
   nir_def *s_safe = nir_bcsel(&b, nir_ult_imm(&b, idx, 4), s_base,
                               nir_iadd_imm(&b, s_base, 2));
   nir_def *a2 = nir_ubitfield_extract_imm(&b, x, 0, 4);
   nir_def *b2 = nir_iand_imm(&b, nir_ushr(&b, y, s_safe), 0x30u);
   nir_def *r2 = nir_ior(&b, a2, b2);

   /* Case 3 (negative): unbounded shift idx could be 28 -> must NOT fuse. */
   nir_def *a3 = nir_ubitfield_extract_imm(&b, x, 0, 4);
   nir_def *b3 = nir_iand_imm(&b, nir_ushr(&b, y, idx), 0x30u);
   nir_def *r3 = nir_ior(&b, a3, b3);

   /* Case 4 (negative): overlapping bit positions (bit 4) -> must NOT fuse. */
   nir_def *lo4 = nir_iand_imm(&b, x, 0x1fu);
   nir_def *hi4 = nir_ishl_imm(&b, nir_iand_imm(&b, y, 0x0fu), 4);
   nir_def *r4 = nir_ior(&b, lo4, hi4);

   nir_intrinsic_instr *st[4] = {
      nir_store_global(&b, r1, nir_imm_int64(&b, 0), .align_mul = 4),
      nir_store_global(&b, r2, nir_imm_int64(&b, 4), .align_mul = 4),
      nir_store_global(&b, r3, nir_imm_int64(&b, 8), .align_mul = 4),
      nir_store_global(&b, r4, nir_imm_int64(&b, 12), .align_mul = 4),
   };

   const uint32_t samples[][3] = {
      {0x12345678u, 0x9abcdef0u, 0u},
      {0xffffffffu, 0x5a5a5a5au, 3u},
      {0x0f0f0f0fu, 0xf0e1d2c3u, 7u},
      {0x87654321u, 0x01234567u, 28u},
   };
   uint32_t before[4][4];
   for (unsigned s = 0; s < 4; s++)
      for (unsigned k = 0; k < 4; k++)
         before[s][k] = eval_u32_def(st[k]->src[0].ssa, samples[s]);

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "disjoint-ior-shl-mask");

   for (unsigned s = 0; s < 4; s++)
      for (unsigned k = 0; k < 4; k++)
         EXPECT_EQ(eval_u32_def(st[k]->src[0].ssa, samples[s]), before[s][k]);

   unsigned iors = 0, imadshls = 0;
   nir_foreach_block(blk, b.impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         if (op == nir_op_ior)
            iors++;
         else if (op == nir_op_imadshl_agx)
            imadshls++;
      }
   }
   /* Cases 1 and 2 fused to imadshl_agx; Cases 3 and 4 kept their ior. */
   EXPECT_EQ(imadshls, 2u);
   EXPECT_EQ(iors, 2u);
   ralloc_free(b.shader);
}

/* Adjacent slice merging must run before disjoint ior -> imadshl_agx fusion so
 * an inner ior never hides terms from collect_add_or_terms(), and carry-free
 * imadshl_agx propagates known-zero bits so chained shifts still fuse. */
TEST(SharedByteOffsets, BitfieldSlicesMergeBeforeDisjointIorFusion)
{
   struct {
      const char *name;
      unsigned kind;
      unsigned expected_alus;
      unsigned expected_imadshls;
      unsigned expected_iors;
   } cases[] = {
      /* ((x & 3) | ((y & 3) << 4)) | (ubfe(x, 2, 2) << 2) -> (x & 15) + ((y & 3) << 4) */
      {"merge-then-fuse-slice", 0, 3u, 1u, 0u},
      /* ((x & 3) | ((y & 3) << 2)) | ((z & 3) << 4) -> two chained imadshl_agx */
      {"chained-disjoint-ior", 1, 5u, 2u, 0u},
      /* ((x & 15) | ((y & 15) << 4)) | (ubfe(x, 4, 4) << 8) -> inner fuses, outer keeps ior */
      {"inner-fuse-outer-shl8", 2, 6u, 1u, 1u},
      /* ((x & 3) | ((y & 0x0f0f) << 4)) | (ubfe(x, 2, 2) << 2) -> non-slice term still fuses */
      {"merge-then-fuse-nonslice", 3, 3u, 1u, 0u},
   };

   const uint32_t samples[][3] = {
      {0x12345678u, 0x9abcdef0u, 0x0fedcba9u},
      {0xffffffffu, 0x55555555u, 0xaaaaaaaau},
      {0x0000000du, 0x00000f0bu, 0x00000003u},
   };

   for (const auto &tc : cases) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                     "%s", tc.name);
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *y = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      nir_def *z = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);
      nir_def *res = NULL;

      if (tc.kind == 0) {
         nir_def *inner = nir_ior(&b, nir_iand_imm(&b, x, 3u),
                                  nir_ishl_imm(&b, nir_iand_imm(&b, y, 3u), 4));
         res = nir_ior(&b, inner,
                       nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, x, 2, 2), 2));
      } else if (tc.kind == 1) {
         nir_def *inner = nir_ior(&b, nir_iand_imm(&b, x, 3u),
                                  nir_ishl_imm(&b, nir_iand_imm(&b, y, 3u), 2));
         res = nir_ior(&b, inner,
                       nir_ishl_imm(&b, nir_iand_imm(&b, z, 3u), 4));
      } else if (tc.kind == 2) {
         nir_def *inner = nir_ior(&b, nir_iand_imm(&b, x, 15u),
                                  nir_ishl_imm(&b, nir_iand_imm(&b, y, 15u), 4));
         res = nir_ior(&b, inner,
                       nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, x, 4, 4), 8));
      } else {
         nir_def *inner = nir_ior(&b, nir_iand_imm(&b, x, 3u),
                                  nir_ishl_imm(&b, nir_iand_imm(&b, y, 0x0f0fu), 4));
         res = nir_ior(&b, inner,
                       nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, x, 2, 2), 2));
      }

      nir_intrinsic_instr *st =
         nir_store_global(&b, res, nir_imm_int64(&b, 0), .align_mul = 4);

      uint32_t before[3];
      for (unsigned s = 0; s < 3; s++)
         before[s] = eval_u32_def(st->src[0].ssa, samples[s]);

      EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader)) << tc.name;
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, tc.name);

      for (unsigned s = 0; s < 3; s++)
         EXPECT_EQ(eval_u32_def(st->src[0].ssa, samples[s]), before[s]) << tc.name;

      unsigned alus = 0, iors = 0, imadshls = 0;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            alus++;
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op == nir_op_ior)
               iors++;
            else if (op == nir_op_imadshl_agx)
               imadshls++;
         }
      }
      EXPECT_EQ(alus, tc.expected_alus) << tc.name;
      EXPECT_EQ(imadshls, tc.expected_imadshls) << tc.name;
      EXPECT_EQ(iors, tc.expected_iors) << tc.name;
      ralloc_free(b.shader);
   }
}

/* Every implementation numbers its SSA defs from zero, so range bounds must not
 * be carried from the main shader into the preamble (or back). Both bodies
 * below are numbered alike and differ only in how tightly idx is bounded. */
TEST(SharedByteOffsets, BitfieldSlicesRangesPerImpl)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bitfield-slices-per-impl");
   nir_function *fn = nir_function_create(b.shader, "preamble");
   fn->is_preamble = true;
   nir_builder p = nir_builder_at(nir_before_impl(nir_function_impl_create(fn)));

   struct body {
      nir_intrinsic_instr *wrap, *mask;
   };
   auto build = [](nir_builder *pb, uint32_t wrap_mask, uint32_t shift_mask) {
      nir_builder &b = *pb;
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *y = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
      nir_def *idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);

      /* ushr(ishl(v, 12), 4) -> ishl(v, 8) only when v << 12 cannot wrap. */
      nir_def *v = nir_iand_imm(&b, idx, wrap_mask);
      nir_def *wrap = nir_ushr_imm(&b, nir_ishl_imm(&b, v, 12), 4);

      /* The extract at s + 4 is only in range when s <= 26. */
      nir_def *s = nir_iand_imm(&b, idx, shift_mask);
      nir_def *mask = nir_ior(&b, nir_ubitfield_extract_imm(&b, x, 0, 4),
                              nir_iand_imm(&b, nir_ushr(&b, y, s), 0x30u));
      return body{
         nir_store_global(&b, wrap, nir_imm_int64(&b, 0), .align_mul = 4),
         nir_store_global(&b, mask, nir_imm_int64(&b, 4), .align_mul = 4),
      };
   };

   const body main = build(&b, 0xffu, 7u);
   const body preamble = build(&p, 0x0fffffffu, 31u);
   nir_foreach_function_impl(impl, b.shader)
      nir_index_ssa_defs(impl);

   const uint32_t push[3] = {0x12345678u, 0xffffffffu, 0xffffffffu};
   const uint32_t before[4] = {
      eval_u32_def(main.wrap->src[0].ssa, push),
      eval_u32_def(main.mask->src[0].ssa, push),
      eval_u32_def(preamble.wrap->src[0].ssa, push),
      eval_u32_def(preamble.mask->src[0].ssa, push),
   };

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "bitfield-slices-per-impl");

   /* eval_u32_def() also rejects an extract offset that reaches 32. */
   EXPECT_EQ(eval_u32_def(main.wrap->src[0].ssa, push), before[0]);
   EXPECT_EQ(eval_u32_def(main.mask->src[0].ssa, push), before[1]);
   EXPECT_EQ(eval_u32_def(preamble.wrap->src[0].ssa, push), before[2]);
   EXPECT_EQ(eval_u32_def(preamble.mask->src[0].ssa, push), before[3]);

   /* The main body still fuses; the preamble keeps its shift and its ior. */
   EXPECT_EQ(nir_def_as_alu(main.mask->src[0].ssa)->op, nir_op_imadshl_agx);
   EXPECT_EQ(nir_def_as_alu(preamble.mask->src[0].ssa)->op, nir_op_ior);
   ralloc_free(b.shader);
}

/* Overlaps that only show up through a carry or through a masked shift: both
 * must keep their ior. */
TEST(SharedByteOffsets, BitfieldSlicesDisjointIorOverlap)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "bitfield-slices-overlap");
   nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *y = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4), .range = 4);
   nir_def *z = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 8), .range = 4);

   /* 3 + (3 << 1) carries into bit 3, which neither part of the sum sets. */
   nir_def *sum =
      nir_imadshl_agx(&b, nir_iand_imm(&b, x, 3u), nir_imm_int(&b, 1),
                      nir_iand_imm(&b, y, 3u), nir_imm_int(&b, 1));
   nir_def *carry =
      nir_ior(&b, sum, nir_ishl_imm(&b, nir_iand_imm(&b, z, 1u), 3));

   /* The shift is bounded, but both operands can set bit 4. */
   nir_def *shifted = nir_ushr(&b, y, nir_iand_imm(&b, z, 7u));
   nir_def *masked =
      nir_ior(&b, nir_iand_imm(&b, x, 0x1fu), nir_iand_imm(&b, shifted, 0x30u));

   nir_intrinsic_instr *st[2] = {
      nir_store_global(&b, carry, nir_imm_int64(&b, 0), .align_mul = 4),
      nir_store_global(&b, masked, nir_imm_int64(&b, 4), .align_mul = 4),
   };

   const uint32_t push[3] = {0x13u, 0x23u, 1u};
   EXPECT_EQ(eval_u32_def(st[0]->src[0].ssa, push), 9u);
   EXPECT_EQ(eval_u32_def(st[1]->src[0].ssa, push), 0x13u);

   EXPECT_FALSE(agx_nir_opt_bitfield_slices(b.shader));
   nir_validate_shader(b.shader, "bitfield-slices-overlap");

   EXPECT_EQ(eval_u32_def(st[0]->src[0].ssa, push), 9u);
   EXPECT_EQ(eval_u32_def(st[1]->src[0].ssa, push), 0x13u);
   EXPECT_EQ(nir_def_as_alu(st[0]->src[0].ssa)->op, nir_op_ior);
   EXPECT_EQ(nir_def_as_alu(st[1]->src[0].ssa)->op, nir_op_ior);
   ralloc_free(b.shader);
}

/* When agx_nir_opt_shared_byte_offsets() runs after LICM and
 * agx_nir_opt_bitfield_slices(), newly-bounded hoisted offsets must be
 * rewritten at the original u2u16 location rather than sunk into the loop. */
TEST(SharedByteOffsets, PreservesHoistedOffsetAcrossBitfieldSlices)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "preserve-hoisted-shared");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16384;

   nir_def *id = nir_load_local_invocation_id(&b);
   nir_def *tid = nir_channel(&b, id, 0);
   nir_def *lane = nir_iand_imm(&b, tid, 1u);
   nir_def *hi =
      nir_imadshl_agx(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 1), lane,
                      nir_imm_int(&b, 3));
   nir_def *lo = nir_ushr_imm(&b, nir_iand_imm(&b, tid, 8u), 1);
   nir_def *disjoint = nir_ior(&b, hi, lo);

   nir_def *t1 = nir_imul_imm(&b, nir_iand_imm(&b, tid, 7u), 40u);
   nir_def *t2 = nir_imul_imm(&b, nir_iand_imm(&b, tid, 1u), 1280u);
   nir_def *sum0 = nir_iadd(&b, nir_iadd(&b, disjoint, t2), t1);
   nir_def *u0 = nir_u2u16(&b, sum0);
   nir_def *u1 = nir_u2u16(&b, nir_iadd_imm(&b, sum0, 0x280u));
   nir_def *u2 = nir_u2u16(&b, nir_iadd_imm(&b, sum0, 4u));
   nir_block *preheader = nir_def_instr(u0)->block;

   nir_loop *loop = nir_push_loop(&b);
   nir_def *v0 = nir_load_shared(&b, 4, 16, u0, .base = 0, .align_mul = 8);
   nir_def *v1 = nir_load_shared(&b, 4, 16, u0, .base = 80, .align_mul = 8);
   nir_def *v2 = nir_load_shared(&b, 4, 16, u1, .base = 0, .align_mul = 8);
   nir_def *v3 = nir_load_shared(&b, 4, 16, u1, .base = 80, .align_mul = 8);
   nir_def *v4 = nir_load_shared(&b, 4, 16, u2, .base = 0, .align_mul = 8);
   nir_def *acc = nir_iadd(&b, nir_iadd(&b, v0, v1),
                           nir_iadd(&b, nir_iadd(&b, v2, v3), v4));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0), .align_mul = 8);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *loads[5] = {
      nir_def_as_intrinsic(v0),
      nir_def_as_intrinsic(v1),
      nir_def_as_intrinsic(v2),
      nir_def_as_intrinsic(v3),
      nir_def_as_intrinsic(v4),
   };

   EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_cse(b.shader);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "preserve-hoisted-shared");

   /* The +4 element offset on v4 folds into .base (+8 bytes for 16-bit). */
   EXPECT_EQ(nir_intrinsic_base(loads[4]), 8u);

   /* Every rewritten u2u16 and its 32-bit address arithmetic stays hoisted in
    * the preheader instead of being re-emitted inside the loop body. */
   for (unsigned i = 0; i < ARRAY_SIZE(loads); ++i) {
      nir_def *off = nir_get_io_offset_src(loads[i])->ssa;
      ASSERT_TRUE(nir_def_is_alu(off));
      EXPECT_EQ(nir_def_instr(off)->block, preheader) << "load " << i;
      nir_def *wide = nir_def_as_alu(off)->src[0].src.ssa;
      EXPECT_EQ(nir_def_instr(wide)->block, preheader) << "load " << i;
   }
   ralloc_free(b.shader);
}

/* fold_shifted_byte_offset() must likewise keep a hoisted u2u16 in its
 * original pre-loop block when folding a constant byte addend into .base. */
TEST(SharedByteOffsets, ShiftedByteOffsetPreservesHoistedDef)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                  "preserve-hoisted-shifted");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16384;

   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *var = nir_ishl_imm(&b, nir_iand_imm(&b, tid, 0x3fu), 2);
   nir_def *shifted = nir_ushr_imm(&b, nir_iadd_imm(&b, var, 16u), 2);
   nir_def *u = nir_u2u16(&b, shifted);
   nir_block *preheader = nir_def_instr(u)->block;

   nir_loop *loop = nir_push_loop(&b);
   nir_def *v = nir_load_shared(&b, 1, 32, u, .base = 0, .align_mul = 4);
   nir_store_global(&b, v, nir_imm_int64(&b, 0), .align_mul = 4);
   nir_jump(&b, nir_jump_break);
   nir_pop_loop(&b, loop);

   nir_intrinsic_instr *load = nir_def_as_intrinsic(v);

   EXPECT_TRUE(agx_nir_opt_shared_byte_offsets(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "preserve-hoisted-shifted");

   EXPECT_EQ(nir_intrinsic_base(load), 16u);
   nir_def *off = nir_get_io_offset_src(load)->ssa;
   ASSERT_TRUE(nir_def_is_alu(off));
   EXPECT_EQ(nir_def_instr(off)->block, preheader);
   nir_def *idx = nir_def_as_alu(off)->src[0].src.ssa;
   EXPECT_EQ(nir_def_instr(idx)->block, preheader);
   ralloc_free(b.shader);
}

/* Byte-aligned shifts of a shared masked word that feed byte-to-float lowering
 * must stay ushr(masked_word, k) so u2f32 byte unpack and AGX3 normflt
 * byte-pair fusion can pair all four lanes of the masked word. Single-use
 * masks and non-float integer consumers still fold to ubitfield_extract. */
TEST(SharedByteOffsets, BitfieldSlicesPreservesSharedByteToFloat)
{
   /* 1. Shared masked word feeding u2f32 on byte 3 (k=24), iand+u2f32 on
    *    byte 2 (k=16), and u2u8+u2f32 on byte 1 (k=8): none of the byte-to-
    *    float shifts may bypass the shared iand. */
   {
      nir_builder b = workgroup_shader("bitfield-slices-shared-u2f");
      nir_def *x =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *y = nir_iand_imm(&b, x, 0x0f0f0f0fu);
      nir_def *b0 = nir_u2f32(&b, nir_iand_imm(&b, y, 0xffu));
      nir_def *b1 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, y, 8)));
      nir_def *b2 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, y, 16), 0xffu));
      nir_def *b3 = nir_u2f32(&b, nir_ushr_imm(&b, y, 24));
      nir_def *sum = nir_fadd(&b, nir_fadd(&b, b0, b1), nir_fadd(&b, b2, b3));
      nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

      agx_nir_opt_bitfield_slices(b.shader);
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bitfield-slices-shared-u2f");

      /* Byte 3 (k=24) must remain ushr(y, 24) rather than ubfx(x, 24, 4). */
      nir_alu_instr *b3_conv = nir_def_as_alu(b3);
      nir_alu_instr *b3_src = nir_def_as_alu(b3_conv->src[0].src.ssa);
      EXPECT_EQ(b3_src->op, nir_op_ushr);
      EXPECT_EQ(b3_src->src[0].src.ssa, y);
      ralloc_free(b.shader);
   }

   /* 2. Single-use masked word feeding u2f32(ushr(iand(x, 0x0f000000), 24))
    *    has no sibling byte lanes and still folds to ubitfield_extract. */
   {
      nir_builder b = workgroup_shader("bitfield-slices-single-u2f");
      nir_def *x =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *y = nir_iand_imm(&b, x, 0x0f000000u);
      nir_def *b3 = nir_u2f32(&b, nir_ushr_imm(&b, y, 24));
      nir_store_global(&b, b3, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bitfield-slices-single-u2f");

      nir_alu_instr *b3_conv = nir_def_as_alu(b3);
      nir_alu_instr *b3_src = nir_def_as_alu(b3_conv->src[0].src.ssa);
      EXPECT_EQ(b3_src->op, nir_op_ubitfield_extract);
      ralloc_free(b.shader);
   }

   /* 3. Multi-use masked word whose k=24 shift feeds integer arithmetic (not
    *    byte-to-float) still folds to ubitfield_extract. */
   {
      nir_builder b = workgroup_shader("bitfield-slices-shared-int");
      nir_def *x =
         nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      nir_def *y = nir_iand_imm(&b, x, 0x0f0f0f0fu);
      nir_def *lo = nir_iand_imm(&b, y, 0xffu);
      nir_def *hi = nir_ushr_imm(&b, y, 24);
      nir_def *sum = nir_iadd(&b, lo, hi);
      nir_store_global(&b, sum, nir_imm_int64(&b, 0), .align_mul = 4);

      EXPECT_TRUE(agx_nir_opt_bitfield_slices(b.shader));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "bitfield-slices-shared-int");

      unsigned ubfx = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_ubitfield_extract)
               ubfx++;
         }
      }
      EXPECT_EQ(ubfx, 1u);
      ralloc_free(b.shader);
   }
}

/* End-to-end AGX3C compile: unpacking all four masked bytes of a 32-bit word
 * to floats must keep byte 3 paired with byte 2 through normflt with zero
 * IC-pipe bitfield extracts. */
TEST(SharedByteOffsets, BitfieldSlicesPreservesNormfltBytePair)
{
   nir_builder b = workgroup_shader("bitfield-slices-normflt-pair");
   nir_def *lid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *in_base = nir_load_preamble(&b, 1, 64, .base = 0);
   nir_def *out_base = nir_load_preamble(&b, 1, 64, .base = 4);
   nir_def *w_base = nir_load_preamble(&b, 1, 64, .base = 8);
   nir_def *off = nir_u2u64(&b, lid);
   nir_def *q = nir_load_global(&b, 1, 32, nir_iadd(&b, in_base, off), .align_mul = 4);
   nir_def *w = nir_load_global(&b, 4, 32, nir_iadd(&b, w_base, off), .align_mul = 16);

   nir_def *qm = nir_iand_imm(&b, q, 0x0f0f0f0fu);
   nir_def *f0 = nir_u2f32(&b, nir_u2u8(&b, qm));
   nir_def *f1 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, qm, 8)));
   nir_def *f2 = nir_u2f32(&b, nir_u2u8(&b, nir_ushr_imm(&b, qm, 16)));
   nir_def *f3 = nir_u2f32(&b, nir_ushr_imm(&b, qm, 24));

   nir_def *acc = nir_fmul(&b, f0, nir_channel(&b, w, 0));
   acc = nir_ffma(&b, f1, nir_channel(&b, w, 1), acc);
   acc = nir_ffma(&b, f2, nir_channel(&b, w, 2), acc);
   acc = nir_ffma(&b, f3, nir_channel(&b, w, 3), acc);
   nir_store_global(&b, acc, nir_iadd(&b, out_base, off), .align_mul = 4);

   agx_preprocess_nir_m5_chip(b.shader, AGX_CHIP_G17C);
   struct agx_shader_key key = {};
   key.dev.chip = AGX_CHIP_G17C;
   key.dev.encoding = agx_chip_isa_encoding(AGX_CHIP_G17C);
   key.reserved_preamble = 12;
   key.no_preamble = true;
   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_EQ(part.info.stats.ic, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}
