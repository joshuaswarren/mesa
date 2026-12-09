/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}

namespace {

enum target_kind {
   QUAD_PERM_B1,   /* DPP quad_perm [1,0,3,2]: (l & ~3) | ubfe(0xb1, 2(l & 3), 2) */
   XOR_2,          /* l ^ 2 */
   QUAD_LANE_3,    /* (l & ~3) | 3 */
   IDENTITY,       /* l */
   XOR_4,          /* l ^ 4: not a quad operation, a native shuffle_xor */
   UNIFORM,        /* ufind_msb(ballot(true)) */
   LOADED,         /* an index read from memory */
   BROADCAST_LANE, /* read_invocation(loaded, l): a per-lane broadcast index */
};

/* store(shuffle(data, target)) */
nir_shader *
shuffle_shader(target_kind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shuffle");
   nir_def *addr = nir_imm_int64(&b, 0x100000000000ull);
   nir_def *data = nir_load_global(&b, 1, 32, addr);
   nir_def *l = nir_load_subgroup_invocation(&b);
   nir_def *t;
   switch (kind) {
   case QUAD_PERM_B1:
      t = nir_ior(&b, nir_iand_imm(&b, l, ~3u),
                  nir_ubitfield_extract(&b, nir_imm_int(&b, 0xb1),
                                        nir_imul_imm(&b, nir_iand_imm(&b, l, 3), 2),
                                        nir_imm_int(&b, 2)));
      break;
   case XOR_2: t = nir_ixor(&b, l, nir_imm_int(&b, 2)); break;
   case QUAD_LANE_3: t = nir_ior_imm(&b, nir_iand_imm(&b, l, ~3u), 3); break;
   case IDENTITY: t = l; break;
   case XOR_4: t = nir_ixor(&b, l, nir_imm_int(&b, 4)); break;
   case UNIFORM: t = nir_ufind_msb(&b, nir_ballot(&b, 1, 32, nir_imm_true(&b))); break;
   case BROADCAST_LANE:
      t = nir_read_invocation(&b, nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4)), l);
      break;
   default: t = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, 4)); break;
   }
   nir_store_global(&b, nir_shuffle(&b, data, t), addr);
   return b.shader;
}

unsigned
count(nir_shader *s, nir_intrinsic_op op)
{
   unsigned n = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         n += instr->type == nir_instr_type_intrinsic &&
              nir_instr_as_intrinsic(instr)->intrinsic == op;
      }
   }
   return n;
}

nir_shader *
lowered(target_kind kind)
{
   nir_shader *s = shuffle_shader(kind);
   agx_nir_lower_subgroups_g17p(s);
   nir_opt_dce(s);
   nir_validate_shader(s, "after subgroup lowering");
   EXPECT_EQ(count(s, nir_intrinsic_shuffle), 0u);
   return s;
}

} // namespace

TEST(LaneFunctionShuffle, QuadPermutationsBecomeQuadOperations)
{
   nir_shader *s = lowered(QUAD_PERM_B1);
   EXPECT_EQ(count(s, nir_intrinsic_quad_swap_horizontal), 1u);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);

   s = lowered(QUAD_LANE_3);
   EXPECT_EQ(count(s, nir_intrinsic_quad_broadcast), 1u);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);

   s = lowered(IDENTITY);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
   ralloc_free(s);
}

/* G17P compute has a native shuffle_xor, which takes every constant XOR
 * before the quad lowering does. */
TEST(LaneFunctionShuffle, XorBecomesNativeShuffleXor)
{
   for (target_kind kind : {XOR_2, XOR_4}) {
      nir_shader *s = lowered(kind);
      EXPECT_EQ(count(s, nir_intrinsic_shuffle_xor), 1u);
      EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 0u);
      ralloc_free(s);
   }
}

TEST(LaneFunctionShuffle, UniformIndexReadsOneInvocation)
{
   nir_shader *s = lowered(UNIFORM);
   EXPECT_EQ(count(s, nir_intrinsic_read_invocation), 1u);
   ralloc_free(s);
}

TEST(LaneFunctionShuffle, OtherIndicesKeepThePerQuadReads)
{
   for (target_kind kind : {LOADED, BROADCAST_LANE}) {
      nir_shader *s = lowered(kind);
      EXPECT_EQ(count(s, nir_intrinsic_read_invocation),
                kind == BROADCAST_LANE ? 5u : 4u);
      EXPECT_EQ(count(s, nir_intrinsic_quad_swap_horizontal) +
                   count(s, nir_intrinsic_quad_broadcast),
                0u);
      ralloc_free(s);
   }
}
