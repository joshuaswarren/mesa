/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx3_copy_core.h"
#include "agx_test.h"

/* A phi reading the uniform file becomes a move from it on that edge. On G17P
 * the 16-bit uniform copy names only the lower 128 halves, so the phi must be
 * allocated there even when its other source sits above them. */

namespace {

/* entry -> {then, else} -> merge, with `live` 32-bit values live throughout and
 * a phi of `size` taking a uniform from `then`. The phi's other source is
 * defined in `else` after values that are dead by the merge, so it sits just
 * above the lower 128 halves while they are free again for the phi. Returns
 * the program. */
agx_context *
diamond(void *mem, agx_shader_key *key, enum agx_size size, unsigned live)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G17P;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then = agx_test_block(b->shader);
   agx_block *els = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then);
   agx_block_add_successor(entry, els);
   agx_block_add_successor(then, merge);
   agx_block_add_successor(els, merge);

   b->cursor = agx_after_block(entry);
   agx_index values[96];
   assert(live <= ARRAY_SIZE(values));
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   for (unsigned i = 0; i < live; ++i)
      values[i] = agx_iadd(b, seed, agx_immediate(i + 1), 0);

   b->cursor = agx_after_block(els);
   agx_index scratch[4];
   for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
      scratch[i] = agx_mov_imm(b, 32, 0x2000 + i);
   /* And the free half beside the reserved r0l. */
   agx_index scratch16 = agx_mov_imm(b, 16, 0x30);
   agx_index other = agx_mov_imm(b, agx_size_align_16(size) * 16, 7);
   for (unsigned i = 0; i < ARRAY_SIZE(scratch); ++i)
      agx_unit_test(b, scratch[i]);
   agx_unit_test(b, scratch16);

   b->cursor = agx_after_block(merge);
   agx_index phi = agx_temp(b->shader, size);
   agx_instr *I = agx_phi_to(b, phi, 2);
   I->src[0] = agx_uniform(40, size);
   I->src[1] = other;
   agx_unit_test(b, phi);
   for (unsigned i = 0; i < live; ++i)
      agx_unit_test(b, values[i]);

   return b->shader;
}

/* The highest destination of a move from the uniform file, or -1. */
int
highest_uniform_move(agx_context *ctx, enum agx_size size)
{
   int highest = -1;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM &&
          I->dest[0].size == size)
         highest = MAX2(highest, (int)I->dest[0].value);
   }
   return highest;
}

/* entry -> header <-> latch, header -> exit, with a 2-way 32-bit phi swap
 * cycle (pa <-> pb) on the back-edge, `live` additional live-through 32-bit
 * values, and optionally a dead 32-bit value allocated and killed inside latch.
 */
agx_context *
phi_swap_loop(void *mem, agx_shader_key *key, unsigned live,
              bool with_dead_pair, agx_block **latch_out)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G17P;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(header, exit);

   b->cursor = agx_after_block(entry);
   agx_index a0 = agx_mov_imm(b, 32, 0x1111);
   agx_index b0 = agx_mov_imm(b, 32, 0x2222);
   agx_index values[96];
   assert(live <= ARRAY_SIZE(values));
   for (unsigned i = 0; i < live; ++i)
      values[i] = agx_mov_imm(b, 32, 0x1000 + i);

   b->cursor = agx_after_block(header);
   agx_index pa = agx_temp(b->shader, AGX_SIZE_32);
   agx_index pb = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_a = agx_phi_to(b, pa, 2);
   agx_instr *phi_b = agx_phi_to(b, pb, 2);
   phi_a->src[0] = a0;
   phi_a->src[1] = pb;
   phi_b->src[0] = b0;
   phi_b->src[1] = pa;
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);

   b->cursor = agx_after_block(latch);
   if (with_dead_pair) {
      /* Must depend on loop-varying values so agx_ra() does not hoist it to
       * entry and make it live-out across the back-edge. */
      agx_index dead = agx_iadd(b, pa, pb, 0);
      agx_unit_test(b, dead);
   }

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);
   for (unsigned i = 0; i < live; ++i)
      agx_unit_test(b, values[i]);

   *latch_out = latch;
   return b->shader;
}

unsigned
count_swaps(agx_context *ctx)
{
   unsigned n = 0;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_SWAP)
         n++;
   }
   return n;
}

} // namespace

TEST(RAUniformPhi, HalfPhiFromUniformStaysLow)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_context *ctx = diamond(mem, &key, AGX_SIZE_16, 60);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);

   const int dest = highest_uniform_move(ctx, AGX_SIZE_16);
   ASSERT_GE(dest, 0) << "the phi's edge copy";
   EXPECT_LT(dest, (int)AGX3_COPY_REG16_DEST_HALVES);
   ralloc_free(mem);
}

/* G17P's 32-bit uniform copy names every register, so such a phi keeps the
 * whole file. */
TEST(RAUniformPhi, WordPhiFromUniformMayUseTheUpperFile)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_context *ctx = diamond(mem, &key, AGX_SIZE_32, 60);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);

   const int dest = highest_uniform_move(ctx, AGX_SIZE_32);
   ASSERT_GE(dest, 0) << "the phi's edge copy";
   EXPECT_GE(dest, (int)AGX3_COPY_REG16_DEST_HALVES);
   ralloc_free(mem);
}

/* On AGX3B, a dead register pair within ctx->max_reg breaks a phi parallel-copy
 * swap cycle with 3 MOVs instead of an XOR-lowered SWAP without increasing the
 * shader's register count. */
TEST(RAUniformPhi, Agx3bPhiCycleUsesDeadPairTemp)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_block *latch = NULL;
   agx_context *ctx = phi_swap_loop(mem, &key, 0, true, &latch);

   agx_ra(ctx);
   ASSERT_FALSE(ctx->ra_failed);
   EXPECT_EQ(count_swaps(ctx), 0u);
   EXPECT_EQ(ctx->max_reg, 7u);

   unsigned latch_reg_movs = 0;
   agx_foreach_instr_in_block(latch, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
          I->src[0].type == AGX_INDEX_REGISTER) {
         EXPECT_LE(I->dest[0].value + 1u, ctx->max_reg);
         latch_reg_movs++;
      }
   }
   EXPECT_EQ(latch_reg_movs, 3u);
   ralloc_free(mem);
}

/* Without a dead pair inside ctx->max_reg, AGX3B falls back to SWAP rather than
 * raising the register count; when the only dead pair lies above half 128 on
 * the 192-half AGX3B file, it is still found and used in-bounds. */
TEST(RAUniformPhi, Agx3bPhiCycleHighDeadPairAndNoDeadPairFallback)
{
   /* No dead pair: keep SWAP and do not grow ctx->max_reg. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_block *latch = NULL;
      agx_context *ctx = phi_swap_loop(mem, &key, 0, false, &latch);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(count_swaps(ctx), 1u);
      EXPECT_EQ(ctx->max_reg, 5u);
      ralloc_free(mem);
   }

   /* All pairs below 128 are live; the only dead pair is >= 128 and < 192. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key;
      agx_block *latch = NULL;
      agx_context *ctx = phi_swap_loop(mem, &key, 62, true, &latch);

      agx_ra(ctx);
      ASSERT_FALSE(ctx->ra_failed);
      EXPECT_EQ(count_swaps(ctx), 0u);
      EXPECT_LT(ctx->max_reg, (unsigned)AGX3B_NUM_REGS);

      unsigned latch_reg_movs = 0;
      int highest_dest = -1;
      agx_foreach_instr_in_block(latch, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].type == AGX_INDEX_REGISTER &&
             I->src[0].type == AGX_INDEX_REGISTER) {
            EXPECT_LE(I->dest[0].value + 1u, ctx->max_reg);
            highest_dest = MAX2(highest_dest, (int)I->dest[0].value);
            latch_reg_movs++;
         }
      }
      EXPECT_GE(latch_reg_movs, 3u);
      EXPECT_GE(highest_dest, (int)AGX3_COPY_REG16_DEST_HALVES);
      ralloc_free(mem);
   }
}

/* A 64-bit live-out occupies 4 consecutive half-registers, though
 * reg_to_ssa_out only records its base half. Ensure the dead-pair temp scan
 * accounts for full ncomps and never clobbers its upper 32-bit half. */
TEST(RAUniformPhi, Agx3bPhiCyclePreservesLiveOut64BitUpperHalf)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(header, exit);

   b->cursor = agx_after_block(entry);
   agx_index live64 = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index a0 = agx_mov_imm(b, 32, 0x1111);
   agx_index b0 = agx_mov_imm(b, 32, 0x2222);

   b->cursor = agx_after_block(header);
   agx_index pa = agx_temp(b->shader, AGX_SIZE_32);
   agx_index pb = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi_a = agx_phi_to(b, pa, 2);
   agx_instr *phi_b = agx_phi_to(b, pb, 2);
   phi_a->src[0] = a0;
   phi_a->src[1] = pb;
   phi_b->src[0] = b0;
   phi_b->src[1] = pa;
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, pa);
   agx_unit_test(b, pb);
   agx_unit_test(b, live64);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_EQ(count_swaps(b->shader), 1u);
   EXPECT_EQ(b->shader->max_reg, 9u);
   ralloc_free(mem);
}

/* A spilled (RA_MEM) phi with one direct GPR source and one memory source
 * should still claim the memory source's scratch slot in the source-agreement
 * pre-pass before an earlier disagreeing phi steals it and forces an extra
 * memory-to-memory copy. */
TEST(RAUniformPhi, SpilledPhiAgreementIgnoresDirectGprSource)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);

   b->cursor = agx_after_block(entry);
   agx_index g0 = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index g1 = agx_preload(b, agx_register(10, AGX_SIZE_32));
   agx_index m0 = agx_temp(b->shader, AGX_SIZE_32);
   m0.memory = true;
   agx_index m1 = agx_temp(b->shader, AGX_SIZE_32);
   m1.memory = true;
   agx_mov_to(b, m0, g0);
   agx_mov_to(b, m1, g1);

   b->cursor = agx_after_block(then_blk);
   agx_index g_then = agx_mov_imm(b, 32, 0x1234);

   b->cursor = agx_after_block(merge);
   agx_index ma = agx_temp(b->shader, AGX_SIZE_32);
   ma.memory = true;
   agx_index mb = agx_temp(b->shader, AGX_SIZE_32);
   mb.memory = true;
   /* Earlier disagreeing phi wants m0 or m1; later phi has direct GPR + m0. */
   agx_instr *phi_a = agx_phi_to(b, ma, 2);
   phi_a->src[0] = m0;
   phi_a->src[1] = m1;
   agx_instr *phi_b = agx_phi_to(b, mb, 2);
   phi_b->src[0] = g_then;
   phi_b->src[1] = m0;

   agx_index out_a = agx_temp(b->shader, AGX_SIZE_32);
   agx_index out_b = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, out_a, ma);
   agx_mov_to(b, out_b, mb);
   agx_unit_test(b, out_a);
   agx_unit_test(b, out_b);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);

   /* With source-agreement pre-pass ignoring g_then, mb claims m0's slot and
    * ma takes m1's slot, so else_blk needs zero memory-to-memory copies. */
   unsigned else_stack_loads = 0;
   agx_foreach_instr_in_block(else_blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_REGISTER &&
          I->src[0].memory)
         else_stack_loads++;
   }
   EXPECT_EQ(else_stack_loads, 0u);
   ralloc_free(mem);
}
