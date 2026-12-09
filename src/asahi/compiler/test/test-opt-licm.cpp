/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <chrono>
#include <vector>
#include <gtest/gtest.h>
#include "agx_debug.h"
#include "agx_test.h"

/* Loop-invariant motion of late-materialized operands (agx_opt_licm). */

namespace {

struct Loop {
   void *mem;
   agx_builder *b;
   agx_shader_key key;
   agx_block *entry, *body, *exit;

   Loop()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
      entry = agx_start_block(b->shader);
      body = agx_test_block(b->shader);
      exit = agx_test_block(b->shader);
      body->loop_header = true;
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, body);
      agx_block_add_successor(body, exit);
   }

   ~Loop() { ralloc_free(mem); }
};

unsigned
count(agx_block *block, enum agx_opcode op)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I)
      n += I->op == op;
   return n;
}

/* Four values live at once before the loop: the shader's peak. */
agx_index
busy_preheader(agx_builder *b)
{
   agx_index p = agx_mov_imm(b, 32, 1), q = agx_mov_imm(b, 32, 2);
   agx_index r = agx_mov_imm(b, 32, 3), s = agx_mov_imm(b, 32, 4);
   return agx_iadd(b, agx_iadd(b, p, q, 0), agx_iadd(b, r, s, 0), 0);
}

/* As register allocation calls it: bounded by the demand before and, unless
 * given a smaller file, by the registers of that demand's occupancy step. */
bool
licm(agx_context *ctx, unsigned file_regs = 0)
{
   agx_compute_liveness(ctx);
   unsigned demand = agx_calc_register_demand(ctx, false);
   if (!file_regs)
      file_regs = agx_occupancy_for_register_count(demand).max_registers;
   return agx_opt_licm(ctx, demand, file_regs);
}

} // namespace

/* Without a static register split (AGX3B/AGX3C), loop-invariant motion may
 * use the halves below the next file alignment boundary and no more: the
 * assignment file is sized from the aligned demand. */
TEST(OptLicm, DemandBoundStopsAtTheAlignedFile)
{
   Loop l;
   agx_builder *b = l.b;
   l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->cursor = agx_after_block(l.entry);
   agx_index w = busy_preheader(b);
   b->cursor = agx_after_block(l.body);
   agx_index out = agx_iadd(b, agx_mov_imm(b, 32, 0x1234), w, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, out);

   /* 32-bit values only: the file aligns to 8 halves. */
   EXPECT_EQ(agx_licm_demand_bound(b->shader, 21, 256), 24u);
   EXPECT_EQ(agx_licm_demand_bound(b->shader, 24, 256), 24u);
   EXPECT_EQ(agx_licm_demand_bound(b->shader, 250, 248), 248u);
}

/* With a static register split the bound is the demand itself, so hoisting
 * keeps the occupancy step. */
TEST(OptLicm, DemandBoundKeepsStaticSplitDemand)
{
   Loop l;
   agx_builder *b = l.b;
   l.key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   b->cursor = agx_after_block(l.entry);
   agx_index w = busy_preheader(b);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, w);

   EXPECT_EQ(agx_licm_demand_bound(b->shader, 21, 256), 21u);
   EXPECT_EQ(agx_licm_demand_bound(b->shader, 24, 256), 24u);
}

/* Two equal immediates materialized in the loop become one definition in the
 * preheader, and every use reads it. */
TEST(OptLicm, HoistsAndMergesLoopImmediates)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.entry);
   agx_index w = busy_preheader(b);
   b->cursor = agx_after_block(l.body);
   agx_index k1 = agx_mov_imm(b, 32, 0x1234);
   agx_instr *use1 = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), k1, w, 0);
   agx_index k2 = agx_mov_imm(b, 32, 0x1234);
   agx_instr *use2 = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), k2, w, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, use1->dest[0]);
   agx_unit_test(b, use2->dest[0]);

   EXPECT_TRUE(licm(b->shader, 64));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 0u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV_IMM), 5u);
   EXPECT_EQ(use1->src[0].value, k1.value);
   EXPECT_EQ(use2->src[0].value, k1.value);
}

/* With no free register in the file for the loop's widest value, a value
 * live through the loop would have to move out of its way: the immediates
 * stay in the loop. */
TEST(OptLicm, KeepsImmediatesWhenTheFileIsFull)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.entry);
   agx_index w = busy_preheader(b);
   b->cursor = agx_after_block(l.body);
   agx_index k = agx_mov_imm(b, 32, 0x1234);
   agx_index out = agx_iadd(b, k, w, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, out);

   agx_compute_liveness(b->shader);
   unsigned demand = agx_calc_register_demand(b->shader, false);
   EXPECT_FALSE(licm(b->shader, demand + 1));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 1u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV_IMM), 4u);

   /* The same loop with a register to spare. */
   EXPECT_TRUE(licm(b->shader, demand + 2));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 0u);
}

/* Hoisting an immediate that is not live where the loop peaks would raise
 * register demand: it stays in the loop. */
TEST(OptLicm, KeepsImmediatesThatWouldRaiseDemand)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.body);
   agx_index g[4];
   for (unsigned i = 0; i < 4; ++i)
      g[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sum = agx_iadd(b, agx_iadd(b, g[0], g[1], 0),
                            agx_iadd(b, g[2], g[3], 0), 0);
   agx_index k = agx_mov_imm(b, 32, 0x1234);
   agx_index out = agx_iadd(b, sum, k, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, out);

   EXPECT_FALSE(licm(b->shader));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 1u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV_IMM), 0u);
   /* The kept immediate is back before its use. */
   agx_instr *last = list_last_entry(&l.body->instructions, agx_instr, link);
   EXPECT_EQ(last->src[1].value, k.value);
}

/* A loop whose hoisting is reverted after merging equal immediates gets both
 * back, each before its use. */
TEST(OptLicm, RevertRestoresMergedImmediates)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.body);
   agx_index g[4];
   for (unsigned i = 0; i < 4; ++i)
      g[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sum = agx_iadd(b, agx_iadd(b, g[0], g[1], 0),
                            agx_iadd(b, g[2], g[3], 0), 0);
   agx_index k1 = agx_mov_imm(b, 32, 0x1234);
   agx_instr *use1 = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), sum, k1, 0);
   agx_index k2 = agx_mov_imm(b, 32, 0x1234);
   agx_instr *use2 =
      agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32), use1->dest[0], k2, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, use2->dest[0]);

   EXPECT_FALSE(licm(b->shader));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 2u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV_IMM), 0u);
   EXPECT_EQ(use1->src[1].value, k1.value);
   EXPECT_EQ(use2->src[1].value, k2.value);
   agx_instr *before1 = list_entry(use1->link.prev, agx_instr, link);
   agx_instr *before2 = list_entry(use2->link.prev, agx_instr, link);
   EXPECT_EQ(before1->op, AGX_OPCODE_MOV_IMM);
   EXPECT_EQ(before2->op, AGX_OPCODE_MOV_IMM);
}

/* Adjacent immediates of a reverted loop come back in their order. */
TEST(OptLicm, RevertKeepsAdjacentOrder)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.body);
   agx_index g[4];
   for (unsigned i = 0; i < 4; ++i)
      g[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index sum = agx_iadd(b, agx_iadd(b, g[0], g[1], 0),
                            agx_iadd(b, g[2], g[3], 0), 0);
   agx_index k1 = agx_mov_imm(b, 32, 0x1234);
   agx_index k2 = agx_mov_imm(b, 32, 0x5678);
   agx_index out = agx_iadd(b, agx_iadd(b, sum, k1, 0), k2, 0);
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, out);

   EXPECT_FALSE(licm(b->shader));
   agx_instr *first = NULL, *second = NULL;
   agx_foreach_instr_in_block(l.body, I) {
      if (I->op == AGX_OPCODE_MOV_IMM) {
         if (first)
            second = I;
         else
            first = I;
      }
   }
   ASSERT_NE(second, nullptr);
   EXPECT_EQ(first->dest[0].value, k1.value);
   EXPECT_EQ(second->dest[0].value, k2.value);
   EXPECT_EQ(list_entry(second->link.prev, agx_instr, link), first);
}

/* An immediate that becomes a vector component keeps its place: allocated
 * right there it lands in the vector, while a hoisted one would be copied in
 * every iteration. */
TEST(OptLicm, KeepsVectorComponentsInPlace)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.entry);
   agx_index w = busy_preheader(b);
   b->cursor = agx_after_block(l.body);
   agx_index k = agx_mov_imm(b, 32, 0x1234);
   agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *collect = agx_collect_to(b, v, 2);
   collect->src[0] = k;
   collect->src[1] = w;
   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, v);

   EXPECT_FALSE(licm(b->shader));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV_IMM), 1u);
}

/* A uniform copy is invariant unless the program writes uniforms. */
TEST(OptLicm, UniformCopiesOnlyWhenUniformsAreReadOnly)
{
   for (int written = 0; written < 2; ++written) {
      Loop l;
      agx_builder *b = l.b;
      b->shader->uniforms_written = written;
      b->cursor = agx_after_block(l.entry);
      agx_index w = busy_preheader(b);
      b->cursor = agx_after_block(l.body);
      agx_index u = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_index out = agx_iadd(b, u, w, 0);
      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, out);

      EXPECT_EQ(licm(b->shader), !written);
      EXPECT_EQ(count(l.body, AGX_OPCODE_MOV), written ? 1u : 0u);
   }
}

/* Straight-line code has nothing to hoist. */
TEST(OptLicm, NoLoopNoChange)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   agx_unit_test(b, agx_mov_imm(b, 32, 7));
   EXPECT_FALSE(licm(b->shader));
   ralloc_free(mem);
}

/* An M5 unpacked 2D/3D scalar LOD copy must stay inside its loop so its
 * consumer keeps a killed half-float source. */
TEST(OptLicm, KeepsM5UnpackedScalarLodInLoop)
{
   Loop l;
   agx_builder *b = l.b;
   l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   l.key.dev.chip = AGX_CHIP_G17C;
   b->cursor = agx_after_block(l.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
   agx_index p[8];
   for (unsigned i = 0; i < 8; ++i)
      p[i] = agx_mov_imm(b, 32, i + 1);
   agx_index keep = agx_iadd(b, agx_iadd(b, p[0], p[1], 0),
                             agx_iadd(b, p[2], p[3], 0), 0);
   keep = agx_iadd(b, keep,
                   agx_iadd(b, agx_iadd(b, p[4], p[5], 0),
                            agx_iadd(b, p[6], p[7], 0), 0),
                   0);

   b->cursor = agx_after_block(l.body);
   agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
   agx_index plain = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index sum = agx_iadd(b, keep, plain, 0);
   agx_index sample = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex = agx_texture_sample_to(
      b, sample, coords, lod, agx_zero(), agx_immediate(0), agx_zero(),
      agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0, false, false, false,
      AGX_GATHER_NONE, false);
   tex->mask = 15;

   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, sum);
   agx_unit_test(b, sample);

   /* The plain ALU uniform copy hoists while the scalar LOD copy stays in body. */
   EXPECT_TRUE(licm(b->shader));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV), 1u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV), 1u);
}

/* Uniform copies consumed by scalar branch compares (IF_FCMP) hoist and merge
 * with identical ALU copies in the loop; written uniforms stay pinned. */
TEST(OptLicm, HoistsUniformUsedByBranchCompare)
{
   for (bool uniforms_written : {false, true}) {
      Loop l;
      agx_builder *b = l.b;
      b->shader->uniforms_written = uniforms_written;
      b->cursor = agx_after_block(l.entry);
      agx_index w = busy_preheader(b);

      b->cursor = agx_after_block(l.body);
      agx_index u1 = agx_mov(b, agx_uniform(22, AGX_SIZE_32));
      agx_index u2 = agx_mov(b, agx_uniform(22, AGX_SIZE_32));
      agx_instr *alu = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), w, u2);
      agx_instr *br = agx_if_fcmp(b, w, u1, 1, AGX_FCOND_GE, true, l.exit);

      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, alu->dest[0]);

      EXPECT_EQ(licm(b->shader, 64), !uniforms_written);
      EXPECT_EQ(count(l.body, AGX_OPCODE_MOV), uniforms_written ? 2u : 0u);
      EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV), uniforms_written ? 0u : 1u);
      if (!uniforms_written) {
         EXPECT_EQ(br->src[1].value, alu->src[1].value);
      }
   }
}

/* When batch hoisting every invariant group in a loop exceeds max_demand,
 * greedy fallback hoists the highest-frequency repeated (count >= 2) groups
 * that fit within budget and leaves the rest inside the loop. */
TEST(OptLicm, GreedyFallbackHoistsHighestFrequencyRepeatedGroup)
{
   Loop l;
   agx_builder *b = l.b;
   b->cursor = agx_after_block(l.entry);
   agx_index keep = agx_mov_imm(b, 32, 1);

   b->cursor = agx_after_block(l.body);
   /* Group A (u8): repeated 3x (count = 3, 2 halves) */
   agx_index a1 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index s1 = agx_iadd(b, keep, a1, 0);
   agx_index a2 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index s2 = agx_iadd(b, s1, a2, 0);
   agx_index a3 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index s3 = agx_iadd(b, s2, a3, 0);

   /* Group B (u12): repeated 2x (count = 2, 2 halves) */
   agx_index b1 = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_index s4 = agx_iadd(b, s3, b1, 0);
   agx_index b2 = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
   agx_index s5 = agx_iadd(b, s4, b2, 0);

   /* Group C (u16): single occurrence (count = 1, 2 halves) */
   agx_index c1 = agx_mov(b, agx_uniform(16, AGX_SIZE_32));
   agx_index s6 = agx_iadd(b, s5, c1, 0);

   /* Pressure peak inside the loop so hoisting 1 group fits (+2 halves) while
    * batch-hoisting all 3 groups (+6 halves) exceeds max_demand. */
   agx_index p0 = agx_mov_imm(b, 32, 10);
   agx_index p1 = agx_mov_imm(b, 32, 11);
   agx_index p2 = agx_mov_imm(b, 32, 12);
   agx_index p3 = agx_mov_imm(b, 32, 13);
   agx_index p4 = agx_iadd(b, p0, p1, 0);
   agx_index p5 = agx_iadd(b, p2, p3, 0);
   agx_index out = agx_iadd(b, s6, agx_iadd(b, p4, p5, 0), 0);

   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, out);

   agx_compute_liveness(b->shader);
   unsigned base_demand = agx_calc_register_demand(b->shader, false);

   EXPECT_TRUE(agx_opt_licm(b->shader, base_demand + 2, 64));
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV), 1u);
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV), 3u);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), base_demand + 2);
}

TEST(OptCseUniformDom, MergesAcrossDiamondJoinWithinBudget)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *b0 = list_first_entry(&b->shader->blocks, agx_block, link);
   agx_index u0 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_index p0 = agx_mov_imm(b, 32, 1);
   agx_index p1 = agx_mov_imm(b, 32, 2);
   agx_index s0 = agx_iadd(b, u0, agx_iadd(b, p0, p1, 0), 0);

   agx_block *b1 = agx_test_block(b->shader);
   agx_block *b2 = agx_test_block(b->shader);
   agx_block *b3 = agx_test_block(b->shader);
   b0->successors[0] = b1;
   b0->successors[1] = b2;
   util_dynarray_append(&b1->predecessors, b0);
   util_dynarray_append(&b2->predecessors, b0);
   b1->successors[0] = b3;
   b2->successors[0] = b3;
   util_dynarray_append(&b3->predecessors, b1);
   util_dynarray_append(&b3->predecessors, b2);

   b->cursor = agx_after_block(b1);
   agx_unit_test(b, agx_iadd(b, s0, agx_mov(b, agx_uniform(8, AGX_SIZE_32)), 0));
   b->cursor = agx_after_block(b2);
   agx_unit_test(b, agx_iadd(b, s0, agx_mov(b, agx_uniform(12, AGX_SIZE_32)), 0));
   b->cursor = agx_after_block(b3);
   agx_unit_test(b, agx_iadd(b, s0, agx_mov(b, agx_uniform(8, AGX_SIZE_32)), 0));

   EXPECT_TRUE(agx_opt_cse_uniform_dom(b->shader, 32, 64));
   EXPECT_EQ(count(b0, AGX_OPCODE_MOV), 1u);
   EXPECT_EQ(count(b1, AGX_OPCODE_MOV), 0u);
   EXPECT_EQ(count(b3, AGX_OPCODE_MOV), 0u);
   ralloc_free(mem);
}

TEST(OptCseUniformDom, RevertsWhenBudgetExceededAndSkipsPinnedAndWritten)
{
   /* 1. Uniforms written -> bail out. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->uniforms_written = true;
      agx_block *b0 = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));
      agx_block *b1 = agx_test_block(b->shader);
      b0->successors[0] = b1;
      util_dynarray_append(&b1->predecessors, b0);
      b->cursor = agx_after_block(b1);
      agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));

      EXPECT_FALSE(agx_opt_cse_uniform_dom(b->shader, 32, 64));
      EXPECT_EQ(count(b1, AGX_OPCODE_MOV), 1u);
      ralloc_free(mem);
   }

   /* 2. Pinned use (COLLECT) and distinct source size must stay unmerged. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_block *b0 = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_index u8 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_index ext = agx_temp(b->shader, AGX_SIZE_32);
      agx_mov_to(b, ext, agx_uniform(10, AGX_SIZE_16));
      agx_unit_test(b, u8);
      agx_unit_test(b, ext);

      agx_block *b1 = agx_test_block(b->shader);
      b0->successors[0] = b1;
      util_dynarray_append(&b1->predecessors, b0);
      b->cursor = agx_after_block(b1);
      agx_index u8_pin = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, vec, 2);
      col->src[0] = u8_pin;
      col->src[1] = agx_mov_imm(b, 32, 0);
      agx_unit_test(b, vec);
      agx_unit_test(b, agx_mov(b, agx_uniform(10, AGX_SIZE_32)));

      EXPECT_FALSE(agx_opt_cse_uniform_dom(b->shader, 32, 64));
      EXPECT_EQ(count(b1, AGX_OPCODE_MOV), 2u);
      ralloc_free(mem);
   }

   /* 3. Tight max_demand prevents raising demand past the cap. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_block *b0 = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));

      agx_block *b1 = agx_test_block(b->shader);
      agx_block *b2 = agx_test_block(b->shader);
      b0->successors[0] = b1;
      util_dynarray_append(&b1->predecessors, b0);
      b1->successors[0] = b2;
      util_dynarray_append(&b2->predecessors, b1);

      b->cursor = agx_after_block(b1);
      agx_index q0 = agx_mov_imm(b, 32, 1);
      agx_index q1 = agx_mov_imm(b, 32, 2);
      agx_index q2 = agx_mov_imm(b, 32, 3);
      agx_unit_test(b, agx_iadd(b, q0, agx_iadd(b, q1, q2, 0), 0));

      b->cursor = agx_after_block(b2);
      agx_unit_test(b, agx_mov(b, agx_uniform(8, AGX_SIZE_32)));

      agx_compute_liveness(b->shader);
      unsigned base = agx_calc_register_demand(b->shader, false);
      EXPECT_FALSE(agx_opt_cse_uniform_dom(b->shader, base, 64));
      EXPECT_EQ(count(b2, AGX_OPCODE_MOV), 1u);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), base);
      ralloc_free(mem);
   }
}

/* Don't merge a uniform copy across an intervening loop that does not contain
 * the dominated copy: keeping the dominating copy live through the whole loop
 * saves nothing inside it, while the post-loop copy can still dominate uses
 * in the following loop. */
TEST(OptCseUniformDom, SkipsMergeAcrossInterveningLoop)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_block *pre1 = list_first_entry(&b->shader->blocks, agx_block, link);
   agx_block *loop1 = agx_test_block(b->shader);
   agx_block *pre2 = agx_test_block(b->shader);
   agx_block *loop2 = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);

   loop1->loop_header = true;
   loop2->loop_header = true;

   pre1->successors[0] = loop1;
   util_dynarray_append(&loop1->predecessors, pre1);
   loop1->successors[0] = loop1;
   loop1->successors[1] = pre2;
   util_dynarray_append(&loop1->predecessors, loop1);
   util_dynarray_append(&pre2->predecessors, loop1);
   pre2->successors[0] = loop2;
   util_dynarray_append(&loop2->predecessors, pre2);
   loop2->successors[0] = loop2;
   loop2->successors[1] = exit;
   util_dynarray_append(&loop2->predecessors, loop2);
   util_dynarray_append(&exit->predecessors, loop2);

   b->cursor = agx_after_block(pre1);
   agx_index u1 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_unit_test(b, u1);

   b->cursor = agx_after_block(loop1);
   agx_unit_test(b, agx_iadd(b, u1, agx_mov_imm(b, 32, 1), 0));

   b->cursor = agx_after_block(pre2);
   agx_index u2 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_unit_test(b, u2);

   b->cursor = agx_after_block(loop2);
   agx_index u3 = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
   agx_unit_test(b, agx_iadd(b, u2, u3, 0));

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, agx_mov_imm(b, 32, 0));

   EXPECT_TRUE(agx_opt_cse_uniform_dom(b->shader, 32, 64));
   /* pre2 must NOT merge into pre1 across loop1. */
   EXPECT_EQ(count(pre1, AGX_OPCODE_MOV), 1u);
   EXPECT_EQ(count(pre2, AGX_OPCODE_MOV), 1u);
   /* loop2's copy DOES merge into pre2 (no intervening loop). */
   EXPECT_EQ(count(loop2, AGX_OPCODE_MOV), 0u);
   ralloc_free(mem);
}

static unsigned
count_uniform_mov(agx_block *block)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_MOV && I->nr_srcs == 1 &&
          I->src[0].type == AGX_INDEX_UNIFORM)
         n++;
   }
   return n;
}

/* PACK_SAMPLER_LOD_AGX3 is pure and has no discard constraint on consumers:
 * when its half-float SSA source is defined outside the loop, LICM hoists and
 * merges identical packs into the preheader. */
TEST(OptLicm, HoistsAndMergesPackSamplerLodWithOutsideSource)
{
   Loop l;
   agx_builder *b = l.b;
   l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   l.key.dev.chip = AGX_CHIP_G17C;

   b->cursor = agx_after_block(l.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
   agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
   agx_index w = busy_preheader(b);

   b->cursor = agx_after_block(l.body);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p1, lod);
   agx_index s1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex1 = agx_texture_sample_to(
      b, s1, coords, p1, agx_zero(), agx_immediate(0), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   tex1->memory_is_packed = true;

   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p2, lod);
   agx_index s2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex2 = agx_texture_sample_to(
      b, s2, coords, p2, agx_zero(), agx_immediate(1), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   tex2->memory_is_packed = true;

   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, w);
   agx_unit_test(b, s1);
   agx_unit_test(b, s2);

   EXPECT_TRUE(licm(b->shader, 64));
   EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 0u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 1u);
   EXPECT_EQ(tex1->src[1].value, p1.value);
   EXPECT_EQ(tex2->src[1].value, p1.value);
}

/* When a loop materializes a uniform half-float LOD right before
 * PACK_SAMPLER_LOD_AGX3, pass 0 hoists the uniform copy to the preheader and
 * pass 1 hoists and merges the dependent PACK_SAMPLER_LOD_AGX3 right after it. */
TEST(OptLicm, HoistsPackSamplerLodAfterHoistingUniformSource)
{
   Loop l;
   agx_builder *b = l.b;
   l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   l.key.dev.chip = AGX_CHIP_G17C;

   b->cursor = agx_after_block(l.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index coords_reg = agx_register(8, AGX_SIZE_32);
   coords_reg.channels_m1 = 1;
   agx_preload_to(b, coords, coords_reg);
   agx_index p[10];
   for (unsigned i = 0; i < 10; ++i)
      p[i] = agx_mov_imm(b, 32, i + 1);
   agx_index w = p[0];
   for (unsigned i = 1; i < 10; ++i)
      w = agx_iadd(b, w, p[i], 0);

   b->cursor = agx_after_block(l.body);
   agx_index lod1 = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p1, lod1);
   agx_index s1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex1 = agx_texture_sample_to(
      b, s1, coords, p1, agx_zero(), agx_immediate(0), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   tex1->memory_is_packed = true;

   agx_index lod2 = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p2, lod2);
   agx_index s2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *tex2 = agx_texture_sample_to(
      b, s2, coords, p2, agx_zero(), agx_immediate(1), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   tex2->memory_is_packed = true;

   b->cursor = agx_after_block(l.exit);
   agx_unit_test(b, w);
   agx_unit_test(b, s1);
   agx_unit_test(b, s2);

   EXPECT_TRUE(licm(b->shader, 64));
   EXPECT_EQ(count(l.body, AGX_OPCODE_MOV), 0u);
   EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 0u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_MOV), 1u);
   EXPECT_EQ(count(l.entry, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 1u);
   EXPECT_EQ(tex1->src[1].value, p1.value);
   EXPECT_EQ(tex2->src[1].value, p1.value);

   /* Verify the hoisted MOV precedes the hoisted PACK_SAMPLER_LOD_AGX3 in
    * entry and feeds it directly. */
   bool saw_mov = false;
   bool saw_pack_after_mov = false;
   agx_foreach_instr_in_block(l.entry, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].value == lod1.value)
         saw_mov = true;
      if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3) {
         EXPECT_TRUE(saw_mov);
         EXPECT_EQ(I->src[0].value, lod1.value);
         saw_pack_after_mov = saw_mov;
      }
   }
   EXPECT_TRUE(saw_pack_after_mov);
}

/* PACK_SAMPLER_LOD_AGX3 must stay in the loop when its source is loop-varying,
 * its destination is pinned (e.g. COLLECT), or hoisting would exceed demand. */
TEST(OptLicm, KeepsPackSamplerLodWhenUnsafeOrOverBudget)
{
   /* 1. Loop-varying source stays inside the loop. */
   {
      Loop l;
      agx_builder *b = l.b;
      l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      l.key.dev.chip = AGX_CHIP_G17C;
      b->cursor = agx_after_block(l.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
      agx_index w = busy_preheader(b);

      b->cursor = agx_after_block(l.body);
      agx_index lod = agx_get_sr(b, 16, AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_index p = agx_temp(b->shader, AGX_SIZE_32);
      agx_pack_sampler_lod_agx3_to(b, p, lod);
      agx_index s = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, s, coords, p, agx_zero(), agx_immediate(0), agx_zero(), agx_null(),
         AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
         AGX_GATHER_NONE, false);
      tex->memory_is_packed = true;

      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, w);
      agx_unit_test(b, s);

      EXPECT_FALSE(licm(b->shader, 64));
      EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 1u);
      EXPECT_EQ(count(l.entry, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 0u);
   }

   /* 2. Pinned destination (COLLECT) stays inside the loop. */
   {
      Loop l;
      agx_builder *b = l.b;
      l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      l.key.dev.chip = AGX_CHIP_G17C;
      b->cursor = agx_after_block(l.entry);
      agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
      agx_index w = busy_preheader(b);

      b->cursor = agx_after_block(l.body);
      agx_index p = agx_temp(b->shader, AGX_SIZE_32);
      agx_pack_sampler_lod_agx3_to(b, p, lod);
      agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, v, 2);
      col->src[0] = p;
      col->src[1] = w;

      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, v);

      EXPECT_FALSE(licm(b->shader, 64));
      EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 1u);
   }

   /* 3. Tight demand budget prevents hoisting PACK_SAMPLER_LOD_AGX3. */
   {
      Loop l;
      agx_builder *b = l.b;
      l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      l.key.dev.chip = AGX_CHIP_G17C;
      b->cursor = agx_after_block(l.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_preload_to(b, coords, agx_register(8, AGX_SIZE_32));
      agx_index lod = agx_mov(b, agx_uniform(14, AGX_SIZE_16));

      b->cursor = agx_after_block(l.body);
      /* Peak demand inside the loop before the pack, with lod still used. */
      agx_index g[8];
      for (unsigned i = 0; i < 8; ++i)
         g[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_index sum = g[0];
      for (unsigned i = 1; i < 8; ++i)
         sum = agx_iadd(b, sum, g[i], 0);
      agx_index lod_use = agx_hadd(b, lod, lod);
      agx_index p = agx_temp(b->shader, AGX_SIZE_32);
      agx_pack_sampler_lod_agx3_to(b, p, lod);
      agx_index s = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, s, coords, p, agx_zero(), agx_immediate(0), agx_zero(), agx_null(),
         AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
         AGX_GATHER_NONE, false);
      tex->memory_is_packed = true;

      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, sum);
      agx_unit_test(b, lod_use);
      agx_unit_test(b, s);

      agx_compute_liveness(b->shader);
      unsigned base = agx_calc_register_demand(b->shader, false);
      EXPECT_FALSE(agx_opt_licm(b->shader, base, 64));
      EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 1u);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), base);
   }
}

/* When agx_ra() spills to fit max_possible_regs, post-spill LICM and dominator
 * uniform CSE still hoist loop-invariant operands (including
 * PACK_SAMPLER_LOD_AGX3) and merge dominated uniform copies within budget
 * without introducing a new spill or crossing the occupancy step. */
TEST(OptLicm, PostSpillRaRunsLicmAndDomUniformCseWithinBudget)
{
   auto run_ra = [](bool disable_opt, unsigned *body_mov_imm,
                    unsigned *body_umov, unsigned *body_pack,
                    unsigned *exit2_umov, unsigned *max_reg,
                    unsigned *scratch_B) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17C;
      key.has_scratch = true;
      key.optional_spills = true;
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
      b->shader->nir->info.workgroup_size[0] = 32;
      b->shader->nir->info.workgroup_size[1] = 1;
      b->shader->nir->info.workgroup_size[2] = 1;
      b->shader->sampled_cap_level = AGX_SAMPLED_CAP_LOOSE;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *body = agx_test_block(b->shader);
      agx_block *latch = agx_test_block(b->shader);
      agx_block *exit1 = agx_test_block(b->shader);
      agx_block *exit2 = agx_test_block(b->shader);
      body->loop_header = true;
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, latch);
      agx_block_add_successor(body, exit1);
      agx_block_add_successor(latch, body);
      agx_block_add_successor(exit1, exit2);

      /* High-pressure entry (>160 halves) with 4 texture loads triggers the
       * 160-half sampled cap and forces agx_spill(), then drops all 84 values
       * before entering the low-pressure loop. */
      b->cursor = agx_after_block(entry);
      agx_index cx = agx_mov(b, agx_uniform(8, AGX_SIZE_32));
      agx_index cy = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *ccol = agx_collect_to(b, coords, 2);
      ccol->src[0] = cx;
      ccol->src[1] = cy;

      agx_index texels[4];
      for (unsigned i = 0; i < 4; ++i) {
         texels[i] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, texels[i], coords, agx_immediate(0),
                             agx_immediate(0), agx_immediate(0),
                             agx_immediate(0), agx_null(), AGX_DIM_2D,
                             AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      }
      agx_index prev = agx_uniform(160, AGX_SIZE_32);
      agx_index vals[84];
      for (unsigned i = 0; i < 84; ++i) {
         vals[i] = agx_fadd(b, prev, agx_uniform(32 + 2 * (i % 64), AGX_SIZE_32));
         prev = vals[i];
      }
      for (unsigned i = 0; i < 84; ++i)
         agx_unit_test(b, vals[i]);
      for (unsigned i = 0; i < 4; ++i) {
         agx_instr *sp = agx_split(b, 4, texels[i]);
         agx_foreach_dest(sp, d) {
            sp->dest[d] = agx_temp(b->shader, AGX_SIZE_32);
            agx_unit_test(b, sp->dest[d]);
         }
      }
      agx_index loop_in = agx_fadd(b, vals[0], vals[1]);

      /* Low-pressure loop with invariant immediate, uniform copy, and
       * PACK_SAMPLER_LOD_AGX3 driven by an invariant uniform half-float. */
      b->cursor = agx_after_block(body);
      agx_index k = agx_mov_imm(b, 32, 0x1234);
      agx_index u = agx_mov(b, agx_uniform(24, AGX_SIZE_32));
      agx_index lod = agx_mov(b, agx_uniform(28, AGX_SIZE_16));
      agx_index packed = agx_temp(b->shader, AGX_SIZE_32);
      agx_pack_sampler_lod_agx3_to(b, packed, lod);
      agx_index samp = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *tex = agx_texture_sample_to(
         b, samp, coords, packed, agx_zero(), agx_immediate(0), agx_zero(),
         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
         AGX_GATHER_NONE, false);
      tex->memory_is_packed = true;
      agx_index body_sum = agx_iadd(b, agx_iadd(b, loop_in, k, 0), u, 0);

      /* Post-loop dominated pair for agx_opt_cse_uniform_dom(). */
      b->cursor = agx_after_block(exit1);
      agx_index e1 = agx_mov(b, agx_uniform(20, AGX_SIZE_32));
      agx_unit_test(b, agx_iadd(b, body_sum, e1, 0));
      agx_instr *ssp = agx_split(b, 4, samp);
      agx_foreach_dest(ssp, d) {
         ssp->dest[d] = agx_temp(b->shader, AGX_SIZE_32);
         agx_unit_test(b, ssp->dest[d]);
      }

      b->cursor = agx_after_block(exit2);
      agx_index e2 = agx_mov(b, agx_uniform(20, AGX_SIZE_32));
      agx_unit_test(b, agx_iadd(b, body_sum, e2, 0));

      const unsigned saved_debug = agx_compiler_debug;
      if (disable_opt)
         agx_compiler_debug |= AGX_DBG_NOOPT;
      else
         agx_compiler_debug &= ~AGX_DBG_NOOPT;

      agx_ra(b->shader);
      agx_compiler_debug = saved_debug;

      ASSERT_FALSE(b->shader->ra_failed);
      *body_mov_imm = count(body, AGX_OPCODE_MOV_IMM);
      *body_umov = count_uniform_mov(body);
      *body_pack = count(body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3);
      *exit2_umov = count_uniform_mov(exit2);
      *max_reg = b->shader->max_reg;
      *scratch_B = b->shader->scratch_size_B;
      ralloc_free(mem);
   };

   unsigned opt_imm = 0, opt_umov = 0, opt_pack = 0, opt_exit2 = 0,
            opt_max_reg = 0, opt_scratch = 0;
   ASSERT_NO_FATAL_FAILURE(run_ra(false, &opt_imm, &opt_umov, &opt_pack,
                                  &opt_exit2, &opt_max_reg, &opt_scratch));
   EXPECT_GT(opt_scratch, 0u);
   EXPECT_LT(opt_max_reg, 160u);
   EXPECT_EQ(opt_imm, 0u);
   EXPECT_EQ(opt_umov, 0u);
   EXPECT_EQ(opt_pack, 0u);
   EXPECT_EQ(opt_exit2, 0u);

   unsigned noopt_imm = 0, noopt_umov = 0, noopt_pack = 0, noopt_exit2 = 0,
            noopt_max_reg = 0, noopt_scratch = 0;
   ASSERT_NO_FATAL_FAILURE(run_ra(true, &noopt_imm, &noopt_umov, &noopt_pack,
                                  &noopt_exit2, &noopt_max_reg, &noopt_scratch));
   EXPECT_GT(noopt_scratch, 0u);
   EXPECT_EQ(noopt_imm, 1u);
   EXPECT_EQ(noopt_umov, 2u);
   EXPECT_EQ(noopt_pack, 1u);
   EXPECT_EQ(noopt_exit2, 1u);
}

/* PACK_SAMPLER_LOD_AGX3 results are constrained to the 128-half sampler bank
 * on AGX3C. Even when total demand fits a 160-half register file, LICM must
 * accept a batch that fits inside 128 - reserved halves (control) and reject
 * one that overflows the sampler bank. */
TEST(OptLicm, PackSamplerLodRespectsConstrainedSamplerBank)
{
   auto run_case = [](unsigned nr_packs, bool expect_hoist) {
      Loop l;
      agx_builder *b = l.b;
      l.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      l.key.dev.chip = AGX_CHIP_G17C;
      b->shader->has_spill_pcopy_reserved = true;

      b->cursor = agx_after_block(l.entry);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_index coords_reg = agx_register(8, AGX_SIZE_32);
      coords_reg.channels_m1 = 1;
      agx_preload_to(b, coords, coords_reg);

      agx_index lods[64];
      for (unsigned i = 0; i < nr_packs; ++i)
         lods[i] = agx_mov(b, agx_uniform(16 + i, AGX_SIZE_16));

      b->cursor = agx_after_block(l.body);
      agx_index acc = agx_zero();
      for (unsigned i = 0; i < nr_packs; ++i) {
         agx_index p = agx_temp(b->shader, AGX_SIZE_32);
         agx_pack_sampler_lod_agx3_to(b, p, lods[i]);
         agx_index s = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_instr *tex = agx_texture_sample_to(
            b, s, coords, p, agx_zero(), agx_immediate(i % 4), agx_zero(),
            agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
            false, AGX_GATHER_NONE, false);
         tex->memory_is_packed = true;
         agx_instr *sp = agx_split(b, 4, s);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         for (unsigned c = 1; c < 4; ++c)
            sp->dest[c] = agx_null();
         acc = agx_iadd(b, acc, sp->dest[0], 0);
      }

      b->cursor = agx_after_block(l.exit);
      agx_unit_test(b, acc);

      /* Verify total demand fits well under the 160-half file check so only
       * the 128-half sampler bank distinguishes the two cases. */
      agx_compute_liveness(b->shader);
      ASSERT_LE(agx_calc_register_demand(b->shader, false), 120u);

      EXPECT_EQ(agx_opt_licm(b->shader, 160, 160), expect_hoist);
      EXPECT_EQ(count(l.entry, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3),
                expect_hoist ? nr_packs : 0u);
      EXPECT_EQ(count(l.body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3),
                expect_hoist ? 0u : nr_packs);
   };

   /* 55 packs: 8 reserved + 4 coords + 110 packed + 4 bank_width = 126 <= 128.
    * 58 packs: 8 reserved + 4 coords + 116 packed + 4 bank_width = 132 > 128
    * (still well below 160 total halves with 8-half sample vec4). */
   ASSERT_NO_FATAL_FAILURE(run_case(55, true));
   ASSERT_NO_FATAL_FAILURE(run_case(58, false));
}

/* On G18G, a 64-half-constrained coordinate value also occupies the enclosing
 * 128-half bank shared with uniform copies. Extending it across a block whose
 * 128-half bank is full must be rejected even when the 64-half bank fits. */
TEST(OptLicm, G18GDomCseChecksEnclosing128HalfBank)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b1 = agx_test_block(b->shader);
   agx_block *b2 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   /* b0 defines a uniform copy used as a 64-half-constrained G18G texture
    * coordinate, plus 60 live 32-bit uniform copies (120 halves in [8, 128)). */
   b->cursor = agx_after_block(b0);
   agx_index c0 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index t0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, t0, c0, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_null(),
                       AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
   agx_instr *sp0 = agx_split(b, 4, t0);
   sp0->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp0->dest[c] = agx_null();
   agx_unit_test(b, sp0->dest[0]);

   agx_index u[60];
   for (unsigned i = 0; i < 60; ++i)
      u[i] = agx_mov(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));

   /* b1 carries all 60 32-bit uniform copies live-in (8 + 120 = 128 halves in
    * the 128-half bank), then consumes them. Total demand <= 130 << 160. */
   b->cursor = agx_after_block(b1);
   agx_index sum = u[0];
   for (unsigned i = 1; i < 60; ++i)
      sum = agx_iadd(b, sum, u[i], 0);
   agx_unit_test(b, sum);

   /* b2 repeats mov u0 for another texture load; merging into c0 would keep c0
    * live across b1 and overflow the enclosing 128-half bank (130 > 128). */
   b->cursor = agx_after_block(b2);
   agx_index c2 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index t2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, t2, c2, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_null(),
                       AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
   agx_instr *sp2 = agx_split(b, 4, t2);
   sp2->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp2->dest[c] = agx_null();
   agx_unit_test(b, sp2->dest[0]);

   EXPECT_FALSE(agx_opt_cse_uniform_dom(b->shader, 160, 160));
   EXPECT_EQ(count_uniform_mov(b2), 1u);
   ralloc_free(mem);
}

/* After a rejected hoist trial in an earlier loop, post-spill LICM must
 * refresh liveness before measuring the next loop's preheader baseline. */
TEST(OptLicm, PostSpillRejectedHoistRefreshesLivenessForNextLoop)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   b->shader->key = &key;
   b->shader->any_cf = true;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body1 = agx_test_block(b->shader);
   agx_block *latch1 = agx_test_block(b->shader);
   agx_block *mid = agx_test_block(b->shader);
   agx_block *body2 = agx_test_block(b->shader);
   agx_block *latch2 = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   body1->loop_header = true;
   body2->loop_header = true;
   agx_block_add_successor(entry, body1);
   agx_block_add_successor(body1, latch1);
   agx_block_add_successor(body1, mid);
   agx_block_add_successor(latch1, body1);
   agx_block_add_successor(mid, body2);
   agx_block_add_successor(body2, latch2);
   agx_block_add_successor(body2, exit);
   agx_block_add_successor(latch2, body2);

   /* Loop 1 defines two equal mov_imm values both used in mid (loop 2's
    * preheader) and sits at the file ceiling so its batch hoist is rejected.
    * Without refreshing liveness after revert(), mid->live_in keeps only the
    * merged representative (2 halves too low), so orig_block_demand[mid] is
    * underestimated and loop 2 falsely sees mid's demand grow past file_regs. */
   b->cursor = agx_after_block(entry);
   agx_index carry[6];
   for (unsigned i = 0; i < 6; ++i)
      carry[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   b->cursor = agx_after_block(body1);
   agx_index k1a = agx_mov_imm(b, 32, 0x1111);
   agx_index k1b = agx_mov_imm(b, 32, 0x1111);
   agx_index b1_vals[10];
   for (unsigned i = 0; i < 10; ++i)
      b1_vals[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   /* A 4-half vec2 sets body1's width to 4 so even merging k1a/k1b (-2 halves)
    * still leaves loop_demand + 4 > file_regs, forcing both batch and greedy
    * trials on loop 1 to reject and revert(). */
   agx_index b1_pair = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *b1_col = agx_collect_to(b, b1_pair, 2);
   b1_col->src[0] = b1_vals[0];
   b1_col->src[1] = b1_vals[1];
   agx_instr *b1_sp = agx_split(b, 2, b1_pair);
   b1_sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   b1_sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index s1 = agx_iadd(b, k1a, k1b, 0);
   s1 = agx_iadd(b, s1, b1_sp->dest[0], 0);
   s1 = agx_iadd(b, s1, b1_sp->dest[1], 0);
   for (unsigned i = 2; i < 10; ++i)
      s1 = agx_iadd(b, s1, b1_vals[i], 0);
   for (unsigned i = 0; i < 6; ++i)
      s1 = agx_iadd(b, s1, carry[i], 0);

   /* Preheader of loop 2 (mid) peaks at the exact same demand as body1 using
    * both k1a and k1b, then drops to a single value before entering loop 2. */
   b->cursor = agx_after_block(mid);
   agx_index mid_vals[16];
   for (unsigned i = 0; i < 16; ++i)
      mid_vals[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index m = agx_iadd(b, agx_iadd(b, s1, k1a, 0), k1b, 0);
   for (unsigned i = 0; i < 16; ++i)
      m = agx_iadd(b, m, mid_vals[i], 0);

   b->cursor = agx_after_block(body2);
   agx_index k2 = agx_mov_imm(b, 32, 0x2222);
   agx_index s2 = agx_iadd(b, m, k2, 0);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, s2);

   agx_compute_liveness(b->shader);
   unsigned block_demand[16] = {};
   unsigned base_demand =
      agx_calc_register_demand_per_block(b->shader, false, block_demand, 16);
   ASSERT_EQ(block_demand[body1->index], base_demand);
   ASSERT_EQ(block_demand[mid->index], base_demand);

   /* file_regs == base_demand rejects loop 1's hoist (body1 sits at ceiling),
    * while loop 2 must hoist k2 into mid without falsely growing mid's peak. */
   EXPECT_TRUE(agx_opt_licm(b->shader, base_demand, base_demand));
   EXPECT_EQ(count(body1, AGX_OPCODE_MOV_IMM), 2u);
   EXPECT_EQ(count(body2, AGX_OPCODE_MOV_IMM), 0u);
   EXPECT_EQ(count(mid, AGX_OPCODE_MOV_IMM), 1u);
   ralloc_free(mem);
}

/* Pre-spill dominator uniform CSE preserves the global demand + max_width <=
 * file_regs guard, while post-spill mode uses per-block headroom. */
TEST(OptLicm, PreSpillDomUniformCseKeepsGlobalGuard)
{
   auto run = [](bool post_spill) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17C;
      b->shader->key = &key;
      b->shader->has_spill_pcopy_reserved = post_spill;

      agx_block *b0 = agx_start_block(b->shader);
      agx_block *b1 = agx_test_block(b->shader);
      agx_block *b2 = agx_test_block(b->shader);
      agx_block_add_successor(b0, b1);
      agx_block_add_successor(b1, b2);

      /* Unrelated high-demand entry block sitting right at file_regs. */
      b->cursor = agx_after_block(b0);
      agx_index hi[8];
      for (unsigned i = 0; i < 8; ++i)
         hi[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_index sum = hi[0];
      for (unsigned i = 1; i < 8; ++i)
         sum = agx_iadd(b, sum, hi[i], 0);
      agx_unit_test(b, sum);

      /* Low-pressure dominated blocks with duplicate uniform copy. */
      b->cursor = agx_after_block(b1);
      agx_index u1 = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
      agx_unit_test(b, u1);

      b->cursor = agx_after_block(b2);
      agx_index u2 = agx_mov(b, agx_uniform(10, AGX_SIZE_32));
      agx_unit_test(b, u2);

      agx_compute_liveness(b->shader);
      unsigned base = agx_calc_register_demand(b->shader, false);
      bool changed = agx_opt_cse_uniform_dom(b->shader, base, base);
      ralloc_free(mem);
      return changed;
   };

   EXPECT_FALSE(run(false));
   EXPECT_TRUE(run(true));
}

/* On AGX3B, post-spill LICM must cap both demand and placement headroom at the
 * 96-half Dynamic Caching boundary so hoisting cannot fragment the last aligned
 * 8-half slot below 96 and push an 8-half vector into halves 96..103 even when
 * assignment_file() opens halves 96..103 (max_regs = 104). */
TEST(OptLicm, Agx3bPostSpillLicmKeepsAssignedRegsWithin96HalfTier)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->ra_budget_cut = 96;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   body->loop_header = true;
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, latch);
   agx_block_add_successor(body, exit);
   agx_block_add_successor(latch, body);

   /* Entry spills against max_possible_regs = 192 - 96 = 96 (8 reserved + 88
    * scalar halves -> demand <= 96, has_spill_pcopy_reserved = true), then
    * assignment restores uncut_regs = 192 (opening max_regs = 104). */
   b->cursor = agx_after_block(entry);
   agx_index prev = agx_uniform(0, AGX_SIZE_32);
   agx_index entry_vals[54];
   for (unsigned i = 0; i < 54; ++i) {
      entry_vals[i] = agx_fadd(b, prev, agx_uniform(4 + 2 * i, AGX_SIZE_32));
      prev = entry_vals[i];
   }
   for (unsigned i = 0; i < 54; ++i)
      agx_unit_test(b, entry_vals[i]);

   /* Loop carries 39 live 32-bit values (78 halves: r8..r85) + 8 reserved = 86
    * halves plus an 8-half vec4 (r88..r95, demand 94 <= 96). Keeping k in the
    * loop leaves every assigned register strictly below half 96. */
   agx_index carry[39];
   for (unsigned i = 0; i < 39; ++i)
      carry[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   b->cursor = agx_after_block(body);
   agx_index k = agx_mov_imm(b, 32, 0x5678);
   agx_index v4 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *col = agx_collect_to(b, v4, 4);
   for (unsigned c = 0; c < 4; ++c)
      col->src[c] = carry[c];
   agx_instr *sp = agx_split(b, 4, v4);
   sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp->dest[c] = agx_null();
   agx_index sum = agx_iadd(b, sp->dest[0], k, 0);
   for (unsigned i = 4; i < 39; ++i)
      sum = agx_iadd(b, sum, carry[i], 0);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, sum);

   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_GT(b->shader->scratch_size_B, 0u);
   EXPECT_LT(b->shader->max_reg, 96u);
   EXPECT_EQ(count(body, AGX_OPCODE_MOV_IMM), 1u);
   ralloc_free(mem);
}

/* Ordered AGX3B MRT shaders with >= 16 tile-store halves place non-tile
 * texture_gpr values in [16, 128) (112 halves). Reject a merge/hoist that
 * would exceed [16, 128) even when [8, 128) appears to have room. */
TEST(OptLicm, Agx3bOrderedMrtRespects16HalfHighGprFloor)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->has_spill_pcopy_reserved = true;
   b->shader->agx3_mrt_tile_ops_ordered = true;

   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b1 = agx_test_block(b->shader);
   agx_block *b2 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   /* 16 halves of ST_TILE low_gpr values activate the 16-half high_gpr floor
    * for non-tile texture_gpr values. */
   b->cursor = agx_after_block(b0);
   for (unsigned t = 0; t < 2; ++t) {
      agx_index tile = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *col = agx_collect_to(b, tile, 4);
      for (unsigned c = 0; c < 4; ++c)
         col->src[c] = agx_zero();
      agx_st_tile(b, tile, agx_immediate(0xff), agx_null(),
                  AGX_FORMAT_U8NORM, 0xf, 0, false, t * 4);
   }

   /* b0 defines a texture_gpr uniform copy c0 (2 halves) plus 55 other
    * texture_gpr values (110 halves) live across b1. */
   agx_index c0 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index t0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, t0, c0, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_null(),
                       AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
   agx_instr *sp0 = agx_split(b, 4, t0);
   sp0->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp0->dest[c] = agx_null();
   agx_unit_test(b, sp0->dest[0]);

   agx_index tex_vals[55];
   for (unsigned i = 0; i < 55; ++i)
      tex_vals[i] = agx_mov(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));

   /* b1 keeps all 55 texture_gpr values live (110 halves in [16, 128), plus
    * width 2 = 112 halves). Extending c0 across b1 would require 114 halves in
    * [16, 128) (16 + 112 + 2 = 130 > 128), even though [8, 128) fits 122. */
   b->cursor = agx_after_block(b1);
   agx_index acc = agx_zero();
   for (unsigned i = 0; i < 55; ++i) {
      agx_index t = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, t, tex_vals[i], agx_immediate(0), agx_immediate(0),
                          agx_immediate(0), agx_immediate(0), agx_null(),
                          AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, t);
      sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned c = 1; c < 4; ++c)
         sp->dest[c] = agx_null();
      acc = agx_iadd(b, acc, sp->dest[0], 0);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(b2);
   agx_index c2 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index t2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, t2, c2, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_null(),
                       AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
   agx_instr *sp2 = agx_split(b, 4, t2);
   sp2->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp2->dest[c] = agx_null();
   agx_unit_test(b, sp2->dest[0]);

   EXPECT_FALSE(agx_opt_cse_uniform_dom(b->shader, 160, 160));
   EXPECT_EQ(count_uniform_mov(b2), 1u);
   ralloc_free(mem);
}

namespace {

struct LivenessSnapshot {
   struct BlockSnap {
      std::vector<bool> live_in;
      std::vector<bool> live_out;
      std::vector<bool> kills;
   };
   std::vector<BlockSnap> blocks;
};

LivenessSnapshot
capture_liveness(const agx_context *ctx)
{
   LivenessSnapshot snap;
   agx_foreach_block(ctx, block) {
      LivenessSnapshot::BlockSnap bs;
      bs.live_in.resize(ctx->alloc, false);
      bs.live_out.resize(ctx->alloc, false);
      U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
         if (v < ctx->alloc)
            bs.live_in[v] = true;
      }
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
         if (v < ctx->alloc)
            bs.live_out[v] = true;
      }
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_src(I, s)
            bs.kills.push_back(I->src[s].kill);
      }
      snap.blocks.push_back(std::move(bs));
   }
   return snap;
}

void
expect_liveness_matches_fresh(agx_context *ctx)
{
   LivenessSnapshot got = capture_liveness(ctx);
   agx_compute_liveness(ctx);
   LivenessSnapshot expected = capture_liveness(ctx);

   ASSERT_EQ(got.blocks.size(), expected.blocks.size());
   for (size_t bi = 0; bi < got.blocks.size(); ++bi) {
      EXPECT_EQ(got.blocks[bi].live_in, expected.blocks[bi].live_in)
         << "live_in mismatch at block slot " << bi;
      EXPECT_EQ(got.blocks[bi].live_out, expected.blocks[bi].live_out)
         << "live_out mismatch at block slot " << bi;
      EXPECT_EQ(got.blocks[bi].kills, expected.blocks[bi].kills)
         << "src.kill mismatch at block slot " << bi;
   }
}

} // namespace

/* Verify that incremental liveness/demand/bank tracking in agx_opt_licm()
 * matches fresh whole-program liveness bit-for-bit across nested loops,
 * PACK_SAMPLER_LOD_AGX3 (both killing and preserving its preheader source),
 * greedy partial hoisting, and escaping merged values. */
TEST(OptLicm, IncrementalLicmMatchesFreshLivenessAndDemand)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *outer_hdr = agx_test_block(b->shader);
   agx_block *inner_pre = agx_test_block(b->shader);
   agx_block *inner_body = agx_test_block(b->shader);
   agx_block *outer_latch = agx_test_block(b->shader);
   agx_block *mid = agx_test_block(b->shader);
   agx_block *greedy_body = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);

   outer_hdr->loop_header = true;
   inner_body->loop_header = true;
   greedy_body->loop_header = true;

   agx_block_add_successor(entry, outer_hdr);
   agx_block_add_successor(outer_hdr, inner_pre);
   agx_block_add_successor(inner_pre, inner_body);
   agx_block_add_successor(inner_body, inner_body);
   agx_block_add_successor(inner_body, outer_latch);
   agx_block_add_successor(outer_latch, outer_hdr);
   agx_block_add_successor(outer_latch, mid);
   agx_block_add_successor(mid, greedy_body);
   agx_block_add_successor(greedy_body, greedy_body);
   agx_block_add_successor(greedy_body, exit);

   b->cursor = agx_after_block(entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index coords_reg = agx_register(8, AGX_SIZE_32);
   coords_reg.channels_m1 = 1;
   agx_preload_to(b, coords, coords_reg);
   agx_index lod_entry = agx_mov(b, agx_uniform(14, AGX_SIZE_16));
   agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   b->cursor = agx_after_block(inner_pre);
   agx_index lod_pre = agx_mov(b, agx_uniform(16, AGX_SIZE_16));

   /* Inner loop: repeated mov_imm, mov u*, and two PACK_SAMPLER_LOD_AGX3
    * (one consuming lod_pre which dies in inner_pre once hoisted, one
    * consuming lod_entry defined before inner_pre). */
   b->cursor = agx_after_block(inner_body);
   agx_index k1 = agx_mov_imm(b, 32, 0x3333);
   agx_index k2 = agx_mov_imm(b, 32, 0x3333);
   agx_index u1 = agx_mov(b, agx_uniform(20, AGX_SIZE_32));
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p1, lod_pre);
   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_pack_sampler_lod_agx3_to(b, p2, lod_entry);
   agx_index s1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *t1 = agx_texture_sample_to(
      b, s1, coords, p1, agx_zero(), agx_immediate(0), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   t1->memory_is_packed = true;
   agx_index s2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *t2 = agx_texture_sample_to(
      b, s2, coords, p2, agx_zero(), agx_immediate(1), agx_zero(), agx_null(),
      AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false,
      AGX_GATHER_NONE, false);
   t2->memory_is_packed = true;
   agx_index inner_sum =
      agx_iadd(b, agx_iadd(b, seed, k1, 0), agx_iadd(b, k2, u1, 0), 0);

   b->cursor = agx_after_block(outer_latch);
   /* Use k2 outside inner_body (escaping merged value) and another u1 copy. */
   agx_index u2 = agx_mov(b, agx_uniform(20, AGX_SIZE_32));
   agx_index outer_sum =
      agx_iadd(b, agx_iadd(b, inner_sum, k2, 0), u2, 0);

   /* Mid block: peak demand sets the budget tightly so inner_body hoists cleanly
    * (including its 8-half vec4 sample width) while greedy_body fails batch
    * hoisting (too many groups) and accepts one repeated group greedily. */
   b->cursor = agx_after_block(mid);
   agx_index mid_acc = outer_sum;
   agx_index mid_live[18];
   for (unsigned i = 0; i < 18; ++i)
      mid_live[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   for (unsigned i = 0; i < 18; ++i)
      mid_acc = agx_iadd(b, mid_acc, mid_live[i], 0);

   b->cursor = agx_after_block(greedy_body);
   agx_index g_acc = mid_acc;
   agx_index g_live[15];
   for (unsigned i = 0; i < 15; ++i)
      g_live[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   /* High-frequency repeated constant (count = 3) + 5 distinct constants. */
   agx_index hot1 = agx_mov_imm(b, 32, 0x7777);
   agx_index hot2 = agx_mov_imm(b, 32, 0x7777);
   agx_index hot3 = agx_mov_imm(b, 32, 0x7777);
   g_acc = agx_iadd(b, g_acc, hot1, 0);
   g_acc = agx_iadd(b, g_acc, hot2, 0);
   g_acc = agx_iadd(b, g_acc, hot3, 0);
   for (unsigned i = 0; i < 5; ++i) {
      agx_index cold = agx_mov_imm(b, 32, 0x8000 + i);
      g_acc = agx_iadd(b, g_acc, cold, 0);
   }
   for (unsigned i = 0; i < 15; ++i)
      g_acc = agx_iadd(b, g_acc, g_live[i], 0);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, g_acc);
   agx_unit_test(b, s1);
   agx_unit_test(b, s2);
   agx_unit_test(b, lod_entry);

   agx_compute_liveness(b->shader);
   unsigned base = agx_calc_register_demand(b->shader, false);

   EXPECT_TRUE(agx_opt_licm(b->shader, base, base + 2));
   expect_liveness_matches_fresh(b->shader);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), base);
   /* Inner loop hoisted its constants/packs; greedy_body hoisted hot group. */
   EXPECT_EQ(count(inner_body, AGX_OPCODE_MOV_IMM), 0u);
   EXPECT_EQ(count(inner_body, AGX_OPCODE_PACK_SAMPLER_LOD_AGX3), 0u);
   EXPECT_LT(count(greedy_body, AGX_OPCODE_MOV_IMM), 8u);
   ralloc_free(mem);
}

/* Verify that incremental dominator uniform CSE rejects merging a 64-half
 * constrained copy into an unconstrained copy already live across a sibling
 * block whose 64-half bank is full, while accepting an independent safe group
 * in greedy fallback and leaving liveness exact bit-for-bit. */
TEST(OptLicm, IncrementalDomCseMatchesFreshLivenessAndBankTightening)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G18G;
   key.dev.emit_agx3d = true;
   b->shader->key = &key;
   b->shader->has_spill_pcopy_reserved = true;

   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b_sib = agx_test_block(b->shader);
   agx_block *b_use = agx_test_block(b->shader);
   agx_block *b_merge = agx_test_block(b->shader);
   agx_block_add_successor(b0, b_sib);
   agx_block_add_successor(b0, b_use);
   agx_block_add_successor(b_sib, b_merge);
   agx_block_add_successor(b_use, b_merge);

   /* b0 defines c0 = mov u0 (used only by ALU in b_sib -> limit 128 on G18G)
    * and safe0 = mov u2 (safe to merge). Also 27 G18G 64-half-constrained
    * coords (54 halves + 8 reserved = 62 halves live in b_sib; + width 2 = 64). */
   b->cursor = agx_after_block(b0);
   agx_index c0 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index safe0 = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_index coords[27];
   for (unsigned i = 0; i < 27; ++i)
      coords[i] = agx_mov(b, agx_uniform(10 + 2 * i, AGX_SIZE_32));

   /* b_sib uses c0 as plain ALU (so c0 is already live across b_sib) and uses
    * all 27 64-half coords as G18G texture loads (filling the 64-half bank). */
   b->cursor = agx_after_block(b_sib);
   agx_index sib_acc = agx_iadd(b, c0, safe0, 0);
   for (unsigned i = 0; i < 27; ++i) {
      agx_index t = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, t, coords[i], agx_immediate(0), agx_immediate(0),
                          agx_immediate(0), agx_immediate(0), agx_null(),
                          AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, t);
      sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned c = 1; c < 4; ++c)
         sp->dest[c] = agx_null();
      sib_acc = agx_iadd(b, sib_acc, sp->dest[0], 0);
   }
   agx_unit_test(b, sib_acc);

   /* b_use repeats mov u0 as a 64-half-constrained texture coord (merging into
    * c0 would tighten c0's limit from 128 to 64 and overflow b_sib's 64-half
    * bank!) AND repeats mov u2 as plain ALU (must still merge via greedy). */
   b->cursor = agx_after_block(b_use);
   agx_index c2 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index t2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, t2, c2, agx_immediate(0), agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_null(),
                       AGX_DIM_1D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
   agx_instr *sp2 = agx_split(b, 4, t2);
   sp2->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   for (unsigned c = 1; c < 4; ++c)
      sp2->dest[c] = agx_null();
   agx_index safe1 = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_unit_test(b, agx_iadd(b, sp2->dest[0], safe1, 0));

   b->cursor = agx_after_block(b_merge);
   agx_index safe2 = agx_mov(b, agx_uniform(2, AGX_SIZE_32));
   agx_unit_test(b, safe2);

   EXPECT_TRUE(agx_opt_cse_uniform_dom(b->shader, 160, 160));
   expect_liveness_matches_fresh(b->shader);
   /* c2 in b_use must stay unmerged (1 uniform mov left in b_use), while safe1
    * and safe2 must both be merged into safe0 (0 uniform movs in b_merge). */
   EXPECT_EQ(count_uniform_mov(b_use), 1u);
   EXPECT_EQ(count_uniform_mov(b_merge), 0u);
   ralloc_free(mem);
}

/* Negative control for issue #1917: post-spill LICM and dominator uniform CSE
 * on a large multi-loop compute shader must evaluate trials locally rather than
 * recomputing whole-program liveness, demand, and bank limits per trial. */
TEST(OptLicm, LargeMultiLoopPostSpillLicmAndDomCseScaleLocally)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;
   b->shader->has_spill_pcopy_reserved = true;

   const unsigned nr_filler_blocks = 120;
   const unsigned instrs_per_filler = 500;
   const unsigned nr_loops = 80;

   agx_block *prev_blk = agx_start_block(b->shader);
   b->cursor = agx_after_block(prev_blk);
   agx_index base_u = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index acc = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   acc = agx_iadd(b, acc, base_u, 0);

   /* Background body (~60k instructions across 120 blocks with uniform copies
    * and a 192-half file ceiling matching #1917's large spilling compute
    * shaders, activating full bank-limit checks and sparse liveness). */
   for (unsigned fb = 0; fb < nr_filler_blocks; ++fb) {
      agx_block *blk = agx_test_block(b->shader);
      agx_block_add_successor(prev_blk, blk);
      b->cursor = agx_after_block(blk);
      agx_index u = agx_mov(b, agx_uniform(2 + (fb % 16) * 2, AGX_SIZE_32));
      acc = agx_iadd(b, acc, u, 0);
      for (unsigned i = 0; i < instrs_per_filler; ++i)
         acc = agx_iadd(b, acc, agx_immediate(1), 0);
      prev_blk = blk;
   }

   /* 80 sequential loops: even loops hoist cleanly in batch; odd loops exceed
    * file_regs on batch hoist and trigger greedy fallback trials. */
   std::vector<agx_block *> hoist_bodies;
   for (unsigned l = 0; l < nr_loops; ++l) {
      agx_block *pre = agx_test_block(b->shader);
      agx_block *body = agx_test_block(b->shader);
      agx_block *latch = agx_test_block(b->shader);
      body->loop_header = true;
      agx_block_add_successor(prev_blk, pre);
      agx_block_add_successor(pre, body);
      agx_block_add_successor(body, latch);
      agx_block_add_successor(latch, body);

      b->cursor = agx_after_block(body);
      if ((l & 1) == 0) {
         agx_index k1 = agx_mov_imm(b, 32, 0x1000 + l);
         agx_index k2 = agx_mov_imm(b, 32, 0x1000 + l);
         agx_index u = agx_mov(b, agx_uniform(64 + (l % 8) * 2, AGX_SIZE_32));
         acc = agx_iadd(b, acc, agx_iadd(b, k1, k2, 0), 0);
         acc = agx_iadd(b, acc, u, 0);
         hoist_bodies.push_back(body);
      } else {
         /* Fill near the 192-half ceiling so batch hoist fails and greedy
          * trials run for repeated constants/uniforms. */
         agx_index live[87];
         for (unsigned i = 0; i < 87; ++i)
            live[i] = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
         for (unsigned g = 0; g < 6; ++g) {
            agx_index a = agx_mov_imm(b, 32, 0x2000 + l * 16 + g);
            agx_index c = agx_mov_imm(b, 32, 0x2000 + l * 16 + g);
            acc = agx_iadd(b, acc, agx_iadd(b, a, c, 0), 0);
         }
         for (unsigned i = 0; i < 87; ++i)
            acc = agx_iadd(b, acc, live[i], 0);
      }

      agx_block *after = agx_test_block(b->shader);
      agx_block_add_successor(body, after);
      prev_blk = after;
   }

   /* Dominated uniform copies at the tail for agx_opt_cse_uniform_dom(). */
   agx_block *tail = agx_test_block(b->shader);
   agx_block_add_successor(prev_blk, tail);
   b->cursor = agx_after_block(tail);
   for (unsigned i = 0; i < 16; ++i) {
      agx_index u = agx_mov(b, agx_uniform(2 + i * 2, AGX_SIZE_32));
      acc = agx_iadd(b, acc, u, 0);
   }
   agx_unit_test(b, acc);

   agx_compute_liveness(b->shader);
   unsigned base_demand = agx_calc_register_demand(b->shader, false);

   auto t0 = std::chrono::steady_clock::now();
   bool licm_changed = agx_opt_licm(b->shader, base_demand, base_demand + 2);
   bool cse_changed =
      agx_opt_cse_uniform_dom(b->shader, base_demand, base_demand + 2);
   auto t1 = std::chrono::steady_clock::now();
   auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

   EXPECT_TRUE(licm_changed);
   EXPECT_TRUE(cse_changed);
   for (agx_block *body : hoist_bodies) {
      EXPECT_EQ(count(body, AGX_OPCODE_MOV_IMM), 0u);
      EXPECT_EQ(count_uniform_mov(body), 0u);
   }
   expect_liveness_matches_fresh(b->shader);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), base_demand);

   RecordProperty("elapsed_ms", (int)elapsed_ms);
   /* On unmodified aurora-wip (whole-program liveness + demand + bank limits
    * per trial), this takes ~2 seconds; with incremental local tracking it
    * finishes in tens of milliseconds. */
   EXPECT_LT(elapsed_ms, 750) << "LICM + dom-CSE took " << elapsed_ms << " ms";
   ralloc_free(mem);
}
