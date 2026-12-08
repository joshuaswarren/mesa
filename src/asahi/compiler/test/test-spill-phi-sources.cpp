/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "agx_test.h"

/*
 * Phis whose incoming value is spilled on one edge.
 *
 * entry -> {then, els} -> merge -> tail. A phi in merge takes `incoming` from
 * then and x from els. els holds more values than the register file at its
 * end, and x, read only by the phi, is the value furthest from its next use
 * there, so x leaves the register file in els.
 */

namespace {

class SpillPhiSources : public testing::Test {
 protected:
   SpillPhiSources()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      entry = agx_start_block(b->shader);
      then = agx_test_block(b->shader);
      els = agx_test_block(b->shader);
      merge = agx_test_block(b->shader);
      tail = agx_test_block(b->shader);
      agx_block_add_successor(entry, then);
      agx_block_add_successor(entry, els);
      agx_block_add_successor(then, merge);
      agx_block_add_successor(els, merge);
      agx_block_add_successor(merge, tail);
   }

   ~SpillPhiSources()
   {
      ralloc_free(mem);
   }

   agx_index u(unsigned i)
   {
      return agx_uniform(2 * i, AGX_SIZE_32);
   }

   /* A value that cannot be computed again */
   agx_index leaf(unsigned i)
   {
      return agx_dfdx(b, u(i));
   }

   /* Builds the program with the phi read at the start of merge, or only in
    * tail after values that keep merge busy. Returns the phi.
    */
   agx_instr *build(agx_index incoming, bool read_in_merge)
   {
      b->cursor = agx_after_block(entry);
      agx_index x = leaf(1);

      b->cursor = agx_after_block(els);
      agx_index t[8];
      for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
         t[i] = leaf(10 + i);
      for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
         agx_unit_test(b, t[i]);

      b->cursor = agx_after_block(merge);
      agx_index p = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, p, 2);
      phi->src[0] = incoming;
      phi->src[1] = x;

      if (read_in_merge)
         agx_unit_test(b, p);

      agx_index m[4];
      for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
         m[i] = leaf(30 + i);
      for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
         agx_unit_test(b, m[i]);

      b->cursor = agx_after_block(tail);
      agx_unit_test(b, p);
      return phi;
   }

   /* 16 halves: 24 less the 8 kept for memory swaps. els holds x and eight
    * 32-bit values, two halves over. */
   void spill()
   {
      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, false);
   }

   agx_instr *phi_in(agx_block *block)
   {
      agx_foreach_phi_in_block(block, I)
         return I;
      return NULL;
   }

   unsigned memory_writes(agx_block *block)
   {
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
            n++;
      }
      return n;
   }

   unsigned fills(agx_block *block)
   {
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            n++;
      }
      return n;
   }

   void *mem;
   agx_builder *b;
   agx_shader_key key = {};
   agx_block *entry, *then, *els, *merge, *tail;
};

} // namespace

/* A spilled phi keeps its uniform and immediate sources. Parallel copy
 * lowering writes them to the phi's slot on the edge. No memory variable is
 * made for them at the start of the program, where it would stay live until
 * the phi, and the edge would copy it from memory to memory.
 */
TEST_F(SpillPhiSources, SpilledPhiKeepsUniformSource)
{
   agx_instr *phi = build(u(20), false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_EQ(phi->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(phi->src[0].value, 40u);
   EXPECT_TRUE(phi->src[1].memory);
   EXPECT_EQ(memory_writes(entry), 0u);
   EXPECT_TRUE(b->shader->has_spill_pcopy_reserved);
}

TEST_F(SpillPhiSources, SpilledPhiKeepsImmediateSource)
{
   agx_instr *phi = build(agx_immediate(9), false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_EQ(phi->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi->src[0].value, 9u);
   EXPECT_EQ(memory_writes(entry), 0u);
}

/* A uniform the program writes is read where the phi's value is defined, at
 * the start of the program, so it still goes to memory there.
 */
TEST_F(SpillPhiSources, WrittenUniformIsCopiedAtTheStart)
{
   b->cursor = agx_before_block(entry);
   agx_uniform_store(b, agx_mov_imm(b, 32, 5), agx_immediate(60), 1);

   agx_instr *phi = build(u(20), false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_TRUE(phi->src[0].memory);
   EXPECT_EQ(memory_writes(entry), 1u);
}

/* A phi read in its own block stays in registers although x was spilled: x is
 * filled on its edge in place of a fill before the read, and nothing is
 * written to memory for the uniform's edge.
 */
TEST_F(SpillPhiSources, PhiReadInItsBlockStaysInRegisters)
{
   agx_instr *phi = build(u(20), true);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_FALSE(phi->dest[0].memory);
   EXPECT_EQ(phi->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_FALSE(phi->src[1].memory);
   EXPECT_EQ(fills(els), 1u);
   EXPECT_EQ(fills(merge), 0u);
   EXPECT_EQ(memory_writes(then), 0u);
   EXPECT_EQ(memory_writes(merge), 0u);
}

/* Without the read in merge the phi is spilled, as before, and read from its
 * slot in tail.
 */
TEST_F(SpillPhiSources, PhiReadOnlyLaterIsSpilled)
{
   agx_instr *phi = build(u(20), false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_EQ(fills(tail), 1u);
}

/* A rematerializable small mov_imm SSA source folds directly into a spilled
 * phi as an immediate instead of emitting a function-entry spill store. */
TEST_F(SpillPhiSources, SpilledPhiFoldsSmallMovImmSource)
{
   b->cursor = agx_after_block(then);
   agx_index k = agx_mov_imm(b, 32, 7);
   agx_instr *phi = build(k, false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_EQ(phi->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi->src[0].value, 7u);
   EXPECT_EQ(memory_writes(entry), 0u);
   EXPECT_EQ(memory_writes(then), 0u);
}

/* A rematerializable scalar uniform mov SSA source folds directly into a
 * spilled phi as a uniform when uniforms are not written. */
TEST_F(SpillPhiSources, SpilledPhiFoldsUniformMovSource)
{
   b->cursor = agx_after_block(then);
   agx_index uv = agx_mov(b, u(20));
   agx_instr *phi = build(uv, false);
   spill();

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_TRUE(phi->dest[0].memory);
   EXPECT_EQ(phi->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(phi->src[0].value, 40u);
   EXPECT_EQ(memory_writes(entry), 0u);
   EXPECT_EQ(memory_writes(then), 0u);
}

/* Multiple spilled phis sharing an unspilled predecessor value or a
 * non-foldable remat each spill that source only once, while 32-bit
 * immediates fold directly onto spilled phis without an entry spill. */
TEST_F(SpillPhiSources, SpilledPhisDeduplicateSharedPredAndLargeImmSpills)
{
   b->cursor = agx_after_block(entry);
   agx_index x1 = leaf(1);
   agx_index x2 = leaf(2);
   agx_index big = agx_mov_imm(b, 32, 0x3f800000u);
   agx_index sr = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);

   b->cursor = agx_after_block(then);
   agx_index y = leaf(3);

   b->cursor = agx_after_block(els);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);

   b->cursor = agx_after_block(merge);
   agx_index p1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi1 = agx_phi_to(b, p1, 2);
   phi1->src[0] = y;
   phi1->src[1] = x1;

   agx_index p2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi2 = agx_phi_to(b, p2, 2);
   phi2->src[0] = y;
   phi2->src[1] = x2;

   agx_index p3 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi3 = agx_phi_to(b, p3, 2);
   phi3->src[0] = big;
   phi3->src[1] = x1;

   agx_index p4 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi4 = agx_phi_to(b, p4, 2);
   phi4->src[0] = big;
   phi4->src[1] = x2;

   agx_index p5 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi5 = agx_phi_to(b, p5, 2);
   phi5->src[0] = sr;
   phi5->src[1] = x1;

   agx_index p6 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi6 = agx_phi_to(b, p6, 2);
   phi6->src[0] = sr;
   phi6->src[1] = x2;

   agx_index m[4];
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      m[i] = leaf(30 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      agx_unit_test(b, m[i]);

   b->cursor = agx_after_block(tail);
   agx_unit_test(b, p1);
   agx_unit_test(b, p2);
   agx_unit_test(b, p3);
   agx_unit_test(b, p4);
   agx_unit_test(b, p5);
   agx_unit_test(b, p6);

   spill();

   /* big folds directly onto phi3 & phi4; sr is spilled once at entry (shared
    * by phi5 & phi6); y is resident in a GPR at the end of then and fits the
    * edge budget, so both phi1 and phi2 keep y as a direct GPR source with
    * zero spill stores in then (parallel copy lowering writes y directly into
    * each phi's slot). */
   EXPECT_TRUE(phi3->dest[0].memory);
   EXPECT_EQ(phi3->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi3->src[0].size, AGX_SIZE_32);
   EXPECT_EQ(phi3->src[0].value, 0x3f800000u);
   EXPECT_TRUE(phi4->dest[0].memory);
   EXPECT_EQ(phi4->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi4->src[0].value, 0x3f800000u);
   EXPECT_EQ(memory_writes(then), 0u);
   EXPECT_EQ(memory_writes(entry), 1u);

   unsigned gpr_phi_srcs = 0;
   agx_foreach_phi_in_block(merge, phi) {
      if (phi->dest[0].memory && phi->src[0].type == AGX_INDEX_NORMAL &&
          !phi->src[0].memory)
         gpr_phi_srcs++;
   }
   EXPECT_EQ(gpr_phi_srcs, 2u);
}

/* When a predecessor spills a value for a phi in succ and the same value is
 * also live-in spilled in succ->S_entry, insert_coupling_code() must not emit
 * a second redundant spill store on the (pred, succ) edge. */
TEST_F(SpillPhiSources, PredPhiSpillReusedByLiveInSEntry)
{
   b->cursor = agx_after_block(entry);
   agx_index x = leaf(1);
   agx_index y = leaf(2);

   b->cursor = agx_after_block(els);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);

   b->cursor = agx_after_block(merge);
   agx_index p = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, p, 2);
   phi->src[0] = y;
   phi->src[1] = x;

   agx_index m[8];
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      m[i] = leaf(30 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      agx_unit_test(b, m[i]);

   /* Reading y in tail keeps y live across merge and puts y in merge->S_entry
    * (because els spilled y). */
   b->cursor = agx_after_block(tail);
   agx_unit_test(b, p);
   agx_unit_test(b, y);

   spill();

   /* Both then and els spill y; anticipated spill hoisting collapses them into
    * a single converged spill store in entry with zero stores in then (els
    * still has its own spill of x). */
   EXPECT_EQ(memory_writes(entry), 1u);
   EXPECT_EQ(memory_writes(then), 0u);
   EXPECT_EQ(memory_writes(els), 1u);
}

/* Anticipated spill stores across nested if/else branches hoist to the
 * outermost dominating branch where the value is still resident in a GPR,
 * eliminating duplicate stores across sibling else blocks. */
TEST_F(SpillPhiSources, HoistsAnticipatedSpillsAcrossNestedBranches)
{
   /* Build: entry -> (outer_then, outer_else),
    *        outer_then -> (inner_then, inner_else) -> inner_merge -> outer_merge,
    *        outer_else -> outer_merge. */
   agx_builder *sb = agx_test_builder(mem);
   agx_context *sh = sb->shader;
   sh->key = &key;
   sh->stage = MESA_SHADER_COMPUTE;
   sh->any_cf = true;

   agx_block *b_entry = agx_start_block(sh);
   agx_block *b_othen = agx_test_block(sh);
   agx_block *b_ithen = agx_test_block(sh);
   agx_block *b_ielse = agx_test_block(sh);
   agx_block *b_imerge = agx_test_block(sh);
   agx_block *b_oelse = agx_test_block(sh);
   agx_block *b_omerge = agx_test_block(sh);

   agx_block_add_successor(b_entry, b_othen);
   agx_block_add_successor(b_entry, b_oelse);
   agx_block_add_successor(b_othen, b_ithen);
   agx_block_add_successor(b_othen, b_ielse);
   agx_block_add_successor(b_ithen, b_imerge);
   agx_block_add_successor(b_ielse, b_imerge);
   agx_block_add_successor(b_imerge, b_omerge);
   agx_block_add_successor(b_oelse, b_omerge);

   sb->cursor = agx_after_block(b_entry);
   agx_index y = agx_dfdx(sb, u(1));

   /* Inner then branch spikes pressure and evicts y to memory. */
   sb->cursor = agx_after_block(b_ithen);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = agx_dfdx(sb, u(10 + i));
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(sb, t[i]);

   /* Outer merge reads y after spilling pressure so both outer_else and
    * inner_else would otherwise emit duplicate coupling spills for y. */
   sb->cursor = agx_after_block(b_omerge);
   agx_index m[8];
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      m[i] = agx_dfdx(sb, u(30 + i));
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      agx_unit_test(sb, m[i]);
   agx_unit_test(sb, y);

   agx_compute_liveness(sh);
   agx_spill(sh, 24, false);

   EXPECT_EQ(memory_writes(b_entry), 1u);
   EXPECT_EQ(memory_writes(b_othen), 0u);
   EXPECT_EQ(memory_writes(b_ithen), 0u);
   EXPECT_EQ(memory_writes(b_ielse), 0u);
   EXPECT_EQ(memory_writes(b_oelse), 0u);
}

/* A value defined before a loop and spilled inside the loop header on every
 * path is hoisted out to the unique forward loop preheader. Reading y inside
 * the header after the pressure spike keeps y in W_entry(hdr) so the spiller
 * would otherwise emit an in-loop spill store on every iteration. */
TEST_F(SpillPhiSources, HoistsAnticipatedSpillsToUniqueLoopPreheader)
{
   agx_builder *sb = agx_test_builder(mem);
   agx_context *sh = sb->shader;
   sh->key = &key;
   sh->stage = MESA_SHADER_COMPUTE;
   sh->any_cf = true;

   agx_block *pre = agx_start_block(sh);
   agx_block *hdr = agx_test_block(sh);
   agx_block *body = agx_test_block(sh);
   agx_block *exit_blk = agx_test_block(sh);
   hdr->loop_header = true;

   agx_block_add_successor(pre, hdr);
   agx_block_add_successor(hdr, body);
   agx_block_add_successor(hdr, exit_blk);
   agx_block_add_successor(body, hdr);

   sb->cursor = agx_after_block(pre);
   agx_index y = agx_dfdx(sb, u(1));

   /* Header spikes pressure before reading y, so y enters W_entry(hdr) and is
    * evicted inside the header unless anticipated spill hoisting moves its
    * spill store to the unique preheader. */
   sb->cursor = agx_after_block(hdr);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = agx_dfdx(sb, u(10 + i));
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(sb, t[i]);
   agx_unit_test(sb, y);

   sb->cursor = agx_after_block(exit_blk);
   agx_unit_test(sb, y);

   agx_compute_liveness(sh);
   agx_spill(sh, 24, false);
   agx_compute_liveness(sh);

   EXPECT_LE(agx_calc_register_demand(sh, false), 24u);
   EXPECT_EQ(memory_writes(pre), 1u);
   EXPECT_EQ(memory_writes(hdr), 0u);
   EXPECT_EQ(memory_writes(body), 0u);
}

/* A non-rematerializable value that is already spilled on every predecessor
 * of a merge block and not read in the merge block itself should stay spilled
 * across the merge instead of forcing an eager edge fill on predecessors where
 * it is not resident. */
TEST_F(SpillPhiSources, MergeBlockSkipsAlreadySpilledUnusedValue)
{
   b->cursor = agx_after_block(entry);
   agx_index x = leaf(1);
   agx_index e[8];
   for (unsigned i = 0; i < ARRAY_SIZE(e); ++i)
      e[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(e); ++i)
      agx_unit_test(b, e[i]);

   /* then reloads x, so x is in W_exit(then) and S_exit(then). */
   b->cursor = agx_after_block(then);
   agx_unit_test(b, x);

   /* els does not read x, so x is only in S_exit(els). */
   b->cursor = agx_after_block(els);
   agx_unit_test(b, leaf(20));

   /* merge has ample register room, but does not read x itself. */
   b->cursor = agx_after_block(merge);
   agx_unit_test(b, leaf(21));

   b->cursor = agx_after_block(tail);
   agx_unit_test(b, x);

   spill();
   agx_compute_liveness(b->shader);

   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   EXPECT_EQ(fills(els), 0u);
   EXPECT_EQ(fills(tail), 1u);
}

/* An all-predecessor live-in that is rematerializable (or already spilled on
 * every predecessor) and not read in the merge block costs zero edge spills if
 * dropped from W_entry. It must compete in candidate order instead of
 * unconditionally crowding out a merge-block phi read in this block. */
TEST_F(SpillPhiSources, MergeBlockDemotesUnusedRematForNearPhi)
{
   b->cursor = agx_after_block(entry);
   agx_index a[7];
   for (unsigned i = 0; i < ARRAY_SIZE(a); ++i)
      a[i] = leaf(1 + i);
   agx_index k = agx_mov_imm(b, 32, 0x3f800000u);

   /* Both `then` and `els` keep a[0..6] (14h) and remat `k` (2h) resident in
    * W_exit (16h total, matching the 24h - 8h spill budget). */
   b->cursor = agx_after_block(then);
   agx_unit_test(b, k);
   b->cursor = agx_after_block(els);
   agx_unit_test(b, k);

   /* `merge` reads phi(a[0], a[1]) immediately while `k` is only read later in
    * `tail`. */
   b->cursor = agx_after_block(merge);
   agx_index p = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, p, 2);
   phi->src[0] = a[0];
   phi->src[1] = a[1];
   agx_unit_test(b, p);

   b->cursor = agx_after_block(tail);
   for (unsigned i = 0; i < ARRAY_SIZE(a); ++i)
      agx_unit_test(b, a[i]);
   agx_unit_test(b, k);

   spill();
   agx_compute_liveness(b->shader);

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_FALSE(phi->dest[0].memory);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   EXPECT_EQ(memory_writes(then), 0u);
   EXPECT_EQ(memory_writes(els), 0u);
   EXPECT_EQ(fills(merge), 0u);
}

/* A value live into a loop header that is evicted before every backedge must
 * not be kept in W_entry(header), otherwise the backedge reloads it on every
 * iteration even when its in-loop use sits on a cold path. */
TEST_F(SpillPhiSources, LoopHeaderPrunesBackedgeEvictedValue)
{
   ralloc_free(mem);
   mem = ralloc_context(NULL);
   b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *pre = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *cold = agx_test_block(b->shader);
   agx_block *hot = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;

   agx_block_add_successor(pre, header);
   agx_block_add_successor(header, cold);
   agx_block_add_successor(header, hot);
   agx_block_add_successor(cold, latch);
   agx_block_add_successor(hot, latch);
   agx_block_add_successor(latch, header);
   agx_block_add_successor(latch, exit);

   b->cursor = agx_after_block(pre);
   agx_index x = leaf(1);

   b->cursor = agx_after_block(header);
   agx_unit_test(b, leaf(2));

   b->cursor = agx_after_block(cold);
   agx_unit_test(b, x);

   b->cursor = agx_after_block(hot);
   agx_unit_test(b, leaf(3));

   /* Latch fills the register file (8 * 2 = 16 halves), evicting x before the
    * backedge latch -> header. */
   b->cursor = agx_after_block(latch);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, x);

   spill();
   agx_compute_liveness(b->shader);

   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   EXPECT_EQ(fills(latch), 0u);
   EXPECT_EQ(fills(cold), 1u);
}

/* Verify constant-width boundaries for spilled phi immediates:
 *  - Pre-folded 16-bit immediate (e.g. optimizer-produced #65535.abs) on a
 *    32-bit spilled phi passes agx_validate().
 *  - 16-bit MOV_IMM (> 255) folds directly onto a 16-bit spilled phi.
 *  - 64-bit MOV_IMM (> 255) does NOT fold onto a 64-bit spilled phi (falls
 *    back to an entry remat spill). */
TEST_F(SpillPhiSources, SpilledPhiImmediateWidthBoundaries)
{
   b->cursor = agx_after_block(entry);
   agx_index x32 = leaf(1);
   agx_index x16 = agx_dfdx(b, agx_uniform(4, AGX_SIZE_16));
   agx_index x64 = agx_temp(b->shader, AGX_SIZE_64);
   agx_iadd_to(b, x64, agx_uniform(6, AGX_SIZE_64), agx_uniform(10, AGX_SIZE_64), 0);
   agx_index imm16 = agx_mov_imm(b, 16, 0xabcdu);
   agx_index imm64 = agx_mov_imm(b, 64, UINT64_C(0x123456789abcdef0));

   b->cursor = agx_after_block(els);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);

   b->cursor = agx_after_block(merge);
   agx_index p32 = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi32 = agx_phi_to(b, p32, 2);
   phi32->src[0] = agx_abs(agx_immediate(0xffffu));
   phi32->src[1] = x32;

   agx_index p16 = agx_temp(b->shader, AGX_SIZE_16);
   agx_instr *phi16 = agx_phi_to(b, p16, 2);
   phi16->src[0] = imm16;
   phi16->src[1] = x16;

   agx_index p64 = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *phi64 = agx_phi_to(b, p64, 2);
   phi64->src[0] = imm64;
   phi64->src[1] = x64;

   agx_index m[8];
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      m[i] = leaf(30 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      agx_unit_test(b, m[i]);

   b->cursor = agx_after_block(tail);
   agx_unit_test(b, p32);
   agx_unit_test(b, p16);
   agx_unit_test(b, p64);

   spill();

   EXPECT_TRUE(phi32->dest[0].memory);
   EXPECT_EQ(phi32->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi32->src[0].value, 0xffffu);

   EXPECT_TRUE(phi16->dest[0].memory);
   EXPECT_EQ(phi16->src[0].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(phi16->src[0].size, AGX_SIZE_16);
   EXPECT_EQ(phi16->src[0].value, 0xabcdu);

   EXPECT_TRUE(phi64->dest[0].memory);
   EXPECT_EQ(phi64->src[0].type, AGX_INDEX_NORMAL);
   EXPECT_TRUE(phi64->src[0].memory);
   EXPECT_EQ(memory_writes(entry), 1u);
}

/* Under register pressure, cleanly evicting a value already in S avoids an
 * extra stack store and spill slot when the competing unspilled value's next
 * use is only slightly further away. */
TEST_F(SpillPhiSources, PrefersCleanEvictionOverNearbyDirtyValue)
{
   b->cursor = agx_after_block(entry);
   agx_index clean = leaf(1);

   /* First pressure spike (8 * 2 = 16 halves) forces `clean` into S. */
   agx_index a[8];
   for (unsigned i = 0; i < ARRAY_SIZE(a); ++i)
      a[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(a); ++i)
      agx_unit_test(b, a[i]);

   /* Reload `clean` into W while keeping it in S. */
   agx_unit_test(b, clean);

   /* Fill W with `clean` (in S), `dirty` (not in S), and 6 short-lived values,
    * then define one more value to force a single eviction. */
   agx_index dirty = leaf(2);
   agx_index f[6];
   for (unsigned i = 0; i < ARRAY_SIZE(f); ++i)
      f[i] = leaf(20 + i);
   agx_index trigger = leaf(3);

   agx_unit_test(b, trigger);
   for (unsigned i = 0; i < ARRAY_SIZE(f); ++i)
      agx_unit_test(b, f[i]);

   /* `clean` is used slightly sooner than `dirty`, well within the clean-evict
    * bias window, so `clean` should be cleanly evicted instead of spilling
    * `dirty`. */
   agx_unit_test(b, clean);
   agx_unit_test(b, leaf(30));
   agx_unit_test(b, leaf(31));
   agx_unit_test(b, dirty);

   spill();
   agx_compute_liveness(b->shader);

   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   EXPECT_EQ(memory_writes(entry), 1u);
}

/* A rematerializable SSA source (e.g. a mov_imm evicted in a predecessor) is
 * never spilled to scratch: materializing it into the phi's register along its
 * edge costs zero memory traffic. When all other sources stay resident and the
 * merge block has room in W_entry, the phi must remain in registers even if it
 * is only read in a later block. */
TEST_F(SpillPhiSources, PhiWithEvictedRematSourceStaysInRegisters)
{
   b->cursor = agx_after_block(entry);
   agx_index x = leaf(1);
   agx_index k = agx_mov_imm(b, 32, 0x3f800000u);

   /* Pressure spike in `then` evicts rematerializable `k` from then->W_exit
    * (without spilling `x`, which is only read on the `els` edge). */
   b->cursor = agx_after_block(then);
   agx_index t[8];
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      t[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(t); ++i)
      agx_unit_test(b, t[i]);

   /* `els` has no pressure spike, so `x` stays resident in els->W_exit. */
   b->cursor = agx_after_block(merge);
   agx_index p = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, p, 2);
   phi->src[0] = k;
   phi->src[1] = x;

   /* Do not read `p` in `merge`; keep `merge` within budget so `p` fits in
    * W_entry. */
   agx_index m[4];
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      m[i] = leaf(30 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(m); ++i)
      agx_unit_test(b, m[i]);

   b->cursor = agx_after_block(tail);
   agx_unit_test(b, p);

   spill();
   agx_compute_liveness(b->shader);

   phi = phi_in(merge);
   ASSERT_NE(phi, nullptr);
   EXPECT_FALSE(phi->dest[0].memory);
   EXPECT_FALSE(phi->src[0].memory);
   EXPECT_FALSE(phi->src[1].memory);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   EXPECT_EQ(memory_writes(entry), 0u);
   EXPECT_EQ(memory_writes(then), 0u);
   EXPECT_EQ(memory_writes(els), 0u);
   EXPECT_EQ(fills(tail), 0u);
}
