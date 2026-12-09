/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"

/*
 * The spiller reloads a value by repeating its arithmetic together with one
 * operand that left the register file, when that operand is arithmetic over
 * registers still in the file: v = ffma(c, k1, -(s * k2)) is computed again
 * from s and c instead of being filled from scratch.
 */

namespace {

struct counts {
   unsigned stores, fills, fmul, ffma;
};

class SpillRepeatPair : public testing::Test {
 protected:
   SpillRepeatPair()
   {
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
   }

   ~SpillRepeatPair()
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

   /* Spill to 16 halves: k = 24 less the 8 kept for memory swaps */
   void spill()
   {
      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, false);
      agx_compute_liveness(b->shader);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   }

   counts count()
   {
      counts c = {};
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
            c.stores++;
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            c.fills++;
         c.fmul += I->op == AGX_OPCODE_FMUL;
         c.ffma += I->op == AGX_OPCODE_FFMA;
      }
      return c;
   }

   agx_instr *def(agx_index v)
   {
      agx_foreach_instr_global(b->shader, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value == v.value)
               return I;
         }
      }
      return NULL;
   }

   /* Evict v at a peak of npeak more values where s, c and the q values stay
    * live, then read s, c and q before v and again after it, so v is the
    * value furthest from its next use at the peak and every other value is
    * in a register when v is reloaded.
    */
   void use_after_peak(agx_index v, agx_index s, agx_index c, agx_index *q,
                       unsigned nq, unsigned npeak = 2)
   {
      agx_index peak[4];
      for (unsigned i = 0; i < npeak; ++i)
         peak[i] = leaf(30 + i);
      for (unsigned i = 0; i < npeak; ++i)
         agx_unit_test(b, peak[i]);
      agx_unit_test(b, s);
      agx_unit_test(b, c);
      for (unsigned i = 0; i < nq; ++i)
         agx_unit_test(b, q[i]);

      agx_unit_test(b, v);

      agx_unit_test(b, s);
      agx_unit_test(b, c);
      for (unsigned i = 0; i < nq; ++i)
         agx_unit_test(b, q[i]);
   }

   void *mem;
   agx_builder *b;
   agx_shader_key key = {};
};

} // namespace

TEST_F(SpillRepeatPair, RepeatsOperandWithModifiers)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_instr *t =
      agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_abs(s), u(2));
   t->saturate = true;
   agx_index v = agx_ffma(b, c, u(3), agx_neg(t->dest[0]));
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   /* The originals feed only the dead store, so only the repeats are left */
   EXPECT_EQ(n.fmul, 1u);
   EXPECT_EQ(n.ffma, 1u);

   agx_instr *F = NULL;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FFMA)
         F = I;
   }
   ASSERT_NE(F, nullptr);
   EXPECT_TRUE(F->src[2].neg);
   EXPECT_FALSE(F->src[2].abs);
   EXPECT_EQ(F->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(F->src[1].value, 6u);

   agx_instr *M = def(F->src[2]);
   ASSERT_NE(M, nullptr);
   EXPECT_EQ(M->op, AGX_OPCODE_FMUL);
   EXPECT_TRUE(M->saturate);
   EXPECT_TRUE(M->src[0].abs);
   EXPECT_FALSE(M->src[0].neg);
   EXPECT_EQ(M->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(M->src[1].value, 4u);

   /* The operand is a value of its own read only by the repeat */
   EXPECT_NE(M->dest[0].value, t->dest[0].value);
}

TEST_F(SpillRepeatPair, SameOperandInTwoSlots)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, t, t, c);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_EQ(n.fmul, 1u);

   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FFMA) {
         EXPECT_EQ(I->src[0].value, I->src[1].value);
         EXPECT_EQ(def(I->src[0])->op, AGX_OPCODE_FMUL);
      }
   }
}

/* A constant operand that left the file is rematerialized for the repeat */
TEST_F(SpillRepeatPair, RematerializesConstantOperand)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index k = agx_mov_imm(b, 32, 0x3f7d70a4);
   agx_index v = agx_ffma(b, c, k, s);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_EQ(n.ffma, 1u);

   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FFMA) {
         agx_instr *K = def(I->src[1]);
         ASSERT_NE(K, nullptr);
         EXPECT_EQ(K->op, AGX_OPCODE_MOV_IMM);
         EXPECT_EQ(K->imm, 0x3f7d70a4u);
         EXPECT_NE(I->src[1].value, k.value);
      }
   }
}

TEST_F(SpillRepeatPair, RepeatsCopyWithRematerializableSource)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index seed = agx_mov_imm(b, 32, 0x3f000000);
   agx_index k = agx_mov_imm(b, 32, 0x3f7d70a4);
   agx_index copy = agx_mov(b, seed);
   agx_index v = agx_ffma(b, c, k, copy);
   agx_index q[3];
   for (unsigned i = 0; i < ARRAY_SIZE(q); ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, ARRAY_SIZE(q), 3);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   agx_foreach_instr_global(b->shader, I) {
      if (I->op != AGX_OPCODE_FFMA)
         continue;

      agx_instr *C = def(I->src[2]);
      ASSERT_NE(C, nullptr);
      ASSERT_EQ(C->op, AGX_OPCODE_MOV);
      EXPECT_NE(C->dest[0].value, copy.value);
      agx_instr *S = def(C->src[0]);
      ASSERT_NE(S, nullptr);
      ASSERT_EQ(S->op, AGX_OPCODE_MOV_IMM);
      EXPECT_EQ(S->imm, 0x3f000000u);
      EXPECT_NE(S->dest[0].value, seed.value);
   }
}

/* The leaf s is dead at the reload: computing the operand again would extend
 * its live range, so v is filled.
 */
TEST_F(SpillRepeatPair, DeadLeafIsFilled)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   /* s dies before the peak */
   agx_unit_test(b, s);
   agx_index p = leaf(8), r = leaf(9), w = leaf(10);
   agx_unit_test(b, p);
   agx_unit_test(b, r);
   agx_unit_test(b, w);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, q[i]);
   agx_unit_test(b, v);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, q[i]);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

/* A repeated DAG admits up to AGX_REPEAT_DAG_MAX (8) ops and stops once it
 * exceeds 8 ops.
 */
TEST_F(SpillRepeatPair, EightLevelsAreRepeated)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index cur = s;
   for (unsigned i = 0; i < 6; ++i)
      cur = agx_fadd(b, cur, u(10 + i));
   agx_index t = agx_fmul(b, cur, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, NineLevelsAreFilled)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index cur = s;
   for (unsigned i = 0; i < 7; ++i)
      cur = agx_fadd(b, cur, u(10 + i));
   agx_index t = agx_fmul(b, cur, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

TEST_F(SpillRepeatPair, UnrepeatableOperandIsFilled)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_dfdx(b, s);
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

TEST_F(SpillRepeatPair, RepeatsTwoMissingAluOperands)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t0 = agx_fmul(b, s, u(2));
   agx_index t1 = agx_fmul(b, c, u(3));
   agx_index v = agx_ffma(b, t0, u(4), t1);
   agx_index q[3];
   for (unsigned i = 0; i < 3; ++i)
      q[i] = leaf(5 + i);

   /* Leave room for both intermediate fmul results while reloading v. */
   use_after_peak(v, s, c, q, 3, 3);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_EQ(n.fmul, 2u);
   EXPECT_EQ(n.ffma, 1u);
}

/* With every register taken at the reload there is no room for the operand,
 * so v is filled.
 */
TEST_F(SpillRepeatPair, NoRoomForOperandIsFilled)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[5];
   for (unsigned i = 0; i < 5; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 5, 1);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

/* When an instruction reloads multiple spilled operands, scheduling a
 * repeatable reload before its unemitted siblings frees those siblings'
 * registers as temporary room for the repeat DAG. */
TEST_F(SpillRepeatPair, RepeatReloadUsesUnemittedSiblingRoom)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index base = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *col = agx_collect_to(b, base, 2);
   col->src[0] = s;
   col->src[1] = c;

   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(0),
                                      AGX_FORMAT_I32, 0x1, 0, false);
   ld->memory_can_reorder = true;

   agx_index other = leaf(2);
   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};

   agx_unit_test(b, v);
   agx_unit_test(b, other);

   /* Peak evicts `v` and `other` while keeping s, c, q[0..2] (10h) resident. */
   agx_index peak[3] = {leaf(20), leaf(21), leaf(22)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);

   /* At fadd(v, other): s+c+q[0..2]+v+other = 14h (k - dest_size = 14h), so
    * simultaneous room is only 2h (avail 4h < 6h for collect(4h)+v(2h)).
    * Emitting `v` before `other` frees other's 2h (avail 6h). */
   agx_index sum = agx_fadd(b, v, other);
   agx_unit_test(b, sum);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);

   spill();
   agx_compute_liveness(b->shader);

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);

   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 2u);
}

/* When a repeat reload fails only for temporary room and an unused
 * rematerializable value sits in W, evicting that remat at zero spill cost
 * unlocks the repeat reload without increasing register demand. */
TEST_F(SpillRepeatPair, RepeatReloadEvictsUnusedRematForTempRoom)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4] = {leaf(4), leaf(5), leaf(6), leaf(7)};
   agx_index k = agx_mov_imm(b, 32, 0x3f800000u);

   agx_unit_test(b, v);

   /* Peak evicts v while keeping s, c, q[0..3] (12h) resident. */
   agx_index peak[2] = {leaf(20), leaf(21)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);
   /* Materialize `k` into W right before v's use so W is completely full
    * (s+c+q[0..3]+k+v = 16h -> room = 0) unless `k` is evicted. */
   agx_unit_test(b, k);

   agx_unit_test(b, v);

   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);
   agx_unit_test(b, k);

   spill();
   agx_compute_liveness(b->shader);

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
}

/* When a repeat reload fails only for temporary room and no unused remat value
 * is available, evicting a far-next-use value that is already in S frees
 * temporary room at zero spill-store cost and avoids spilling the repeated
 * value to scratch. */
TEST_F(SpillRepeatPair, RepeatReloadEvictsAlreadySpilledForTempRoom)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4] = {leaf(4), leaf(5), leaf(6), leaf(7)};
   agx_index sp = leaf(8);

   agx_unit_test(b, v);

   /* Peak evicts both v and sp (sp enters S) while keeping s, c, q[0..3] (12h). */
   agx_index peak[2] = {leaf(20), leaf(21)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);

   /* Reload already-spilled `sp` into W right before v's use so W is full
    * (s+c+q[0..3]+sp+v = 16h -> room = 0) with no remat values in W. */
   agx_unit_test(b, sp);

   agx_unit_test(b, v);

   /* Keep sp's next use >= 16 cycles away so clean eviction is worthwhile. */
   for (unsigned r = 0; r < 4; ++r) {
      agx_unit_test(b, s);
      agx_unit_test(b, c);
      for (agx_index x : q)
         agx_unit_test(b, x);
   }
   agx_unit_test(b, sp);

   spill();
   agx_compute_liveness(b->shader);

   /* Only `sp` spills to scratch; `v` repeats via fmul + ffma. */
   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fmul, 2u);
   EXPECT_EQ(n.ffma, 2u);
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
}

/* When two repeated reloads for the same instruction depend on each other,
 * emit them in topological order (w before v) so neither falls back to scratch.
 */
TEST_F(SpillRepeatPair, OrdersDependentRepeatedReloadsTopologically)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index w = agx_fadd(b, s, u(9));
   agx_index t = agx_fmul(b, w, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[3];
   for (unsigned i = 0; i < 3; ++i)
      q[i] = leaf(4 + i);

   /* v and w are both evicted at the peak and both reloaded for x */
   agx_index peak[3] = {leaf(30), leaf(31), leaf(32)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 3; ++i)
      agx_unit_test(b, q[i]);

   agx_index x = agx_fadd(b, v, w);

   agx_unit_test(b, x);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 3; ++i)
      agx_unit_test(b, q[i]);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_EQ(n.fmul, 1u);
   EXPECT_EQ(n.ffma, 1u);

   int w_pos = -1, t_pos = -1, v_pos = -1, pos = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FADD && I->src[1].type == AGX_INDEX_UNIFORM &&
          I->src[1].value == 18u)
         w_pos = pos;
      if (I->op == AGX_OPCODE_FMUL)
         t_pos = pos;
      if (I->op == AGX_OPCODE_FFMA)
         v_pos = pos;
      pos++;
   }
   EXPECT_GE(w_pos, 0);
   EXPECT_LT(w_pos, t_pos);
   EXPECT_LT(t_pos, v_pos);
}

/* The deferred-lighting shape: s and c are read in a loop that needs every
 * other register, and v, live through the loop but read only after it, is
 * computed again after the loop instead of being spilled across it.
 */
TEST_F(SpillRepeatPair, LiveThroughLoopIsComputedAfterIt)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *header = agx_test_block(b->shader);
   agx_block *body = agx_test_block(b->shader);
   agx_block *exit = agx_test_block(b->shader);
   header->loop_header = true;
   agx_block_add_successor(entry, header);
   agx_block_add_successor(header, body);
   agx_block_add_successor(header, exit);
   agx_block_add_successor(body, header);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), agx_neg(t));

   b->cursor = agx_after_block(body);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   agx_index values[6];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = leaf(4 + i);
   for (agx_index value : values)
      agx_unit_test(b, value);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, v);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   unsigned exit_fmul = 0, exit_ffma = 0;
   agx_foreach_instr_in_block(exit, I) {
      exit_fmul += I->op == AGX_OPCODE_FMUL;
      exit_ffma += I->op == AGX_OPCODE_FFMA;
   }
   EXPECT_EQ(exit_fmul, 1u);
   EXPECT_EQ(exit_ffma, 1u);
}

/* A join needs v in a register on entry, but one predecessor evicted it. The
 * edge from that predecessor computes v again from s and c, which both
 * predecessors keep in registers, instead of filling it.
 */
TEST_F(SpillRepeatPair, JoinEdgeComputesValueAgain)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), agx_neg(t));

   b->cursor = agx_after_block(left);
   agx_index values[6];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = leaf(4 + i);
   for (agx_index value : values)
      agx_unit_test(b, value);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   b->cursor = agx_after_block(join);
   agx_unit_test(b, v);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   unsigned left_fmul = 0, left_ffma = 0;
   agx_foreach_instr_in_block(left, I) {
      left_fmul += I->op == AGX_OPCODE_FMUL;
      left_ffma += I->op == AGX_OPCODE_FFMA;
   }
   EXPECT_EQ(left_fmul, 1u);
   EXPECT_EQ(left_ffma, 1u);
}

/* Before AGX3 nothing is repeated, pairs included */
TEST_F(SpillRepeatPair, Agx2IsFilled)
{
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G14G;
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

TEST_F(SpillRepeatPair, RepeatsHalfFloatAndExtract)
{
   /* AGX3 repeats FP16 ALU chains (HMUL/HFMA) instead of spilling to scratch. */
   agx_index s = agx_dfdx(b, agx_uniform(0, AGX_SIZE_16));
   agx_index c = agx_dfdx(b, agx_uniform(2, AGX_SIZE_16));
   agx_index t = agx_hmul(b, s, agx_uniform(4, AGX_SIZE_16));
   agx_index v = agx_hfma(b, c, agx_uniform(6, AGX_SIZE_16), t);
   agx_index q[5];
   for (unsigned i = 0; i < 5; ++i)
      q[i] = leaf(10 + i);

   /* Keep original v live so DCE cannot sink it; spilling must repeat it. */
   agx_unit_test(b, v);
   use_after_peak(v, s, c, q, 5, 2);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   unsigned hmul = 0, hfma = 0;
   agx_foreach_instr_global(b->shader, I) {
      hmul += I->op == AGX_OPCODE_HMUL;
      hfma += I->op == AGX_OPCODE_HFMA;
   }
   EXPECT_GE(hmul, 2u);
   EXPECT_GE(hfma, 2u);
}

TEST_F(SpillRepeatPair, LoopExitPenaltyProtectsHotLoopValues)
{
   /* A value used immediately after a loop exit has a larger effective
    * next-use distance inside the loop than a value used on the next loop
    * iteration, so the spiller evicts the cold post-loop value instead of
    * filling the hot loop-carried value every iteration. */
   agx_block *entry = b->cursor.block;
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index hot = leaf(0);
   agx_index cold = leaf(1);
   agx_index keep[5];
   for (unsigned i = 0; i < 5; ++i)
      keep[i] = leaf(2 + i);

   b->cursor = agx_after_block(hdr);
   /* Use `keep` first, then trigger pressure peak before using `hot` so that
    * without loop-exit weighting `cold` (distance 0 in exit_blk) looks closer
    * than `hot` on the back-edge. */
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);
   agx_index spike[2] = { leaf(20), leaf(21) };
   agx_unit_test(b, spike[0]);
   agx_unit_test(b, spike[1]);
   agx_unit_test(b, hot);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, cold);

   spill();

   /* No memory fills inside the hot loop body; the cold post-loop value is
    * filled after exiting the loop instead. */
   unsigned loop_fills = 0, exit_fills = 0;
   agx_foreach_instr_in_block(hdr, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         loop_fills++;
   }
   agx_foreach_instr_in_block(exit_blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         exit_fills++;
   }
   EXPECT_EQ(loop_fills, 0u);
   EXPECT_GE(exit_fills, 1u);
}


TEST_F(SpillRepeatPair, RepeatsBfiAndIcmpOnAgx3)
{
   /* AGX3 repeats BFI, ICMP, and ROUNDEVEN instead of spilling to scratch. */
   agx_index s = leaf(0), c = leaf(1);
   agx_index bfi_v = agx_bfi(b, s, c, agx_immediate(8), 0);
   agx_index icmp_v = agx_icmp(b, s, agx_immediate(7), AGX_ICOND_ULT, false);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   /* s(2) + c(2) + q[4](8) + bfi_v(2) + icmp_v(1) + peak[2](4) = 19h > 16h;
    * evicting bfi_v + icmp_v leaves 16h so nothing non-repeatable spills. */
   agx_index peak[2] = { leaf(30), leaf(31) };
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index v : q)
      agx_unit_test(b, v);

   agx_unit_test(b, bfi_v);
   agx_unit_test(b, icmp_v);

   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index v : q)
      agx_unit_test(b, v);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, RepeatsCollectFromLiveScalarsOnAgx3)
{
   /* When a multi-component COLLECT is evicted under pressure but its scalar
    * components remain in registers, AGX3 reloads it by repeating the COLLECT
    * rather than spilling and filling a vector scratch slot. */
   agx_index s = leaf(0), c = leaf(1);
   agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, vec, 2);
   col->src[0] = s;
   col->src[1] = c;
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   /* s(2) + c(2) + q[4](8) + vec(4) + peak[2](4) = 20h > 16h; evicting vec(4)
    * leaves 16h, then local_store consumes vec and reloads it by repeating COLLECT. */
   agx_index peak[2] = { leaf(30), leaf(31) };
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index v : q)
      agx_unit_test(b, v);

   agx_local_store(b, vec, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 0x3);

   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index v : q)
      agx_unit_test(b, v);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, EvictsSourceFreeRepeatLoadBeforeNonRepeatableOnAgx3)
{
   /* A source-free read-only device_load outside loops can always be reloaded
    * by repeating the load without register dependencies. Under pressure on
    * AGX3, evict it ahead of a farther non-repeatable value so nothing spills
    * to scratch. */
   agx_index rload = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, rload, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;

   agx_index q[7];
   for (unsigned i = 0; i < 7; ++i)
      q[i] = leaf(4 + i);

   /* rload(2) + q[0..6](14) + peak(2) = 18h > 16h. q[6] is used after rload,
    * so plain next-use distance would spill q[6] instead of evicting rload. */
   agx_unit_test(b, rload);
   agx_index peak = leaf(30);
   agx_unit_test(b, peak);
   for (unsigned i = 0; i < 6; ++i)
      agx_unit_test(b, q[i]);
   agx_unit_test(b, rload);
   agx_unit_test(b, q[6]);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 2u);
}

TEST_F(SpillRepeatPair, RepeatLoadEvictionDisabledOnAgx2)
{
   /* AGX2 preserves baseline next-use eviction order. */
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;

   agx_index rload = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, rload, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;

   agx_index q[7];
   for (unsigned i = 0; i < 7; ++i)
      q[i] = leaf(4 + i);

   agx_unit_test(b, rload);
   agx_index peak = leaf(30);
   agx_unit_test(b, peak);
   for (unsigned i = 0; i < 6; ++i)
      agx_unit_test(b, q[i]);
   agx_unit_test(b, rload);
   agx_unit_test(b, q[6]);

   spill();

   counts n = count();
   EXPECT_GE(n.stores, 1u);
   EXPECT_GE(n.fills, 1u);
}

TEST_F(SpillRepeatPair, RepeatsRematAluTreeOnAgx3)
{
   /* A small pure-ALU DAG rooted solely in rematerializable ops (get_sr +
    * uniforms) can be evicted under pressure and recomputed on reload without
    * spilling to scratch. */
   agx_index sr = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
   agx_index u1 = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
   agx_index u2 = agx_mov(b, agx_uniform(2, AGX_SIZE_16));
   agx_index base = agx_iadd(b, sr, agx_uniform(4, AGX_SIZE_32), 0);
   agx_index shifted = agx_temp(b->shader, AGX_SIZE_32);
   agx_iadd_to(b, shifted, agx_immediate(0), base, 1);
   agx_index combined = agx_or(b, u1, shifted);
   agx_index tree_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_icmpsel_to(b, tree_val, u2, agx_immediate(0), base, combined,
                  AGX_ICOND_UEQ);

   agx_index q[7];
   for (unsigned i = 0; i < 7; ++i)
      q[i] = leaf(4 + i);

   /* tree_val(2) + q[0..6](14) + peak(2) = 18h > 16h. q[6] is used after
    * tree_val, so evicting tree_val avoids spilling q[6] to scratch. */
   agx_unit_test(b, tree_val);
   agx_index peak = leaf(30);
   agx_unit_test(b, peak);
   for (unsigned i = 0; i < 6; ++i)
      agx_unit_test(b, q[i]);
   agx_unit_test(b, tree_val);
   agx_unit_test(b, q[6]);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, RepeatsSourceFreeCollectOfDeviceLoadOnAgx3)
{
   /* A 64-bit descriptor pair built from a source-free reorderable device_load
    * zero-extended with a rematerializable zero half can be evicted and
    * reloaded by repeating the load + mov + collect with zero scratch. */
   agx_index ld_h = agx_temp(b->shader, AGX_SIZE_16);
   agx_instr *ld = agx_device_load_to(b, ld_h, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(4), AGX_FORMAT_I16, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;
   agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_to(b, lo, ld_h);
   agx_index hi = agx_mov_imm(b, 32, 0);
   agx_index pair = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, pair, 2);
   col->src[0] = lo;
   col->src[1] = hi;

   agx_index q[5];
   for (unsigned i = 0; i < 5; ++i)
      q[i] = leaf(4 + i);

   /* pair(4) + q[0..4](10) + peak[0..1](4) = 18h > 16h. Evicting pair(4)
    * leaves room for q and peak; pair is then reloaded by repeating the load
    * and collect after q[0..2] die so reload room >= 4h. */
   agx_local_store(b, pair, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 0x3);
   agx_index peak0 = leaf(30), peak1 = leaf(31);
   agx_unit_test(b, peak0);
   agx_unit_test(b, peak1);
   for (unsigned i = 0; i < 3; ++i)
      agx_unit_test(b, q[i]);
   agx_local_store(b, pair, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 0x3);
   agx_unit_test(b, q[3]);
   agx_unit_test(b, q[4]);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, DeepAluDagBoundsRematTreeSearch)
{
   /* A deep binary-ALU DAG rooted in non-rematerializable leaves must stop
    * recursing once depth reaches AGX_REMAT_TREE_MAX_ALU instead of exploring
    * exponential paths before returning false. */
   agx_index vals[40];
   vals[0] = leaf(0);
   vals[1] = leaf(1);
   for (unsigned i = 2; i < ARRAY_SIZE(vals); ++i)
      vals[i] = agx_fadd(b, vals[i - 1], vals[i - 2]);
   for (unsigned i = ARRAY_SIZE(vals); i-- > 0;)
      agx_unit_test(b, vals[i]);

   spill();

   counts n = count();
   EXPECT_GT(n.stores, 0u);
   EXPECT_GT(n.fills, 0u);
}

TEST_F(SpillRepeatPair, InLoopSourceFreeLoadNotEvictedBeforePostLoopValue)
{
   /* Inside a loop, a hot loop-used source-free device_load must not be
    * promoted to tier 1 ahead of a cold post-loop non-repeatable value, or the
    * spiller would push global loads into the loop body. */
   b->shader->any_cf = true;
   agx_block *entry = b->cursor.block;
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index rload = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, rload, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;

   agx_index keep[5];
   for (unsigned i = 0; i < 5; ++i)
      keep[i] = leaf(2 + i);

   b->cursor = agx_after_block(hdr);
   /* Define cold inside the loop so it is in W at the pressure spike and
    * competes directly with rload in limit() inside the loop body. */
   agx_index cold = leaf(1);
   agx_index spike0 = leaf(20);
   agx_index spike1 = leaf(21);
   agx_unit_test(b, spike0);
   agx_unit_test(b, spike1);
   agx_unit_test(b, rload);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, cold);

   spill();

   unsigned loop_loads = 0, loop_fills = 0, exit_fills = 0;
   agx_foreach_instr_in_block(hdr, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loop_loads++;
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         loop_fills++;
   }
   agx_foreach_instr_in_block(exit_blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         exit_fills++;
   }
   EXPECT_EQ(loop_loads, 0u);
   EXPECT_EQ(loop_fills, 0u);
   EXPECT_GE(exit_fills, 1u);
}

TEST_F(SpillRepeatPair, VertexShaderDoesNotPromoteSourceFreeLoad)
{
   /* Vertex shaders disable allow_repeat_load_evict so their no-preamble path
    * preserves spill-driven preamble retries; source-free device_loads must
    * not bypass that guard via is_cheap_repeat_candidate(). */
   b->shader->stage = MESA_SHADER_VERTEX;

   agx_index rload = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, rload, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;

   agx_index q[7];
   for (unsigned i = 0; i < 7; ++i)
      q[i] = leaf(4 + i);

   agx_unit_test(b, rload);
   agx_index peak = leaf(30);
   agx_unit_test(b, peak);
   for (unsigned i = 0; i < 6; ++i)
      agx_unit_test(b, q[i]);
   agx_unit_test(b, rload);
   agx_unit_test(b, q[6]);

   spill();

   counts n = count();
   EXPECT_GE(n.stores, 1u);
   EXPECT_GE(n.fills, 1u);
   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 1u);
}

TEST_F(SpillRepeatPair, MergeBlockWEntryUsesEntryNextUseDistances)
{
   /* In a merge block, compute_w_entry() sorts partial-predecessor candidates
    * before min_algorithm() populates ctx->next_uses[]. Make the preceding
    * block long so stale ctx->next_uses[s] would exceed the nearby threshold
    * and misclassify v = fadd(s, u(2)) as non-repeatable instead of keeping
    * the non-repeatable candidate b_val in W_entry(join). */
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0);
   agx_index v = agx_fadd(b, s, u(2));
   agx_index b_val = leaf(10);
   agx_index a[6];
   for (unsigned i = 0; i < 6; ++i)
      a[i] = leaf(4 + i);

   /* left keeps {s, a[0..5], v} in W_exit (evicting b_val). */
   b->cursor = agx_after_block(left);
   agx_unit_test(b, v);
   agx_unit_test(b, s);
   for (unsigned i = 0; i < 6; ++i)
      agx_unit_test(b, a[i]);

   /* right keeps {s, a[0..5], b_val} in W_exit without touching s, padding its
    * cycle count > 40 so stale next_uses[s] after right would look far away. */
   b->cursor = agx_after_block(right);
   agx_unit_test(b, b_val);
   for (unsigned i = 0; i < 40; ++i)
      agx_unit_test(b, a[0]);
   for (unsigned i = 1; i < 6; ++i)
      agx_unit_test(b, a[i]);

   /* join uses s at dist 0 (and keeps s live past v), so s has dist 0 <
    * dist(v) = 2 in join->next_use_in; v is tier 1 and b_val (tier 0) must win
    * the single remaining slot in W_entry(join). */
   b->cursor = agx_after_block(join);
   agx_unit_test(b, s);
   agx_unit_test(b, a[0]);
   agx_unit_test(b, v);
   for (unsigned i = 1; i < 6; ++i)
      agx_unit_test(b, a[i]);
   agx_unit_test(b, b_val);
   agx_unit_test(b, s);

   spill();

   unsigned join_fills = 0, join_fadd = 0, right_stores = 0;
   agx_foreach_instr_in_block(join, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         join_fills++;
      if (I->op == AGX_OPCODE_FADD)
         join_fadd++;
   }
   agx_foreach_instr_in_block(right, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
         right_stores++;
   }
   EXPECT_EQ(join_fills, 0u);
   EXPECT_EQ(right_stores, 0u);
   EXPECT_GE(join_fadd, 1u);
}

TEST_F(SpillRepeatPair, MultiRematAndNestedCollectNotPromoted)
{
   /* A COLLECT combining a source-free device_load with >= 2 distinct remat
    * sources exceeds repeat_plan::operands[2] and cannot reload by repeat, so
    * it must not be promoted to tier 1 ahead of a farther non-repeatable value. */
   {
      agx_index ld_h = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *ld = agx_device_load_to(b, ld_h, agx_uniform(0, AGX_SIZE_64),
                                         agx_immediate(4), AGX_FORMAT_I16, 0x1,
                                         0, false);
      ld->memory_can_reorder = true;
      agx_index k0 = agx_mov_imm(b, 16, 1);
      agx_index k1 = agx_mov_imm(b, 16, 2);
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_16, 3);
      agx_instr *col = agx_collect_to(b, vec, 3);
      col->src[0] = ld_h;
      col->src[1] = k0;
      col->src[2] = k1;

      agx_index q[6];
      for (unsigned i = 0; i < 6; ++i)
         q[i] = leaf(4 + i);

      /* vec(4) + q[0..5](12) + peak(2) = 18h > 16h. vec is used before q[5],
       * so without false tier-1 promotion q[5](2) spills and vec stays live. */
      agx_local_store(b, vec, agx_immediate(0), agx_immediate(0),
                      AGX_FORMAT_I16, 0x7);
      agx_index peak = leaf(30);
      agx_unit_test(b, peak);
      for (unsigned i = 0; i < 5; ++i)
         agx_unit_test(b, q[i]);
      agx_local_store(b, vec, agx_immediate(0), agx_immediate(0),
                      AGX_FORMAT_I16, 0x7);
      agx_unit_test(b, q[5]);

      spill();

      unsigned vec_spills = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory &&
             agx_channels(I->dest[0]) > 1)
            vec_spills++;
      }
      EXPECT_EQ(vec_spills, 0u);
   }

   /* Likewise, a nested COLLECT wrapping a source-free device_load is rejected
    * by repeat_alu_source() and must not be promoted to tier 1. */
   {
      ralloc_free(mem);
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index ld_h = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *ld = agx_device_load_to(b, ld_h, agx_uniform(0, AGX_SIZE_64),
                                         agx_immediate(4), AGX_FORMAT_I16, 0x1,
                                         0, false);
      ld->memory_can_reorder = true;
      agx_index inner = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *icol = agx_collect_to(b, inner, 1);
      icol->src[0] = ld_h;
      agx_index k0 = agx_mov_imm(b, 16, 0);
      agx_index outer = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
      agx_instr *ocol = agx_collect_to(b, outer, 2);
      ocol->src[0] = inner;
      ocol->src[1] = k0;

      agx_index q[7];
      for (unsigned i = 0; i < 7; ++i)
         q[i] = leaf(4 + i);

      /* outer(2) + q[0..6](14) + peak(2) = 18h > 16h. outer is used before
       * q[6], so without false tier-1 promotion q[6] spills and outer stays. */
      agx_local_store(b, outer, agx_immediate(0), agx_immediate(0),
                      AGX_FORMAT_I16, 0x3);
      agx_index peak = leaf(30);
      agx_unit_test(b, peak);
      for (unsigned i = 0; i < 6; ++i)
         agx_unit_test(b, q[i]);
      agx_local_store(b, outer, agx_immediate(0), agx_immediate(0),
                      AGX_FORMAT_I16, 0x3);
      agx_unit_test(b, q[6]);

      spill();

      unsigned vec_spills = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory &&
             agx_channels(I->dest[0]) > 1)
            vec_spills++;
      }
      EXPECT_EQ(vec_spills, 0u);
   }
}

/* Outside loops, a repeatable ALU instruction may reload a missing operand by
 * repeating a reorderable non-packed device_load (including rematerializing a
 * single missing address/index leaf), avoiding a scratch spill and fill. */
TEST_F(SpillRepeatPair, RepeatsAluOverReorderableDeviceLoad)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index idx = agx_mov_imm(b, 32, 0x100);
   agx_index loaded = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, loaded, agx_uniform(0, AGX_SIZE_64),
                                      idx, AGX_FORMAT_I32, 0x1, 0, false);
   ld->memory_can_reorder = true;

   agx_index v = agx_fadd(b, loaded, c);
   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   /* Keep original load live before the peak so repeating v must rematerialize
    * idx (plan->leaf) and emit a second device_load after the peak. */
   agx_unit_test(b, loaded);
   use_after_peak(v, s, c, q, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_TRUE(b->shader->spilled_by_load);

   unsigned mov_imm_100 = 0, loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV_IMM && I->imm == 0x100)
         mov_imm_100++;
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(mov_imm_100, 2u);
   EXPECT_EQ(loads, 2u);
}

/* Outside loops, a reorderable device_load whose 64-bit base is a COLLECT of
 * live 32-bit halves and whose index is a clamped ICMPSEL can be reloaded as a
 * single bounded repeat DAG with zero scratch traffic. */
TEST_F(SpillRepeatPair, RepeatsDeviceLoadOverCollectBaseAndIcmpselIndex)
{
   agx_index lo = leaf(0), hi = leaf(1), cond = leaf(2);
   agx_index base = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *col = agx_collect_to(b, base, 2);
   col->src[0] = lo;
   col->src[1] = hi;

   agx_index idx = agx_icmpsel(b, cond, agx_immediate(0), u(3), u(4),
                               AGX_ICOND_UEQ);
   agx_index loaded = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, loaded, base, idx, AGX_FORMAT_I32,
                                      0x1, 0, false);
   ld->memory_can_reorder = true;

   agx_index q0 = leaf(5);
   agx_unit_test(b, loaded);

   /* Peak: lo(2)+hi(2)+cond(2)+q0(2)+loaded(2)+peak[0..3](8) = 18h > 16h.
    * At reload: lo+hi+cond+q0 = 8h, leaving 8h (avail) for base(4)+idx(2)+loaded(2). */
   agx_index peak[4] = {leaf(30), leaf(31), leaf(32), leaf(33)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   agx_unit_test(b, lo);
   agx_unit_test(b, hi);
   agx_unit_test(b, cond);
   agx_unit_test(b, q0);

   agx_unit_test(b, loaded);

   agx_unit_test(b, lo);
   agx_unit_test(b, hi);
   agx_unit_test(b, cond);
   agx_unit_test(b, q0);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   EXPECT_TRUE(b->shader->spilled_by_load);

   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 2u);
}

/* Outside loops, a repeat DAG allows up to AGX_REPEAT_DAG_MAX_LOADS (3)
 * reorderable device_loads (covering a 64-bit descriptor load pair collected
 * into a dependent device_load) and rejects a fourth load. */
TEST_F(SpillRepeatPair, RepeatsThreeReorderableLoadsOutsideLoop)
{
   agx_index ld_lo = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *l0 = agx_device_load_to(b, ld_lo, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   l0->memory_can_reorder = true;

   agx_index ld_hi = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *l1 = agx_device_load_to(b, ld_hi, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(4), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   l1->memory_can_reorder = true;

   agx_index base = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *col = agx_collect_to(b, base, 2);
   col->src[0] = ld_lo;
   col->src[1] = ld_hi;

   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *l2 = agx_device_load_to(b, v, base, agx_immediate(0),
                                      AGX_FORMAT_I32, 0x1, 0, false);
   l2->memory_can_reorder = true;

   /* Keep v live across a pressure spike while evicting ld_lo/ld_hi/base, and
    * leave 8h room at reload for base(4h)+ld_lo/ld_hi(2h)+v(2h). */
   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};
   agx_unit_test(b, ld_lo);
   agx_unit_test(b, ld_hi);
   agx_unit_test(b, v);

   agx_index peak[5] = {leaf(20), leaf(21), leaf(22), leaf(23), leaf(24)};
   for (agx_index p : peak)
      agx_unit_test(b, p);
   for (agx_index x : q)
      agx_unit_test(b, x);

   agx_unit_test(b, v);
   for (agx_index x : q)
      agx_unit_test(b, x);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);

   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 6u);
}

TEST_F(SpillRepeatPair, RejectsFourthDeviceLoadInRepeatDag)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index ld[4];
   for (unsigned i = 0; i < 4; ++i) {
      ld[i] = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *l = agx_device_load_to(b, ld[i], agx_uniform(0, AGX_SIZE_64),
                                        agx_immediate(i * 4), AGX_FORMAT_I32,
                                        0x1, 0, false);
      l->memory_can_reorder = true;
      agx_unit_test(b, ld[i]);
   }

   /* 7-op DAG (<= AGX_REPEAT_DAG_MAX = 8), exceeding 3 device_loads. */
   agx_index a0 = agx_fadd(b, ld[0], ld[1]);
   agx_index a1 = agx_fadd(b, ld[2], ld[3]);
   agx_index v = agx_fadd(b, a0, a1);
   agx_index q[2] = {leaf(4), leaf(5)};

   use_after_peak(v, s, c, q, 2, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);

   unsigned loads = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads++;
   }
   EXPECT_EQ(loads, 4u);
}

/* Inside a loop, a repeat DAG must not pull a nested device_load into the loop
 * body to reload a derived ALU value. */
TEST_F(SpillRepeatPair, RejectsNestedDeviceLoadInLoopRepeatDag)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0);
   agx_index ld_v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, ld_v, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;
   agx_index v = agx_fadd(b, ld_v, s);

   agx_index keep[5];
   for (unsigned i = 0; i < 5; ++i)
      keep[i] = leaf(2 + i);

   /* Evict v before the loop using a pressure spike in entry. */
   agx_unit_test(b, ld_v);
   agx_index spike[3] = {leaf(20), leaf(21), leaf(22)};
   for (agx_index p : spike)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);

   b->cursor = agx_after_block(hdr);
   agx_unit_test(b, s);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);
   agx_unit_test(b, v);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, s);

   spill();

   unsigned loop_loads = 0;
   agx_foreach_instr_in_block(hdr, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loop_loads++;
   }
   EXPECT_EQ(loop_loads, 0u);
}

/* A live-through value that is never read inside a loop and was already spilled
 * before the loop header must not be eagerly filled on the preheader edge just
 * to carry it unused through the loop. */
TEST_F(SpillRepeatPair, LoopHeaderSkipsAlreadySpilledLiveThroughValue)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index cold = leaf(0);
   agx_index hot = leaf(1);

   /* Pressure spike in entry (7*2 + hot(2) = 16h) evicts cold (not used until
    * exit_blk) while keeping hot in W_exit(entry). */
   agx_index spike[7];
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      spike[i] = leaf(10 + i);
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      agx_unit_test(b, spike[i]);
   agx_unit_test(b, hot);

   /* Loop body only uses hot (plenty of live-through room = 14h). */
   b->cursor = agx_after_block(hdr);
   agx_unit_test(b, hot);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, cold);

   spill();

   unsigned entry_fills = 0, exit_fills = 0;
   agx_foreach_instr_in_block(entry, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         entry_fills++;
   }
   agx_foreach_instr_in_block(exit_blk, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         exit_fills++;
   }
   EXPECT_EQ(entry_fills, 0u);
   EXPECT_EQ(exit_fills, 1u);
}

/* A loop-header PHI whose inputs are register-resident and whose result is only
 * read after loop exit must remain a register PHI rather than being misread as
 * absent from forward predecessors' W_exit and spilled. */
TEST_F(SpillRepeatPair, LoopHeaderKeepsRegisterResidentHeaderPhiUsedAfterExit)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *latch = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, latch);
   agx_block_add_successor(hdr, exit_blk);
   agx_block_add_successor(latch, hdr);

   b->cursor = agx_after_block(entry);
   agx_index init_val = leaf(0);

   b->cursor = agx_after_block(latch);
   agx_index next_val = leaf(1);

   b->cursor = agx_before_block(hdr);
   agx_index hdr_phi = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, hdr_phi, 2);
   phi->src[agx_predecessor_index(hdr, entry)] = init_val;
   phi->src[agx_predecessor_index(hdr, latch)] = next_val;

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, hdr_phi);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
   agx_foreach_phi_in_block(hdr, I) {
      EXPECT_FALSE(I->dest[0].memory);
   }
}

/* On a merge edge where both a non-repeatable value `a` and a repeatable value
 * `v = fadd(a, u(2))` are missing from the predecessor, emit the fill for `a`
 * first and repeat `v` from the freshly filled `a` instead of spilling and
 * filling `v` too. */
TEST_F(SpillRepeatPair, EdgeReloadRepeatsFromFilledEntrySibling)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   b->cursor = agx_after_block(entry);
   agx_index a = leaf(0);
   agx_index v = agx_fadd(b, a, u(2));
   agx_index keep[4];
   for (unsigned i = 0; i < 4; ++i)
      keep[i] = leaf(4 + i);

   /* left evicts both a and v under pressure while keeping keep[0..3]. */
   b->cursor = agx_after_block(left);
   agx_index spike[4] = {leaf(20), leaf(21), leaf(22), leaf(23)};
   for (agx_index p : spike)
      agx_unit_test(b, p);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* right keeps a, v, and keep[0..3] in registers. */
   b->cursor = agx_after_block(right);
   agx_unit_test(b, a);
   agx_unit_test(b, v);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* join reads both v and a immediately, so both enter W_entry(join). */
   b->cursor = agx_after_block(join);
   agx_unit_test(b, v);
   agx_unit_test(b, a);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   spill();

   unsigned left_fills = 0, left_fadd = 0;
   int fill_pos = -1, fadd_pos = -1, pos = 0;
   agx_foreach_instr_in_block(left, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory) {
         left_fills++;
         fill_pos = pos;
      }
      if (I->op == AGX_OPCODE_FADD) {
         left_fadd++;
         fadd_pos = pos;
      }
      pos++;
   }
   EXPECT_EQ(left_fills, 1u);
   EXPECT_EQ(left_fadd, 1u);
   EXPECT_GE(fill_pos, 0);
   EXPECT_LT(fill_pos, fadd_pos);
}

/* Reloading a GPR phi source that is not in W_entry(succ) must be cleared from
 * edge_regs during cleanup so a later edge where that value is not resident
 * does not repeat from a stale edge_regs bit. */
TEST_F(SpillRepeatPair, EdgeReloadClearsGprPhiSourceFromEdgeRegs)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *b_left = agx_test_block(b->shader);
   agx_block *b_right = agx_test_block(b->shader);
   agx_block *join1 = agx_test_block(b->shader);
   agx_block *b_other = agx_test_block(b->shader);
   agx_block *join2 = agx_test_block(b->shader);
   agx_block_add_successor(entry, b_left);
   agx_block_add_successor(entry, b_right);
   agx_block_add_successor(b_left, join1);
   agx_block_add_successor(b_right, join1);
   agx_block_add_successor(join1, b_other);
   agx_block_add_successor(b_other, join2);

   b->cursor = agx_after_block(entry);
   agx_index a = leaf(0);
   agx_index v = agx_fadd(b, a, u(2));
   agx_index keep[4];
   for (unsigned i = 0; i < 4; ++i)
      keep[i] = leaf(4 + i);

   /* b_left evicts a and v under pressure while keeping keep[0..3]. */
   b->cursor = agx_after_block(b_left);
   agx_index spike1[4] = {leaf(20), leaf(21), leaf(22), leaf(23)};
   for (agx_index p : spike1)
      agx_unit_test(b, p);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* b_right keeps a and keep[0..3] in registers. */
   b->cursor = agx_after_block(b_right);
   agx_unit_test(b, a);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* join1 has a GPR phi reading a from b_left (not in W_entry(join1), so
    * edge (b_left -> join1) reloads a into edge_regs for the phi only). */
   b->cursor = agx_before_block(join1);
   agx_index phi_dst = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, phi_dst, 2);
   phi->src[agx_predecessor_index(join1, b_left)] = a;
   phi->src[agx_predecessor_index(join1, b_right)] = a;
   b->cursor = agx_after_block(join1);
   agx_unit_test(b, phi_dst);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* b_other keeps keep[0..3] (neither a nor v is resident in b_other). */
   b->cursor = agx_after_block(b_other);
   agx_index spike2[4] = {leaf(24), leaf(25), leaf(26), leaf(27)};
   for (agx_index p : spike2)
      agx_unit_test(b, p);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* join2 reads v (which depends on a). Because a is not resident in b_other,
    * (b_other -> join2) must fill v rather than repeating from stale edge_regs[a]. */
   b->cursor = agx_after_block(join2);
   agx_unit_test(b, v);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   spill();

   unsigned other_fadd = 0, join2_fadd = 0;
   agx_foreach_instr_in_block(b_other, I) {
      if (I->op == AGX_OPCODE_FADD)
         other_fadd++;
   }
   agx_foreach_instr_in_block(join2, I) {
      if (I->op == AGX_OPCODE_FADD)
         join2_fadd++;
   }
   EXPECT_EQ(other_fadd, 0u);
   EXPECT_EQ(join2_fadd, 0u);
}

/* On a merge edge where W_entry(join) fills all k registers, deferring a
 * non-repeatable sibling fill frees its register as temporary room so a
 * 2-op repeatable reload can recompute instead of spilling and filling. */
TEST_F(SpillRepeatPair, EdgeReloadUsesUnemittedSiblingRoom)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);
   agx_index other = leaf(4);
   agx_index keep[4];
   for (unsigned i = 0; i < 4; ++i)
      keep[i] = leaf(5 + i);

   /* left keeps s, c, keep[0..3] (12 halves) and evicts t, v, other. */
   b->cursor = agx_after_block(left);
   agx_index spike[2] = {leaf(20), leaf(21)};
   for (agx_index p : spike)
      agx_unit_test(b, p);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* right keeps all 8 values (16 halves == k) in registers. */
   b->cursor = agx_after_block(right);
   agx_unit_test(b, other);
   agx_unit_test(b, v);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   /* join reads all 8 values immediately so W_entry(join) fills all 16 halves. */
   b->cursor = agx_after_block(join);
   agx_unit_test(b, other);
   agx_unit_test(b, v);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, keep[i]);

   spill();

   unsigned left_fills = 0, left_fmul = 0, left_ffma = 0;
   int fill_pos = -1, ffma_pos = -1, pos = 0;
   agx_foreach_instr_in_block(left, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory) {
         left_fills++;
         fill_pos = pos;
      }
      if (I->op == AGX_OPCODE_FMUL)
         left_fmul++;
      if (I->op == AGX_OPCODE_FFMA) {
         left_ffma++;
         ffma_pos = pos;
      }
      pos++;
   }
   EXPECT_EQ(left_fills, 1u);
   EXPECT_EQ(left_fmul, 1u);
   EXPECT_EQ(left_ffma, 1u);
   EXPECT_GE(ffma_pos, 0);
   EXPECT_LT(ffma_pos, fill_pos);
}

/* On a full-k merge edge where both an unrelated fill and a prerequisite fill
 * `a` for a 2-op repeatable reload `v` are missing, emit `a` before the
 * unrelated fill so `v` can still repeat while the unrelated fill's register
 * remains free as temporary room. */
TEST_F(SpillRepeatPair, EdgeReloadEmitsPrerequisiteBeforeUnrelatedFill)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   b->cursor = agx_after_block(entry);
   agx_index unrelated = leaf(0);
   agx_index a = leaf(1);
   agx_index t = agx_fmul(b, a, u(2));
   agx_index v = agx_fadd(b, t, u(3));
   agx_index keep[5];
   for (unsigned i = 0; i < 5; ++i)
      keep[i] = leaf(4 + i);

   /* left keeps keep[0..4] (10 halves) and evicts unrelated, a, t, v. */
   b->cursor = agx_after_block(left);
   agx_index spike[3] = {leaf(20), leaf(21), leaf(22)};
   for (agx_index p : spike)
      agx_unit_test(b, p);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);

   /* right keeps all 8 values (16 halves == k) in registers. */
   b->cursor = agx_after_block(right);
   agx_unit_test(b, unrelated);
   agx_unit_test(b, a);
   agx_unit_test(b, v);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);

   /* join reads all 8 values immediately so W_entry(join) fills all 16 halves. */
   b->cursor = agx_after_block(join);
   agx_unit_test(b, unrelated);
   agx_unit_test(b, a);
   agx_unit_test(b, v);
   for (unsigned i = 0; i < 5; ++i)
      agx_unit_test(b, keep[i]);

   spill();

   unsigned left_fills = 0, left_fmul = 0, left_fadd = 0;
   agx_foreach_instr_in_block(left, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         left_fills++;
      if (I->op == AGX_OPCODE_FMUL)
         left_fmul++;
      if (I->op == AGX_OPCODE_FADD)
         left_fadd++;
   }
   EXPECT_EQ(left_fills, 2u);
   EXPECT_EQ(left_fmul, 1u);
   EXPECT_EQ(left_fadd, 1u);
}

/* A scalar component split from a rematerializable GET_SR can be reloaded by
 * rematerializing the GET_SR and splitting out just that channel. */
TEST_F(SpillRepeatPair, RepeatsSplitOfRematGetSr)
{
   agx_index sr = agx_temp(b->shader, AGX_SIZE_32);
   agx_get_sr_to(b, sr, AGX_SR_THREAD_POSITION_IN_THREADGROUP_X);

   agx_index lo = agx_temp(b->shader, AGX_SIZE_16);
   agx_index hi = agx_temp(b->shader, AGX_SIZE_16);
   agx_instr *sp = agx_split(b, 2, sr);
   sp->dest[0] = lo;
   sp->dest[1] = hi;

   agx_index v = agx_iadd(b, lo, agx_immediate(1), 0);
   agx_index s = leaf(0), c = leaf(1);
   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};

   use_after_peak(v, s, c, q, 3, 3);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

/* A scalar component split from a repeatable 64-bit ALU instruction (e.g. an
 * iadd address split into 32-bit halves) can be reloaded by repeating the ALU
 * and splitting out the needed half instead of spilling to scratch. */
TEST_F(SpillRepeatPair, RepeatsSplitOfRepeatableAlu)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index base = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *col = agx_collect_to(b, base, 2);
   col->src[0] = s;
   col->src[1] = c;

   agx_index sum = agx_temp(b->shader, AGX_SIZE_64);
   agx_iadd_to(b, sum, base, agx_immediate(16), 0);

   agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
   agx_index hi = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *sp = agx_split(b, 2, sum);
   sp->dest[0] = lo;
   sp->dest[1] = hi;

   agx_index v = agx_iadd(b, hi, agx_immediate(4), 0);
   agx_index q[2] = {leaf(4), leaf(5)};

   use_after_peak(v, s, c, q, 2, 4);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

/* Pure unary transcendentals (rsqrt, exp2, etc.) can be repeated inside a
 * spill reload DAG just like log2, avoiding scratch spills for normalized
 * vectors and lighting terms derived from rsqrt(dot). */
/* Pure reciprocal and RGB10A2 pack/unpack ALU ops can be repeated inside a
 * spill reload DAG, avoiding scratch spills for divisions and packed colors. */
TEST_F(SpillRepeatPair, RepeatsRcpAndRgb10a2Conversions)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index inv = agx_rcp(b, s);
   agx_index packed = agx_pack_rgb10a2_agx3(b, inv, c, u(2), u(3));
   agx_index v = agx_ffma(b, packed, u(4), inv);
   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};

   use_after_peak(v, s, c, q, 3, 3);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, RepeatsUnpackRgb10a2)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index unpacked = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_unpack_rgb10a2_agx3_to(b, unpacked, s);

   agx_index peak[4];
   for (unsigned i = 0; i < 4; ++i)
      peak[i] = leaf(30 + i);
   for (unsigned i = 0; i < 4; ++i)
      agx_unit_test(b, peak[i]);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   agx_instr *sp = agx_split(b, 4, unpacked);
   for (unsigned i = 0; i < 4; ++i)
      sp->dest[i] = (i == 1) ? agx_temp(b->shader, AGX_SIZE_32) : agx_null();
   agx_unit_test(b, sp->dest[1]);

   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

TEST_F(SpillRepeatPair, RepeatsRsqrtAndExp2Operands)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index inv = agx_rsqrt(b, s);
   agx_index e = agx_exp2(b, c);
   agx_index v = agx_ffma(b, inv, u(2), e);
   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};

   use_after_peak(v, s, c, q, 3, 3);
   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

/* Inside a loop, a direct root reorderable device_load can still recompute
 * pure non-load address operands (e.g., collect(lo, hi) from live registers),
 * while nested device_loads remain disallowed inside loops. */
TEST_F(SpillRepeatPair, RepeatsRootLoadWithCollectedAddressInLoop)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);

   b->cursor = agx_after_block(hdr);
   agx_index base = agx_temp(b->shader, AGX_SIZE_64);
   agx_instr *col = agx_collect_to(b, base, 2);
   col->src[0] = s;
   col->src[1] = c;

   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, v, base, agx_immediate(0),
                                      AGX_FORMAT_I32, 0x1, 0, false);
   ld->memory_can_reorder = true;

   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};
   use_after_peak(v, s, c, q, 3, 3);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

/* Inside a loop, pure repeatable ALU over a single reorderable device_load can
 * repeat the load and ALU instead of spilling and filling from scratch. */
TEST_F(SpillRepeatPair, RepeatsAluOverSingleLoadInLoop)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);

   b->cursor = agx_after_block(hdr);
   agx_index ld_val = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, ld_val, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;
   agx_index v = agx_fmul(b, ld_val, u(2));

   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};
   use_after_peak(v, s, c, q, 3, 3);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}

/* Inside a loop, a repeat DAG requiring two reorderable device_loads still
 * falls back to scratch (max 1 load inside loops). */
TEST_F(SpillRepeatPair, TwoLoadsInLoopAreFilled)
{
   b->shader->any_cf = true;
   agx_block *entry = agx_start_block(b->shader);
   agx_block *hdr = agx_test_block(b->shader);
   agx_block *exit_blk = agx_test_block(b->shader);
   hdr->loop_header = true;
   agx_block_add_successor(entry, hdr);
   agx_block_add_successor(hdr, hdr);
   agx_block_add_successor(hdr, exit_blk);

   b->cursor = agx_after_block(entry);
   agx_index s = leaf(0), c = leaf(1);

   b->cursor = agx_after_block(hdr);
   agx_index a = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld0 = agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                                       agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                       false);
   ld0->memory_can_reorder = true;
   agx_index bval = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld1 = agx_device_load_to(b, bval, agx_uniform(0, AGX_SIZE_64),
                                       agx_immediate(4), AGX_FORMAT_I32, 0x1, 0,
                                       false);
   ld1->memory_can_reorder = true;
   agx_index v = agx_fadd(b, a, bval);

   agx_index q[3] = {leaf(4), leaf(5), leaf(6)};
   use_after_peak(v, s, c, q, 3, 3);

   b->cursor = agx_after_block(exit_blk);
   agx_unit_test(b, s);
   agx_unit_test(b, c);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 1u);
   EXPECT_EQ(n.fills, 1u);
}

/* When a repeatable reload lacks temporary room and W holds an unused,
 * unspilled source-free repeatable device_load, evicting that load makes room
 * for the repeat DAG and DCE removes the temporary spill store once the load
 * itself is reloaded by repeat. */
TEST_F(SpillRepeatPair, EvictsSourceFreeRepeatLoadForRepeatReloadRoom)
{
   agx_index s = leaf(0), c = leaf(1);
   agx_index t = agx_fmul(b, s, u(2));
   agx_index v = agx_ffma(b, c, u(3), t);

   agx_index q[4];
   for (unsigned i = 0; i < 4; ++i)
      q[i] = leaf(4 + i);

   /* First use v, then push a pressure spike that evicts v while keeping
    * s, c, and q[0..3] (12h) resident. */
   agx_unit_test(b, v);
   agx_index p0 = leaf(20), p1 = leaf(21);
   agx_unit_test(b, p0);
   agx_unit_test(b, p1);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);

   /* Define an unspilled source-free reorderable device_load after the spike
    * so it occupies the last free register pair (s+c+q[0..3]+sf+v = 16h = k,
    * leaving 0h temporary room for t at the reload of v). */
   agx_index sf = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(b, sf, agx_uniform(0, AGX_SIZE_64),
                                      agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                                      false);
   ld->memory_can_reorder = true;

   agx_unit_test(b, v);
   agx_unit_test(b, sf);
   agx_unit_test(b, s);
   agx_unit_test(b, c);
   for (agx_index x : q)
      agx_unit_test(b, x);

   spill();

   counts n = count();
   EXPECT_EQ(n.stores, 0u);
   EXPECT_EQ(n.fills, 0u);
}
