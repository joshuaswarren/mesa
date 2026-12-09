/* SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_debug.h"
#include "agx_test.h"

/* The remat-only pass runs where the register file is split statically:
 * AGX2 and AGX3D (agx_has_static_register_split()). The spiller itself takes
 * any encoding, so the tests also keep the AGX3 keys they were written with.
 */
struct remat_key {
   enum agx_isa_encoding encoding;
   enum agx_chip chip;
   bool emit_agx3d;
};

static const remat_key remat_keys[] = {
   {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G14G, false},
   {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
};

/* The remat-only pass is an occupancy optimization of a program that already
 * fits the register file. Sixteen phis of constants are not themselves
 * rematerializable, so rematerialization cannot meet a 24-half budget. The
 * pass keeps the phis in registers above the budget (register allocation then
 * uses the full file) instead of moving them to scratch, which used to make
 * fragment preambles recompile without rematerialization.
 */
static void
remat_only_keeps_phi_webs_in_registers(const remat_key &k)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      SCOPED_TRACE(mode);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = k.encoding;
      key.dev.chip = k.chip;
      key.dev.emit_agx3d = k.emit_agx3d;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
      b->shader->is_preamble = true;
      agx_block *entry = agx_start_block(b->shader);
      agx_block *left = agx_test_block(b->shader);
      agx_block *right = agx_test_block(b->shader);
      agx_block *join = agx_test_block(b->shader);
      agx_block_add_successor(entry, left);
      agx_block_add_successor(entry, right);
      agx_block_add_successor(left, join);
      agx_block_add_successor(right, join);
      agx_index incoming[2];
      unsigned side = 0;
      for (agx_block *block : {left, right}) {
         b->cursor = agx_after_block(block);
         if (mode == 0)
            incoming[side] = agx_mov(b, agx_uniform(2 * side, AGX_SIZE_32));
         else if (mode == 1)
            incoming[side] = agx_mov_imm(b, 32, 13 + side);
         else if (mode == 2) {
            incoming[side] = agx_immediate(13 + side);
         } else
            incoming[side] = agx_uniform(2 * side, AGX_SIZE_32);
         ++side;
      }
      b->cursor = agx_after_block(join);
      agx_index values[16];
      for (agx_index &value : values) {
         value = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *phi = agx_phi_to(b, value, 2);
         phi->src[0] = incoming[0];
         phi->src[1] = incoming[1];
      }
      for (agx_index value : values)
         agx_unit_test(b, value);
      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, true);
      EXPECT_FALSE(b->shader->has_spill_pcopy_reserved);
      EXPECT_FALSE(b->shader->remat_fallback_spilled);
      unsigned memory = 0;
      agx_foreach_instr_global(b->shader, I) {
         agx_foreach_src(I, s)
            memory += I->src[s].memory;
         agx_foreach_dest(I, d)
            memory += I->dest[d].memory;
      }
      EXPECT_EQ(memory, 0u);
      ralloc_free(mem);
   }
}

TEST(SpillFallback, RematOnlyKeepsPhiWebsInRegisters)
{
   remat_only_keeps_phi_webs_in_registers(
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false});
   for (const remat_key &k : remat_keys) {
      SCOPED_TRACE(k.chip);
      remat_only_keeps_phi_webs_in_registers(k);
   }
}

/* Straight-line form of the above on a fragment preamble (on G17G, the shape
 * the removed recompile was limited to): constants are rematerialized at their
 * uses, and the values that cannot be stay in registers although they alone
 * exceed the budget. Nothing goes to scratch.
 */
static void
remat_only_rematerializes_constants_without_scratch(const remat_key &k)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = k.encoding;
   key.dev.chip = k.chip;
   key.dev.emit_agx3d = k.emit_agx3d;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->is_preamble = true;

   agx_index constants[4];
   for (unsigned i = 0; i < ARRAY_SIZE(constants); ++i)
      constants[i] = agx_mov_imm(b, 32, 0x12345 + i);

   agx_index values[16];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
      values[i] = agx_fadd(b, agx_uniform(4 + 2 * i, AGX_SIZE_32),
                           agx_uniform(2, AGX_SIZE_32));
   }
   for (agx_index value : values)
      agx_unit_test(b, value);
   for (agx_index constant : constants)
      agx_unit_test(b, constant);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, true);
   EXPECT_FALSE(b->shader->has_spill_pcopy_reserved);
   EXPECT_FALSE(b->shader->remat_fallback_spilled);

   unsigned memory = 0, fadds = 0;
   agx_instr *prev = NULL;
   agx_foreach_instr_global(b->shader, I) {
      agx_foreach_src(I, s)
         memory += I->src[s].memory;
      agx_foreach_dest(I, d)
         memory += I->dest[d].memory;
      fadds += I->op == AGX_OPCODE_FADD;

      /* Every constant is recreated right before its use */
      if (prev && prev->op == AGX_OPCODE_MOV_IMM) {
         EXPECT_EQ(I->op, AGX_OPCODE_UNIT_TEST);
         EXPECT_TRUE(agx_is_equiv(I->src[0], prev->dest[0]));
      }
      prev = I;
   }
   EXPECT_EQ(memory, 0u);
   EXPECT_EQ(fadds, ARRAY_SIZE(values));
   ralloc_free(mem);
}

TEST(SpillFallback, RematOnlyRematerializesConstantsWithoutScratch)
{
   remat_only_rematerializes_constants_without_scratch(
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, false});
   for (const remat_key &k : remat_keys) {
      SCOPED_TRACE(k.chip);
      remat_only_rematerializes_constants_without_scratch(k);
   }
}

/* A value live through a G17P loop that the loop never reads stays spilled
 * across the loop when the loop body needs every register, instead of being
 * spilled in the body and reloaded on the back edge on every iteration. */
TEST(SpillLoopHeader, LiveThroughValueStaysSpilledAcrossLoop)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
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

   /* None of the values is rematerializable (rcp is excluded from
    * repeatable ALU rematerialization on AGX3). */
   b->cursor = agx_after_block(entry);
   agx_index through = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));

   /* Eight 32-bit values fill the sixteen halves left to values */
   b->cursor = agx_after_block(body);
   agx_index values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
      values[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   }
   for (agx_index value : values)
      agx_unit_test(b, value);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned in_loop = 0, stores = 0, fills = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_MOV ||
             !(I->dest[0].memory || I->src[0].memory))
            continue;

         in_loop += block == header || block == body;
         stores += block == entry && I->dest[0].memory;
         fills += block == exit && I->src[0].memory;
      }
   }

   EXPECT_EQ(in_loop, 0u);
   EXPECT_EQ(stores, 1u);
   EXPECT_EQ(fills, 1u);
   ralloc_free(mem);
}

/* When a loop-header live-through value is skipped because it is not resident
 * on forward entry (pre_W), it must not consume live-through room that a later
 * forward-resident live-through value can still use. */
TEST(SpillLoopHeader, SkippedSpilledLiveThroughDoesNotConsumeRoom)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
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

   /* In entry, define spilled_through first, evict it with a pressure spike,
    * then define resident_through so resident_through is in pre_W while
    * spilled_through is already spilled and not in pre_W. */
   b->cursor = agx_after_block(entry);
   agx_index spilled_through = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));
   agx_index spike[8];
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      spike[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   for (agx_index v : spike)
      agx_unit_test(b, v);
   agx_index resident_through = agx_dfdx(b, agx_uniform(2, AGX_SIZE_32));

   /* Seven 32-bit values in body leave 2 halves of live-through room (16 - 14). */
   b->cursor = agx_after_block(body);
   agx_index values[7];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_dfdx(b, agx_uniform(24 + 2 * i, AGX_SIZE_32));
   for (agx_index v : values)
      agx_unit_test(b, v);

   /* Use spilled_through BEFORE resident_through in exit so pass 1 visits
    * spilled_through first (smaller next-use distance). */
   b->cursor = agx_after_block(exit);
   agx_unit_test(b, spilled_through);
   agx_unit_test(b, resident_through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned in_loop = 0, stores = 0, fills = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op != AGX_OPCODE_MOV ||
             !(I->dest[0].memory || I->src[0].memory))
            continue;

         in_loop += block == header || block == body;
         stores += I->dest[0].memory;
         fills += I->src[0].memory;
      }
   }

   /* Only spilled_through should spill/fill; resident_through stays in GPR. */
   EXPECT_EQ(in_loop, 0u);
   EXPECT_EQ(stores, 1u);
   EXPECT_EQ(fills, 1u);
   ralloc_free(mem);
}

/* One lane of a split device load is evicted and every reload repeats the
 * load, so the spill store is dead after spilling and with it the only read
 * of that split destination. Partial DCE after spilling must null the lane,
 * or RA counts it until the end of the block and exceeds the budget. */
TEST(SpillFallback, RepeatedSplitLaneLeavesNoDeadDestination)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17C;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index vector = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *load = agx_device_load_to(b, vector, agx_uniform(0, AGX_SIZE_64),
                                       agx_immediate(0), AGX_FORMAT_I32, 3, 0,
                                       false);
   load->memory_can_reorder = true;
   agx_instr *split = agx_alloc_instr(b, AGX_OPCODE_SPLIT, 2, 1);
   split->src[0] = vector;
   split->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
   split->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
   agx_builder_insert(&b->cursor, split);
   agx_unit_test(b, split->dest[0]);

   /* Fill the 16 halves left after the spiller's parallel-copy reserve. */
   agx_index pressure[8];
   for (unsigned i = 0; i < ARRAY_SIZE(pressure); ++i)
      pressure[i] = agx_fadd(b, agx_uniform(4 + 2 * i, AGX_SIZE_32),
                            agx_uniform(2, AGX_SIZE_32));

   for (agx_index value : pressure)
      agx_unit_test(b, value);

   agx_unit_test(b, split->dest[1]);
   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, false);
   agx_compute_liveness(b->shader);

   EXPECT_FALSE(agx_is_null(split->dest[0]));
   EXPECT_TRUE(agx_is_null(split->dest[1]));
   EXPECT_LE(agx_calc_register_demand(b->shader, false), 24u);
   unsigned repeated = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD && I->mask == 1 &&
          I->memory_byte_offset == 4)
         ++repeated;
   }
   EXPECT_EQ(repeated, 1u);
   ralloc_free(mem);
}

/* Exercise next_uses growth (>16 live-in values) and multi-block propagation
 * with spilling across a diamond and loop. */
TEST(SpillLoopHeader, ManyLiveValuesGrowNextUsesAndValidate)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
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

   /* RCP is not rematerializable, so the spiller must store and fill these
    * values rather than repeat them at their uses. */
   constexpr unsigned N = 24;
   agx_index live[N];
   b->cursor = agx_after_block(entry);
   /* rcp is excluded from repeatable ALU rematerialization on AGX3, so the
    * values spill instead of rematerializing. */
   for (unsigned i = 0; i < N; ++i)
      live[i] = agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_fadd(b, live[0], live[1]);
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   for (unsigned i = 0; i < N; ++i)
      agx_unit_test(b, live[i]);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, false);

   unsigned stores = 0, fills = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
         stores++;
      if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
         fills++;
   }
   EXPECT_GT(stores, 0u);
   EXPECT_GT(fills, 0u);
   ralloc_free(mem);
}

/* On AGX3B, cheap pure ALU instructions whose operands are uniforms can be
 * rematerialized across a loop instead of spilling to scratch memory. */
TEST(SpillLoopHeader, Agx3bRematerializesRepeatableAlu)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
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
   agx_index through =
      agx_fadd(b, agx_uniform(0, AGX_SIZE_32), agx_uniform(2, AGX_SIZE_32));

   b->cursor = agx_after_block(body);
   agx_index values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
      values[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   }
   for (agx_index value : values)
      agx_unit_test(b, value);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned mem_ops = 0, exit_fadds = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV &&
             (I->dest[0].memory || I->src[0].memory))
            mem_ops++;
         if (block == exit && I->op == AGX_OPCODE_FADD)
            exit_fadds++;
      }
   }

   EXPECT_EQ(mem_ops, 0u);
   EXPECT_EQ(exit_fadds, 1u);
   ralloc_free(mem);
}

/* When repeatable ALU rematerialization eliminates all fills of a value that
 * was live into a loop header and evicted inside the loop, its spill store is
 * removed. Post-spill DCE must also remove the resulting dead loop-header PHI
 * and its dead backedge reload so RA does not leak registers in the loop. */
TEST(SpillLoopHeader, RematRemovesDeadLoopHeaderPhi)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G16G;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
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
   agx_index through =
      agx_fadd(b, agx_uniform(0, AGX_SIZE_32), agx_uniform(2, AGX_SIZE_32));

   b->cursor = agx_after_block(body);
   agx_index values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
      values[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   }
   for (agx_index value : values)
      agx_unit_test(b, value);
   /* Use through after the pressure spike so it is live-in to header, evicted
    * in body, and reloaded via repeatable ALU instead of a scratch fill. With
    * no post-loop use, the loop-header PHI only feeds the dead spill store and
    * must be eliminated by post-spill DCE. */
   agx_unit_test(b, through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned header_phis = 0, mem_ops = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (block == header && I->op == AGX_OPCODE_PHI)
            header_phis++;
         if (I->op == AGX_OPCODE_MOV &&
             (I->dest[0].memory || I->src[0].memory))
            mem_ops++;
      }
   }

   EXPECT_EQ(header_phis, 0u);
   EXPECT_EQ(mem_ops, 0u);
   ralloc_free(mem);
}

/* Positive AGX3B rematerialization tests: uniform fadd and reorderable
 * device loads live through a full-pressure loop are repeated at exit
 * instead of spilling to scratch memory. */
TEST(SpillLoopHeader, AGX3BRepeatsUniformFaddInsteadOfSpilling)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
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
   agx_index through =
      agx_fadd(b, agx_uniform(0, AGX_SIZE_32), agx_uniform(2, AGX_SIZE_32));

   b->cursor = agx_after_block(body);
   agx_index values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   for (agx_index value : values)
      agx_unit_test(b, value);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned stores = 0, fills = 0, exit_fadds = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
            stores++;
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            fills++;
         if (block == exit && I->op == AGX_OPCODE_FADD)
            exit_fadds++;
      }
   }

   EXPECT_EQ(stores, 0u);
   EXPECT_EQ(fills, 0u);
   EXPECT_EQ(exit_fadds, 1u);
   ralloc_free(mem);
}

TEST(SpillLoopHeader, AGX3BRepeatsReorderableDeviceLoadInsteadOfSpilling)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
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
   agx_index through = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *ld = agx_device_load_to(
      b, through, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
      AGX_FORMAT_I32, 1, 0, false);
   ld->memory_can_reorder = true;

   b->cursor = agx_after_block(body);
   agx_index values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   for (agx_index value : values)
      agx_unit_test(b, value);

   b->cursor = agx_after_block(exit);
   agx_unit_test(b, through);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   unsigned stores = 0, fills = 0, exit_loads = 0;
   agx_foreach_block(b->shader, block) {
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV && I->dest[0].memory)
            stores++;
         if (I->op == AGX_OPCODE_MOV && I->src[0].memory)
            fills++;
         if (block == exit && I->op == AGX_OPCODE_DEVICE_LOAD)
            exit_loads++;
      }
   }

   EXPECT_EQ(stores, 0u);
   EXPECT_EQ(fills, 0u);
   EXPECT_EQ(exit_loads, 1u);
   ralloc_free(mem);
}

/* A shader without scratch (such as an internal shader or unspillable
 * preamble) must fail closed in register allocation rather than asserting in
 * debug builds or silently emitting memory operands in release builds. */
TEST(SpillFallback, NoScratchSpillFailsClosed)
{
   /* Case 1: the remat-only pass over budget when has_scratch == false. It
    * keeps every value it cannot rematerialize (here the phis) in a register,
    * so it emits no memory spill and leaves nothing for the no-scratch
    * refusal to catch. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = false;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;
      b->shader->is_preamble = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *left = agx_test_block(b->shader);
      agx_block *right = agx_test_block(b->shader);
      agx_block *join = agx_test_block(b->shader);
      agx_block_add_successor(entry, left);
      agx_block_add_successor(entry, right);
      agx_block_add_successor(left, join);
      agx_block_add_successor(right, join);

      b->cursor = agx_after_block(left);
      agx_index in_l = agx_mov(b, agx_uniform(0, AGX_SIZE_32));
      b->cursor = agx_after_block(right);
      agx_index in_r = agx_mov(b, agx_uniform(2, AGX_SIZE_32));

      b->cursor = agx_after_block(join);
      agx_index values[16];
      for (agx_index &value : values) {
         value = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *phi = agx_phi_to(b, value, 2);
         phi->src[0] = in_l;
         phi->src[1] = in_r;
      }
      for (agx_index value : values)
         agx_unit_test(b, value);

      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 24, true);
      EXPECT_FALSE(b->shader->remat_fallback_spilled);
      EXPECT_FALSE(b->shader->ra_failed);

      unsigned mem_ops = 0;
      agx_foreach_instr_global(b->shader, I) {
         agx_foreach_ssa_dest(I, d)
            mem_ops += I->dest[d].memory;
         agx_foreach_ssa_src(I, s)
            mem_ops += I->src[s].memory;
      }
      EXPECT_EQ(mem_ops, 0u);
      ralloc_free(mem);
   }

   /* Case 2: direct over-budget RA with has_scratch == false (helper 32-half
    * register file) fails closed without emitting any spill memory ops. */
   {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17C;
      key.has_scratch = false;
      key.is_helper = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index values[20];
      for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
         values[i] = agx_dfdx(b, agx_uniform(2 * i, AGX_SIZE_32));
      for (agx_index value : values)
         agx_unit_test(b, value);

      agx_ra(b->shader);
      EXPECT_TRUE(b->shader->ra_failed);

      unsigned mem_ops = 0;
      agx_foreach_instr_global(b->shader, I) {
         agx_foreach_ssa_dest(I, d)
            mem_ops += I->dest[d].memory;
         agx_foreach_ssa_src(I, s)
            mem_ops += I->src[s].memory;
      }
      EXPECT_EQ(mem_ops, 0u);
      ralloc_free(mem);
   }
}

TEST(SpillFallback, CompactKernelInfoPreservesMaxUint16Scratch)
{
   struct agx_shader_info info = {};
   info.scratch_size = UINT16_MAX;
   info.agx3_spectpr_scratch_size = UINT16_MAX;
   struct agx_precompiled_kernel_info compact = agx_compact_kernel_info(&info);
   EXPECT_EQ(compact.scratch_size, UINT16_MAX);
   EXPECT_EQ(compact.agx3_spectpr_scratch_size, UINT16_MAX);
   EXPECT_EQ(compact.agx3_tps_size, (uint32_t)UINT16_MAX);
}

/* On AGX3B and AGX3C (loop-free shaders), remat-only spilling should
 * rematerialize live constants/uniform copies when doing so crosses an
 * occupancy step boundary (e.g. 112 -> <=104 halves) with zero scratch spills.
 */
TEST(SpillFallback, Agx3OccupancyCliffRematerializesWithoutScratch)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G16G : AGX_CHIP_G17S;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->nir = rzalloc(mem, nir_shader);
      b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;

      /* 46 non-rematerializable 32-bit values (92 halves) + 10 rematerializable
       * mov_imm constants (20 halves) -> demand > 104, remat demand <= 96. */
      agx_index seed = agx_get_sr(b, 32, AGX_SR_THREAD_POSITION_IN_GRID_X);
      agx_index live[46];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_dfdx(b, agx_iadd(b, seed, agx_immediate(i + 1), 0));
      agx_index imm[10];
      for (unsigned i = 0; i < ARRAY_SIZE(imm); ++i)
         imm[i] = agx_mov_imm(b, 32, 0x3f800000u + i);
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         agx_unit_test(b, live[i]);
      for (unsigned i = 0; i < ARRAY_SIZE(imm); ++i)
         agx_unit_test(b, imm[i]);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_EQ(b->shader->scratch_size_B, 0u);
      EXPECT_LE(b->shader->max_reg, 104u);
      ralloc_free(mem);
   }
}

/* A spilled phi with a uniform source takes the uniform through a scratch
 * register, so the G17P bound on a 16-bit uniform copy's destination does
 * not apply to it. With more than that bound of spill slots live, bounding it anyway
 * asked the memory file for a live range split, and the edge's parallel copy
 * wrote a uniform (Cyberpunk 2077's compute shaders: "packer refused bitop
 * [d32:uni482 s0=32:reg4 ...]"). */
TEST(SpillPhi, SpilledPhiWithUniformSourceTakesAnySlot)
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
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);

   /* 400 halves live through the join: over half of them spill. Rcps, so
    * the spiller cannot recompute them instead. */
   b->cursor = agx_after_block(entry);
   agx_index values[200];
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i)
      values[i] = agx_dfdx(b, agx_uniform(2 * (i % 64), AGX_SIZE_32));

   b->cursor = agx_after_block(right);
   agx_index computed = agx_fadd(b, agx_uniform(140, AGX_SIZE_16),
                                 agx_uniform(142, AGX_SIZE_16));

   /* Used last, so the phis spill too. */
   b->cursor = agx_after_block(join);
   agx_index phis[8];
   for (agx_index &phi : phis) {
      phi = agx_temp(b->shader, AGX_SIZE_16);
      agx_instr *I = agx_phi_to(b, phi, 2);
      I->src[0] = agx_uniform(144, AGX_SIZE_16);
      I->src[1] = computed;
   }
   for (agx_index value : values)
      agx_unit_test(b, value);
   for (agx_index phi : phis)
      agx_unit_test(b, phi);

   /* Spill everything, so the phis land in the memory file too. */
   const unsigned saved_debug = agx_compiler_debug;
   agx_compiler_debug |= AGX_DBG_SPILL;
   agx_ra(b->shader);
   agx_compiler_debug = saved_debug;
   ASSERT_FALSE(b->shader->ra_failed);

   agx_foreach_instr_global(b->shader, I) {
      agx_foreach_dest(I, d)
         EXPECT_NE(I->dest[d].type, AGX_INDEX_UNIFORM);
   }
   ralloc_free(mem);
}

/* On a non-loop pure merge block (no body instructions), a phi whose missing
 * source count does not exceed the edges that would need spill stores can
 * claim spare entry registers instead of forcing a spilled-phi cascade. */
TEST(SpillPhi, PureMergePhiUsesSpareEntryRoom)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.has_scratch = true;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->any_cf = true;

   agx_block *entry = agx_start_block(b->shader);
   agx_block *left = agx_test_block(b->shader);
   agx_block *right = agx_test_block(b->shader);
   agx_block *join = agx_test_block(b->shader);
   agx_block *use_blk = agx_test_block(b->shader);
   agx_block_add_successor(entry, left);
   agx_block_add_successor(entry, right);
   agx_block_add_successor(left, join);
   agx_block_add_successor(right, join);
   agx_block_add_successor(join, use_blk);

   b->cursor = agx_after_block(entry);
   agx_index v = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));

   /* left evicts v under pressure so v is missing from W_exit(left). */
   b->cursor = agx_after_block(left);
   agx_index spike[8];
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      spike[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
   for (agx_index s : spike)
      agx_unit_test(b, s);

   /* join is a pure merge block (only the phi, read later in use_blk). */
   b->cursor = agx_before_block(join);
   agx_index phi_dst = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *phi = agx_phi_to(b, phi_dst, 2);
   phi->src[agx_predecessor_index(join, left)] = v;
   phi->src[agx_predecessor_index(join, right)] = agx_immediate(0);

   b->cursor = agx_after_block(use_blk);
   agx_unit_test(b, phi_dst);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16 + 8, false);

   agx_foreach_phi_in_block(join, I) {
      EXPECT_FALSE(I->dest[0].memory);
   }
   ralloc_free(mem);
}

/* Inside a loop, a non-header merge block whose phi is consumed inside the
 * loop (even when the merge block itself has body instructions) can claim
 * leftover entry registers at tier 4 when incoming spill stores >= missing
 * fills, while a post-loop-only phi stays spilled so the loop does not pay
 * per-iteration edge fills for an exit-only value. */
TEST(SpillPhi, InLoopMergePhiUsesSpareEntryRoom)
{
   for (bool use_inside_loop : {true, false}) {
      SCOPED_TRACE(use_inside_loop);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.has_scratch = true;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->any_cf = true;

      agx_block *entry = agx_start_block(b->shader);
      agx_block *hdr = agx_test_block(b->shader);
      agx_block *left = agx_test_block(b->shader);
      agx_block *right = agx_test_block(b->shader);
      agx_block *join = agx_test_block(b->shader);
      agx_block *latch = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      hdr->loop_header = true;
      agx_block_add_successor(entry, hdr);
      agx_block_add_successor(hdr, left);
      agx_block_add_successor(hdr, right);
      agx_block_add_successor(left, join);
      agx_block_add_successor(right, join);
      agx_block_add_successor(join, latch);
      agx_block_add_successor(latch, hdr);
      agx_block_add_successor(latch, exit_blk);

      b->cursor = agx_after_block(entry);
      agx_index v = agx_dfdx(b, agx_uniform(0, AGX_SIZE_32));

      /* left evicts v under pressure so v is missing from W_exit(left). */
      b->cursor = agx_after_block(left);
      agx_index spike[8];
      for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
         spike[i] = agx_dfdx(b, agx_uniform(4 + 2 * i, AGX_SIZE_32));
      for (agx_index s : spike)
         agx_unit_test(b, s);

      /* join has a body instruction (unrelated to phi_dst) so dist >= cycles,
       * defined locally so agx_repair_ssa() adds no extra phi in join. */
      b->cursor = agx_before_block(join);
      agx_index phi_dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *phi = agx_phi_to(b, phi_dst, 2);
      phi->src[agx_predecessor_index(join, left)] = v;
      phi->src[agx_predecessor_index(join, right)] = agx_immediate(0);
      b->cursor = agx_after_block(join);
      agx_index local_body = agx_dfdx(b, agx_uniform(2, AGX_SIZE_32));
      agx_unit_test(b, local_body);

      if (use_inside_loop) {
         b->cursor = agx_after_block(latch);
         agx_unit_test(b, phi_dst);
      } else {
         b->cursor = agx_after_block(exit_blk);
         agx_unit_test(b, phi_dst);
      }

      agx_compute_liveness(b->shader);
      agx_spill(b->shader, 16 + 8, false);

      agx_foreach_phi_in_block(join, I) {
         EXPECT_EQ(I->dest[0].memory, !use_inside_loop);
      }
      ralloc_free(mem);
   }
}

static agx_builder *
build_wide_explicit_lod_sample_shader(void *mem, agx_shader_key *key,
                                      bool remat_sources)
{
   agx_builder *b = agx_test_builder(mem);
   *key = {};
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G16G;
   key->has_scratch = true;
   b->shader->key = key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->nir = rzalloc(mem, nir_shader);
   b->shader->nir->info.stage = MESA_SHADER_COMPUTE;
   b->shader->nir->info.workgroup_size[0] = 32;
   b->shader->nir->info.workgroup_size[1] = 1;
   b->shader->nir->info.workgroup_size[2] = 1;

   agx_index tex =
      remat_sources ? agx_mov_imm(b, 64, 1) : agx_dfdx(b, agx_uniform(0, AGX_SIZE_64));
   agx_index smp =
      remat_sources ? agx_mov_imm(b, 64, 2) : agx_dfdx(b, agx_uniform(4, AGX_SIZE_64));
   agx_index coords_x =
      remat_sources ? agx_mov_imm(b, 32, 3) : agx_dfdx(b, agx_uniform(8, AGX_SIZE_32));
   agx_index coords_y =
      remat_sources ? agx_mov_imm(b, 32, 4) : agx_dfdx(b, agx_uniform(10, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coords, 2);
   col->src[0] = coords_x;
   col->src[1] = coords_y;
   agx_index lod =
      remat_sources ? agx_mov_imm(b, 16, 0) : agx_dfdx(b, agx_uniform(12, AGX_SIZE_16));

   /* Evict tex and smp under tight spill budgets so texture_sample reloads
    * multiple sources while its late-kill sources (13 halves) plus vec4 dest
    * (8 halves) exceed the legacy 24 - 8 = 16 half budget. */
   agx_index spike[6];
   for (unsigned i = 0; i < ARRAY_SIZE(spike); ++i)
      spike[i] = agx_dfdx(b, agx_uniform(16 + 2 * i, AGX_SIZE_32));
   for (agx_index s : spike)
      agx_unit_test(b, s);

   agx_index dst = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, dst, coords, lod, agx_immediate(0), tex, smp,
                         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf,
                         false, false, false, AGX_GATHER_NONE, false);
   agx_instr *sp = agx_split(b, 4, dst);
   for (unsigned c = 0; c < 4; ++c) {
      sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, sp->dest[c]);
   }
   return b;
}

TEST(SpillBudget, ForceSpillingFitsWideExplicitLodTextureSample)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = build_wide_explicit_lod_sample_shader(mem, &key, false);

   EXPECT_EQ(agx_spill_min_registers(b->shader), 13u + 8u + 8u);

   const unsigned saved_debug = agx_compiler_debug;
   agx_compiler_debug |= AGX_DBG_SPILL;
   agx_ra(b->shader);
   agx_compiler_debug = saved_debug;

   EXPECT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}

TEST(SpillBudget, InfeasibleBudgetFailsCleanlyWithoutEvictingSources)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = build_wide_explicit_lod_sample_shader(mem, &key, false);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 24, false);
   EXPECT_TRUE(b->shader->ra_failed);
   ralloc_free(mem);
}

TEST(SpillBudget, RematOnlyKeepsCurrentInstrRematSources)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key;
   agx_builder *b = build_wide_explicit_lod_sample_shader(mem, &key, true);

   agx_compute_liveness(b->shader);
   agx_spill(b->shader, 16, true);
   EXPECT_FALSE(b->shader->ra_failed);
   ralloc_free(mem);
}
