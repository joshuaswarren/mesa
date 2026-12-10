/*
 * SPDX-License-Identifier: MIT
 */

#include "agx3_pack.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_test.h"

#include <gtest/gtest.h>

static void
pass(agx_context *ctx)
{
   agx_hoist_loads(ctx);
   agx_reindex_ssa(ctx);
}

#define CASE(instr, expected) INSTRUCTION_CASE(instr, expected, pass)
#define NEGCASE(instr)        INSTRUCTION_CASE(instr, instr, pass)

class HoistLoads : public testing::Test {
 protected:
   HoistLoads()
   {
      mem_ctx = ralloc_context(NULL);
   }

   ~HoistLoads()
   {
      ralloc_free(mem_ctx);
   }

   void *mem_ctx;
};

static agx_index
load(agx_builder *b, agx_index off, bool coherent)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, v, agx_uniform(0, AGX_SIZE_64), off, AGX_FORMAT_I32, 1,
                      0, coherent);
   return v;
}

TEST_F(HoistLoads, AboveAluAndThreadgroupBarrier)
{
   CASE(
      {
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsPureAddrProducerChain)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, HoistsTwoStepAddrChainPreservingOrder)
{
   CASE(
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index scaled = agx_iadd(b, idx, idx, 0);
         agx_index off = agx_iadd(b, scaled, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, AddrProducerNeverMovesDownward)
{
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_index mid = agx_iadd(b, off, agx_immediate(8), 0);
         agx_unit_test(b, v);
         agx_unit_test(b, mid);
      });
}

TEST_F(HoistLoads, NotAboveDeviceStore)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_device_store(b, x, agx_uniform(0, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveMemoryBarrier)
{
   NEGCASE({
      agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
      agx_memory_barrier(b);
      agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDoorbell)
{
   NEGCASE({
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_doorbell(b, 1);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveUniformStoreConflict)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_uniform_store(b, x, agx_immediate(20), 1);
      agx_index off = agx_iadd(b, agx_uniform(20, AGX_SIZE_32), agx_immediate(4), 0);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, AboveUniformStoreDisjoint)
{
   CASE(
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index v = load(b, off, false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_uniform_store(b, x, agx_immediate(32), 1);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, CoherentLoadStays)
{
   NEGCASE({
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index y = agx_fadd(b, x, x);
      agx_index v = load(b, off, true);
      agx_unit_test(b, v);
      agx_unit_test(b, y);
   });
}

TEST_F(HoistLoads, ComputeSyncCrossesThreadgroupBarrierStopsAtMemoryBarrier)
{
   /* In compute shaders, threadgroup_barrier synchronizes threadgroup/shared
    * execution only (not global device memory), so an independent non-coherent
    * device_load may hoist across it. A preceding memory_barrier orders global
    * memory and must stop the load from crossing past the memory boundary.
    */
   CASE(
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_threadgroup_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      },
      {
         agx_index base = agx_mov_imm(b, AGX_SIZE_32, 0x100);
         agx_memory_barrier(b);
         agx_index off = agx_iadd(b, base, agx_immediate(4), 0);
         agx_index v = load(b, off, false);
         agx_threadgroup_barrier(b);
         agx_unit_test(b, v);
      });
}

/* M5 vertex and fragment programs run the hoist with an AGX3 key. */
static agx_shader_key m5_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   return key;
}();

/* AGX2 runs the hoist on compute programs. */
static agx_shader_key agx2_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   key.dev.chip = AGX_CHIP_G13G;
   return key;
}();

static agx_index
load_base(agx_builder *b, unsigned base, unsigned off)
{
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_device_load_to(b, v, agx_uniform(base, AGX_SIZE_64),
                      agx_immediate(off), AGX_FORMAT_I32, 1, 0, false);
   return v;
}

TEST_F(HoistLoads, Agx3SameBaseAscendingKeepsOrder)
{
   /* An ascending same-base pair keeps its order: the higher-offset load moves
    * above intervening ALU and consumers, stopping right behind the lower load
    * so both stay in flight in ascending order without a scoreboard wait. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_index y = agx_fadd(b, a, a);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, x);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseDescendingSortsAscending)
{
   /* A strictly lower disjoint load from the same base crosses a higher-offset
    * load, turning a descending pair into an ascending one so scoreboard
    * assignment can keep both in flight without waits. */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_index v = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index v = load_base(b, 0, 0);
         agx_index a = load_base(b, 0, 4);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, a, x);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseSameRegIdxDescendingSortsAscending)
{
   /* Same base + same SSA index with strictly lower memory_byte_offset flips
    * into ascending order too (the vertex-attribute pattern). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         agx_index y = agx_fadd(b, a, a);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         la->memory_index_is_bytes = true;
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index idx = agx_mov_imm(b, AGX_SIZE_32, 8);
         agx_index v = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *lv = agx_device_load_to(
            b, v, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I16, 1, 0, false);
         lv->memory_byte_offset = 32;
         lv->memory_index_is_bytes = true;
         agx_index a = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *la = agx_device_load_to(
            b, a, agx_uniform(0, AGX_SIZE_64), idx, AGX_FORMAT_I32, 1, 0, false);
         la->memory_byte_offset = 36;
         la->memory_index_is_bytes = true;
         agx_index y = agx_fadd(b, a, a);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3SameBaseOverlappingOrDynamicKeepsOrder)
{
   /* Overlapping ranges ([0, 16) vs [4, 8)) or incomparable dynamic indices
    * do not flip past an earlier same-base load. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                         AGX_FORMAT_I32, 0xf, 0, false);
      agx_index v = load_base(b, 0, 1);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });

   NEGCASE({
      b->shader->key = &m5_key;
      agx_index i0 = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index a = load(b, i0, false);
      agx_index i1 = agx_mov_imm(b, AGX_SIZE_32, 0);
      agx_index v = load(b, i1, false);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx3OtherBaseLoadKeepsOrder)
{
   /* Non-same-base loads in compute/fragment preserve issue order instead of
    * reversing when hoisted, keeping the earliest-consumed load issued first. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index a = load_base(b, 0, 4);
      agx_index v = load_base(b, 8, 0);
      agx_unit_test(b, a);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, Agx2SameBaseLoadCrosses)
{
   /* On AGX2 the order of loads is free. */
   CASE(
      {
         b->shader->key = &agx2_key;
         agx_index a = load_base(b, 0, 0);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      },
      {
         b->shader->key = &agx2_key;
         agx_index v = load_base(b, 0, 4);
         agx_index a = load_base(b, 0, 0);
         agx_unit_test(b, a);
         agx_unit_test(b, v);
      });
}

TEST_F(HoistLoads, Agx3HoistsAcrossSameBaseSplitAndCollectConsumers)
{
   /* Ascending loads hoist across consumers of earlier same-base loads, even
    * through splits and mixed collects (the scoreboard pass orders any
    * remaining non-ascending pair after register allocation). */
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_index v = load_base(b, 0, 4);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index a = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_device_load_to(b, a, agx_uniform(0, AGX_SIZE_64),
                            agx_immediate(0), AGX_FORMAT_I32, 0x3, 0, false);
         agx_index v = load_base(b, 0, 4);
         agx_instr *sp = agx_split(b, 2, a);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index c = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, c, 2);
         col->src[0] = sp->dest[0];
         col->src[1] = x;
         agx_index y = agx_fadd(b, sp->dest[1], x);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3OtherBaseConsumerCrossed)
{
   /* A later load from another base crosses intervening consumers of an
    * earlier load and stops behind that earlier load, preserving earliest-use
    * order across multi-load batches. */
   CASE(
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index y = agx_fadd(b, a, a);
         agx_index v = load_base(b, 0, 0);
         agx_index z = agx_fadd(b, v, y);
         agx_index w = load_base(b, 16, 0);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      },
      {
         b->shader->key = &m5_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index a = load_base(b, 8, 64);
         agx_index v = load_base(b, 0, 0);
         agx_index w = load_base(b, 16, 0);
         agx_index y = agx_fadd(b, a, a);
         agx_index z = agx_fadd(b, v, y);
         agx_unit_test(b, w);
         agx_unit_test(b, z);
      });
}

TEST_F(HoistLoads, Agx3NotAboveCoverageInput)
{
   /* The fragment-input entry marker sits on an opening coverage read. */
   const enum agx_sr srs[] = {AGX_SR_INPUT_SAMPLE_MASK, AGX_SR_COVERAGE_MASK};
   for (unsigned i = 0; i < ARRAY_SIZE(srs); ++i) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_index c = agx_temp(b->shader, AGX_SIZE_16);
         agx_get_sr_to(b, c, srs[i]);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
         agx_unit_test(b, c);
      });
   }
}

TEST_F(HoistLoads, Agx3NotAboveScopedBarrier)
{
   for (unsigned scope = AGX3_BARRIER_SCOPE_EXECUTION;
        scope <= AGX3_BARRIER_SCOPE_SCS_PUBLISH; ++scope) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
         agx_scoped_barrier_agx3(b, (enum agx3_barrier_scope)scope);
         agx_index v = load(b, off, false);
         agx_unit_test(b, v);
      });
   }
}

TEST_F(HoistLoads, NotAbovePixelWait)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_wait_pix(b, 0x0001);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveSampleMask)
{
   /* A load never moves above a discard, so no lane killed before it loads. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index mask = agx_mov_imm(b, 16, 1);
      agx_sample_mask(b, agx_immediate(0xff), mask);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveNativeDiscard)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index word = agx_mov_imm(b, 16, 1);
      agx_sample_mask_agx3(b, agx_mov_imm(b, 16, 1), word, 2);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveDerivative)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      agx_dfdx_to(b, d, x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
      agx_unit_test(b, d);
   });
}

TEST_F(HoistLoads, NotAboveVertexOutput)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_st_vary(b, agx_immediate(4), x);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

TEST_F(HoistLoads, NotAboveStoreToOtherBase)
{
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index off = agx_mov_imm(b, AGX_SIZE_32, 4);
      agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0x3f800000);
      agx_device_store(b, x, agx_uniform(8, AGX_SIZE_64), off, AGX_FORMAT_I32,
                       1, 0, false);
      agx_index v = load(b, off, false);
      agx_unit_test(b, v);
   });
}

static agx_index
tex_sample(agx_builder *b, agx_index coords, enum agx_lod_mode lod_mode)
{
   agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_immediate(0), agx_null(),
                         AGX_DIM_2D, lod_mode, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   return v;
}

TEST_F(HoistLoads, Agx3HoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });

   CASE(
      {
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &m5_key;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_image_load_to(b, v, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false,
                           false);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}

TEST_F(HoistLoads, Agx3TextureOpsDoNotCrossThreadgroupBarrierOrAutoLod)
{
   /* Explicit-LOD texture sample must not cross threadgroup_barrier. */
   NEGCASE({
      b->shader->key = &m5_key;
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_threadgroup_barrier(b);
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
   });

   /* Implicit-LOD samples (including AUTO_LOD_BIAS_MIN) stay in place. */
   for (enum agx_lod_mode mode :
        {AGX_LOD_MODE_AUTO_LOD, AGX_LOD_MODE_AUTO_LOD_BIAS,
         AGX_LOD_MODE_AUTO_LOD_BIAS_MIN}) {
      NEGCASE({
         b->shader->key = &m5_key;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, mode);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
   }

   /* Fragment texture ops must not hoist ahead of coefficient interpolation,
    * preserving interpolation-before-pixel-entry order. */
   NEGCASE({
      b->shader->key = &m5_key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index interp = agx_temp(b->shader, AGX_SIZE_32);
      agx_interp_agx3_to(b, interp, agx_immediate(0), agx_null(),
                         AGX_INTERPOLATION_CENTER, false);
      agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
      agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col = agx_collect_to(b, coords, 2);
      col->src[0] = c0;
      col->src[1] = c1;
      agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
      agx_unit_test(b, v);
      agx_unit_test(b, interp);
   });
}

static agx_shader_key agx3b_key = [] {
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   return key;
}();

TEST_F(HoistLoads, Agx3BHoistsExplicitLodSampleAndImageLoadAboveAlu)
{
   CASE(
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      },
      {
         b->shader->key = &agx3b_key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         agx_index c0 = agx_mov_imm(b, AGX_SIZE_32, 1);
         agx_index c1 = agx_mov_imm(b, AGX_SIZE_32, 2);
         agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col = agx_collect_to(b, coords, 2);
         col->src[0] = c0;
         col->src[1] = c1;
         agx_index v = tex_sample(b, coords, AGX_LOD_MODE_LOD_MIN);
         agx_index x = agx_mov_imm(b, AGX_SIZE_32, 0xcafe);
         agx_index y = agx_fadd(b, x, x);
         agx_unit_test(b, v);
         agx_unit_test(b, y);
      });
}
