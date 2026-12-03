/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <vector>
#include "agx_test.h"

#include <gtest/gtest.h>

static int
block_peak_halves(agx_context *ctx, agx_block *block)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   int out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      out += size16[v];
   }
   int pressure = 0, peak = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      int delta = 0;
      agx_foreach_ssa_dest(I, d) {
         if (live[I->dest[d].value])
            delta -= agx_index_size_16(I->dest[d]);
      }
      agx_foreach_ssa_src(I, s) {
         bool dupe = false;
         for (unsigned i = 0; i < s; ++i) {
            if (agx_is_equiv(I->src[i], I->src[s])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !live[I->src[s].value])
            delta += agx_index_size_16(I->src[s]);
      }
      pressure += delta;
      peak = MAX2(peak, pressure);
      agx_foreach_ssa_dest(I, d)
         live[I->dest[d].value] = false;
      agx_foreach_ssa_src(I, s)
         live[I->src[s].value] = true;
   }
   return out + peak;
}

class Agx3bCoopmatSchedule : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);

   ~Agx3bCoopmatSchedule()
   {
      ralloc_free(mem);
   }

   agx_builder *make_compute_shader(agx_shader_key *key, bool coopmat,
                                    unsigned wg_x)
   {
      *key = {};
      key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key->dev.chip = AGX_CHIP_G16G;

      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = key;
      ctx->out = rzalloc(mem, agx_shader_info);
      ctx->stage = MESA_SHADER_COMPUTE;
      ctx->nir = rzalloc(mem, nir_shader);
      ctx->nir->info.stage = MESA_SHADER_COMPUTE;
      ctx->nir->info.workgroup_size[0] = wg_x;
      ctx->nir->info.workgroup_size[1] = 1;
      ctx->nir->info.workgroup_size[2] = 1;
      ctx->nir->info.workgroup_size_variable = false;
      ctx->nir->info.cs.has_cooperative_matrix = coopmat;
      return b;
   }
};

/* Non-cooperative-matrix AGX3B compute kernels cap dynamic load-hoist register
 * growth inside their current occupancy step so memory-bound kernels never drop
 * resident threads/core. */
TEST_F(Agx3bCoopmatSchedule, NonCoopmatStaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, false, 128);
   agx_context *ctx = b->shader;

   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 40; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 8; ++i) {
      agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 0xf,
                         0, false);
      agx_instr *sp = agx_split(b, 4, v);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c)
         acc = agx_fadd(b, acc, sp->dest[c]);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index out = held[0];
   for (unsigned i = 1; i < held.size(); ++i)
      out = agx_fadd(b, out, held[i]);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 104);
   const unsigned threads_before =
      agx_occupancy_for_register_count(before).max_threads;
   EXPECT_EQ(threads_before, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads,
             threads_before);
}

/* Fixed-workgroup AGX3B cooperative-matrix loops with >= 32 loads extend their
 * register cap up to the highest occupancy step that preserves resident
 * workgroups/core, enabling wide (> 4) shared-load hoist windows without losing
 * a workgroup per core. */
TEST_F(Agx3bCoopmatSchedule, CoopmatWideWindowPreservesWorkgroupResidency)
{
   const unsigned wg_size = 256;
   agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, true, wg_size);
   agx_context *ctx = b->shader;

   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index lbase = agx_preload(b, agx_register(0, AGX_SIZE_32));
   std::vector<agx_index> held;
   /* 68 live-across f32 values (136 halves) + loop state start inside the
    * 144/160-half occupancy step (2 resident 256-thread workgroups/core);
    * extending to the 184-half step (576 threads/core) preserves 2 WGs/core. */
   for (unsigned i = 0; i < 68; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 36; ++i) {
      agx_index v = agx_temp(ctx, AGX_SIZE_32);
      agx_local_load_to(b, v, agx_immediate(i * 4), lbase, AGX_FORMAT_I32, 0x1);
      acc = agx_fadd(b, acc, v);
   }
   agx_unit_test(b, acc);

   b->cursor = agx_after_block(exit);
   agx_index out = held[0];
   for (unsigned i = 1; i < held.size(); ++i)
      out = agx_fadd(b, out, held[i]);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   const unsigned wgs_before =
      agx_occupancy_for_register_count(before).max_threads / wg_size;
   ASSERT_EQ(wgs_before, 2u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   const unsigned wgs_after =
      agx_occupancy_for_register_count(after).max_threads / wg_size;
   EXPECT_LE(after, 184);
   EXPECT_EQ(wgs_after, wgs_before);

   /* Count hoisted local loads issued before the first FADD consumer: the
    * CoopMat wide window {12, 8, 6, ...} must hoist more than the flat cap
    * of 4 loads in flight. */
   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_LOCAL_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 6u);
}

/* Under AGX3B CoopMat wide load hoisting (hoist_loads && cap > 0), ready
 * non-stalling ALU work is preferred ahead of a stalling load consumer so
 * back-to-back load->consumer stalls (gap=2) are filled with useful work. */
TEST_F(Agx3bCoopmatSchedule, CoopmatNoStallPrefersReadyWorkOverStallingConsumer)
{
   const unsigned wg_size = 256;
   agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, true, wg_size);
   agx_context *ctx = b->shader;

   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index lbase = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index k0 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index k1 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 64; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

   b->cursor = agx_after_block(body);
   agx_index acc = agx_mov_imm(b, 32, 0);
   agx_index seed = agx_fadd(b, k0, k1);
   std::vector<agx_instr *> loads;
   std::vector<agx_instr *> consumers;
   for (unsigned i = 0; i < 36; ++i) {
      agx_index v = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *ld = agx_local_load_to(b, v, agx_immediate(i * 4), lbase,
                                        AGX_FORMAT_I32, 0x1);
      loads.push_back(ld);
      agx_index prod = agx_ffma(b, v, k0, acc);
      consumers.push_back(agx_last_instr(body));
      acc = prod;
   }
   /* Independent ready ALU placed after the loads/consumers in source order.
    * Consuming `seed` keeps net register growth <= 0 so it always fits the
    * forward cap and directly exercises the no-stall tie-breaker against the
    * stalling load consumer. */
   agx_index indep = agx_fmul(b, seed, k1);
   agx_instr *indep_instr = agx_last_instr(body);
   agx_unit_test(b, acc);
   agx_unit_test(b, indep);

   b->cursor = agx_after_block(exit);
   agx_index out = held[0];
   for (unsigned i = 1; i < held.size(); ++i)
      out = agx_fadd(b, out, held[i]);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   unsigned pos = 0;
   unsigned first_load_pos = ~0u;
   unsigned first_consumer_pos = ~0u;
   unsigned indep_pos = ~0u;
   agx_foreach_instr_in_block(body, I) {
      if (I == loads[0])
         first_load_pos = pos;
      if (I == consumers[0])
         first_consumer_pos = pos;
      if (I == indep_instr)
         indep_pos = pos;
      pos++;
   }

   ASSERT_NE(first_load_pos, ~0u);
   ASSERT_NE(first_consumer_pos, ~0u);
   ASSERT_NE(indep_pos, ~0u);

   /* Independent ready ALU is hoisted ahead of the stalling load consumer,
    * and the no-stall tie-breaker keeps issuing ready non-stalling work
    * (including subsequent local loads beyond the flat window) before the
    * stalling consumer of loads[0]. */
   EXPECT_LT(indep_pos, first_consumer_pos);
   EXPECT_GE(first_consumer_pos - first_load_pos, 12u);
}
