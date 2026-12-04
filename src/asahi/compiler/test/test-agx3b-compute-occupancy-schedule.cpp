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

class Agx3bComputeOccupancySchedule : public testing::Test {
 protected:
   void *mem = ralloc_context(NULL);

   ~Agx3bComputeOccupancySchedule()
   {
      ralloc_free(mem);
   }

   agx_builder *make_compute_shader(agx_shader_key *key,
                                    enum agx_isa_encoding encoding,
                                    enum agx_chip chip, unsigned wg_x)
   {
      *key = {};
      key->dev.encoding = encoding;
      key->dev.chip = chip;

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
      return b;
   }

   agx_block *build_device_load_loop(agx_builder *b, unsigned held_f32_count,
                                     unsigned num_loads)
   {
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
      for (unsigned i = 0; i < held_f32_count; ++i)
         held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

      b->cursor = agx_after_block(body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < num_loads; ++i) {
         agx_index v = agx_vec_temp(ctx, AGX_SIZE_32, 4);
         agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32,
                            0xf, 0, false);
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

      return body;
   }
};

/* AGX3B compute shaders bound dynamic load-hoist register growth inside their
 * current occupancy step (chained_step_cap) when at least
 * AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain in the step, so memory-bound
 * kernels keep multi-load windows without dropping resident threads per core. */
TEST_F(Agx3bComputeOccupancySchedule, StaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);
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

/* When fewer than AGX_ILP_M5_LOAD_HEADROOM (16 halves) remain below the
 * occupancy-step ceiling, clamping load_growth starves the load window down
 * to single serialized loads; keep dynamic hoisting instead. */
TEST_F(Agx3bComputeOccupancySchedule, LowHeadroomKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 40, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_GT(before, 80);
   ASSERT_LE(before, 104);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 2u);
}

/* When the shader has register headroom inside its current occupancy step,
 * AGX3B compute still hoists device loads ahead of consumers while staying
 * within the step ceiling. */
TEST_F(Agx3bComputeOccupancySchedule, HoistsWithinOccupancyStepHeadroom)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 16, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LT(before, 64);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);

   unsigned hoisted_before_first_fadd = 0;
   agx_foreach_instr_in_block(body, I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         hoisted_before_first_fadd++;
      else if (I->op == AGX_OPCODE_FADD)
         break;
   }
   EXPECT_GE(hoisted_before_first_fadd, 4u);
}

/* AGX3C (M5) compute is unaffected by the AGX3B occupancy-step bound and keeps
 * its existing dynamic load-hoist growth. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeKeepsDynamicLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *body = build_device_load_loop(b, 32, 8);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 80);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_GT(after, 104);
}

/* Straight-line AGX3C compute blocks with device loads keep their occupancy
 * step under allocator-compatible RA demand (m5_cs_ra_cap) rather than
 * dropping resident threads per core across the whole dispatch. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeStraightLineStaysInOccupancyStep)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 128);
   agx_context *ctx = b->shader;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 32; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));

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
   for (agx_index h : held)
      acc = agx_fadd(b, acc, h);
   agx_unit_test(b, acc);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, entry);
   ASSERT_LE(before, 80);
   ASSERT_EQ(agx_occupancy_for_register_count(before).max_threads, 1024u);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, entry);
   EXPECT_LE(after, 104);
   EXPECT_EQ(agx_occupancy_for_register_count(after).max_threads, 1024u);
}

/* When a sampled AGX3C compute shader is compiled under the tight sampled-cap
 * budget (144 halves), dynamic load hoisting bounds its growth to that active
 * RA cap instead of expanding against the full 240-half file and causing
 * avoidable scratch spills. */
TEST_F(Agx3bComputeOccupancySchedule, Agx3cComputeSampledCapBoundsLoadGrowth)
{
   agx_shader_key key;
   agx_builder *b =
      make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, 64);
   key.has_scratch = true;
   key.optional_spills = true;
   agx_context *ctx = b->shader;
   ctx->sampled_cap_level = AGX_SAMPLED_CAP_TIGHT;
   agx_block *entry = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *body = agx_test_block(ctx);
   body->loop_header = true;
   agx_block *exit = agx_test_block(ctx);
   agx_block_add_successor(entry, body);
   agx_block_add_successor(body, body);
   agx_block_add_successor(body, exit);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(0, AGX_SIZE_64));
   agx_index c0 = agx_mov_imm(b, 32, 0);
   agx_index c1 = agx_mov_imm(b, 32, 0);
   agx_index coord = agx_vec_temp(ctx, AGX_SIZE_32, 2);
   agx_instr *col = agx_collect_to(b, coord, 2);
   col->src[0] = c0;
   col->src[1] = c1;

   agx_index tex_acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index t = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_texture_sample_to(b, t, coord, agx_immediate(0), agx_immediate(0),
                            agx_immediate(0), agx_immediate(0), agx_null(),
                            AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf, false,
                            false, false, AGX_GATHER_NONE, false);
      agx_instr *sp = agx_split(b, 4, t);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(ctx, AGX_SIZE_32);
      tex_acc = agx_fadd(b, tex_acc, sp->dest[0]);
   }

   /* Hold 56 f32s (112 halves) across the loop so pre-ILP peak is ~128 halves,
    * right inside the 144-half tight sampled cap. */
   std::vector<agx_index> held;
   for (unsigned i = 0; i < 56; ++i)
      held.push_back(agx_mov_imm(b, 32, 0x40000000u + i));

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
   agx_index out = tex_acc;
   for (agx_index h : held)
      out = agx_fadd(b, out, h);
   agx_unit_test(b, out);

   agx_validate(ctx, "before");
   const int before = block_peak_halves(ctx, body);
   ASSERT_LE(before, 144);

   agx_ilp_schedule(ctx);
   agx_validate(ctx, "after");

   const int after = block_peak_halves(ctx, body);
   EXPECT_LE(after, 144);
}


TEST_F(Agx3bComputeOccupancySchedule, PressureScheduleReordersIndepLoadsWhenSpilling)
{
   /* A block with many wide independent non-coherent local loads followed by
    * consumers exceeds the register budget when loads stay serialized, forcing
    * spills. Allowing independent load reordering when peak demand exceeds the
    * budget lets agx_pressure_schedule sink loads next to their consumers. */
   struct agx_shader_key key;
   agx_builder *b = make_compute_shader(&key, AGX_ISA_ENCODING_AGX3C,
                                        AGX_CHIP_G17S, 64);
   agx_context *ctx = b->shader;
   agx_block *blk = agx_start_block(ctx);

   const unsigned N = 36;
   agx_index loads[N];
   for (unsigned i = 0; i < N; ++i) {
      loads[i] = agx_vec_temp(ctx, AGX_SIZE_32, 4);
      agx_local_load_to(b, loads[i], agx_immediate(i * 16), agx_immediate(0),
                        AGX_FORMAT_I32, 0xf);
   }
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < N; ++i) {
      agx_instr *sp = agx_split(b, 4, loads[i]);
      acc = agx_iadd(b, acc, sp->dest[0], 0);
      acc = agx_iadd(b, acc, sp->dest[1], 0);
      acc = agx_iadd(b, acc, sp->dest[2], 0);
      acc = agx_iadd(b, acc, sp->dest[3], 0);
   }
   agx_local_store(b, acc, agx_immediate(0), agx_immediate(0),
                   AGX_FORMAT_I32, 1);

   const int before_peak = block_peak_halves(ctx, blk);
   agx_pressure_schedule(ctx);
   const int after_peak = block_peak_halves(ctx, blk);

   EXPECT_GT(before_peak, 240);
   EXPECT_LT(after_peak, 64);
}
