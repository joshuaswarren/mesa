/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>

namespace {

struct frag_schedule_shader {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *entry;
   agx_block *body;
};

static void
frag_shader_init(frag_schedule_shader *s, bool loop, bool split_entry = false)
{
   s->mem = ralloc_context(NULL);
   s->key = {};
   s->key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   s->key.dev.chip = AGX_CHIP_G17S;

   s->b = agx_test_builder(s->mem);
   s->b->shader->key = &s->key;
   s->b->shader->out = rzalloc(s->mem, agx_shader_info);
   s->b->shader->stage = MESA_SHADER_FRAGMENT;
   s->b->shader->nir = rzalloc(s->mem, nir_shader);
   s->b->shader->nir->info.stage = MESA_SHADER_FRAGMENT;
   s->entry = agx_start_block(s->b->shader);
   s->body = s->entry;
   if (loop) {
      s->body = agx_test_block(s->b->shader);
      agx_block *latch = agx_test_block(s->b->shader);
      agx_block *exit = agx_test_block(s->b->shader);
      s->body->loop_header = true;
      agx_block_add_successor(s->entry, s->body);
      agx_block_add_successor(s->body, latch);
      agx_block_add_successor(s->body, exit);
      agx_block_add_successor(latch, s->body);
   } else if (split_entry) {
      s->body = agx_test_block(s->b->shader);
      agx_block_add_successor(s->entry, s->body);
   }
}

/* Emit n independent 2D texture loads each immediately consumed by an FADD. */
static void
emit_serialized_loads(frag_schedule_shader *s, unsigned n,
                      unsigned extra_live_scalars, bool add_discard,
                      bool add_zs_emit, bool add_wait_pix_before)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_index cx = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index cy = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_instr *cc = agx_collect_to(b, coords, 2);
   cc->src[0] = cx;
   cc->src[1] = cy;

   agx_index live[48];
   assert(extra_live_scalars <= ARRAY_SIZE(live));
   for (unsigned i = 0; i < extra_live_scalars; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   b->cursor = agx_after_block(s->body);
   if (add_wait_pix_before)
      agx_wait_pix(b, 0x0001);

   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate(i % 16), agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      sum = agx_fadd(b, sum, agx_fadd(b, t0, t1));
   }

   for (unsigned i = 0; i < extra_live_scalars; ++i)
      sum = agx_fadd(b, sum, live[i]);

   if (add_discard) {
      agx_index mask = agx_mov_imm(b, 16, 0x1);
      agx_sample_mask_agx3(b, agx_immediate(1), mask, 0);
   }
   if (add_zs_emit) {
      agx_index z = agx_mov_imm(b, 32, 0x3f000000u);
      agx_zs_emit_agx3(b, z, 1);
   }

   agx_unit_test(b, sum);
}

static unsigned
loads_before_first_fadd(agx_block *block)
{
   unsigned loads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      loads += I->op == AGX_OPCODE_TEXTURE_LOAD;
   }
   return loads;
}

} /* namespace */

TEST(M5FragSampleSchedule, LoopSamplesHoistInsideOccupancyCap)
{
   frag_schedule_shader s;
   frag_shader_init(&s, true);
   emit_serialized_loads(&s, 4, 0, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GE(loads_before_first_fadd(s.body), 4u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, StepDownWindowFitsTightOccupancyCap)
{
   frag_schedule_shader s;
   frag_shader_init(&s, false, true);
   /* 26 live 32-bit values = 52 halves + coords(4) + reserved(12) = 68 halves.
    * Hoisting all 8 vec4 loads at once needs 68 + 64 = 132 > 96, while
    * bounded loads_in_flight step-down (window=2) fits strictly inside 1024T. */
   emit_serialized_loads(&s, 8, 26, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   const unsigned hoisted = loads_before_first_fadd(s.body);
   EXPECT_GE(hoisted, 2u);
   EXPECT_LT(hoisted, 8u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, LoopSafetyGuardsBlockHoisting)
{
   /* Discard / SAMPLE_MASK_AGX3 */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, true, false, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* ZS_EMIT_AGX3 */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, false, true, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* WAIT_PIX before sample */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      emit_serialized_loads(&s, 4, 0, false, false, true);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }

   /* Interlock */
   {
      frag_schedule_shader s;
      frag_shader_init(&s, true);
      s.b->shader->any_interlock = true;
      emit_serialized_loads(&s, 4, 0, false, false, false);
      agx_ilp_schedule(s.b->shader);
      EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
      ralloc_free(s.mem);
   }
}

TEST(M5FragSampleSchedule, ZeroHeadroomSkipsHoisting)
{
   /* 35 live 32-bit values = 70 halves + coords(4) + reserved(12) + 1 in-flight
    * texel(8) = 94 halves, leaving only 2 halves below the 96-half step cap
    * (104-half 1024T ceiling) -- less than one vec4 texture return (8 halves).
    * Hoisting must be skipped so register-tight shaders stay in pressure order. */
   frag_schedule_shader s;
   frag_shader_init(&s, true);
   emit_serialized_loads(&s, 4, 35, false, false, false);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}

TEST(M5FragSampleSchedule, ShaderWideTightPeakBlocksLoopHoisting)
{
   /* Entry block peaks near the 104-half ceiling (35 live 32-bit values = 70
    * halves + coords(4) + reserved(12) + 8-half texel = 94 halves), leaving
    * < 8 halves of shader-wide headroom below the 96-half step cap, while the
    * subsequent loop block itself has low local pressure. Hoisting must still
    * be skipped across the shader. */
   frag_schedule_shader s;
   frag_shader_init(&s, true);

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.entry);
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_mov_imm_to(b, coords, 0);

   agx_index live[35];
   for (unsigned i = 0; i < 35; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   agx_index pre_tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_load_to(b, pre_tex, coords, agx_immediate(0),
                       agx_immediate(0), agx_immediate(0), agx_zero(),
                       agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                       0xf, false, false);
   agx_instr *pre_sp = agx_split(b, 4, pre_tex);
   for (unsigned c = 0; c < 4; ++c)
      pre_sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index acc = agx_fadd(b, pre_sp->dest[0], pre_sp->dest[1]);
   acc = agx_fadd(b, acc, agx_fadd(b, pre_sp->dest[2], pre_sp->dest[3]));
   for (unsigned i = 0; i < 35; ++i)
      acc = agx_fadd(b, acc, live[i]);

   /* Loop body has only acc + coords live, plus 4 serialized texture loads. */
   b->cursor = agx_after_block(s.body);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, texel, coords, agx_immediate(0),
                          agx_immediate(0), agx_immediate((i + 1) % 16), agx_zero(),
                          agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
                          0xf, false, false);
      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t0 = agx_fadd(b, sp->dest[0], sp->dest[1]);
      agx_index t1 = agx_fadd(b, sp->dest[2], sp->dest[3]);
      acc = agx_fadd(b, acc, agx_fadd(b, t0, t1));
   }
   agx_unit_test(b, acc);

   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(loads_before_first_fadd(s.body), 1u);

   agx_ra(s.b->shader);
   EXPECT_FALSE(s.b->shader->ra_failed);
   EXPECT_LE(s.b->shader->max_reg + 1u, 104u);
   ralloc_free(s.mem);
}
