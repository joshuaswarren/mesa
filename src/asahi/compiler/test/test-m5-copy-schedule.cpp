/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_test.h"

#include <gtest/gtest.h>
#include <vector>

/* M5 copy loops: reorderable image reads issue ahead of the writes that
 * consume them, as Apple's compiler does for a vertex copy loop (four SMP,
 * then four IMGWCI). */

namespace {

struct copy_shader {
   void *mem;
   agx_shader_key key;
   agx_builder *b;
   agx_block *body;
};

static void
copy_shader_init(copy_shader *s, mesa_shader_stage stage, bool loop)
{
   s->mem = ralloc_context(NULL);
   s->key = {};
   s->key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   s->key.dev.chip = AGX_CHIP_G17S;
   s->b = agx_test_builder(s->mem);
   s->b->shader->key = &s->key;
   s->b->shader->out = rzalloc(s->mem, agx_shader_info);
   s->b->shader->stage = stage;
   s->b->shader->nir = rzalloc(s->mem, nir_shader);
   s->b->shader->nir->info.stage = stage;
   s->body = agx_start_block(s->b->shader);
   if (loop) {
      agx_block *entry = s->body;
      s->body = agx_test_block(s->b->shader);
      agx_block *exit = agx_test_block(s->b->shader);
      s->body->loop_header = true;
      agx_block_add_successor(entry, s->body);
      agx_block_add_successor(s->body, s->body);
      agx_block_add_successor(s->body, exit);
   }
}

/* Copy n texels at constant x coordinates defined in the entry block. */
static void
emit_copies(copy_shader *s, unsigned n, bool reorderable)
{
   agx_builder *b = s->b;
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index x[16];
   assert(n <= 16);
   for (unsigned i = 0; i < n; ++i)
      x[i] = agx_mov_imm(b, 32, i);

   b->cursor = agx_after_block(s->body);
   for (unsigned i = 0; i < n; ++i) {
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *collect = agx_collect_to(b, coords, 3);
      collect->src[0] = x[i];
      collect->src[1] = y;
      collect->src[2] = z;

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *load = agx_image_load_to(
         b, texel, coords, agx_zero(), agx_zero(), agx_immediate(1),
         agx_immediate(0), agx_null(), AGX_DIM_3D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false);
      load->mask = 1;
      load->memory_can_reorder = reorderable;
      agx_image_write(b, texel, coords, agx_zero(),
                      agx_uniform(8, AGX_SIZE_64),
                      agx_register(28, AGX_SIZE_32), AGX_DIM_3D, false);
   }
}

/* Largest number of reads issued ahead of the first unissued write. */
static unsigned
max_reads_in_flight(agx_block *block, unsigned *first_write_at)
{
   unsigned loads = 0, writes = 0, max = 0, pos = 0;
   *first_write_at = ~0u;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_LOAD) {
         ++loads;
         max = MAX2(max, loads - writes);
      } else if (I->op == AGX_OPCODE_IMAGE_WRITE) {
         if (writes == 0)
            *first_write_at = pos;
         ++writes;
      }
      ++pos;
   }
   return max;
}

static unsigned
loads_before_first_write(agx_block *block)
{
   unsigned loads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_WRITE)
         break;
      loads += I->op == AGX_OPCODE_IMAGE_LOAD;
   }
   return loads;
}

/* n device loads, each added into a running sum right after it. */
static void
emit_load_uses(copy_shader *s, unsigned n)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->body);
   agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index sum = agx_preload(b, agx_register(6, AGX_SIZE_32));
   for (unsigned i = 0; i < n; ++i) {
      agx_index value = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, value, address, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 1, 0, false);
      sum = agx_iadd(b, sum, value, 0);
   }
   agx_unit_test(b, sum);
}

static unsigned
loads_before_first_add(agx_block *block)
{
   unsigned loads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IADD)
         break;
      loads += I->op == AGX_OPCODE_DEVICE_LOAD;
   }
   return loads;
}

} /* namespace */

TEST(M5CopySchedule, VertexReadsIssueAheadOfWrites)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_VERTEX, false);
   emit_copies(&s, 8, true);
   agx_ilp_schedule(s.b->shader);

   unsigned first_write;
   EXPECT_EQ(loads_before_first_write(s.body), 4u);
   EXPECT_EQ(max_reads_in_flight(s.body, &first_write), 4u);
   ralloc_free(s.mem);
}

TEST(M5CopySchedule, OrderedReadsStayBehindWrites)
{
   /* A read that may observe an earlier write keeps memory order. */
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_VERTEX, false);
   emit_copies(&s, 8, false);
   agx_ilp_schedule(s.b->shader);

   unsigned first_write;
   EXPECT_EQ(loads_before_first_write(s.body), 1u);
   EXPECT_EQ(max_reads_in_flight(s.body, &first_write), 1u);
   ralloc_free(s.mem);
}

TEST(M5CopySchedule, LoopConstantsRematerializedInBody)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_VERTEX, true);
   emit_copies(&s, 8, true);
   agx_ilp_schedule(s.b->shader);

   /* Every coordinate constant is now defined in the loop body. */
   unsigned body_constants = 0;
   agx_foreach_instr_in_block(s.body, I)
      body_constants += I->op == AGX_OPCODE_MOV_IMM;
   EXPECT_EQ(body_constants, 8u);
   agx_foreach_instr_in_block(agx_start_block(s.b->shader), I)
      EXPECT_NE(I->op, AGX_OPCODE_MOV_IMM);

   unsigned first_write;
   EXPECT_EQ(loads_before_first_write(s.body), 4u);
   EXPECT_EQ(max_reads_in_flight(s.body, &first_write), 4u);
   ralloc_free(s.mem);
}

TEST(M5CopySchedule, LegacyISAIsUnchanged)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_VERTEX, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   s.key.dev.chip = AGX_CHIP_G17P;
   emit_copies(&s, 8, true);
   agx_ilp_schedule(s.b->shader);

   unsigned first_write;
   EXPECT_EQ(loads_before_first_write(s.body), 1u);
   EXPECT_EQ(max_reads_in_flight(s.body, &first_write), 1u);
   ralloc_free(s.mem);
}

TEST(M5CopySchedule, AGX3BVertexReadsIssueAheadOfWrites)
{
   for (bool reorderable : {false, true}) {
      SCOPED_TRACE(reorderable);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_VERTEX, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G17P;
      emit_copies(&s, 8, reorderable);
      agx_ilp_schedule(s.b->shader);

      EXPECT_EQ(loads_before_first_write(s.body), reorderable ? 4u : 1u);
      ralloc_free(s.mem);
   }
}

/* M5 compute device loads issue ahead of their uses, as samples do. */
TEST(M5CopySchedule, ComputeDeviceLoadsIssueAheadOfUses)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   emit_load_uses(&s, 6);
   agx_ilp_schedule(s.b->shader);
   EXPECT_GT(loads_before_first_add(s.body), 1u);
   ralloc_free(s.mem);
}

/* G18G compiles as AGX3C with emit_agx3d and keeps the pressure order. */
TEST(M5CopySchedule, G18GComputeDeviceLoadsKeepTheirOrder)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   s.key.dev.chip = AGX_CHIP_G17G;
   s.key.dev.emit_agx3d = true;
   emit_load_uses(&s, 6);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(loads_before_first_add(s.body), 1u);
   ralloc_free(s.mem);
}

/* G18G compute blocks taking the sample-hoist path still need size16 allocated
 * for ilp_block_peak() even when shared_compute_loads is disabled. */
TEST(M5CopySchedule, G18GComputeCopyLoopMeasuresPeakWithoutCrash)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, true);
   s.key.dev.chip = AGX_CHIP_G17G;
   s.key.dev.emit_agx3d = true;
   emit_copies(&s, 4, true);
   agx_ilp_schedule(s.b->shader);
   unsigned first_write = 0;
   EXPECT_GT(max_reads_in_flight(s.body, &first_write), 1u);
   ralloc_free(s.mem);
}

namespace {

/* n device loads of `channels` words, each consumed right after it, with
 * `live` 32-bit values defined before them and read after the last. */
static void
emit_wide_load_uses(copy_shader *s, unsigned n, unsigned channels,
                    unsigned live)
{
   agx_builder *b = s->b;
   b->cursor = agx_after_block(s->body);
   agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index held[64];
   assert(live <= 64);
   for (unsigned i = 0; i < live; ++i)
      held[i] = agx_mov_imm(b, 32, 1000 + i);
   agx_index sum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < n; ++i) {
      agx_index value = agx_vec_temp(b->shader, AGX_SIZE_32, channels);
      agx_device_load_to(b, value, address, agx_immediate(i * 4 * channels),
                         AGX_FORMAT_I32, BITFIELD_MASK(channels), 0, false);
      agx_index first = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *split = agx_split(b, channels, value);
      split->dest[0] = first;
      for (unsigned c = 1; c < channels; ++c)
         split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      sum = agx_iadd(b, sum, first, 0);
      for (unsigned c = 1; c < channels; ++c)
         sum = agx_iadd(b, sum, split->dest[c], 0);
   }
   for (unsigned i = 0; i < live; ++i)
      sum = agx_iadd(b, sum, held[i], 0);
   agx_unit_test(b, sum);
}

/* Largest number of device loads issued whose results nothing has read yet */
static unsigned
max_device_loads_in_flight(agx_block *block)
{
   unsigned issued = 0, read = 0, max = 0;
   std::vector<unsigned> pending;
   agx_foreach_instr_in_block(block, I) {
      agx_foreach_ssa_src(I, s) {
         for (unsigned p = 0; p < pending.size(); ++p) {
            if (pending[p] == I->src[s].value) {
               pending.erase(pending.begin() + p);
               ++read;
               break;
            }
         }
      }
      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         pending.push_back(I->dest[0].value);
         ++issued;
         max = MAX2(max, issued - read);
      }
   }
   return max;
}

} /* namespace */

/* Compute device loads issue ahead of their uses a few at a time (four in
 * flight), not all of a block's loads before the first use. */
TEST(M5CopySchedule, ComputeDeviceLoadsStayBoundedInFlight)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   emit_wide_load_uses(&s, 16, 1, 0);
   agx_ilp_schedule(s.b->shader);
   const unsigned in_flight = max_device_loads_in_flight(s.body);
   EXPECT_GE(in_flight, 2u);
   EXPECT_LE(in_flight, 4u);
   ralloc_free(s.mem);
}

/* Near the top of an occupancy step there is no room for a vec4 load's
 * result ahead of its use: the loads keep their order. */
TEST(M5CopySchedule, TraversalDeviceLoadsStayInsideTheOccupancyStep)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   s.b->shader->out->uses_ray_traversal = true;
   emit_wide_load_uses(&s, 8, 4, 46);
   agx_ilp_schedule(s.b->shader);
   EXPECT_EQ(max_device_loads_in_flight(s.body), 1u);
   ralloc_free(s.mem);
}

/* These vec4 loads straddle a legacy occupancy boundary. Both files have
 * room to overlap them under Dynamic Caching. */
TEST(M5CopySchedule, DynamicCachingDeviceLoadsCrossAnOccupancyBoundary)
{
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(encoding);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.key.dev.encoding = encoding;
      s.key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3B
                         ? AGX_CHIP_G17P : AGX_CHIP_G17S;
      emit_wide_load_uses(&s, 8, 4, 46);
      agx_ilp_schedule(s.b->shader);
      EXPECT_GE(max_device_loads_in_flight(s.body), 2u);
      EXPECT_LE(max_device_loads_in_flight(s.body), 4u);
      ralloc_free(s.mem);
   }
}

/* The headroom rule at its edges: at least 16 halves free below the top of
 * the step enables the windows, the step lookup includes its top, and the
 * last step (256 halves) keeps the issue-order schedule. */
TEST(M5CopySchedule, DeviceLoadCapBoundaries)
{
   EXPECT_EQ(agx_ilp_m5_device_load_cap(0), 96);
   EXPECT_EQ(agx_ilp_m5_device_load_cap(88), 96); /* 16 free below 104 */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(89), 0);  /* 15 free */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(104), 0); /* the top of its step */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(112), 0); /* 112 is in the 112 step */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(113), 0); /* 15 free below 128 */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(216), 224); /* 16 free below 232 */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(217), 0);
   EXPECT_EQ(agx_ilp_m5_device_load_cap(233), 0); /* the last step */
   EXPECT_EQ(agx_ilp_m5_device_load_cap(240), 0);
   EXPECT_EQ(agx_ilp_m5_device_load_cap(256), 0);
}

/* With more values held across vec4 loads, four in flight stop fitting and
 * the schedule takes two, then one: the count only falls, and every window
 * is used. */
TEST(M5CopySchedule, ComputeDeviceLoadWindowsFallBack)
{
   unsigned last = ~0u;
   bool seen[5] = {false};
   for (unsigned live = 0; live <= 50; ++live) {
      SCOPED_TRACE(live);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.b->shader->out->uses_ray_traversal = true;
      emit_wide_load_uses(&s, 8, 4, live);
      agx_ilp_schedule(s.b->shader);
      const unsigned in_flight = max_device_loads_in_flight(s.body);
      EXPECT_TRUE(in_flight == 4 || in_flight == 2 || in_flight == 1);
      EXPECT_LE(in_flight, last);
      if (in_flight <= 4)
         seen[in_flight] = true;
      last = in_flight;
      ralloc_free(s.mem);
   }
   EXPECT_TRUE(seen[4]);
   EXPECT_TRUE(seen[2]);
   EXPECT_TRUE(seen[1]);
}

/* The program's peak decides, whichever block sets it: a light load block
 * after a block holding many values keeps the previous schedule, which hoists
 * all of its loads ahead of their uses, while the same load block alone takes
 * the in-flight windows. */
TEST(M5CopySchedule, ComputeDeviceLoadsFollowTheProgramPeak)
{
   for (bool heavy : {false, true}) {
      SCOPED_TRACE(heavy);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.b->shader->out->uses_ray_traversal = true;
      agx_builder *b = s.b;
      if (heavy) {
         agx_index held[46];
         for (unsigned i = 0; i < 46; ++i)
            held[i] = agx_mov_imm(b, 32, 1000 + i);
         agx_index sum = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 46; ++i)
            sum = agx_iadd(b, sum, held[i], 0);
         agx_unit_test(b, sum);
      }
      agx_block *loads = agx_test_block(b->shader);
      agx_block_add_successor(s.body, loads);
      s.body = loads;
      emit_wide_load_uses(&s, 16, 1, 0);
      agx_ilp_schedule(b->shader);
      const unsigned in_flight = max_device_loads_in_flight(loads);
      if (heavy)
         EXPECT_EQ(in_flight, 16u);
      else
         EXPECT_LE(in_flight, 4u);
      ralloc_free(s.mem);
   }
}

/* Global device memory and threadgroup local memory are disjoint address
 * spaces: a local_store must not serialize independent device_loads behind it,
 * while a barrier still orders both spaces. Applies across AGX2 and AGX3. */
TEST(M5CopySchedule, DeviceLoadsHoistPastLocalStoresAcrossGenerations)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B,
         AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.key.dev.encoding = enc;
      agx_builder *b = s.b;
      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index off = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index lbase = agx_preload(b, agx_register(4, AGX_SIZE_16));

      for (unsigned i = 0; i < 6; ++i) {
         agx_index idx = agx_iadd(b, off, agx_immediate(i * 4), 0);
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, base, idx, AGX_FORMAT_I32, 0x1, 0, 0);
         agx_index loff = agx_iadd(b, lbase, agx_immediate(i * 4), 0);
         agx_local_store(b, v, loff, agx_zero(), AGX_FORMAT_I32, 0x1);
      }

      agx_ilp_schedule(b->shader);
      EXPECT_GE(max_device_loads_in_flight(s.body), 4u);
      ralloc_free(s.mem);
   }
}

/* Independent threadgroup local_loads batch ahead of their ALU consumers
 * within the shader's occupancy step on both AGX2 and AGX3. */
TEST(M5CopySchedule, ComputeLocalLoadsHoistWithinOccupancyStep)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B,
         AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.key.dev.encoding = enc;
      agx_builder *b = s.b;
      agx_index lbase = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index bv = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index acc = agx_mov_imm(b, 32, 0);

      for (unsigned i = 0; i < 8; ++i) {
         agx_index loff = agx_iadd(b, lbase, agx_immediate(i * 4), 0);
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_local_load_to(b, v, loff, agx_zero(), AGX_FORMAT_I32, 0x1);
         acc = agx_ffma(b, v, bv, acc);
      }
      agx_unit_test(b, acc);

      agx_ilp_schedule(b->shader);
      unsigned leading_local_loads = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_LOCAL_LOAD)
            ++leading_local_loads;
         else if (I->op == AGX_OPCODE_FFMA)
            break;
      }
      EXPECT_GE(leading_local_loads, 4u);
      ralloc_free(s.mem);
   }
}

/* Uniform stores in a preamble must preserve RAW/WAR ordering against uniform
 * reads even when the shader has no AGX3 native uniform ALU instructions. */
TEST(M5CopySchedule, PreambleUniformStoreDependenciesPreserved)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX2, AGX_ISA_ENCODING_AGX3B}) {
      SCOPED_TRACE(enc);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      s.key.dev.encoding = enc;
      s.b->shader->is_preamble = true;
      agx_builder *b = s.b;

      agx_index in_ptr = agx_uniform(0, AGX_SIZE_64);
      agx_index loaded = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_device_load_to(b, loaded, in_ptr, agx_zero(), AGX_FORMAT_I32, 0x3, 0, 0);
      agx_uniform_store(b, loaded, agx_immediate(16), 0x3);

      agx_index dep_ptr = agx_uniform(16, AGX_SIZE_64);
      agx_index loaded2 = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, loaded2, dep_ptr, agx_zero(), AGX_FORMAT_I32, 0x1, 0, 0);
      agx_uniform_store(b, loaded2, agx_immediate(24), 0x1);

      agx_ilp_schedule(b->shader);

      int store_pos = -1, dep_load_pos = -1, idx = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_UNIFORM_STORE && I->src[1].value == 16)
            store_pos = idx;
         if (I->op == AGX_OPCODE_DEVICE_LOAD &&
             I->src[0].type == AGX_INDEX_UNIFORM && I->src[0].value == 16)
            dep_load_pos = idx;
         ++idx;
      }
      ASSERT_GE(store_pos, 0);
      ASSERT_GE(dep_load_pos, 0);
      EXPECT_LT(store_pos, dep_load_pos);
      ralloc_free(s.mem);
   }
}

namespace {

enum frag_sample_kind {
   FRAG_SAMPLE_TEX,
   FRAG_SAMPLE_IMAGE_LOAD,
   FRAG_SAMPLE_TEX_LOAD,
};

enum frag_desc_kind {
   FRAG_DESC_IMM,
   FRAG_DESC_UNIFORM,
   FRAG_DESC_REG,
};

static unsigned
emit_frag_samples_and_count(enum agx_isa_encoding enc, enum agx_chip chip,
                            enum agx_dim dim, enum frag_sample_kind kind,
                            enum frag_desc_kind desc_kind,
                            enum agx_lod_mode lod_mode, bool reg_lod,
                            bool with_cube_array, unsigned prefix_live_32,
                            bool shadow = false)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   s.key.dev.encoding = enc;
   s.key.dev.chip = chip;

   agx_builder *b = s.b;
   if (prefix_live_32 > 0) {
      /* Heavy entry block setting program_peak, followed by a light sample
       * block so the program's occupancy/budget ceiling directly controls
       * whether the light block's 5 vec4 samples may hoist. */
      agx_index held[96];
      assert(prefix_live_32 <= 96);
      for (unsigned i = 0; i < prefix_live_32; ++i)
         held[i] = agx_mov_imm(b, 32, 1000 + i);
      agx_index psum = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < prefix_live_32; ++i)
         psum = agx_iadd(b, psum, held[i], 0);
      agx_unit_test(b, psum);

      agx_block *samp_blk = agx_test_block(b->shader);
      agx_block_add_successor(s.body, samp_blk);
      s.body = samp_blk;
   }

   b->cursor = agx_after_block(s.body);
   agx_index uv = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index reg_desc = agx_preload(b, agx_register(6, AGX_SIZE_64));
   agx_index reg_smp = agx_preload(b, agx_register(10, AGX_SIZE_64));
   agx_index reg_lod_val = agx_preload(
      b, agx_register(14, kind == FRAG_SAMPLE_TEX ? AGX_SIZE_16 : AGX_SIZE_32));
   agx_index acc = agx_mov_imm(b, 32, 0);

   if (with_cube_array) {
      /* Place a single cube-array sample in a predecessor block so the shader
       * carries the 112-half cube-array register budget while the sample block
       * holds 5 relocatable 2D samples. */
      agx_index c1 = agx_mov_imm(b, 32, 1);
      agx_index c2 = agx_mov_imm(b, 32, 2);
      agx_index c3 = agx_mov_imm(b, 32, 3);
      agx_index ccoords = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *cc = agx_collect_to(b, ccoords, 4);
      cc->src[0] = uv;
      cc->src[1] = c1;
      cc->src[2] = c2;
      cc->src[3] = c3;
      agx_index ctex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_sample_to(
         b, ctex, ccoords, agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_null(), AGX_DIM_CUBE_ARRAY,
         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE,
         false);
      agx_instr *csp = agx_split(b, 4, ctex);
      for (unsigned k = 0; k < 4; ++k)
         csp->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
      agx_unit_test(b, csp->dest[0]);

      agx_block *samp_blk = agx_test_block(b->shader);
      agx_block_add_successor(s.body, samp_blk);
      s.body = samp_blk;
      b->cursor = agx_after_block(s.body);
   }

   const unsigned coord_comps =
      (dim == AGX_DIM_CUBE_ARRAY) ? 4
      : (dim == AGX_DIM_2D_ARRAY || dim == AGX_DIM_3D || dim == AGX_DIM_CUBE ||
         dim == AGX_DIM_2D_MS || dim == AGX_DIM_2D_MS_ARRAY)
         ? 3
         : 2;
   for (unsigned i = 0; i < 5; ++i) {
      agx_index csrc[4];
      csrc[0] = uv;
      for (unsigned k = 1; k < coord_comps; ++k)
         csrc[k] = agx_mov_imm(b, 32, i + k);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, coord_comps);
      agx_instr *c = agx_collect_to(b, coords, coord_comps);
      for (unsigned k = 0; k < coord_comps; ++k)
         c->src[k] = csrc[k];

      agx_index lod = agx_immediate(0);
      if (lod_mode == AGX_LOD_MODE_LOD_GRAD) {
         agx_index gsrc[4];
         for (unsigned k = 0; k < 4; ++k)
            gsrc[k] = agx_mov_imm(b, 32, k + 1);
         lod = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_instr *gc = agx_collect_to(b, lod, 4);
         for (unsigned k = 0; k < 4; ++k)
            gc->src[k] = gsrc[k];
      } else if (reg_lod) {
         lod = reg_lod_val;
      }

      agx_index tex = (desc_kind == FRAG_DESC_UNIFORM)
                         ? agx_uniform(4, AGX_SIZE_64)
                         : (desc_kind == FRAG_DESC_REG) ? reg_desc
                                                        : agx_immediate(i);
      agx_index smp = (desc_kind == FRAG_DESC_UNIFORM)
                         ? agx_uniform(8, AGX_SIZE_64)
                         : (desc_kind == FRAG_DESC_REG) ? reg_smp
                                                        : agx_immediate(0);

      agx_index texel = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      if (kind == FRAG_SAMPLE_IMAGE_LOAD) {
         agx_instr *ld = agx_image_load_to(
            b, texel, coords, lod, agx_zero(), tex, agx_immediate(0),
            agx_null(), dim, lod_mode, 0, false, false, false);
         ld->mask = 0xf;
      } else if (kind == FRAG_SAMPLE_TEX_LOAD) {
         agx_texture_load_to(
            b, texel, coords, lod, agx_zero(), tex, agx_immediate(0),
            agx_null(), dim, lod_mode, 0xf, false, false);
      } else {
         agx_texture_sample_to(
            b, texel, coords, lod, agx_immediate(0), tex, smp,
            shadow ? agx_uniform(0, AGX_SIZE_32) : agx_null(), dim, lod_mode,
            shadow ? 1 : 0xf, false, shadow, false, AGX_GATHER_NONE, false);
      }

      agx_instr *sp = agx_split(b, 4, texel);
      for (unsigned k = 0; k < 4; ++k) {
         agx_index ch = agx_temp(b->shader, AGX_SIZE_32);
         sp->dest[k] = ch;
         acc = agx_fadd(b, acc, ch);
      }
   }
   agx_unit_test(b, acc);
   agx_validate(b->shader, "agx3b fragment schedule test");

   agx_ilp_schedule(b->shader);

   unsigned samples_before_fadd = 0;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_FADD)
         break;
      samples_before_fadd +=
         (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD || I->op == AGX_OPCODE_IMAGE_LOAD);
   }
   ralloc_free(s.mem);
   return samples_before_fadd;
}

} /* namespace */

/* AGX3B fragment shaders with >=4 multi-channel relocatable samples hoist all
 * samples ahead of their consumers when the growth fits within the 1024-thread
 * occupancy bucket (104 halves), even when it exceeds the fixed 16-half slack. */
TEST(M5CopySchedule, AGX3BFragmentSamplesUseOccupancySlack)
{
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                false, 0),
             5u);
   /* Uniform-descriptor 2D_ARRAY samples allocate disjoint staging banks on
    * AGX3B (relocatable_2d_array) and hoist inside the occupancy bucket. */
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D_ARRAY,
                FRAG_SAMPLE_TEX, FRAG_DESC_UNIFORM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
   /* Register-LOD and register-bias 2D and uniform-descriptor 2D_ARRAY samples
    * also allocate disjoint 8-half banks on AGX3B and hoist ahead of consumers. */
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_UNIFORM, AGX_LOD_MODE_LOD_MIN,
                true, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_UNIFORM, AGX_LOD_MODE_AUTO_LOD_BIAS,
                true, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D_ARRAY,
                FRAG_SAMPLE_TEX, FRAG_DESC_UNIFORM, AGX_LOD_MODE_LOD_MIN,
                true, false, 0),
             5u);
}

/* AGX3B fragment shaders recognize relocatable AGX_OPCODE_IMAGE_LOAD and
 * AGX_OPCODE_TEXTURE_LOAD (2D, immediate-LOD 2D_ARRAY, 2D_MS, and 2D_MS_ARRAY)
 * as native SMP samples and hoist them within the occupancy step. */
TEST(M5CopySchedule, AGX3BFragmentImageLoadsHoist)
{
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_IMAGE_LOAD, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, AGX_DIM_2D_ARRAY,
                FRAG_SAMPLE_IMAGE_LOAD, FRAG_DESC_REG, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D_MS,
                FRAG_SAMPLE_TEX_LOAD, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D_MS,
                FRAG_SAMPLE_IMAGE_LOAD, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D_MS_ARRAY,
                FRAG_SAMPLE_TEX_LOAD, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             5u);
}

/* Non-relocatable AGX3B fragment samples stay pinned to staging bank 0 in
 * agx3_pack_binary.c, so hoisting them would only inflate GPRs and emit
 * serializing wait barriers. Keep them in pressure order. */
TEST(M5CopySchedule, AGX3BFragmentNonRelocatableSamplesStayInOrder)
{
   /* Register-descriptor 2D_ARRAY samples (e.g. G16G without preamble or
    * bindless 2D_ARRAY) are non-relocatable on AGX3B. */
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, AGX_DIM_2D_ARRAY,
                FRAG_SAMPLE_TEX, FRAG_DESC_REG, AGX_LOD_MODE_AUTO_LOD, false,
                false, 0),
             1u);
   /* 3D, cube-array, gradient-LOD samples, and register-LOD texture loads
    * also keep staging bank 0 on AGX3B. */
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_3D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                false, 0),
             1u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_CUBE_ARRAY,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                false, 0),
             1u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_LOD_GRAD, false,
                false, 0),
             1u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX_LOAD, FRAG_DESC_IMM, AGX_LOD_MODE_LOD_MIN, true,
                false, 0),
             1u);
}

TEST(M5CopySchedule, AGX2FragmentHoistsWithinFullOccupancy)
{
   for (unsigned live : {0u, 64u}) {
      EXPECT_EQ(emit_frag_samples_and_count(
                   AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13X, AGX_DIM_2D_ARRAY,
                   FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                   false, false, live, true),
                live ? 1u : 5u);
   }
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13X, AGX_DIM_2D_ARRAY,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD,
                false, false, 0),
             1u);
}

/* AGX3B fragment occupancy cap stops at 184 halves (highest step in the
 * 192-half file): a program at ~160 halves may still hoist a light block
 * inside the 184-half step, while one past 176 halves falls back to fixed
 * 16-half slack and rejects the 5-sample hoist. */
TEST(M5CopySchedule, AGX3BFragmentRespects184HalfCeiling)
{
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                false, 80),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                false, 90),
             1u);
}

/* AGX3B shaders with a cube-array sample carry a 112-half register budget:
 * relocatable 2D samples in the same shader may hoist below 104 halves, but
 * are refused when the program already exceeds the 112-half ceiling. */
TEST(M5CopySchedule, AGX3BFragmentCubeBudgetRespected)
{
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                true, 0),
             5u);
   EXPECT_EQ(emit_frag_samples_and_count(
                AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, AGX_DIM_2D,
                FRAG_SAMPLE_TEX, FRAG_DESC_IMM, AGX_LOD_MODE_AUTO_LOD, false,
                true, 80),
             1u);
}

/* Helper-kernel protocol ops (doorbell, stack_map, stack_unmap) must carry
 * AGX_SCHEDULE_CLASS_BARRIER and never be reordered past get_sr_barrier inside
 * AGX2 loop bodies (libagx_helper deadlock regression). */
TEST(M5CopySchedule, AGX2HelperDoorbellOrderPreserved)
{
   EXPECT_EQ(agx_opcodes_info[AGX_OPCODE_DOORBELL].schedule_class,
             AGX_SCHEDULE_CLASS_BARRIER);
   EXPECT_EQ(agx_opcodes_info[AGX_OPCODE_STACK_MAP].schedule_class,
             AGX_SCHEDULE_CLASS_BARRIER);
   EXPECT_EQ(agx_opcodes_info[AGX_OPCODE_STACK_UNMAP].schedule_class,
             AGX_SCHEDULE_CLASS_BARRIER);

   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   s.key.dev.chip = AGX_CHIP_G13G;

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_doorbell(b, 0x20);
   agx_index op = agx_get_sr_barrier(b, 32, (enum agx_sr)0x90);
   agx_index arg = agx_get_sr_barrier(b, 32, (enum agx_sr)0x92);
   agx_index sum = agx_iadd(b, op, arg, 0);
   agx_if_icmp(b, sum, agx_zero(), 1, AGX_ICOND_UEQ, false, s.body);

   agx_pressure_schedule(b->shader);
   agx_ilp_schedule(b->shader);

   int doorbell_pos = -1, first_sr_pos = -1, pos = 0;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_DOORBELL)
         doorbell_pos = pos;
      else if (I->op == AGX_OPCODE_GET_SR_BARRIER && first_sr_pos < 0)
         first_sr_pos = pos;
      ++pos;
   }
   EXPECT_GE(doorbell_pos, 0);
   EXPECT_GT(first_sr_pos, doorbell_pos);
   ralloc_free(s.mem);
}

/* stack_adjust must live in SCHED_MEM_STACK so stack_load/stack_store stay
 * strictly ordered between frame allocation and deallocation. */
TEST(M5CopySchedule, StackAdjustSerializesStackAccesses)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   s.key.dev.chip = AGX_CHIP_G13G;

   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index val = agx_mov_imm(b, 32, 0x1234);
   agx_index off = agx_zero();
   agx_stack_adjust(b, 16);
   agx_stack_store(b, val, off, AGX_FORMAT_I32, 1);
   agx_index loaded = agx_stack_load(b, off, AGX_FORMAT_I32, 1);
   agx_stack_adjust(b, -16);
   agx_device_store(b, loaded, agx_uniform(0, AGX_SIZE_64), agx_zero(),
                    AGX_FORMAT_I32, 1, 0, false);

   agx_pressure_schedule(b->shader);
   agx_ilp_schedule(b->shader);

   int adj_alloc = -1, st_pos = -1, ld_pos = -1, adj_free = -1, pos = 0;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_STACK_ADJUST) {
         if (adj_alloc < 0)
            adj_alloc = pos;
         else
            adj_free = pos;
      } else if (I->op == AGX_OPCODE_STACK_STORE) {
         st_pos = pos;
      } else if (I->op == AGX_OPCODE_STACK_LOAD) {
         ld_pos = pos;
      }
      ++pos;
   }
   EXPECT_GE(adj_alloc, 0);
   EXPECT_GT(st_pos, adj_alloc);
   EXPECT_GT(ld_pos, st_pos);
   EXPECT_GT(adj_free, ld_pos);
   ralloc_free(s.mem);
}

/* Multi-channel loads unpacked by SPLIT remain tracked as in-flight loads
 * until a real consumer reads a split lane, and independent ALU chains
 * interleave rather than serializing one chain after another. */
TEST(M5CopySchedule, SplitLoadChainsInterleaveIndependentAlu)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index acc[4];
   for (unsigned c = 0; c < 4; ++c)
      acc[c] = agx_mov_imm(b, 32, 0);

   for (unsigned i = 0; i < 6; ++i) {
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_device_load_to(b, vec, address, agx_immediate(i * 16),
                         AGX_FORMAT_I32, 0xf, 0, false);
      agx_instr *split = agx_split(b, 4, vec);
      for (unsigned c = 0; c < 4; ++c)
         split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned c = 0; c < 4; ++c) {
         agx_index scaled = agx_fmul(b, split->dest[c], w);
         acc[c] = agx_ffma(b, scaled, w, acc[c]);
      }
   }
   agx_index total = agx_fadd(b, agx_fadd(b, acc[0], acc[1]),
                              agx_fadd(b, acc[2], acc[3]));
   agx_unit_test(b, total);

   agx_ilp_schedule(b->shader);
   const unsigned in_flight = max_device_loads_in_flight(s.body);
   EXPECT_GE(in_flight, 2u);
   EXPECT_LE(in_flight, 4u);

   /* Verify that the first two FMULs issue before the first FFMA (interleaving
    * independent chains instead of completing lane 0's FMUL->FFMA before lane 1). */
   unsigned fmuls_before_first_ffma = 0;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_FFMA)
         break;
      fmuls_before_first_ffma += I->op == AGX_OPCODE_FMUL;
   }
   EXPECT_GE(fmuls_before_first_ffma, 2u);
   ralloc_free(s.mem);
}

/* AGX3C (non-G18G) fragment device loads issue ahead of their uses and
 * interleave independent SFU/ALU chains, while emit_agx3d keeps pressure order. */
TEST(M5CopySchedule, FragmentDeviceLoadsIssueAheadOfUsesAndInterleaveAlu)
{
   for (bool emit_agx3d : {false, true}) {
      SCOPED_TRACE(emit_agx3d);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, true);
      if (emit_agx3d) {
         s.key.dev.chip = AGX_CHIP_G17G;
         s.key.dev.emit_agx3d = true;
      }
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);
      agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
      agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index acc[2] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0)};
      for (unsigned i = 0; i < 4; ++i) {
         agx_index v0 = agx_temp(b->shader, AGX_SIZE_32);
         agx_index v1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v0, address, agx_immediate(i * 8),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_device_load_to(b, v1, address, agx_immediate(i * 8 + 4),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_index s0 = agx_rsqrt(b, v0);
         acc[0] = agx_ffma(b, s0, w, acc[0]);
         agx_index s1 = agx_rsqrt(b, v1);
         acc[1] = agx_ffma(b, s1, w, acc[1]);
      }
      agx_unit_test(b, agx_fadd(b, acc[0], acc[1]));

      agx_ilp_schedule(b->shader);
      const unsigned in_flight = max_device_loads_in_flight(s.body);
      unsigned rsqrts_before_first_ffma = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_FFMA)
            break;
         rsqrts_before_first_ffma += I->op == AGX_OPCODE_RSQRT;
      }
      if (emit_agx3d) {
         EXPECT_EQ(in_flight, 2u);
         EXPECT_EQ(rsqrts_before_first_ffma, 1u);
      } else {
         EXPECT_GE(in_flight, 4u);
         EXPECT_LE(in_flight, 8u);
         EXPECT_GE(rsqrts_before_first_ffma, 2u);
      }
      ralloc_free(s.mem);
   }
}

/* AGX3C (non-G18G) vertex shaders batch in-flight device loads in loop bodies
 * (e.g. morph-target / skinning loops), while straight-line vertex blocks keep
 * their tight pressure-scheduled register order. */
TEST(M5CopySchedule, VertexLoopDeviceLoadsIssueAheadOfUses)
{
   for (bool loop : {false, true}) {
      SCOPED_TRACE(loop);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_VERTEX, loop);
      emit_load_uses(&s, 6);
      agx_ilp_schedule(s.b->shader);
      if (loop)
         EXPECT_GT(loads_before_first_add(s.body), 1u);
      else
         EXPECT_EQ(loads_before_first_add(s.body), 1u);
      ralloc_free(s.mem);
   }
}

/* AGX3C (non-G18G) straight-line fragment blocks with >= 4 texture samples keep
 * all samples hoisted ahead of consumers and interleave independent SFU/ALU
 * chains. */
TEST(M5CopySchedule, FragmentTextureSamplesHoistAndInterleaveAlu)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index coords = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index acc[2] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0)};

   for (unsigned i = 0; i < 4; ++i) {
      agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *smp = agx_texture_sample_to(
         b, tex, coords, agx_zero(), agx_zero(), agx_immediate(i),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false, AGX_GATHER_NONE, false);
      smp->mask = 0x3;
      agx_instr *split = agx_split(b, 4, tex);
      for (unsigned c = 0; c < 4; ++c)
         split->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index r0 = agx_rsqrt(b, split->dest[0]);
      acc[0] = agx_ffma(b, r0, w, acc[0]);
      agx_index r1 = agx_rsqrt(b, split->dest[1]);
      acc[1] = agx_ffma(b, r1, w, acc[1]);
   }
   agx_unit_test(b, agx_fadd(b, acc[0], acc[1]));

   agx_ilp_schedule(b->shader);
   unsigned samples_before_first_rsqrt = 0;
   unsigned rsqrts_before_first_ffma = 0;
   bool saw_rsqrt = false;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_RSQRT)
         saw_rsqrt = true;
      if (!saw_rsqrt)
         samples_before_first_rsqrt += I->op == AGX_OPCODE_TEXTURE_SAMPLE;
      if (I->op == AGX_OPCODE_FFMA)
         break;
      rsqrts_before_first_ffma += I->op == AGX_OPCODE_RSQRT;
   }
   EXPECT_EQ(samples_before_first_rsqrt, 4u);
   EXPECT_GE(rsqrts_before_first_ffma, 2u);
   ralloc_free(s.mem);
}

/* Fragment blocks containing discard (SAMPLE_MASK) keep their order rather
 * than hoisting device loads past control/coverage side effects. */
TEST(M5CopySchedule, FragmentDiscardSkipsDeviceLoadIlp)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index mask = agx_preload(b, agx_register(6, AGX_SIZE_16));
   agx_index sum = agx_mov_imm(b, 32, 0);
   agx_sample_mask(b, agx_immediate(0xff), mask);
   for (unsigned i = 0; i < 6; ++i) {
      agx_index value = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, value, address, agx_immediate(i * 4),
                         AGX_FORMAT_I32, 1, 0, false);
      sum = agx_iadd(b, sum, value, 0);
   }
   agx_unit_test(b, sum);

   agx_ilp_schedule(b->shader);
   EXPECT_EQ(loads_before_first_add(s.body), 1u);
   ralloc_free(s.mem);
}

/* Loop-carried PHIs (such as cooperative-matrix accumulators) are already live
 * at block entry and must not consume the forward pressure cap meant for
 * temporaries added inside the block. With >= 88 halves of loop PHIs, a wide
 * vec4 device_load should still hoist ahead of independent scalar ALU. */
TEST(M5CopySchedule, LoopPhisDoNotStarveWideDeviceLoadHoisting)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, true);
   agx_builder *b = s.b;

   /* Entry block: initialize 48 32-bit loop-carried PHIs = 96 halves
    * (> AGX_ILP_FS_SAMPLE_HALVES). */
   agx_index addr = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index inits[48];
   for (unsigned i = 0; i < 48; ++i)
      inits[i] = agx_mov_imm(b, 32, i);

   b->cursor = agx_after_block(s.body);
   agx_index phis[48];
   for (unsigned i = 0; i < 48; ++i) {
      agx_instr *phi = agx_phi_to(b, agx_temp(b->shader, AGX_SIZE_32), 2);
      phi->src[0] = inits[i];
      phi->src[1] = phi->dest[0];
      phis[i] = phi->dest[0];
   }

   agx_index l0 = agx_temp(b->shader, AGX_SIZE_16);
   agx_device_load_to(b, l0, addr, agx_immediate(0), AGX_FORMAT_I16, 1, 0, false);
   agx_index a = agx_iadd(b, l0, agx_immediate(1), 0);
   for (unsigned k = 0; k < 6; ++k)
      a = agx_iadd(b, a, agx_immediate(k + 2), 0);

   agx_index l1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l1, addr, agx_immediate(16), AGX_FORMAT_I32, 0xf, 0, false);
   agx_index l2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l2, addr, agx_immediate(32), AGX_FORMAT_I32, 0xf, 0, false);
   agx_index l3 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l3, addr, agx_immediate(48), AGX_FORMAT_I32, 0xf, 0, false);

   agx_instr *s1 = agx_split(b, 4, l1);
   agx_instr *s2 = agx_split(b, 4, l2);
   agx_instr *s3 = agx_split(b, 4, l3);
   for (unsigned c = 0; c < 4; ++c) {
      s1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      s2->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      s3->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   }
   agx_index sum = agx_iadd(b, s1->dest[0], s2->dest[0], 0);
   sum = agx_iadd(b, sum, s3->dest[0], 0);
   sum = agx_iadd(b, sum, phis[0], 0);
   agx_unit_test(b, a);
   agx_unit_test(b, sum);
   for (unsigned i = 1; i < 48; ++i)
      agx_unit_test(b, phis[i]);

   agx_ilp_schedule(b->shader);
   EXPECT_GE(loads_before_first_add(s.body), 4u);
   ralloc_free(s.mem);
}

/* COLLECT of hoisted local_load splits only regroups channels and must not
 * advance in-flight load consumption before the real consumer executes. */
TEST(M5CopySchedule, CollectDoesNotAdvanceInFlightLoadConsumption)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index base = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index dst_addr = agx_preload(b, agx_register(4, AGX_SIZE_64));

   for (unsigned g = 0; g < 3; ++g) {
      agx_index chans[4];
      for (unsigned j = 0; j < 4; ++j) {
         agx_index ld = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
         agx_local_load_to(b, ld, agx_immediate((g * 4 + j) * 4), base,
                           AGX_FORMAT_I16, 0x3);
         agx_instr *sp = agx_split(b, 2, ld);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_16);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_16);
         chans[j] = sp->dest[0];
      }
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
      agx_instr *col = agx_collect_to(b, vec, 4);
      for (unsigned j = 0; j < 4; ++j)
         col->src[j] = chans[j];
      agx_device_store(b, vec, dst_addr, agx_immediate(g * 8),
                       AGX_FORMAT_I16, 0xf, 0, false);
   }

   agx_ilp_schedule(b->shader);
   unsigned loads_before_first_consumer = 0;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_DEVICE_STORE)
         break;
      if (I->op == AGX_OPCODE_LOCAL_LOAD)
         loads_before_first_consumer++;
   }
   EXPECT_EQ(loads_before_first_consumer, 4u);
   ralloc_free(s.mem);
}

/* Net register growth (dest halves minus dying SSA sources) lets an
 * accumulator-updating op with net <= 0 fit under fwd_cap and beat a narrower
 * growing load once live >= fwd_cap. */
TEST(M5CopySchedule, NetGrowthPrefersRegisterReleasingOpOverGrowingLoad)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   agx_builder *b = s.b;
   agx_block *entry = s.body;
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block *after = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);
   agx_block_add_successor(merge, after);

   b->cursor = agx_after_block(entry);
   agx_index base = agx_preload(b, agx_register(2, AGX_SIZE_16));
   agx_index dst_addr = agx_preload(b, agx_register(4, AGX_SIZE_64));
   agx_index inits[46];
   for (unsigned i = 0; i < 46; ++i)
      inits[i] = agx_mov_imm(b, 32, i + 1);

   /* 46 non-loop merge PHIs live-out into after => live = 92 > fwd_cap (88)
    * right after PHIs at the top of merge. */
   b->cursor = agx_after_block(merge);
   agx_index phis[46];
   for (unsigned i = 0; i < 46; ++i) {
      agx_instr *phi = agx_phi_to(b, agx_temp(b->shader, AGX_SIZE_32), 2);
      phi->src[0] = inits[i];
      phi->src[1] = inits[i];
      phis[i] = phi->dest[0];
   }

   /* Two 32-bit loads feeding a 32-bit iadd (dest=+2, dying=-4 => net=-2 <= 0). */
   agx_index a = agx_temp(b->shader, AGX_SIZE_32);
   agx_local_load_to(b, a, agx_immediate(0), base, AGX_FORMAT_I32, 0x1);
   agx_index c = agx_temp(b->shader, AGX_SIZE_32);
   agx_local_load_to(b, c, agx_immediate(4), base, AGX_FORMAT_I32, 0x1);

   /* Narrower 16-bit loads (dest=+1, net=+1 > 0) that look smaller by dest-only
    * size than the 32-bit iadd (dest=+2). */
   agx_index narrow[4];
   for (unsigned i = 0; i < 4; ++i) {
      narrow[i] = agx_temp(b->shader, AGX_SIZE_16);
      agx_local_load_to(b, narrow[i], agx_immediate(16 + i * 2), base,
                        AGX_FORMAT_I16, 0x1);
   }

   agx_index sum = agx_iadd(b, a, c, 0);
   agx_device_store(b, sum, dst_addr, agx_immediate(0), AGX_FORMAT_I32, 0x1, 0,
                    false);
   for (unsigned i = 0; i < 4; ++i) {
      agx_device_store(b, narrow[i], dst_addr, agx_immediate(8 + i * 2),
                       AGX_FORMAT_I16, 0x1, 0, false);
   }

   b->cursor = agx_after_block(after);
   for (unsigned i = 0; i < 46; ++i)
      agx_unit_test(b, phis[i]);

   agx_ilp_schedule(b->shader);
   /* With net growth, once a and c have loaded, iadd (net=-2, fits=true) must
    * run ahead of at least one narrower growing 16-bit load (net=+1, !fits). */
   unsigned iadd_pos = 0, last_load_pos = 0, pos = 0;
   agx_foreach_instr_in_block(merge, I) {
      if (I->op == AGX_OPCODE_IADD)
         iadd_pos = pos;
      else if (I->op == AGX_OPCODE_LOCAL_LOAD)
         last_load_pos = pos;
      pos++;
   }
   EXPECT_LT(iadd_pos, last_load_pos);
   ralloc_free(s.mem);
}

/* COLLECT -> SPLIT and nested COLLECT -> COLLECT chains must still mark the
 * underlying hoisted loads consumed when the real consumer executes, so the
 * in-flight hoist window does not leak slots and stall later loads. */
TEST(M5CopySchedule, CollectSplitAndNestedCollectConsumeHoistedLoads)
{
   for (unsigned mode = 0; mode < 2; ++mode) {
      SCOPED_TRACE(mode == 0 ? "collect-to-split" : "nested-collect");
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);
      agx_index base = agx_preload(b, agx_register(2, AGX_SIZE_16));
      agx_index dst_addr = agx_preload(b, agx_register(4, AGX_SIZE_64));

      agx_index chans[4];
      for (unsigned j = 0; j < 4; ++j) {
         agx_index ld = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
         agx_local_load_to(b, ld, agx_immediate(j * 4), base, AGX_FORMAT_I16,
                           0x3);
         agx_instr *sp = agx_split(b, 2, ld);
         sp->dest[0] = agx_temp(b->shader, AGX_SIZE_16);
         sp->dest[1] = agx_temp(b->shader, AGX_SIZE_16);
         chans[j] = sp->dest[0];
      }
      if (mode == 0) {
         agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_instr *col = agx_collect_to(b, vec, 4);
         for (unsigned j = 0; j < 4; ++j)
            col->src[j] = chans[j];
         agx_instr *sp2 = agx_split(b, 4, vec);
         for (unsigned j = 0; j < 4; ++j) {
            sp2->dest[j] = agx_temp(b->shader, AGX_SIZE_16);
            agx_device_store(b, sp2->dest[j], dst_addr, agx_immediate(j * 2),
                             AGX_FORMAT_I16, 0x1, 0, false);
         }
      } else {
         agx_index lo = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
         agx_instr *c0 = agx_collect_to(b, lo, 2);
         c0->src[0] = chans[0];
         c0->src[1] = chans[1];
         agx_index hi = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
         agx_instr *c1 = agx_collect_to(b, hi, 2);
         c1->src[0] = chans[2];
         c1->src[1] = chans[3];
         agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_instr *c2 = agx_collect_to(b, vec, 2);
         c2->src[0] = lo;
         c2->src[1] = hi;
         agx_device_store(b, vec, dst_addr, agx_immediate(0), AGX_FORMAT_I16,
                          0xf, 0, false);
      }

      agx_index b1_loads[4];
      for (unsigned j = 0; j < 4; ++j) {
         b1_loads[j] = agx_temp(b->shader, AGX_SIZE_32);
         agx_local_load_to(b, b1_loads[j], agx_immediate(32 + j * 4), base,
                           AGX_FORMAT_I32, 0x1);
         agx_index v = agx_iadd(b, b1_loads[j], agx_immediate(1), 0);
         agx_device_store(b, v, dst_addr, agx_immediate(32 + j * 4),
                          AGX_FORMAT_I32, 0x1, 0, false);
      }

      agx_ilp_schedule(b->shader);
      unsigned total_loads_before_b1_iadd = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_IADD)
            break;
         if (I->op == AGX_OPCODE_LOCAL_LOAD)
            total_loads_before_b1_iadd++;
      }
      EXPECT_EQ(total_loads_before_b1_iadd, 8u);
      ralloc_free(s.mem);
   }
}

/* Non-loop merge PHIs must NOT inflate eff_fwd_cap, preserving the original
 * forward pressure brake on straight-line if/else merge blocks. */
TEST(M5CopySchedule, NonLoopMergePhisKeepOriginalFwdCap)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, false);
   agx_builder *b = s.b;
   agx_block *entry = s.body;
   agx_block *then_blk = agx_test_block(b->shader);
   agx_block *else_blk = agx_test_block(b->shader);
   agx_block *merge = agx_test_block(b->shader);
   agx_block *after = agx_test_block(b->shader);
   agx_block_add_successor(entry, then_blk);
   agx_block_add_successor(entry, else_blk);
   agx_block_add_successor(then_blk, merge);
   agx_block_add_successor(else_blk, merge);
   agx_block_add_successor(merge, after);
   ASSERT_FALSE(merge->loop_header);

   b->cursor = agx_after_block(entry);
   agx_index addr = agx_preload(b, agx_register(2, AGX_SIZE_64));
   agx_index inits[48];
   for (unsigned i = 0; i < 48; ++i)
      inits[i] = agx_mov_imm(b, 32, i);

   b->cursor = agx_after_block(merge);
   agx_index phis[48];
   for (unsigned i = 0; i < 48; ++i) {
      agx_instr *phi = agx_phi_to(b, agx_temp(b->shader, AGX_SIZE_32), 2);
      phi->src[0] = inits[i];
      phi->src[1] = inits[i];
      phis[i] = phi->dest[0];
   }

   agx_index l0 = agx_temp(b->shader, AGX_SIZE_16);
   agx_device_load_to(b, l0, addr, agx_immediate(0), AGX_FORMAT_I16, 1, 0,
                      false);
   agx_index a = agx_iadd(b, l0, agx_immediate(1), 0);
   for (unsigned k = 0; k < 6; ++k)
      a = agx_iadd(b, a, agx_immediate(k + 2), 0);

   agx_index l1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l1, addr, agx_immediate(16), AGX_FORMAT_I32, 0xf, 0,
                      false);
   agx_index l2 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l2, addr, agx_immediate(32), AGX_FORMAT_I32, 0xf, 0,
                      false);
   agx_index l3 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_device_load_to(b, l3, addr, agx_immediate(48), AGX_FORMAT_I32, 0xf, 0,
                      false);

   agx_instr *s1 = agx_split(b, 4, l1);
   agx_instr *s2 = agx_split(b, 4, l2);
   agx_instr *s3 = agx_split(b, 4, l3);
   for (unsigned c = 0; c < 4; ++c) {
      s1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      s2->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      s3->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
   }
   agx_index sum = agx_iadd(b, s1->dest[0], s2->dest[0], 0);
   sum = agx_iadd(b, sum, s3->dest[0], 0);
   sum = agx_iadd(b, sum, phis[0], 0);
   agx_unit_test(b, a);
   agx_unit_test(b, sum);

   b->cursor = agx_after_block(after);
   for (unsigned i = 1; i < 48; ++i)
      agx_unit_test(b, phis[i]);

   agx_ilp_schedule(b->shader);
   EXPECT_EQ(loads_before_first_add(merge), 1u);
   ralloc_free(s.mem);
}

static agx_index
make_2d_coords(agx_builder *b, unsigned reg_x, unsigned reg_y)
{
   agx_index x = agx_preload(b, agx_register(reg_x, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(reg_y, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *collect = agx_collect_to(b, coords, 2);
   collect->src[0] = x;
   collect->src[1] = y;
   return coords;
}

static unsigned
block_peak_halves(agx_context *ctx, agx_block *block)
{
   agx_compute_liveness(ctx);
   std::vector<uint8_t> size16(MAX2(ctx->alloc, 1u), 0);
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d)
         size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
   }
   std::vector<bool> live(MAX2(ctx->alloc, 1u), false);
   unsigned pressure = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      live[v] = true;
      pressure += size16[v];
   }
   unsigned peak = pressure;
   agx_foreach_instr_in_block_rev(block, I) {
      unsigned dead_dest = 0;
      agx_foreach_ssa_dest(I, d) {
         unsigned v = I->dest[d].value;
         if (live[v]) {
            live[v] = false;
            pressure -= size16[v];
         } else {
            dead_dest += size16[v];
         }
      }
      if (dead_dest)
         peak = MAX2(peak, pressure + dead_dest);
      agx_foreach_ssa_src(I, s) {
         unsigned v = I->src[s].value;
         if (!live[v]) {
            live[v] = true;
            pressure += size16[v];
         }
      }
      peak = MAX2(peak, pressure);
   }
   return peak;
}

/* AGX3B straight-line fragment blocks with >= 2 relocatable samples and >= 3
 * SFU ops hoist texture samples ahead of independent pre-sample ALU and
 * interleave independent SFU chains across channels inside the occupancy step;
 * AGX2 (G13G) stays unchanged. */
TEST(M5CopySchedule, Agx3bFragmentTwoSamplesSfuHoistAndInterleave)
{
   for (unsigned enc_idx = 0; enc_idx < 2; ++enc_idx) {
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding =
         enc_idx == 0 ? AGX_ISA_ENCODING_AGX3B : AGX_ISA_ENCODING_AGX2;
      s.key.dev.chip = enc_idx == 0 ? AGX_CHIP_G16G : AGX_CHIP_G13G;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);
      agx_index vig_in = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = make_2d_coords(b, 2, 4);

      /* Independent vignette ALU placed before texture samples in IR order. */
      agx_index vig = agx_fmul(b, vig_in, vig_in);
      vig = agx_fadd(b, vig, vig_in);
      vig = agx_fmul(b, vig, vig_in);

      agx_index tex0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *smp0 = agx_texture_sample_to(
         b, tex0, coords, agx_zero(), agx_zero(), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false, AGX_GATHER_NONE, false);
      smp0->mask = 0x7;
      agx_instr *sp0 = agx_split(b, 4, tex0);
      for (unsigned c = 0; c < 4; ++c)
         sp0->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index tex1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *smp1 = agx_texture_sample_to(
         b, tex1, coords, agx_zero(), agx_zero(), agx_immediate(1),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false, AGX_GATHER_NONE, false);
      smp1->mask = 0x7;
      agx_instr *sp1 = agx_split(b, 4, tex1);
      for (unsigned c = 0; c < 4; ++c)
         sp1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

      /* Serialized per-channel tone-map / gamma SFU chains in IR order. */
      agx_index out[3];
      for (unsigned c = 0; c < 3; ++c) {
         agx_index v = agx_fadd(b, sp0->dest[c], sp1->dest[c]);
         v = agx_fmul(b, v, vig);
         agx_index inv = agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
         agx_index tm = agx_fmul(b, v, inv);
         agx_index l = agx_log2(b, tm);
         out[c] = agx_exp2(b, agx_fmul(b, l, vig_in));
      }
      /* Trailing blend-epilog WAIT_PIX after all samples must not suppress
       * AGX3B SFU hoisting or interleaving. */
      agx_wait_pix(b, 0xC);
      agx_unit_test(b, agx_fadd(b, agx_fadd(b, out[0], out[1]), out[2]));

      agx_validate(b->shader, "before");
      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after");

      unsigned samples_before_first_fmul = 0;
      unsigned rcps_before_first_log2 = 0;
      bool saw_fmul = false;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_FMUL)
            saw_fmul = true;
         if (!saw_fmul)
            samples_before_first_fmul += I->op == AGX_OPCODE_TEXTURE_SAMPLE;
         if (I->op == AGX_OPCODE_LOG2)
            break;
         rcps_before_first_log2 += I->op == AGX_OPCODE_RCP;
      }
      if (enc_idx == 0) {
         EXPECT_EQ(samples_before_first_fmul, 2u);
         EXPECT_EQ(rcps_before_first_log2, 3u);
      } else {
         EXPECT_EQ(samples_before_first_fmul, 0u);
         EXPECT_EQ(rcps_before_first_log2, 1u);
      }
      ralloc_free(s.mem);
   }
}

/* Fragment interlock (class-12 WAIT_PIX) must prevent AGX3B SFU sample
 * hoisting from moving texture samples ahead of the critical section. */
TEST(M5CopySchedule, Agx3bFragmentWaitPixBlocksSampleHoist)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G16G;
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);
   agx_index vig_in = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index coords = make_2d_coords(b, 2, 4);

   agx_index vig = agx_fmul(b, vig_in, vig_in);
   vig = agx_fadd(b, vig, vig_in);
   agx_wait_pix(b, 0xC);

   agx_index tex0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *smp0 = agx_texture_sample_to(
      b, tex0, coords, agx_zero(), agx_zero(), agx_immediate(0),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_NONE, false);
   smp0->mask = 0x7;
   agx_instr *sp0 = agx_split(b, 4, tex0);
   for (unsigned c = 0; c < 4; ++c)
      sp0->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index tex1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *smp1 = agx_texture_sample_to(
      b, tex1, coords, agx_zero(), agx_zero(), agx_immediate(1),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_NONE, false);
   smp1->mask = 0x7;
   agx_instr *sp1 = agx_split(b, 4, tex1);
   for (unsigned c = 0; c < 4; ++c)
      sp1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index out[3];
   for (unsigned c = 0; c < 3; ++c) {
      agx_index v = agx_fmul(b, agx_fadd(b, sp0->dest[c], sp1->dest[c]), vig);
      agx_index inv = agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
      out[c] = agx_exp2(b, agx_log2(b, agx_fmul(b, v, inv)));
   }
   agx_unit_test(b, agx_fadd(b, agx_fadd(b, out[0], out[1]), out[2]));

   agx_validate(b->shader, "before");
   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "after");

   unsigned samples_before_wait_pix = 0;
   bool saw_wait_pix = false;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX) {
         saw_wait_pix = true;
         break;
      }
      samples_before_wait_pix += I->op == AGX_OPCODE_TEXTURE_SAMPLE;
   }
   EXPECT_TRUE(saw_wait_pix);
   EXPECT_EQ(samples_before_wait_pix, 0u);
   ralloc_free(s.mem);
}

/* At the 112-half occupancy boundary (45 extra live f32 values), neither the
 * 2-sample nor the 4-sample AGX3B fragment path may cross into the 120-half
 * occupancy step. */
TEST(M5CopySchedule, Agx3bFragmentOccupancyBoundaryNoStepCross)
{
   for (unsigned nr_samples : {2u, 4u}) {
      SCOPED_TRACE(nr_samples);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);

      agx_index vig_in = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = make_2d_coords(b, 2, 4);

      /* 45 extra live f32 values (90 halves) live across the sample + SFU region
       * place the unscheduled shader inside the 112-half occupancy step with
       * less than AGX_ILP_M5_OCCUPANCY_MARGIN headroom. */
      agx_index live[45];
      for (unsigned i = 0; i < 45; ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      agx_index vig = agx_fmul(b, vig_in, vig_in);
      vig = agx_fadd(b, vig, vig_in);

      agx_index acc[3] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0),
                          agx_mov_imm(b, 32, 0)};
      for (unsigned k = 0; k < nr_samples; ++k) {
         agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_instr *smp = agx_texture_sample_to(
            b, tex, coords, agx_zero(), agx_zero(), agx_immediate(k),
            agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
            false, false, false, AGX_GATHER_NONE, false);
         smp->mask = 0x7;
         agx_instr *sp = agx_split(b, 4, tex);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
         for (unsigned c = 0; c < 3; ++c)
            acc[c] = agx_fadd(b, acc[c], sp->dest[c]);
      }

      agx_index out = agx_mov_imm(b, 32, 0);
      for (unsigned c = 0; c < 3; ++c) {
         agx_index v = agx_fmul(b, acc[c], vig);
         agx_index inv =
            agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
         agx_index tm = agx_exp2(b, agx_log2(b, agx_fmul(b, v, inv)));
         out = agx_fadd(b, out, tm);
      }
      for (unsigned i = 0; i < 45; ++i)
         out = agx_fadd(b, out, live[i]);
      agx_unit_test(b, out);

      agx_validate(b->shader, "before");
      const unsigned peak_before = block_peak_halves(b->shader, s.body);
      const unsigned step_before =
         agx_occupancy_for_register_count(peak_before).max_registers;
      EXPECT_GT(peak_before, 104u);
      EXPECT_LE(peak_before, 112u);
      EXPECT_EQ(step_before, 112u);

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after");

      const unsigned peak_after = block_peak_halves(b->shader, s.body);
      const unsigned step_after =
         agx_occupancy_for_register_count(peak_after).max_registers;
      EXPECT_LE(peak_after, 112u);
      EXPECT_EQ(step_after, step_before);
      ralloc_free(s.mem);
   }
}

/* AGX3B SFU latency models RSQRT in non-preamble compute loops, hoisting
 * RSQRT ahead of independent FADDs to hide SFU latency. */
TEST(M5CopySchedule, Agx3bComputeLoopSfuOrderUnchanged)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_COMPUTE, true);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G16G;
   agx_builder *b = s.b;

   b->cursor = agx_after_block(agx_start_block(b->shader));
   agx_index a = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index c = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index d = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index e = agx_preload(b, agx_register(8, AGX_SIZE_32));

   b->cursor = agx_after_block(s.body);
   agx_index f0 = agx_fadd(b, a, c);
   agx_index r0 = agx_rsqrt(b, d);
   agx_index f1 = agx_fadd(b, a, e);
   agx_unit_test(b, f0);
   agx_unit_test(b, r0);
   agx_unit_test(b, f1);

   agx_validate(b->shader, "before");
   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "after");

   std::vector<enum agx_opcode> ops;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_RSQRT)
         ops.push_back(I->op);
   }
   ASSERT_EQ(ops.size(), 3u);
   EXPECT_EQ(ops[0], AGX_OPCODE_RSQRT);
   EXPECT_EQ(ops[1], AGX_OPCODE_FADD);
   EXPECT_EQ(ops[2], AGX_OPCODE_FADD);
   ralloc_free(s.mem);
}

/* Mixed block: two relocatable 2D samples before class-12 WAIT_PIX followed by
 * a non-relocatable 3D sample feeding st_tile after WAIT_PIX. The 3D sample
 * must never be hoisted ahead of WAIT_PIX. */
TEST(M5CopySchedule, Agx3bFragmentWaitPixBlocksMixed3dSampleHoist)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G16G;
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);

   agx_index vig_in = agx_preload(b, agx_register(8, AGX_SIZE_32));
   agx_index x2 = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index y2 = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index x3 = agx_preload(b, agx_register(10, AGX_SIZE_32));
   agx_index y3 = agx_preload(b, agx_register(12, AGX_SIZE_32));
   agx_index z3 = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index coords2d = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *c2 = agx_collect_to(b, coords2d, 2);
   c2->src[0] = x2;
   c2->src[1] = y2;
   agx_index coords3d = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *c3 = agx_collect_to(b, coords3d, 3);
   c3->src[0] = x3;
   c3->src[1] = y3;
   c3->src[2] = z3;

   agx_index vig = agx_fmul(b, vig_in, vig_in);
   vig = agx_fadd(b, vig, vig_in);

   agx_index sum[4];
   agx_index tex0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *smp0 = agx_texture_sample_to(
      b, tex0, coords2d, agx_zero(), agx_zero(), agx_immediate(0),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_NONE, false);
   smp0->mask = 0xf;
   agx_instr *sp0 = agx_split(b, 4, tex0);
   for (unsigned c = 0; c < 4; ++c)
      sp0->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index tex1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *smp1 = agx_texture_sample_to(
      b, tex1, coords2d, agx_zero(), agx_zero(), agx_immediate(1),
      agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_NONE, false);
   smp1->mask = 0xf;
   agx_instr *sp1 = agx_split(b, 4, tex1);
   for (unsigned c = 0; c < 4; ++c)
      sp1->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   for (unsigned c = 0; c < 4; ++c) {
      agx_index v = agx_fmul(b, agx_fadd(b, sp0->dest[c], sp1->dest[c]), vig);
      agx_index inv = agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
      sum[c] = agx_exp2(b, agx_log2(b, agx_fmul(b, v, inv)));
   }

   agx_wait_pix(b, 0xC);

   agx_index tex3d = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *smp3d = agx_texture_sample_to(
      b, tex3d, coords3d, agx_zero(), agx_zero(), agx_immediate(2),
      agx_immediate(0), agx_null(), AGX_DIM_3D, AGX_LOD_MODE_AUTO_LOD, 0,
      false, false, false, AGX_GATHER_NONE, false);
   smp3d->mask = 0xf;
   agx_instr *sp3d = agx_split(b, 4, tex3d);
   for (unsigned c = 0; c < 4; ++c)
      sp3d->dest[c] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index out_ch[4];
   for (unsigned c = 0; c < 4; ++c)
      out_ch[c] = agx_fadd(b, sum[c], sp3d->dest[c]);
   agx_index out_vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_instr *col = agx_collect_to(b, out_vec, 4);
   for (unsigned c = 0; c < 4; ++c)
      col->src[c] = out_ch[c];
   agx_st_tile(b, out_vec, agx_immediate(0xff), agx_null(),
               AGX_FORMAT_I32, 0xf, 0, false, 0);

   agx_validate(b->shader, "before");
   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "after");

   bool saw_wait_pix = false;
   unsigned before_wait = 0, after_wait = 0;
   bool saw_3d_after_wait = false;
   agx_foreach_instr_in_block(s.body, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX) {
         saw_wait_pix = true;
      } else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
         if (!saw_wait_pix) {
            before_wait++;
            EXPECT_NE(I->dim, AGX_DIM_3D);
         } else {
            after_wait++;
            if (I->dim == AGX_DIM_3D)
               saw_3d_after_wait = true;
         }
      }
   }
   EXPECT_TRUE(saw_wait_pix);
   EXPECT_EQ(before_wait, 2u);
   EXPECT_EQ(after_wait, 1u);
   EXPECT_TRUE(saw_3d_after_wait);
   ralloc_free(s.mem);
}

/* Pre-RA peak above 256 halves must bail cleanly before querying the occupancy
 * table (no UNREACHABLE abort) and leave the block schedule unchanged. */
TEST(M5CopySchedule, Agx3bFragmentHighPressureOver256NoAbort)
{
   for (unsigned nr_samples : {2u, 4u}) {
      SCOPED_TRACE(nr_samples);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);

      agx_index vig_in = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = make_2d_coords(b, 2, 4);

      /* 135 extra live f32 values (270 halves) exceed 256 pre-RA halves. */
      agx_index live[135];
      for (unsigned i = 0; i < 135; ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      agx_index vig = agx_fmul(b, vig_in, vig_in);
      vig = agx_fadd(b, vig, vig_in);

      agx_index acc[3] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0),
                          agx_mov_imm(b, 32, 0)};
      for (unsigned k = 0; k < nr_samples; ++k) {
         agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_instr *smp = agx_texture_sample_to(
            b, tex, coords, agx_zero(), agx_zero(), agx_immediate(k),
            agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
            false, false, false, AGX_GATHER_NONE, false);
         smp->mask = 0x7;
         agx_instr *sp = agx_split(b, 4, tex);
         for (unsigned c = 0; c < 4; ++c)
            sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
         for (unsigned c = 0; c < 3; ++c)
            acc[c] = agx_fadd(b, acc[c], sp->dest[c]);
      }

      agx_index out = agx_mov_imm(b, 32, 0);
      for (unsigned c = 0; c < 3; ++c) {
         agx_index v = agx_fmul(b, acc[c], vig);
         agx_index inv =
            agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
         agx_index tm = agx_exp2(b, agx_log2(b, agx_fmul(b, v, inv)));
         out = agx_fadd(b, out, tm);
      }
      for (unsigned i = 0; i < 135; ++i)
         out = agx_fadd(b, out, live[i]);
      agx_unit_test(b, out);

      agx_validate(b->shader, "before");
      const unsigned peak_before = block_peak_halves(b->shader, s.body);
      ASSERT_GT(peak_before, 256u);

      std::vector<const agx_instr *> order_before;
      agx_foreach_instr_in_block(s.body, I)
         order_before.push_back(I);

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after");

      std::vector<const agx_instr *> order_after;
      agx_foreach_instr_in_block(s.body, I)
         order_after.push_back(I);
      EXPECT_EQ(order_after, order_before);
      ralloc_free(s.mem);
   }
}

namespace {

static bool
is_sfu_opcode(enum agx_opcode op)
{
   return op == AGX_OPCODE_RSQRT || op == AGX_OPCODE_RCP ||
          op == AGX_OPCODE_LOG2 || op == AGX_OPCODE_EXP2 ||
          op == AGX_OPCODE_SIN_PT_2;
}

/* Count SFU instructions in `block` whose first consumer in the block is
 * separated by at least one intervening instruction (gap > 0). */
static unsigned
count_hidden_sfus(agx_block *block)
{
   std::vector<agx_instr *> instrs;
   agx_foreach_instr_in_block(block, I)
      instrs.push_back(I);

   unsigned hidden = 0;
   for (unsigned i = 0; i < instrs.size(); ++i) {
      if (!is_sfu_opcode(instrs[i]->op) ||
          instrs[i]->dest[0].type != AGX_INDEX_NORMAL)
         continue;
      const unsigned def = instrs[i]->dest[0].value;
      for (unsigned j = i + 1; j < instrs.size(); ++j) {
         bool uses = false;
         agx_foreach_ssa_src(instrs[j], s)
            uses |= instrs[j]->src[s].value == def;
         if (uses) {
            if (j > i + 1)
               hidden++;
            break;
         }
      }
   }
   return hidden;
}

} /* namespace */

/* AGX3B tile-read SFU fragment blocks keep the WAIT_PIX(0x8) + LD_TILE prefix
 * pinned in pressure order while interleaving post-load SFU chains within the
 * register granule and keeping trailing epilog WAIT_PIX(0x4) ahead of ST_TILE.
 * Other generations, sample_groups loads, discard, and interlock blocks stay
 * untouched. */
TEST(M5CopySchedule, AGX3BFragmentTileReadSfuPinsLoadsAndHidesSfu)
{
   struct cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool sample_groups;
      bool with_discard;
      unsigned lead_wait_mask;
      bool any_interlock;
      bool expect_hidden;
   };
   const cfg cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, false, 0x8, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, false, 0x0, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, true, false, 0x8, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true, 0x8, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, false, 0xC, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, false, 0x8, true, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, false, 0x8, false, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, false, 0x8, false, false},
   };

   for (const cfg &c : cases) {
      SCOPED_TRACE(c.enc * 100 + c.sample_groups * 16 + c.with_discard * 8 +
                   c.lead_wait_mask + c.any_interlock);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, true);
      s.key.dev.encoding = c.enc;
      s.key.dev.chip = c.chip;
      agx_builder *b = s.b;
      b->shader->any_interlock = c.any_interlock;
      b->cursor = agx_after_block(s.body);

      agx_instr *lead_wait = NULL;
      if (c.lead_wait_mask)
         lead_wait = agx_wait_pix(b, c.lead_wait_mask);

      agx_index mask = agx_immediate(0xff);
      agx_index t0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *ld0 = agx_ld_tile_to(b, t0, mask, agx_null(), AGX_FORMAT_I32,
                                      0xf, 0, false, 0);
      ld0->sample_groups = c.sample_groups;
      agx_instr *sp0 = agx_split(b, 4, t0);
      for (unsigned k = 0; k < 4; ++k)
         sp0->dest[k] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index t1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *ld1 = agx_ld_tile_to(b, t1, mask, agx_null(), AGX_FORMAT_I32,
                                      0xf, 0, false, 1);
      ld1->sample_groups = c.sample_groups;
      agx_instr *sp1 = agx_split(b, 4, t1);
      for (unsigned k = 0; k < 4; ++k)
         sp1->dest[k] = agx_temp(b->shader, AGX_SIZE_32);

      if (c.with_discard)
         agx_sample_mask_agx3(b, mask, agx_immediate(1), 0);

      agx_index acc = sp1->dest[0];
      for (unsigned k = 0; k < 3; ++k) {
         agx_index lg = agx_log2(b, sp0->dest[k]);
         agx_index sc = agx_fmul(b, lg, sp1->dest[k + 1]);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }
      agx_instr *trail_wait = agx_wait_pix(b, 0x4);
      agx_instr *st = agx_st_tile(b, acc, mask, agx_null(), AGX_FORMAT_I32,
                                  0x1, 0, false, 2);
      agx_validate(b->shader, "agx3b tile-read sfu pre-schedule");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b tile-read sfu post-schedule");

      unsigned pos = 0, lead_wait_pos = ~0u, ld0_pos = ~0u, ld1_pos = ~0u;
      unsigned first_sfu_pos = ~0u, trail_wait_pos = ~0u, st_pos = ~0u;
      agx_foreach_instr_in_block(s.body, I) {
         if (I == lead_wait)
            lead_wait_pos = pos;
         else if (I == ld0)
            ld0_pos = pos;
         else if (I == ld1)
            ld1_pos = pos;
         else if (I == trail_wait)
            trail_wait_pos = pos;
         else if (I == st)
            st_pos = pos;
         else if (first_sfu_pos == ~0u && is_sfu_opcode(I->op))
            first_sfu_pos = pos;
         pos++;
      }
      if (lead_wait) {
         EXPECT_EQ(lead_wait_pos, 0u);
         EXPECT_EQ(ld0_pos, 1u);
         EXPECT_EQ(ld1_pos, 3u);
      } else {
         EXPECT_EQ(ld0_pos, 0u);
         EXPECT_EQ(ld1_pos, 2u);
      }
      EXPECT_GT(first_sfu_pos, ld1_pos);
      EXPECT_LT(trail_wait_pos, st_pos);

      const unsigned hidden = count_hidden_sfus(s.body);
      if (c.expect_hidden)
         EXPECT_GE(hidden, 3u);
      else
         EXPECT_EQ(hidden, 0u);
      ralloc_free(s.mem);
   }
}

/* Straight-line AGX3B fragment blocks with 1 texture sample and >= 3 SFUs
 * pin the texture read and interleave the post-sample SFU chains while
 * respecting WAIT_PIX interlocks and leaving AGX2/AGX3C unchanged. (Blocks
 * with >= 2 samples stay on the multi-sample hoist path.) */
TEST(M5CopySchedule, AGX3BFragmentSingleSampleSfuPinsSampleAndHidesSfu)
{
   struct cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool wait_before_sample;
      bool any_interlock;
      bool expect_hidden;
   };
   const cfg cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, true, false, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, false, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, false, false},
   };

   for (const cfg &c : cases) {
      SCOPED_TRACE(c.enc * 10 + c.wait_before_sample * 2 + c.any_interlock);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = c.enc;
      s.key.dev.chip = c.chip;
      agx_builder *b = s.b;
      b->shader->any_interlock = c.any_interlock;
      b->cursor = agx_after_block(s.body);

      agx_index gain = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index c2d = make_2d_coords(b, 2, 4);

      agx_instr *interlock_wait = NULL;
      if (c.wait_before_sample)
         interlock_wait = agx_wait_pix(b, 0xC);

      agx_index tex0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *smp0 = agx_texture_sample_to(
         b, tex0, c2d, agx_immediate(0), agx_immediate(0), agx_immediate(0),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0xf,
         false, false, false, AGX_GATHER_NONE, false);
      agx_instr *sp0 = agx_split(b, 4, tex0);
      for (unsigned k = 0; k < 4; ++k)
         sp0->dest[k] = agx_temp(b->shader, AGX_SIZE_32);

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned k = 0; k < 3; ++k) {
         agx_index inv = agx_rcp(b, sp0->dest[k]);
         agx_index lg = agx_log2(b, inv);
         agx_index sc = agx_fmul(b, lg, gain);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }
      agx_instr *trail_wait = NULL;
      if (!interlock_wait)
         trail_wait = agx_wait_pix(b, 0xC);
      agx_instr *st = agx_st_tile(b, acc, agx_immediate(0xff), agx_null(),
                                  AGX_FORMAT_I32, 0x1, 0, false, 0);
      agx_validate(b->shader, "agx3b single-sample sfu pre-schedule");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b single-sample sfu post-schedule");

      unsigned pos = 0, smp0_pos = ~0u, first_sfu_pos = ~0u;
      unsigned interlock_pos = ~0u, trail_wait_pos = ~0u, st_pos = ~0u;
      agx_foreach_instr_in_block(s.body, I) {
         if (I == smp0)
            smp0_pos = pos;
         else if (I == interlock_wait)
            interlock_pos = pos;
         else if (I == trail_wait)
            trail_wait_pos = pos;
         else if (I == st)
            st_pos = pos;
         else if (first_sfu_pos == ~0u && is_sfu_opcode(I->op))
            first_sfu_pos = pos;
         pos++;
      }
      EXPECT_GT(first_sfu_pos, smp0_pos);
      if (c.wait_before_sample) {
         EXPECT_LT(interlock_pos, smp0_pos);
      }
      if (trail_wait) {
         EXPECT_LT(trail_wait_pos, st_pos);
      }

      const unsigned hidden = count_hidden_sfus(s.body);
      if (c.expect_hidden)
         EXPECT_GE(hidden, 6u);
      else
         EXPECT_EQ(hidden, 0u);
      ralloc_free(s.mem);
   }
}

/* AGX3B SFU latencies apply strictly to non-preamble fragment shaders: compute
 * pure-ALU loops and fragment preambles keep unit SFU latency (the longer
 * non-SFU chain stays ahead of a short RSQRT chain). */
TEST(M5CopySchedule, AGX3BSfuLatencyFragmentNonPreambleOnly)
{
   for (bool preamble : {false, true}) {
      SCOPED_TRACE(preamble ? "fragment-preamble" : "compute-loop");
      copy_shader s;
      copy_shader_init(
         &s, preamble ? MESA_SHADER_FRAGMENT : MESA_SHADER_COMPUTE, !preamble);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G16G;
      s.b->shader->is_preamble = preamble;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);

      agx_index a = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index x = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index r = agx_rsqrt(b, x);
      agx_index r1 = agx_fadd(b, r, a);
      agx_index c0 = agx_fadd(b, x, a);
      agx_index c1 = agx_fadd(b, c0, x);
      agx_index c2 = agx_fadd(b, c1, a);
      agx_index c3 = agx_fadd(b, c2, x);
      agx_index out = agx_fadd(b, r1, c3);
      agx_unit_test(b, out);
      agx_validate(b->shader, "agx3b non-frag sfu latency pre-schedule");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b non-frag sfu latency post-schedule");

      unsigned first_fadd_pos = ~0u, rsqrt_pos = ~0u, pos = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_FADD && first_fadd_pos == ~0u)
            first_fadd_pos = pos;
         else if (I->op == AGX_OPCODE_RSQRT && rsqrt_pos == ~0u)
            rsqrt_pos = pos;
         pos++;
      }
      if (preamble)
         EXPECT_LT(first_fadd_pos, rsqrt_pos);
      else
         EXPECT_LT(rsqrt_pos, first_fadd_pos);
      ralloc_free(s.mem);
   }
}

/* Pre-RA program peak > 256 halves must bail cleanly in
 * agx_ilp_agx3b_fragment_cap() before agx_occupancy_for_register_count()
 * without hitting UNREACHABLE. */
TEST(M5CopySchedule, AGX3BFragmentCapOver256HalvesNoAbort)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s.key.dev.chip = AGX_CHIP_G16G;
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);

   /* 140 live 32-bit values = 280 halves (> 256) in the entry block. */
   agx_index held[140];
   for (unsigned i = 0; i < 140; ++i)
      held[i] = agx_mov_imm(b, 32, 1000 + i);
   agx_index psum = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 140; ++i)
      psum = agx_iadd(b, psum, held[i], 0);
   agx_unit_test(b, psum);

   agx_block *tile_blk = agx_test_block(b->shader);
   agx_block_add_successor(s.body, tile_blk);
   b->cursor = agx_after_block(tile_blk);

   agx_index mask = agx_immediate(0xff);
   agx_index t0 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_ld_tile_to(b, t0, mask, agx_null(), AGX_FORMAT_I32, 0xf, 0, false, 0);
   agx_instr *sp0 = agx_split(b, 4, t0);
   for (unsigned k = 0; k < 4; ++k)
      sp0->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
   agx_index t1 = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_ld_tile_to(b, t1, mask, agx_null(), AGX_FORMAT_I32, 0xf, 0, false, 1);
   agx_instr *sp1 = agx_split(b, 4, t1);
   for (unsigned k = 0; k < 4; ++k)
      sp1->dest[k] = agx_temp(b->shader, AGX_SIZE_32);

   agx_index acc = sp1->dest[0];
   for (unsigned k = 0; k < 3; ++k) {
      agx_index lg = agx_log2(b, sp0->dest[k]);
      agx_index sc = agx_fmul(b, lg, sp1->dest[k + 1]);
      agx_index ex = agx_exp2(b, sc);
      acc = agx_fadd(b, acc, ex);
   }
   agx_st_tile(b, acc, mask, agx_null(), AGX_FORMAT_I32, 0x1, 0, false, 2);

   agx_block *sample_blk = agx_test_block(b->shader);
   agx_block_add_successor(tile_blk, sample_blk);
   b->cursor = agx_after_block(sample_blk);

   agx_index c2d = make_2d_coords(b, 2, 4);
   agx_index sacc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_texture_load_to(b, tex, c2d, agx_immediate(0), agx_immediate(0),
                          agx_immediate(i), agx_immediate(0), agx_null(),
                          AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
      agx_instr *sp = agx_split(b, 4, tex);
      for (unsigned k = 0; k < 4; ++k)
         sp->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
      agx_index lg = agx_log2(b, sp->dest[0]);
      agx_index sc = agx_fmul(b, lg, sp->dest[1]);
      agx_index ex = agx_exp2(b, sc);
      sacc = agx_fadd(b, sacc, ex);
   }
   agx_st_tile(b, sacc, mask, agx_null(), AGX_FORMAT_I32, 0x1, 0, false, 0);
   agx_validate(b->shader, "agx3b over-256h pre-schedule");

   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "agx3b over-256h post-schedule");

   /* With program_peak > 256 halves, cap returns 0 and both blocks stay untouched. */
   EXPECT_EQ(count_hidden_sfus(tile_blk), 0u);
   EXPECT_EQ(count_hidden_sfus(sample_blk), 0u);
   ralloc_free(s.mem);
}

/* AGX3B tile-read SFU blocks with pre-RA pressure in 45..48 halves must keep
 * the 48-half register granule constraint (nr_gprs = max_reg + 1 <= 48,
 * max_reg <= 47) instead of dropping to the 104-half occupancy step. */
TEST(M5CopySchedule, AGX3BFragmentTileReadSfuKeeps48HalfGranule)
{
   for (unsigned nr_live_f16 : {37u, 38u, 39u, 40u}) {
      SCOPED_TRACE(nr_live_f16);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = s.b;

      agx_block *entry = s.body;
      agx_block *body = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, exit_blk);

      b->cursor = agx_after_block(entry);
      agx_index live16[40];
      for (unsigned i = 0; i < nr_live_f16; ++i)
         live16[i] = agx_mov_imm(b, 16, 0x3c00 + i);

      b->cursor = agx_after_block(body);
      agx_index mask = agx_immediate(0xff);
      agx_index t0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_ld_tile_to(b, t0, mask, agx_null(), AGX_FORMAT_I32, 0x1, 0, false, 0);
      agx_index t1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_ld_tile_to(b, t1, mask, agx_null(), AGX_FORMAT_I32, 0x1, 0, false, 1);

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned k = 0; k < 8; ++k) {
         agx_index bias = agx_uniform(2 * k, AGX_SIZE_32);
         agx_index x = agx_fadd(b, t0, bias);
         agx_index lg = agx_log2(b, x);
         agx_index sc = agx_fmul(b, lg, t1);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }
      agx_st_tile(b, acc, mask, agx_null(), AGX_FORMAT_I32, 0x1, 0, false, 2);

      b->cursor = agx_after_block(exit_blk);
      agx_index hsum = live16[0];
      for (unsigned i = 1; i < nr_live_f16; ++i)
         hsum = agx_fadd(b, hsum, live16[i]);
      agx_unit_test(b, hsum);

      agx_validate(b->shader, "agx3b tile-read sub48 pre-pressure");
      agx_pressure_schedule(b->shader);
      agx_validate(b->shader, "agx3b tile-read sub48 post-pressure");

      const unsigned pre_peak = block_peak_halves(b->shader, body);
      EXPECT_EQ(pre_peak, nr_live_f16 + 8u);

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b tile-read sub48 post-ilp");

      const unsigned post_peak = block_peak_halves(b->shader, body);
      EXPECT_LE(post_peak, pre_peak);
      EXPECT_LE(post_peak, 48u);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_LE(b->shader->max_reg + 1, 48u);
      ralloc_free(s.mem);
   }
}

/* Straight-line AGX3B fragment blocks with >= 4 texture loads and >= 3 SFUs
 * hoist the loads ahead of consumers, interleave post-sample SFU chains inside
 * the register granule/step, and keep trailing epilog WAIT_PIX before ST_TILE.
 * Discard blocks and AGX2 keep pressure order for post-sample SFUs. */
TEST(M5CopySchedule, AGX3BFragmentMultiSampleInterleavesPostSampleSfu)
{
   struct cfg {
      enum agx_isa_encoding enc;
      enum agx_chip chip;
      bool with_discard;
      bool expect_hidden;
   };
   const cfg cases[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, true, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, false},
   };

   for (const cfg &c : cases) {
      SCOPED_TRACE(c.enc * 10 + c.with_discard);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = c.enc;
      s.key.dev.chip = c.chip;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);

      agx_index c2d = make_2d_coords(b, 2, 4);

      if (c.with_discard)
         agx_sample_mask_agx3(b, agx_immediate(0xff), agx_immediate(1), 0);

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         agx_texture_load_to(b, tex, c2d, agx_immediate(0), agx_immediate(0),
                             agx_immediate(i), agx_immediate(0), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_instr *sp = agx_split(b, 4, tex);
         for (unsigned k = 0; k < 4; ++k)
            sp->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index lg = agx_log2(b, sp->dest[0]);
         agx_index sc = agx_fmul(b, lg, sp->dest[1]);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }
      agx_instr *blend_wait = agx_wait_pix(b, 0x8);
      agx_index dst_tile = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *ld_blend =
         agx_ld_tile_to(b, dst_tile, agx_immediate(0xff), agx_null(),
                        AGX_FORMAT_I32, 0x1, 0, false, 0);
      agx_index blended = agx_fadd(b, acc, dst_tile);
      agx_instr *trail_wait = agx_wait_pix(b, 0x4);
      agx_instr *st = agx_st_tile(b, blended, agx_immediate(0xff), agx_null(),
                                  AGX_FORMAT_I32, 0x1, 0, false, 0);
      agx_validate(b->shader, "agx3b multi-sample sfu pre-schedule");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b multi-sample sfu post-schedule");

      unsigned samples_before_first_sfu = 0;
      unsigned blend_wait_pos = ~0u, ld_blend_pos = ~0u;
      unsigned trail_wait_pos = ~0u, st_pos = ~0u, pos = 0;
      bool saw_sfu = false;
      agx_foreach_instr_in_block(s.body, I) {
         if (is_sfu_opcode(I->op))
            saw_sfu = true;
         if (!saw_sfu && I->op == AGX_OPCODE_TEXTURE_LOAD)
            samples_before_first_sfu++;
         if (I == blend_wait)
            blend_wait_pos = pos;
         else if (I == ld_blend)
            ld_blend_pos = pos;
         else if (I == trail_wait)
            trail_wait_pos = pos;
         else if (I == st)
            st_pos = pos;
         pos++;
      }
      if (c.enc == AGX_ISA_ENCODING_AGX3B) {
         EXPECT_EQ(samples_before_first_sfu, 4u);
      } else {
         EXPECT_EQ(samples_before_first_sfu, 1u);
      }
      EXPECT_LT(blend_wait_pos, ld_blend_pos);
      EXPECT_LT(ld_blend_pos, trail_wait_pos);
      EXPECT_LT(trail_wait_pos, st_pos);

      const unsigned hidden = count_hidden_sfus(s.body);
      if (c.expect_hidden) {
         EXPECT_GE(hidden, 4u);
      } else {
         EXPECT_EQ(hidden, 0u);
      }
      ralloc_free(s.mem);
   }
}

/* Multi-sample AGX3B fragment blocks must never reorder texture/image loads
 * across a preceding WAIT_PIX or sink WAIT_PIX past a non-relocatable 3D
 * sample (fragment shader interlock safety). */
TEST(M5CopySchedule, AGX3BFragmentMultiSampleWaitPixInterlockSafe)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(mode == 0   ? "mixed-2d-wait-3d"
                   : mode == 1 ? "wait-before-4x-load"
                               : "any-interlock-4x-image-load");
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = s.b;
      b->cursor = agx_after_block(s.body);

      agx_index u = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index c2d = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col2d = agx_collect_to(b, c2d, 2);
      col2d->src[0] = u;
      col2d->src[1] = v;

      agx_instr *interlock_wait = NULL;
      agx_instr *smp3d = NULL;
      if (mode == 1)
         interlock_wait = agx_wait_pix(b, 0xC);
      if (mode == 2)
         b->shader->any_interlock = true;

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         if (mode == 0) {
            agx_texture_sample_to(
               b, tex, c2d, agx_immediate(0), agx_immediate(0),
               agx_immediate(i), agx_immediate(0), agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
               AGX_GATHER_NONE, false);
         } else if (mode == 1) {
            agx_texture_load_to(
               b, tex, c2d, agx_immediate(0), agx_immediate(0),
               agx_immediate(i), agx_immediate(0), agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_LOD_MIN, 0xf, false, false);
         } else {
            agx_instr *im = agx_image_load_to(
               b, tex, c2d, agx_immediate(0), agx_immediate(0),
               agx_immediate(i), agx_immediate(0), agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_LOD_MIN, 0xf, false, false, false);
            im->memory_can_reorder = true;
         }
         agx_instr *sp = agx_split(b, 4, tex);
         for (unsigned k = 0; k < 4; ++k)
            sp->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
         agx_index lg = agx_log2(b, sp->dest[0]);
         agx_index sc = agx_fmul(b, lg, sp->dest[1]);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }

      if (mode == 0) {
         interlock_wait = agx_wait_pix(b, 0xC);
         agx_index c3d = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
         agx_instr *col3d = agx_collect_to(b, c3d, 3);
         col3d->src[0] = u;
         col3d->src[1] = v;
         col3d->src[2] = w;
         agx_index tex3d = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
         smp3d = agx_texture_sample_to(
            b, tex3d, c3d, agx_immediate(0), agx_immediate(0), agx_immediate(4),
            agx_immediate(0), agx_null(), AGX_DIM_3D, AGX_LOD_MODE_AUTO_LOD,
            0xf, false, false, false, AGX_GATHER_NONE, false);
         agx_instr *sp3d = agx_split(b, 4, tex3d);
         for (unsigned k = 0; k < 4; ++k)
            sp3d->dest[k] = agx_temp(b->shader, AGX_SIZE_32);
         acc = agx_fadd(b, acc, sp3d->dest[0]);
      } else if (mode == 2) {
         interlock_wait = agx_wait_pix(b, 0xC);
      }

      agx_instr *st = agx_st_tile(b, acc, agx_immediate(0xff), agx_null(),
                                  AGX_FORMAT_I32, 0x1, 0, false, 0);
      agx_validate(b->shader, "agx3b multi-sample wait_pix pre-schedule");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b multi-sample wait_pix post-schedule");

      unsigned pos = 0, wait_pos = ~0u, first_load_pos = ~0u;
      unsigned last_2d_pos = 0, smp3d_pos = ~0u, st_pos = ~0u;
      unsigned loads_before_first_sfu = 0;
      bool saw_sfu = false;
      agx_foreach_instr_in_block(s.body, I) {
         if (is_sfu_opcode(I->op))
            saw_sfu = true;
         const bool is_read = I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                              I->op == AGX_OPCODE_TEXTURE_LOAD ||
                              I->op == AGX_OPCODE_IMAGE_LOAD;
         if (is_read) {
            if (first_load_pos == ~0u)
               first_load_pos = pos;
            if (!saw_sfu)
               loads_before_first_sfu++;
            if (I == smp3d)
               smp3d_pos = pos;
            else
               last_2d_pos = pos;
         }
         if (I == interlock_wait)
            wait_pos = pos;
         else if (I == st)
            st_pos = pos;
         pos++;
      }

      EXPECT_LT(wait_pos, st_pos);
      EXPECT_EQ(loads_before_first_sfu, 1u);
      EXPECT_EQ(count_hidden_sfus(s.body), 0u);
      if (mode == 0) {
         EXPECT_GT(wait_pos, last_2d_pos);
         EXPECT_LT(wait_pos, smp3d_pos);
      } else if (mode == 1) {
         EXPECT_LT(wait_pos, first_load_pos);
      }
      ralloc_free(s.mem);
   }
}

/* Multi-sample AGX3B SFU fragment blocks sitting in the top margin of the
 * 48-half granule (peaks 44, 46, and 48 halves) must keep the 48-half cap
 * across #1293 and both retries instead of expanding to 72 halves. */
TEST(M5CopySchedule, AGX3BFragmentMultiSampleFallbackKeeps48HalfGranule)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      for (unsigned extra_f32 : {15u, 16u, 17u}) {
         SCOPED_TRACE(chip);
         SCOPED_TRACE(extra_f32);
         copy_shader s;
         copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
         s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         s.key.dev.chip = chip;
         agx_builder *b = s.b;

         agx_block *entry = s.body;
         agx_block *body = agx_test_block(b->shader);
         agx_block *exit_blk = agx_test_block(b->shader);
         agx_block_add_successor(entry, body);
         agx_block_add_successor(body, exit_blk);

         b->cursor = agx_after_block(entry);
         agx_index u = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index v = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index held[17];
         for (unsigned i = 0; i < extra_f32; ++i)
            held[i] = agx_mov_imm(b, 32, 0x3f800000 + i);

         b->cursor = agx_after_block(body);
         agx_index c2d = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         agx_instr *col2d = agx_collect_to(b, c2d, 2);
         col2d->src[0] = u;
         col2d->src[1] = v;

         agx_index acc = agx_mov_imm(b, 32, 0);
         for (unsigned i = 0; i < 4; ++i) {
            agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
            agx_texture_load_to(b, tex, c2d, agx_immediate(0), agx_immediate(0),
                                agx_immediate(i), agx_immediate(0), agx_null(),
                                AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                                false);
            agx_instr *sp = agx_split(b, 4, tex);
            sp->dest[0] = agx_temp(b->shader, AGX_SIZE_32);
            sp->dest[1] = agx_temp(b->shader, AGX_SIZE_32);
            sp->dest[2] = agx_null();
            sp->dest[3] = agx_null();
            agx_index lg = agx_log2(b, sp->dest[0]);
            agx_index sc = agx_fmul(b, lg, sp->dest[1]);
            agx_index ex = agx_exp2(b, sc);
            acc = agx_fadd(b, acc, ex);
         }
         agx_st_tile(b, acc, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32,
                     0x1, 0, false, 0);

         b->cursor = agx_after_block(exit_blk);
         agx_index psum = held[0];
         for (unsigned i = 1; i < extra_f32; ++i)
            psum = agx_fadd(b, psum, held[i]);
         agx_unit_test(b, psum);

         agx_validate(b->shader, "agx3b multi-sample sub48 pre-pressure");
         agx_pressure_schedule(b->shader);
         agx_validate(b->shader, "agx3b multi-sample sub48 post-pressure");

         const unsigned pre_peak = block_peak_halves(b->shader, body);
         EXPECT_EQ(pre_peak, 2u * extra_f32 + 14u);

         agx_ilp_schedule(b->shader);
         agx_validate(b->shader, "agx3b multi-sample sub48 post-ilp");

         const unsigned post_peak = block_peak_halves(b->shader, body);
         EXPECT_LE(post_peak, pre_peak);
         EXPECT_LE(post_peak, 48u);

         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);
         EXPECT_LE(b->shader->max_reg + 1, 48u);
         ralloc_free(s.mem);
      }
   }
}

/* When a 4+ sample SFU-heavy AGX3B fragment block sits tight against the
 * shader's occupancy-step cap (so full ALU+sample interleaving exceeds
 * agx3b_frag_cap), the unit-ALU fallback must still interleave post-sample SFU
 * chains strictly inside the occupancy step (<= 104 halves -> 1024 threads). */
TEST(M5CopySchedule, AGX3BFragmentMultiSampleTightOccupancyInterleavesSfu)
{
   for (enum agx_chip chip : {AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P}) {
      SCOPED_TRACE(chip);
      copy_shader s;
      copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
      s.key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      s.key.dev.chip = chip;
      agx_builder *b = s.b;

      agx_block *entry = s.body;
      agx_block *body = agx_test_block(b->shader);
      agx_block *exit_blk = agx_test_block(b->shader);
      agx_block_add_successor(entry, body);
      agx_block_add_successor(body, exit_blk);

      const unsigned extra_f32 = 34u;
      b->cursor = agx_after_block(entry);
      agx_index u = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index held[34];
      for (unsigned i = 0; i < extra_f32; ++i)
         held[i] = agx_mov_imm(b, 32, 0x3f800000 + i);

      b->cursor = agx_after_block(body);
      agx_index c2d = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col2d = agx_collect_to(b, c2d, 2);
      col2d->src[0] = u;
      col2d->src[1] = v;

      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 4; ++i) {
         agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_16, 4);
         agx_texture_load_to(b, tex, c2d, agx_immediate(0), agx_immediate(0),
                             agx_immediate(i), agx_immediate(0), agx_null(),
                             AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0xf, false,
                             false);
         agx_instr *sp = agx_split(b, 4, tex);
         for (unsigned k = 0; k < 4; ++k)
            sp->dest[k] = agx_temp(b->shader, AGX_SIZE_16);
         agx_index t0 = agx_fadd(b, u, sp->dest[0]);
         agx_index t1 = agx_fadd(b, v, sp->dest[1]);
         agx_index t2 = agx_fadd(b, u, sp->dest[2]);
         agx_index t3 = agx_fadd(b, v, sp->dest[3]);
         agx_index a0 = agx_fmul(b, t0, t1);
         agx_index a1 = agx_fadd(b, t1, t2);
         agx_index a2 = agx_fmul(b, t2, t3);
         agx_index a3 = agx_fadd(b, t3, t0);
         agx_index b0 = agx_fmul(b, a0, a1);
         agx_index b1 = agx_fadd(b, a2, a3);
         agx_index c0 = agx_fmul(b, b0, b1);
         agx_index lg = agx_log2(b, c0);
         agx_index sc = agx_fmul(b, lg, u);
         agx_index ex = agx_exp2(b, sc);
         acc = agx_fadd(b, acc, ex);
      }
      agx_st_tile(b, acc, agx_immediate(0xff), agx_null(), AGX_FORMAT_I32, 0x1,
                  0, false, 0);

      b->cursor = agx_after_block(exit_blk);
      agx_index psum = held[0];
      for (unsigned i = 1; i < extra_f32; ++i)
         psum = agx_fadd(b, psum, held[i]);
      agx_unit_test(b, psum);

      agx_validate(b->shader, "agx3b multi-sample tight-occ pre-pressure");
      agx_pressure_schedule(b->shader);
      agx_validate(b->shader, "agx3b multi-sample tight-occ post-pressure");

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "agx3b multi-sample tight-occ post-ilp");

      const unsigned post_peak = block_peak_halves(b->shader, body);
      EXPECT_LE(post_peak, 96u);
      EXPECT_GE(count_hidden_sfus(body), 4u);

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_LE(b->shader->max_reg + 1, 104u);
      ralloc_free(s.mem);
   }
}

/* Build a critical-edge-free loop (entry -> body -> {latch, exit},
 * latch -> body) so agx_ra() can run cleanly after agx_ilp_schedule(). */
static void
vertex_loop_shader_init(copy_shader *s, bool loop)
{
   copy_shader_init(s, MESA_SHADER_VERTEX, false);
   s->key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   s->key.dev.chip = AGX_CHIP_G17P;
   if (loop) {
      agx_block *entry = s->body;
      s->body = agx_test_block(s->b->shader);
      agx_block *latch = agx_test_block(s->b->shader);
      agx_block *exit = agx_test_block(s->b->shader);
      s->body->loop_header = true;
      agx_block_add_successor(entry, s->body);
      agx_block_add_successor(s->body, latch);
      agx_block_add_successor(s->body, exit);
      agx_block_add_successor(latch, s->body);
   }
}

/* AGX3B vertex loops batch in-flight device loads and interleave independent
 * SFU/ALU chains (RSQRT, RCP) while keeping straight-line vertex blocks in
 * tight pressure order and staying inside the 48-half register granule. */
TEST(M5CopySchedule, Agx3bVertexLoopDeviceLoadsBatchAndInterleaveSfu)
{
   for (bool loop : {false, true}) {
      SCOPED_TRACE(loop);
      copy_shader s;
      vertex_loop_shader_init(&s, loop);
      agx_builder *b = s.b;

      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);
      agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
      agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));

      b->cursor = agx_after_block(s.body);
      agx_index acc[2] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0)};
      for (unsigned i = 0; i < 4; ++i) {
         agx_index v0 = agx_temp(b->shader, AGX_SIZE_32);
         agx_index v1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v0, address, agx_immediate(i * 8),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_device_load_to(b, v1, address, agx_immediate(i * 8 + 4),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_index s0 = agx_rsqrt(b, v0);
         acc[0] = agx_ffma(b, s0, w, acc[0]);
         agx_index s1 = agx_rsqrt(b, v1);
         acc[1] = agx_ffma(b, s1, w, acc[1]);
      }
      agx_unit_test(b, agx_fadd(b, acc[0], acc[1]));

      agx_validate(b->shader, "before agx3b vertex loop");
      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after agx3b vertex loop");

      const unsigned in_flight = max_device_loads_in_flight(s.body);
      unsigned rsqrts_before_first_ffma = 0;
      agx_foreach_instr_in_block(s.body, I) {
         if (I->op == AGX_OPCODE_FFMA)
            break;
         rsqrts_before_first_ffma += I->op == AGX_OPCODE_RSQRT;
      }

      if (loop) {
         EXPECT_GE(in_flight, 4u);
         EXPECT_LE(in_flight, 8u);
         EXPECT_GE(rsqrts_before_first_ffma, 2u);
         EXPECT_LE(block_peak_halves(b->shader, s.body), 40u);
      } else {
         EXPECT_EQ(in_flight, 2u);
         EXPECT_EQ(rsqrts_before_first_ffma, 1u);
      }

      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      EXPECT_LE(b->shader->max_reg, 47u);
      ralloc_free(s.mem);
   }
}

/* AGX3B vertex loops enforce the 48-half and 96-half Dynamic Caching register
 * granules: active scheduling near each granule edge (36 halves and 82 halves)
 * reorders loads + SFUs while staying strictly inside the granule post-RA,
 * edge bail-out cases (45 halves and 90 halves) leave the order untouched and
 * stay <= 48 / <= 96 halves post-RA, and a >256-half loop bails cleanly
 * without querying the occupancy table. */
TEST(M5CopySchedule, Agx3bVertexLoopPreserves48HalfAnd96HalfGranules)
{
   auto run_granule_case = [](unsigned live_32, unsigned live_16,
                              unsigned expect_peak_lo, unsigned expect_peak_hi,
                              unsigned max_post_ra_reg, bool run_ra,
                              bool expect_reorder, bool expect_sfu_interleave) {
      copy_shader s;
      vertex_loop_shader_init(&s, true);
      agx_builder *b = s.b;

      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);
      agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
      agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));

      std::vector<agx_index> held32;
      for (unsigned i = 0; i < live_32; ++i)
         held32.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));
      std::vector<agx_index> held16;
      for (unsigned i = 0; i < live_16; ++i)
         held16.push_back(agx_mov_imm(b, 16, 0x3c00u + i));

      b->cursor = agx_after_block(s.body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, address, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_index r = agx_rcp(b, v);
         acc = agx_ffma(b, r, w, acc);
      }
      for (agx_index h : held32)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);
      for (agx_index h : held16)
         agx_unit_test(b, h);

      agx_validate(b->shader, "before granule check");
      const unsigned peak_before = block_peak_halves(b->shader, s.body);
      EXPECT_GE(peak_before, expect_peak_lo);
      EXPECT_LE(peak_before, expect_peak_hi);

      std::vector<const agx_instr *> order_before;
      agx_foreach_instr_in_block(s.body, I)
         order_before.push_back(I);

      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after granule check");

      const unsigned peak_after = block_peak_halves(b->shader, s.body);
      std::vector<const agx_instr *> order_after;
      agx_foreach_instr_in_block(s.body, I)
         order_after.push_back(I);

      if (expect_reorder) {
         EXPECT_NE(order_after, order_before)
            << "expected active scheduling at pre-RA peak " << peak_before;
         EXPECT_GE(max_device_loads_in_flight(s.body), 2u);
         if (expect_sfu_interleave) {
            unsigned rcps_before_first_ffma = 0;
            agx_foreach_instr_in_block(s.body, I) {
               if (I->op == AGX_OPCODE_FFMA)
                  break;
               rcps_before_first_ffma += I->op == AGX_OPCODE_RCP;
            }
            EXPECT_GE(rcps_before_first_ffma, 2u);
         }
         EXPECT_LE(peak_after, max_post_ra_reg + 1u - 8u);
      } else {
         EXPECT_LE(peak_after, peak_before);
         EXPECT_EQ(order_after, order_before);
      }

      if (run_ra) {
         agx_ra(b->shader);
         ASSERT_FALSE(b->shader->ra_failed);
         EXPECT_LE(b->shader->max_reg, max_post_ra_reg);
      }
      ralloc_free(s.mem);
   };

   /* Active-scheduling boundary cases:
    * - 34 halves (cap 40, growth = 6) and 36 halves (cap 40, growth = 4) inside
    *   the 48-half granule actively batch loads / interleave SFUs while staying
    *   <= 48 halves post-RA (max_reg <= 47).
    * - 45, 82, 84, and 90 halves inside the 104-half 1024-thread occupancy
    *   step actively batch loads / interleave SFUs while staying <= 104 halves
    *   post-RA (max_reg <= 103). */
   run_granule_case(12, 0, 34, 34, 47, true, true, true);
   run_granule_case(13, 0, 36, 36, 47, true, true, false);
   run_granule_case(17, 1, 45, 45, 103, true, true, true);
   run_granule_case(36, 0, 82, 82, 103, true, true, true);
   run_granule_case(37, 0, 84, 84, 103, true, true, true);
   run_granule_case(40, 0, 90, 90, 103, true, true, true);

   /* Bail-out edge case: 98-half pre-RA peak inside the 104-half occupancy
    * step exceeds 104 - 8 and must stay untouched and <= 104 halves post-RA. */
   run_granule_case(44, 0, 98, 98, 103, true, false, false);

   /* >256-half pre-RA vertex loop must bail cleanly before querying the
    * occupancy table (no UNREACHABLE abort). */
   run_granule_case(130, 0, 260, 280, 0, false, false, false);
}

/* Parameterized post-RA sweep across pre-RA pressures spanning the AGX3B
 * 48-half granule (28..40 halves) and the 104-half 1024-thread occupancy step
 * (41..104 halves): compares scheduled vs unscheduled post-RA max_reg at every
 * point and confirms active scheduling occurs inside both bands with zero
 * 48-half or 104-half boundary crossings introduced after agx_ra(). */
TEST(M5CopySchedule, Agx3bVertexLoopGranuleBoundarySweep)
{
   struct band {
      unsigned lo;
      unsigned hi;
      unsigned max_post_ra_reg;
   };
   const band bands[] = {
      {28, 40, 47},
      {41, 104, 103},
   };

   auto build_case = [](copy_shader *s, unsigned target_peak) {
      /* Base loop peak is 10 halves (addr=4, w=2, acc=2, v/r=2). */
      const unsigned extra = target_peak - 10;
      const unsigned live_32 = extra / 2;
      const unsigned live_16 = extra % 2;

      vertex_loop_shader_init(s, true);
      agx_builder *b = s->b;

      agx_block *entry = agx_start_block(b->shader);
      b->cursor = agx_after_block(entry);
      agx_index address = agx_preload(b, agx_register(2, AGX_SIZE_64));
      agx_index w = agx_preload(b, agx_register(6, AGX_SIZE_32));

      std::vector<agx_index> held32;
      for (unsigned i = 0; i < live_32; ++i)
         held32.push_back(agx_mov_imm(b, 32, 0x3f800000u + i));
      std::vector<agx_index> held16;
      for (unsigned i = 0; i < live_16; ++i)
         held16.push_back(agx_mov_imm(b, 16, 0x3c00u + i));

      b->cursor = agx_after_block(s->body);
      agx_index acc = agx_mov_imm(b, 32, 0);
      for (unsigned i = 0; i < 6; ++i) {
         agx_index v = agx_temp(b->shader, AGX_SIZE_32);
         agx_device_load_to(b, v, address, agx_immediate(i * 4),
                            AGX_FORMAT_I32, 1, 0, false);
         agx_index r = agx_rcp(b, v);
         acc = agx_ffma(b, r, w, acc);
      }
      for (agx_index h : held32)
         acc = agx_fadd(b, acc, h);
      agx_unit_test(b, acc);
      for (agx_index h : held16)
         agx_unit_test(b, h);
   };

   for (const band &bnd : bands) {
      unsigned reordered = 0;
      unsigned crossings = 0;
      for (unsigned target_peak = bnd.lo; target_peak <= bnd.hi;
           ++target_peak) {
         SCOPED_TRACE(target_peak);

         /* Unscheduled baseline post-RA max_reg. */
         copy_shader base;
         build_case(&base, target_peak);
         agx_validate(base.b->shader, "before baseline sweep");
         ASSERT_EQ(block_peak_halves(base.b->shader, base.body), target_peak);
         agx_ra(base.b->shader);
         ASSERT_FALSE(base.b->shader->ra_failed);
         const unsigned base_max_reg = base.b->shader->max_reg;
         ralloc_free(base.mem);

         /* Scheduled post-RA max_reg. */
         copy_shader s;
         build_case(&s, target_peak);
         agx_validate(s.b->shader, "before sweep");
         ASSERT_EQ(block_peak_halves(s.b->shader, s.body), target_peak);

         std::vector<const agx_instr *> order_before;
         agx_foreach_instr_in_block(s.body, I)
            order_before.push_back(I);

         agx_ilp_schedule(s.b->shader);
         agx_validate(s.b->shader, "after sweep");

         std::vector<const agx_instr *> order_after;
         agx_foreach_instr_in_block(s.body, I)
            order_after.push_back(I);
         const bool changed = order_after != order_before;
         if (changed)
            reordered++;

         agx_ra(s.b->shader);
         ASSERT_FALSE(s.b->shader->ra_failed);
         const unsigned sched_max_reg = s.b->shader->max_reg;

         if (changed) {
            EXPECT_LE(sched_max_reg, bnd.max_post_ra_reg)
               << "active schedule at pre-RA peak " << target_peak
               << " crossed granule";
         } else {
            EXPECT_EQ(sched_max_reg, base_max_reg);
         }
         if (base_max_reg <= bnd.max_post_ra_reg &&
             sched_max_reg > bnd.max_post_ra_reg)
            crossings++;

         ralloc_free(s.mem);
      }
      EXPECT_EQ(crossings, 0u) << "band " << bnd.lo << ".." << bnd.hi;
      EXPECT_GE(reordered, 10u) << "band " << bnd.lo << ".." << bnd.hi;
   }
}

TEST(M5CopySchedule, M5FragmentOccupancyBoundaryNoStepCross)
{
   copy_shader s;
   copy_shader_init(&s, MESA_SHADER_FRAGMENT, false);
   s.key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   s.key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = s.b;
   b->cursor = agx_after_block(s.body);

   agx_index vig_in = agx_preload(b, agx_register(6, AGX_SIZE_32));
   agx_index coords = make_2d_coords(b, 2, 4);

   /* 41 extra live f32 values (82 halves) plus coords/acc place the block
    * inside the 104-half (1024-thread) occupancy step with less than
    * AGX_ILP_M5_OCCUPANCY_MARGIN headroom. M5 fragment ILP must not jump to
    * the 112-half or 128-half bucket. */
   agx_index live[41];
   for (unsigned i = 0; i < 41; ++i)
      live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

   agx_index vig = agx_fmul(b, vig_in, vig_in);
   vig = agx_fadd(b, vig, vig_in);

   agx_index acc[3] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 0),
                       agx_mov_imm(b, 32, 0)};
   for (unsigned k = 0; k < 4; ++k) {
      agx_index tex = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *smp = agx_texture_sample_to(
         b, tex, coords, agx_zero(), agx_zero(), agx_immediate(k),
         agx_immediate(0), agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0,
         false, false, false, AGX_GATHER_NONE, false);
      smp->mask = 0x7;
      agx_instr *sp = agx_split(b, 4, tex);
      for (unsigned c = 0; c < 4; ++c)
         sp->dest[c] = agx_temp(b->shader, AGX_SIZE_32);
      for (unsigned c = 0; c < 3; ++c)
         acc[c] = agx_fadd(b, acc[c], sp->dest[c]);
   }

   agx_index out = agx_mov_imm(b, 32, 0);
   for (unsigned c = 0; c < 3; ++c) {
      agx_index v = agx_fmul(b, acc[c], vig);
      agx_index inv =
         agx_rcp(b, agx_fadd(b, v, agx_mov_imm(b, 32, 0x3f800000)));
      agx_index tm = agx_exp2(b, agx_log2(b, agx_fmul(b, v, inv)));
      out = agx_fadd(b, out, tm);
   }
   for (unsigned i = 0; i < 41; ++i)
      out = agx_fadd(b, out, live[i]);
   agx_unit_test(b, out);

   agx_validate(b->shader, "before");
   const unsigned peak_before = block_peak_halves(b->shader, s.body);
   const unsigned step_before =
      agx_occupancy_for_register_count(peak_before).max_registers;
   EXPECT_GT(peak_before, 96u);
   EXPECT_LE(peak_before, 104u);
   EXPECT_EQ(step_before, 104u);

   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "after");

   const unsigned peak_after = block_peak_halves(b->shader, s.body);
   const unsigned step_after =
      agx_occupancy_for_register_count(peak_after).max_registers;
   EXPECT_LE(peak_after, 104u);
   EXPECT_EQ(step_after, step_before);
   ralloc_free(s.mem);
}

TEST(Agx3bFragmentDeviceLoadILP, OverlapsIndependentLoadsWithinGranule)
{
   /* Four independent 32-bit device_loads whose consumers were interleaved in
    * pressure order must be hoisted/overlapped on AGX3B fragment shaders while
    * staying strictly inside the 48-half register granule. */
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   b->shader->stage = MESA_SHADER_FRAGMENT;
   struct agx_shader_key *key = rzalloc(mem, struct agx_shader_key);
   key->dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key->dev.chip = AGX_CHIP_G16G;
   b->shader->key = key;

   agx_index base = agx_uniform(0, AGX_SIZE_64);
   agx_index acc = agx_mov_imm(b, 32, 0);
   for (unsigned i = 0; i < 4; ++i) {
      agx_index v = agx_temp(b->shader, AGX_SIZE_32);
      agx_device_load_to(b, v, base, agx_immediate(i * 4), AGX_FORMAT_I32, 1, 0,
                         false);
      acc = agx_fadd(b, acc, agx_fmul(b, v, v));
   }
   agx_unit_test(b, acc);

   agx_validate(b->shader, "before");
   agx_ilp_schedule(b->shader);
   agx_validate(b->shader, "after");

   /* Count how many device_loads issue before the first fmul consumer. */
   unsigned loads_before_first_mul = 0;
   agx_foreach_instr_in_block(agx_start_block(b->shader), I) {
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         loads_before_first_mul++;
      else if (I->op == AGX_OPCODE_FMUL)
         break;
   }
   EXPECT_GE(loads_before_first_mul, 2u);
   EXPECT_LE(block_peak_halves(b->shader, agx_start_block(b->shader)), 48u);
   ralloc_free(mem);
}

TEST(Agx3FragmentILP, StrictRaCapProtectsOccupancyCliff)
{
   /* A fragment block near the 104-half (1024-thread) occupancy cliff with
    * vec3 (6-half unrounded, 8-half RA power-of-two) device loads must enforce
    * RA-demand occupancy caps on both AGX3B and AGX3C so ILP load overlap never
    * pushes the shader over the 104-half cliff. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      b->shader->stage = MESA_SHADER_FRAGMENT;
      struct agx_shader_key *key = rzalloc(mem, struct agx_shader_key);
      key->dev.encoding = enc;
      key->dev.chip =
         enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G16G : AGX_CHIP_G17S;
      b->shader->key = key;

      agx_index addr = agx_uniform(0, AGX_SIZE_64);
      /* Hold 43 32-bit values (86 halves + 4 reserved = 90 RA halves) live
       * across two vec3 device loads (6 unrounded / 8 RA halves each). */
      agx_index live[43];
      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         live[i] = agx_mov_imm(b, 32, 0x3f800000u + i);

      agx_index l0 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_device_load_to(b, l0, addr, agx_immediate(0), AGX_FORMAT_I32, 0x7, 0,
                         false);
      agx_index c0[3] = {agx_temp(b->shader, AGX_SIZE_32),
                         agx_temp(b->shader, AGX_SIZE_32),
                         agx_temp(b->shader, AGX_SIZE_32)};
      agx_instr *sp0 = agx_split(b, 3, l0);
      for (unsigned i = 0; i < 3; ++i)
         sp0->dest[i] = c0[i];
      agx_index acc = agx_fadd(b, c0[0], c0[1]);
      acc = agx_fadd(b, acc, c0[2]);

      agx_index l1 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_device_load_to(b, l1, addr, agx_immediate(16), AGX_FORMAT_I32, 0x7, 0,
                         false);
      agx_index c1[3] = {agx_temp(b->shader, AGX_SIZE_32),
                         agx_temp(b->shader, AGX_SIZE_32),
                         agx_temp(b->shader, AGX_SIZE_32)};
      agx_instr *sp1 = agx_split(b, 3, l1);
      for (unsigned i = 0; i < 3; ++i)
         sp1->dest[i] = c1[i];
      acc = agx_fadd(b, acc, c1[0]);
      acc = agx_fadd(b, acc, c1[1]);
      acc = agx_fadd(b, acc, c1[2]);

      for (unsigned i = 0; i < ARRAY_SIZE(live); ++i)
         acc = agx_fadd(b, acc, live[i]);
      agx_unit_test(b, acc);

      agx_validate(b->shader, "before");
      agx_ilp_schedule(b->shader);
      agx_validate(b->shader, "after");
      agx_compute_liveness(b->shader);
      EXPECT_LE(agx_calc_register_demand(b->shader, false), 104u)
         << "enc=" << enc;
      ralloc_free(mem);
   }
}

TEST(M5CopySchedule, TrialCoalescesSplitGeneralizesToNonTraversalCompute)
{
   for (bool traversal : {false, true}) {
      for (bool split_remat : {false, true}) {
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         static struct agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->compute_split_remat = split_remat;
         struct agx_shader_info info = {};
         info.uses_ray_traversal = traversal;
         b->shader->out = &info;

         agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
         vec.kill = true;
         agx_instr *split = agx_split(b, 2, vec);
         EXPECT_EQ(agx_trial_coalesces_split(b->shader, split), split_remat);
         ralloc_free(mem);
      }
   }
}

TEST(M5CopySchedule, NonTraversalComputeSplitRematSplitsCrossBlockLiveAlu)
{
   for (bool split_remat : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      static struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->compute_split_remat = split_remat;
      b->shader->occupancy_remat_cap = 16;
      struct agx_shader_info info = {};
      info.uses_ray_traversal = false;
      b->shader->out = &info;

      agx_block *b0 = agx_start_block(b->shader);
      agx_block *b1 = agx_test_block(b->shader);
      agx_block *b2 = agx_test_block(b->shader);
      agx_block_add_successor(b0, b1);
      agx_block_add_successor(b1, b2);

      agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
      agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
      agx_index x = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
      /* Pure 1-op ALU value defined in b0 and used only in b2, live-through b1,
       * while its root x is also live-in at b2. */
      agx_index derived = agx_iadd(&bld, x, agx_immediate(7), 0);
      agx_index keep[14];
      for (unsigned i = 0; i < 14; ++i)
         keep[i] = agx_device_load(&bld, base, agx_immediate(i * 4),
                                   AGX_FORMAT_I32, 1, 0, false);

      bld = agx_init_builder(b->shader, agx_after_block(b1));
      agx_index acc = keep[0];
      for (unsigned i = 1; i < 14; ++i)
         acc = agx_iadd(&bld, acc, keep[i], 0);

      bld = agx_init_builder(b->shader, agx_after_block(b2));
      agx_index out = agx_iadd(&bld, acc, derived, 0);
      out = agx_iadd(&bld, out, x, 0);
      agx_device_store(&bld, out, base, agx_immediate(64), AGX_FORMAT_I32, 1, 0,
                       false);
      agx_stop(&bld);

      agx_compute_liveness(b->shader);
      /* Without extended_remat, cross-block splitting only fires above the
       * spill budget; with compute_split_remat on non-traversal compute, it
       * splits derived across b1 to fit occupancy_remat_cap = 16. */
      EXPECT_EQ(agx_remat_high_pressure_chains(b->shader), split_remat);
      unsigned iadds_in_b2 = 0;
      agx_foreach_instr_in_block(b2, I) {
         if (I->op == AGX_OPCODE_IADD)
            iadds_in_b2++;
      }
      EXPECT_EQ(iadds_in_b2, split_remat ? 3u : 2u);
      ralloc_free(mem);
   }
}

TEST(M5CopySchedule, Agx3bOccupancyRematCapSplitsCrossBlockLiveAlu)
{
   for (mesa_shader_stage stage : {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT}) {
      for (bool is_preamble : {false, true}) {
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         struct agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
         key.dev.chip = AGX_CHIP_G17P;
         b->shader->key = &key;
         b->shader->stage = stage;
         b->shader->is_preamble = is_preamble;
         b->shader->occupancy_remat_cap = 16;
         struct agx_shader_info info = {};
         b->shader->out = &info;

         agx_block *b0 = agx_start_block(b->shader);
         agx_block *b1 = agx_test_block(b->shader);
         agx_block *b2 = agx_test_block(b->shader);
         agx_block_add_successor(b0, b1);
         agx_block_add_successor(b1, b2);

         agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
         agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
         agx_index x = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
         agx_index derived = agx_iadd(&bld, x, agx_immediate(7), 0);
         agx_index keep[14];
         for (unsigned i = 0; i < 14; ++i)
            keep[i] = agx_device_load(&bld, base, agx_immediate(i * 4),
                                      AGX_FORMAT_I32, 1, 0, false);

         bld = agx_init_builder(b->shader, agx_after_block(b1));
         agx_index acc = keep[0];
         for (unsigned i = 1; i < 14; ++i)
            acc = agx_iadd(&bld, acc, keep[i], 0);

         bld = agx_init_builder(b->shader, agx_after_block(b2));
         agx_index out = agx_iadd(&bld, acc, derived, 0);
         out = agx_iadd(&bld, out, x, 0);
         agx_device_store(&bld, out, base, agx_immediate(64), AGX_FORMAT_I32, 1,
                          0, false);
         agx_stop(&bld);

         agx_compute_liveness(b->shader);
         const bool expect_split = !is_preamble;
         EXPECT_EQ(agx_remat_high_pressure_chains(b->shader), expect_split);
         unsigned iadds_in_b2 = 0;
         agx_foreach_instr_in_block(b2, I) {
            if (I->op == AGX_OPCODE_IADD)
               iadds_in_b2++;
         }
         EXPECT_EQ(iadds_in_b2, expect_split ? 3u : 2u);
         ralloc_free(mem);
      }
   }
}

TEST(M5CopySchedule, RematChainDeduplicatesClonedConstSourceForTiedFcmpsel)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   static struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->occupancy_remat_cap = 24;
   struct agx_shader_info info = {};
   b->shader->out = &info;

   agx_block *b0 = agx_start_block(b->shader);
   agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
   agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
   agx_index x = agx_preload(&bld, agx_register(4, AGX_SIZE_32));

   /* Constant dies immediately at the tied fmin fcmpsel(c, x, c, x, LTN). */
   agx_index c = agx_mov_imm(&bld, 32, 0x3eab77bf);
   agx_index mn = agx_fcmpsel(&bld, c, x, c, x, AGX_FCOND_LTN);

   /* High-pressure gap (>16 instructions, exceeding local_budget) while mn and
    * x remain live across the gap. */
   agx_index keep[18];
   for (unsigned i = 0; i < 18; ++i)
      keep[i] = agx_device_load(&bld, base, agx_immediate(i * 4),
                                AGX_FORMAT_I32, 1, 0, false);
   agx_index acc = keep[0];
   for (unsigned i = 1; i < 18; ++i)
      acc = agx_iadd(&bld, acc, keep[i], 0);

   agx_index out = agx_fadd(&bld, acc, mn);
   out = agx_fadd(&bld, out, x);
   agx_device_store(&bld, out, base, agx_immediate(80), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&bld);

   agx_compute_liveness(b->shader);
   ASSERT_TRUE(agx_remat_high_pressure_chains(b->shader));

   unsigned mov_imms = 0;
   unsigned fcmpsels = 0;
   agx_instr *cloned_fcmpsel = NULL;
   agx_foreach_instr_in_block(b0, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         mov_imms++;
      if (I->op == AGX_OPCODE_FCMPSEL) {
         fcmpsels++;
         cloned_fcmpsel = I;
      }
   }

   ASSERT_EQ(fcmpsels, 2u);
   /* Original mov_imm + exactly one cloned mov_imm shared by src[0] and src[2]. */
   EXPECT_EQ(mov_imms, 2u);
   ASSERT_NE(cloned_fcmpsel, nullptr);
   EXPECT_NE(cloned_fcmpsel->src[0].value, c.value);
   EXPECT_EQ(cloned_fcmpsel->src[0].value, cloned_fcmpsel->src[2].value);
   EXPECT_EQ(cloned_fcmpsel->src[1].value, cloned_fcmpsel->src[3].value);
   ralloc_free(mem);
}

TEST(M5CopySchedule, CrossBlockExtendedRematDeduplicatesClonedConstSource)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   static struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->compute_split_remat = true;
   b->shader->occupancy_remat_cap = 16;
   struct agx_shader_info info = {};
   info.uses_ray_traversal = false;
   b->shader->out = &info;

   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b1 = agx_test_block(b->shader);
   agx_block *b2 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
   agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
   agx_index x = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
   agx_index c = agx_mov_imm(&bld, 32, 0x3eab77bf);
   agx_index derived = agx_fcmpsel(&bld, c, x, c, x, AGX_FCOND_LTN);
   agx_index keep[14];
   for (unsigned i = 0; i < 14; ++i)
      keep[i] = agx_device_load(&bld, base, agx_immediate(i * 4),
                                AGX_FORMAT_I32, 1, 0, false);

   bld = agx_init_builder(b->shader, agx_after_block(b1));
   agx_index acc = keep[0];
   for (unsigned i = 1; i < 14; ++i)
      acc = agx_iadd(&bld, acc, keep[i], 0);

   bld = agx_init_builder(b->shader, agx_after_block(b2));
   agx_index out = agx_fadd(&bld, acc, derived);
   out = agx_fadd(&bld, out, x);
   agx_device_store(&bld, out, base, agx_immediate(64), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&bld);

   agx_compute_liveness(b->shader);
   ASSERT_TRUE(agx_remat_high_pressure_chains(b->shader));

   unsigned mov_imms_in_b2 = 0;
   agx_instr *cloned_fcmpsel = NULL;
   agx_foreach_instr_in_block(b2, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         mov_imms_in_b2++;
      if (I->op == AGX_OPCODE_FCMPSEL)
         cloned_fcmpsel = I;
   }

   ASSERT_NE(cloned_fcmpsel, nullptr);
   EXPECT_EQ(mov_imms_in_b2, 1u);
   EXPECT_NE(cloned_fcmpsel->src[0].value, c.value);
   EXPECT_EQ(cloned_fcmpsel->src[0].value, cloned_fcmpsel->src[2].value);
   EXPECT_EQ(cloned_fcmpsel->src[1].value, cloned_fcmpsel->src[3].value);
   ralloc_free(mem);
}

/* On AGX3B, single-pass cross-block pure-ALU live-range splitting under spill
 * pressure (without a compute_split_remat / occupancy_remat_cap retry trial)
 * clones dead immutable operands alongside the split ALU and keeps tied
 * fmin/fmax sources deduplicated. */
TEST(M5CopySchedule, Agx3bCrossBlockSpillRematClonesConstOperand)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   static struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->compute_split_remat = false;
   b->shader->occupancy_remat_cap = 0;
   struct agx_shader_info info = {};
   b->shader->out = &info;

   agx_block *b0 = agx_start_block(b->shader);
   agx_block *b1 = agx_test_block(b->shader);
   agx_block *b2 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);
   agx_block_add_successor(b1, b2);

   agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
   agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
   agx_index x = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
   agx_index c = agx_mov_imm(&bld, 32, 0x3eab77bf);
   agx_index derived = agx_fcmpsel(&bld, c, x, c, x, AGX_FCOND_LTN);

   /* Push b1 peak past the 192-half AGX3B register budget (100 * 2 = 200). */
   agx_index keep[100];
   for (unsigned i = 0; i < ARRAY_SIZE(keep); ++i)
      keep[i] = agx_device_load(&bld, base, agx_immediate(i * 4),
                                AGX_FORMAT_I32, 1, 0, false);

   bld = agx_init_builder(b->shader, agx_after_block(b1));
   agx_index acc = keep[0];
   for (unsigned i = 1; i < ARRAY_SIZE(keep); ++i)
      acc = agx_iadd(&bld, acc, keep[i], 0);

   bld = agx_init_builder(b->shader, agx_after_block(b2));
   agx_index out = agx_fadd(&bld, acc, derived);
   out = agx_fadd(&bld, out, x);
   agx_device_store(&bld, out, base, agx_immediate(400), AGX_FORMAT_I32, 1, 0,
                    false);
   agx_stop(&bld);

   agx_compute_liveness(b->shader);
   ASSERT_TRUE(agx_remat_high_pressure_chains(b->shader));

   unsigned mov_imms_in_b2 = 0;
   agx_instr *cloned_fcmpsel = NULL;
   agx_foreach_instr_in_block(b2, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         mov_imms_in_b2++;
      if (I->op == AGX_OPCODE_FCMPSEL)
         cloned_fcmpsel = I;
   }

   ASSERT_NE(cloned_fcmpsel, nullptr);
   EXPECT_EQ(mov_imms_in_b2, 1u);
   EXPECT_NE(cloned_fcmpsel->src[0].value, c.value);
   EXPECT_EQ(cloned_fcmpsel->src[0].value, cloned_fcmpsel->src[2].value);
   EXPECT_EQ(cloned_fcmpsel->src[1].value, cloned_fcmpsel->src[3].value);
   ralloc_free(mem);
}

TEST(M5CopySchedule, Agx3bComputeSplitRematAndTrialCoalesce)
{
   for (bool split_remat : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->compute_split_remat = split_remat;
      struct agx_shader_info info = {};
      b->shader->out = &info;

      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      vec.kill = true;
      agx_instr *split = agx_split(b, 2, vec);
      EXPECT_EQ(agx_trial_coalesces_split(b->shader, split), split_remat);
      ralloc_free(mem);
   }

   for (bool split_remat : {false, true}) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->compute_split_remat = split_remat;
      struct agx_shader_info info = {};
      b->shader->out = &info;

      agx_block *b0 = agx_start_block(b->shader);
      agx_block *b1 = agx_test_block(b->shader);
      agx_block_add_successor(b0, b1);

      agx_builder bld = agx_init_builder(b->shader, agx_after_block(b0));
      agx_index base = agx_preload(&bld, agx_register(0, AGX_SIZE_64));
      agx_index packed = agx_preload(&bld, agx_register(4, AGX_SIZE_32));
      agx_index lo = agx_temp(b->shader, AGX_SIZE_32);
      agx_index hi = agx_temp(b->shader, AGX_SIZE_32);
      agx_bfeil_to(&bld, lo, agx_immediate(0), packed, agx_immediate(0), 0);
      agx_bfeil_to(&bld, hi, agx_immediate(0), packed, agx_immediate(8), 0);
      agx_index c0 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col0 = agx_collect_to(&bld, c0, 2);
      col0->src[0] = lo;
      col0->src[1] = hi;
      agx_device_store(&bld, c0, base, agx_immediate(0), AGX_FORMAT_I32, 0x3, 0,
                       false);

      bld = agx_init_builder(b->shader, agx_after_block(b1));
      agx_index c1 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col1 = agx_collect_to(&bld, c1, 2);
      col1->src[0] = lo;
      col1->src[1] = hi;
      agx_device_store(&bld, c1, base, agx_immediate(16), AGX_FORMAT_I32, 0x3, 0,
                       false);
      agx_stop(&bld);

      agx_compute_liveness(b->shader);
      EXPECT_EQ(agx_remat_high_pressure_chains(b->shader), split_remat);
      unsigned bfeils_in_b1 = 0;
      agx_foreach_instr_in_block(b1, I) {
         if (I->op == AGX_OPCODE_BFEIL)
            bfeils_in_b1++;
      }
      EXPECT_EQ(bfeils_in_b1, split_remat ? 2u : 0u);
      ralloc_free(mem);
   }
}
