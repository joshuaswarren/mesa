/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "compiler/nir/nir_builder.h"
#include "agx_nir.h"
}
#include <vector>

static bool
compile_mrt(unsigned shape, unsigned targets)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "reconverged MRT tail");
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.fs.nr_samples = 1;
   nir_def *input = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *value = input;
   if (shape == 1) {
      nir_push_if(&b, nir_ilt_imm(&b, input, 8));
      nir_def *a = input;
      for (unsigned i = 0; i < 8; ++i)
         a = nir_fadd(&b, a,
                      agx_test_load_global_constant(
                         &b, 1, 32, nir_imm_int64(&b, 0x10000 + 4 * i), 4,
                         (gl_access_qualifier)0));
      nir_push_else(&b, NULL);
      nir_def *z = input;
      for (unsigned i = 0; i < 8; ++i)
         z = nir_fmul(&b, z,
                      agx_test_load_global_constant(
                         &b, 1, 32, nir_imm_int64(&b, 0x20000 + 4 * i), 4,
                         (gl_access_qualifier)0));
      nir_pop_if(&b, NULL);
      value = nir_if_phi(&b, a, z);
   } else if (shape == 2) {
      nir_variable *counter =
         nir_local_variable_create(b.impl, glsl_uint_type(), "counter");
      nir_variable *sum =
         nir_local_variable_create(b.impl, glsl_float_type(), "sum");
      nir_store_var(&b, counter, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, sum, nir_imm_float(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, counter);
      nir_push_if(&b, nir_uge(&b, i, input));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_def *addr =
         nir_iadd_imm(&b, nir_u2u64(&b, nir_ishl_imm(&b, i, 2)), 0x10000);
      nir_def *v = agx_test_load_global_constant(&b, 1, 32, addr, 4,
                                                 (gl_access_qualifier)0);
      nir_store_var(&b, sum, nir_fadd(&b, nir_load_var(&b, sum), v), 1);
      nir_store_var(&b, counter, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, NULL);
      value = nir_load_var(&b, sum);
   }
   for (unsigned i = 0; i < targets; ++i) {
      nir_def *v = nir_f2f16(&b, value);
      agx_test_store_local_pixel_agx(
         &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
         nir_undef(&b, 2, 16), int(8 * i), 0xf, PIPE_FORMAT_R16_FLOAT);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
      BITSET_SET(key.g17p_tile_partitions, 8 * i);
   }
   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   bool ok = agx_compile_shader_nir(b.shader, &key, &part);
   free(part.binary);
   return ok;
}

TEST(MRTTerminalTail, ExistingStraightLine)
{
   for (unsigned n : {2u, 4u, 8u})
      EXPECT_TRUE(compile_mrt(0, n));
}
TEST(MRTTerminalTail, ReconvergedBranch)
{
   for (unsigned n : {2u, 4u, 8u})
      EXPECT_TRUE(compile_mrt(1, n));
}
TEST(MRTTerminalTail, ReconvergedLoop)
{
   for (unsigned n : {2u, 4u, 8u})
      EXPECT_TRUE(compile_mrt(2, n));
}

/* These test only the shared eligibility proof, not packing instruction fields.
 */
struct TailFixture {
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_context *ctx = b->shader;
   agx_shader_key key = {};
   agx_block *prefix = list_first_entry(&ctx->blocks, agx_block, link);
   agx_block *tail = agx_test_block(ctx);
   TailFixture()
   {
      nir_builder nb = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "tail proof");
      ctx->nir = nb.shader;
      nir_index_blocks(nb.impl);
      ctx->indexed_nir_blocks =
         rzalloc_array(ctx, agx_block *, nb.impl->num_blocks);
      ctx->indexed_nir_blocks[nir_impl_last_block(nb.impl)->index] = tail;
      ctx->stage = MESA_SHADER_FRAGMENT;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.fs.nr_samples = 1;
      ctx->key = &key;
      prefix->successors[0] = tail;
      op(prefix, AGX_OPCODE_DEVICE_LOAD);
      op(tail, AGX_OPCODE_WAIT_PIX)->writeout = 12;
      op(tail, AGX_OPCODE_ST_TILE);
      op(tail, AGX_OPCODE_STOP);
   }
   agx_instr *op(agx_block *block, enum agx_opcode opcode)
   {
      b->cursor = agx_after_block(block);
      agx_instr *i = agx_alloc_instr(b, opcode, 0, 0);
      agx_builder_insert(&b->cursor, i);
      return i;
   }
   agx_instr *before_stop(enum agx_opcode opcode)
   {
      b->cursor = agx_before_instr(
         list_last_entry(&tail->instructions, agx_instr, link));
      agx_instr *i = agx_alloc_instr(b, opcode, 0, 0);
      agx_builder_insert(&b->cursor, i);
      return i;
   }
   ~TailFixture()
   {
      ralloc_free(ctx->nir);
      ralloc_free(mem);
   }
};
TEST(MRTTerminalTail, DemotionPrefixRetainsTheReconvergedColourTail)
{
   TailFixture f;
   f.op(f.prefix, AGX_OPCODE_SAMPLE_MASK_AGX3);
   EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
}

TEST(MRTTerminalTail, ScalarTexturePublicationPrefixRetainsTail)
{
   {
      TailFixture f;
      f.op(f.prefix, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
   }
   {
      TailFixture f;
      f.before_stop(AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
}

TEST(MRTTerminalTail, MonolithicMrtTileStoreBankMatchesProtocol)
{
   for (unsigned targets : {2u, 3u, 4u, 5u, 6u, 8u}) {
      SCOPED_TRACE(targets);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.fs.nr_samples = 1;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      for (unsigned rt = 0; rt < targets; ++rt) {
         agx_index value = agx_register(0, AGX_SIZE_16);
         value.channels_m1 = 3;
         agx_st_tile(b, value, agx_immediate(0xff), agx_null(), AGX_FORMAT_F16,
                     0xf, 8 * rt, false, rt);
      }
      EXPECT_EQ(agx3_tile_store_bank(b->shader),
                targets <= 2 ? 16u : targets <= 4 ? 32u : 64u);
      key.no_stop = true;
      EXPECT_EQ(agx3_tile_store_bank(b->shader), 16u);
      ralloc_free(mem);
   }
}

TEST(MRTTerminalTail, MonolithicMultiBlockScalarTexturePublicationCompiles)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "monolithic 5-MRT scalar tex");
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.has_scratch = true;
   key.reserved_preamble = 8;
   key.fs.nr_samples = 1;

   nir_def *u = agx_test_load_preamble(&b, 1, 32, 4);
   nir_def *v = agx_test_load_preamble(&b, 1, 32, 6);
   nir_def *cond = nir_flt_imm(&b, u, 0.5f);

   nir_push_if(&b, cond);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u, v));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_def *t0 = &tex->def;
   nir_push_else(&b, NULL);
   nir_def *t1 = nir_vec4(&b, u, v, nir_fadd(&b, u, v), nir_fmul(&b, u, v));
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, t0, t1);

   for (unsigned rt = 0; rt < 5; ++rt) {
      nir_def *scaled = nir_fmul_imm(&b, res, 1.0f + 0.1f * rt);
      nir_def *packed = nir_f2f16(&b, scaled);
      agx_test_store_local_pixel_agx(
         &b, packed, nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
         int(8 * rt), 0xf, PIPE_FORMAT_R16_FLOAT);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      BITSET_SET(key.g17p_tile_partitions, 8 * rt);
   }
   NIR_PASS(_, b.shader, agx_nir_lower_texture);
   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(MRTTerminalTail, MonolithicSpillingSixMrtCompiles)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "monolithic spilling 6-MRT");
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.has_scratch = true;
   key.reserved_preamble = 8;
   key.fs.nr_samples = 1;

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 4);
   /* Build 5 non-rematerializable MRT payloads, then a forward-dependent
    * chain of 40 vec4 values consumed in reverse order. Peak live pressure at
    * the chain midpoint exceeds 320 halves regardless of scheduling, forcing
    * RA to spill the earlier MRT payloads and reload them at the terminal
    * ST_TILE sequence without breaking the contiguous store run. */
   nir_def *chain = nir_load_global(&b, 4, 32, base, .align_mul = 16);
   nir_def *rt_vals[6];
   for (unsigned rt = 0; rt < 5; ++rt) {
      nir_def *addr = nir_iadd_imm(&b, base, 16 * (rt + 1));
      nir_def *v = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
      chain = nir_ffma(&b, chain, v, nir_imm_float(&b, 1.0f + 0.1f * rt));
      rt_vals[rt] = rt < 4 ? chain : nir_f2f16(&b, chain);
   }

   constexpr unsigned N = 40;
   nir_def *live[N];
   for (unsigned i = 0; i < N; ++i) {
      nir_def *addr = nir_iadd_imm(&b, base, 256 + 16 * i);
      nir_def *v = nir_load_global(&b, 4, 32, addr, .align_mul = 16);
      chain = nir_ffma(&b, chain, v, nir_imm_float(&b, 0.25f * (i + 1)));
      live[i] = chain;
   }

   nir_def *acc = live[N - 1];
   for (int i = int(N) - 2; i >= 0; --i)
      acc = nir_ffma(&b, acc, live[i], nir_imm_float(&b, 0.5f));
   rt_vals[5] = nir_f2f16(&b, acc);

   for (unsigned rt = 0; rt < 6; ++rt) {
      enum pipe_format fmt =
         rt < 4 ? PIPE_FORMAT_R8_UNORM : PIPE_FORMAT_R16_FLOAT;
      unsigned offset = rt < 4 ? 4 * rt : 16 + 8 * (rt - 4);
      agx_test_store_local_pixel_agx(
         &b, rt_vals[rt], nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
         int(offset), 0xf, fmt);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      BITSET_SET(key.g17p_tile_partitions, offset);
   }

   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.scratch_size, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(MRTTerminalTail, EligibilityRejectsUnprovenPrefixOrExit)
{
   {
      TailFixture f;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
   }
   for (enum agx_opcode op :
        {AGX_OPCODE_ST_TILE, AGX_OPCODE_LD_TILE, AGX_OPCODE_WAIT_PIX,
         AGX_OPCODE_SIGNAL_PIX, AGX_OPCODE_STOP, AGX_OPCODE_DEVICE_STORE,
         AGX_OPCODE_ATOMIC, AGX_OPCODE_LOCAL_ATOMIC, AGX_OPCODE_TRAP,
         AGX_OPCODE_MEMORY_BARRIER, AGX_OPCODE_ZS_EMIT_AGX3}) {
      SCOPED_TRACE(op);
      TailFixture f;
      f.op(f.prefix, op);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   for (enum agx_opcode op : {AGX_OPCODE_ATOMIC, AGX_OPCODE_LOCAL_ATOMIC}) {
      TailFixture f;
      f.b->cursor = agx_after_block(f.prefix);
      agx_instr *i = agx_alloc_instr(f.b, op, 1, 3);
      i->dest[0] = agx_register(0, AGX_SIZE_32);
      agx_builder_insert(&f.b->cursor, i);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   for (enum agx_opcode op :
        {AGX_OPCODE_ZS_EMIT_AGX3, AGX_OPCODE_SAMPLE_MASK_AGX3,
         AGX_OPCODE_SIGNAL_PIX, AGX_OPCODE_DEVICE_STORE,
         AGX_OPCODE_MEMORY_BARRIER}) {
      TailFixture f;
      f.before_stop(op);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.before_stop(AGX_OPCODE_WAIT_PIX)->writeout = 1;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.prefix->successors[0] = nullptr;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.tail->successors[0] = f.prefix;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.ctx->indexed_nir_blocks[0] = f.prefix;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.key.fs.nr_samples = 4;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.key.no_stop = true;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      TailFixture f;
      f.op(f.tail, AGX_OPCODE_MOV);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
}

TEST(MRTTerminalTail, MultisampleEpilogCoverageReconvergesBeforeColour)
{
   for (unsigned samples : {2u, 4u}) {
      for (unsigned mode : {0u, 2u}) {
         TailFixture f;
         f.key.secondary = true;
         f.key.fs.nr_samples = samples;
         f.op(f.prefix, AGX_OPCODE_SAMPLE_MASK_AGX3)->imm = mode;
         EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
      }
      for (enum agx_opcode op :
           {AGX_OPCODE_ST_TILE, AGX_OPCODE_LD_TILE, AGX_OPCODE_WAIT_PIX,
            AGX_OPCODE_SIGNAL_PIX, AGX_OPCODE_ZS_EMIT_AGX3,
            AGX_OPCODE_DEVICE_STORE}) {
         TailFixture f;
         f.key.secondary = true;
         f.key.fs.nr_samples = samples;
         f.op(f.prefix, op);
         EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
      }
      TailFixture f;
      f.key.secondary = true;
      f.key.fs.nr_samples = samples;
      f.op(f.prefix, AGX_OPCODE_SAMPLE_MASK_AGX3)->imm = 3;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
}

static void
compile_multisample_preserved_targets(bool distinct_masks)
{
   for (unsigned samples : {2u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "masked MRT epilog");
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.secondary = true;
      key.g17p_emrt = true;
      key.fs.nr_samples = samples;
      nir_def *mask = agx_test_load_preamble(&b, 1, 16, 7);
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);
      nir_def *value = agx_test_load_preamble(&b, 4, 32, 8);
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *v = value;
         nir_def *target_mask = mask;
         if (distinct_masks) {
            target_mask = nir_iand(
               &b, mask, agx_test_load_preamble(&b, 1, 16, 32 + i));
         }
         if (i) {
            v = nir_load_local_pixel_agx(&b, 4, 32, target_mask);
            nir_intrinsic_instr *load = nir_def_as_intrinsic(v);
            nir_intrinsic_set_base(load, 8 * i);
            nir_intrinsic_set_format(load, PIPE_FORMAT_R16_UNORM);
            nir_intrinsic_set_target(load, i);
         }
         agx_test_store_local_pixel_agx(
            &b, v, target_mask, nir_undef(&b, 2, 16), 8 * i, 0xf,
            PIPE_FORMAT_R16_UNORM);
         BITSET_SET(key.g17p_tile_partitions, 8 * i);
         b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
      }
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(MRTTerminalTail, MultisampleEpilogOrdersPreservedTargets)
{
   compile_multisample_preserved_targets(false);
}

TEST(MRTTerminalTail, MultisampleEpilogOrdersDistinctMaskDependencies)
{
   /* Each tile load has a separate mask expression. CSE of repeated uniform
    * copies alone cannot make these definitions dominate the reordered loads.
    */
   compile_multisample_preserved_targets(true);
}

TEST(MRTTerminalTail, MultisampleEpilogStoresEachSampleAfterCoverage)
{
   for (unsigned samples : {2u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sample mask epilog");
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.secondary = true;
      key.fs.nr_samples = samples;
      nir_def *mask = agx_test_load_preamble(&b, 1, 16, 7);
      nir_sample_mask_agx(&b, nir_imm_intN_t(&b, 0xff, 16), mask);
      for (unsigned i = 0; i < samples; ++i) {
         nir_def *value = agx_test_load_preamble(&b, 4, 32, 8 + 8 * i);
         agx_test_store_local_pixel_agx(
            &b, value, nir_iand_imm(&b, mask, 1u << i),
            nir_undef(&b, 2, 16), 0, 0xf, PIPE_FORMAT_R8_UNORM);
      }
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(MRTTerminalTail, SparseMultisampleBlendGroups)
{
   for (unsigned enabled = 1; enabled < 16; ++enabled) {
      SCOPED_TRACE(enabled);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sparse MSAA blend");
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.secondary = true;
      key.fs.nr_samples = 4;
      nir_def *coverage = agx_test_load_preamble(&b, 1, 16, 7);
      for (unsigned sample = 0; sample < 4; ++sample) {
         if (!(enabled & (1u << sample)))
            continue;
         nir_def *mask = nir_iand_imm(&b, coverage, 1u << sample);
         for (unsigned rt = 0; rt < 4; ++rt) {
            nir_def *v = nir_load_local_pixel_agx(&b, 4, 32, mask);
            nir_intrinsic_instr *load = nir_def_as_intrinsic(v);
            nir_intrinsic_set_base(load, 4 * rt);
            nir_intrinsic_set_format(load, PIPE_FORMAT_R8_UNORM);
            nir_intrinsic_set_target(load, rt);
            v = nir_fadd(&b, v, agx_test_load_preamble(&b, 4, 32, 8 + 8 * rt));
            agx_test_store_local_pixel_agx(
               &b, v, mask, nir_undef(&b, 2, 16), 4 * rt, 0xf,
               PIPE_FORMAT_R8_UNORM);
            BITSET_SET(key.g17p_tile_partitions, 4 * rt);
            b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
         }
      }
      agx_preprocess_nir(b.shader);
      agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(MRTTerminalTail, SpillingPrefixRetainsReconvergedColourTail)
{
   {
      TailFixture f;
      f.op(f.prefix, AGX_OPCODE_STACK_STORE);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
   }
   {
      TailFixture f;
      f.before_stop(AGX_OPCODE_STACK_STORE);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }

   /* End-to-end spilling multi-block MRT fragment shader on AGX3B. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "spilling 5-MRT");
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.fs.nr_samples = 1;
   key.has_scratch = true;
   key.max_scratch_B = 4096;

   nir_def *base = agx_test_load_preamble(&b, 1, 64, 8);
   nir_def *cond = nir_ilt_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 8);
   nir_def *vals[130];
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i) {
      nir_def *ld = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, base, 4 * i));
      vals[i] = nir_fcos(&b, ld);
   }

   nir_push_if(&b, cond);
   nir_def *t_sum = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i)
      t_sum = nir_fadd(&b, t_sum, vals[i]);
   nir_push_else(&b, NULL);
   nir_def *f_sum = nir_imm_float(&b, 1.0f);
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i)
      f_sum = nir_fmul(&b, f_sum, vals[i]);
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, t_sum, f_sum);
   for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i)
      res = nir_fadd(&b, res, vals[i]);
   for (unsigned i = 0; i < 4; ++i) {
      nir_def *v = nir_fadd_imm(&b, res, (float)i);
      agx_test_store_local_pixel_agx(
         &b, nir_vec4(&b, v, v, v, v), nir_imm_intN_t(&b, 0xff, 16),
         nir_undef(&b, 2, 16), int(4 * i), 0xf, PIPE_FORMAT_R8_UNORM);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
      BITSET_SET(key.g17p_tile_partitions, 4 * i);
   }
   {
      nir_def *v = nir_f2f16(&b, nir_fadd_imm(&b, res, 4.0f));
      agx_test_store_local_pixel_agx(
         &b, nir_vec2(&b, v, v), nir_imm_intN_t(&b, 0xff, 16),
         nir_undef(&b, 2, 16), 16, 0x3, PIPE_FORMAT_R16_FLOAT);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA4);
      BITSET_SET(key.g17p_tile_partitions, 16);
   }

   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_GT(part.info.stats.spills, 0u);
   free(part.binary);
   ralloc_free(b.shader);
}

TEST(MRTTerminalTail, EarlyDepthTransactionInEntryBlock)
{
   {
      TailFixture f;
      f.op(f.prefix, AGX_OPCODE_WAIT_PIX)->writeout = 1;
      f.op(f.prefix, AGX_OPCODE_ZS_EMIT_AGX3)->zs = 1;
      f.op(f.prefix, AGX_OPCODE_SIGNAL_PIX)->writeout = 1;
      f.op(f.prefix, AGX_OPCODE_DEVICE_STORE);
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), f.tail);
   }
   {
      /* Incomplete depth transaction (missing SIGNAL_PIX) must be rejected. */
      TailFixture f;
      f.op(f.prefix, AGX_OPCODE_WAIT_PIX)->writeout = 1;
      f.op(f.prefix, AGX_OPCODE_ZS_EMIT_AGX3)->zs = 1;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }
   {
      /* Stencil or combined Z+S in prefix must be rejected. */
      TailFixture f;
      f.op(f.prefix, AGX_OPCODE_WAIT_PIX)->writeout = 1;
      f.op(f.prefix, AGX_OPCODE_ZS_EMIT_AGX3)->zs = 3;
      f.op(f.prefix, AGX_OPCODE_SIGNAL_PIX)->writeout = 1;
      EXPECT_EQ(agx_reconverged_mrt_tail(f.ctx), nullptr);
   }

   /* End-to-end G17P multi-block 6-MRT fragment with early store_zs_agx +
    * conditional global store in the body + 6 tile stores in the tail. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "early-zs 6-MRT");
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 8;
   key.fs.nr_samples = 1;

   nir_def *depth = agx_test_load_preamble(&b, 1, 32, 0);
   nir_def *cond = nir_ilt_imm(&b, agx_test_load_preamble(&b, 1, 32, 4), 8);
   nir_def *addr = agx_test_load_preamble(&b, 1, 64, 8);
   nir_store_zs_agx(&b, nir_imm_intN_t(&b, 0xff, 16), depth,
                    nir_undef(&b, 1, 16), .base = 1);
   b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);

   nir_push_if(&b, cond);
   nir_store_global(&b, depth, addr, .write_mask = 1);
   nir_push_else(&b, NULL);
   nir_def *alt = nir_fadd_imm(&b, depth, 0.25f);
   nir_pop_if(&b, NULL);
   nir_def *res = nir_if_phi(&b, depth, alt);

   for (unsigned rt = 0; rt < 6; ++rt) {
      enum pipe_format fmt =
         rt < 4 ? PIPE_FORMAT_R8_UNORM : PIPE_FORMAT_R16_FLOAT;
      unsigned offset = rt < 4 ? 4 * rt : 16 + 8 * (rt - 4);
      nir_def *v = nir_fadd_imm(&b, res, (float)rt);
      nir_def *val = rt < 4
         ? nir_vec4(&b, v, v, v, v)
         : nir_vec4(&b, nir_f2f16(&b, v), nir_f2f16(&b, v),
                    nir_f2f16(&b, v), nir_f2f16(&b, v));
      agx_test_store_local_pixel_agx(
         &b, val, nir_imm_intN_t(&b, 0xff, 16), nir_undef(&b, 2, 16),
         int(offset), 0xf, fmt);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
      BITSET_SET(key.g17p_tile_partitions, offset);
   }

   agx_preprocess_nir(b.shader);
   agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   EXPECT_TRUE(part.info.agx3_colour_link.entry_emitted);
   free(part.binary);
   ralloc_free(b.shader);
}
