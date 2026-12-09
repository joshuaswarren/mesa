/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */
#include <gtest/gtest.h>
#include "agx_test.h"
#include "compiler/nir/nir_builder.h"
extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
}

static unsigned
count_alu(nir_shader *s, nir_op op)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               n++;
         }
      }
   }
   return n;
}

static void
expect_bfdot_compiles(enum agx_chip chip, enum agx_isa_encoding encoding)
{
   for (unsigned comps : {2u, 3u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bfdot-compile");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *idx = nir_u2u64(&b, nir_load_local_invocation_index(&b));
      nir_def *src_a = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 0),
                                nir_imul_imm(&b, idx, comps * 2));
      nir_def *src_c = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 4),
                                nir_imul_imm(&b, idx, comps * 2));
      nir_def *dst = nir_iadd(&b, nir_load_preamble(&b, 1, 64, .base = 8),
                              nir_imul_imm(&b, idx, 2));
      nir_def *a = nir_load_global(&b, comps, 16, src_a, .align_mul = 2);
      nir_def *c = nir_load_global(&b, comps, 16, src_c, .align_mul = 2);
      nir_def *dot = nir_bfdot(&b, a, c);
      nir_store_global(&b, dot, dst, .align_mul = 2);

      if (encoding == AGX_ISA_ENCODING_AGX2)
         agx_preprocess_nir(b.shader);
      else if (encoding == AGX_ISA_ENCODING_AGX3C)
         agx_preprocess_nir_m5(b.shader);
      else
         agx_preprocess_nir_native(b.shader, chip);

      struct agx_shader_key key = {};
      key.dev.encoding = encoding;
      key.dev.chip = chip;
      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_NE(part.binary, nullptr);
      EXPECT_GT(part.info.binary_size, 0u);
      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(BFloat16Dot, LowerBfdotWidths)
{
   for (unsigned comps : {2u, 3u, 4u}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bfdot-lower");
      nir_def *a = nir_load_push_constant(&b, comps, 16, nir_imm_int(&b, 0),
                                          .range = comps * 2);
      nir_def *c = nir_load_push_constant(&b, comps, 16, nir_imm_int(&b, 16),
                                          .range = comps * 2);
      nir_def *dot = nir_bfdot(&b, a, c);
      nir_store_global(&b, dot, nir_imm_int64(&b, 0), .align_mul = 2);

      ASSERT_TRUE(nir_lower_alu_to_scalar(b.shader, NULL, NULL));
      EXPECT_EQ(count_alu(b.shader, nir_op_bfmul), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_bffma), comps - 1);

      ASSERT_TRUE(agx_nir_lower_bf_alu(b.shader));
      EXPECT_EQ(count_alu(b.shader, nir_op_bfmul), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_bffma), 0u);
      EXPECT_EQ(count_alu(b.shader, nir_op_fmul), 1u);
      EXPECT_EQ(count_alu(b.shader, nir_op_ffma), comps - 1);
      EXPECT_EQ(count_alu(b.shader, nir_op_f2bf), comps);

      ASSERT_TRUE(agx_nir_lower_f2bf_rtne(b.shader));
      EXPECT_EQ(count_alu(b.shader, nir_op_f2bf), 0u);
      nir_validate_shader(b.shader, "bfdot-lower");
      ralloc_free(b.shader);
   }
}

TEST(BFloat16Dot, CompileAgx2)
{
   expect_bfdot_compiles(AGX_CHIP_G13G, AGX_ISA_ENCODING_AGX2);
}

TEST(BFloat16Dot, CompileAgx3B)
{
   expect_bfdot_compiles(AGX_CHIP_G16G, AGX_ISA_ENCODING_AGX3B);
}

TEST(BFloat16Dot, CompileAgx3C)
{
   expect_bfdot_compiles(AGX_CHIP_G17S, AGX_ISA_ENCODING_AGX3C);
}
