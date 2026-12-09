/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
}

TEST(PreambleTexturePolicy, M5KeepsTextureAndConsumersInMain)
{
   for (bool m5 : {false, true}) {
      for (bool dependent : {false, true}) {
         SCOPED_TRACE(m5);
         SCOPED_TRACE(dependent);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "texture preamble policy");
         b.shader->info.num_textures = 1;
         nir_def *address = agx_test_load_preamble(&b, 1, 64, 0);
         nir_def *other = agx_test_load_global_constant(
            &b, 1, 32, nir_iadd_imm(&b, address, 16), 4,
            (gl_access_qualifier)0);

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                          nir_imm_ivec2(&b, 0, 0));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_def *value = dependent ? nir_fmul_imm(&b, &tex->def, 2.0)
                                    : &tex->def;
         nir_intrinsic_instr *store = nir_store_global(&b, value, address);
         nir_intrinsic_set_align(store, 4, 0);
         store = nir_store_global(&b, other, nir_iadd_imm(&b, address, 64));
         nir_intrinsic_set_align(store, 4, 0);
         nir_validate_shader(b.shader, "before texture preamble policy");

         unsigned sizes[] = {4, 1000, 1000};
         EXPECT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, m5, NULL));
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "after texture preamble policy");

         unsigned main_tex = 0, preamble_tex = 0, preamble_loads = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_tex) {
                     if (impl->function->is_preamble)
                        preamble_tex++;
                     else
                        main_tex++;
                  }
                  if (impl->function->is_preamble &&
                      instr->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(instr)->intrinsic ==
                         nir_intrinsic_load_global_constant)
                     preamble_loads++;
               }
            }
         }
         EXPECT_EQ(main_tex, m5 ? 1u : 0u);
         EXPECT_EQ(preamble_tex, m5 ? 0u : 1u);
         EXPECT_EQ(preamble_loads, 1u);
         ralloc_free(b.shader);
      }
   }
}

/* A device load reads its base from the same low uniforms a sample reads its
 * handles from, so on G17P a base exported above them moves down. */
TEST(PreambleHandlePlacement, LoadBasesMoveBelowTheHandleLimit)
{
   for (bool load_bases : {false, true}) {
      SCOPED_TRACE(load_bases);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "load base placement");
      nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *base = agx_test_load_global_constant(&b, 1, 64, table, 8,
                                                    (gl_access_qualifier)0);
      /* A per-thread index keeps the load itself in the main program. */
      nir_def *value = nir_load_constant_agx(
         &b, 1, 32, base, nir_load_local_invocation_index(&b),
         .access = ACCESS_CAN_REORDER, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_intrinsic_instr *store = nir_store_global(&b, value, table);
      nir_intrinsic_set_align(store, 4, 0);

      unsigned sizes[] = {300, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, false, NULL));
      nir_opt_dce(b.shader);

      unsigned allocated = sizes[0];
      EXPECT_EQ(agx_nir_place_preamble_handles_low(b.shader, 8, allocated,
                                                   &allocated, load_bases,
                                                   false, false, false, false),
                load_bases);
      nir_validate_shader(b.shader, "after load base placement");

      int read = -1;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_load_constant_agx)
               continue;
            nir_intrinsic_instr *base_load = nir_src_as_intrinsic(
               nir_instr_as_intrinsic(instr)->src[0]);
            ASSERT_NE(base_load, nullptr);
            ASSERT_EQ(base_load->intrinsic, nir_intrinsic_load_preamble);
            read = nir_intrinsic_base(base_load);
         }
      }
      if (load_bases) {
         EXPECT_EQ(read, 8);
      } else {
         EXPECT_EQ(read, 300);
      }
      ralloc_free(b.shader);
   }
}

TEST(PreambleTexturePolicy, AGX3CAvoidsZeroHiPackWhenPartnerIsDivergent)
{
   for (bool divergent_partner : {false, true}) {
      SCOPED_TRACE(divergent_partner);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zero hi pack policy");
      b.shader->info.num_textures = 1;
      nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
      nir_def *smp_lo = nir_load_constant_agx(
         &b, 1, 32, table, nir_imm_int(&b, 0),
         .access = ACCESS_CAN_REORDER, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *smp = nir_pack_64_2x32_split(&b, smp_lo, nir_imm_int(&b, 0));

      nir_def *tex_idx = divergent_partner ? nir_load_local_invocation_index(&b)
                                           : nir_imm_int(&b, 1);
      nir_def *tex_lo = nir_load_constant_agx(
         &b, 1, 32, table, tex_idx,
         .access = ACCESS_CAN_REORDER, .base = 2,
         .format = PIPE_FORMAT_R32_UINT);
      nir_def *tex_h = nir_pack_64_2x32_split(&b, tex_lo, nir_imm_int(&b, 0));

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, 0.5f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, tex_h);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_intrinsic_instr *store = nir_store_global(&b, &tex->def, table);
      nir_intrinsic_set_align(store, 4, 0);

      unsigned sizes[] = {8, 1000, 1000};
      ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, NULL));
      nir_opt_dce(b.shader);
      nir_validate_shader(b.shader, "after zero-hi pack policy");

      unsigned store32 = 0, store64 = 0;
      nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_preamble)
               continue;
            if (intr->src[0].ssa->bit_size == 32)
               store32++;
            else if (intr->src[0].ssa->bit_size == 64)
               store64++;
         }
      }
      if (divergent_partner) {
         EXPECT_EQ(store32, 1u);
         EXPECT_EQ(store64, 0u);
         EXPECT_EQ(sizes[0], 10u);
      } else {
         EXPECT_EQ(store64, 2u);
         EXPECT_EQ(sizes[0], 16u);
      }
      ralloc_free(b.shader);
   }
}

TEST(PreambleHandlePlacement, AGX3CShrinksHighFileZeroHiPreambleExports)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shrink high zero-hi");
   nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lo = nir_load_constant_agx(
      &b, 1, 32, table, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_REORDER, .base = 2,
      .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_intrinsic_instr *store = nir_store_global(&b, &tex->def, table);
   nir_intrinsic_set_align(store, 4, 0);

   /* Start above AGX3_FLAG_LOW_FILE_END (256) so the export lands in the high file. */
   unsigned sizes[] = {260, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, NULL));
   nir_opt_dce(b.shader);
   unsigned allocated = sizes[0];
   ASSERT_EQ(allocated, 264u);

   EXPECT_TRUE(agx_nir_shrink_high_zero_hi_preamble_exports(
      b.shader, 8, allocated, &allocated));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after shrink high zero-hi");
   EXPECT_EQ(allocated, 258u);
   ralloc_free(b.shader);
}

TEST(PreambleHandlePlacement,
     AGX3CPreservesHighFileZeroHiExportWithPartialOffsetLoad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "preserve partial offset load");
   nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lo = nir_load_constant_agx(
      &b, 1, 32, table, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_REORDER, .base = 2,
      .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_intrinsic_instr *store = nir_store_global(&b, &tex->def, table);
   nir_intrinsic_set_align(store, 4, 0);

   unsigned sizes[] = {260, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, NULL));
   nir_opt_dce(b.shader);
   unsigned allocated = sizes[0];
   ASSERT_EQ(allocated, 264u);

   /* Add a live 32-bit load reading the high half (262) of the 64-bit export at 260. */
   nir_function_impl *main = nir_shader_get_entrypoint(b.shader);
   nir_builder mb = nir_builder_at(nir_after_impl(main));
   nir_def *mb_table = agx_test_load_preamble(&mb, 1, 64, 0);
   nir_def *hi32 = agx_test_load_preamble(&mb, 1, 32, 262);
   nir_intrinsic_instr *hi_store =
      nir_store_global(&mb, hi32, nir_iadd_imm(&mb, mb_table, 64));
   nir_intrinsic_set_align(hi_store, 4, 0);
   nir_validate_shader(b.shader, "before partial offset shrink check");

   EXPECT_FALSE(agx_nir_shrink_high_zero_hi_preamble_exports(
      b.shader, 8, allocated, &allocated));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after partial offset shrink check");
   EXPECT_EQ(allocated, 264u);

   unsigned store64_at_260 = 0, load32_at_262 = 0;
   nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_base(intr) == 260 &&
             intr->src[0].ssa->num_components == 1 &&
             intr->src[0].ssa->bit_size == 64) {
            store64_at_260++;
         }
      }
   }
   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_preamble &&
             nir_intrinsic_base(intr) == 262 &&
             intr->def.num_components == 1 &&
             intr->def.bit_size == 32) {
            load32_at_262++;
         }
      }
   }
   EXPECT_EQ(store64_at_260, 1u);
   EXPECT_EQ(load32_at_262, 1u);
   ralloc_free(b.shader);
}

TEST(PreambleHandlePlacement,
     AGX3CPreservesHighFileZeroHiExportWithVec2x32Load)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "preserve vec2x32 load");
   nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lo = nir_load_constant_agx(
      &b, 1, 32, table, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_REORDER, .base = 2,
      .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_intrinsic_instr *store = nir_store_global(&b, &tex->def, table);
   nir_intrinsic_set_align(store, 4, 0);

   unsigned sizes[] = {260, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, NULL));
   nir_opt_dce(b.shader);
   unsigned allocated = sizes[0];
   ASSERT_EQ(allocated, 264u);

   /* Add a live 2x32 load spanning the same 4 halves [260, 264). */
   nir_function_impl *main = nir_shader_get_entrypoint(b.shader);
   nir_builder mb = nir_builder_at(nir_after_impl(main));
   nir_def *mb_table = agx_test_load_preamble(&mb, 1, 64, 0);
   nir_def *vec = agx_test_load_preamble(&mb, 2, 32, 260);
   nir_intrinsic_instr *vec_store =
      nir_store_global(&mb, vec, nir_iadd_imm(&mb, mb_table, 64));
   nir_intrinsic_set_align(vec_store, 4, 0);
   nir_validate_shader(b.shader, "before vec2x32 shrink check");

   EXPECT_FALSE(agx_nir_shrink_high_zero_hi_preamble_exports(
      b.shader, 8, allocated, &allocated));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after vec2x32 shrink check");
   EXPECT_EQ(allocated, 264u);

   unsigned store64_at_260 = 0, load2x32_at_260 = 0;
   nir_foreach_block(block, nir_shader_get_preamble(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_preamble &&
             nir_intrinsic_base(intr) == 260 &&
             intr->src[0].ssa->num_components == 1 &&
             intr->src[0].ssa->bit_size == 64) {
            store64_at_260++;
         }
      }
   }
   nir_foreach_block(block, main) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_preamble &&
             nir_intrinsic_base(intr) == 260 &&
             intr->def.num_components == 2 &&
             intr->def.bit_size == 32) {
            load2x32_at_260++;
         }
      }
   }
   EXPECT_EQ(store64_at_260, 1u);
   EXPECT_EQ(load2x32_at_260, 1u);
   ralloc_free(b.shader);
}

TEST(PreambleHandlePlacement,
     AGX3CPreservesHighFileZeroHiExportWithPreambleLoad)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "preserve preamble read");
   nir_def *table = agx_test_load_preamble(&b, 1, 64, 0);
   nir_def *lo = nir_load_constant_agx(
      &b, 1, 32, table, nir_imm_int(&b, 0),
      .access = ACCESS_CAN_REORDER, .base = 2,
      .format = PIPE_FORMAT_R32_UINT);
   nir_def *handle = nir_pack_64_2x32_split(&b, lo, nir_imm_int(&b, 0));

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_ivec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_intrinsic_instr *store = nir_store_global(&b, &tex->def, table);
   nir_intrinsic_set_align(store, 4, 0);

   unsigned sizes[] = {260, 1000, 1000};
   ASSERT_TRUE(agx_nir_opt_preamble(b.shader, sizes, true, true, NULL));
   nir_opt_dce(b.shader);
   unsigned allocated = sizes[0];
   ASSERT_EQ(allocated, 264u);

   /* Add a 1x64 load inside the preamble itself (outside main). */
   nir_function_impl *pre = nir_shader_get_preamble(b.shader);
   nir_builder pb = nir_builder_at(nir_after_impl(pre));
   nir_def *pre_table = agx_test_load_preamble(&pb, 1, 64, 0);
   nir_def *pre_read = agx_test_load_preamble(&pb, 1, 64, 260);
   nir_intrinsic_instr *pre_store =
      nir_store_global(&pb, pre_read, nir_iadd_imm(&pb, pre_table, 64));
   nir_intrinsic_set_align(pre_store, 8, 0);
   nir_validate_shader(b.shader, "before preamble-read shrink check");

   EXPECT_FALSE(agx_nir_shrink_high_zero_hi_preamble_exports(
      b.shader, 8, allocated, &allocated));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after preamble-read shrink check");
   EXPECT_EQ(allocated, 264u);
   ralloc_free(b.shader);
}
