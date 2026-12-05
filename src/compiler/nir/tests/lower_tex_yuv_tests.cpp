/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "nir_test.h"

class nir_lower_tex_yuv_test : public nir_test {
protected:
   nir_lower_tex_yuv_test()
      : nir_test::nir_test("nir_lower_tex_yuv_test", MESA_SHADER_FRAGMENT)
   {
   }

   /* Lower a single external 2D Y/UV texture sample, substitute constant
    * UNORM plane samples (plane 0 = Y, plane 1 = UV), constant-fold, and
    * return the resulting RGBA float4. */
   void eval_y_uv(const nir_lower_tex_options &tex_opts,
                  float y_sample, float u_sample, float v_sample,
                  float out_rgba[4])
   {
      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_EXTERNAL;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(b, 0.5f, 0.5f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);

      nir_intrinsic_instr *store =
         nir_intrinsic_instr_create(b->shader, nir_intrinsic_store_output);
      store->num_components = 4;
      nir_intrinsic_set_write_mask(store, 0xf);
      nir_intrinsic_set_src_type(store, nir_type_float32);
      store->src[0] = nir_src_for_ssa(&tex->def);
      store->src[1] = nir_src_for_ssa(nir_imm_int(b, 0));
      nir_builder_instr_insert(b, &store->instr);

      ASSERT_TRUE(nir_lower_tex(b->shader, &tex_opts));
      nir_opt_dce(b->shader);
      nir_validate_shader(b->shader, "after nir_lower_tex");

      unsigned planes_found = 0;
      nir_foreach_block(block, b->impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *plane_tex = nir_instr_as_tex(instr);
            int plane_idx = nir_tex_instr_src_index(plane_tex, nir_tex_src_plane);
            ASSERT_GE(plane_idx, 0);
            unsigned plane = nir_src_as_uint(plane_tex->src[plane_idx].src);
            b->cursor = nir_before_instr(instr);
            nir_def *val = NULL;
            if (plane == 0) {
               val = nir_imm_vec4(b, y_sample, 0.0f, 0.0f, 1.0f);
            } else {
               ASSERT_EQ(plane, 1u);
               val = nir_imm_vec4(b, u_sample, v_sample, 0.0f, 1.0f);
            }
            nir_def_rewrite_uses(&plane_tex->def, val);
            nir_instr_remove(instr);
            planes_found |= 1u << plane;
         }
      }
      ASSERT_EQ(planes_found, 0x3u);

      while (nir_opt_constant_folding(b->shader)) {
      }
      nir_validate_shader(b->shader, "after constant folding");

      nir_const_value *c = nir_src_as_const_value(store->src[0]);
      ASSERT_NE(c, nullptr);
      for (unsigned i = 0; i < 4; ++i)
         out_rgba[i] = c[i].f32;
   }
};

TEST_F(nir_lower_tex_yuv_test, P010BT2020NarrowNeutralGrey)
{
   nir_lower_tex_options tex_opts = {};
   tex_opts.lower_y_uv_external = 1u << 0;
   tex_opts.lower_sx10_external = 1u << 0;
   tex_opts.yuv_msb_aligned_external = 1u << 0;
   tex_opts.bt2020_external = 1u << 0;

   /* P010 stores 10-bit codes in the top 10 bits of 16-bit UNORM samples.
    * Neutral chroma is code 512 (0x8000 / 65535); Y=500 is mid-grey. */
   const float y = (float)(500u << 6) / 65535.0f;
   const float uv = (float)(512u << 6) / 65535.0f;
   const float expected = (500.0f - 64.0f) / 876.0f;

   float rgba[4] = {};
   eval_y_uv(tex_opts, y, uv, uv, rgba);

   EXPECT_NEAR(rgba[0], expected, 1e-5f);
   EXPECT_NEAR(rgba[1], expected, 1e-5f);
   EXPECT_NEAR(rgba[2], expected, 1e-5f);
   EXPECT_NEAR(rgba[3], 1.0f, 1e-5f);
}

TEST_F(nir_lower_tex_yuv_test, P010BT2020FullRangeNeutralGrey)
{
   nir_lower_tex_options tex_opts = {};
   tex_opts.lower_y_uv_external = 1u << 0;
   tex_opts.lower_sx10_external = 1u << 0;
   tex_opts.yuv_msb_aligned_external = 1u << 0;
   tex_opts.bt2020_external = 1u << 0;
   tex_opts.yuv_full_range_external = 1u << 0;

   const float y = (float)(512u << 6) / 65535.0f;
   const float uv = (float)(512u << 6) / 65535.0f;
   const float expected = 512.0f / 1023.0f;

   float rgba[4] = {};
   eval_y_uv(tex_opts, y, uv, uv, rgba);

   EXPECT_NEAR(rgba[0], expected, 1e-5f);
   EXPECT_NEAR(rgba[1], expected, 1e-5f);
   EXPECT_NEAR(rgba[2], expected, 1e-5f);
   EXPECT_NEAR(rgba[3], 1.0f, 1e-5f);
}

TEST_F(nir_lower_tex_yuv_test, P012BT2020NarrowNeutralGrey)
{
   nir_lower_tex_options tex_opts = {};
   tex_opts.lower_y_uv_external = 1u << 0;
   tex_opts.lower_sx12_external = 1u << 0;
   tex_opts.yuv_msb_aligned_external = 1u << 0;
   tex_opts.bt2020_external = 1u << 0;

   /* P012 stores 12-bit codes in the top 12 bits of 16-bit UNORM samples. */
   const float y = (float)(2000u << 4) / 65535.0f;
   const float uv = (float)(2048u << 4) / 65535.0f;
   const float expected = (2000.0f - 256.0f) / 3504.0f;

   float rgba[4] = {};
   eval_y_uv(tex_opts, y, uv, uv, rgba);

   EXPECT_NEAR(rgba[0], expected, 1e-5f);
   EXPECT_NEAR(rgba[1], expected, 1e-5f);
   EXPECT_NEAR(rgba[2], expected, 1e-5f);
   EXPECT_NEAR(rgba[3], 1.0f, 1e-5f);
}

TEST_F(nir_lower_tex_yuv_test, S010LsbAlignedUnchanged)
{
   nir_lower_tex_options tex_opts = {};
   tex_opts.lower_y_uv_external = 1u << 0;
   tex_opts.lower_sx10_external = 1u << 0;
   tex_opts.bt2020_external = 1u << 0;

   /* S010 stores 10-bit codes in the low 10 bits of 16-bit UNORM samples. */
   const float y = 500.0f / 65535.0f;
   const float uv = 512.0f / 65535.0f;
   const float expected = (500.0f - 64.0f) / 876.0f;

   float rgba[4] = {};
   eval_y_uv(tex_opts, y, uv, uv, rgba);

   EXPECT_NEAR(rgba[0], expected, 1e-5f);
   EXPECT_NEAR(rgba[1], expected, 1e-5f);
   EXPECT_NEAR(rgba[2], expected, 1e-5f);
   EXPECT_NEAR(rgba[3], 1.0f, 1e-5f);
}
