/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG

#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_native_descriptor.h"
#include "asahi/lib/agx_pbe_agx3_core.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void
test_generation_queries(void)
{
   assert(agx_descriptor_generation_is_agx2(AGX_DESCRIPTOR_GENERATION_7));
   assert(agx_descriptor_generation_is_agx2(AGX_DESCRIPTOR_GENERATION_8));
   assert(!agx_descriptor_generation_is_agx2(AGX_DESCRIPTOR_GENERATION_9));
   assert(!agx_descriptor_generation_is_agx2(AGX_DESCRIPTOR_GENERATION_10));
   assert(!agx_descriptor_generation_is_agx2(AGX_DESCRIPTOR_GENERATION_UNKNOWN));

   assert(!agx_descriptor_generation_is_agx3(AGX_DESCRIPTOR_GENERATION_7));
   assert(!agx_descriptor_generation_is_agx3(AGX_DESCRIPTOR_GENERATION_8));
   assert(agx_descriptor_generation_is_agx3(AGX_DESCRIPTOR_GENERATION_9));
   assert(agx_descriptor_generation_is_agx3(AGX_DESCRIPTOR_GENERATION_10));
   assert(!agx_descriptor_generation_is_agx3(AGX_DESCRIPTOR_GENERATION_UNKNOWN));

   assert(agx_texture_descriptor_size(AGX_DESCRIPTOR_GENERATION_7) == 24);
   assert(agx_texture_descriptor_size(AGX_DESCRIPTOR_GENERATION_8) == 24);
   assert(agx_texture_descriptor_size(AGX_DESCRIPTOR_GENERATION_9) == 32);
   assert(agx_texture_descriptor_size(AGX_DESCRIPTOR_GENERATION_10) == 32);
   assert(agx_texture_descriptor_size(AGX_DESCRIPTOR_GENERATION_UNKNOWN) == 0);

   assert(agx_pbe_descriptor_size(AGX_DESCRIPTOR_GENERATION_8) == 24);
   assert(agx_pbe_descriptor_size(AGX_DESCRIPTOR_GENERATION_9) == 32);
   assert(agx_pbe_descriptor_size(AGX_DESCRIPTOR_GENERATION_10) == 32);
   assert(agx_pbe_descriptor_size(AGX_DESCRIPTOR_GENERATION_UNKNOWN) == 0);

   const struct agx_storage_descriptor_layout l8 =
      agx_storage_descriptor_layout(AGX_DESCRIPTOR_GENERATION_8);
   assert(l8.texture == 0 && l8.pbe == 24 && l8.stride == 48);
   const struct agx_storage_descriptor_layout l9 =
      agx_storage_descriptor_layout(AGX_DESCRIPTOR_GENERATION_9);
   assert(l9.texture == 0 && l9.pbe == 32 && l9.stride == 64);
   const struct agx_storage_descriptor_layout l0 =
      agx_storage_descriptor_layout(AGX_DESCRIPTOR_GENERATION_UNKNOWN);
   assert(l0.texture == 0 && l0.pbe == 0 && l0.stride == 0);

   enum agx_sample_count sc;
   assert(!agx_translate_native_texture_sample_count(
      AGX_DESCRIPTOR_GENERATION_9, 1, &sc));
   assert(agx_translate_native_texture_sample_count(
             AGX_DESCRIPTOR_GENERATION_9, 2, &sc) &&
          sc == AGX_SAMPLE_COUNT_2);
   assert(agx_translate_native_texture_sample_count(
             AGX_DESCRIPTOR_GENERATION_9, 4, &sc) &&
          sc == AGX_SAMPLE_COUNT_4);
   assert(agx_translate_native_texture_sample_count(
             AGX_DESCRIPTOR_GENERATION_9, 8, &sc) &&
          sc == AGX_SAMPLE_COUNT_8);
   assert(!agx_translate_native_texture_sample_count(
      AGX_DESCRIPTOR_GENERATION_8, 8, &sc));
   assert(agx_translate_native_texture_sample_count(
             AGX_DESCRIPTOR_GENERATION_10, 8, &sc) &&
          sc == AGX_SAMPLE_COUNT_8);
}

static void
test_texture_reconciled_divergences(void)
{
   struct AGX_TEXTURE base = {
      AGX_TEXTURE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_GPU,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 64,
      .height = 64,
      .depth = 1,
      .address = UINT64_C(0x10000080000),
   };
   struct agx_native_texture_descriptor out;

   /* Divergence 1: Gen9 uncompressed extended textures accept either zero
    * (Borealis) or an explicit 16B-aligned 48-bit range-end VA (Gallium)
    * in acceleration_buffer with no flags needed, while rejecting misaligned
    * or out-of-range VAs.
    */
   struct AGX_TEXTURE uncomp_mip = base;
   uncomp_mip.unk_mipmapped = true;
   uncomp_mip.last_level = 3;
   uncomp_mip.acceleration_buffer = 0;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                  &uncomp_mip));
   struct AGX_TEXTURE_GEN9 decoded;
   assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)out.opaque, &decoded));
   assert(decoded.extended && !decoded.compressed &&
          decoded.acceleration_buffer == 0);

   uncomp_mip.acceleration_buffer = UINT64_C(0x10000090000);
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                  &uncomp_mip));
   assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)out.opaque, &decoded));
   assert(decoded.extended && !decoded.compressed &&
          decoded.acceleration_buffer == uncomp_mip.acceleration_buffer);

   uncomp_mip.acceleration_buffer = UINT64_C(0x10000090004);
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                   &uncomp_mip));

   /* Divergence 2: Gen9 stride/depth bitfield overflow guards and
    * AGX_LAYOUT_INTERCHANGE support.
    */
   struct AGX_TEXTURE overflow = base;
   overflow.depth = 0x10001u;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                   &overflow));

   overflow = base;
   overflow.layout = AGX_LAYOUT_LINEAR;
   overflow.stride = 0x100000u; /* (stride >> 4) == 0x10000 > 0xffff */
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                   &overflow));

   struct AGX_TEXTURE interchange = base;
   interchange.layout = AGX_LAYOUT_INTERCHANGE;
   interchange.stride = 15u << 4;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                  &interchange));
   assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)out.opaque, &decoded));
   assert(decoded.layout == AGX_LAYOUT_INTERCHANGE &&
          decoded.stride == interchange.stride);

   interchange.depth = 2;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                   &interchange));
   interchange.depth = 1;
   interchange.last_level = 1;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out,
                                   &interchange));

   /* Divergence 3: Gen9 plain_2d word1[62] workaround covers both 2D and
    * 2D_MULTISAMPLED.
    */
   struct AGX_TEXTURE msaa = base;
   msaa.dimension = AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED;
   msaa.samples = AGX_SAMPLE_COUNT_4;
   struct agx_native_texture_descriptor ms_a, ms_b;
   msaa.page_aligned_layers = false;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &ms_a, &msaa));
   msaa.page_aligned_layers = true;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &ms_b, &msaa));
   assert(memcmp(&ms_a, &ms_b, sizeof(ms_a)) == 0);
   assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)ms_b.opaque,
                                  &decoded));
   assert(!decoded.page_aligned_layers);

   /* Divergence 4: Gen10 AGX_IMAGE_MODE_SPARSE remaps to 1 (16 KiB pages). */
   struct AGX_TEXTURE sparse = base;
   sparse.mode = AGX_IMAGE_MODE_SPARSE;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &sparse));
   struct AGX_TEXTURE_GEN10 decoded10;
   assert(AGX_TEXTURE_GEN10_unpack(NULL, (const uint8_t *)out.opaque,
                                   &decoded10));
   assert(decoded10.image_mode_enable && decoded10.image_mode == 1);

   /* Divergence 6: Null texture descriptor caching + AGX2 24B non-overrun. */
   struct agx_native_texture_descriptor null7, null9_first, null9_cached;
   memset(&null7, 0xa5, sizeof(null7));
   assert(agx_set_null_native_texture(AGX_DESCRIPTOR_GENERATION_7, &null7));
   assert(null7.opaque[6] == 0xa5a5a5a5 && null7.opaque[7] == 0xa5a5a5a5);

   /* Second call hits the atomic-once cached fast path and still preserves
    * bytes 24..31 on AGX2.
    */
   struct agx_native_texture_descriptor null7_cached;
   memset(&null7_cached, 0x5a, sizeof(null7_cached));
   assert(
      agx_set_null_native_texture(AGX_DESCRIPTOR_GENERATION_7, &null7_cached));
   assert(memcmp(&null7, &null7_cached, AGX_NATIVE_DESCRIPTOR_AGX2_SIZE) == 0);
   assert(null7_cached.opaque[6] == 0x5a5a5a5a &&
          null7_cached.opaque[7] == 0x5a5a5a5a);

   memset(&null9_first, 0xa5, sizeof(null9_first));
   assert(
      agx_set_null_native_texture(AGX_DESCRIPTOR_GENERATION_9, &null9_first));
   memset(&null9_cached, 0x5a, sizeof(null9_cached));
   assert(
      agx_set_null_native_texture(AGX_DESCRIPTOR_GENERATION_9, &null9_cached));
   assert(memcmp(&null9_first, &null9_cached, sizeof(null9_first)) == 0);
   assert(null9_cached.opaque[6] == 0 && null9_cached.opaque[7] == 0);
   assert(!agx_set_null_native_texture(AGX_DESCRIPTOR_GENERATION_UNKNOWN,
                                       &null9_cached));
}

static void
test_pbe_reconciled_profiles(void)
{
   /* Gen10 compressed 2x/4x MSAA admits only the verified single-layer 2D MSAA
    * formats (RGBA8, R32_UINT, RGBA16 F/UI) and refuses arbitrary formats and
    * compressed 2D MSAA arrays; G18G keeps its separate agx_pack_g18_native_pbe
    * encoder untouched.
    */
   struct AGX_PBE pbe = {
      AGX_PBE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED,
      .layout = AGX_LAYOUT_GPU,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 128,
      .height = 128,
      .buffer = UINT64_C(0x12345000),
      .compressed = true,
      .extended = true,
      .acceleration_buffer = UINT64_C(0x45678000),
      .samples = AGX_SAMPLE_COUNT_4,
   };
   struct agx_native_pbe_descriptor packed;
   assert(agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &packed, &pbe));

   /* Unverified compressed Gen10 MSAA formats and 2D MSAA arrays remain
    * refused on the generic Gen10 path; G18G keeps its own encoder path.
    */
   struct AGX_PBE msaa_arr = pbe;
   msaa_arr.dimension = AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED;
   msaa_arr.layers = 4;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &packed,
                               &msaa_arr));
   assert(agx_pack_g18_native_pbe(&packed, &msaa_arr));
   msaa_arr.samples = AGX_SAMPLE_COUNT_8;
   assert(!agx_pack_g18_native_pbe(&packed, &msaa_arr));

   struct AGX_PBE unverified_fmt = pbe;
   unverified_fmt.channels = AGX_CHANNELS_R11G11B10;
   unverified_fmt.type = AGX_TEXTURE_TYPE_FLOAT;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &packed,
                               &unverified_fmt));

   /* Gen10 admits sRGB stores and 16B-aligned uncompressed MSAA. */
   struct AGX_PBE srgb2d = pbe;
   srgb2d.dimension = AGX_TEXTURE_DIMENSION_2D;
   srgb2d.samples = AGX_SAMPLE_COUNT_2;
   srgb2d.compressed = false;
   srgb2d.extended = false;
   srgb2d.acceleration_buffer = 0;
   srgb2d.page_aligned_layers = false;
   srgb2d.srgb = true;
   assert(agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &packed, &srgb2d));

   /* Null PBE writes 24B on AGX2 (preserving tail) matching upstream
    * agx_set_null_pbe() (1D twiddled, word 0 byte 0 == 0x10), and 32B on
    * AGX3 (2D twiddled, byte 0 == 0x12).
    */
   struct agx_pbe_packed expected_agx2_null_pbe;
   agx_pack(&expected_agx2_null_pbe, PBE, cfg) {
      cfg.width = 1;
      cfg.height = 1;
      cfg.levels = 1;
      cfg.layout = AGX_LAYOUT_TWIDDLED;
      cfg.channels = AGX_CHANNELS_R8;
      cfg.type = AGX_TEXTURE_TYPE_UNORM;
      cfg.swizzle_r = AGX_CHANNEL_R;
      cfg.swizzle_g = AGX_CHANNEL_R;
      cfg.swizzle_b = AGX_CHANNEL_R;
      cfg.swizzle_a = AGX_CHANNEL_R;
      cfg.buffer = AGX_SCRATCH_PAGE_ADDRESS;
   }
   assert(((const uint8_t *)&expected_agx2_null_pbe)[0] == 0x10);

   const enum agx_descriptor_generation agx2_gens[] = {
      AGX_DESCRIPTOR_GENERATION_7,
      AGX_DESCRIPTOR_GENERATION_8,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx2_gens); ++i) {
      memset(&packed, 0xa5, sizeof(packed));
      assert(agx_set_null_native_pbe(agx2_gens[i], &packed));
      assert(memcmp(&packed, &expected_agx2_null_pbe,
                    sizeof(expected_agx2_null_pbe)) == 0);
      assert(((const uint8_t *)&packed)[0] == 0x10);
      assert(packed.opaque[6] == 0xa5a5a5a5 && packed.opaque[7] == 0xa5a5a5a5);

      /* Second call hits the atomic-once cached fast path and still preserves
       * bytes 24..31 on AGX2.
       */
      struct agx_native_pbe_descriptor cached;
      memset(&cached, 0x5a, sizeof(cached));
      assert(agx_set_null_native_pbe(agx2_gens[i], &cached));
      assert(memcmp(&packed, &cached, AGX_NATIVE_DESCRIPTOR_AGX2_SIZE) == 0);
      assert(cached.opaque[6] == 0x5a5a5a5a && cached.opaque[7] == 0x5a5a5a5a);
   }

   const enum agx_descriptor_generation agx3_gens[] = {
      AGX_DESCRIPTOR_GENERATION_9,
      AGX_DESCRIPTOR_GENERATION_10,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(agx3_gens); ++i) {
      memset(&packed, 0xa5, sizeof(packed));
      assert(agx_set_null_native_pbe(agx3_gens[i], &packed));
      assert((((const uint8_t *)&packed)[0] & 0xf) == AGX_TEXTURE_DIMENSION_2D);
      assert(packed.opaque[6] == 0 && packed.opaque[7] == 0);

      struct agx_native_pbe_descriptor cached;
      memset(&cached, 0x5a, sizeof(cached));
      assert(agx_set_null_native_pbe(agx3_gens[i], &cached));
      assert(memcmp(&packed, &cached, sizeof(packed)) == 0);
      assert(cached.opaque[6] == 0 && cached.opaque[7] == 0);
   }
   assert(!agx_set_null_native_pbe(AGX_DESCRIPTOR_GENERATION_UNKNOWN, &packed));
}

static void
test_samplers(void)
{
   struct agx_native_sampler_descriptor txf;
   static const uint8_t expected_hal200[32] = {
      0x00, 0x00, 0x0e, 0x68, 0x1b, 0x00, 0x00, 0x00,
   };
   static const uint8_t expected_gen5[32] = {
      0x00, 0x00, 0x0f, 0x68, 0x1b, 0x04, 0x00, 0x00,
   };
   assert(agx_pack_native_txf_sampler(AGX_CHIP_G13G, &txf));
   assert(memcmp(&txf, expected_hal200, sizeof(expected_hal200)) == 0);
   assert(agx_pack_native_txf_sampler(AGX_CHIP_G15S, &txf));
   assert(memcmp(&txf, expected_hal200, sizeof(expected_hal200)) == 0);
   assert(agx_pack_native_txf_sampler(AGX_CHIP_G17P, &txf));
   assert(memcmp(&txf, expected_hal200, sizeof(expected_hal200)) == 0);
   assert(agx_pack_native_txf_sampler(AGX_CHIP_G17G, &txf));
   assert(memcmp(&txf, expected_gen5, sizeof(expected_gen5)) == 0);
   assert(agx_pack_native_txf_sampler(AGX_CHIP_G18G, &txf));
   assert(memcmp(&txf, expected_gen5, sizeof(expected_gen5)) == 0);
   assert(!agx_pack_native_txf_sampler(AGX_CHIP_G15P, &txf));
   assert(!agx_pack_native_txf_sampler(AGX_CHIP_UNKNOWN, &txf));

   struct agx_native_sampler_state state = {
      .maximum_lod = 14.0f,
      .maximum_anisotropy = 4,
      .magnify = AGX_FILTER_LINEAR,
      .minify = AGX_FILTER_LINEAR,
      .reduction_mode = AGX_NATIVE_SAMPLER_REDUCTION_MINIMUM,
   };
   assert(agx_pack_native_sampler(AGX_CHIP_G17G, &txf, &state));
   assert(agx_pack_native_sampler(AGX_CHIP_G18G, &txf, &state));
   assert(!agx_pack_native_sampler(AGX_CHIP_G17P, &txf, &state));
   assert(!agx_pack_native_sampler(AGX_CHIP_G14G, &txf, &state));

   /* When comparison is disabled on Gen4 and Gen9/HAL200, bits 42:39
    * (compare_enable and compare_func) stay zero regardless of compare_func;
    * enabling comparison writes both fields.
    */
   struct agx_native_sampler_state noncompare = {
      .minimum_lod = 1.0f,
      .maximum_lod = 14.0f,
      .maximum_anisotropy = 4,
      .magnify = AGX_FILTER_LINEAR,
      .minify = AGX_FILTER_LINEAR,
      .mip_filter = AGX_MIP_FILTER_LINEAR,
      .compare_enable = false,
      .compare_func = AGX_COMPARE_FUNC_ALWAYS,
      .reduction_mode = AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
   };
   const enum agx_chip gen4_hal200_chips[] = {
      AGX_CHIP_G14G,
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gen4_hal200_chips); ++i) {
      struct agx_native_sampler_descriptor off, on;
      assert(agx_pack_native_sampler(gen4_hal200_chips[i], &off, &noncompare));
      /* Bits 42:39 sit at word1[10:7]. */
      assert(((off.opaque[1] >> 7) & 0xf) == 0);

      struct agx_native_sampler_state compare_on = noncompare;
      compare_on.compare_enable = true;
      assert(agx_pack_native_sampler(gen4_hal200_chips[i], &on, &compare_on));
      assert(((on.opaque[1] >> 7) & 0x7) == AGX_COMPARE_FUNC_ALWAYS);
      assert(((on.opaque[1] >> 10) & 0x1) == 1);
   }
}

static struct AGX_TEXTURE
make_valid_base_texture(void)
{
   return (struct AGX_TEXTURE){
      AGX_TEXTURE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_GPU,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 64,
      .height = 64,
      .depth = 1,
      .address = UINT64_C(0x10000080000),
   };
}

static void
test_texture_gen10_depth_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();

   t.depth = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.depth = 0x10001u;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   /* Exact maximum 16-bit minus(1) depth must succeed. */
   t.depth = 0x10000u;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_gen10_stride_overflow(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();
   t.layout = AGX_LAYOUT_LINEAR;

   t.stride = 0x100000u; /* (stride >> 4) == 0x10000 > 0xffff */
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   /* Exact maximum 16-bit shr(4) stride must succeed. */
   t.stride = 0xffff0u;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_gen9_depth_zero(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();

   t.depth = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));

   t.depth = 0x10000u;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
}

static void
test_texture_stride_unaligned(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();
   t.layout = AGX_LAYOUT_LINEAR;
   t.stride = 0x14u; /* low 4 bits non-zero */

   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.layout = AGX_LAYOUT_INTERCHANGE;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
}

static void
test_texture_linear_depth_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();
   t.layout = AGX_LAYOUT_LINEAR;
   t.stride = 0x100u;
   t.extended = true;

   t.depth_linear = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.depth_linear = 0x801u; /* > 11-bit minus(1) max 2048 */
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.depth_linear = 0x800u;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_linear_layer_stride_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();
   t.layout = AGX_LAYOUT_LINEAR;
   t.stride = 0x100u;
   t.extended = true;
   t.depth_linear = 2;

   /* Unaligned (low 7 bits non-zero). */
   t.layer_stride_linear = 0x40u;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   /* Gen9 max is 27-bit shr(7) (< 0x400000000); Gen10 max is 28-bit shr(7) (< 0x800000000). */
   t.layer_stride_linear = UINT64_C(0x400000000);
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.layer_stride_linear = UINT64_C(0x800000000);
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.layer_stride_linear = UINT64_C(0x3ffffff80);
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   t.layer_stride_linear = UINT64_C(0x7ffffff80);
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_level_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();

   t.first_level = 16;
   t.last_level = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.first_level = 0;
   t.last_level = 16;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.first_level = 15;
   t.last_level = 15;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_mode_compression_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();

   t.compression = 4;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));

   t.compression = 0;
   t.mode = (enum agx_image_mode)4;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_compressed_contract(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();
   t.compressed = true;
   t.extended = false;
   t.acceleration_buffer = UINT64_C(0x10000090000);

   /* Gen10 compressed requires extended and a non-zero acceleration buffer. */
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   t.extended = true;
   t.acceleration_buffer = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   /* Linear compressed would alias acceleration_buffer with depth_linear/layer_stride_linear. */
   t.layout = AGX_LAYOUT_LINEAR;
   t.stride = 0x100u;
   t.acceleration_buffer = UINT64_C(0x10000090000);
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));

   /* Valid GPU-tiled extended compressed texture with non-zero aux succeeds. */
   t.layout = AGX_LAYOUT_GPU;
   t.stride = 0;
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &out, &t));
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_10, &out, &t));
}

static void
test_texture_enum_and_agx2_bounds(void)
{
   struct agx_native_texture_descriptor out;
   struct AGX_TEXTURE t = make_valid_base_texture();

   /* Negative controls: out-of-range enum fields must return false instead of
    * aborting inside genxml bitpack bounds assertions or clobbering adjacent
    * bits on Gen9, Gen10, and AGX2. */
   const enum agx_descriptor_generation gens[] = {
      AGX_DESCRIPTOR_GENERATION_7,
      AGX_DESCRIPTOR_GENERATION_8,
      AGX_DESCRIPTOR_GENERATION_9,
      AGX_DESCRIPTOR_GENERATION_10,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gens); ++i) {
      struct AGX_TEXTURE bad = t;
      if (agx_descriptor_generation_is_agx2(gens[i]))
         bad.address = UINT64_C(0x100080000);

      bad.dimension = (enum agx_texture_dimension)16;
      assert(!agx_pack_native_texture(gens[i], &out, &bad));

      bad = t;
      if (agx_descriptor_generation_is_agx2(gens[i]))
         bad.address = UINT64_C(0x100080000);
      bad.layout = (enum agx_layout)4;
      assert(!agx_pack_native_texture(gens[i], &out, &bad));

      bad = t;
      if (agx_descriptor_generation_is_agx2(gens[i]))
         bad.address = UINT64_C(0x100080000);
      bad.channels = (enum agx_channels)0x80;
      assert(!agx_pack_native_texture(gens[i], &out, &bad));

      bad = t;
      if (agx_descriptor_generation_is_agx2(gens[i]))
         bad.address = UINT64_C(0x100080000);
      bad.type = (enum agx_texture_type)8;
      assert(!agx_pack_native_texture(gens[i], &out, &bad));

      bad = t;
      if (agx_descriptor_generation_is_agx2(gens[i]))
         bad.address = UINT64_C(0x100080000);
      bad.swizzle_r = (enum agx_channel)8;
      assert(!agx_pack_native_texture(gens[i], &out, &bad));
   }

   /* Negative controls: AGX2 texture bitfield bounds (40-bit address, 1-bit
    * sample count, 14-bit width/height, depth >= 1). */
   struct AGX_TEXTURE agx2 = t;
   agx2.address = UINT64_C(1) << 40;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_7, &out, &agx2));

   agx2 = t;
   agx2.address = UINT64_C(0x100080000);
   agx2.samples = AGX_SAMPLE_COUNT_8;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_7, &out, &agx2));

   agx2 = t;
   agx2.address = UINT64_C(0x100080000);
   agx2.width = 0;
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_7, &out, &agx2));

   /* Positive control: valid AGX2 max-boundary texture succeeds and preserves
    * bytes 24..31 of out. */
   agx2 = t;
   agx2.address = (UINT64_C(1) << 40) - 16u;
   agx2.width = 16384;
   agx2.height = 16384;
   agx2.depth = 0x10000u;
   agx2.samples = AGX_SAMPLE_COUNT_4;
   agx2.swizzle_r = AGX_CHANNEL_0;
   agx2.type = AGX_TEXTURE_TYPE_XR;
   memset(&out, 0xa5, sizeof(out));
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_7, &out, &agx2));
   assert(out.opaque[6] == 0xa5a5a5a5 && out.opaque[7] == 0xa5a5a5a5);

   /* Negative + positive controls for AGX2 PBE bounds. */
   struct AGX_PBE pbe = {
      AGX_PBE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_TWIDDLED,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 64,
      .height = 64,
      .buffer = UINT64_C(0x100080000),
   };
   struct agx_native_pbe_descriptor pbe_out;
   struct AGX_PBE bad_pbe = pbe;
   bad_pbe.samples = AGX_SAMPLE_COUNT_8;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_8, &pbe_out, &bad_pbe));

   bad_pbe = pbe;
   bad_pbe.swizzle_r = AGX_CHANNEL_0; /* 2-bit field, max AGX_CHANNEL_A (3) */
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_8, &pbe_out, &bad_pbe));

   bad_pbe = pbe;
   bad_pbe.tile_width_sw = 3; /* not power-of-two */
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_8, &pbe_out, &bad_pbe));

   memset(&pbe_out, 0x5a, sizeof(pbe_out));
   assert(agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_8, &pbe_out, &pbe));
   assert(pbe_out.opaque[6] == 0x5a5a5a5a && pbe_out.opaque[7] == 0x5a5a5a5a);
}

static void
test_sampler_validation_and_nan(void)
{
   /* Negative control: out-of-range sampler generation must be rejected even
    * for WEIGHTED_AVERAGE reduction mode. */
   assert(!agx_native_sampler_reduction_supported(
      (enum agx_sampler_generation)99,
      AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE));
   assert(!agx_native_sampler_reduction_supported(
      AGX_SAMPLER_GENERATION_UNKNOWN,
      AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE));
   assert(agx_native_sampler_reduction_supported(
      AGX_SAMPLER_GENERATION_GEN4,
      AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE));
   assert(agx_native_sampler_reduction_supported(
      AGX_SAMPLER_GENERATION_GEN5, AGX_NATIVE_SAMPLER_REDUCTION_MINIMUM));

   struct agx_native_sampler_state base = {
      .minimum_lod = 0.0f,
      .maximum_lod = INFINITY,
      .lod_bias = 0.0f,
      .maximum_anisotropy = 4,
      .magnify = AGX_FILTER_LINEAR,
      .minify = AGX_FILTER_LINEAR,
      .mip_filter = AGX_MIP_FILTER_LINEAR,
      .wrap_s = AGX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = AGX_WRAP_REPEAT,
      .wrap_r = AGX_WRAP_MIRRORED_CLAMP_TO_EDGE,
      .compare_func = AGX_COMPARE_FUNC_NEVER,
      .border_colour = AGX_BORDER_COLOUR_CUSTOM,
      .reduction_mode = AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
   };
   const enum agx_chip chips[] = {AGX_CHIP_G14G, AGX_CHIP_G17P, AGX_CHIP_G17G};
   struct agx_native_sampler_descriptor out;

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      /* Positive control: valid boundary enum values and +INFINITY max LOD
       * succeed cleanly. */
      assert(agx_pack_native_sampler(chips[i], &out, &base));

      /* Negative controls: NaN LOD / bias must fail closed instead of
       * aborting inside __gen_pack_lod/__gen_pack_lod15/__gen_pack_slod. */
      struct agx_native_sampler_state bad = base;
      bad.minimum_lod = NAN;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));

      bad = base;
      bad.maximum_lod = NAN;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));

      if (chips[i] != AGX_CHIP_G14G) {
         bad = base;
         bad.lod_bias = NAN;
         assert(!agx_pack_native_sampler(chips[i], &out, &bad));
      }

      /* Negative controls: out-of-range sampler enum fields must fail closed
       * instead of aborting inside util_bitpack_uint(). */
      bad = base;
      bad.magnify = (enum agx_filter)4;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));

      bad = base;
      bad.wrap_s = (enum agx_wrap)8;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));

      bad = base;
      bad.border_colour = (enum agx_border_colour)4;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));

      bad = base;
      bad.compare_enable = true;
      bad.compare_func = (enum agx_compare_func)8;
      assert(!agx_pack_native_sampler(chips[i], &out, &bad));
   }

   /* Gen5 packs compare_func even when compare_enable is false (for
    * WEIGHTED_AVERAGE); an out-of-range compare_func must still fail closed. */
   struct agx_native_sampler_state gen5_bad = base;
   gen5_bad.compare_enable = false;
   gen5_bad.compare_func = (enum agx_compare_func)8;
   assert(!agx_pack_native_sampler(AGX_CHIP_G17G, &out, &gen5_bad));
}

static void
test_descriptor_aliasing_rejected(void)
{
   /* Negative controls: aliased input/output buffers must be rejected before
    * memset(out, 0, ...) clobbers the caller's input struct. */
   union {
      struct AGX_TEXTURE tex;
      struct agx_native_texture_descriptor out;
   } alias_tex;
   memset(&alias_tex, 0, sizeof(alias_tex));
   alias_tex.tex = make_valid_base_texture();
   uint8_t tex_before[sizeof(alias_tex)];
   memcpy(tex_before, &alias_tex, sizeof(tex_before));
   assert(!agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &alias_tex.out,
                                   &alias_tex.tex));
   assert(memcmp(&alias_tex, tex_before, sizeof(tex_before)) == 0);

   union {
      struct AGX_PBE pbe;
      struct agx_native_pbe_descriptor out;
   } alias_pbe;
   memset(&alias_pbe, 0, sizeof(alias_pbe));
   alias_pbe.pbe = (struct AGX_PBE){
      AGX_PBE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_TWIDDLED,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 64,
      .height = 64,
      .buffer = UINT64_C(0x100080000),
   };
   uint8_t pbe_before[sizeof(alias_pbe)];
   memcpy(pbe_before, &alias_pbe, sizeof(pbe_before));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &alias_pbe.out,
                               &alias_pbe.pbe));
   assert(memcmp(&alias_pbe, pbe_before, sizeof(pbe_before)) == 0);
   assert(!agx_pack_g18_native_pbe(&alias_pbe.out, &alias_pbe.pbe));
   assert(memcmp(&alias_pbe, pbe_before, sizeof(pbe_before)) == 0);

   union {
      struct agx_native_sampler_state state;
      struct agx_native_sampler_descriptor out;
   } alias_smp;
   memset(&alias_smp, 0, sizeof(alias_smp));
   alias_smp.state = (struct agx_native_sampler_state){
      .maximum_lod = 14.0f,
      .maximum_anisotropy = 1,
      .reduction_mode = AGX_NATIVE_SAMPLER_REDUCTION_WEIGHTED_AVERAGE,
   };
   uint8_t smp_before[sizeof(alias_smp)];
   memcpy(smp_before, &alias_smp, sizeof(smp_before));
   assert(!agx_pack_native_sampler(AGX_CHIP_G17P, &alias_smp.out,
                                   &alias_smp.state));
   assert(memcmp(&alias_smp, smp_before, sizeof(smp_before)) == 0);

   /* Positive control: adjacent non-overlapping buffers succeed cleanly. */
   struct {
      struct AGX_TEXTURE tex;
      struct agx_native_texture_descriptor out;
   } adj_tex = {.tex = make_valid_base_texture()};
   assert(agx_pack_native_texture(AGX_DESCRIPTOR_GENERATION_9, &adj_tex.out,
                                  &adj_tex.tex));

   /* Negative + positive controls: Gen9, Gen10, and G18 PBE packers must
    * reject dimensions/enums that would silently narrow into uint16_t/uint8_t. */
   const struct AGX_PBE base_pbe = {
      AGX_PBE_header,
      .dimension = AGX_TEXTURE_DIMENSION_2D,
      .layout = AGX_LAYOUT_TWIDDLED,
      .channels = AGX_CHANNELS_R8G8B8A8,
      .type = AGX_TEXTURE_TYPE_UNORM,
      .swizzle_r = AGX_CHANNEL_R,
      .swizzle_g = AGX_CHANNEL_G,
      .swizzle_b = AGX_CHANNEL_B,
      .swizzle_a = AGX_CHANNEL_A,
      .width = 64,
      .height = 64,
      .buffer = UINT64_C(0x100080000),
   };
   struct agx_native_pbe_descriptor pbe_out;
   assert(agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &base_pbe));
   assert(agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &base_pbe));
   assert(agx_pack_g18_native_pbe(&pbe_out, &base_pbe));

   struct AGX_PBE bad_pbe;
   bad_pbe = base_pbe;
   bad_pbe.width = 0x10040u;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));

   bad_pbe = base_pbe;
   bad_pbe.height = 0x10040u;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));

   bad_pbe = base_pbe;
   bad_pbe.channels = (enum agx_channels)0x128;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));

   bad_pbe = base_pbe;
   bad_pbe.type = (enum agx_texture_type)0x100;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));

   bad_pbe = base_pbe;
   bad_pbe.swizzle_r = (enum agx_channel)0x100;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));

   bad_pbe = base_pbe;
   bad_pbe.swizzle_a = (enum agx_channel)0x103;
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_9, &pbe_out, &bad_pbe));
   assert(!agx_pack_native_pbe(AGX_DESCRIPTOR_GENERATION_10, &pbe_out, &bad_pbe));
   assert(!agx_pack_g18_native_pbe(&pbe_out, &bad_pbe));
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   if (!only || strcmp(only, "generation_queries") == 0)
      test_generation_queries();
   if (!only || strcmp(only, "texture_divergences") == 0)
      test_texture_reconciled_divergences();
   if (!only || strcmp(only, "pbe_profiles") == 0)
      test_pbe_reconciled_profiles();
   if (!only || strcmp(only, "samplers") == 0)
      test_samplers();
   if (!only || strcmp(only, "gen10_depth_bounds") == 0)
      test_texture_gen10_depth_bounds();
   if (!only || strcmp(only, "gen10_stride_overflow") == 0)
      test_texture_gen10_stride_overflow();
   if (!only || strcmp(only, "gen9_depth_zero") == 0)
      test_texture_gen9_depth_zero();
   if (!only || strcmp(only, "stride_unaligned") == 0)
      test_texture_stride_unaligned();
   if (!only || strcmp(only, "linear_depth_bounds") == 0)
      test_texture_linear_depth_bounds();
   if (!only || strcmp(only, "linear_layer_stride_bounds") == 0)
      test_texture_linear_layer_stride_bounds();
   if (!only || strcmp(only, "level_bounds") == 0)
      test_texture_level_bounds();
   if (!only || strcmp(only, "mode_compression_bounds") == 0)
      test_texture_mode_compression_bounds();
   if (!only || strcmp(only, "compressed_contract") == 0)
      test_texture_compressed_contract();
   if (!only || strcmp(only, "texture_enum_agx2_bounds") == 0)
      test_texture_enum_and_agx2_bounds();
   if (!only || strcmp(only, "sampler_validation_nan") == 0)
      test_sampler_validation_and_nan();
   if (!only || strcmp(only, "descriptor_aliasing") == 0)
      test_descriptor_aliasing_rejected();
   puts("asahi/lib native descriptor unification: passed");
   return 0;
}
