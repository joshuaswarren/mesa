/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify the precompiled in-place decompression kernels
 * (libagx_agx3_decompress, libagx_reset_compression_metadata) of HAL200 (G17P
 * and G16G) and of Gen10 private compression (AGX_CAP_GEN10_2D_COMPRESSION,
 * the M5's g17g library; not g18g), hk_g17p_decompress_pack_mode(),
 * hk_g17p_decompress_image_type_supported(), Gen9 compressed texture
 * descriptor packing across all admitted colour formats and shapes, and the
 * Gen10 descriptor and 16x8 metadata tile of the single-sample 16-byte M5
 * spill.
 */
#include "asahi/compiler/agx_compile.h"
#include "asahi/layout/layout.h"
#include "asahi/lib/agx_bg_eot_key.h"
#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_device.h"
#include "asahi/libagx/compression_subtile.h"
#include "asahi/vulkan/hk_g17p_compression.h"
#include "asahi/vulkan/hk_g17p_decompress.h"
#include "asahi/vulkan/hk_native_descriptor_pack.h"
#include "libagx.h"
#include "libagx_shaders.h"
#include "vk_format.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* A texture packet's defaults, filled in field by field below (designated
 * initializers after the header would override its fields). */
static struct AGX_TEXTURE
texture_header(void)
{
   struct AGX_TEXTURE cfg = {AGX_TEXTURE_header};
   return cfg;
}

/* As texture_header(), for a PBE packet. */
static struct AGX_PBE
pbe_header(void)
{
   struct AGX_PBE cfg = {AGX_PBE_header};
   return cfg;
}

static void
check_kernel(const uint32_t *bin, const char *name)
{
   const struct agx_precompiled_kernel_info *info = (const void *)bin;
   assert(info && name);
   assert(info->main_size && info->nr_gprs);
   assert(info->main_offset <= info->binary_size);
   assert(info->main_size <= info->binary_size - info->main_offset);
   assert(info->agx3_staging_known);
   assert(info->nr_preamble_gprs == 0 && info->preamble_size == 0);
   assert(info->workgroup_size[0] == 32);
   assert(info->workgroup_size[1] == 1 && info->workgroup_size[2] == 1);
   assert(info->printf_uniform == 0);
   assert(info->scratch_size == 0);
}

static void
check_r11_packed_subtiles(void)
{
   /* Expected metadata byte indices by 8x4 subtile row and column. */
   static const unsigned morton[4][2] = {
      {0, 2}, {1, 3}, {4, 6}, {5, 7},
   };
   static const struct {
      uint64_t metadata;
      uint32_t offsets_B[8];
   } cases[] = {
      {0x7f7f7f7f7f7f7f7full, {0, 128, 256, 384, 512, 640, 768, 896}},
      {0x7f7f7f7f7f7f7f03ull,
       {AGX3_R11_SUBTILE_NO_RAW, 4, 132, 260, 388, 516, 644, 772}},
      {0x7f7f7f7f7f7f7f27ull,
       {AGX3_R11_SUBTILE_NO_RAW, 40, 168, 296, 424, 552, 680, 808}},
      {0x7f7f27037f7f0300ull,
       {AGX3_R11_SUBTILE_NO_RAW, AGX3_R11_SUBTILE_NO_RAW, 5, 133,
        AGX3_R11_SUBTILE_NO_RAW, AGX3_R11_SUBTILE_NO_RAW, 305, 433}},
   };

   for (unsigned y = 0; y < 16; ++y) {
      for (unsigned x = 0; x < 16; ++x) {
         const unsigned subtile = morton[y / 4][x / 8];
         assert(agx3_r11_subtile_index(x, y) == subtile);
         for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
            assert(agx3_r11_raw_subtile_offset_B(cases[c].metadata, x, y) ==
                   cases[c].offsets_B[subtile]);
            assert(agx3_r11_raw_subtile_offset_B(cases[c].metadata, x + 32,
                                               y + 16) ==
                   cases[c].offsets_B[subtile]);
         }
      }
   }

   /* Unknown encodings cannot contribute to the packed offsets, even when
    * the selected byte is raw and the unknown byte comes after it.
    */
   assert(agx3_r11_raw_subtile_offset_B(0x7f7f7f7f7f7f7ffeull, 0, 4) ==
          AGX3_R11_SUBTILE_NO_RAW);
   assert(agx3_r11_raw_subtile_offset_B(0xff7f7f7f7f7f7f7full, 0, 0) ==
          AGX3_R11_SUBTILE_NO_RAW);
}

static void
check_dense_metadata(void)
{
   assert(!hk_compression_metadata_is_dense(0, 16));
   assert(!hk_compression_metadata_is_dense(8, 0));
   assert(hk_compression_metadata_is_dense(12, 4));
   assert(hk_compression_metadata_is_dense(4, 12));
   assert(!hk_compression_metadata_is_dense(3, 2));
   assert(hk_compression_metadata_is_dense(256, 1024));
   assert(!hk_compression_metadata_is_dense(256, 1023));

   for (unsigned h = 1; h <= 31; ++h) {
      for (unsigned w = 1; w <= 31; ++w) {
         const unsigned minor = MIN2(w, h);
         const unsigned side = util_next_power_of_two(minor);
         bool dense = true;

         for (unsigned y = 0; y < h; ++y) {
            for (unsigned x = 0; x < w; ++x) {
               unsigned major_coord = w > h ? x : y;
               unsigned morton =
                  (major_coord / side) * side * side +
                  (ail_space_bits(y % side) << 1) +
                  ail_space_bits(x % side);
               dense &= morton < w * h;
            }
         }
         /* Complete squares suffice for the linear variant. Some partial
          * squares also cover a contiguous span and can use Morton order. */
         if (hk_compression_metadata_is_dense(w, h))
            assert(dense);
      }
   }
}

int
main(void)
{
   check_dense_metadata();
   check_r11_packed_subtiles();

   /* The library of an M5 chip (g17g, Gen10 private compression) carries the
    * spill programs; g18g compiles as G17G without it. */
   assert(agx_chip_g17_m5(AGX_CHIP_G17G));
   assert(!agx_chip_g17_m5(AGX_CHIP_G18G));

   /* Both indexers must be present on every compression-reset target. */
   for (unsigned dense = 0; dense < 2; ++dense) {
      unsigned program = LIBAGX_RESET_COMPRESSION_METADATA(dense);
      check_kernel(libagx_g15g[program], "libagx_reset_compression_metadata (g15g)");
      check_kernel(libagx_g15s[program], "libagx_reset_compression_metadata (g15s)");
      check_kernel(libagx_g17p[program], "libagx_reset_compression_metadata (g17p)");
      check_kernel(libagx_g16g[program], "libagx_reset_compression_metadata (g16g)");
      check_kernel(libagx_g17g[program], "libagx_reset_compression_metadata (g17g)");
      assert(libagx_g18g[program] == NULL);
      assert(libagx_g13g[program] != NULL);
      assert(libagx_g13x[program] != NULL);
   }

   /* Verify all 6 variants of libagx_agx3_decompress (1x/2x/4x x 2D/array)
    * on native AGX3B (G15G, G15S, G16G, G17P) and g17g, and exclusion from
    * AGX2 and g18g. */
   for (unsigned s = 0; s < 3; ++s) {
      for (unsigned layered = 0; layered < 2; ++layered) {
         const unsigned prog = LIBAGX_AGX3_DECOMPRESS(s, layered);
         check_kernel(libagx_g15g[prog], "libagx_agx3_decompress (g15g)");
         check_kernel(libagx_g15s[prog], "libagx_agx3_decompress (g15s)");
         check_kernel(libagx_g17p[prog], "libagx_agx3_decompress (g17p)");
         check_kernel(libagx_g16g[prog], "libagx_agx3_decompress (g16g)");
         check_kernel(libagx_g17g[prog], "libagx_agx3_decompress (g17g)");
         assert(libagx_g13g[prog] == NULL);
         assert(libagx_g13x[prog] == NULL);
         assert(libagx_g18g[prog] == NULL);
      }
   }

   /* The M5 spill of a single-sample 16-byte target: its metadata tile is
    * 16x8 (ail_metadata_tile(), the tile_height_sa hk_begin_rendering()
    * passes), and the canonical UINT read descriptor packs as Gen10. */
   {
      struct ail_layout m5 = {
         .width_px = 100,
         .height_px = 60,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = 1,
         .policy = AIL_LAYOUT_POLICY_M5,
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .renderable = true,
      };
      ail_make_miptree(&m5);
      assert(ail_is_level_logically_compressed(&m5, 0));
      assert(ail_metadata_tile(&m5).width_el == 16);
      assert(ail_metadata_tile(&m5).height_el == 8);
      assert(ail_metadata_width_tl(&m5, 0) == 7);
      assert(ail_metadata_height_tl(&m5, 0) == 8);

      /* One to eight byte texels keep the 16x16 tile. */
      struct ail_layout m5_rgba8 = m5;
      memset(m5_rgba8.level_offsets_B, 0, sizeof(m5_rgba8.level_offsets_B));
      m5_rgba8.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      ail_make_miptree(&m5_rgba8);
      assert(ail_metadata_tile(&m5_rgba8).height_el == 16);

      uint32_t pack_mode = UINT32_MAX;
      const enum agx_channels channels = ail_pixel_format[m5.format].channels;
      assert(hk_g17p_decompress_pack_mode(channels, &pack_mode));
      assert(pack_mode == LIBAGX_AGX3_DECOMPRESS_R32G32B32A32);

      struct AGX_TEXTURE cfg = texture_header();
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_GPU;
      cfg.channels = channels;
      cfg.type = AGX_TEXTURE_TYPE_UINT;
      cfg.swizzle_r = AGX_CHANNEL_R;
      cfg.swizzle_g = AGX_CHANNEL_G;
      cfg.swizzle_b = AGX_CHANNEL_B;
      cfg.swizzle_a = AGX_CHANNEL_A;
      cfg.address = 0x100000;
      cfg.width = m5.width_px;
      cfg.height = m5.height_px;
      cfg.compressed = true;
      cfg.extended = true;
      cfg.acceleration_buffer = 0x100000 + m5.metadata_offset_B;
      cfg.depth = 1;
      cfg.page_aligned_layers = m5.page_aligned_layers;
      struct hk_native_texture_descriptor packed;
      assert(hk_pack_native_texture(10, &packed, &cfg));
   }

   /* Verify every G17P compressed colour format maps to a valid pack mode in
    * hk_g17p_decompress_pack_mode() and packs a valid canonical Gen9
    * compressed texture descriptor across 1x/2x/4x and 2D/2D_ARRAY. */
   unsigned format_count = 0;
   uint32_t pack_mode_mask = 0;
   for (unsigned f = 1; f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK; ++f) {
      const VkFormat vk_fmt = (VkFormat)f;
      if (!hk_g17p_compression_color_format(vk_fmt) &&
          !hk_g17p_compression_color_format_16b(vk_fmt))
         continue;
      format_count++;

      const enum pipe_format p_fmt = vk_format_to_pipe_format(vk_fmt);
      const enum agx_channels channels = ail_pixel_format[p_fmt].channels;
      uint32_t pack_mode = UINT32_MAX;
      assert(hk_g17p_decompress_pack_mode(channels, &pack_mode));
      assert(pack_mode <= LIBAGX_AGX3_DECOMPRESS_R32G32B32A32);
      pack_mode_mask |= 1u << pack_mode;
      const enum agx_texture_type type =
         channels == AGX_CHANNELS_R5G6B5 ? AGX_TEXTURE_TYPE_UNORM
                                         : AGX_TEXTURE_TYPE_UINT;

      for (unsigned samples = 1; samples <= 4; samples *= 2) {
         for (unsigned layered = 0; layered < 2; ++layered) {
            const bool msaa = samples > 1;
            struct AGX_TEXTURE cfg = texture_header();
            cfg.dimension =
               msaa ? (layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY_MULTISAMPLED
                               : AGX_TEXTURE_DIMENSION_2D_MULTISAMPLED)
                    : (layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                               : AGX_TEXTURE_DIMENSION_2D);
            cfg.layout = AGX_LAYOUT_GPU;
            cfg.channels = channels;
            cfg.type = type;
            cfg.swizzle_r = AGX_CHANNEL_R;
            cfg.swizzle_g = AGX_CHANNEL_G;
            cfg.swizzle_b = AGX_CHANNEL_B;
            cfg.swizzle_a = AGX_CHANNEL_A;
            cfg.address = 0x100000;
            cfg.width = 256;
            cfg.height = 128;
            cfg.first_level = 0;
            cfg.last_level = 0;
            cfg.compressed = true;
            cfg.extended = true;
            cfg.acceleration_buffer = 0x200000;
            cfg.depth = layered ? 6 : 1;
            cfg.page_aligned_layers = layered != 0;
            if (msaa)
               cfg.samples =
                  samples == 4 ? AGX_SAMPLE_COUNT_4 : AGX_SAMPLE_COUNT_2;

            struct hk_native_texture_descriptor packed;
            assert(hk_pack_native_texture(9, &packed, &cfg));

            /* Verify hk_agx3_decompress_texture_format() preserves exact prior
             * HAL200 (Gen9) descriptors for every admitted format, including
             * 1-/2-channel and RGB565 swizzles. */
            struct AGX_TEXTURE cfg_gen9 = cfg;
            cfg_gen9.type = AGX_TEXTURE_TYPE_FLOAT;
            cfg_gen9.swizzle_r = AGX_CHANNEL_0;
            cfg_gen9.swizzle_g = AGX_CHANNEL_0;
            cfg_gen9.swizzle_b = AGX_CHANNEL_0;
            cfg_gen9.swizzle_a = AGX_CHANNEL_0;
            hk_agx3_decompress_texture_format(9, channels, &cfg_gen9);
            assert(cfg_gen9.type == type);
            assert(cfg_gen9.swizzle_r == AGX_CHANNEL_R);
            assert(cfg_gen9.swizzle_g == AGX_CHANNEL_G);
            assert(cfg_gen9.swizzle_b == AGX_CHANNEL_B);
            assert(cfg_gen9.swizzle_a == AGX_CHANNEL_A);
            struct hk_native_texture_descriptor packed_gen9;
            assert(hk_pack_native_texture(9, &packed_gen9, &cfg_gen9));
            assert(memcmp(&packed_gen9, &packed, sizeof(packed)) == 0);
         }
      }
   }
   assert(format_count == 49);
   assert(pack_mode_mask == ((1u << (LIBAGX_AGX3_DECOMPRESS_R32G32B32A32 + 1)) - 1u));
   uint32_t r11_mode = UINT32_MAX;
   assert(hk_g17p_decompress_pack_mode(AGX_CHANNELS_R11G11B10, &r11_mode));
   assert(r11_mode == LIBAGX_AGX3_DECOMPRESS_R11G11B10);

   /* G17S keeps the R11G11B10 class on stores. A raw R32 view would use
    * a different compression class even though its texels have the same size.
    */
   const struct ail_layout r11_layout = {
      .format = PIPE_FORMAT_R11G11B10_FLOAT,
      .compressed = true,
   };
   const enum pipe_format g17s_pbe =
      agx_rt0_pbe_format(AGX_CHIP_G17S, r11_layout.format);
   assert(g17s_pbe == r11_layout.format);
   assert(ail_is_view_compatible(&r11_layout, g17s_pbe));
   assert(!ail_is_view_compatible(&r11_layout, PIPE_FORMAT_R32_UINT));

   /* Verify Gen10 (M5) channel-matched swizzles and R11G11B10 float type. */
   static const struct {
      enum agx_channels channels;
      enum agx_texture_type type;
      enum agx_channel swizzle[4];
   } gen10_cases[] = {
      {AGX_CHANNELS_R8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R32, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_0, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R16G16, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_0, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R5G6B5, AGX_TEXTURE_TYPE_UNORM,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R11G11B10, AGX_TEXTURE_TYPE_FLOAT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_1}},
      {AGX_CHANNELS_R8G8B8A8, AGX_TEXTURE_TYPE_UINT,
       {AGX_CHANNEL_R, AGX_CHANNEL_G, AGX_CHANNEL_B, AGX_CHANNEL_A}},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gen10_cases); ++i) {
      struct AGX_TEXTURE cfg = texture_header();
      cfg.dimension = AGX_TEXTURE_DIMENSION_2D;
      cfg.layout = AGX_LAYOUT_GPU;
      cfg.channels = gen10_cases[i].channels;
      hk_agx3_decompress_texture_format(10, gen10_cases[i].channels, &cfg);
      assert(cfg.type == gen10_cases[i].type);
      assert(cfg.swizzle_r == gen10_cases[i].swizzle[0]);
      assert(cfg.swizzle_g == gen10_cases[i].swizzle[1]);
      assert(cfg.swizzle_b == gen10_cases[i].swizzle[2]);
      assert(cfg.swizzle_a == gen10_cases[i].swizzle[3]);
      cfg.address = 0x100000;
      cfg.width = 256;
      cfg.height = 128;
      cfg.compressed = true;
      cfg.extended = true;
      cfg.acceleration_buffer = 0x200000;
      cfg.depth = 1;
      struct hk_native_texture_descriptor packed;
      assert(hk_pack_native_texture(10, &packed, &cfg));
   }
   uint32_t bad_mode = 0;
   assert(!hk_g17p_decompress_pack_mode(AGX_CHANNELS_R9G9B9E5, &bad_mode));
   assert(hk_g17p_decompress_image_type_supported(VK_IMAGE_TYPE_2D));
   assert(!hk_g17p_decompress_image_type_supported(VK_IMAGE_TYPE_3D));

   /* Verify Gen9 compressed AIL layout + PBE descriptor emission for the key
    * Gen9 targets (rgba8, rgba16f, rgba32f 1x 2D/array, d32f via R32_UINT
    * copy alias). 2x/4x MSAA colour compression is enabled across all native
    * AGX3B / Gen9 parts (agx_chip_native_agx3()), and the 2x/4x compressed
    * layout + PBE path is further exercised through
    * hk_hal200_compression_eligible() in test-hk-g17p-compression.c. */
   static const struct {
      enum pipe_format format;
      unsigned layers;
   } pbe_cases[] = {
      { PIPE_FORMAT_R8G8B8A8_UNORM, 1 },
      { PIPE_FORMAT_R8G8B8A8_UNORM, 4 },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, 1 },
      { PIPE_FORMAT_R32G32B32A32_FLOAT, 1 },
      { PIPE_FORMAT_R32G32B32A32_FLOAT, 6 },
      { PIPE_FORMAT_R32_UINT, 1 },
      { PIPE_FORMAT_R32_UINT, 4 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(pbe_cases); ++i) {
      struct ail_layout layout = {
         .policy = ail_layout_policy_for_descriptor_generation(
            agx_chip_descriptor_generation(AGX_CHIP_G16G)),
         .tiling = AIL_TILING_GPU,
         .compressed = true,
         .format = pbe_cases[i].format,
         .width_px = 512,
         .height_px = 512,
         .depth_px = pbe_cases[i].layers,
         .levels = 1,
         .sample_count_sa = 1,
         .renderable = true,
      };
      ail_make_miptree(&layout);
      assert(layout.policy == AIL_LAYOUT_POLICY_LEGACY);
      assert(layout.metadata_offset_B > 0);
      assert(layout.compression_layer_stride_B > 0);
      assert(layout.compression_layer_stride_B % AIL_CACHELINE == 0);
      assert(ail_is_level_logically_compressed(&layout, 0));

      const bool layered = pbe_cases[i].layers > 1;
      struct AGX_PBE pbe = pbe_header();
      pbe.dimension = layered ? AGX_TEXTURE_DIMENSION_2D_ARRAY
                              : AGX_TEXTURE_DIMENSION_2D;
      pbe.layout = AGX_LAYOUT_GPU;
      pbe.channels = ail_pixel_format[pbe_cases[i].format].channels;
      pbe.type = ail_pixel_format[pbe_cases[i].format].type;
      pbe.swizzle_r = AGX_CHANNEL_R;
      pbe.swizzle_g = AGX_CHANNEL_G;
      pbe.swizzle_b = AGX_CHANNEL_B;
      pbe.swizzle_a = AGX_CHANNEL_A;
      pbe.buffer = 0x100000;
      pbe.width = layout.width_px;
      pbe.height = layout.height_px;
      pbe.layers = pbe_cases[i].layers;
      pbe.levels = 1;
      pbe.level = 0;
      pbe.page_aligned_layers = layout.page_aligned_layers;
      pbe.compressed = true;
      pbe.extended = true;
      pbe.acceleration_buffer = 0x100000 + layout.metadata_offset_B;
      struct hk_native_pbe_descriptor packed_pbe;
      assert(hk_pack_native_pbe(
         agx_chip_descriptor_generation(AGX_CHIP_G16G), &packed_pbe, &pbe));
   }

   printf("AGX3 decompression: 21 kernels (G17P+G16G+G17G) + %u formats x 6 "
          "shapes + M5 16-byte spill + %zu HAL200 1x PBE layouts passed\n",
          format_count, ARRAY_SIZE(pbe_cases));
   return 0;
}
