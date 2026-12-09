/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "layout.h"

TEST(Layout, M5DepthStencilArrayPageStride)
{
   for (auto format : {PIPE_FORMAT_Z16_UNORM, PIPE_FORMAT_Z32_FLOAT,
                       PIPE_FORMAT_S8_UINT}) {
      struct ail_layout layout = {};
      layout.policy = AIL_LAYOUT_POLICY_M5;
      layout.tiling = AIL_TILING_TWIDDLED;
      layout.format = format;
      layout.width_px = 16;
      layout.height_px = 16;
      layout.depth_px = 4;
      layout.levels = 1;
      layout.sample_count_sa = 1;
      layout.renderable = true;
      ail_make_miptree(&layout);
      EXPECT_TRUE(layout.page_aligned_layers);
      EXPECT_EQ(layout.layer_stride_B, AIL_PAGESIZE);
      EXPECT_EQ(layout.size_B, 4u * AIL_PAGESIZE);
   }
}

TEST(Layout, M5SparseMipTailPageStride)
{
   struct ail_layout ordinary = {};
   ordinary.policy = AIL_LAYOUT_POLICY_M5;
   ordinary.tiling = AIL_TILING_GPU;
   ordinary.format = PIPE_FORMAT_R32_UINT;
   ordinary.width_px = 128;
   ordinary.height_px = 64;
   ordinary.depth_px = 1;
   ordinary.levels = 8;
   ordinary.sample_count_sa = 1;
   struct ail_layout sparse = ordinary;
   sparse.sparse_residency = true;
   ail_make_miptree(&ordinary);
   ail_make_miptree(&sparse);

   EXPECT_NE(ordinary.layer_stride_B % AIL_PAGESIZE, 0u);
   EXPECT_EQ(sparse.layer_stride_B % AIL_PAGESIZE, 0u);
   EXPECT_TRUE(sparse.page_aligned_layers);
   const unsigned tail = sparse.mip_tail_first_lod;
   EXPECT_LT(sparse.level_offsets_B[tail] / AIL_PAGESIZE,
             sparse.layer_stride_B / AIL_PAGESIZE);
   EXPECT_EQ(sparse.size_B, sparse.layer_stride_B);
   for (unsigned l = 0; l <= sparse.levels; ++l)
      EXPECT_EQ(ordinary.level_offsets_B[l], sparse.level_offsets_B[l]);
}

static struct ail_layout
m5_array(enum pipe_format format, unsigned layers, unsigned levels,
         bool writeable)
{
   struct ail_layout layout = {};
   layout.policy = AIL_LAYOUT_POLICY_M5;
   layout.tiling = AIL_TILING_GPU;
   layout.format = format;
   layout.width_px = 16;
   layout.height_px = 16;
   layout.depth_px = layers;
   layout.levels = levels;
   layout.sample_count_sa = 1;
   layout.writeable_image = writeable;
   return layout;
}

/* A layered store to a mipmapped array is a 3D store whose slice stride
 * follows a deeper mip chain; page-aligned layers hold it (layout.c). */
TEST(Layout, M5WriteableMipmappedArrayPageStride)
{
   struct ail_layout layout = m5_array(PIPE_FORMAT_R32_UINT, 6, 5, true);
   ail_make_miptree(&layout);
   EXPECT_TRUE(layout.page_aligned_layers);
   EXPECT_EQ(layout.layer_stride_B, AIL_PAGESIZE);
   EXPECT_EQ(layout.size_B, 6u * AIL_PAGESIZE);
}

TEST(Layout, M5CompactArrayStrides)
{
   /* Not writeable, or a single level: the compact stride stays. */
   struct ail_layout ro = m5_array(PIPE_FORMAT_R32_UINT, 6, 5, false);
   struct ail_layout one = m5_array(PIPE_FORMAT_R32_UINT, 6, 1, true);
   ail_make_miptree(&ro);
   ail_make_miptree(&one);
   EXPECT_FALSE(ro.page_aligned_layers);
   EXPECT_LT(ro.layer_stride_B, AIL_PAGESIZE);
   EXPECT_FALSE(one.page_aligned_layers);
   EXPECT_LT(one.layer_stride_B, AIL_PAGESIZE);
}

TEST(Layout, M5G18GDepthArrayStrides)
{
   /* G18G keeps compact depth layers, except for writeable mipmapped
    * arrays. */
   struct ail_layout flat = m5_array(PIPE_FORMAT_Z32_FLOAT, 4, 1, true);
   flat.renderable = true;
   flat.g18g = true;
   struct ail_layout mip = flat;
   mip.levels = 5;
   ail_make_miptree(&flat);
   ail_make_miptree(&mip);
   EXPECT_FALSE(flat.page_aligned_layers);
   EXPECT_LT(flat.layer_stride_B, AIL_PAGESIZE);
   EXPECT_TRUE(mip.page_aligned_layers);
   EXPECT_EQ(mip.layer_stride_B, AIL_PAGESIZE);
}

TEST(Layout, M5EightSampleGeometry)
{
   EXPECT_EQ(ail_effective_width_sa(37, 8), 74u);
   EXPECT_EQ(ail_effective_height_sa(19, 8), 76u);

   struct ail_tile rgba16f = ail_get_max_tile_size(128);
   EXPECT_EQ(rgba16f.width_el, 16u);
   EXPECT_EQ(rgba16f.height_el, 8u);

   struct ail_tile rgba32f = ail_get_max_tile_size(256);
   EXPECT_EQ(rgba32f.width_el, 8u);
   EXPECT_EQ(rgba32f.height_el, 8u);
}

TEST(Cubemap, Nonmipmapped)
{
   struct ail_layout layout = {
      .width_px = 512,
      .height_px = 512,
      .depth_px = 6,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, ALIGN_POT(512 * 512 * 4, 0x4000));
   EXPECT_EQ(layout.size_B, ALIGN_POT(512 * 512 * 4 * 6, 0x4000));
}

TEST(Cubemap, RoundsToOnePage)
{
   struct ail_layout layout = {
      .width_px = 63,
      .height_px = 63,
      .depth_px = 6,
      .sample_count_sa = 1,
      .levels = 6,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.level_offsets_B[0], 0);
   EXPECT_EQ(layout.level_offsets_B[1], 0x4000);
   EXPECT_EQ(layout.level_offsets_B[2], 0x5000);
   EXPECT_EQ(layout.level_offsets_B[3], 0x5400);
   EXPECT_EQ(layout.level_offsets_B[4], 0x5500);
   EXPECT_TRUE(layout.page_aligned_layers);
   EXPECT_EQ(layout.layer_stride_B, 0x8000);
   EXPECT_EQ(layout.size_B, 0x30000);
}

TEST(Linear, SmokeTestBuffer)
{
   struct ail_layout layout = {
      .width_px = 81946,
      .height_px = 1,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = PIPE_FORMAT_R8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, ALIGN_POT(81946, AIL_CACHELINE));
}

TEST(Miptree, AllMipLevels)
{
   struct ail_layout layout = {
      .width_px = 1024,
      .height_px = 1024,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 11,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, 0x555680);
   EXPECT_EQ(layout.sparse_folios_per_layer, 2);
   EXPECT_EQ(layout.sparse_table_size_B, 0x1000);
}

TEST(Miptree, SomeMipLevels)
{
   struct ail_layout layout = {
      .width_px = 1024,
      .height_px = 1024,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 4,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UINT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.size_B, 0x555680);
   EXPECT_EQ(layout.sparse_folios_per_layer, 2);
   EXPECT_EQ(layout.sparse_table_size_B, 0x1000);
}

TEST(Miptree, SmallPartialMiptree2DArray)
{
   struct ail_layout layout = {
      .width_px = 32,
      .height_px = 16,
      .depth_px = 64,
      .sample_count_sa = 1,
      .levels = 4,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, 0xc00);
   EXPECT_EQ(layout.size_B, 0x30000);
   EXPECT_EQ(layout.sparse_folios_per_layer, 1);
   EXPECT_EQ(layout.sparse_table_size_B, 0x20000);
}

TEST(Miptree, SmallPartialMiptree3D)
{
   struct ail_layout layout = {
      .width_px = 32,
      .height_px = 16,
      .depth_px = 64,
      .sample_count_sa = 1,
      .levels = 4,
      .mipmapped_z = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32_FLOAT,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(layout.layer_stride_B, 0xc80);
   EXPECT_EQ(layout.size_B, 0x32000);
   EXPECT_EQ(layout.sparse_folios_per_layer, 1);
   EXPECT_EQ(layout.sparse_table_size_B, 0x20000);
}

TEST(Linear, Packed422Rows)
{
   struct ail_layout layout = {
      .width_px = 130,
      .height_px = 3,
      .depth_px = 2,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = PIPE_FORMAT_R16G16_R16B16_422_UNORM,
   };
   ail_make_miptree(&layout);
   /* 65 eight-byte words per row, not 130 full RGBA texels. */
   EXPECT_EQ(layout.linear_stride_B, ALIGN_POT(520, AIL_CACHELINE));
   EXPECT_EQ(layout.layer_stride_B, layout.linear_stride_B * 3);
   EXPECT_EQ(layout.size_B, layout.layer_stride_B * 2);

   layout.linear_stride_B = 1024;
   ail_make_miptree(&layout);
   EXPECT_EQ(layout.layer_stride_B, 3072u);
   EXPECT_EQ(layout.size_B, 6144u);
}

/*
 * Compressed Interchange (DRM_FORMAT_MOD_APPLE_INTERCHANGE; gated per chip by
 * AGX_CAP_GEN9_2D_COMPRESSION).  The macroblock row pitch, data size
 * and header offset are the contract with appledrm, which lays out
 * pitch == ceil(w/16)*1024, header offset == data size and a buffer
 * of at least data + (8 << (log2ceil(tiles_x) + log2ceil(tiles_y))) bytes.
 * appledrm derives that layout itself and ignores the framebuffer pitch, but
 * DRM core checks (height - 1) * pitch + width * cpp against the buffer, so
 * the pitch handed to the window system is per pixel row: a sixteenth of the
 * macroblock row.
 */
static void
check_interchange(unsigned w, unsigned h,
                  enum pipe_format format = PIPE_FORMAT_B8G8R8A8_UNORM)
{
   struct ail_layout layout = {
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_INTERCHANGE,
      .compressed = true,
      .format = format,
      .renderable = true,
   };

   ail_make_miptree(&layout);

   EXPECT_EQ(util_format_get_blocksize(format), 4u);
   const unsigned tx = DIV_ROUND_UP(w, 16), ty = DIV_ROUND_UP(h, 16);
   const uint64_t pitch = tx * 1024;
   const uint64_t data = ty * pitch;
   const uint64_t kernel_header =
      8ull << (util_logbase2_ceil(tx) + util_logbase2_ceil(ty));

   EXPECT_EQ(ail_get_interchange_stride_B(&layout), pitch);
   EXPECT_EQ(ail_get_wsi_stride_B(&layout, 0), pitch / 16);
   EXPECT_LE((h - 1) * (pitch / 16) + w * 4, layout.size_B);
   EXPECT_EQ(layout.level_offsets_B[0], 0u);
   EXPECT_EQ(ail_get_level_size_B(&layout, 0), data);
   EXPECT_EQ(layout.layer_stride_B, data);
   EXPECT_EQ(layout.metadata_offset_B, data);
   EXPECT_EQ(layout.tilesize_el[0].width_el, 16u);
   EXPECT_EQ(layout.tilesize_el[0].height_el, 16u);
   EXPECT_EQ(layout.stride_el[0], tx * 16);
   EXPECT_FALSE(layout.page_aligned_layers);
   EXPECT_TRUE(ail_is_level_logically_compressed(&layout, 0));
   EXPECT_FALSE(ail_is_level_twiddled_uncompressed(&layout, 0));
   EXPECT_EQ(layout.metadata_offset_B % 128, 0u);
   /* Mesa's metadata covers what DCP reads. */
   EXPECT_GE(layout.compression_layer_stride_B, kernel_header);
   EXPECT_EQ(layout.size_B, ALIGN_POT(data + layout.compression_layer_stride_B, 128));
   EXPECT_GE(layout.size_B, data + kernel_header);
}

TEST(Interchange, Neo2408x1506)
{
   check_interchange(2408, 1506);
}

TEST(Interchange, OddSizes)
{
   check_interchange(256, 128);
   check_interchange(33, 17);
   check_interchange(1920, 1080);
   check_interchange(16384, 16);
}

TEST(Interchange, TenBitFormats)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_B8G8R8A8_UNORM,
      PIPE_FORMAT_B8G8R8X8_UNORM,
      PIPE_FORMAT_R8G8B8A8_UNORM,
      PIPE_FORMAT_R8G8B8X8_UNORM,
      PIPE_FORMAT_B10G10R10A2_UNORM,
      PIPE_FORMAT_B10G10R10X2_UNORM,
      PIPE_FORMAT_R10G10B10A2_UNORM,
      PIPE_FORMAT_R10G10B10X2_UNORM,
   };
   static const unsigned dims[][2] = {
      {2408, 1506},
      {3456, 2234},
      {256, 128},
      {33, 17},
      {1920, 1080},
      {16384, 16},
   };
   for (enum pipe_format fmt : formats) {
      for (const auto &d : dims)
         check_interchange(d[0], d[1], fmt);
   }
}

TEST(Interchange, Modifier)
{
   EXPECT_EQ(DRM_FORMAT_MOD_APPLE_GPU_TILED, 0x0c00000000000001ull);
   EXPECT_EQ(DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED, 0x0c00000000000002ull);
   EXPECT_EQ(DRM_FORMAT_MOD_APPLE_INTERCHANGE, 0x0c00000000000003ull);
   EXPECT_EQ(ail_drm_modifier_to_tiling(DRM_FORMAT_MOD_APPLE_INTERCHANGE),
             AIL_TILING_INTERCHANGE);
   EXPECT_TRUE(ail_is_drm_modifier_compressed(DRM_FORMAT_MOD_APPLE_INTERCHANGE));
}

TEST(G17PLayout, CompressedMipmapped2DArray)
{
   struct ail_layout layout = {
      .width_px = 128,
      .height_px = 128,
      .depth_px = 4,
      .sample_count_sa = 1,
      .policy = AIL_LAYOUT_POLICY_LEGACY,
      .levels = 8,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .renderable = true,
   };
   ail_make_miptree(&layout);

   EXPECT_TRUE(layout.page_aligned_layers);
   EXPECT_EQ(layout.layer_stride_B % AIL_PAGESIZE, 0u);
   EXPECT_EQ(layout.metadata_offset_B,
             (uint64_t)layout.layer_stride_B * layout.depth_px);
   EXPECT_GT(layout.compression_layer_stride_B, 0u);
   EXPECT_EQ(layout.compression_layer_stride_B % AIL_CACHELINE, 0u);
   EXPECT_EQ(layout.size_B,
             layout.metadata_offset_B +
                (uint64_t)layout.compression_layer_stride_B * layout.depth_px);

   /* Levels 0..3 (128x128 down to 16x16) are compressed; tail levels 4..7
    * (< 16x16) are logically uncompressed. */
   for (unsigned l = 0; l < layout.levels; ++l) {
      const bool expect_comp = l < 4;
      EXPECT_EQ(ail_is_level_logically_compressed(&layout, l), expect_comp);
      if (expect_comp && l > 0) {
         EXPECT_GT(layout.level_offsets_compressed_B[l],
                   layout.level_offsets_compressed_B[l - 1]);
      }
      if (expect_comp) {
         EXPECT_EQ(layout.level_offsets_compressed_B[l] % AIL_CACHELINE, 0u);
         for (unsigned layer = 0; layer < layout.depth_px; ++layer) {
            const uint64_t meta =
               layout.metadata_offset_B +
               (uint64_t)layer * layout.compression_layer_stride_B +
               layout.level_offsets_compressed_B[l];
            EXPECT_LT(meta, layout.size_B);
         }
      }
      for (unsigned layer = 0; layer < layout.depth_px; ++layer) {
         const uint64_t body = ail_get_layer_level_B(&layout, layer, l);
         EXPECT_LT(body, layout.metadata_offset_B);
      }
   }
}

TEST(M5Layout, CompressedOneByteMipAlignment)
{
   struct ail_layout m5_r8 = {
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .sample_count_sa = 1,
      .policy = AIL_LAYOUT_POLICY_M5,
      .levels = 8,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8_UNORM,
      .renderable = true,
   };
   ail_make_miptree(&m5_r8);

   /* Level 2 is 32x32 (1 KiB of texels), followed by compressed level 3
    * (16x16); M5 hardware places level 3 2 KiB after level 2. */
   EXPECT_EQ(m5_r8.level_offsets_B[3] - m5_r8.level_offsets_B[2], 2048u);

   /* Legacy policy keeps the 1 KiB spacing, and 4-byte formats on M5 are
    * unchanged. */
   struct ail_layout legacy_r8 = m5_r8;
   memset(legacy_r8.level_offsets_B, 0, sizeof(legacy_r8.level_offsets_B));
   legacy_r8.policy = AIL_LAYOUT_POLICY_LEGACY;
   ail_make_miptree(&legacy_r8);
   EXPECT_EQ(legacy_r8.level_offsets_B[3] - legacy_r8.level_offsets_B[2], 1024u);

   struct ail_layout m5_rgba8 = {
      .width_px = 257,
      .height_px = 255,
      .depth_px = 1,
      .sample_count_sa = 1,
      .policy = AIL_LAYOUT_POLICY_M5,
      .levels = 9,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .renderable = true,
   };
   ail_make_miptree(&m5_rgba8);
   /* Level 4 is 16x15 (1 KiB of texels), followed by uncompressed level 5. */
   EXPECT_EQ(m5_rgba8.level_offsets_B[5] - m5_rgba8.level_offsets_B[4], 1024u);
}

TEST(M5Layout, CompressedOneByteMipAlignmentArray)
{
   /* A mipmapped one-byte 2D array keeps the 2 KiB compressed-level
    * placement in every layer: each level that a compressed level follows
    * starts the next one on a 2 KiB boundary, and the tail after the last
    * compressed level keeps the cache-line spacing. */
   struct ail_layout m5_r8 = {
      .width_px = 256,
      .height_px = 256,
      .depth_px = 4,
      .sample_count_sa = 1,
      .policy = AIL_LAYOUT_POLICY_M5,
      .levels = 9,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8_UINT,
      .renderable = true,
   };
   ail_make_miptree(&m5_r8);

   for (unsigned l = 0; l + 1 < m5_r8.levels; ++l) {
      if (ail_is_level_logically_compressed(&m5_r8, l + 1)) {
         EXPECT_EQ(m5_r8.level_offsets_B[l + 1] % 2048, 0u) << "level " << l + 1;
      }
   }
   /* Level 3 is 32x32 (1 KiB), level 4 (16x16) is the last compressed one. */
   EXPECT_TRUE(ail_is_level_logically_compressed(&m5_r8, 4));
   EXPECT_FALSE(ail_is_level_logically_compressed(&m5_r8, 5));
   EXPECT_EQ(m5_r8.level_offsets_B[4] - m5_r8.level_offsets_B[3], 2048u);
   EXPECT_EQ(m5_r8.level_offsets_B[5] - m5_r8.level_offsets_B[4], 256u);

   /* Every layer starts on a page and sees the same level placement. */
   EXPECT_TRUE(m5_r8.page_aligned_layers);
   EXPECT_EQ(m5_r8.layer_stride_B % AIL_PAGESIZE, 0u);
   for (unsigned layer = 1; layer < m5_r8.depth_px; ++layer) {
      EXPECT_EQ(ail_get_layer_level_B(&m5_r8, layer, 4) -
                   ail_get_layer_level_B(&m5_r8, layer, 3),
                2048u);
   }

   /* A 3D volume (mipmapped_z) has no compressed mip chain on M5 and keeps
    * the legacy spacing. */
   struct ail_layout m5_r8_3d = m5_r8;
   memset(m5_r8_3d.level_offsets_B, 0, sizeof(m5_r8_3d.level_offsets_B));
   m5_r8_3d.mipmapped_z = true;
   struct ail_layout legacy_3d = m5_r8_3d;
   legacy_3d.policy = AIL_LAYOUT_POLICY_LEGACY;
   ail_make_miptree(&m5_r8_3d);
   ail_make_miptree(&legacy_3d);
   for (unsigned l = 0; l < m5_r8_3d.levels; ++l)
      EXPECT_EQ(m5_r8_3d.level_offsets_B[l], legacy_3d.level_offsets_B[l]);
}

TEST(LargeImages, CompressedArrayMetadataOffset64)
{
   /* 4096x4096x64 RGBA8 occupies exactly 4 GiB before compression metadata. */
   struct ail_layout exact_4gib = {
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 64,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .renderable = true,
   };
   ail_make_miptree(&exact_4gib);

   const uint64_t expected_4gib = UINT64_C(4) * 1024 * 1024 * 1024;
   EXPECT_EQ(exact_4gib.layer_stride_B, UINT64_C(64) * 1024 * 1024);
   EXPECT_EQ(exact_4gib.metadata_offset_B, expected_4gib);
   EXPECT_GT(exact_4gib.compression_layer_stride_B, 0u);
   EXPECT_EQ(exact_4gib.size_B,
             exact_4gib.metadata_offset_B +
                exact_4gib.compression_layer_stride_B * exact_4gib.depth_px);

   /* 8192x8192x68 RGBA8 occupies 17 GiB before compression metadata. */
   struct ail_layout over_4gib = {
      .width_px = 8192,
      .height_px = 8192,
      .depth_px = 68,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = true,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .renderable = true,
   };
   ail_make_miptree(&over_4gib);

   const uint64_t expected_body =
      over_4gib.layer_stride_B * over_4gib.depth_px;
   EXPECT_GT(expected_body, expected_4gib);
   EXPECT_EQ(over_4gib.metadata_offset_B, expected_body);
   EXPECT_EQ(over_4gib.size_B,
             over_4gib.metadata_offset_B +
                over_4gib.compression_layer_stride_B * over_4gib.depth_px);
}

TEST(LargeImages, GpuTiledLevelOver4GiB)
{
   const uint64_t gib4 = UINT64_C(4) * 1024 * 1024 * 1024;

   /* 16384x16384 RGBA32F level 0 is exactly 4 GiB. */
   struct ail_layout single = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&single);

   EXPECT_EQ(single.level_offsets_B[0], 0u);
   EXPECT_EQ(single.level_offsets_B[1], gib4);
   EXPECT_EQ(ail_get_level_size_B(&single, 0), gib4);
   EXPECT_EQ(single.layer_stride_B, gib4);
   EXPECT_EQ(single.size_B, gib4);

   /* Full mip chain keeps 64-bit level offsets and sizes past 4 GiB. */
   struct ail_layout mipmapped = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 15,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&mipmapped);

   EXPECT_EQ(mipmapped.level_offsets_B[1], gib4);
   EXPECT_EQ(ail_get_level_offset_B(&mipmapped, 1), gib4);
   EXPECT_EQ(ail_get_level_size_B(&mipmapped, 0), gib4);
   EXPECT_EQ(ail_get_level_size_B(&mipmapped, 1), gib4 / 4);
   EXPECT_GT(mipmapped.size_B, gib4 + gib4 / 4);

   /* 8192x8192 RGBA32F 4x MSAA is also 4 GiB in level 0. */
   struct ail_layout msaa4 = {
      .width_px = 8192,
      .height_px = 8192,
      .depth_px = 1,
      .sample_count_sa = 4,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&msaa4);
   EXPECT_EQ(msaa4.size_B, gib4);
   EXPECT_EQ(ail_get_level_size_B(&msaa4, 0), gib4);
}

TEST(LargeImages, TwiddledLevelOver4GiB)
{
   const uint64_t gib4 = UINT64_C(4) * 1024 * 1024 * 1024;

   struct ail_layout twiddled = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_TWIDDLED,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&twiddled);

   EXPECT_EQ(twiddled.level_offsets_B[1], gib4);
   EXPECT_EQ(ail_get_level_size_B(&twiddled, 0), gib4);
   EXPECT_EQ(twiddled.layer_stride_B, gib4);
   EXPECT_EQ(twiddled.mip_tail_stride, gib4);
   EXPECT_EQ(twiddled.size_B, gib4);
}

TEST(LargeImages, ElementAndBlockOffsets64)
{
   /* 4096x4096x24 RGBA32F: 256 MiB per layer, layer 20 starts at 5 GiB. */
   struct ail_layout tiled = {
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 24,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&tiled);

   const uint64_t layer_base = UINT64_C(20) * tiled.layer_stride_B;
   EXPECT_GT(layer_base, UINT64_C(4) * 1024 * 1024 * 1024);
   EXPECT_EQ(ail_get_twiddled_block_B(&tiled, 0, 0, 0, 20), layer_base);
   EXPECT_EQ(ail_get_tiled_element_B(&tiled, 0, 0, 0, 20), layer_base);
   EXPECT_EQ(ail_get_twiddled_block_B(&tiled, 0, 32, 32, 20),
             layer_base + ail_get_twiddled_block_B(&tiled, 0, 32, 32, 0));
   EXPECT_EQ(ail_get_tiled_element_B(&tiled, 0, 37, 41, 20),
             layer_base + ail_get_tiled_element_B(&tiled, 0, 37, 41, 0));

   struct ail_layout linear = {
      .width_px = 4096,
      .height_px = 4096,
      .depth_px = 24,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_LINEAR,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&linear);

   const uint64_t linear_layer_base = UINT64_C(20) * linear.layer_stride_B;
   EXPECT_EQ(ail_get_linear_pixel_B(&linear, 0, 5, 7, 20),
             linear_layer_base + 7ULL * linear.linear_stride_B + 5ULL * 16);
}

TEST(LargeImages, SparseTableSize64)
{
   /* 16384x16384x2048 RGBA32F: 1024 folios/layer * 2048 layers * 2048 B = 4 GiB. */
   struct ail_layout sparse = {
      .width_px = 16384,
      .height_px = 16384,
      .depth_px = 2048,
      .sample_count_sa = 1,
      .levels = 1,
      .sparse_residency = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
   };
   ail_make_miptree(&sparse);

   EXPECT_EQ(sparse.sparse_folios_per_layer, 1024u);
   EXPECT_EQ(sparse.sparse_table_size_B,
             UINT64_C(1024) * 2048 * AIL_FOLIO_SIZE_B);

   /* Beyond 4 GiB of sparse page table (2049 layers of 4 GiB each),
    * layer 2048 starts at element index 2^30 (byte offset 4 GiB). */
   struct ail_layout sparse_over4 = sparse;
   sparse_over4.depth_px = 2049;
   ail_make_miptree(&sparse_over4);
   const uint64_t idx_4gib =
      ail_page_to_sparse_index_el(&sparse_over4, 2048, 0);
   EXPECT_EQ(idx_4gib, UINT64_C(2048) * 1024 * AIL_FOLIO_SIZE_EL);
   EXPECT_EQ(idx_4gib * AIL_SPARSE_ELSIZE_B,
             UINT64_C(4) * 1024 * 1024 * 1024);

   /* Beyond 2^32 sparse elements (8193 layers), the element index itself
    * exceeds 32 bits. */
   struct ail_layout sparse_over32_el = sparse;
   sparse_over32_el.depth_px = 8193;
   ail_make_miptree(&sparse_over32_el);
   const uint64_t idx_over32 =
      ail_page_to_sparse_index_el(&sparse_over32_el, 8192, 0);
   EXPECT_EQ(idx_over32, UINT64_C(8192) * 1024 * AIL_FOLIO_SIZE_EL);
   EXPECT_EQ(idx_over32 * AIL_SPARSE_ELSIZE_B,
             UINT64_C(16) * 1024 * 1024 * 1024);
}
