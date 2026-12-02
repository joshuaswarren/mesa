/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify the HAL200/AGX3B compute imageblock buffer-to-image upload helpers:
 * format eligibility, row pitch validation, 32x32 tile-alignment gating,
 * 8x32 uvec4 fast-path admission, and bit-exact pixel coverage simulation for
 * both the 8x32 uvec4 and 32x8 scalar kernels.
 */
#include "hk_g17p_meta_copy_core.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

#define EXPECT(cond, ...)                                                      \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void
check_formats(void)
{
   static const VkFormat rgba8_formats[] = {
      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_SNORM,
      VK_FORMAT_R8G8B8A8_UINT,
      VK_FORMAT_R8G8B8A8_SINT,
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_UNORM,
      VK_FORMAT_B8G8R8A8_SNORM,
      VK_FORMAT_B8G8R8A8_UINT,
      VK_FORMAT_B8G8R8A8_SINT,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_A8B8G8R8_UNORM_PACK32,
      VK_FORMAT_A8B8G8R8_SNORM_PACK32,
      VK_FORMAT_A8B8G8R8_UINT_PACK32,
      VK_FORMAT_A8B8G8R8_SINT_PACK32,
      VK_FORMAT_A8B8G8R8_SRGB_PACK32,
   };
   for (unsigned i = 0; i < sizeof(rgba8_formats) / sizeof(rgba8_formats[0]);
        ++i) {
      EXPECT(hk_g17p_block_upload_view_format(rgba8_formats[i]) ==
                VK_FORMAT_R8G8B8A8_UINT,
             "rgba8-class format %u did not map to R8G8B8A8_UINT",
             rgba8_formats[i]);
   }

   static const VkFormat r32_formats[] = {
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32_SINT,
      VK_FORMAT_R32_SFLOAT,
   };
   for (unsigned i = 0; i < sizeof(r32_formats) / sizeof(r32_formats[0]); ++i) {
      EXPECT(hk_g17p_block_upload_view_format(r32_formats[i]) ==
                VK_FORMAT_R32_UINT,
             "r32-class format %u did not map to R32_UINT", r32_formats[i]);
   }

   static const VkFormat rejected[] = {
      VK_FORMAT_UNDEFINED,
      VK_FORMAT_R8_UNORM,
      VK_FORMAT_R8G8_UNORM,
      VK_FORMAT_R16_UINT,
      VK_FORMAT_R16G16_UINT,
      VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R32G32_SFLOAT,
      VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      VK_FORMAT_D32_SFLOAT,
      VK_FORMAT_BC7_UNORM_BLOCK,
   };
   for (unsigned i = 0; i < sizeof(rejected) / sizeof(rejected[0]); ++i) {
      EXPECT(hk_g17p_block_upload_view_format(rejected[i]) ==
                VK_FORMAT_UNDEFINED,
             "unsupported format %u admitted", rejected[i]);
   }
}

static void
expect_pitch(uint32_t width, uint32_t row_length, bool ok, uint32_t pitch)
{
   uint32_t got = 0xdeadbeef;
   const bool got_ok = hk_g17p_block_upload_row_pitch(width, row_length, &got);
   EXPECT(got_ok == ok && (!ok || got == pitch),
          "width %u row length %u: got %s %u, want %s %u", width, row_length,
          got_ok ? "pitch" : "refused", got, ok ? "pitch" : "refused", pitch);
}

static void
check_pitches(void)
{
   expect_pitch(4096, 0, true, 16384);
   expect_pitch(2048, 2048, true, 8192);
   expect_pitch(1, 0, true, 4);
   expect_pitch(129, 1024, true, 4096);
   expect_pitch(3840, 4096, true, 16384);
   expect_pitch(2048, 2047, false, 0);
   expect_pitch(0, 0, false, 0);
   expect_pitch(16384, 131072, true, 524288);
   expect_pitch(1, (1u << 30) - 1, true, UINT32_MAX - 3);
   expect_pitch(1, 1u << 30, false, 0);
   expect_pitch(4096, UINT32_MAX, false, 0);
}

static void
check_regions(void)
{
   /* Whole levels of arbitrary dimensions */
   EXPECT(hk_g17p_block_upload_region_aligned(4096, 4096, 0, 0, 4096, 4096),
          "4096x4096 whole level rejected");
   EXPECT(hk_g17p_block_upload_region_aligned(129, 127, 0, 0, 129, 127),
          "129x127 whole level rejected");
   EXPECT(hk_g17p_block_upload_region_aligned(1920, 1080, 0, 0, 1920, 1080),
          "1920x1080 whole level rejected");
   EXPECT(hk_g17p_block_upload_region_aligned(16, 16, 0, 0, 16, 16),
          "16x16 whole level rejected");

   /* Tile-aligned interior sub-rectangle and edge-reaching sub-rectangle */
   EXPECT(hk_g17p_block_upload_region_aligned(128, 128, 32, 64, 64, 32),
          "32-aligned interior sub-rect rejected");
   EXPECT(hk_g17p_block_upload_region_aligned(100, 100, 32, 32, 68, 68),
          "32-aligned edge-reaching sub-rect rejected");

   /* Unaligned offsets or partial non-edge extents must fall back */
   EXPECT(!hk_g17p_block_upload_region_aligned(128, 128, 16, 0, 64, 64),
          "non-32 x offset admitted");
   EXPECT(!hk_g17p_block_upload_region_aligned(128, 128, 0, 1, 64, 64),
          "non-32 y offset admitted");
   EXPECT(!hk_g17p_block_upload_region_aligned(100, 100, 32, 0, 50, 100),
          "partial non-edge width admitted");
   EXPECT(!hk_g17p_block_upload_region_aligned(100, 100, 0, 32, 100, 50),
          "partial non-edge height admitted");
   EXPECT(!hk_g17p_block_upload_region_aligned(100, 100, -32, 0, 32, 32),
          "negative x offset admitted");
   EXPECT(!hk_g17p_block_upload_region_aligned(100, 100, 32, 0, 70, 32),
          "out-of-bounds width admitted");
}

static void
check_vec4_gate(void)
{
   EXPECT(hk_g17p_block_upload_use_vec4(0x10000, 4096 * 4, 4096, 4096),
          "4096x4096 aligned vec4 rejected");
   EXPECT(hk_g17p_block_upload_use_vec4(0x10000, 1920 * 4, 1920, 1080),
          "1920x1080 aligned vec4 rejected");
   EXPECT(hk_g17p_block_upload_use_vec4(0x10000, 100 * 4, 100, 100),
          "100x100 multiple-of-4 width rejected");
   EXPECT(hk_g17p_block_upload_use_vec4(0x10000, 16, 4, 1),
          "4x1 minimum vec4 rejected");

   /* Unaligned address, unaligned pitch, non-multiple-of-4 width, or 32-bit
    * uvec4 index overflow must route to the 32x8 scalar kernel. */
   EXPECT(!hk_g17p_block_upload_use_vec4(0, 16384, 4096, 4096),
          "null src admitted");
   EXPECT(!hk_g17p_block_upload_use_vec4(0x10004, 16384, 4096, 4096),
          "4B-aligned src admitted for vec4");
   EXPECT(!hk_g17p_block_upload_use_vec4(0x10000, 16388, 4096, 4096),
          "non-16B pitch admitted for vec4");
   EXPECT(!hk_g17p_block_upload_use_vec4(0x10000, 132 * 4, 129, 127),
          "non-multiple-of-4 width admitted for vec4");
   EXPECT(!hk_g17p_block_upload_use_vec4(0x10000, 16, 2, 16),
          "width < 4 admitted for vec4");
   EXPECT(!hk_g17p_block_upload_use_vec4(0x10000, UINT32_MAX - 15u, 4, 64),
          "32-bit uvec4 index overflow admitted");
}

static void
simulate_upload(uint32_t mip_w, uint32_t mip_h, uint32_t dst_x0,
                uint32_t dst_y0, uint32_t width, uint32_t height,
                uint32_t row_length, uint64_t src_addr)
{
   uint32_t row_pitch_B = 0;
   EXPECT(hk_g17p_block_upload_region_aligned(mip_w, mip_h, (int32_t)dst_x0,
                                              (int32_t)dst_y0, width, height),
          "region (%u,%u)+%ux%u in %ux%u failed alignment", dst_x0, dst_y0,
          width, height, mip_w, mip_h);
   EXPECT(hk_g17p_block_upload_row_pitch(width, row_length, &row_pitch_B),
          "row pitch failed");

   const bool vec4 =
      hk_g17p_block_upload_use_vec4(src_addr, row_pitch_B, width, height);
   const bool exact_tile = (width & 31u) == 0 && (height & 31u) == 0;
   const uint32_t row_texels = row_pitch_B / 4u;
   const size_t src_texels = (size_t)(height - 1u) * row_texels + width;

   uint32_t *src = calloc(src_texels, sizeof(uint32_t));
   uint32_t *dst = calloc((size_t)mip_w * mip_h, sizeof(uint32_t));
   uint8_t *hits = calloc((size_t)mip_w * mip_h, 1);

   for (uint32_t y = 0; y < height; ++y) {
      for (uint32_t x = 0; x < width; ++x)
         src[(size_t)y * row_texels + x] = 0x5A000000u | (y << 12) | x;
   }
   for (uint32_t i = 0; i < mip_w * mip_h; ++i)
      dst[i] = 0xDEADBEEFu;

   const uint32_t groups_x = (width + 31u) / 32u;
   const uint32_t groups_y = (height + 31u) / 32u;

   for (uint32_t wy = 0; wy < groups_y; ++wy) {
      for (uint32_t wx = 0; wx < groups_x; ++wx) {
         uint32_t tile[32][32];
         uint8_t tile_hits[32][32];
         memset(tile, 0, sizeof(tile));
         memset(tile_hits, 0, sizeof(tile_hits));

         if (vec4) {
            const uint32_t pitch_vec4 = row_pitch_B >> 4;
            for (uint32_t ly = 0; ly < 32; ++ly) {
               for (uint32_t lx = 0; lx < 8; ++lx) {
                  uint32_t x_vec4 = (wx << 3) | lx;
                  uint32_t y = (wy << 5) | ly;
                  if (!exact_tile) {
                     if (x_vec4 > (width >> 2) - 1u)
                        x_vec4 = (width >> 2) - 1u;
                     if (y > height - 1u)
                        y = height - 1u;
                  }
                  const uint32_t idx_vec4 = y * pitch_vec4 + x_vec4;
                  const size_t base = (size_t)idx_vec4 * 4u;
                  EXPECT(base + 3u < src_texels,
                         "vec4 load OOB: %zu >= %zu", base + 3u, src_texels);
                  for (uint32_t i = 0; i < 4; ++i) {
                     tile[ly][(lx << 2) | i] = src[base + i];
                     tile_hits[ly][(lx << 2) | i]++;
                  }
               }
            }
         } else {
            for (uint32_t ly = 0; ly < 8; ++ly) {
               for (uint32_t lx = 0; lx < 32; ++lx) {
                  uint32_t x = (wx << 5) + lx;
                  if (!exact_tile && x > width - 1u)
                     x = width - 1u;
                  for (uint32_t r = 0; r < 4; ++r) {
                     const uint32_t ty = ly + r * 8u;
                     uint32_t y = (wy << 5) + ty;
                     if (!exact_tile && y > height - 1u)
                        y = height - 1u;
                     const size_t off = (size_t)y * row_texels + x;
                     EXPECT(off < src_texels, "scalar load OOB: %zu >= %zu",
                            off, src_texels);
                     tile[ty][lx] = src[off];
                     tile_hits[ty][lx]++;
                  }
               }
            }
         }

         /* Every texel of the 32x32 imageblock must be written exactly once
          * before the workgroup barrier and PBE block store. */
         for (uint32_t ty = 0; ty < 32; ++ty) {
            for (uint32_t tx = 0; tx < 32; ++tx) {
               EXPECT(tile_hits[ty][tx] == 1,
                      "tile (%u,%u) pixel (%u,%u) written %u times", wx, wy,
                      tx, ty, tile_hits[ty][tx]);
               const uint32_t px = dst_x0 + (wx << 5) + tx;
               const uint32_t py = dst_y0 + (wy << 5) + ty;
               if (px < mip_w && py < mip_h) {
                  dst[(size_t)py * mip_w + px] = tile[ty][tx];
                  hits[(size_t)py * mip_w + px]++;
               }
            }
         }
      }
   }

   for (uint32_t py = 0; py < mip_h; ++py) {
      for (uint32_t px = 0; px < mip_w; ++px) {
         const bool inside = px >= dst_x0 && px < dst_x0 + width &&
                             py >= dst_y0 && py < dst_y0 + height;
         const uint8_t want_hits = inside ? 1 : 0;
         EXPECT(hits[(size_t)py * mip_w + px] == want_hits,
                "pixel (%u,%u) hits=%u want=%u", px, py,
                hits[(size_t)py * mip_w + px], want_hits);
         const uint32_t want =
            inside ? src[(size_t)(py - dst_y0) * row_texels + (px - dst_x0)]
                   : 0xDEADBEEFu;
         EXPECT(dst[(size_t)py * mip_w + px] == want,
                "pixel (%u,%u) got=0x%x want=0x%x", px, py,
                dst[(size_t)py * mip_w + px], want);
      }
   }

   free(src);
   free(dst);
   free(hits);
}

int
main(void)
{
   check_formats();
   check_pitches();
   check_regions();
   check_vec4_gate();

   /* Exact-tile 8x32 vec4, partial-tile 8x32 vec4, padded pitch, sub-rect,
    * unaligned buffer address, and non-multiple-of-4 scalar fallback. */
   simulate_upload(128, 128, 0, 0, 128, 128, 0, 0x10000);
   simulate_upload(100, 76, 0, 0, 100, 76, 128, 0x10000);
   simulate_upload(128, 128, 32, 64, 64, 32, 80, 0x10000);
   simulate_upload(100, 100, 32, 32, 68, 68, 72, 0x10000);
   simulate_upload(129, 127, 0, 0, 129, 127, 137, 0x10000);
   simulate_upload(128, 128, 0, 0, 128, 128, 0, 0x10004);
   simulate_upload(100, 76, 0, 0, 100, 76, 101, 0x10000);

   if (failures) {
      fprintf(stderr, "%u failure(s)\n", failures);
      return 1;
   }
   printf("hk_g17p_block_upload: OK\n");
   return 0;
}
