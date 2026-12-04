/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#ifndef __OPENCL_C_VERSION__
#include <stdint.h>
#endif

#define AGX3_R11_SUBTILE_NO_RAW ((uint32_t)-1)

/* M5 32bpp, 16x16 compression tiles contain eight 8x4 subtiles. The
 * metadata bytes follow the high three bits of the full-tile Morton index.
 */
static inline uint32_t
agx3_r11_subtile_index(uint32_t x, uint32_t y)
{
   return ((y >> 2) & 1u) | (((x >> 3) & 1u) << 1) | (((y >> 3) & 1u) << 2);
}

static inline uint32_t
agx3_r11_raw_subtile_offset_B(uint64_t metadata, uint32_t x, uint32_t y)
{
   /* Only interpret 7-bit sizes. They bound the whole stream to 1024 B.
    * Metadata outside that encoding must go through the texture unit.
    */
   const uint32_t lo = (uint32_t)metadata;
   const uint32_t hi = (uint32_t)(metadata >> 32);
   if ((lo | hi) & 0x80808080u)
      return AGX3_R11_SUBTILE_NO_RAW;

   const uint32_t subtile = agx3_r11_subtile_index(x, y);
   const uint32_t modes = subtile < 4 ? lo : hi;
   if (((modes >> (8 * (subtile & 3))) & 0xffu) != 0x7fu)
      return AGX3_R11_SUBTILE_NO_RAW;

   /* Each preceding subtile's byte encodes its length minus one. */
   uint32_t offset_B = 0;
#ifdef __OPENCL_C_VERSION__
#pragma unroll
#endif
   for (uint32_t j = 0; j < 7; ++j) {
      const uint32_t size_B = ((metadata >> (8 * j)) & 0xffu) + 1;
      offset_B += j < subtile ? size_B : 0;
   }
   return offset_B;
}
