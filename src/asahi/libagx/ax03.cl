/*
 * Copyright 2026 Asahi Linux contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl.h"

/*
 * AX03 (DRM_FORMAT_MOD_APPLE_INTERCHANGE, 10-bit 4:2:0) to linear P010 decode.
 *
 * One work-item decodes one 8x4 sub-block. Y has 32 sub-blocks per 32x32 tile
 * (1280-byte slot, 32 metadata bytes per tile). UV has 8 sub-blocks per 16x16
 * CbCr tile (640-byte slot, 8 metadata bytes per tile). Payload of sub-block k
 * starts at the sum of the sizes of sub-blocks 0..k-1 of the same tile.
 *
 * Bounds: metadata is read only inside meta_words. Payload bytes are read
 * only inside the sub-block's declared length, the tile's own slot and
 * data_words; bytes outside read as zero (a partial end word is masked), so
 * malformed metadata gives wrong pixels, never an out-of-range access or a
 * read of a neighbour's payload. Writes go only to pixels inside
 * out_w x out_h.
 *
 * Output samples are code << 6 (P010). The Y plane is R16, the UV plane R16G16
 * (Cb low, Cr high), both linear with dst_stride_B bytes per row.
 */

struct ax03_reader {
   global const uint *data;
   uint w, end_B, rb, w0, w1;
};

/* Word i with every byte at or past end_B read as zero. */
static uint
ax03_word(global const uint *data, uint i, uint end_B)
{
   uint end_w = end_B >> 2;
   if (i < end_w)
      return data[i];
   if (i == end_w && (end_B & 3))
      return data[i] & ((1u << ((end_B & 3) * 8)) - 1u);
   return 0;
}

static void
ax03_rinit(struct ax03_reader *r, global const uint *data, uint byte_addr,
           uint end_B)
{
   r->data = data;
   r->end_B = end_B;
   r->w = byte_addr >> 2;
   r->rb = (byte_addr & 3) * 8;
   r->w0 = ax03_word(data, r->w, end_B);
   r->w1 = ax03_word(data, r->w + 1, end_B);
}

/* LSB-first, n <= 16. */
static uint
ax03_rget(struct ax03_reader *r, uint n)
{
   uint v = ((r->w0 >> r->rb) | ((r->w1 << 1) << (31 - r->rb))) &
            ((1u << n) - 1u);
   r->rb += n;
   if (r->rb >= 32) {
      r->rb -= 32;
      r->w += 1;
      r->w0 = r->w1;
      r->w1 = ax03_word(r->data, r->w + 1, r->end_B);
   }
   return v;
}

static int
ax03_sget(struct ax03_reader *r, uint n)
{
   uint raw = ax03_rget(r, n);
   uint sg = (1u << n) >> 1;
   return (int)(raw ^ sg) - (int)sg;
}

/* Element index inside the 8x4 Morton pair for pixel (x, r). */
static uint
ax03_elem(uint x, uint r)
{
   return (x & 1) | ((r & 1) << 1) | ((x & 2) << 1) | ((r & 2) << 2) |
          ((x & 4) << 2);
}

/* Residuals are stored at s[j + 1]. Mode 1 rebuilds the predictor tree in an
 * order that resolves parents first.
 */
static void
ax03_tree(int *s, int anchor)
{
   s[0] = s[7];
   s[7] = anchor;
   s[4] += s[7];
   s[5] += s[7];
   s[6] += s[7];
   s[1] += s[4];
   s[3] += s[6];
   s[2] += s[3];
   s[0] += s[1];
   s[12] += s[7];
   s[13] += s[7];
   s[9] += s[12];
   s[8] += s[9];
   s[11] += s[12];
   s[10] += s[11];
   s[14] += s[12];
   s[15] += s[13];
   s[16] += s[7];
   s[17] += s[16];
   s[18] += s[7];
   s[19] += s[18];
   s[20] += s[17];
   s[21] += s[20];
   s[22] += s[19];
   s[23] += s[22];
   s[24] += s[7];
   s[25] += s[24];
   s[26] += s[24];
   s[27] += s[24];
   s[28] += s[25];
   s[29] += s[28];
   s[30] += s[27];
   s[31] += s[30];
}

static void
ax03_mode0(int *s, int anchor)
{
   s[0] = 0;
   for (uint e = 0; e < 32; e++)
      s[e] += anchor;
}

static uint
ax03_px(int v)
{
   return ((uint)v & 1023u) << 6;
}

/* Compact Morton index in the power-of-two metadata grid: x then y bits. */
static uint
ax03_meta_index(uint tx, uint ty, uint meta_cols, uint meta_rows)
{
   uint mi = 0, sh = 0;
   for (uint b = 0; b < 16; b++) {
      if ((1u << b) < meta_cols) {
         mi |= ((tx >> b) & 1) << sh;
         sh++;
      }
      if ((1u << b) < meta_rows) {
         mi |= ((ty >> b) & 1) << sh;
         sh++;
      }
   }
   return mi;
}

static uint
ax03_meta_byte(global const uint *meta, uint first_word, uint j)
{
   return (meta[first_word + (j >> 2)] >> ((j & 3) * 8)) & 0xff;
}

/*
 * Common front end. Returns false when the work-item has nothing to write.
 * Otherwise sets the reader, the metadata byte and the sub-block origin.
 */
static bool
ax03_setup(struct ax03_reader *rd, uint *meta_out, uint *x0_out, uint *y0_out,
           uint gid, bool uv, global const uint *data, uint data_words,
           global const uint *meta, uint meta_words, uint cols, uint rows,
           uint meta_cols, uint meta_rows, uint out_w, uint out_h)
{
   const uint count = uv ? 8 : 32;
   const uint tile_px = uv ? 16 : 32;
   const uint per_row = tile_px / 8;
   const uint slot_B = uv ? 640 : 1280;
   const uint mask = uv ? 0x7f : 0x3f;

   uint tile = gid / count;
   uint k = gid % count;
   if (cols == 0 || tile >= cols * rows)
      return false;

   uint tx = tile % cols;
   uint ty = tile / cols;
   uint x0 = tx * tile_px + (k % per_row) * 8;
   uint y0 = ty * tile_px + (k / per_row) * 4;
   if (x0 >= out_w || y0 >= out_h)
      return false;

   uint mi = ax03_meta_index(tx, ty, meta_cols, meta_rows);
   uint first_word = mi * (count / 4);
   if (mi >= (meta_words / (count / 4)) || first_word + count / 4 > meta_words)
      return false;

   uint m = ax03_meta_byte(meta, first_word, k);
   if (m == 0)
      return false;

   uint offset_B = 0;
   for (uint j = 0; j < k; j++) {
      uint mj = ax03_meta_byte(meta, first_word, j);
      offset_B += mj == 0 ? 0 : (mj & mask) + 1;
   }

   /* The slot is word aligned: data is 128-byte aligned, slots are 1280 or
    * 640 bytes. Reads stop at the end of this sub-block's declared payload,
    * of the slot and of the data region, whichever comes first.
    */
   uint slot_word = tile * (slot_B / 4);
   uint start_B = slot_word * 4 + min(offset_B, slot_B);
   uint end_B = min(min(slot_word + slot_B / 4, data_words) * 4,
                    start_B + (m & mask) + 1);
   ax03_rinit(rd, data, start_B, end_B);

   *meta_out = m;
   *x0_out = x0;
   *y0_out = y0;
   return true;
}

static void
ax03_store_pairs(global uchar *row, uint x0, uint n, uint out_w,
                 const uint *p, bool word_ok)
{
   /* p[i] holds two 16-bit samples, the first in the low half. n samples. */
   if (word_ok && x0 + n <= out_w) {
      global uint *w = (global uint *)(row + x0 * 2);
      for (uint i = 0; i < n / 2; i++)
         w[i] = p[i];
   } else {
      global ushort *h = (global ushort *)row;
      for (uint i = 0; i < n; i++) {
         if (x0 + i < out_w)
            h[x0 + i] = (ushort)((p[i / 2] >> ((i & 1) * 16)) & 0xffff);
      }
   }
}

static void
ax03_decode_y(uint gid, global const uint *data, uint data_words,
              global const uint *meta, uint meta_words, global uchar *dst,
              uint dst_stride_B, uint cols, uint rows, uint meta_cols,
              uint meta_rows, uint out_w, uint out_h)
{
   struct ax03_reader rd;
   uint m, x0, y0;
   if (!ax03_setup(&rd, &m, &x0, &y0, gid, false, data, data_words, meta,
                   meta_words, cols, rows, meta_cols, meta_rows, out_w, out_h))
      return;

   int s[32];
   if (m == 1) {
      int a = (int)ax03_rget(&rd, 10);
      for (uint e = 0; e < 32; e++)
         s[e] = a;
   } else if (m == 39) {
      for (uint e = 0; e < 32; e++)
         s[e] = (int)ax03_rget(&rd, 10);
   } else {
      uint mapped = ax03_rget(&rd, 1);
      uint biased = ax03_rget(&rd, 1);
      uint W = ax03_rget(&rd, 4) + 1;
      int anchor = (int)ax03_rget(&rd, 10);
      uint M = mapped ? ax03_rget(&rd, 8) : 0;
      int B = biased ? ax03_sget(&rd, W) : 0;
      uint wg[4];
      int bg[4];
      for (uint g = 0; g < 4; g++) {
         uint red = (M >> (2 * g)) & 3;
         wg[g] = W > red ? W - red : 0;
         bg[g] = red == 0 ? B : 0;
      }
      s[0] = 0;
      for (uint j = 0; j < 31; j++) {
         uint g = (j + 1) >> 3;
         s[j + 1] = ax03_sget(&rd, wg[g]) - bg[g];
      }
      if (m & 64)
         ax03_tree(s, anchor);
      else
         ax03_mode0(s, anchor);
   }

   bool word_ok = ((dst_stride_B | (uint)(uintptr_t)dst) & 3) == 0;
   for (uint r = 0; r < 4; r++) {
      uint y = y0 + r;
      if (y >= out_h)
         break;
      uint p[4];
      for (uint i = 0; i < 4; i++) {
         p[i] = ax03_px(s[ax03_elem(2 * i, r)]) |
                (ax03_px(s[ax03_elem(2 * i + 1, r)]) << 16);
      }
      ax03_store_pairs(dst + (size_t)y * dst_stride_B, x0, 8, out_w, p,
                       word_ok);
   }
}

static void
ax03_decode_uv(uint gid, global const uint *data, uint data_words,
               global const uint *meta, uint meta_words, global uchar *dst,
               uint dst_stride_B, uint cols, uint rows, uint meta_cols,
               uint meta_rows, uint out_w, uint out_h)
{
   struct ax03_reader rd;
   uint m, x0, y0;
   if (!ax03_setup(&rd, &m, &x0, &y0, gid, true, data, data_words, meta,
                   meta_words, cols, rows, meta_cols, meta_rows, out_w, out_h))
      return;

   int cb[32], cr[32];
   if (m == 2) {
      int a = (int)ax03_rget(&rd, 10);
      int c = (int)ax03_rget(&rd, 10);
      for (uint e = 0; e < 32; e++) {
         cb[e] = a;
         cr[e] = c;
      }
   } else if (m == 79) {
      for (uint e = 0; e < 32; e++) {
         cb[e] = (int)ax03_rget(&rd, 10);
         cr[e] = (int)ax03_rget(&rd, 10);
      }
   } else {
      uint fb = ax03_rget(&rd, 5), fr = ax03_rget(&rd, 5);
      uint Wb = ax03_rget(&rd, 4) + 1, Wr = ax03_rget(&rd, 4) + 1;
      int ab = (int)ax03_rget(&rd, 10), ar = (int)ax03_rget(&rd, 10);
      uint Mb = (fb & 4) ? ax03_rget(&rd, 8) : 0;
      uint Mr = (fr & 4) ? ax03_rget(&rd, 8) : 0;
      int Bb = (fb & 8) ? ax03_sget(&rd, Wb) : 0;
      int Br = (fr & 8) ? ax03_sget(&rd, Wr) : 0;
      uint wb[4], wr[4];
      int bb[4], br[4];
      for (uint g = 0; g < 4; g++) {
         uint red = (Mb >> (2 * g)) & 3;
         uint w = Wb > red ? Wb - red : 0;
         if (fb & 2)
            w = 0;
         wb[g] = w;
         bb[g] = w == Wb ? Bb : 0;
         red = (Mr >> (2 * g)) & 3;
         w = Wr > red ? Wr - red : 0;
         if (fr & 2)
            w = 0;
         wr[g] = w;
         br[g] = w == Wr ? Br : 0;
      }
      cb[0] = 0;
      cr[0] = 0;
      for (uint j = 0; j < 31; j++) {
         uint g = (j + 1) >> 3;
         cb[j + 1] = ax03_sget(&rd, wb[g]) - bb[g];
         cr[j + 1] = ax03_sget(&rd, wr[g]) - br[g];
      }
      if (fb & 1)
         ax03_tree(cb, ab);
      else
         ax03_mode0(cb, ab);
      if (fr & 1)
         ax03_tree(cr, ar);
      else
         ax03_mode0(cr, ar);
   }

   /* One R16G16 texel per CbCr pair: two 16-bit samples per pair, so the row
    * offset in samples is 2 * x.
    */
   bool word_ok = ((dst_stride_B | (uint)(uintptr_t)dst) & 3) == 0;
   for (uint r = 0; r < 4; r++) {
      uint y = y0 + r;
      if (y >= out_h)
         break;
      uint p[8];
      for (uint x = 0; x < 8; x++) {
         uint e = ax03_elem(x, r);
         p[x] = ax03_px(cb[e]) | (ax03_px(cr[e]) << 16);
      }
      ax03_store_pairs(dst + (size_t)y * dst_stride_B, 2 * x0, 16, 2 * out_w,
                       p, word_ok);
   }
}

/*
 * Grid: cols * rows * 32 work-items for Y, cols * rows * 8 for UV.
 * data/data_words: plane payload region (cols * rows slots), meta/meta_words:
 * plane metadata region, both clamped by the caller to the bound memory.
 */
KERNEL(32)
libagx_ax03_decode_y(global const uint *data, global const uint *meta,
                     global uchar *dst, uint data_words, uint meta_words,
                     uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                     uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_y(cl_global_id.x, data, data_words, meta, meta_words, dst,
                 dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}

KERNEL(32)
libagx_ax03_decode_uv(global const uint *data, global const uint *meta,
                      global uchar *dst, uint data_words, uint meta_words,
                      uint dst_stride_B, uint cols, uint rows, uint meta_cols,
                      uint meta_rows, uint out_w, uint out_h)
{
   ax03_decode_uv(cl_global_id.x, data, data_words, meta, meta_words, dst,
                  dst_stride_B, cols, rows, meta_cols, meta_rows, out_w, out_h);
}
