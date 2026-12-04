/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_COPY_OPT_H
#define HK_COPY_OPT_H

#include <stdbool.h>
#include <stdint.h>
#include "vulkan/vulkan_core.h"

/* Maximum vkCmdUpdateBuffer payload size (in bytes) coalesced into the
 * command stream's batched immediate-write array (cs->imm_writes). At 64 B
 * (16 u32 words), small constant/indirect/counter updates avoid meta
 * save/restore, staging allocation, and standalone compute dispatches while
 * staying well within the 64-entry unordered deduplication window. */
#define HK_IMM_UPDATE_MAX_BYTES 64u

static inline bool
hk_update_buffer_use_imm_writes(uint64_t dst_offset, uint64_t range)
{
   return range > 0 && range <= HK_IMM_UPDATE_MAX_BYTES &&
          ((dst_offset | range) & 3u) == 0;
}

/* Retain 16-byte uvec4 vectorization for the bulk of a 16-byte-aligned
 * vkCmdUpdateBuffer payload even when its size has a 4/8/12-byte tail. */
static inline bool
hk_update_buffer_split_bulk_tail(uint64_t src, uint64_t dst, uint64_t size,
                                 uint64_t *bulk_out, uint64_t *tail_out)
{
   if (size <= 16u || ((src | dst) & 15u) != 0 || (size & 15u) == 0)
      return false;

   const uint64_t tail = size & 15u;
   *bulk_out = size - tail;
   *tail_out = tail;
   return true;
}

/* Whether two consecutive VkBufferCopy2 regions are strictly contiguous in
 * both source and destination and can be merged into one wider copy without
 * overflowing 32-bit copy-kernel byte counts or 64-bit offsets. */
static inline bool
hk_copy_buffer_can_coalesce(const VkBufferCopy2 *cur, const VkBufferCopy2 *next)
{
   if (!cur->size || !next->size)
      return false;
   if (next->size > UINT32_MAX || cur->size > UINT32_MAX - next->size)
      return false;
   if (cur->srcOffset > UINT64_MAX - cur->size ||
       cur->dstOffset > UINT64_MAX - cur->size)
      return false;

   return cur->srcOffset + cur->size == next->srcOffset &&
          cur->dstOffset + cur->size == next->dstOffset;
}

/* Workgroup tile footprint of one AGX3 Gen10 compressed 2D buffer-to-image
 * upload region. Each workgroup writes 32x16 texels aligned to 16x16
 * compression blocks, so regions on different mip levels or with disjoint
 * 32x16 workgroup footprints touch disjoint data and compression metadata. */
struct hk_agx3_compressed_buf2img_rect {
   uint32_t level;
   uint32_t tile_x0;
   uint32_t tile_y0;
   uint32_t groups_x;
   uint32_t groups_y;
};

static inline bool
hk_agx3_compressed_buf2img_rects_conflict(
   const struct hk_agx3_compressed_buf2img_rect *a,
   const struct hk_agx3_compressed_buf2img_rect *b)
{
   if (a->level != b->level)
      return false;

   const uint64_t a_x0 = a->tile_x0;
   const uint64_t a_x1 = a_x0 + (uint64_t)a->groups_x * 32u;
   const uint64_t a_y0 = a->tile_y0;
   const uint64_t a_y1 = a_y0 + (uint64_t)a->groups_y * 16u;

   const uint64_t b_x0 = b->tile_x0;
   const uint64_t b_x1 = b_x0 + (uint64_t)b->groups_x * 32u;
   const uint64_t b_y0 = b->tile_y0;
   const uint64_t b_y1 = b_y0 + (uint64_t)b->groups_y * 16u;

   return a_x0 < b_x1 && b_x0 < a_x1 && a_y0 < b_y1 && b_y0 < a_y1;
}

static inline bool
hk_agx3_compressed_buf2img_needs_barrier(
   const struct hk_agx3_compressed_buf2img_rect *batch, uint32_t batch_count,
   uint32_t batch_cap, const struct hk_agx3_compressed_buf2img_rect *next)
{
   if (batch_count == 0)
      return false;
   if (batch_count >= batch_cap)
      return true;

   for (uint32_t i = 0; i < batch_count; ++i) {
      if (hk_agx3_compressed_buf2img_rects_conflict(&batch[i], next))
         return true;
   }
   return false;
}

struct hk_meta_copy_view_key {
   VkImageAspectFlags aspect;
   uint32_t mip_level;
   uint32_t base_layer;
   uint32_t layer_count;
   VkFormat format;
};

static inline bool
hk_meta_copy_view_key_equal(const struct hk_meta_copy_view_key *a,
                            const struct hk_meta_copy_view_key *b)
{
   return a->aspect == b->aspect && a->mip_level == b->mip_level &&
          a->base_layer == b->base_layer && a->layer_count == b->layer_count &&
          a->format == b->format;
}

#endif /* HK_COPY_OPT_H */
