/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_vdm_hal200_direct_draw_core.h"
#include "agx_bytes.h"
#include "agx_abi.h"
#include "agx_vdm_index_list_core.h"

#include <assert.h>
#include <string.h>

static_assert(AGX_VDM_HAL200_DIRECT_DRAW_LENGTH <=
                 AGX_VDM_HAL200_INDEXED_DRAW_LENGTH &&
              AGX_VDM_HAL200_INDIRECT_NONINDEXED_DRAW_LENGTH <=
                 AGX_VDM_HAL200_INDEXED_DRAW_LENGTH &&
              AGX_VDM_HAL200_INDIRECT_INDEXED_DRAW_LENGTH <=
                 AGX_VDM_HAL200_INDEXED_DRAW_LENGTH,
              "draw emit staging buffer fits every HAL200 draw length");

static bool
agx_vdm_hal200_ranges_overlap(const void *a, size_t a_len,
                              const void *b, size_t b_len)
{
   if (!a_len || !b_len)
      return false;
   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start <= b_start)
      return (b_start - a_start) < a_len;
   return (a_start - b_start) < b_len;
}

bool
agx_vdm_hal200_direct_draw_body_pack(
   enum agx_chip chip, const struct agx_vdm_hal200_direct_draw_fields *fields,
   struct agx_vdm_hal200_direct_draw_body *out)
{
   if (!out)
      return false;
   if (!fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_hal200_direct_draw_fields in = *fields;
   if (!agx_chip_native_agx3(chip) ||
       !agx_vdm_index_list_direct_primitive_supported_inline(in.primitive) ||
       in.vertex_count == 0 || in.instance_count == 0) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_hal200_direct_draw_body staged = {0};
   agx_store_le32(&staged.bytes[0],
                  (AGX_VDM_HAL200_DIRECT_DRAW_OPCODE << 16) |
                     ((uint32_t)in.primitive << 8));
   agx_store_le32(&staged.bytes[4], in.vertex_count);
   agx_store_le32(&staged.bytes[8], in.instance_count);
   agx_store_le32(&staged.bytes[12], in.vertex_start);
   staged.length = AGX_VDM_HAL200_DIRECT_DRAW_BODY_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_hal200_direct_draw_pack(
   enum agx_chip chip, const struct agx_vdm_hal200_direct_draw_fields *fields,
   struct agx_vdm_hal200_direct_draw *out)
{
   if (!out)
      return false;
   if (!fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_hal200_direct_draw_fields in = *fields;
   struct agx_vdm_hal200_direct_draw_body body;
   if (in.draw_state_context_offset == 0 ||
       (in.draw_state_context_offset & UINT32_C(3)) != 0 ||
       !agx_vdm_hal200_direct_draw_body_pack(chip, &in, &body)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_hal200_direct_draw staged = {0};
   agx_store_le32(staged.bytes, in.draw_state_context_offset);
   memcpy(staged.bytes + AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH, body.bytes,
          body.length);
   staged.length = AGX_VDM_HAL200_DIRECT_DRAW_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_hal200_draw_emit(enum agx_chip chip, const void *packed,
                         size_t packed_size, bool render_state_emitted,
                         void *stream, size_t stream_capacity,
                         size_t *emitted_size)
{
   if (!emitted_size)
      return false;

   const bool valid_size =
      packed_size == AGX_VDM_HAL200_DIRECT_DRAW_LENGTH ||
      packed_size == AGX_VDM_HAL200_INDEXED_DRAW_LENGTH ||
      packed_size == AGX_VDM_HAL200_INDIRECT_NONINDEXED_DRAW_LENGTH ||
      packed_size == AGX_VDM_HAL200_INDIRECT_INDEXED_DRAW_LENGTH;

   if (!agx_chip_native_agx3(chip) || !packed || !stream || !valid_size) {
      if (!stream || !stream_capacity ||
          !agx_vdm_hal200_ranges_overlap(stream, stream_capacity,
                                         emitted_size, sizeof(*emitted_size)))
         *emitted_size = 0;
      return false;
   }

   const size_t skip = render_state_emitted
                          ? 0
                          : AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH;
   const size_t size = packed_size - skip;
   if (stream_capacity < size) {
      if (!stream_capacity ||
          !agx_vdm_hal200_ranges_overlap(stream, stream_capacity,
                                         emitted_size, sizeof(*emitted_size)))
         *emitted_size = 0;
      return false;
   }

   if (agx_vdm_hal200_ranges_overlap(stream, size, emitted_size,
                                     sizeof(*emitted_size)))
      return false;

   uint8_t staged[AGX_VDM_HAL200_INDEXED_DRAW_LENGTH];
   memcpy(staged, (const uint8_t *)packed + skip, size);
   memcpy(stream, staged, size);
   *emitted_size = size;
   return true;
}

bool
agx_vdm_hal200_index_range(uint64_t address, uint64_t range_B,
                           uint32_t first_index, uint32_t count,
                           uint8_t index_size_B, uint64_t *relocated,
                           uint32_t *size_word)
{
   if (relocated && size_word &&
       agx_vdm_hal200_ranges_overlap(relocated, sizeof(*relocated), size_word,
                                     sizeof(*size_word)))
      return false;

   const uint64_t limit = UINT64_C(1) << 48;
   const uint64_t offset_B = (uint64_t)first_index * index_size_B;
   const uint64_t count_B = (uint64_t)count * index_size_B;
   /* Null indices use the canonical zero page with a one-dword native bound.
    * Repeated zero indices must not reduce the draw count or widen that bound.
    * Ordinary buffers still require their complete requested span in range.
    */
   const bool zero_indices = address == AGX_ZERO_PAGE_ADDRESS &&
                             range_B == 4 && first_index == 0;
   if (!relocated || !size_word || !address ||
       (index_size_B != 1 && index_size_B != 2 && index_size_B != 4) ||
       (address & (index_size_B - 1)) ||
       address >= limit || !range_B ||
       range_B > limit - address || !count || offset_B >= range_B ||
       (!zero_indices && count_B > range_B - offset_B)) {
      if (relocated)
         *relocated = 0;
      if (size_word)
         *size_word = 0;
      return false;
   }

   /* A native direct indexed draw rounds the supplied byte length up to
    * dwords, then subtracts one. Keep arithmetic 64-bit so firstIndex and a
    * large (> 4 GiB) range cannot wrap before validation, and clamp remaining
    * windows above the 32-bit dword ceiling to UINT32_MAX dwords (which still
    * covers every possible uint32_t index count). The window starts at the
    * dword holding the first index, so a range that ends inside a dword needs
    * that dword counted from there. */
   const uint64_t out_relocated = address + offset_B;
   const uint64_t rem_B = range_B - offset_B;
   const uint64_t max_dwords_B = (uint64_t)UINT32_MAX * 4;
   const uint64_t dwords =
      rem_B >= max_dwords_B
         ? (uint64_t)UINT32_MAX
         : (rem_B + (out_relocated & 3) + 3) >> 2;
   const uint32_t out_size_word =
      (uint32_t)((dwords > UINT32_MAX ? UINT32_MAX : dwords) - 1);
   *relocated = out_relocated;
   *size_word = out_size_word;
   return true;
}

bool
agx_vdm_hal200_indexed_draw_body_pack(
   enum agx_chip chip, const struct agx_vdm_hal200_indexed_draw_fields *fields,
   struct agx_vdm_hal200_indexed_draw_body *out)
{
   if (!out)
      return false;
   if (!fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_hal200_indexed_draw_fields in = *fields;
   uint64_t address;
   uint32_t size_word;
   if (!agx_chip_native_agx3(chip) || in.instance_count == 0 ||
       !agx_vdm_index_list_direct_primitive_supported_inline(in.primitive) ||
       !agx_vdm_hal200_index_range(in.index_buffer, in.index_buffer_range_B,
                                   in.first_index, in.index_count,
                                   in.index_size_B, &address, &size_word)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_index_list_direct_words packet;
   if (!agx_vdm_index_list_direct_pack_words(
          chip, in.primitive, true, in.restart_enable,
          in.index_size_B == 1 ? AGX_VDM_INDEX_LIST_INDEX_SIZE_U8
          : in.index_size_B == 2 ? AGX_VDM_INDEX_LIST_INDEX_SIZE_U16
                                 : AGX_VDM_INDEX_LIST_INDEX_SIZE_U32,
          address, in.index_count, in.instance_count,
          (uint32_t)in.base_vertex, size_word, &packet) ||
       packet.count != 7 ||
       packet.count > sizeof(packet.words) / sizeof(packet.words[0])) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   /* Restart state precedes every native indexed draw, even with restart
    * disabled; baseVertex is copied as a raw signed word. */
   struct agx_vdm_hal200_indexed_draw_body staged = {0};
   agx_store_le32(staged.bytes, UINT32_C(0x40000001));
   const uint32_t restart_max = in.index_size_B == 1 ? UINT32_C(0xff)
                                 : in.index_size_B == 2 ? UINT32_C(0xffff)
                                                        : UINT32_MAX;
   agx_store_le32(staged.bytes + 4, in.restart_index < restart_max
                                       ? in.restart_index
                                       : restart_max);
   for (unsigned i = 0; i < packet.count; ++i)
      agx_store_le32(staged.bytes + 8 + 4 * i, packet.words[i]);
   staged.length = AGX_VDM_HAL200_INDEXED_DRAW_BODY_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_hal200_indexed_draw_pack(
   enum agx_chip chip, const struct agx_vdm_hal200_indexed_draw_fields *fields,
   struct agx_vdm_hal200_indexed_draw *out)
{
   if (!out)
      return false;
   if (!fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_hal200_indexed_draw_fields in = *fields;
   struct agx_vdm_hal200_indexed_draw_body body;
   if (!in.draw_state_context_offset || (in.draw_state_context_offset & 3) ||
       !agx_vdm_hal200_indexed_draw_body_pack(chip, &in, &body)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_hal200_indexed_draw staged = {0};
   agx_store_le32(staged.bytes, in.draw_state_context_offset);
   memcpy(staged.bytes + AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH, body.bytes,
          body.length);
   staged.length = AGX_VDM_HAL200_INDEXED_DRAW_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_hal200_indirect_draw_pack(
   enum agx_chip chip, const struct agx_vdm_hal200_indirect_draw_fields *fields,
   struct agx_vdm_hal200_indirect_draw *out)
{
   if (!out)
      return false;
   if (!fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_hal200_indirect_draw_fields in = *fields;
   if (!agx_chip_native_agx3(chip) || !in.draw_state_context_offset ||
       (in.draw_state_context_offset & 3) || !in.indirect_buffer) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   enum agx_vdm_index_list_index_size index_size;
   switch (in.index_size_B) {
   case 1:
      index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U8;
      break;
   case 2:
      index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16;
      break;
   case 4:
      index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U32;
      break;
   default:
      index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U8;
      if (in.indexed) {
         memset(out, 0, sizeof(*out));
         return false;
      }
      break;
   }

   uint32_t size_word = 0;
   if (in.indexed) {
      const uint64_t limit = UINT64_C(1) << 48;
      if (!in.index_buffer || (in.index_buffer & (in.index_size_B - 1)) ||
          in.index_buffer >= limit || !in.index_buffer_range_B ||
          in.index_buffer_range_B > limit - in.index_buffer) {
         memset(out, 0, sizeof(*out));
         return false;
      }
      const uint64_t dwords =
         (in.index_buffer_range_B + (in.index_buffer & 3) + 3) >> 2;
      if (dwords == 0 || dwords > UINT32_MAX) {
         memset(out, 0, sizeof(*out));
         return false;
      }
      size_word = (uint32_t)(dwords - 1);
   }

   struct agx_vdm_index_list_indirect_words packet;
   const size_t expected_len =
      in.indexed ? AGX_VDM_HAL200_INDIRECT_INDEXED_DRAW_LENGTH
                 : AGX_VDM_HAL200_INDIRECT_NONINDEXED_DRAW_LENGTH;
   if (!agx_vdm_index_list_indirect_pack_words(
          chip, in.primitive, in.indexed, in.restart_enable, index_size,
          in.index_buffer, in.indirect_buffer, in.restart_index, size_word,
          &packet) ||
       packet.count > sizeof(packet.words) / sizeof(packet.words[0]) ||
       4u + 4u * (size_t)packet.count != expected_len ||
       expected_len > sizeof(out->bytes)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_hal200_indirect_draw staged = {0};
   agx_store_le32(staged.bytes, in.draw_state_context_offset);
   for (unsigned i = 0; i < packet.count; ++i)
      agx_store_le32(staged.bytes + 4 + 4 * i, packet.words[i]);
   staged.length = (uint8_t)expected_len;
   *out = staged;
   return true;
}
