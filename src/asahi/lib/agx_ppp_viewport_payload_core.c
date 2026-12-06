/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_ppp_viewport_payload_core.h"
#include "agx_bytes.h"

#include <string.h>

static bool
ranges_overlap(const void *a, size_t a_len, const void *b, size_t b_len)
{
   if (!a || !b || a_len == 0 || b_len == 0)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start <= b_start)
      return (b_start - a_start) < a_len;
   return (a_start - b_start) < b_len;
}

static bool
agx_ppp_viewport_header_layout(enum agx_chip chip, uint32_t *base_header,
                               unsigned *count_shift)
{
   if (!agx_chip_has_record(chip, AGX_RECORD_PPP_VIEWPORT)) {
      *base_header = 0;
      *count_shift = 0;
      return false;
   }

   /* PPPEncoderGen7 on the HAL300 path, PPPEncoderGen6 before it. */
   const bool gen7 = agx_chip_hal300_path(chip);
   *base_header = gen7 ? AGX_PPP_VIEWPORT_PAYLOAD_GEN7_BASE_HEADER
                       : AGX_PPP_VIEWPORT_PAYLOAD_GEN6_BASE_HEADER;
   *count_shift = gen7 ? 14 : 12;
   return true;
}

/*
 * Viewport-only PPP payload: u32 header, N x 8-byte region-clip records,
 * u32 viewport control, and N x 24-byte translate/scale (X, Y, Z) transforms
 * kept as raw uint32_t bit patterns for lossless float/NaN round-tripping.
 * Gen6 places selectors at bits 10/11 and count-1 at bits 12..15; Gen7
 * (HAL300) moves them to bits 12/13 and 14..17.
 */
bool
agx_ppp_viewport_payload_core_supported(enum agx_chip chip)
{
   uint32_t base_header;
   unsigned count_shift;
   return agx_ppp_viewport_header_layout(chip, &base_header, &count_shift);
}

static size_t
agx_ppp_viewport_payload_length(unsigned viewport_count)
{
   return 8u + (32u * viewport_count);
}

bool
agx_ppp_viewport_payload_core_pack(
   enum agx_chip chip, const struct agx_ppp_viewport_payload_fields *fields,
   struct agx_ppp_viewport_payload_core *out)
{
   if (!out)
      return false;

   if (fields && ranges_overlap(fields, sizeof(*fields), out, sizeof(*out)))
      return false;

   if (!fields || !agx_ppp_viewport_payload_core_supported(chip) ||
       fields->viewport_count == 0 ||
       fields->viewport_count > AGX_PPP_VIEWPORT_PAYLOAD_MAX_VIEWPORTS) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   uint32_t base_header;
   unsigned shift;
   if (!agx_ppp_viewport_header_layout(chip, &base_header, &shift)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_ppp_viewport_payload_core staged = {0};
   const uint32_t header = base_header |
                           ((uint32_t)(fields->viewport_count - 1) << shift);
   size_t offset = 0;

   agx_store_le32(&staged.bytes[offset], header);
   offset += 4;

   for (unsigned i = 0; i < fields->viewport_count; ++i) {
      agx_store_le64(&staged.bytes[offset], fields->region_clip_raw[i]);
      offset += 8;
   }

   agx_store_le32(&staged.bytes[offset], fields->viewport_control_raw);
   offset += 4;

   for (unsigned i = 0; i < fields->viewport_count; ++i) {
      const struct agx_ppp_viewport_transform_raw *viewport =
         &fields->viewports[i];
      const uint32_t words[6] = {
         viewport->translate_x, viewport->scale_x,     viewport->translate_y,
         viewport->scale_y,     viewport->translate_z, viewport->scale_z,
      };

      for (unsigned w = 0; w < 6; ++w) {
         agx_store_le32(&staged.bytes[offset], words[w]);
         offset += 4;
      }
   }

   if (offset != agx_ppp_viewport_payload_length(fields->viewport_count)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   staged.length = (uint16_t)offset;
   *out = staged;
   return true;
}

bool
agx_ppp_viewport_payload_core_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_ppp_viewport_payload_fields *fields)
{
   if (!fields)
      return false;

   if (!bytes || !agx_ppp_viewport_payload_core_supported(chip) ||
       size < AGX_PPP_VIEWPORT_PAYLOAD_MIN_LENGTH ||
       size > AGX_PPP_VIEWPORT_PAYLOAD_MAX_LENGTH) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   uint32_t base_header;
   unsigned shift;
   if (!agx_ppp_viewport_header_layout(chip, &base_header, &shift)) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   uint8_t raw[AGX_PPP_VIEWPORT_PAYLOAD_MAX_LENGTH];
   memcpy(raw, bytes, size);

   const uint32_t count_mask = UINT32_C(0xf) << shift;
   const uint32_t header = agx_load_le32(raw);

   if ((header & ~count_mask) != base_header) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   const unsigned viewport_count = ((header & count_mask) >> shift) + 1;
   if (size != agx_ppp_viewport_payload_length(viewport_count)) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   struct agx_ppp_viewport_payload_fields staged = {0};
   staged.viewport_count = (uint8_t)viewport_count;
   size_t offset = 4;

   for (unsigned i = 0; i < viewport_count; ++i) {
      staged.region_clip_raw[i] = agx_load_le64(&raw[offset]);
      offset += 8;
   }

   staged.viewport_control_raw = agx_load_le32(&raw[offset]);
   offset += 4;

   for (unsigned i = 0; i < viewport_count; ++i) {
      struct agx_ppp_viewport_transform_raw *viewport = &staged.viewports[i];
      uint32_t *const words[6] = {
         &viewport->translate_x, &viewport->scale_x,     &viewport->translate_y,
         &viewport->scale_y,     &viewport->translate_z, &viewport->scale_z,
      };

      for (unsigned w = 0; w < 6; ++w) {
         *words[w] = agx_load_le32(&raw[offset]);
         offset += 4;
      }
   }

   if (offset != size) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   *fields = staged;
   return true;
}
