/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_ppp_w_clamp_cull2_core.h"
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
agx_ppp_w_clamp_cull2_header(enum agx_chip chip, uint32_t *header)
{
   if (!agx_chip_has_record(chip, AGX_RECORD_PPP_W_CLAMP_CULL2)) {
      *header = 0;
      return false;
   }

   /* PPPEncoderGen7 on the HAL300 path, PPPEncoderGen6 before it. */
   *header = agx_chip_hal300_path(chip) ? AGX_PPP_W_CLAMP_CULL2_GEN7_HEADER
                                        : AGX_PPP_W_CLAMP_CULL2_GEN6_HEADER;
   return true;
}

bool
agx_ppp_w_clamp_cull2_core_pack(
   enum agx_chip chip, const struct agx_ppp_w_clamp_cull2_fields *fields,
   struct agx_ppp_w_clamp_cull2_core *out)
{
   uint32_t header = 0;

   if (!out)
      return false;

   if (fields && ranges_overlap(fields, sizeof(*fields), out, sizeof(*out)))
      return false;

   if (!fields || !agx_ppp_w_clamp_cull2_header(chip, &header)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_ppp_w_clamp_cull2_core staged = {0};
   agx_store_le32(&staged.bytes[0], header);
   agx_store_le32(&staged.bytes[4], fields->w_clamp_raw);
   agx_store_le32(&staged.bytes[8], fields->cull2_raw);
   staged.length = AGX_PPP_W_CLAMP_CULL2_CORE_LENGTH;
   *out = staged;
   return true;
}

bool
agx_ppp_w_clamp_cull2_core_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_ppp_w_clamp_cull2_fields *fields)
{
   uint32_t expected_header = 0;

   if (!fields)
      return false;

   if (!bytes || size != AGX_PPP_W_CLAMP_CULL2_CORE_LENGTH ||
       !agx_ppp_w_clamp_cull2_header(chip, &expected_header)) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   uint8_t raw[AGX_PPP_W_CLAMP_CULL2_CORE_LENGTH];
   memcpy(raw, bytes, sizeof(raw));

   if (agx_load_le32(raw) != expected_header) {
      memset(fields, 0, sizeof(*fields));
      return false;
   }

   struct agx_ppp_w_clamp_cull2_fields staged = {
      .w_clamp_raw = agx_load_le32(&raw[4]),
      .cull2_raw = agx_load_le32(&raw[8]),
   };
   *fields = staged;
   return true;
}
