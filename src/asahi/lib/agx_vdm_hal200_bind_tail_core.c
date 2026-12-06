/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_vdm_hal200_bind_tail_core.h"
#include "agx_bytes.h"
#include "agx_ppp_viewport_payload_core.h"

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

static const uint32_t controls[AGX_VDM_HAL200_BIND_COUNT] = {
   UINT32_C(0x700), UINT32_C(0x500), UINT32_C(0x700), UINT32_C(0x500),
   UINT32_C(0xa00), UINT32_C(0x300), UINT32_C(0x200), UINT32_C(0x200),
};

uint32_t
agx_vdm_hal200_bind_viewport_control(size_t viewport_bytes)
{
   if (viewport_bytes < AGX_PPP_VIEWPORT_PAYLOAD_MIN_LENGTH ||
       viewport_bytes > AGX_PPP_VIEWPORT_PAYLOAD_MAX_LENGTH ||
       (viewport_bytes - 8) % 32 != 0)
      return 0;

   return (uint32_t)(viewport_bytes / 4) << 8;
}

/* Whether a pair's control is one the native tail can carry. */
static bool
agx_vdm_hal200_bind_control_valid(unsigned pair, uint32_t control)
{
   if (pair >= AGX_VDM_HAL200_BIND_COUNT)
      return false;

   if (pair != AGX_VDM_HAL200_BIND_VIEWPORT_CONTROL_PAIR)
      return control == controls[pair];

   return control != 0 && (control & 0xff) == 0 &&
          agx_vdm_hal200_bind_viewport_control((size_t)(control >> 8) * 4u) ==
             control;
}

bool
agx_vdm_hal200_bind_tail_pack(
   enum agx_chip chip,
   const struct agx_vdm_hal200_bind_pair pairs[AGX_VDM_HAL200_BIND_COUNT],
   struct agx_vdm_hal200_bind_tail *out)
{
   if (!out)
      return false;

   if (pairs &&
       ranges_overlap(pairs, sizeof(*pairs) * AGX_VDM_HAL200_BIND_COUNT, out,
                      sizeof(*out)))
      return false;

   if (!pairs || !agx_chip_native_agx3(chip)) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_hal200_bind_tail staged = {0};
   agx_store_le32(staged.bytes, AGX_VDM_HAL200_BIND_HEADER_CONTROL);
   for (unsigned i = 0; i < AGX_VDM_HAL200_BIND_COUNT; ++i) {
      if (pairs[i].context_offset == 0 ||
          (pairs[i].context_offset & UINT32_C(3)) != 0 ||
          !agx_vdm_hal200_bind_control_valid(i, pairs[i].control)) {
         memset(out, 0, sizeof(*out));
         return false;
      }

      const size_t offset = 4 + (8 * i);
      agx_store_le32(&staged.bytes[offset], pairs[i].context_offset);
      agx_store_le32(&staged.bytes[offset + 4], pairs[i].control);
   }

   staged.length = AGX_VDM_HAL200_BIND_TAIL_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_hal200_bind_tail_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_vdm_hal200_bind_pair pairs[AGX_VDM_HAL200_BIND_COUNT])
{
   if (!pairs)
      return false;

   if (!bytes || !agx_chip_native_agx3(chip) ||
       size != AGX_VDM_HAL200_BIND_TAIL_LENGTH) {
      memset(pairs, 0,
             sizeof(struct agx_vdm_hal200_bind_pair) *
                AGX_VDM_HAL200_BIND_COUNT);
      return false;
   }

   uint8_t raw[AGX_VDM_HAL200_BIND_TAIL_LENGTH];
   memcpy(raw, bytes, sizeof(raw));

   if (agx_load_le32(raw) != AGX_VDM_HAL200_BIND_HEADER_CONTROL) {
      memset(pairs, 0,
             sizeof(struct agx_vdm_hal200_bind_pair) *
                AGX_VDM_HAL200_BIND_COUNT);
      return false;
   }

   struct agx_vdm_hal200_bind_pair staged[AGX_VDM_HAL200_BIND_COUNT] = {0};
   for (unsigned i = 0; i < AGX_VDM_HAL200_BIND_COUNT; ++i) {
      const size_t offset = 4 + (8 * i);
      staged[i].context_offset = agx_load_le32(&raw[offset]);
      staged[i].control = agx_load_le32(&raw[offset + 4]);
      if (staged[i].context_offset == 0 ||
          (staged[i].context_offset & UINT32_C(3)) != 0 ||
          !agx_vdm_hal200_bind_control_valid(i, staged[i].control)) {
         memset(pairs, 0,
                sizeof(struct agx_vdm_hal200_bind_pair) *
                   AGX_VDM_HAL200_BIND_COUNT);
         return false;
      }
   }

   memcpy(pairs, staged, sizeof(staged));
   return true;
}
