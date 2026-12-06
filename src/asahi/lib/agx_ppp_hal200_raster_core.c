/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_ppp_hal200_raster_core.h"
#include "agx_bytes.h"

#include <stddef.h>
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

bool
agx_ppp_hal200_raster_state_build(
   enum agx_chip chip, const struct agx_ppp_hal200_raster_fields *fields,
   struct agx_ppp_hal200_raster_state *out)
{
   if (!out)
      return false;

   if (fields && ranges_overlap(fields, sizeof(*fields), out, sizeof(*out)))
      return false;

   if (!agx_chip_native_agx3(chip) || !fields) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_ppp_hal200_raster_state staged = {0};
   staged.fragment_control = AGX_PPP_HAL200_FRAGMENT_CONTROL_BASE;
   if (fields->scissor_enable) {
      staged.fragment_control |= AGX_PPP_HAL200_FRAGMENT_CONTROL_SCISSOR;
      staged.draw_state_scissor_flag = 1;
   }
   if (fields->depth_bias_enable)
      staged.fragment_control |= AGX_PPP_HAL200_FRAGMENT_CONTROL_DEPTH_BIAS;

   agx_store_le16(&staged.scissor[0], fields->max_x);
   agx_store_le16(&staged.scissor[2], fields->min_x);
   agx_store_le16(&staged.scissor[4], fields->max_y);
   agx_store_le16(&staged.scissor[6], fields->min_y);
   agx_store_le32(&staged.scissor[8], fields->min_z_raw);
   agx_store_le32(&staged.scissor[12], fields->max_z_raw);

   agx_store_le32(&staged.depth_bias[0], fields->depth_bias_raw);
   agx_store_le32(&staged.depth_bias[4], fields->slope_scale_raw);
   agx_store_le32(&staged.depth_bias[8], fields->clamp_raw);
   *out = staged;
   return true;
}
