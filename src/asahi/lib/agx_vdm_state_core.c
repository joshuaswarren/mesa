/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_vdm_state_core.h"
#include "agx_bytes.h"

#include <string.h>

static bool
ranges_overlap(const void *a, size_t a_len, const void *b, size_t b_len)
{
   if (a_len == 0 || b_len == 0)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start <= b_start)
      return (b_start - a_start) < a_len;
   return (a_start - b_start) < b_len;
}

bool
agx_vdm_state_vertex_pipeline_pair_supported(enum agx_chip chip)
{
   return agx_chip_has_record(chip, AGX_RECORD_VDM_STATE);
}

bool
agx_vdm_state_vertex_pipeline_pair_pack(
   enum agx_chip chip, uint64_t pipeline, uint32_t raw_template,
   struct agx_vdm_state_vertex_pipeline_pair *out)
{
   if (!out)
      return false;

   if (!agx_vdm_state_vertex_pipeline_pair_supported(chip) ||
       (pipeline & UINT64_C(0x3f)) != 0 || pipeline >= (UINT64_C(1) << 48) ||
       (raw_template & ~AGX_VDM_STATE_VERTEX_PIPELINE_TEMPLATE_MASK) != 0) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const uint32_t word0 =
      raw_template | (uint32_t)(((pipeline >> 38) & UINT64_C(0x3ff)) << 22);
   const uint32_t word1 = (uint32_t)(pipeline >> 6);

   struct agx_vdm_state_vertex_pipeline_pair staged = {0};
   agx_store_le32(&staged.bytes[0], word0);
   agx_store_le32(&staged.bytes[4], word1);
   staged.length = AGX_VDM_STATE_VERTEX_PIPELINE_PAIR_LENGTH;
   *out = staged;
   return true;
}

bool
agx_vdm_state_vertex_pipeline_pair_unpack(
   enum agx_chip chip, const void *bytes, size_t size, uint64_t *pipeline,
   uint32_t *raw_template)
{
   if (pipeline && raw_template &&
       ranges_overlap(pipeline, sizeof(*pipeline), raw_template,
                      sizeof(*raw_template)))
      return false;

   if (!bytes || !pipeline || !raw_template ||
       size != AGX_VDM_STATE_VERTEX_PIPELINE_PAIR_LENGTH ||
       !agx_vdm_state_vertex_pipeline_pair_supported(chip)) {
      if (pipeline)
         *pipeline = 0;
      if (raw_template)
         *raw_template = 0;
      return false;
   }

   uint8_t raw[AGX_VDM_STATE_VERTEX_PIPELINE_PAIR_LENGTH];
   memcpy(raw, bytes, sizeof(raw));

   const uint32_t word0 = agx_load_le32(&raw[0]);
   const uint32_t word1 = agx_load_le32(&raw[4]);

   *pipeline = ((uint64_t)(word0 >> 22) << 38) | ((uint64_t)word1 << 6);
   *raw_template = word0 & AGX_VDM_STATE_VERTEX_PIPELINE_TEMPLATE_MASK;
   return true;
}
