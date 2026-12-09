/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_vdm_tessellate_core.h"
#include "agx_bytes.h"

#include <string.h>

#define AGX_VDM_TESSELLATE_DIRECT_FIXED UINT32_C(0xb2f00c00)
#define AGX_VDM_TESSELLATE_INSTANCE_STRIDE_MAX UINT32_C(0x7ffff)

/*
 * Nine-dword direct VDM Tessellate record (identical across G15/HAL200/HAL300).
 * The 48-bit factor-buffer VA is split across header[7:0], word 1, and word 8[7:0].
 */

bool
agx_vdm_tessellate_direct_target_supported(enum agx_chip chip)
{
   /* G18G: no J873 native capture contains this record yet. */
   return agx_chip_has_record(chip, AGX_RECORD_VDM_TESSELLATE);
}

bool
agx_vdm_tessellate_direct_pack(
   enum agx_chip chip, const struct agx_vdm_tessellate_direct_info *info,
   struct agx_vdm_tessellate_direct *out)
{
   if (!out)
      return false;

   if (!info) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_tessellate_direct_info src = *info;
   if (!agx_vdm_tessellate_direct_target_supported(chip) ||
       src.factor_buffer >= (UINT64_C(1) << 48) ||
       src.instance_stride_word > AGX_VDM_TESSELLATE_INSTANCE_STRIDE_MAX) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_tessellate_direct staged;
   memset(&staged, 0, sizeof(staged));
   const uint32_t header =
      AGX_VDM_TESSELLATE_DIRECT_FIXED |
      (uint32_t)((src.factor_buffer >> 32) & UINT64_C(0xff));

   agx_store_le32(&staged.bytes[0], header);
   agx_store_le32(&staged.bytes[4], (uint32_t)src.factor_buffer);
   agx_store_le32(&staged.bytes[8], src.patch_count);
   agx_store_le32(&staged.bytes[12], src.instance_count);
   agx_store_le32(&staged.bytes[16], src.base_patch);
   agx_store_le32(&staged.bytes[20], src.base_instance);
   agx_store_le32(&staged.bytes[24], src.instance_stride_word);
   agx_store_le32(&staged.bytes[28], src.factor_buffer_size_minus_one);
   agx_store_le32(
      &staged.bytes[32],
      (uint32_t)((src.factor_buffer >> 40) & UINT64_C(0xff)));
   staged.length = AGX_VDM_TESSELLATE_DIRECT_LENGTH;
   memcpy(out, &staged, sizeof(*out));
   return true;
}

bool
agx_vdm_tessellate_direct_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_vdm_tessellate_direct_info *info)
{
   if (!info)
      return false;

   if (!bytes || !agx_vdm_tessellate_direct_target_supported(chip) ||
       size != AGX_VDM_TESSELLATE_DIRECT_LENGTH) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   const uint8_t *raw = bytes;
   const uint32_t header = agx_load_le32(&raw[0]);
   const uint32_t high_word = agx_load_le32(&raw[32]);
   const uint32_t instance_stride = agx_load_le32(&raw[24]);

   if ((header & UINT32_C(0xffffff00)) != AGX_VDM_TESSELLATE_DIRECT_FIXED ||
       high_word > UINT32_C(0xff) ||
       instance_stride > AGX_VDM_TESSELLATE_INSTANCE_STRIDE_MAX) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   struct agx_vdm_tessellate_direct_info staged;
   memset(&staged, 0, sizeof(staged));
   staged.factor_buffer = (uint64_t)agx_load_le32(&raw[4]) |
                          ((uint64_t)(header & UINT32_C(0xff)) << 32) |
                          ((uint64_t)high_word << 40);
   staged.patch_count = agx_load_le32(&raw[8]);
   staged.instance_count = agx_load_le32(&raw[12]);
   staged.base_patch = agx_load_le32(&raw[16]);
   staged.base_instance = agx_load_le32(&raw[20]);
   staged.instance_stride_word = instance_stride;
   staged.factor_buffer_size_minus_one = agx_load_le32(&raw[28]);
   memcpy(info, &staged, sizeof(*info));
   return true;
}

#define AGX_VDM_TESSELLATE_INDIRECT_FIXED UINT32_C(0xb4300c00)

bool
agx_vdm_tessellate_indirect_pack(
   enum agx_chip chip, const struct agx_vdm_tessellate_indirect_info *info,
   struct agx_vdm_tessellate_indirect *out)
{
   if (!out)
      return false;

   if (!info) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   const struct agx_vdm_tessellate_indirect_info src = *info;
   if (!agx_chip_native_hal200(chip) ||
       src.factor_buffer >= (UINT64_C(1) << 48) ||
       src.indirect_buffer >= (UINT64_C(1) << 48) ||
       (src.indirect_buffer & 3) ||
       src.instance_stride_word > AGX_VDM_TESSELLATE_INSTANCE_STRIDE_MAX) {
      memset(out, 0, sizeof(*out));
      return false;
   }

   struct agx_vdm_tessellate_indirect staged;
   memset(&staged, 0, sizeof(staged));
   agx_store_le32(
      &staged.bytes[0],
      AGX_VDM_TESSELLATE_INDIRECT_FIXED |
         (uint32_t)((src.factor_buffer >> 32) & UINT64_C(0xff)));
   agx_store_le32(&staged.bytes[4], (uint32_t)src.factor_buffer);
   agx_store_le32(&staged.bytes[8], (uint32_t)(src.indirect_buffer >> 32));
   agx_store_le32(&staged.bytes[12], (uint32_t)src.indirect_buffer);
   agx_store_le32(&staged.bytes[16], src.instance_stride_word);
   agx_store_le32(&staged.bytes[20], src.factor_buffer_size_minus_one);
   agx_store_le32(
      &staged.bytes[24],
      (uint32_t)((src.factor_buffer >> 40) & UINT64_C(0xff)));
   staged.length = AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH;
   memcpy(out, &staged, sizeof(*out));
   return true;
}

bool
agx_vdm_tessellate_indirect_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_vdm_tessellate_indirect_info *info)
{
   if (!info)
      return false;

   if (!bytes || !agx_chip_native_agx3(chip) ||
       size != AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   const uint8_t *raw = bytes;
   const uint32_t header = agx_load_le32(&raw[0]);
   const uint32_t indirect_high = agx_load_le32(&raw[8]);
   const uint32_t indirect_low = agx_load_le32(&raw[12]);
   const uint32_t instance_stride = agx_load_le32(&raw[16]);
   const uint32_t high_word = agx_load_le32(&raw[24]);

   if ((header & UINT32_C(0xffffff00)) != AGX_VDM_TESSELLATE_INDIRECT_FIXED ||
       indirect_high > UINT32_C(0xffff) || (indirect_low & 3) ||
       instance_stride > AGX_VDM_TESSELLATE_INSTANCE_STRIDE_MAX ||
       high_word > UINT32_C(0xff)) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   struct agx_vdm_tessellate_indirect_info staged;
   memset(&staged, 0, sizeof(staged));
   staged.factor_buffer = (uint64_t)agx_load_le32(&raw[4]) |
                          ((uint64_t)(header & UINT32_C(0xff)) << 32) |
                          ((uint64_t)high_word << 40);
   staged.indirect_buffer = ((uint64_t)indirect_high << 32) | indirect_low;
   staged.instance_stride_word = instance_stride;
   staged.factor_buffer_size_minus_one = agx_load_le32(&raw[20]);
   memcpy(info, &staged, sizeof(*info));
   return true;
}

#define AGX_VDM_TESSELLATION_STATE_HEADER UINT32_C(0x40000090)
#define AGX_VDM_TESSELLATION_STATE_FIXED  (UINT32_C(1) << 21)
#define AGX_VDM_TESSELLATION_STATE_ZERO   (UINT32_C(0xffff) | (UINT32_C(1) << 22))

bool
agx_vdm_tessellation_state_unpack(
   enum agx_chip chip, const void *bytes, size_t size,
   struct agx_vdm_tessellation_state_info *info)
{
   if (!info)
      return false;

   if (!bytes || !agx_vdm_tessellate_direct_target_supported(chip) ||
       size != AGX_VDM_TESSELLATION_STATE_LENGTH) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   const uint8_t *raw = bytes;
   const uint32_t word1 = agx_load_le32(&raw[4]);
   const uint32_t word2 = agx_load_le32(&raw[8]);
   if (agx_load_le32(&raw[0]) != AGX_VDM_TESSELLATION_STATE_HEADER ||
       !(word1 & AGX_VDM_TESSELLATION_STATE_FIXED) ||
       (word1 & AGX_VDM_TESSELLATION_STATE_ZERO) || word2 > UINT16_MAX) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   const enum agx_vdm_tessellation_partition partition =
      (enum agx_vdm_tessellation_partition)(word1 >> 30);
   const unsigned odd =
      partition == AGX_VDM_TESSELLATION_PARTITION_FRACTIONAL_ODD;
   const unsigned stored = (word1 >> 23) & 0x3f;
   if (stored + 1 + odd > 64) {
      memset(info, 0, sizeof(*info));
      return false;
   }

   struct agx_vdm_tessellation_state_info staged;
   memset(&staged, 0, sizeof(staged));
   staged.partition = partition;
   staged.counterclockwise = (word1 >> 29) & 1;
   staged.max_factor = (uint8_t)(stored + 1 + odd);
   staged.quads = (word1 >> 20) & 1;
   staged.float_factors = (word1 >> 19) & 1;
   staged.step = (enum agx_vdm_tessellation_step)((word1 >> 17) & 3);
   staged.program_flag = (word1 >> 16) & 1;
   staged.scale_half = (uint16_t)word2;
   memcpy(info, &staged, sizeof(*info));
   return true;
}
