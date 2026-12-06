/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/lib/agx_bytes.h"
#include "asahi/lib/agx_vdm_barrier_core.h"
#include "asahi/lib/agx_vdm_decode_core.h"
#include "asahi/lib/agx_vdm_ppp_state_core.h"
#include "asahi/lib/agx_vdm_stream_link_core.h"
#include "asahi/lib/agx_vdm_stream_terminate_core.h"

#include <stdio.h>
#include <string.h>

static unsigned checks;

#define CHECK(condition)                                                       \
   do {                                                                        \
      ++checks;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__,    \
                 #condition);                                                  \
         return 1;                                                             \
      }                                                                        \
   } while (0)

static const enum agx_chip supported_targets[] = {
   AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G15D,
   AGX_CHIP_G16G, AGX_CHIP_G16S, AGX_CHIP_G16C, AGX_CHIP_G17P,
   AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
};

static const enum agx_chip unsupported_targets[] = {
   AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
   AGX_CHIP_G15P, AGX_CHIP_G16P, AGX_CHIP_G17A, AGX_CHIP_UNKNOWN,
};

static bool
is_hal300(enum agx_chip chip)
{
   return chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S ||
          chip == AGX_CHIP_G17C ||
          chip == AGX_CHIP_G17D;
}

static bool
record_is_cleared(const struct agx_vdm_decoded_record *record)
{
   const uint8_t *bytes = (const uint8_t *)record;
   for (size_t i = 0; i < sizeof(*record); ++i) {
      if (bytes[i] != 0)
         return false;
   }
   return true;
}

static int
check_rejected(enum agx_chip chip, const void *bytes, size_t available)
{
   struct agx_vdm_decoded_record record;
   memset(&record, 0xff, sizeof(record));
   CHECK(!agx_vdm_decode_one(chip, bytes, available, &record));
   CHECK(record_is_cleared(&record));
   return 0;
}

static int
test_ppp_state_update(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];

      for (uint32_t size_words = 0; size_words <= 0xff; ++size_words) {
         const uint64_t pointer =
            ((UINT64_C(0x81) + t) << 32) | (UINT64_C(0x12345000) + t * 4);
         struct agx_vdm_ppp_state_core packed;
         CHECK(agx_vdm_ppp_state_core_pack(chip, pointer, size_words, &packed));

         uint8_t stream[AGX_VDM_PPP_STATE_CORE_LENGTH + 4];
         memcpy(stream, packed.bytes, packed.length);
         memset(stream + packed.length, 0xa5, 4);

         struct agx_vdm_decoded_record record;
         CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
         CHECK(record.kind == AGX_VDM_RECORD_PPP_STATE_UPDATE);
         CHECK(record.length == packed.length);
         CHECK(record.chip == chip);
         CHECK(record.data.ppp_state_update.pointer == pointer);
         CHECK(record.data.ppp_state_update.size_words == size_words);
      }
   }

   return 0;
}

static int
test_barrier(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      struct agx_vdm_barrier_core packed;
      CHECK(agx_vdm_barrier_core_pack(chip, false, &packed));

      uint8_t stream[AGX_VDM_BARRIER_CORE_LENGTH + 4];
      memcpy(stream, packed.bytes, packed.length);
      memset(stream + packed.length, 0x5a, 4);

      struct agx_vdm_decoded_record record;
      CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
      CHECK(record.kind == AGX_VDM_RECORD_BARRIER);
      CHECK(record.length == packed.length);
      CHECK(record.chip == chip);
   }

   return 0;
}

static int
test_state_update(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      const struct agx_vdm_state_update_info info = {
         .raw_vertex_shader_word0 = UINT32_C(0x10203040) + t,
         .pipeline = UINT64_C(0xa123456780) + t * 64,
         .raw_pipeline_template = UINT32_C(0x002abcde) ^ t,
         .raw_vertex_outputs = {UINT32_C(0x55667788) + t,
                                UINT32_C(0x99aabbcc) - t},
         .raw_vertex_unknown = UINT32_C(0xddeeff00) ^ t,
      };
      struct agx_vdm_state_update packed;
      CHECK(agx_vdm_state_update_pack(chip, &info, &packed));

      uint8_t stream[AGX_VDM_STATE_UPDATE_LENGTH + 8];
      memcpy(stream, packed.bytes, packed.length);
      memset(stream + packed.length, 0x5a, 8);

      struct agx_vdm_decoded_record record;
      CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
      CHECK(record.kind == AGX_VDM_RECORD_STATE_UPDATE);
      CHECK(record.length == packed.length);
      CHECK(record.chip == chip);
      CHECK(record.data.state_update.raw_vertex_shader_word0 ==
            info.raw_vertex_shader_word0);
      CHECK(record.data.state_update.pipeline == info.pipeline);
      CHECK(record.data.state_update.raw_pipeline_template ==
            info.raw_pipeline_template);
      CHECK(memcmp(record.data.state_update.raw_vertex_outputs,
                   info.raw_vertex_outputs,
                   sizeof(info.raw_vertex_outputs)) == 0);
      CHECK(record.data.state_update.raw_vertex_unknown ==
            info.raw_vertex_unknown);
   }

   return 0;
}

static int
test_index_lists(void)
{
   static const uint8_t primitives[] = {0, 1, 3, 5, 6, 9, 11, 13, 14, 15};

   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];

      for (unsigned p = 0; p < sizeof(primitives); ++p) {
         const struct agx_vdm_index_list_direct_nonindexed_info nonindexed = {
            .primitive = primitives[p],
            .count = UINT32_C(0x11223344) + p,
            .instances = UINT32_C(0x102) + t,
            .start = UINT32_C(0x55667788) ^ p,
         };
         struct agx_vdm_index_list_direct_nonindexed packed_nonindexed;
         CHECK(agx_vdm_index_list_direct_nonindexed_pack(chip, &nonindexed,
                                                         &packed_nonindexed));

         uint8_t
            nonindexed_stream[AGX_VDM_INDEX_LIST_DIRECT_NONINDEXED_MAX_LENGTH +
                              32];
         memcpy(nonindexed_stream, packed_nonindexed.bytes,
                packed_nonindexed.length);
         memset(nonindexed_stream + packed_nonindexed.length, 0xa5, 32);

         struct agx_vdm_decoded_record record;
         CHECK(agx_vdm_decode_one(chip, nonindexed_stream,
                                  sizeof(nonindexed_stream), &record));
         CHECK(record.kind == AGX_VDM_RECORD_INDEX_LIST_NONINDEXED);
         CHECK(record.length == packed_nonindexed.length);
         CHECK(record.chip == chip);
         CHECK(record.data.index_list_nonindexed.primitive ==
               nonindexed.primitive);
         CHECK(record.data.index_list_nonindexed.count == nonindexed.count);
         CHECK(record.data.index_list_nonindexed.instances ==
               nonindexed.instances);
         CHECK(record.data.index_list_nonindexed.start == nonindexed.start);

         for (unsigned size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16;
              size <= AGX_VDM_INDEX_LIST_INDEX_SIZE_U32; ++size) {
            const struct agx_vdm_index_list_direct_indexed_info indexed = {
               .primitive = primitives[p],
               .restart_enable = (p & 1) != 0,
               .index_size = (enum agx_vdm_index_list_index_size)size,
               .index_buffer = UINT64_C(0xab1234567800) + t * 4,
               .count = UINT32_C(0x23456789) + p,
               .instances = UINT32_C(0x203) + t,
               .start = UINT32_C(0x3456789a) ^ p,
               .index_buffer_size_word = UINT32_C(0x456789ab) + p,
            };
            struct agx_vdm_index_list_direct_indexed packed_indexed;
            CHECK(agx_vdm_index_list_direct_indexed_pack(chip, &indexed,
                                                         &packed_indexed));

            uint8_t
               indexed_stream[AGX_VDM_INDEX_LIST_DIRECT_INDEXED_MAX_LENGTH + 8];
            memcpy(indexed_stream, packed_indexed.bytes, packed_indexed.length);
            memset(indexed_stream + packed_indexed.length, 0x5a, 8);

            CHECK(agx_vdm_decode_one(chip, indexed_stream,
                                     sizeof(indexed_stream), &record));
            CHECK(record.kind == AGX_VDM_RECORD_INDEX_LIST_INDEXED);
            CHECK(record.length == packed_indexed.length);
            CHECK(record.chip == chip);
            CHECK(record.data.index_list_indexed.primitive ==
                  indexed.primitive);
            CHECK(record.data.index_list_indexed.restart_enable ==
                  indexed.restart_enable);
            CHECK(record.data.index_list_indexed.index_size ==
                  indexed.index_size);
            CHECK(record.data.index_list_indexed.index_buffer ==
                  indexed.index_buffer);
            CHECK(record.data.index_list_indexed.count == indexed.count);
            CHECK(record.data.index_list_indexed.instances ==
                  indexed.instances);
            CHECK(record.data.index_list_indexed.start == indexed.start);
            CHECK(record.data.index_list_indexed.index_buffer_size_word ==
                  indexed.index_buffer_size_word);
         }
      }
   }

   return 0;
}

static int
test_indirect_index_lists(void)
{
   static const uint8_t primitives[] = {0, 1, 3, 5, 6, 9, 11, 13, 14, 15};

   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      const bool hal300 = is_hal300(chip);

      for (unsigned p = 0; p < sizeof(primitives); ++p) {
         const uint64_t indirect_buffer =
            UINT64_C(0xab1234567800) + ((uint64_t)t << 12) +
            ((uint64_t)p << 2);
         const struct agx_vdm_index_list_indirect_nonindexed_info
            nonindexed = {
               .primitive = primitives[p],
               .indirect_buffer = indirect_buffer,
            };
         struct agx_vdm_index_list_indirect_nonindexed packed_nonindexed;
         CHECK(agx_vdm_index_list_indirect_nonindexed_pack(
            chip, &nonindexed, &packed_nonindexed));
         CHECK(packed_nonindexed.length == (hal300 ? 16 : 12));

         uint8_t nonindexed_stream
            [AGX_VDM_INDEX_LIST_INDIRECT_NONINDEXED_MAX_LENGTH + 8];
         memcpy(nonindexed_stream, packed_nonindexed.bytes,
                packed_nonindexed.length);
         memset(nonindexed_stream + packed_nonindexed.length, 0xa5, 8);

         struct agx_vdm_decoded_record record;
         CHECK(agx_vdm_decode_one(chip, nonindexed_stream,
                                  sizeof(nonindexed_stream), &record));
         CHECK(record.kind ==
               AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED);
         CHECK(record.length == packed_nonindexed.length);
         CHECK(record.chip == chip);
         CHECK(record.data.index_list_indirect_nonindexed.primitive ==
               nonindexed.primitive);
         CHECK(record.data.index_list_indirect_nonindexed.indirect_buffer ==
               nonindexed.indirect_buffer);

         for (size_t available = 0; available < packed_nonindexed.length;
              ++available) {
            CHECK(check_rejected(chip, packed_nonindexed.bytes, available) ==
                  0);
         }

         for (unsigned size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16;
              size <= AGX_VDM_INDEX_LIST_INDEX_SIZE_U32; ++size) {
            for (unsigned restart = 0; restart < 2; ++restart) {
               const struct agx_vdm_index_list_indirect_indexed_info indexed = {
                  .primitive = primitives[p],
                  .restart_enable = restart != 0,
                  .index_size =
                     (enum agx_vdm_index_list_index_size)size,
                  .index_buffer = UINT64_C(0xcd1234567800) +
                                  ((uint64_t)t << 12) +
                                  ((uint64_t)p << 4),
                  .indirect_buffer = indirect_buffer,
                  .restart_index = UINT32_C(0x10203040) ^
                                   ((uint32_t)t << 8) ^ p ^ restart,
                  .index_buffer_size_word = UINT32_C(0x50607080) + p,
               };
               struct agx_vdm_index_list_indirect_indexed packed_indexed;
               CHECK(agx_vdm_index_list_indirect_indexed_pack(
                  chip, &indexed, &packed_indexed));
               CHECK(packed_indexed.length == (hal300 ? 36 : 32));

               uint8_t indexed_stream
                  [AGX_VDM_INDEX_LIST_INDIRECT_INDEXED_MAX_LENGTH + 8];
               memcpy(indexed_stream, packed_indexed.bytes,
                      packed_indexed.length);
               memset(indexed_stream + packed_indexed.length, 0x5a, 8);

               CHECK(agx_vdm_decode_one(chip, indexed_stream,
                                        sizeof(indexed_stream), &record));
               CHECK(record.kind ==
                     AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED);
               CHECK(record.length == packed_indexed.length);
               CHECK(record.chip == chip);
               CHECK(record.data.index_list_indirect_indexed.primitive ==
                     indexed.primitive);
               CHECK(record.data.index_list_indirect_indexed.restart_enable ==
                     indexed.restart_enable);
               CHECK(record.data.index_list_indirect_indexed.index_size ==
                     indexed.index_size);
               CHECK(record.data.index_list_indirect_indexed.index_buffer ==
                     indexed.index_buffer);
               CHECK(record.data.index_list_indirect_indexed.indirect_buffer ==
                     indexed.indirect_buffer);
               CHECK(record.data.index_list_indirect_indexed.restart_index ==
                     indexed.restart_index);
               CHECK(record.data.index_list_indirect_indexed
                        .index_buffer_size_word ==
                     indexed.index_buffer_size_word);

               for (size_t available = 0; available < packed_indexed.length;
                    ++available) {
                  CHECK(check_rejected(chip, packed_indexed.bytes, available) ==
                        0);
               }
            }
         }
      }
   }

   const struct agx_vdm_index_list_indirect_nonindexed_info nonindexed_info = {
      .primitive = 9,
      .indirect_buffer = UINT64_C(0x23456789abc0),
   };
   const struct agx_vdm_index_list_indirect_indexed_info indexed_info = {
      .primitive = 9,
      .restart_enable = true,
      .index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U32,
      .index_buffer = UINT64_C(0x123456789abc),
      .indirect_buffer = UINT64_C(0x23456789abc0),
      .restart_index = UINT32_MAX,
      .index_buffer_size_word = UINT32_C(0x1020303f),
   };
   struct agx_vdm_index_list_indirect_nonindexed pre_nonindexed;
   struct agx_vdm_index_list_indirect_nonindexed hal_nonindexed;
   struct agx_vdm_index_list_indirect_indexed pre_indexed;
   struct agx_vdm_index_list_indirect_indexed hal_indexed;
   CHECK(agx_vdm_index_list_indirect_nonindexed_pack(
      AGX_CHIP_G17P, &nonindexed_info, &pre_nonindexed));
   CHECK(agx_vdm_index_list_indirect_nonindexed_pack(
      AGX_CHIP_G17S, &nonindexed_info, &hal_nonindexed));
   CHECK(agx_vdm_index_list_indirect_indexed_pack(
      AGX_CHIP_G17P, &indexed_info, &pre_indexed));
   CHECK(agx_vdm_index_list_indirect_indexed_pack(
      AGX_CHIP_G17S, &indexed_info, &hal_indexed));

   CHECK(check_rejected(AGX_CHIP_G17S, pre_nonindexed.bytes,
                        pre_nonindexed.length) == 0);
   CHECK(check_rejected(AGX_CHIP_G17P, hal_nonindexed.bytes,
                        hal_nonindexed.length) == 0);
   CHECK(check_rejected(AGX_CHIP_G17S, pre_indexed.bytes,
                        pre_indexed.length) == 0);
   CHECK(check_rejected(AGX_CHIP_G17P, hal_indexed.bytes,
                        hal_indexed.length) == 0);

   struct agx_vdm_index_list_indirect_nonindexed malformed_nonindexed =
      hal_nonindexed;
   malformed_nonindexed.bytes[2] ^= 1;
   CHECK(check_rejected(AGX_CHIP_G17S, malformed_nonindexed.bytes,
                        malformed_nonindexed.length) == 0);
   malformed_nonindexed = hal_nonindexed;
   malformed_nonindexed.bytes[12] = 6;
   CHECK(check_rejected(AGX_CHIP_G17S, malformed_nonindexed.bytes,
                        malformed_nonindexed.length) == 0);

   struct agx_vdm_index_list_indirect_indexed malformed_indexed = hal_indexed;
   malformed_indexed.bytes[11] ^= 0x20;
   CHECK(check_rejected(AGX_CHIP_G17S, malformed_indexed.bytes,
                        malformed_indexed.length) == 0);
   malformed_indexed = hal_indexed;
   malformed_indexed.bytes[24] = 6;
   CHECK(check_rejected(AGX_CHIP_G17S, malformed_indexed.bytes,
                        malformed_indexed.length) == 0);
   return 0;
}

static int
test_stream_link(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      const uint64_t target = UINT64_C(0xcd12345678) + t;
      struct agx_vdm_stream_link_core packed;
      CHECK(agx_vdm_stream_link_core_pack(chip, target, &packed));

      uint8_t stream[AGX_VDM_STREAM_LINK_CORE_LENGTH + 4];
      memcpy(stream, packed.bytes, packed.length);
      memset(stream + packed.length, 0x5a, 4);

      struct agx_vdm_decoded_record record;
      CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
      CHECK(record.kind == AGX_VDM_RECORD_STREAM_LINK);
      CHECK(record.length == packed.length);
      CHECK(record.chip == chip);
      CHECK(record.data.stream_link.target == target);
   }

   return 0;
}

static int
test_tessellate_direct(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      const struct agx_vdm_tessellate_direct_info info = {
         .factor_buffer = UINT64_C(0xab1234567800) + t,
         .patch_count = UINT32_C(0x10203040) + t,
         .instance_count = UINT32_C(0x50607080) - t,
         .base_patch = UINT32_C(0x90a0b0c0) ^ t,
         .base_instance = UINT32_C(0xd0e0f001) + t,
         .instance_stride_word = UINT32_C(0x70000) + t,
         .factor_buffer_size_minus_one = UINT32_C(0xfedcba98) - t,
      };
      struct agx_vdm_tessellate_direct packed;
      CHECK(agx_vdm_tessellate_direct_pack(chip, &info, &packed));

      uint8_t stream[AGX_VDM_TESSELLATE_DIRECT_LENGTH + 8];
      memcpy(stream, packed.bytes, packed.length);
      memset(stream + packed.length, 0x5a, 8);

      struct agx_vdm_decoded_record record;
      CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
      CHECK(record.kind == AGX_VDM_RECORD_TESSELLATE_DIRECT);
      CHECK(record.length == packed.length);
      CHECK(record.chip == chip);
      CHECK(record.data.tessellate_direct.factor_buffer == info.factor_buffer);
      CHECK(record.data.tessellate_direct.patch_count == info.patch_count);
      CHECK(record.data.tessellate_direct.instance_count ==
            info.instance_count);
      CHECK(record.data.tessellate_direct.base_patch == info.base_patch);
      CHECK(record.data.tessellate_direct.base_instance == info.base_instance);
      CHECK(record.data.tessellate_direct.instance_stride_word ==
            info.instance_stride_word);
      CHECK(record.data.tessellate_direct.factor_buffer_size_minus_one ==
            info.factor_buffer_size_minus_one);
   }

   /* The indirect Tessellate record shares block type 5. */
   const struct agx_vdm_tessellate_indirect_info indirect = {
      .factor_buffer = UINT64_C(0x10000018300),
      .indirect_buffer = UINT64_C(0x1000001cf00),
      .factor_buffer_size_minus_one = 5,
   };
   struct agx_vdm_tessellate_indirect packed;
   CHECK(agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, &indirect, &packed));
   uint8_t stream[AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH + 8];
   memcpy(stream, packed.bytes, packed.length);
   memset(stream + packed.length, 0x5a, 8);

   struct agx_vdm_decoded_record record;
   CHECK(agx_vdm_decode_one(AGX_CHIP_G17P, stream, sizeof(stream), &record));
   CHECK(record.kind == AGX_VDM_RECORD_TESSELLATE_INDIRECT);
   CHECK(record.length == AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH);
   CHECK(memcmp(&record.data.tessellate_indirect, &indirect,
                sizeof(indirect)) == 0);
   CHECK(!agx_vdm_decode_one(AGX_CHIP_G17P, stream,
                             AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH - 4, &record));

   return 0;
}

static int
test_stream_terminate(void)
{
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      struct agx_vdm_stream_terminate_core packed;
      CHECK(agx_vdm_stream_terminate_core_pack(chip, &packed));

      uint8_t stream[AGX_VDM_STREAM_TERMINATE_CORE_LENGTH + 4];
      memcpy(stream, packed.bytes, packed.length);
      memset(stream + packed.length, 0x5a, 4);

      struct agx_vdm_decoded_record record;
      CHECK(agx_vdm_decode_one(chip, stream, sizeof(stream), &record));
      CHECK(record.kind == AGX_VDM_RECORD_STREAM_TERMINATE);
      CHECK(record.length == packed.length);
      CHECK(record.chip == chip);
   }

   return 0;
}

static int
test_rejection(void)
{
   const enum agx_chip chip = AGX_CHIP_G17S;
   struct agx_vdm_ppp_state_core ppp;
   struct agx_vdm_barrier_core barrier;
   struct agx_vdm_state_update state;
   struct agx_vdm_index_list_direct_nonindexed nonindexed;
   struct agx_vdm_index_list_direct_indexed indexed;
   struct agx_vdm_index_list_indirect_nonindexed indirect_nonindexed;
   struct agx_vdm_index_list_indirect_indexed indirect_indexed;
   struct agx_vdm_stream_link_core link;
   struct agx_vdm_tessellate_direct tessellate;
   struct agx_vdm_stream_terminate_core terminate;
   const struct agx_vdm_state_update_info state_info = {
      .pipeline = UINT64_C(0x123456780),
   };
   const struct agx_vdm_index_list_direct_nonindexed_info nonindexed_info = {
      .primitive = 3,
      .count = 7,
      .instances = 1,
      .start = 2,
   };
   const struct agx_vdm_index_list_direct_indexed_info indexed_info = {
      .primitive = 3,
      .index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16,
      .index_buffer = UINT64_C(0x123456780),
      .count = 7,
      .instances = 1,
      .start = 2,
      .index_buffer_size_word = 9,
   };
   const struct agx_vdm_index_list_indirect_nonindexed_info
      indirect_nonindexed_info = {
         .primitive = 3,
         .indirect_buffer = UINT64_C(0x23456789abc0),
      };
   const struct agx_vdm_index_list_indirect_indexed_info
      indirect_indexed_info = {
         .primitive = 3,
         .restart_enable = true,
         .index_size = AGX_VDM_INDEX_LIST_INDEX_SIZE_U16,
         .index_buffer = UINT64_C(0x123456780),
         .indirect_buffer = UINT64_C(0x23456789abc0),
         .restart_index = UINT32_MAX,
         .index_buffer_size_word = 9,
      };
   const struct agx_vdm_tessellate_direct_info tessellate_info = {
      .factor_buffer = UINT64_C(0x123456780),
      .patch_count = 7,
      .instance_count = 1,
      .base_patch = 2,
      .base_instance = 3,
      .instance_stride_word = 4,
      .factor_buffer_size_minus_one = 8,
   };

   CHECK(agx_vdm_ppp_state_core_pack(chip, UINT64_C(0x123456780), 7, &ppp));
   CHECK(agx_vdm_barrier_core_pack(chip, false, &barrier));
   CHECK(agx_vdm_state_update_pack(chip, &state_info, &state));
   CHECK(agx_vdm_index_list_direct_nonindexed_pack(chip, &nonindexed_info,
                                                   &nonindexed));
   CHECK(agx_vdm_index_list_direct_indexed_pack(chip, &indexed_info, &indexed));
   CHECK(agx_vdm_index_list_indirect_nonindexed_pack(
      chip, &indirect_nonindexed_info, &indirect_nonindexed));
   CHECK(agx_vdm_index_list_indirect_indexed_pack(
      chip, &indirect_indexed_info, &indirect_indexed));
   CHECK(agx_vdm_stream_link_core_pack(chip, UINT64_C(0x123456789), &link));
   CHECK(agx_vdm_tessellate_direct_pack(chip, &tessellate_info, &tessellate));
   CHECK(agx_vdm_stream_terminate_core_pack(chip, &terminate));

   const struct {
      const uint8_t *bytes;
      size_t length;
   } records[] = {
      {ppp.bytes, ppp.length},
      {barrier.bytes, barrier.length},
      {state.bytes, state.length},
      {nonindexed.bytes, nonindexed.length},
      {indexed.bytes, indexed.length},
      {indirect_nonindexed.bytes, indirect_nonindexed.length},
      {indirect_indexed.bytes, indirect_indexed.length},
      {link.bytes, link.length},
      {tessellate.bytes, tessellate.length},
      {terminate.bytes, terminate.length},
   };

   for (unsigned r = 0; r < sizeof(records) / sizeof(records[0]); ++r) {
      for (size_t available = 0; available < records[r].length; ++available)
         CHECK(check_rejected(chip, records[r].bytes, available) == 0);

      for (unsigned t = 0;
           t < sizeof(unsupported_targets) / sizeof(unsupported_targets[0]);
           ++t) {
         CHECK(check_rejected(unsupported_targets[t], records[r].bytes,
                              records[r].length) == 0);
      }
   }

   for (uint32_t type = 1; type < 8; ++type) {
      if (type == 1 || type == 2 || type == 3 || type == 4 || type == 5 ||
          type == 6)
         continue;
      const uint8_t word[4] = {0, 0, 0, (uint8_t)(type << 5)};
      CHECK(check_rejected(chip, word, sizeof(word)) == 0);
   }

   uint8_t malformed_ppp[AGX_VDM_PPP_STATE_CORE_LENGTH];
   memcpy(malformed_ppp, ppp.bytes, sizeof(malformed_ppp));
   malformed_ppp[2] = 1;
   CHECK(check_rejected(chip, malformed_ppp, sizeof(malformed_ppp)) == 0);

   static const uint8_t aggregate_multi_agc[AGX_VDM_BARRIER_CORE_LENGTH] = {
      0x7c,
      0x09,
      0x00,
      0x21,
   };
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      CHECK(check_rejected(supported_targets[t], aggregate_multi_agc,
                           sizeof(aggregate_multi_agc)) == 0);
   }

   uint8_t malformed_state[AGX_VDM_STATE_UPDATE_LENGTH];
   memcpy(malformed_state, state.bytes, sizeof(malformed_state));
   malformed_state[0] ^= 1;
   CHECK(check_rejected(chip, malformed_state, sizeof(malformed_state)) == 0);

   uint8_t malformed_link[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   memcpy(malformed_link, link.bytes, sizeof(malformed_link));
   malformed_link[2] = 1;
   CHECK(check_rejected(chip, malformed_link, sizeof(malformed_link)) == 0);

   static const uint8_t
      ungrounded_return[AGX_VDM_STREAM_TERMINATE_CORE_LENGTH] = {
         0x00,
         0x00,
         0x00,
         0xe0,
      };
   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      CHECK(check_rejected(supported_targets[t], ungrounded_return,
                           sizeof(ungrounded_return)) == 0);
   }

   struct agx_vdm_decoded_record record;
   CHECK(!agx_vdm_decode_one(chip, ppp.bytes, ppp.length, NULL));
   CHECK(!agx_vdm_decode_one(chip, NULL, ppp.length, &record));
   return 0;
}

static int
check_mesh_uvs_limit_overflow(void)
{
   struct agx_vdm_mesh_state_info info;
   memset(&info, 0x5a, sizeof(info));
   const struct agx_vdm_mesh_state_info before = info;

   /* uvs_words == 255 overflows ((uvs_words + 1) << 8) out of byte 1 into
    * byte 2 (0x000100ff); must fail closed without mutating info. */
   CHECK(!agx_vdm_m5_mesh_set_output_limits(&info, 192, 64, 255));
   CHECK(memcmp(&info, &before, sizeof(info)) == 0);
   CHECK(!agx_vdm_m5_mesh_set_output_limits(&info, 192, 64, 256));
   CHECK(memcmp(&info, &before, sizeof(info)) == 0);
   CHECK(!agx_vdm_m5_mesh_set_output_limits(NULL, 192, 64, 4));

   /* Positive controls: exact max uvs_words == 254 and min uvs_words == 4. */
   memset(&info, 0, sizeof(info));
   CHECK(agx_vdm_m5_mesh_set_output_limits(&info, 256, 256, 254));
   CHECK(info.raw_prefix[0] == UINT32_C(0x0000fffe));
   CHECK(info.raw_tail[1] == UINT32_C(0x000f00ff));
   CHECK(info.raw_tail[4] == 1u + 256u * 254u / 4u);

   memset(&info, 0, sizeof(info));
   CHECK(agx_vdm_m5_mesh_set_output_limits(&info, 6, 2, 4));
   CHECK(info.raw_prefix[0] == UINT32_C(0x00000504));
   CHECK(info.raw_tail[1] == UINT32_C(0x00000001));
   CHECK(info.raw_tail[4] == UINT32_C(0x00000009));
   return 0;
}

static int
check_mesh_gen1_unpack_validation(void)
{
   static const enum agx_chip gen1_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
      AGX_CHIP_G17P,
   };
   static const enum agx_chip m5_chips[] = {
      AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D,
   };

   struct agx_vdm_mesh_state_info m5_state = {
      .raw_prefix = {UINT32_C(0x504), 0, 0, 0},
      .object_pipeline = UINT64_C(0x0000123456780040),
      .mesh_pipeline = UINT64_C(0x0000123456780080),
      .raw_object_template = UINT32_C(0x20),
      .raw_mesh_template = UINT32_C(0x40),
      .raw_tail = {1, 1, 0, 0, 9},
   };
   uint8_t no_bit10[AGX_VDM_MESH_STATE_LENGTH];
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17S, &m5_state, no_bit10));

   /* Gen1 mesh state records require bit 0x10 in raw_prefix[1] on both pack
    * and unpack (and through agx_vdm_decode_one). */
   for (unsigned i = 0; i < sizeof(gen1_chips) / sizeof(gen1_chips[0]); ++i) {
      struct agx_vdm_mesh_state_info unpacked;
      memset(&unpacked, 0xa5, sizeof(unpacked));
      CHECK(!agx_vdm_mesh_state_unpack(gen1_chips[i], no_bit10,
                                       sizeof(no_bit10), &unpacked));
      const struct agx_vdm_mesh_state_info zero = {0};
      CHECK(memcmp(&unpacked, &zero, sizeof(zero)) == 0);
      CHECK(check_rejected(gen1_chips[i], no_bit10, sizeof(no_bit10)) == 0);

      /* Positive control: with bit 0x10 set, pack/unpack/decode succeed. */
      struct agx_vdm_mesh_state_info gen1_state = m5_state;
      gen1_state.raw_prefix[1] = UINT32_C(0x10);
      uint8_t valid_bytes[AGX_VDM_MESH_STATE_LENGTH];
      CHECK(agx_vdm_mesh_state_pack(gen1_chips[i], &gen1_state, valid_bytes));
      CHECK(agx_vdm_mesh_state_unpack(gen1_chips[i], valid_bytes,
                                      sizeof(valid_bytes), &unpacked));
      CHECK(unpacked.object_pipeline == gen1_state.object_pipeline);
      CHECK(unpacked.mesh_pipeline == gen1_state.mesh_pipeline);
      CHECK(unpacked.raw_prefix[1] == UINT32_C(0x10));

      struct agx_vdm_decoded_record rec;
      CHECK(agx_vdm_decode_one(gen1_chips[i], valid_bytes, sizeof(valid_bytes),
                               &rec));
      CHECK(rec.kind == AGX_VDM_RECORD_MESH_STATE);
      CHECK(rec.length == AGX_VDM_MESH_STATE_LENGTH);
   }

   /* Positive control: M5 chips still accept raw_prefix[1] == 0. */
   for (unsigned i = 0; i < sizeof(m5_chips) / sizeof(m5_chips[0]); ++i) {
      struct agx_vdm_mesh_state_info unpacked;
      CHECK(agx_vdm_mesh_state_unpack(m5_chips[i], no_bit10, sizeof(no_bit10),
                                      &unpacked));
      CHECK(unpacked.object_pipeline == m5_state.object_pipeline);
      CHECK(unpacked.mesh_pipeline == m5_state.mesh_pipeline);
   }
   return 0;
}

static int
check_mesh_pack_unpack_aliasing(void)
{
   static const enum agx_chip chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};

   for (unsigned i = 0; i < sizeof(chips) / sizeof(chips[0]); ++i) {
      const enum agx_chip chip = chips[i];
      const struct agx_vdm_mesh_state_info ref_state = {
         .raw_prefix = {UINT32_C(0x504), UINT32_C(0x10), UINT32_C(0x11),
                        UINT32_C(0x22)},
         .object_pipeline = UINT64_C(0x0000123456780040),
         .mesh_pipeline = UINT64_C(0x0000abcd01230080),
         .raw_object_template = UINT32_C(0x123),
         .raw_mesh_template = UINT32_C(0x456),
         .raw_tail = {1, 2, 3, 4, 9},
      };
      uint8_t ref_state_bytes[AGX_VDM_MESH_STATE_LENGTH];
      CHECK(agx_vdm_mesh_state_pack(chip, &ref_state, ref_state_bytes));

      /* Exact aliasing on mesh_state pack & unpack. */
      union {
         struct agx_vdm_mesh_state_info info;
         uint8_t bytes[AGX_VDM_MESH_STATE_LENGTH];
      } state_u;
      memset(&state_u, 0, sizeof(state_u));
      state_u.info = ref_state;
      CHECK(agx_vdm_mesh_state_pack(chip, &state_u.info, state_u.bytes));
      CHECK(memcmp(state_u.bytes, ref_state_bytes, sizeof(ref_state_bytes)) ==
            0);
      CHECK(agx_vdm_mesh_state_unpack(chip, state_u.bytes,
                                      sizeof(state_u.bytes), &state_u.info));
      CHECK(state_u.info.object_pipeline == ref_state.object_pipeline);
      CHECK(state_u.info.mesh_pipeline == ref_state.mesh_pipeline);
      CHECK(state_u.info.raw_object_template == ref_state.raw_object_template);
      CHECK(state_u.info.raw_mesh_template == ref_state.raw_mesh_template);
      CHECK(memcmp(state_u.info.raw_prefix, ref_state.raw_prefix,
                   sizeof(ref_state.raw_prefix)) == 0);
      CHECK(memcmp(state_u.info.raw_tail, ref_state.raw_tail,
                   sizeof(ref_state.raw_tail)) == 0);

      /* Partial-overlap aliasing (shifted by 4 bytes). */
      union {
         struct agx_vdm_mesh_state_info info;
         uint8_t bytes[sizeof(struct agx_vdm_mesh_state_info) + 16];
      } partial_u;
      memset(&partial_u, 0, sizeof(partial_u));
      partial_u.info = ref_state;
      CHECK(agx_vdm_mesh_state_pack(chip, &partial_u.info,
                                    partial_u.bytes + 4));
      CHECK(memcmp(partial_u.bytes + 4, ref_state_bytes,
                   sizeof(ref_state_bytes)) == 0);
      CHECK(agx_vdm_mesh_state_unpack(chip, partial_u.bytes + 4,
                                      AGX_VDM_MESH_STATE_LENGTH,
                                      &partial_u.info));
      CHECK(partial_u.info.object_pipeline == ref_state.object_pipeline);
      CHECK(partial_u.info.mesh_pipeline == ref_state.mesh_pipeline);

      /* Exact aliasing on mesh_dispatch pack & unpack. */
      const struct agx_vdm_mesh_dispatch_info ref_disp = {
         .threads = {96, 4, 2},
         .local_size = {32, 2, 1},
         .primitive = 6,
      };
      uint8_t ref_disp_bytes[AGX_VDM_MESH_DISPATCH_LENGTH];
      CHECK(agx_vdm_mesh_dispatch_pack(chip, &ref_disp, ref_disp_bytes));

      union {
         struct agx_vdm_mesh_dispatch_info info;
         uint8_t bytes[AGX_VDM_MESH_DISPATCH_LENGTH];
      } disp_u;
      memset(&disp_u, 0, sizeof(disp_u));
      disp_u.info = ref_disp;
      CHECK(agx_vdm_mesh_dispatch_pack(chip, &disp_u.info, disp_u.bytes));
      CHECK(memcmp(disp_u.bytes, ref_disp_bytes, sizeof(ref_disp_bytes)) == 0);
      CHECK(agx_vdm_mesh_dispatch_unpack(chip, disp_u.bytes,
                                         sizeof(disp_u.bytes), &disp_u.info));
      CHECK(disp_u.info.primitive == ref_disp.primitive);
      CHECK(memcmp(disp_u.info.threads, ref_disp.threads,
                   sizeof(ref_disp.threads)) == 0);
      CHECK(memcmp(disp_u.info.local_size, ref_disp.local_size,
                   sizeof(ref_disp.local_size)) == 0);
   }

   /* Aliased threadgroup pack & failure non-mutation. */
   uint32_t tg[3] = {32, 8, 4};
   uint32_t expected_tg = 0;
   CHECK(agx_vdm_mesh_threadgroup_pack(tg, &expected_tg));
   CHECK(agx_vdm_mesh_threadgroup_pack(tg, &tg[0]));
   CHECK(tg[0] == expected_tg);

   uint32_t bad_tg[3] = {1025, 1, 1};
   uint32_t keep = UINT32_C(0xdeadbeef);
   CHECK(!agx_vdm_mesh_threadgroup_pack(bad_tg, &keep));
   CHECK(keep == UINT32_C(0xdeadbeef));
   return 0;
}

static bool
bytes_are_zero(const void *ptr, size_t size)
{
   const uint8_t *bytes = (const uint8_t *)ptr;
   for (size_t i = 0; i < size; ++i) {
      if (bytes[i] != 0)
         return false;
   }
   return true;
}

static int
check_tessellation_state_partial_write_on_failure(void)
{
   /* FRACTIONAL_ODD (2) with stored=63 overflows max_factor (63 + 1 + 1 = 65 > 64).
    * Failure must leave the entire output struct zeroed (no partial writes). */
   uint8_t bad_raw[AGX_VDM_TESSELLATION_STATE_LENGTH];
   agx_store_le32(&bad_raw[0], UINT32_C(0x40000090));
   agx_store_le32(&bad_raw[4],
                  (UINT32_C(2) << 30) | (UINT32_C(1) << 29) |
                     (UINT32_C(63) << 23) | (UINT32_C(1) << 21) |
                     (UINT32_C(1) << 20) | (UINT32_C(1) << 19) |
                     (UINT32_C(3) << 17) | (UINT32_C(1) << 16));
   agx_store_le32(&bad_raw[8], UINT32_C(0x3c00));

   uint8_t good_odd_raw[AGX_VDM_TESSELLATION_STATE_LENGTH];
   agx_store_le32(&good_odd_raw[0], UINT32_C(0x40000090));
   agx_store_le32(&good_odd_raw[4],
                  (UINT32_C(2) << 30) | (UINT32_C(1) << 29) |
                     (UINT32_C(62) << 23) | (UINT32_C(1) << 21) |
                     (UINT32_C(1) << 20));
   agx_store_le32(&good_odd_raw[8], UINT32_C(0x3c00));

   uint8_t good_even_raw[AGX_VDM_TESSELLATION_STATE_LENGTH];
   agx_store_le32(&good_even_raw[0], UINT32_C(0x40000090));
   agx_store_le32(&good_even_raw[4],
                  (UINT32_C(3) << 30) | (UINT32_C(63) << 23) |
                     (UINT32_C(1) << 21));
   agx_store_le32(&good_even_raw[8], UINT32_C(0x3c00));

   for (unsigned t = 0;
        t < sizeof(supported_targets) / sizeof(supported_targets[0]); ++t) {
      const enum agx_chip chip = supported_targets[t];
      struct agx_vdm_tessellation_state_info st;
      memset(&st, 0xa5, sizeof(st));
      CHECK(!agx_vdm_tessellation_state_unpack(chip, bad_raw, sizeof(bad_raw),
                                               &st));
      CHECK(bytes_are_zero(&st, sizeof(st)));

      CHECK(check_rejected(chip, bad_raw, sizeof(bad_raw)) == 0);

      memset(&st, 0xa5, sizeof(st));
      CHECK(agx_vdm_tessellation_state_unpack(chip, good_odd_raw,
                                              sizeof(good_odd_raw), &st));
      CHECK(st.partition == AGX_VDM_TESSELLATION_PARTITION_FRACTIONAL_ODD);
      CHECK(st.counterclockwise);
      CHECK(st.max_factor == 64);
      CHECK(st.quads);
      CHECK(st.scale_half == 0x3c00);

      memset(&st, 0xa5, sizeof(st));
      CHECK(agx_vdm_tessellation_state_unpack(chip, good_even_raw,
                                              sizeof(good_even_raw), &st));
      CHECK(st.partition == AGX_VDM_TESSELLATION_PARTITION_FRACTIONAL_EVEN);
      CHECK(!st.counterclockwise);
      CHECK(st.max_factor == 64);
      CHECK(st.scale_half == 0x3c00);
   }

   return 0;
}

static int
check_tessellate_pack_unpack_aliasing(void)
{
   /* Direct tessellate pack/unpack: exact and partial overlap. */
   const struct agx_vdm_tessellate_direct_info ref_direct = {
      .factor_buffer = UINT64_C(0xab1234567800),
      .patch_count = UINT32_C(0x10203040),
      .instance_count = UINT32_C(0x50607080),
      .base_patch = UINT32_C(0x90a0b0c0),
      .base_instance = UINT32_C(0xd0e0f001),
      .instance_stride_word = UINT32_C(0x70001),
      .factor_buffer_size_minus_one = UINT32_C(0xfedcba98),
   };
   struct agx_vdm_tessellate_direct ref_direct_packed;
   CHECK(agx_vdm_tessellate_direct_pack(AGX_CHIP_G17P, &ref_direct,
                                        &ref_direct_packed));

   union {
      struct agx_vdm_tessellate_direct_info info;
      struct agx_vdm_tessellate_direct out;
      uint8_t bytes[sizeof(struct agx_vdm_tessellate_direct_info) + 16];
   } direct_u;
   memset(&direct_u, 0, sizeof(direct_u));
   direct_u.info = ref_direct;
   CHECK(agx_vdm_tessellate_direct_pack(AGX_CHIP_G17P, &direct_u.info,
                                        &direct_u.out));
   CHECK(direct_u.out.length == ref_direct_packed.length);
   CHECK(memcmp(direct_u.out.bytes, ref_direct_packed.bytes,
                sizeof(ref_direct_packed.bytes)) == 0);
   CHECK(agx_vdm_tessellate_direct_unpack(AGX_CHIP_G17P, direct_u.out.bytes,
                                          direct_u.out.length, &direct_u.info));
   CHECK(direct_u.info.factor_buffer == ref_direct.factor_buffer);
   CHECK(direct_u.info.patch_count == ref_direct.patch_count);
   CHECK(direct_u.info.instance_count == ref_direct.instance_count);
   CHECK(direct_u.info.base_patch == ref_direct.base_patch);
   CHECK(direct_u.info.base_instance == ref_direct.base_instance);
   CHECK(direct_u.info.instance_stride_word == ref_direct.instance_stride_word);
   CHECK(direct_u.info.factor_buffer_size_minus_one ==
         ref_direct.factor_buffer_size_minus_one);

   /* Partial overlap (shifted by 4 bytes). */
   union {
      struct agx_vdm_tessellate_direct_info info;
      struct {
         uint8_t pad[4];
         struct agx_vdm_tessellate_direct out;
      } shifted_out;
      uint8_t bytes[sizeof(struct agx_vdm_tessellate_direct_info) + 16];
   } direct_partial_u;
   memset(&direct_partial_u, 0, sizeof(direct_partial_u));
   direct_partial_u.info = ref_direct;
   CHECK(agx_vdm_tessellate_direct_pack(AGX_CHIP_G17S, &direct_partial_u.info,
                                        &direct_partial_u.shifted_out.out));
   CHECK(direct_partial_u.shifted_out.out.length == ref_direct_packed.length);
   CHECK(memcmp(direct_partial_u.shifted_out.out.bytes, ref_direct_packed.bytes,
                sizeof(ref_direct_packed.bytes)) == 0);
   CHECK(agx_vdm_tessellate_direct_unpack(
      AGX_CHIP_G17S, direct_partial_u.shifted_out.out.bytes,
      direct_partial_u.shifted_out.out.length, &direct_partial_u.info));
   CHECK(direct_partial_u.info.factor_buffer == ref_direct.factor_buffer);
   CHECK(direct_partial_u.info.patch_count == ref_direct.patch_count);
   CHECK(direct_partial_u.info.factor_buffer_size_minus_one ==
         ref_direct.factor_buffer_size_minus_one);

   /* Indirect tessellate pack/unpack: exact and partial overlap. */
   const struct agx_vdm_tessellate_indirect_info ref_indirect = {
      .factor_buffer = UINT64_C(0xcd1000018300),
      .indirect_buffer = UINT64_C(0xef100001cf04),
      .instance_stride_word = UINT32_C(0x54321),
      .factor_buffer_size_minus_one = UINT32_C(0x01020304),
   };
   struct agx_vdm_tessellate_indirect ref_indirect_packed;
   CHECK(agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, &ref_indirect,
                                          &ref_indirect_packed));

   union {
      struct agx_vdm_tessellate_indirect_info info;
      struct agx_vdm_tessellate_indirect out;
   } indirect_u;
   memset(&indirect_u, 0, sizeof(indirect_u));
   indirect_u.info = ref_indirect;
   CHECK(agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, &indirect_u.info,
                                          &indirect_u.out));
   CHECK(indirect_u.out.length == ref_indirect_packed.length);
   CHECK(memcmp(indirect_u.out.bytes, ref_indirect_packed.bytes,
                sizeof(ref_indirect_packed.bytes)) == 0);
   CHECK(agx_vdm_tessellate_indirect_unpack(
      AGX_CHIP_G17P, indirect_u.out.bytes, indirect_u.out.length,
      &indirect_u.info));
   CHECK(indirect_u.info.factor_buffer == ref_indirect.factor_buffer);
   CHECK(indirect_u.info.indirect_buffer == ref_indirect.indirect_buffer);
   CHECK(indirect_u.info.instance_stride_word ==
         ref_indirect.instance_stride_word);
   CHECK(indirect_u.info.factor_buffer_size_minus_one ==
         ref_indirect.factor_buffer_size_minus_one);

   union {
      struct agx_vdm_tessellate_indirect_info info;
      struct {
         uint8_t pad[4];
         struct agx_vdm_tessellate_indirect out;
      } shifted_out;
   } indirect_partial_u;
   memset(&indirect_partial_u, 0, sizeof(indirect_partial_u));
   indirect_partial_u.info = ref_indirect;
   CHECK(agx_vdm_tessellate_indirect_pack(
      AGX_CHIP_G17P, &indirect_partial_u.info,
      &indirect_partial_u.shifted_out.out));
   CHECK(memcmp(indirect_partial_u.shifted_out.out.bytes,
                ref_indirect_packed.bytes,
                sizeof(ref_indirect_packed.bytes)) == 0);
   CHECK(agx_vdm_tessellate_indirect_unpack(
      AGX_CHIP_G17P, indirect_partial_u.shifted_out.out.bytes,
      indirect_partial_u.shifted_out.out.length, &indirect_partial_u.info));
   CHECK(indirect_partial_u.info.factor_buffer == ref_indirect.factor_buffer);
   CHECK(indirect_partial_u.info.indirect_buffer ==
         ref_indirect.indirect_buffer);

   /* Tessellation state unpack: exact and partial overlap. */
   uint8_t state_raw[AGX_VDM_TESSELLATION_STATE_LENGTH];
   agx_store_le32(&state_raw[0], UINT32_C(0x40000090));
   agx_store_le32(&state_raw[4],
                  (UINT32_C(2) << 30) | (UINT32_C(1) << 29) |
                     (UINT32_C(15) << 23) | (UINT32_C(1) << 21) |
                     (UINT32_C(1) << 20) | (UINT32_C(1) << 19) |
                     (UINT32_C(2) << 17) | (UINT32_C(1) << 16));
   agx_store_le32(&state_raw[8], UINT32_C(0x4000));

   struct agx_vdm_tessellation_state_info ref_state;
   CHECK(agx_vdm_tessellation_state_unpack(AGX_CHIP_G17P, state_raw,
                                           sizeof(state_raw), &ref_state));

   union {
      struct agx_vdm_tessellation_state_info info;
      uint8_t bytes[sizeof(struct agx_vdm_tessellation_state_info) + 16];
   } state_u;
   memset(&state_u, 0, sizeof(state_u));
   memcpy(state_u.bytes, state_raw, sizeof(state_raw));
   CHECK(agx_vdm_tessellation_state_unpack(AGX_CHIP_G17P, state_u.bytes,
                                           sizeof(state_raw), &state_u.info));
   CHECK(state_u.info.partition == ref_state.partition);
   CHECK(state_u.info.counterclockwise == ref_state.counterclockwise);
   CHECK(state_u.info.max_factor == ref_state.max_factor);
   CHECK(state_u.info.quads == ref_state.quads);
   CHECK(state_u.info.float_factors == ref_state.float_factors);
   CHECK(state_u.info.step == ref_state.step);
   CHECK(state_u.info.program_flag == ref_state.program_flag);
   CHECK(state_u.info.scale_half == ref_state.scale_half);

   memset(&state_u, 0, sizeof(state_u));
   memcpy(state_u.bytes + 4, state_raw, sizeof(state_raw));
   CHECK(agx_vdm_tessellation_state_unpack(
      AGX_CHIP_G17S, state_u.bytes + 4, sizeof(state_raw), &state_u.info));
   CHECK(state_u.info.partition == ref_state.partition);
   CHECK(state_u.info.max_factor == ref_state.max_factor);
   CHECK(state_u.info.scale_half == ref_state.scale_half);

   /* NULL and invalid input guards must zero non-NULL output buffers. */
   struct agx_vdm_tessellate_direct d_out;
   memset(&d_out, 0xa5, sizeof(d_out));
   CHECK(!agx_vdm_tessellate_direct_pack(AGX_CHIP_G17P, NULL, &d_out));
   CHECK(bytes_are_zero(&d_out, sizeof(d_out)));
   CHECK(!agx_vdm_tessellate_direct_pack(AGX_CHIP_G17P, &ref_direct, NULL));

   struct agx_vdm_tessellate_direct_info d_info;
   memset(&d_info, 0xa5, sizeof(d_info));
   CHECK(!agx_vdm_tessellate_direct_unpack(
      AGX_CHIP_G17P, NULL, AGX_VDM_TESSELLATE_DIRECT_LENGTH, &d_info));
   CHECK(bytes_are_zero(&d_info, sizeof(d_info)));
   CHECK(!agx_vdm_tessellate_direct_unpack(AGX_CHIP_G17P, ref_direct_packed.bytes,
                                           ref_direct_packed.length, NULL));

   struct agx_vdm_tessellate_indirect i_out;
   memset(&i_out, 0xa5, sizeof(i_out));
   CHECK(!agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, NULL, &i_out));
   CHECK(bytes_are_zero(&i_out, sizeof(i_out)));
   CHECK(!agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, &ref_indirect, NULL));

   struct agx_vdm_tessellate_indirect_info i_info;
   memset(&i_info, 0xa5, sizeof(i_info));
   CHECK(!agx_vdm_tessellate_indirect_unpack(
      AGX_CHIP_G17P, NULL, AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH, &i_info));
   CHECK(bytes_are_zero(&i_info, sizeof(i_info)));
   CHECK(!agx_vdm_tessellate_indirect_unpack(
      AGX_CHIP_G17P, ref_indirect_packed.bytes, ref_indirect_packed.length,
      NULL));

   struct agx_vdm_tessellation_state_info s_info;
   memset(&s_info, 0xa5, sizeof(s_info));
   CHECK(!agx_vdm_tessellation_state_unpack(
      AGX_CHIP_G17P, NULL, AGX_VDM_TESSELLATION_STATE_LENGTH, &s_info));
   CHECK(bytes_are_zero(&s_info, sizeof(s_info)));
   CHECK(!agx_vdm_tessellation_state_unpack(AGX_CHIP_G17P, state_raw,
                                            sizeof(state_raw), NULL));

   return 0;
}

static bool
decoded_records_equal(const struct agx_vdm_decoded_record *a,
                      const struct agx_vdm_decoded_record *b)
{
   if (a->kind != b->kind || a->length != b->length || a->chip != b->chip)
      return false;

   switch (a->kind) {
   case AGX_VDM_RECORD_PPP_STATE_UPDATE:
      return a->data.ppp_state_update.pointer ==
                b->data.ppp_state_update.pointer &&
             a->data.ppp_state_update.size_words ==
                b->data.ppp_state_update.size_words;
   case AGX_VDM_RECORD_BARRIER:
   case AGX_VDM_RECORD_STREAM_TERMINATE:
      return true;
   case AGX_VDM_RECORD_STATE_UPDATE:
      return a->data.state_update.raw_vertex_shader_word0 ==
                b->data.state_update.raw_vertex_shader_word0 &&
             a->data.state_update.pipeline == b->data.state_update.pipeline &&
             a->data.state_update.raw_pipeline_template ==
                b->data.state_update.raw_pipeline_template &&
             a->data.state_update.raw_vertex_outputs[0] ==
                b->data.state_update.raw_vertex_outputs[0] &&
             a->data.state_update.raw_vertex_outputs[1] ==
                b->data.state_update.raw_vertex_outputs[1] &&
             a->data.state_update.raw_vertex_unknown ==
                b->data.state_update.raw_vertex_unknown;
   case AGX_VDM_RECORD_INDEX_LIST_NONINDEXED:
      return a->data.index_list_nonindexed.primitive ==
                b->data.index_list_nonindexed.primitive &&
             a->data.index_list_nonindexed.count ==
                b->data.index_list_nonindexed.count &&
             a->data.index_list_nonindexed.instances ==
                b->data.index_list_nonindexed.instances &&
             a->data.index_list_nonindexed.start ==
                b->data.index_list_nonindexed.start;
   case AGX_VDM_RECORD_INDEX_LIST_INDEXED:
      return a->data.index_list_indexed.primitive ==
                b->data.index_list_indexed.primitive &&
             a->data.index_list_indexed.restart_enable ==
                b->data.index_list_indexed.restart_enable &&
             a->data.index_list_indexed.index_size ==
                b->data.index_list_indexed.index_size &&
             a->data.index_list_indexed.index_buffer ==
                b->data.index_list_indexed.index_buffer &&
             a->data.index_list_indexed.count ==
                b->data.index_list_indexed.count &&
             a->data.index_list_indexed.instances ==
                b->data.index_list_indexed.instances &&
             a->data.index_list_indexed.start ==
                b->data.index_list_indexed.start &&
             a->data.index_list_indexed.index_buffer_size_word ==
                b->data.index_list_indexed.index_buffer_size_word;
   case AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED:
      return a->data.index_list_indirect_nonindexed.primitive ==
                b->data.index_list_indirect_nonindexed.primitive &&
             a->data.index_list_indirect_nonindexed.indirect_buffer ==
                b->data.index_list_indirect_nonindexed.indirect_buffer;
   case AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED:
      return a->data.index_list_indirect_indexed.primitive ==
                b->data.index_list_indirect_indexed.primitive &&
             a->data.index_list_indirect_indexed.restart_enable ==
                b->data.index_list_indirect_indexed.restart_enable &&
             a->data.index_list_indirect_indexed.index_size ==
                b->data.index_list_indirect_indexed.index_size &&
             a->data.index_list_indirect_indexed.index_buffer ==
                b->data.index_list_indirect_indexed.index_buffer &&
             a->data.index_list_indirect_indexed.indirect_buffer ==
                b->data.index_list_indirect_indexed.indirect_buffer &&
             a->data.index_list_indirect_indexed.restart_index ==
                b->data.index_list_indirect_indexed.restart_index &&
             a->data.index_list_indirect_indexed.index_buffer_size_word ==
                b->data.index_list_indirect_indexed.index_buffer_size_word;
   case AGX_VDM_RECORD_STREAM_LINK:
      return a->data.stream_link.target == b->data.stream_link.target;
   case AGX_VDM_RECORD_TESSELLATE_DIRECT:
      return a->data.tessellate_direct.factor_buffer ==
                b->data.tessellate_direct.factor_buffer &&
             a->data.tessellate_direct.patch_count ==
                b->data.tessellate_direct.patch_count &&
             a->data.tessellate_direct.instance_count ==
                b->data.tessellate_direct.instance_count &&
             a->data.tessellate_direct.base_patch ==
                b->data.tessellate_direct.base_patch &&
             a->data.tessellate_direct.base_instance ==
                b->data.tessellate_direct.base_instance &&
             a->data.tessellate_direct.instance_stride_word ==
                b->data.tessellate_direct.instance_stride_word &&
             a->data.tessellate_direct.factor_buffer_size_minus_one ==
                b->data.tessellate_direct.factor_buffer_size_minus_one;
   case AGX_VDM_RECORD_TESSELLATE_INDIRECT:
      return a->data.tessellate_indirect.factor_buffer ==
                b->data.tessellate_indirect.factor_buffer &&
             a->data.tessellate_indirect.indirect_buffer ==
                b->data.tessellate_indirect.indirect_buffer &&
             a->data.tessellate_indirect.instance_stride_word ==
                b->data.tessellate_indirect.instance_stride_word &&
             a->data.tessellate_indirect.factor_buffer_size_minus_one ==
                b->data.tessellate_indirect.factor_buffer_size_minus_one;
   case AGX_VDM_RECORD_TESSELLATION_STATE:
      return a->data.tessellation_state.partition ==
                b->data.tessellation_state.partition &&
             a->data.tessellation_state.counterclockwise ==
                b->data.tessellation_state.counterclockwise &&
             a->data.tessellation_state.max_factor ==
                b->data.tessellation_state.max_factor &&
             a->data.tessellation_state.quads ==
                b->data.tessellation_state.quads &&
             a->data.tessellation_state.float_factors ==
                b->data.tessellation_state.float_factors &&
             a->data.tessellation_state.step ==
                b->data.tessellation_state.step &&
             a->data.tessellation_state.program_flag ==
                b->data.tessellation_state.program_flag &&
             a->data.tessellation_state.scale_half ==
                b->data.tessellation_state.scale_half;
   case AGX_VDM_RECORD_MESH_STATE:
      return memcmp(a->data.mesh_state.raw_prefix,
                    b->data.mesh_state.raw_prefix,
                    sizeof(a->data.mesh_state.raw_prefix)) == 0 &&
             a->data.mesh_state.object_pipeline ==
                b->data.mesh_state.object_pipeline &&
             a->data.mesh_state.mesh_pipeline ==
                b->data.mesh_state.mesh_pipeline &&
             a->data.mesh_state.raw_object_template ==
                b->data.mesh_state.raw_object_template &&
             a->data.mesh_state.raw_mesh_template ==
                b->data.mesh_state.raw_mesh_template &&
             memcmp(a->data.mesh_state.raw_tail, b->data.mesh_state.raw_tail,
                    sizeof(a->data.mesh_state.raw_tail)) == 0;
   case AGX_VDM_RECORD_MESH_DISPATCH:
      return memcmp(a->data.mesh_dispatch.threads,
                    b->data.mesh_dispatch.threads,
                    sizeof(a->data.mesh_dispatch.threads)) == 0 &&
             memcmp(a->data.mesh_dispatch.local_size,
                    b->data.mesh_dispatch.local_size,
                    sizeof(a->data.mesh_dispatch.local_size)) == 0 &&
             a->data.mesh_dispatch.primitive == b->data.mesh_dispatch.primitive;
   default:
      return false;
   }
}

static int
check_decode_one_aliased_case(enum agx_chip chip, const void *src_bytes,
                              size_t len, enum agx_vdm_record_kind expected_kind)
{
   struct agx_vdm_decoded_record ref;
   memset(&ref, 0xa5, sizeof(ref));
   CHECK(agx_vdm_decode_one(chip, src_bytes, len, &ref));
   CHECK(ref.kind == expected_kind);
   CHECK(ref.length == len);
   CHECK(ref.chip == chip);

   /* Exact overlap: bytes == &record. */
   union {
      struct agx_vdm_decoded_record record;
      uint8_t bytes[sizeof(struct agx_vdm_decoded_record) + 16];
   } u;
   memset(&u, 0xa5, sizeof(u));
   memcpy(u.bytes, src_bytes, len);
   CHECK(agx_vdm_decode_one(chip, u.bytes, len, &u.record));
   CHECK(decoded_records_equal(&u.record, &ref));

   /* Partial overlap: bytes == (uint8_t *)&record + 4. */
   memset(&u, 0xa5, sizeof(u));
   memcpy(u.bytes + 4, src_bytes, len);
   CHECK(agx_vdm_decode_one(chip, u.bytes + 4, len, &u.record));
   CHECK(decoded_records_equal(&u.record, &ref));

   return 0;
}

static int
check_vdm_decode_one_aliasing(void)
{
   /* Without staging, early memset(record, 0, ...) wipes aliased bytes to 0,
    * causing block_type==0 to silently misdecode ANY record as
    * PPP_STATE_UPDATE(pointer=0, size_words=0) and return true! */
   const struct agx_vdm_tessellate_direct_info tess_direct_info = {
      .factor_buffer = UINT64_C(0xab1234567800),
      .patch_count = 16,
      .instance_count = 3,
      .base_patch = 2,
      .base_instance = 1,
      .instance_stride_word = 0x1234,
      .factor_buffer_size_minus_one = 0x7ff,
   };
   struct agx_vdm_tessellate_direct tess_direct;
   CHECK(agx_vdm_tessellate_direct_pack(AGX_CHIP_G17P, &tess_direct_info,
                                        &tess_direct));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, tess_direct.bytes,
                                       tess_direct.length,
                                       AGX_VDM_RECORD_TESSELLATE_DIRECT) == 0);

   const struct agx_vdm_tessellate_indirect_info tess_indirect_info = {
      .factor_buffer = UINT64_C(0x10000018300),
      .indirect_buffer = UINT64_C(0x1000001cf00),
      .instance_stride_word = 0x22,
      .factor_buffer_size_minus_one = 5,
   };
   struct agx_vdm_tessellate_indirect tess_indirect;
   CHECK(agx_vdm_tessellate_indirect_pack(AGX_CHIP_G17P, &tess_indirect_info,
                                          &tess_indirect));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, tess_indirect.bytes,
                                       tess_indirect.length,
                                       AGX_VDM_RECORD_TESSELLATE_INDIRECT) ==
         0);

   uint8_t tess_state[AGX_VDM_TESSELLATION_STATE_LENGTH];
   agx_store_le32(&tess_state[0], UINT32_C(0x40000090));
   agx_store_le32(&tess_state[4],
                  (UINT32_C(1) << 30) | (UINT32_C(7) << 23) |
                     (UINT32_C(1) << 21));
   agx_store_le32(&tess_state[8], UINT32_C(0x3c00));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, tess_state,
                                       sizeof(tess_state),
                                       AGX_VDM_RECORD_TESSELLATION_STATE) == 0);

   struct agx_vdm_barrier_core barrier;
   CHECK(agx_vdm_barrier_core_pack(AGX_CHIP_G17P, false, &barrier));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, barrier.bytes,
                                       barrier.length,
                                       AGX_VDM_RECORD_BARRIER) == 0);

   const struct agx_vdm_state_update_info state_upd_info = {
      .raw_vertex_shader_word0 = UINT32_C(0x10203040),
      .pipeline = UINT64_C(0xa123456780),
      .raw_pipeline_template = UINT32_C(0x002abcde),
      .raw_vertex_outputs = {UINT32_C(0x55667788), UINT32_C(0x99aabbcc)},
      .raw_vertex_unknown = UINT32_C(0xddeeff00),
   };
   struct agx_vdm_state_update state_upd;
   CHECK(agx_vdm_state_update_pack(AGX_CHIP_G17P, &state_upd_info, &state_upd));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, state_upd.bytes,
                                       state_upd.length,
                                       AGX_VDM_RECORD_STATE_UPDATE) == 0);

   struct agx_vdm_stream_terminate_core term;
   CHECK(agx_vdm_stream_terminate_core_pack(AGX_CHIP_G17P, &term));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, term.bytes, term.length,
                                       AGX_VDM_RECORD_STREAM_TERMINATE) == 0);

   struct agx_vdm_stream_link_core link;
   CHECK(agx_vdm_stream_link_core_pack(AGX_CHIP_G17P, UINT64_C(0xcd12345678),
                                       &link));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17P, link.bytes, link.length,
                                       AGX_VDM_RECORD_STREAM_LINK) == 0);

   const struct agx_vdm_index_list_direct_nonindexed_info draw_info = {
      .primitive = 9,
      .count = 6,
      .instances = 2,
      .start = 1,
   };
   struct agx_vdm_index_list_direct_nonindexed draw_packed;
   CHECK(agx_vdm_index_list_direct_nonindexed_pack(
      agx_vdm_index_list_record_chip(AGX_CHIP_G17P), &draw_info, &draw_packed));
   CHECK(check_decode_one_aliased_case(
            AGX_CHIP_G17P, draw_packed.bytes, draw_packed.length,
            AGX_VDM_RECORD_INDEX_LIST_NONINDEXED) == 0);

   const struct agx_vdm_mesh_state_info mesh_info = {
      .raw_prefix = {UINT32_C(0x504), UINT32_C(0x10), UINT32_C(0x11),
                     UINT32_C(0x22)},
      .object_pipeline = UINT64_C(0x0000123456780040),
      .mesh_pipeline = UINT64_C(0x0000abcd01230080),
      .raw_object_template = UINT32_C(0x123),
      .raw_mesh_template = UINT32_C(0x456),
      .raw_tail = {1, 2, 3, 4, 9},
   };
   uint8_t mesh_bytes[AGX_VDM_MESH_STATE_LENGTH];
   CHECK(agx_vdm_mesh_state_pack(AGX_CHIP_G17G, &mesh_info, mesh_bytes));
   CHECK(check_decode_one_aliased_case(AGX_CHIP_G17G, mesh_bytes,
                                       sizeof(mesh_bytes),
                                       AGX_VDM_RECORD_MESH_STATE) == 0);

   /* Aliased invalid record must fail and clear record. */
   union {
      struct agx_vdm_decoded_record record;
      uint8_t bytes[sizeof(struct agx_vdm_decoded_record)];
   } bad_u;
   memset(&bad_u, 0xff, sizeof(bad_u));
   CHECK(!agx_vdm_decode_one(AGX_CHIP_G17P, bad_u.bytes, sizeof(bad_u.bytes),
                             &bad_u.record));
   CHECK(record_is_cleared(&bad_u.record));

   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-mesh-uvs-limit-overflow"))
         return check_mesh_uvs_limit_overflow();
      if (!strcmp(argv[1], "--check-mesh-gen1-unpack-validation"))
         return check_mesh_gen1_unpack_validation();
      if (!strcmp(argv[1], "--check-mesh-pack-unpack-aliasing"))
         return check_mesh_pack_unpack_aliasing();
      if (!strcmp(argv[1], "--check-tessellation-state-partial-write"))
         return check_tessellation_state_partial_write_on_failure();
      if (!strcmp(argv[1], "--check-tessellate-aliasing"))
         return check_tessellate_pack_unpack_aliasing();
      if (!strcmp(argv[1], "--check-vdm-decode-aliasing"))
         return check_vdm_decode_one_aliasing();
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }

   CHECK(test_ppp_state_update() == 0);
   CHECK(test_barrier() == 0);
   CHECK(test_state_update() == 0);
   CHECK(test_index_lists() == 0);
   CHECK(test_indirect_index_lists() == 0);
   CHECK(test_stream_link() == 0);
   CHECK(test_tessellate_direct() == 0);
   CHECK(test_stream_terminate() == 0);
   CHECK(test_rejection() == 0);
   CHECK(check_mesh_uvs_limit_overflow() == 0);
   CHECK(check_mesh_gen1_unpack_validation() == 0);
   CHECK(check_mesh_pack_unpack_aliasing() == 0);
   CHECK(check_tessellation_state_partial_write_on_failure() == 0);
   CHECK(check_tessellate_pack_unpack_aliasing() == 0);
   CHECK(check_vdm_decode_one_aliasing() == 0);

   printf("agx_vdm_decode_core: %u checks passed\n", checks);
   return 0;
}
