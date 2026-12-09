/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_vdm_decode_core.h"
#include "agx_bytes.h"

#include "agx_vdm_barrier_core.h"
#include "agx_vdm_ppp_state_core.h"
#include "agx_vdm_stream_link_core.h"
#include "agx_vdm_stream_terminate_core.h"
#include "agx_vdm_tessellate_core.h"

#include <string.h>

bool
agx_vdm_decode_one(enum agx_chip chip, const void *bytes, size_t available,
                   struct agx_vdm_decoded_record *record)
{
   if (!record)
      return false;

   if (!bytes || available < sizeof(uint32_t)) {
      memset(record, 0, sizeof(*record));
      return false;
   }

   struct agx_vdm_decoded_record staged;
   memset(&staged, 0, sizeof(staged));
   const uint32_t word0 = agx_load_le32(bytes);
   const uint8_t block_type = word0 >> 29;

   /* Native M5 mesh forms share block types with ordinary state/index
    * records. Match their exact captured headers before those grammars. */
   if (word0 == AGX_VDM_MESH_STATE_HEADER) {
      if (available < AGX_VDM_MESH_STATE_LENGTH ||
          !agx_vdm_mesh_state_unpack(chip, bytes, AGX_VDM_MESH_STATE_LENGTH,
                                    &staged.data.mesh_state))
         goto fail;
      staged.kind = AGX_VDM_RECORD_MESH_STATE;
      staged.length = AGX_VDM_MESH_STATE_LENGTH;
      staged.chip = chip;
      memcpy(record, &staged, sizeof(*record));
      return true;
   }
   if ((word0 & ~UINT32_C(0xff00)) == AGX_VDM_MESH_DISPATCH_BASE) {
      if (available < AGX_VDM_MESH_DISPATCH_LENGTH ||
          !agx_vdm_mesh_dispatch_unpack(chip, bytes, AGX_VDM_MESH_DISPATCH_LENGTH,
                                       &staged.data.mesh_dispatch))
         goto fail;
      staged.kind = AGX_VDM_RECORD_MESH_DISPATCH;
      staged.length = AGX_VDM_MESH_DISPATCH_LENGTH;
      staged.chip = chip;
      memcpy(record, &staged, sizeof(*record));
      return true;
   }

   switch (block_type) {
   case 0: {
      uint64_t pointer;
      uint32_t size_words;
      if (available < AGX_VDM_PPP_STATE_CORE_LENGTH ||
          !agx_vdm_ppp_state_core_unpack(
             chip, bytes, AGX_VDM_PPP_STATE_CORE_LENGTH, &pointer, &size_words))
         goto fail;

      staged.kind = AGX_VDM_RECORD_PPP_STATE_UPDATE;
      staged.length = AGX_VDM_PPP_STATE_CORE_LENGTH;
      staged.chip = chip;
      staged.data.ppp_state_update.pointer = pointer;
      staged.data.ppp_state_update.size_words = size_words;
      memcpy(record, &staged, sizeof(*record));
      return true;
   }

   case 1:
      if (available < AGX_VDM_BARRIER_CORE_LENGTH ||
          !agx_vdm_barrier_core_unpack(chip, bytes,
                                       AGX_VDM_BARRIER_CORE_LENGTH))
         goto fail;

      staged.kind = AGX_VDM_RECORD_BARRIER;
      staged.length = AGX_VDM_BARRIER_CORE_LENGTH;
      staged.chip = chip;
      memcpy(record, &staged, sizeof(*record));
      return true;

   case 2: {
      const bool hal300 = agx_chip_hal300_path(chip);
      const size_t indirect_indexed_length =
         hal300 ? AGX_VDM_INDEX_LIST_INDIRECT_INDEXED_MAX_LENGTH
                : AGX_VDM_INDEX_LIST_INDIRECT_INDEXED_MAX_LENGTH - 4;
      struct agx_vdm_state_update_info state_update;
      struct agx_vdm_index_list_indirect_indexed_info indirect_indexed;
      struct agx_vdm_tessellation_state_info tessellation_state;
      const bool is_state_update =
         available >= AGX_VDM_STATE_UPDATE_LENGTH &&
         agx_vdm_state_update_unpack(chip, bytes, AGX_VDM_STATE_UPDATE_LENGTH,
                                     &state_update);
      const bool is_indirect_indexed =
         available >= indirect_indexed_length &&
         agx_vdm_index_list_indirect_indexed_unpack(
            agx_vdm_index_list_record_chip(chip), bytes,
            indirect_indexed_length, &indirect_indexed);

      const bool is_tessellation_state =
         available >= AGX_VDM_TESSELLATION_STATE_LENGTH &&
         agx_vdm_tessellation_state_unpack(chip, bytes,
                                           AGX_VDM_TESSELLATION_STATE_LENGTH,
                                           &tessellation_state);

      /* The indexed-indirect form starts with its exact 8-byte restart State
       * Update.  Require a unique complete grammar match rather than treating
       * that prefix as a standalone state record. */
      if ((unsigned)is_state_update + (unsigned)is_indirect_indexed +
             (unsigned)is_tessellation_state !=
          1)
         goto fail;

      staged.chip = chip;
      if (is_tessellation_state) {
         staged.kind = AGX_VDM_RECORD_TESSELLATION_STATE;
         staged.length = AGX_VDM_TESSELLATION_STATE_LENGTH;
         staged.data.tessellation_state = tessellation_state;
      } else if (is_state_update) {
         staged.kind = AGX_VDM_RECORD_STATE_UPDATE;
         staged.length = AGX_VDM_STATE_UPDATE_LENGTH;
         staged.data.state_update = state_update;
      } else {
         staged.kind = AGX_VDM_RECORD_INDEX_LIST_INDIRECT_INDEXED;
         staged.length = (uint8_t)indirect_indexed_length;
         staged.data.index_list_indirect_indexed = indirect_indexed;
      }
      memcpy(record, &staged, sizeof(*record));
      return true;
   }

   case 3: {
      const bool hal300 = agx_chip_hal300_path(chip);
      const size_t indexed_length = hal300 ? 32 : 28;
      const size_t nonindexed_length =
         agx_vdm_index_list_nonindexed_has_tail(chip) ? 20 : 16;
      const size_t indirect_nonindexed_length =
         hal300 ? AGX_VDM_INDEX_LIST_INDIRECT_NONINDEXED_MAX_LENGTH
                : AGX_VDM_INDEX_LIST_INDIRECT_NONINDEXED_MAX_LENGTH - 4;
      struct agx_vdm_index_list_direct_indexed_info indexed;
      struct agx_vdm_index_list_direct_nonindexed_info nonindexed;
      struct agx_vdm_index_list_indirect_nonindexed_info indirect_nonindexed;
      const bool is_indexed =
         available >= indexed_length &&
         agx_vdm_index_list_direct_indexed_unpack(
            agx_vdm_index_list_record_chip(chip), bytes, indexed_length,
            &indexed);
      const bool is_nonindexed =
         available >= nonindexed_length &&
         agx_vdm_index_list_direct_nonindexed_unpack(
            agx_vdm_index_list_record_chip(chip), bytes, nonindexed_length,
            &nonindexed);
      const bool is_indirect_nonindexed =
         available >= indirect_nonindexed_length &&
         agx_vdm_index_list_indirect_nonindexed_unpack(
            agx_vdm_index_list_record_chip(chip), bytes,
            indirect_nonindexed_length, &indirect_nonindexed);

      if ((unsigned)is_indexed + (unsigned)is_nonindexed +
             (unsigned)is_indirect_nonindexed !=
          1)
         goto fail;

      staged.chip = chip;
      if (is_indexed) {
         staged.kind = AGX_VDM_RECORD_INDEX_LIST_INDEXED;
         staged.length = (uint8_t)indexed_length;
         staged.data.index_list_indexed = indexed;
      } else if (is_nonindexed) {
         staged.kind = AGX_VDM_RECORD_INDEX_LIST_NONINDEXED;
         staged.length = (uint8_t)nonindexed_length;
         staged.data.index_list_nonindexed = nonindexed;
      } else {
         staged.kind = AGX_VDM_RECORD_INDEX_LIST_INDIRECT_NONINDEXED;
         staged.length = (uint8_t)indirect_nonindexed_length;
         staged.data.index_list_indirect_nonindexed = indirect_nonindexed;
      }
      memcpy(record, &staged, sizeof(*record));
      return true;
   }

   case 4: {
      uint64_t target;
      if (available < AGX_VDM_STREAM_LINK_CORE_LENGTH ||
          !agx_vdm_stream_link_core_unpack(
             chip, bytes, AGX_VDM_STREAM_LINK_CORE_LENGTH, &target))
         goto fail;

      staged.kind = AGX_VDM_RECORD_STREAM_LINK;
      staged.length = AGX_VDM_STREAM_LINK_CORE_LENGTH;
      staged.chip = chip;
      staged.data.stream_link.target = target;
      memcpy(record, &staged, sizeof(*record));
      return true;
   }

   case 5:
      if (available >= AGX_VDM_TESSELLATE_DIRECT_LENGTH &&
          agx_vdm_tessellate_direct_unpack(
             chip, bytes, AGX_VDM_TESSELLATE_DIRECT_LENGTH,
             &staged.data.tessellate_direct)) {
         staged.kind = AGX_VDM_RECORD_TESSELLATE_DIRECT;
         staged.length = AGX_VDM_TESSELLATE_DIRECT_LENGTH;
      } else if (available >= AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH &&
                 agx_vdm_tessellate_indirect_unpack(
                    chip, bytes, AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH,
                    &staged.data.tessellate_indirect)) {
         staged.kind = AGX_VDM_RECORD_TESSELLATE_INDIRECT;
         staged.length = AGX_VDM_TESSELLATE_INDIRECT_CORE_LENGTH;
      } else {
         goto fail;
      }

      staged.chip = chip;
      memcpy(record, &staged, sizeof(*record));
      return true;

   case 6:
      if (available < AGX_VDM_STREAM_TERMINATE_CORE_LENGTH ||
          !agx_vdm_stream_terminate_core_unpack(
             chip, bytes, AGX_VDM_STREAM_TERMINATE_CORE_LENGTH))
         goto fail;

      staged.kind = AGX_VDM_RECORD_STREAM_TERMINATE;
      staged.length = AGX_VDM_STREAM_TERMINATE_CORE_LENGTH;
      staged.chip = chip;
      memcpy(record, &staged, sizeof(*record));
      return true;

   case 7:
   default:
      goto fail;
   }

fail:
   memset(record, 0, sizeof(*record));
   return false;
}
