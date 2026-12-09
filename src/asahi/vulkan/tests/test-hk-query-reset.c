/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/libagx/query.h"
#include "hk_cmd_buffer.h"
#include "hk_query_pool.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned flushes, reservations;

/* Exercise the production drain hook with command emission replaced by a
 * recorder. No device or BO allocation is needed to close an existing stream.
 */
void
hk_ensure_cs_has_space(struct hk_cmd_buffer *cmd, struct hk_cs *cs, size_t size)
{
   assert(cmd == cs->cmd);
   assert(size == AGX3_CDM_BARRIER_SIZE);
   reservations++;
}

void
hk_cdm_cache_flush(struct hk_device *dev, struct hk_cs *cs)
{
   (void)dev;
   assert(cs->query_reset_pending);
   assert(reservations == flushes + 1);
   flushes++;
}

/* All fixtures reuse a nonempty, already allocated general stream. These
 * paths must not allocate, change dependencies, discard a stream or emit
 * unrelated work while draining query resets. */
void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

void
hk_sync_check_cs(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)size;
   (void)alignment;
   abort();
}

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   (void)set;
   abort();
}

void
hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_cs **slot, bool compute)
{
   (void)cmd;
   (void)cs;
   (void)slot;
   (void)compute;
   abort();
}

void
hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* These devices never map memory at a second address, so the real
 * function adds no flush either.
 */
void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

/* No tessellation is batched here. */
void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

/* No robust-index repairs are queued here. */
void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* Query resets are not transfers. */
void
hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

static void
test_query_reset_layouts(void)
{
   const struct {
      uint16_t reports;
      bool separate, indexed;
      uint16_t shift;
      enum libagx_query_layout variant;
   } cases[] = {
      {1, false, false, 0, LIBAGX_QUERY_LAYOUT_SENTINEL},
      {1, true, false, 0, LIBAGX_QUERY_LAYOUT_LINEAR},
      {1, true, true, 0, LIBAGX_QUERY_LAYOUT_INDEXED},
      {1, true, true, 1, LIBAGX_QUERY_LAYOUT_INDEXED_STAMP},
      {2, true, false, 0, LIBAGX_QUERY_LAYOUT_GENERAL},
      {3, true, true, 1, LIBAGX_QUERY_LAYOUT_GENERAL},
   };
   uint16_t indices[] = {3, 4, LIBAGX_QUERY_INDEX_UNUSED, 1, 0};

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      unsigned reports = cases[c].reports;
      unsigned shift = cases[c].shift;
      enum libagx_query_layout variant = libagx_query_layout_variant(
         reports, cases[c].separate, cases[c].indexed, shift);
      assert(variant == cases[c].variant);

      for (unsigned available = 0; available <= 1; ++available) {
         uint64_t values[15], expected[15];
         uint32_t slots[10], expected_slots[10];
         memset(values, 0xa5, sizeof(values));
         memset(expected, 0xa5, sizeof(expected));
         memset(slots, 0x5a, sizeof(slots));
         memset(expected_slots, 0x5a, sizeof(expected_slots));

         /* Leave guard queries on both ends and leave a remapped query
          * unallocated. A stamped reset must clear the upper word too. */
         for (unsigned q = 1; q <= 3; ++q) {
            libagx_reset_query_result(cases[c].separate ? slots : NULL, values,
               cases[c].indexed ? indices : NULL, q, reports, available,
               shift, variant);
            if (cases[c].separate) {
               expected_slots[q << shift] = available;
               if (shift)
                  expected_slots[(q << shift) + 1] = 0;
            }
            unsigned index = cases[c].indexed ? indices[q] : q;
            if (index != LIBAGX_QUERY_INDEX_UNUSED) {
               for (unsigned r = 0; r < reports; ++r)
                  expected[index * reports + r] =
                     cases[c].separate || available ? 0 : UINT64_MAX;
            }
         }

         assert(memcmp(values, expected, sizeof(values)) == 0);
         assert(memcmp(slots, expected_slots, sizeof(slots)) == 0);
      }
   }
}

int
main(void)
{
   test_query_reset_layouts();
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   assert(cmd);
   struct hk_cs cs = {.cmd = cmd, .type = HK_CS_CDM};

   hk_flush_query_resets(cmd, &cs);
   assert(flushes == 0 && reservations == 0);

   /* The real getter defers drains during consecutive reset recording. */
   cs.query_reset_pending = true;
   cs.stats.query_reset_dispatches = 3;
   cs.stats.cmds = 3;
   cs.sync.kind = HK_SYNC_ALL;
   cmd->current_cs.cs = &cs;
   cmd->state.query_reset_recording = true;
   assert(hk_cmd_buffer_get_cs(cmd, true) == &cs);
   assert(cs.query_reset_pending && flushes == 0);

   /* The next consumer goes through that same getter and drains once. */
   cmd->state.query_reset_recording = false;
   assert(hk_cmd_buffer_get_cs(cmd, true) == &cs);
   assert(!cs.query_reset_pending);
   assert(flushes == 1 && cs.stats.query_reset_flushes == 1);
   assert(hk_cmd_buffer_get_cs(cmd, true) == &cs);
   assert(flushes == 1);

   /* Closing a stream also drains, even inside reset recording. */
   cmd->state.query_reset_recording = true;
   cs.query_reset_pending = true;
   hk_cmd_buffer_end_compute(cmd);
   assert(!cs.query_reset_pending && cmd->current_cs.cs == NULL);
   assert(flushes == 2 && cs.stats.query_reset_flushes == 2);
   assert(cs.stats.query_reset_dispatches == 3);
   hk_cmd_buffer_end_compute(cmd);
   assert(flushes == 2);
   /* Batched query resets apply to native AGX3 and M5; meta-fill availability
    * publication stays restricted to native AGX3 where hk_g17p_meta_fill_addr()
    * is supported. */
   assert(!hk_query_reset_batch_supported(AGX_CHIP_G13G));
   assert(!hk_query_reset_batch_supported(AGX_CHIP_G18G));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G15G));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G16G));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G17P));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G17G));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G17S));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G17C));
   assert(hk_query_reset_batch_supported(AGX_CHIP_G17D));

   assert(hk_query_reset_publish_meta_fill(AGX_CHIP_G15G, 0));
   assert(hk_query_reset_publish_meta_fill(AGX_CHIP_G17P, 0));
   assert(hk_query_reset_publish_meta_fill(AGX_CHIP_G16G, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G15G, 1));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17P, 1));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G16G, 1));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G13G, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G18G, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17G, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17S, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17C, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17D, 0));
   assert(!hk_query_reset_publish_meta_fill(AGX_CHIP_G17S, 1));

   free(cmd);
   puts(
      "query reset drains: empty, reset recording, consumer and stream end passed");
   return 0;
}
