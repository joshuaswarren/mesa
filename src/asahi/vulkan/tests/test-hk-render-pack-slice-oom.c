/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_render_pack_runs() falls back to the original command buffers
 * without modifying stream links when building a prefix, middle, inter-run
 * suffix, or trailing suffix slice fails to grow slice->sync_pass_records,
 * and where the members' timestamps land: a stamp that overflows the
 * packet's stamp slots is carried only on chips that complete a barrier-only
 * compute command, and a lone stamp always takes the packet's slot.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_vdm_stream_link_core.h"
#include "asahi/lib/agx_vdm_stream_terminate_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "util/ralloc.h"

void *__real_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void *__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void __wrap_util_flush_range_no_fence(const void *start, size_t size);
void __wrap_util_post_flush_fence(void);

static struct hk_queue *active_queue;
static bool fail_slice_record_grow;
static unsigned slice_grow_failures;

void *
__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                     unsigned growbytes)
{
   if (fail_slice_record_grow && active_queue && active_queue->rpack.slices) {
      for (unsigned i = 0; i < active_queue->rpack.slices_cap; ++i) {
         if (buf == &active_queue->rpack.slices[i].sync_pass_records) {
            slice_grow_failures++;
            return NULL;
         }
      }
   }
   return __real_util_dynarray_grow_bytes_slow(buf, growbytes);
}

void
__wrap_util_flush_range_no_fence(const void *start, size_t size)
{
   (void)start;
   (void)size;
}

void
__wrap_util_post_flush_fence(void)
{
}

static void *test_ctx;
static uint64_t next_addr = UINT64_C(0x1001000000);
static struct hk_image_view *fake_views[4];
static uint8_t fake_images[4][64];
static const uint64_t bg_usc = UINT64_C(0x1000040);
static const uint64_t eot_usc = UINT64_C(0x1000080);

static void *
talloc(size_t size)
{
   void *p = rzalloc_size(test_ctx, size);
   assert(p);
   return p;
}

static void
set_att(struct hk_render_pack_att *a, unsigned idx)
{
   a->iview = fake_views[idx];
   a->image = (const struct vk_image *)fake_images[idx];
   a->load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   a->store_op = VK_ATTACHMENT_STORE_OP_STORE;
   a->layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   a->resolve_mode = VK_RESOLVE_MODE_NONE;
   a->samples = 1;
}

static void
init_pass(struct hk_render_pack_pass *p)
{
   memset(p, 0, sizeof(*p));
   for (unsigned i = 0; i < 3; ++i)
      set_att(&p->att[i], i);
   set_att(&p->att[HK_RENDER_PACK_DEPTH], 3);
   p->att[HK_RENDER_PACK_DEPTH].layout =
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   p->area = (VkRect2D){.extent = {3024, 1964}};
   p->layer_count = 1;
   p->color_count = 3;
   p->layout_proof = true;
}

static struct hk_cs *
add_vdm(struct hk_cmd_buffer *cb, enum agx_chip chip, unsigned draws,
        uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH], bool set_term)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->cmd = cb;
   cs->type = HK_CS_VDM;
   cs->stats.cmds = draws;
   cs->stats.calls = draws;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 24;
   cs->tib.tile_size = 32 * 32;
   cs->cr.width = 3024;
   cs->cr.height = 1964;
   cs->cr.layers = 1;
   cs->cr.depth.buffer = UINT64_C(0x3000000);
   cs->cr.bg.main.usc = cs->cr.bg.partial.usc = bg_usc;
   cs->cr.eot.main.usc = cs->cr.eot.partial.usc = eot_usc;
   cs->area_x1 = 3024;
   cs->area_y1 = 1964;
   cs->tile_resources.stage = 1;

   struct agx_vdm_stream_terminate_core t;
   assert(agx_vdm_stream_terminate_core_pack(chip, &t));
   uint8_t *bytes = talloc(64 + HK_CS_SPACE_PADDING);
   memcpy(bytes + 60, t.bytes, t.length);
   cs->start = bytes;
   cs->current = bytes + 60 + t.length;
   cs->end = bytes + 64 + HK_CS_SPACE_PADDING;
   cs->addr = next_addr;
   next_addr += 0x10000;

   cs->sync.kind = HK_SYNC_GFX;
   cs->sync.seq = list_length(&cb->control_streams) + 1;
   list_addtail(&cs->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = cs;
   cb->sync.last_any[HK_SYNC_VDM] = cs;

   if (set_term) {
      cb->render_pack.terminate = bytes + 60;
      cb->render_pack.linked = 0;
      if (saved_term)
         memcpy(saved_term, bytes + 60, AGX_VDM_STREAM_LINK_CORE_LENGTH);
   }
   return cs;
}

static struct hk_cmd_buffer *
new_cb(struct hk_device *dev)
{
   struct hk_cmd_buffer *cb = talloc(sizeof(*cb));
   cb->vk.base.device = &dev->vk;
   cb->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cb->control_streams);
   list_inithead(&cb->vdm_allocations);
   list_inithead(&cb->uploader.main.bos);
   util_dynarray_init(&cb->sync_pass_records, test_ctx);
   return cb;
}

static struct hk_cmd_buffer *
make_single_split(struct hk_device *dev, unsigned draws,
                  uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH])
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   add_vdm(cb, dev->dev.chip, draws, saved_term, true);
   cb->render_pack.head = true;
   cb->render_pack.tail = true;
   cb->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb->render_pack.head_pass);
   init_pass(&cb->render_pack.tail_pass);
   return cb;
}

static void
add_pass_record(struct hk_cmd_buffer *cb, struct hk_cs *cs)
{
   struct hk_sync_pass_record rec = {
      .first = cs,
      .last = cs,
   };
   util_dynarray_append(&cb->sync_pass_records, rec);
}

static void
cleanup_queue_rpack(struct hk_queue *q)
{
   hk_queue_rpack_free_packets(q);
   util_dynarray_fini(&q->rpack.commands);
   util_dynarray_fini(&q->rpack.runs);
   util_dynarray_fini(&q->rpack.targets);
   util_dynarray_fini(&q->rpack.slice_cs);
   memset(&q->rpack, 0, sizeof(q->rpack));
}

static void
init_dev(struct hk_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = chip;
}

static void
test_prefix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = new_cb(dev);
   struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
   add_vdm(cb0, dev->dev.chip, 4, term0, true);
   add_pass_record(cb0, v_pref);
   cb0->render_pack.tail = true;
   cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb0->render_pack.tail_pass);

   struct hk_cmd_buffer *cb1 = make_single_split(dev, 5, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* OOM on fresh prefix slice -> fallback with zero stream links modified. */
   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packing succeeds when slice growth succeeds. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) != 0);
   cleanup_queue_rpack(&q);

   /* Fallback when cb0 was previously linked restores terminate cleanly. */
   struct hk_queue q2 = {0};
   active_queue = &q2;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q2, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   struct agx_vdm_stream_terminate_core term_check;
   assert(agx_vdm_stream_terminate_core_pack(dev->dev.chip, &term_check));
   assert(memcmp(cb0->render_pack.terminate, term_check.bytes,
                 term_check.length) == 0);
   cleanup_queue_rpack(&q2);
   active_queue = NULL;
}

static void
test_middle_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term_mid[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb_mid = new_cb(dev);
   add_vdm(cb_mid, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_mid = add_vdm(cb_mid, dev->dev.chip, 2, NULL, false);
   add_vdm(cb_mid, dev->dev.chip, 5, term_mid, true); /* tail */
   add_pass_record(cb_mid, v_mid);
   cb_mid->render_pack.head = true;
   cb_mid->render_pack.tail = true;
   cb_mid->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb_mid->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb_mid->render_pack.head_pass);
   init_pass(&cb_mid->render_pack.tail_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb_mid->vk, &cb2->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 3,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb_mid->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb_mid->render_pack.terminate, term_mid, sizeof(term_mid)) == 0);

   /* Positive control: packs into [pktA, mid_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb_mid->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_inter_run_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term2[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 5, term2);
   struct hk_cmd_buffer *cb3 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk, &cb2->vk, &cb3->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 4,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb2->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb2->render_pack.terminate, term2, sizeof(term2)) == 0);

   /* Positive control: packs into [pktA, suffix_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb2->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_trailing_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packs into [pkt, suffix_slice]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

/* Where two packable command buffers' fragment-end stamps land when they are
 * submitted together: bit 0 is cb0's stamp (offset 0), bit 1 cb1's
 * (offset 8). */
struct stamp_landing {
   bool packed;
   unsigned packets;
   unsigned carriers;    /* compute commands on queue->ts_carrier_bo */
   unsigned carried;     /* their stamps */
   unsigned on_render;   /* the packet render's stamps */
   bool cb0_linked;
};

static struct stamp_landing
pack_stamped_pair(struct hk_device *dev, bool stamp0, bool stamp1,
                  bool have_carrier)
{
   struct hk_cmd_buffer *cb[2] = {
      make_single_split(dev, 3, NULL),
      make_single_split(dev, 4, NULL),
   };
   const bool stamp[2] = {stamp0, stamp1};
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_cs *v =
         list_last_entry(&cb[i]->control_streams, struct hk_cs, node);
      if (stamp[i])
         v->timestamp.end = (struct agx_timestamp_req){
            .addr = UINT64_C(0x5000000) + 8 * i, .handle = 7,
            .offset_B = 8 * i};
   }

   struct vk_command_buffer *cbs[] = {&cb[0]->vk, &cb[1]->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* A carrier that is already set up, so the queue maps nothing. Without
    * one, a carrier the planner did not count would dereference NULL. */
   static uint8_t carrier_map[4096];
   static struct agx_va carrier_va = {.addr = UINT64_C(0x6000000),
                                      .size_B = sizeof(carrier_map)};
   static struct agx_bo carrier = {
      .size = sizeof(carrier_map),
      .va = &carrier_va,
      ._map = carrier_map,
   };
   struct hk_queue q = {0};
   q.ts_carrier_bo = have_carrier ? &carrier : NULL;
   active_queue = &q;

   const uint64_t features = dev->dev.params.features;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct stamp_landing l = {
      .packed = hk_render_pack_runs(dev, &q, &submit, &eff),
   };
   dev->dev.params.features = features;

   if (l.packed) {
      for (unsigned i = 0; i < eff.command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(eff.command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd != cb[0] && cmd != cb[1])
            l.packets++;
         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr)
               l.carriers++;
            if (!cs->timestamp.end.handle)
               continue;
            const unsigned bit = 1u << (cs->timestamp.end.offset_B / 8);
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr) {
               assert(!(l.carried & bit));
               l.carried |= bit;
            } else if (cs->type == HK_CS_VDM) {
               assert(!(l.on_render & bit));
               l.on_render |= bit;
            }
         }
      }
   }
   l.cb0_linked = cb[0]->render_pack.linked != 0;
   cleanup_queue_rpack(&q);
   active_queue = NULL;
   return l;
}

/* Both command buffers end their render with a fragment-end stamp. The
 * packet has one fragment-end slot, so the second stamp overflows onto
 * queue->ts_carrier_bo, a compute command that holds only a barrier: only a
 * chip with AGX_RECORD_CDM_BARRIER_ONLY_COMMAND completes it, and G15S
 * fail-stops on it (mesa#2233). Elsewhere the run stops at the second command
 * buffer, which keeps its own render and stamp. */
static void
test_overflow_stamp_carrier(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, true, true);
   if (agx_chip_has_record(dev->dev.chip,
                           AGX_RECORD_CDM_BARRIER_ONLY_COMMAND)) {
      assert(l.packed && l.packets == 1 && l.cb0_linked);
      assert(l.on_render == 1u && l.carried == 2u && l.carriers == 1);
   } else {
      assert(!l.cb0_linked && l.carriers == 0 && l.carried == 0);
   }
}

/* Only the first command buffer has a stamp: it takes the packet's slot on
 * every chip, with no carrier. The packet render starts as a copy of the
 * first member's stream (hk_render_pack_init()); had it kept that member's
 * stamp, adding the member would find the slot taken and also emit the stamp
 * as an overflow carrier the planner never counted: the barrier-only command
 * on G15S/G16G, and a NULL queue->ts_carrier_bo where nothing set one up. */
static void
test_first_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, false, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 1u && l.carried == 0 && l.carriers == 0);
}

/* Only the second one has a stamp: it takes the slot, with no carrier. */
static void
test_last_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, false, true, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 2u && l.carried == 0 && l.carriers == 0);
}

int
main(void)
{
   test_ctx = ralloc_context(NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(fake_views); ++i)
      fake_views[i] = talloc(64);

   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct hk_device dev;
      init_dev(&dev, chips[i]);
      test_prefix_slice_oom(&dev);
      test_middle_slice_oom(&dev);
      test_inter_run_suffix_slice_oom(&dev);
      test_trailing_suffix_slice_oom(&dev);
      test_overflow_stamp_carrier(&dev);
      test_first_member_stamp_has_slot(&dev);
      test_last_member_stamp_has_slot(&dev);
   }

   ralloc_free(test_ctx);
   puts("PASS hk_render_pack_slice_oom");
   return 0;
}
