/* SPDX-License-Identifier: MIT
 * Calls real hk_sync and production split-rebase helper; no GPU or DRM calls.
 */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/ralloc.h"
#include "hk_cmd_buffer.h"
#include "hk_image.h"
#include "hk_device.h"
#include "hk_m5_acceleration_structure.h"
#include "hk_drm_prior_core.h"
#include "hk_queue.h"
#include "agx_chip_caps.h"
_Static_assert(sizeof(struct drm_asahi_cmd_render) == 320, "legacy render");
_Static_assert(sizeof(struct drm_asahi_cmd_compute) == 128,
               "legacy Mesa compute");
_Static_assert(sizeof(struct drm_asahi_cmd_render_with_prior) == 336,
               "render wire");
_Static_assert(offsetof(struct drm_asahi_cmd_render_with_prior, prior_vdm) ==
                  320,
               "render prior vdm");
_Static_assert(offsetof(struct drm_asahi_cmd_render_with_prior, prior_cdm) ==
                  328,
               "render prior cdm");
_Static_assert(sizeof(struct drm_asahi_cmd_compute_with_prior) == 200,
               "compute wire");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, scs_layout) ==
                  128,
               "kernel scs_layout gap");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, prior_vdm) ==
                  136,
               "compute prior vdm");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior, prior_cdm) ==
                  144,
               "compute prior cdm");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        cdm_auxiliary_allocation) == 152,
               "compute auxiliary allocation");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        intersection_pool) == 160,
               "compute intersection pool");
_Static_assert(offsetof(struct drm_asahi_cmd_compute_with_prior,
                        intersection_default_control) == 192,
               "compute intersection default control");
static unsigned tests, failures;
static void *test_context;

/* Fixtures need only the recorded synchronization fields, not a Vulkan device.
 * Keep all fixture allocations under one owner, including the overflow case. */
static void *
test_alloc(size_t size)
{
   void *ptr = rzalloc_size(test_context, size);
   if (!ptr) {
      fputs("Failed to allocate synchronization test fixture\n", stderr);
      exit(EXIT_FAILURE);
   }
   return ptr;
}
#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL %s line%d\n", name, __LINE__);                           \
      } else                                                                   \
         printf("PASS %s\n", name);                                            \
   } while (0)
static struct hk_queue *
new_queue(bool exact)
{
   struct hk_queue *q = test_alloc(sizeof(*q));
   q->sync.exact_prior = exact;
   return q;
}

static void
test_submit_stream_count(void)
{
   const uint64_t max_streams = UINT32_MAX / 2 - 2;
   const uint64_t empty[] = {0, 0};
   const uint64_t at_limit[] = {max_streams - 1, 1};
   const uint64_t over_limit[] = {max_streams - 1, 2};
   const uint64_t wrapped_32[] = {UINT32_MAX, 1};
   const uint64_t wrapped_64[] = {1, UINT64_MAX};
   T("empty stream count fits", hk_sync_submit_stream_count_fits(empty));
   T("stream count leaves room for both injected commands",
     hk_sync_submit_stream_count_fits(at_limit));
   T("combined stream count over the limit is rejected",
     !hk_sync_submit_stream_count_fits(over_limit));
   T("stream count cannot wrap to an empty submission",
     !hk_sync_submit_stream_count_fits(wrapped_32));
   T("count limit comparison does not overflow",
     !hk_sync_submit_stream_count_fits(wrapped_64));
}

/* On an exact-prior queue, a tile hazard against a possibly still running
 * earlier submission names everything before the submission by its starting
 * ordinal, in both halves of a render, and no relative barrier: a relative
 * zero would name everything before a later ioctl of a split submission. */
static bool
waits_on_history(const struct hk_cs *cs, unsigned sq, uint64_t start)
{
   return start != 0 &&
          cs->sync.resolved.barrier[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior[sq] == start &&
          cs->sync.resolved.barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior_ta[sq] == start;
}

/* No wait on subqueue sq in either half. */
static bool
waits_on_nothing(const struct hk_cs *cs, unsigned sq)
{
   return cs->sync.resolved.barrier[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior[sq] == 0 &&
          cs->sync.resolved.barrier_ta[sq] == DRM_ASAHI_BARRIER_NONE &&
          cs->sync.resolved.prior_ta[sq] == 0;
}
static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_cmd_buffer *c = test_alloc(sizeof(*c));
   /* Stream creation reads device-wide options (the frame anatomy flag):
    * give each fixture a zeroed device. */
   c->vk.base.device = test_alloc(sizeof(struct hk_device));
   list_inithead(&c->control_streams);
   util_dynarray_init(&c->sync_pass_records, NULL);
   return c;
}
static struct hk_cs *
add(struct hk_cmd_buffer *c, bool compute)
{
   struct hk_cs *s = test_alloc(sizeof(*s));
   s->type = compute ? HK_CS_CDM : HK_CS_VDM;
   list_addtail(&s->node, &c->control_streams);
   hk_sync_stream_created(c, s, &s, compute);
   return s;
}
static bool
submit(struct hk_queue *q, struct hk_cmd_buffer *c)
{
   struct hk_cmd_buffer *cs[] = {c};
   return hk_sync_resolve_submit(q, cs, 1, false, false, 0, NULL);
}

static struct hk_cmd_buffer *
timestamp_cmd(enum agx_chip chip, bool exact)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_device *dev = test_alloc(sizeof(*dev));
   dev->dev.chip = chip;
   dev->dev.params.features = exact ? DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS : 0;
   cmd->vk.base.device = &dev->vk;
   return cmd;
}

static void
end_timestamp(struct hk_cmd_buffer *cmd, uint32_t query)
{
   const struct agx_timestamp_req req = {
      .handle = 1, .addr = 0x10000 + 8 * query, .offset_B = 8 * query};
   hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, req);
}

/* Chips whose start stamps latch before a command's waits (hk_sync.c,
 * start_stamps_ordered()): G17P and M5. */
static const enum agx_chip end_stamp_chips[] = {
   AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C, AGX_CHIP_G17D};

/* G17P and M5: ResetQueryPool leaves a reusable compute stream. A TOP_OF_PIPE
 * stamp after it ends that stream's command: start stamps latch before the
 * command's waits, so the stamp must not become the start of the dispatch that
 * reuses the stream, and ending the reset's command keeps it after the reset.
 * The dispatch gets a command of its own and the bottom stamp ends it.
 */
static void
test_timestamp_reused_compute(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], exact);
         cmd->sync.kind_override = HK_SYNC_ALL;
         struct hk_cs *reset = add(cmd, true);
         cmd->sync.kind_override = 0;
         cmd->current_cs.cs = reset;
         reset->g17p_timestamp_query = true;
         reset->stats.cmds = 1;
         hk_sync_after_stream(cmd, reset, HK_SYNC_ALL);

         const struct agx_timestamp_req start = {
            .handle = 1, .addr = 0x10000, .offset_B = 0};
         hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, start);
         T("top timestamp is no pending start", !cmd->sync.pending_start_ts.handle);
         T("top timestamp ends the reset's command",
           reset->timestamp.end.handle == start.handle &&
           reset->timestamp.end.offset_B == start.offset_B &&
           !reset->timestamp.start.handle);
         T("top timestamp closes the reset stream", !cmd->current_cs.cs);

         /* The next dispatch opens a stream of its own (the CPU fixture cannot
          * allocate one through hk_cmd_buffer_get_cs()). */
         struct hk_cs *dispatch = add(cmd, true);
         cmd->current_cs.cs = dispatch;
         T("dispatch takes no start stamp", !dispatch->timestamp.start.handle);
         dispatch->stats.cmds++;
         end_timestamp(cmd, 1);
         T("bottom timestamp ends the dispatch's command",
           dispatch->timestamp.end.handle == 1 &&
           dispatch->timestamp.end.offset_B == 8);
         T("bottom timestamp closes the timed stream", !cmd->current_cs.cs);
         T("timed reset and dispatch resolve", submit(new_queue(exact), cmd));
      }
   }
}

/* G17P and M5: a TOP_OF_PIPE stamp inside a render pass instance ends the
 * render (fragment end), never its vertex start: start stamps latch before the
 * render's waits, so a query reset before the pass could overwrite one. */
static void
test_timestamp_top_in_pass(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *render = test_alloc(sizeof(*render));
      render->type = HK_CS_VDM;
      list_addtail(&render->node, &cmd->control_streams);
      hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
      cmd->current_cs.gfx = render;
      render->stats.cmds++;
      const struct agx_timestamp_req top = {.handle = 1, .addr = 0x10000, .offset_B = 0};
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("in-pass top stamp ends the render",
        render->timestamp.end.handle == 1 && render->timestamp.end.offset_B == 0);
      T("in-pass top stamp takes no vertex start", !render->timestamp.start.handle);
   }
}

/* G17P and M5: a leading TOP_OF_PIPE timestamp with no earlier work or barrier
 * in the command buffer rides on the first stream as an unordered start stamp
 * (saving a separate carrier command when submission has no prior barrier,
 * input wait, or GPU query reset), while a TOP_OF_PIPE after a barrier stays
 * on the end-stamp path. */
static void
test_timestamp_leading_top(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(end_stamp_chips); ++c) {
      /* Compute: leading TOP_OF_PIPE + dispatch + ALL_COMMANDS -> one stream. */
      struct hk_cmd_buffer *cmd = timestamp_cmd(end_stamp_chips[c], true);
      const struct agx_timestamp_req top = {
         .handle = 1, .addr = 0x10000, .offset_B = 0};
      hk_sync_write_timestamp(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("leading top stamp defers to pending start",
        cmd->sync.pending_start_ts.handle == 1 &&
        cmd->sync.pending_start_ts_unordered &&
        list_is_empty(&cmd->control_streams));

      struct hk_cs *dispatch = add(cmd, true);
      cmd->current_cs.cs = dispatch;
      dispatch->stats.cmds++;
      T("first compute stream takes unordered start stamp",
        dispatch->timestamp.start.handle == 1 &&
        dispatch->timestamp.start.offset_B == 0 &&
        dispatch->unordered_start_ts &&
        cmd->sync.has_unordered_start_ts &&
        !cmd->sync.pending_start_ts.handle &&
        !cmd->sync.pending_start_ts_unordered);

      end_timestamp(cmd, 1);
      T("leading top plus bottom stays one stream",
        list_length(&cmd->control_streams) == 1 &&
        dispatch->timestamp.end.handle == 1 &&
        dispatch->timestamp.end.offset_B == 8);

      /* Clean queue has no tail; barrier-only submit raises tail once and
       * later unbarriered submits do not raise it again; fallback carrier
       * shifts ordinal to 2. */
      struct hk_queue *q = new_queue(true);
      uint64_t zero_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ] = {0};
      T("fresh queue has zero tail",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) == 0);
      T("leading top resolves on clean queue", submit(q, cmd));
      T("unbarriered submit leaves tail unchanged",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) == 0);

      struct hk_cmd_buffer *bar = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_barrier(bar, HK_SYNC_ALL, HK_SYNC_ALL);
      T("barrier-only submit resolves", submit(q, bar));
      T("barrier-only submit raises queue tail",
        memcmp(q->sync.tail, zero_tail, sizeof(zero_tail)) != 0);

      uint64_t saved_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
      memcpy(saved_tail, q->sync.tail, sizeof(saved_tail));
      struct hk_cmd_buffer *one[] = {cmd};
      T("fallback carrier resolves with shifted ordinal",
        hk_sync_resolve_submit(q, one, 1, true, false, 0, NULL) &&
        dispatch->sync.resolved.index == 2 &&
        dispatch->sync.resolved.barrier[HK_SYNC_CDM] == 1);
      T("unbarriered submit after tail does not raise tail further",
        memcmp(q->sync.tail, saved_tail, sizeof(saved_tail)) == 0);

      /* Render: leading TOP_OF_PIPE before BeginRendering rides on VDM start. */
      struct hk_cmd_buffer *rcmd = timestamp_cmd(end_stamp_chips[c], true);
      hk_sync_write_timestamp(rcmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      hk_sync_begin_rendering(rcmd, false);
      struct hk_cs *render = add(rcmd, false);
      T("first render takes unordered start stamp",
        render->timestamp.start.handle == 1 &&
        render->unordered_start_ts &&
        rcmd->sync.has_unordered_start_ts);

      /* A TOP_OF_PIPE recorded after a barrier in the same command buffer
       * must NOT defer to unordered_start_ts -- even when no stream has been
       * recorded yet (exercises the sync_state_has_req() branch directly). */
      struct hk_cmd_buffer *bcmd = timestamp_cmd(end_stamp_chips[c], true);
      T("fresh cmdbuf can defer leading top stamp",
        hk_sync_can_defer_unordered_start_ts(bcmd));
      hk_sync_barrier(bcmd, HK_SYNC_ALL, HK_SYNC_ALL);
      T("barrier records pending req before top stamp",
        bcmd->sync.req[0][HK_SYNC_VDM].prior != 0);
      T("barrier with no stream prevents unordered top deferral",
        !hk_sync_can_defer_unordered_start_ts(bcmd));
      struct hk_cs *prev = add(bcmd, true);
      prev->stats.cmds++;
      hk_sync_write_timestamp(bcmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, top);
      T("top stamp after barrier stays ordered end stamp",
        !bcmd->sync.pending_start_ts.handle &&
        !bcmd->sync.has_unordered_start_ts &&
        prev->timestamp.end.handle == 1);
   }
}

/* Exercise actual timestamp placement, barriers and the submission resolver.
 * Existing query-command scopes are not removed by the timestamp scope's
 * redundant same-engine execution edge. No command payload or GPU is needed.
 */
static void
test_timestamp_execution_scopes(void)
{
   T("start_stamps_ordered distinguishes G16G/AGX2 from G17P/M5",
     agx_chip_start_stamps_ordered(AGX_CHIP_G13G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G14G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G15G) &&
     agx_chip_start_stamps_ordered(AGX_CHIP_G16G) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17P) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17G) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17S) &&
     !agx_chip_start_stamps_ordered(AGX_CHIP_G17C));

   const enum agx_chip ts_chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned c = 0; c < ARRAY_SIZE(ts_chips); ++c) {
      const enum agx_chip chip = ts_chips[c];
      for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_queue *queue = new_queue(exact);
      struct hk_cmd_buffer *first = timestamp_cmd(chip, exact);
      add(first, true);
      end_timestamp(first, 0);
      T("first timed compute resolves", submit(queue, first));
      struct hk_cmd_buffer *second = timestamp_cmd(chip, exact);
      struct hk_cs *timed = add(second, true);
      end_timestamp(second, 1);
      T("next timed compute resolves", submit(queue, second));
      T("timestamp execution scope follows the exact-prior capability",
        exact ? timed->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   timed->sync.resolved.prior[HK_SYNC_CDM] == 0
              : timed->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      /* Query copy/reset commands use an ALL earlier-work scope. Record
       * that genuine scope through the production barrier entry point before
       * the consumer, then add a timestamp to it and resolve both submissions.
       */
      struct hk_cmd_buffer *query = timestamp_cmd(chip, exact);
      hk_sync_barrier(query, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *copy = add(query, true);
      copy->g17p_timestamp_query = true;
      end_timestamp(query, 2);
      T("query consumer plus timestamp resolves", submit(queue, query));
      T("query memory consumer retains the completed producer prefix",
        exact ? copy->sync.resolved.prior[HK_SYNC_CDM] == 2
              : copy->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      struct hk_cmd_buffer *barrier = timestamp_cmd(chip, exact);
      hk_sync_barrier(barrier, HK_SYNC_ALL, HK_SYNC_ALL);
      T("standalone query ordering resolves", submit(queue, barrier));
      struct hk_cmd_buffer *after = timestamp_cmd(chip, exact);
      struct hk_cs *inherited = add(after, true);
      end_timestamp(after, 3);
      T("later timestamp with carried requirements resolves", submit(queue, after));
      T("timestamp preserves a carried query-memory requirement",
        exact ? inherited->sync.resolved.prior[HK_SYNC_CDM] == 3
              : inherited->sync.resolved.barrier[HK_SYNC_CDM] == 0);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, false);
      T("earlier render resolves", submit(queue, first));
      second = timestamp_cmd(chip, exact);
      timed = add(second, true);
      end_timestamp(second, 4);
      T("timestamp after render resolves", submit(queue, second));
      T("timestamp cross-engine scope is preserved",
        exact ? timed->sync.resolved.prior[HK_SYNC_VDM] == 1
              : timed->sync.resolved.barrier[HK_SYNC_VDM] == 0);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, true);
      end_timestamp(first, 5);
      T("reset producer timestamp resolves", submit(queue, first));
      struct hk_cmd_buffer *reset_cmd = timestamp_cmd(chip, exact);
      hk_sync_barrier(reset_cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *reset = add(reset_cmd, true);
      reset->g17p_timestamp_query = true;
      hk_sync_after_stream(reset_cmd, reset, HK_SYNC_ALL);
      struct hk_cs *later = add(reset_cmd, true);
      end_timestamp(reset_cmd, 6);
      T("reset then later stamped stream resolves", submit(queue, reset_cmd));
      T("reset keeps the earlier timestamp publication requirement",
        exact ? reset->sync.resolved.prior[HK_SYNC_CDM] == 1
              : reset->sync.resolved.barrier[HK_SYNC_CDM] == 0);
      T("later stamp keeps reset stream ordering",
        later->sync.resolved.barrier[HK_SYNC_CDM] == 1);

      queue = new_queue(exact);
      first = timestamp_cmd(chip, exact);
      add(first, true);
      T("render timestamp compute source resolves", submit(queue, first));
      second = timestamp_cmd(chip, exact);
      struct hk_cs *render = add(second, false);
      end_timestamp(second, 7);
      T("render end timestamp resolves", submit(queue, second));
      T("render timestamp keeps the original compute scope",
        exact ? render->sync.resolved.prior[HK_SYNC_CDM] == 1
              : render->sync.resolved.barrier[HK_SYNC_CDM] == 0);
   }

   }

   /* Unqualified targets (AGX2 and future G18G) retain the original same-CDM
    * timestamp prefix even if exact-prior barriers are advertised. */
   for (unsigned chip = 0; chip < 2; ++chip) {
      const enum agx_chip target = chip ? AGX_CHIP_G18G : AGX_CHIP_G13G;
      struct hk_queue *queue = new_queue(true);
      struct hk_cmd_buffer *first = timestamp_cmd(target, true);
      add(first, true);
      T("other target source resolves", submit(queue, first));
      struct hk_cmd_buffer *second = timestamp_cmd(target, true);
      struct hk_cs *timed = add(second, true);
      end_timestamp(second, 0);
      T("other target timestamp resolves", submit(queue, second));
      T("unqualified target retains the original timestamp prefix",
        timed->sync.resolved.prior[HK_SYNC_CDM] == 1);
   }
}
/* A timestamp-only command (HK_SYNC_STAMP) waits like work of every class
 * but is in no application first scope: a barrier, a later command buffer
 * and a later submission order renders and dispatches after the work around
 * it, never after it. Query commands still follow it. */
static void
test_stamp_kind_isolation(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, exact);
      struct hk_cs *work = add(cmd, true);
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      cmd->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *carrier = add(cmd, true);
      cmd->sync.kind_override = 0;
      T("timestamp stream takes the requirements of every class",
        carrier->sync.dep[HK_SYNC_CDM].cut == work &&
        (hk_sync_full_kinds(carrier->sync.kind) & HK_SYNC_ALL) == HK_SYNC_ALL);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *render = add(cmd, false);
      struct hk_cs *after = add(cmd, true);
      T("ALL_COMMANDS barrier orders later work after work, not the stamp",
        render->sync.dep[HK_SYNC_CDM].cut == work &&
        after->sync.dep[HK_SYNC_CDM].cut == work);
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, HK_SYNC_ALL, NULL, dep);
      T("application scope skips the stamp",
        dep[HK_SYNC_CDM].cut == after);
      hk_sync_src_dep(cmd, hk_sync_stamp_scope(HK_SYNC_GFX), NULL, dep);
      T("a timestamp's scope names the stamp",
        dep[HK_SYNC_CDM].cut == carrier);
      T("an empty timestamp scope names nothing",
        hk_sync_stamp_scope(0) == 0);

      /* Across submissions: the stamp alone on the compute subqueue. */
      struct hk_queue *q = new_queue(exact);
      struct hk_cmd_buffer *first = timestamp_cmd(AGX_CHIP_G17S, exact);
      add(first, false);
      first->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *stamp = add(first, true);
      first->sync.kind_override = 0;
      T("stamp submission resolves", submit(q, first));
      struct hk_cmd_buffer *app = timestamp_cmd(AGX_CHIP_G17S, exact);
      hk_sync_barrier(app, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *dispatch = add(app, true);
      T("later dispatch resolves", submit(q, app));
      T("later dispatch does not wait for the stamp",
        dispatch->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.prior[HK_SYNC_CDM] == 0);
      /* And a query command right after it, on a queue of its own. */
      struct hk_queue *qq = new_queue(exact);
      struct hk_cmd_buffer *stamped = timestamp_cmd(AGX_CHIP_G17S, exact);
      add(stamped, false);
      stamped->sync.kind_override = HK_SYNC_STAMP;
      struct hk_cs *only = add(stamped, true);
      stamped->sync.kind_override = 0;
      T("second stamp submission resolves", submit(qq, stamped));
      struct hk_cmd_buffer *query = timestamp_cmd(AGX_CHIP_G17S, exact);
      hk_sync_barrier(query, HK_SYNC_QUERY_SCOPE, HK_SYNC_ALL);
      struct hk_cs *copy = add(query, true);
      T("later query command resolves", submit(qq, query));
      T("later query command waits for the stamp",
        exact ? copy->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   copy->sync.resolved.prior[HK_SYNC_CDM] == only->sync.resolved.index
              : copy->sync.resolved.barrier[HK_SYNC_CDM] == 0);
      T("the stamp submission's compute command is the stamp",
        stamp->sync.resolved.index == 1 && only->sync.resolved.index == 1);
   }
}

/* Fixtures never queue immediate writes. Emitting one is a bug. */
void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* hk_cmd_buffer_get_cs_general() serves every stream slot; fixtures never
 * open a graphics or pre-graphics stream through it. */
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

bool
hk_cs_init_graphics(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

/* Fixtures never copy timestamps. Emitting a copy is a bug. */
void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   (void)cmd;
   (void)cs;
   (void)copies;
   (void)count;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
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

/* Reset-stream fixtures model the ordering, without emitting reset payloads. */
void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (cs->query_reset_pending)
      abort();
}

/* Timestamp recording references payload/allocation entry points for other
 * branches. These tests attach end stamps to already-created closed streams;
 * reaching a payload emission branch would invalidate that fixture contract.
 */
void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   (void)cmd; (void)target; (void)address; (void)size; (void)value;
   abort();
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                         uint32_t size, uint32_t alignment,
                         enum hk_cmd_bo_type type)
{
   (void)cmd; (void)uploader; (void)size; (void)alignment; (void)type;
   abort();
}

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd; (void)size; (void)alignment;
   abort();
}

void
hk_drm_attachment_set_init(struct hk_drm_attachment_set *set)
{
   (void)set;
   abort();
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

void
hk_dispatch_precomp(struct hk_cmd_buffer *cmd, struct agx_grid grid,
                     enum agx_barrier barrier, enum libagx_program idx,
                     void *data, size_t data_size)
{
   (void)cmd; (void)grid; (void)barrier; (void)idx; (void)data; (void)data_size;
   abort();
}

/* Record a real full-frame pass with a sparse-mask preservation footprint.
 * Layer ranges describe BG/EOT's physical access, not just enabled views. */
static struct hk_cs *
render_pass(struct hk_cmd_buffer *cmd, const void *image, uint32_t layers,
            bool preserve_layers)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, layers, 32, 32,
                         (VkRect2D){{0, 0}, {32, 32}}, preserve_layers, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}


static void
test_precise_tile_evictions(void)
{
   const void *image = (void *)0x9876;
   struct hk_cmd_buffer *full = new_cmd(), *partial = new_cmd();
   struct hk_cs *write = render_pass(full, image, 1, false);
   struct hk_cs *preserve = render_pass(partial, image, 1, true);
   struct hk_cmd_buffer *one[] = {full};
   struct hk_queue *q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   bool no_query = true, no_barrier = true, resolved = true;
   for (unsigned i = 1; i <= HK_SYNC_RECENT_FOOTPRINTS + 2; ++i) {
      q->drm.timeline_value = i;
      no_query &= !hk_sync_submit_needs_completed(q, one, 1);
      resolved &= submit(q, full);
      no_barrier &= waits_on_nothing(write, HK_SYNC_VDM);
   }
   T("complete writes skip retirement query through ring wrap", no_query);
   T("complete writes keep overlap through ring wrap", resolved && no_barrier);
   T("complete history retained for later partial pass",
     q->sync.recent_count == HK_SYNC_RECENT_FOOTPRINTS && q->sync.evicted > 0 &&
     q->sync.last_preserve == 0 && q->sync.evicted_preserve == 0);
   struct hk_cmd_buffer *p[] = {partial};
   T("later preserving pass queries complete history",
     hk_sync_submit_needs_completed(q, p, 1));
   const uint64_t point = ++q->drm.timeline_value;
   uint64_t start = q->sync.submitted[HK_SYNC_VDM];
   T("later preserving pass resolves", submit(q, partial));
   T("later preserving pass waits on evicted complete writes",
     waits_on_history(preserve, HK_SYNC_VDM, start) &&
     q->sync.last_preserve == point);
   T("complete pass queries preserving history",
     hk_sync_submit_needs_completed(q, one, 1));
   ++q->drm.timeline_value;
   start = q->sync.submitted[HK_SYNC_VDM];
   T("complete pass resolves against preserving history", submit(q, full));
   T("complete pass waits on live preserving pass",
     waits_on_history(write, HK_SYNC_VDM, start));

   /* Evict the preserving entry, then retire only through that entry. Later
    * complete writes still run. They must remain independent of a full write,
    * while a new partial write must wait for those same complete writes. */
   for (unsigned i = 0; i < HK_SYNC_RECENT_FOOTPRINTS; ++i) {
      ++q->drm.timeline_value;
      resolved &= submit(q, full);
   }
   T("preserving eviction tracked separately from complete writes",
     resolved && q->sync.evicted_preserve == point && q->sync.evicted > point);
   ++q->drm.timeline_value;
   T("retired preserving pass allows complete write",
     hk_sync_resolve_submit(q, one, 1, false, false, point, NULL) &&
     waits_on_nothing(write, HK_SYNC_VDM));
   ++q->drm.timeline_value;
   start = q->sync.submitted[HK_SYNC_VDM];
   T("partial pass still waits on live evicted complete writes",
     hk_sync_resolve_submit(q, p, 1, false, false, point, NULL) &&
     waits_on_history(preserve, HK_SYNC_VDM, start));

   q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   q->drm.timeline_value = 1;
   struct hk_cmd_buffer *pair[] = {partial, full};
   T("partial then full in one submit retains dependency",
     hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL) &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == preserve->sync.resolved.index);
   q = new_queue(true);
   q->sync.precise_tile_evictions = true;
   q->drm.timeline_value = 1;
   struct hk_cmd_buffer *reverse[] = {full, partial};
   T("full then partial in one submit retains dependency",
     hk_sync_resolve_submit(q, reverse, 2, false, false, 0, NULL) &&
     preserve->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   q = new_queue(true);
   q->drm.timeline_value = 1;
   T("other-device complete history resolves", submit(q, full));
   T("other devices retain retirement query policy",
     hk_sync_submit_needs_completed(q, one, 1));
}


/* Transfer one range [lo, hi) into a new compute stream, as the G17P
 * transfer entry points and hk_cmd_buffer_get_cs_general() do. */
static struct hk_cs *
xfer_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi, bool bda)
{
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = lo, .hi = hi, .valid = lo < hi, .device_address = bda};
   struct hk_cs *cs = add(cmd, true);
   hk_sync_note_xfer_write(cmd, cs);
   cmd->sync.xfer_depth = 0;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){0};
   return cs;
}

/* G17P transfer writes: only work that may access the written range is
 * ordered after the transfer, everything else keeps its overlap. */
static void
test_xfer_write_order(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   /* CTS null_as: the AS-build destination is never executed. */
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   T("non-graphics destination keeps the note", cmd->sync.xfer_write_count == 1);
   T("an access inside the written range matches",
     hk_sync_xfer_match(cmd, 0x18000, 0x18001, NULL) == xfer);
   T("an unrelated resource does not match",
     hk_sync_xfer_match(cmd, 0x20000, 0x30000, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x0, 0x10000, NULL) == NULL);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx = add(cmd, false);
   T("a pass that does not access it keeps the overlap",
     gfx->sync.dep[HK_SYNC_CDM].cut == NULL &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut == NULL);
   cmd->current_cs.gfx = gfx;
   struct hk_cs *pre = test_alloc(sizeof(*pre));
   pre->type = HK_CS_CDM;
   list_addtail(&pre->node, &gfx->node);
   hk_sync_stream_created(cmd, pre, &cmd->current_cs.pre_gfx, true);
   cmd->current_cs.pre_gfx = pre;
   T("pre-graphics work starts unordered", pre->sync.dep[HK_SYNC_CDM].cut == NULL);
   /* A draw binds the cleared image. */
   hk_sync_order_xfer(cmd, xfer);
   /* The render already waits on its pre-graphics stream, a later prefix. */
   T("the open render waits in both halves",
     gfx->sync.dep[HK_SYNC_CDM].cut &&
        gfx->sync.dep[HK_SYNC_CDM].cut->sync.seq >= xfer->sync.seq &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut->sync.seq >= xfer->sync.seq);
   T("its pre-graphics work waits", pre->sync.dep[HK_SYNC_CDM].cut == xfer);
   T("the ordered note is dropped", !hk_sync_xfer_pending(&cmd->sync));
   cmd->current_cs.pre_gfx = NULL;
   cmd->current_cs.gfx = NULL;
   hk_sync_end_rendering(cmd, false);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx2 = add(cmd, false);
   T("later graphics stays ordered", gfx2->sync.dep[HK_SYNC_CDM].cut == xfer);
   hk_sync_end_rendering(cmd, false);
   struct hk_queue *queue = new_queue(true);
   T("ordered transfer resolves", submit(queue, cmd));
   T("pre-graphics waits for the exact transfer ordinal",
     pre->sync.resolved.barrier[HK_SYNC_CDM] == xfer->sync.resolved.index);

   /* Ordered at the next pass begin (an attachment). */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   hk_sync_begin_rendering(cmd, false);
   T("attachment match", hk_sync_xfer_match(cmd, 0x10000, 0x10001, NULL) == xfer);
   hk_sync_order_xfer(cmd, xfer);
   gfx = add(cmd, false);
   T("the render created after waits in both halves",
     gfx->sync.dep[HK_SYNC_CDM].cut == xfer &&
        gfx->sync.dep_ta[HK_SYNC_CDM].cut == xfer);
   T("robustness does not import earlier command buffers",
     cmd->sync.req[0][HK_SYNC_CDM].prior == 0);
   hk_sync_end_rendering(cmd, false);

   /* Dependencies the application records into graphics stages. */
   const uint8_t gfx_dsts[] = {HK_SYNC_GFX, HK_SYNC_GFX_FRAG,
                               HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG, HK_SYNC_ALL};
   for (unsigned i = 0; i < ARRAY_SIZE(gfx_dsts); ++i) {
      cmd = new_cmd();
      xfer_write(cmd, 0x10000, 0x20000, false);
      hk_sync_barrier(cmd, HK_SYNC_XFER, gfx_dsts[i]);
      T("a transfer-to-graphics dependency drops the note",
        !hk_sync_xfer_pending(&cmd->sync));
   }
   cmd = new_cmd();
   xfer_write(cmd, 0x10000, 0x20000, false);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("a compute-to-graphics dependency does not cover a transfer",
     hk_sync_xfer_pending(&cmd->sync));
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
   T("ALL_COMMANDS covers it", !hk_sync_xfer_pending(&cmd->sync));
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   T("a write after the dependency is noted again",
     hk_sync_xfer_match(cmd, 0x10000, 0x20000, NULL) == xfer);

   /* The same stream launching again for one transfer is one note. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x20000, .hi = 0x28000, .valid = true};
   hk_sync_note_xfer_write(cmd, xfer);
   cmd->sync.xfer_depth = 0;
   T("an adjacent launch widens the note",
     cmd->sync.xfer_write_count == 1 && cmd->sync.xfer_writes[0].hi == 0x28000);

   /* What a draw cannot see matches every access. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, true);
   T("a device-address buffer matches any access",
     hk_sync_xfer_match(cmd, 0x90000, 0x90001, NULL) == xfer);
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0, 0, false);
   T("an unknown destination matches any access",
     hk_sync_xfer_match(cmd, 0x90000, 0x90001, NULL) == xfer);
   cmd = new_cmd();
   struct hk_cs *last = NULL;
   for (unsigned i = 0; i <= HK_SYNC_XFER_WRITES; ++i)
      last = xfer_write(cmd, 0x10000 * (i + 1), 0x10000 * (i + 1) + 0x100, false);
   T("a write past the bound matches any access",
     cmd->sync.xfer_write_count == HK_SYNC_XFER_WRITES &&
        hk_sync_xfer_match(cmd, 0x900000, 0x900001, NULL) == last);
   T("and every noted stream is matched by match_all",
     hk_sync_xfer_match_all(cmd, NULL) == last);
   /* Ordering a middle stream drops only the notes it covers. */
   struct hk_cs *mid = cmd->sync.xfer_writes[3].cs;
   hk_sync_order_xfer(cmd, mid);
   T("a prefix covers the notes at or before it",
     cmd->sync.xfer_write_count == HK_SYNC_XFER_WRITES - 4 &&
        cmd->sync.xfer_any == last);

   /* Application compute is never noted. */
   cmd = new_cmd();
   add(cmd, true);
   T("application compute is not a transfer write",
     !hk_sync_xfer_pending(&cmd->sync));

   /* Stream bookkeeping. */
   cmd = new_cmd();
   xfer = xfer_write(cmd, 0x10000, 0x20000, false);
   struct hk_cs *later = xfer_write(cmd, 0x30000, 0x40000, false);
   hk_sync_merge(cmd, xfer, later);
   T("a merged stream's note follows it",
     hk_sync_xfer_match(cmd, 0x30000, 0x30001, NULL) == xfer);
   hk_sync_forget_stream(cmd, xfer);
   T("a removed first stream's notes are dropped",
     !hk_sync_xfer_pending(&cmd->sync));
   xfer_write(cmd, 0x10000, 0x20000, true);
   hk_sync_reset(cmd);
   T("command buffer reset drops the notes", !hk_sync_xfer_pending(&cmd->sync));
}

static void
test_xfer_bounds_and_fast_reject(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();

   /* Empty state: bounds [0, 0) and latest == NULL; normal, empty, and wrapped
    * ranges all fast-reject and match slow scan identically. */
   T("xfer bounds empty init",
     cmd->sync.xfer_min_lo == 0 && cmd->sync.xfer_max_hi == 0 &&
        cmd->sync.xfer_latest_cs == NULL);
   T("xfer empty rejects all shapes",
     hk_sync_xfer_match(cmd, 0, UINT64_MAX, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x1000, 0x1000, NULL) == NULL &&
        hk_sync_xfer_match(cmd, 0x2000, 0x1000, NULL) == NULL &&
        hk_sync_xfer_match_all(cmd, NULL) == NULL);

   /* Record three disjoint writes; verify tight [xfer_min_lo, xfer_max_hi) and
    * xfer_latest_cs. */
   struct hk_cs *w1 = xfer_write(cmd, 0x20000, 0x30000, false);
   struct hk_cs *w2 = xfer_write(cmd, 0x80000, 0x90000, false);
   struct hk_cs *w3 = xfer_write(cmd, 0x10000, 0x18000, false);
   T("xfer bounds enclose all three writes",
     cmd->sync.xfer_min_lo == 0x10000 && cmd->sync.xfer_max_hi == 0x90000 &&
        cmd->sync.xfer_latest_cs == w3);

   /* Fast-reject outside bounding box, including touching half-open boundaries,
    * empty ranges, and wrapped [hi < lo) ranges; compare inline vs slow scan. */
   struct {
      uint64_t lo, hi;
      struct hk_cs *expect;
   } cases[] = {
      /* Below / touching min_lo */
      {0x0, 0x10000, NULL},
      {0x0, 0xffff, NULL},
      /* Above / touching max_hi */
      {0x90000, 0xa0000, NULL},
      {UINT64_MAX - 16, UINT64_MAX, NULL},
      /* Gap inside bounding box between writes */
      {0x18000, 0x20000, NULL},
      {0x30000, 0x80000, NULL},
      /* Exact boundary overlaps */
      {0xffff, 0x10001, w3},
      {0x17fff, 0x18000, w3},
      {0x20000, 0x20001, w1},
      {0x2ffff, 0x30001, w1},
      {0x80000, 0x80001, w2},
      {0x8ffff, 0x90001, w2},
      /* Multi-write span selects highest seq */
      {0x10000, 0x90000, w3},
      {0x25000, 0x85000, w2},
      /* Empty ranges inside and outside writes */
      {0x10000, 0x10000, NULL},
      {0x14000, 0x14000, NULL},
      {0x50000, 0x50000, NULL},
      {0x90000, 0x90000, NULL},
      /* Wrapped ranges (lo > hi): conservatively match latest transfer stream */
      {0x90000, 0x10000, w3},
      {0x25000, 0x15000, w3},
      {0x12000, 0x10000, w3},
      {0x12000, 0x11000, w3},
      {UINT64_MAX, 0, w3},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct hk_cs *fast = hk_sync_xfer_match(cmd, cases[i].lo, cases[i].hi, NULL);
      struct hk_cs *slow =
         hk_sync_xfer_match_slow(cmd, cases[i].lo, cases[i].hi, NULL);
      T("xfer match parity with slow scan",
        fast == slow && fast == cases[i].expect);
   }

   /* Existing `best` earlier or later than a match is preserved on fast-reject. */
   T("xfer fast-reject preserves caller best",
     hk_sync_xfer_match(cmd, 0x0, 0x10000, w2) == w2);
   T("xfer match_all returns latest",
     hk_sync_xfer_match_all(cmd, NULL) == w3 &&
        hk_sync_xfer_match_all(cmd, w1) == w3);

   /* Widening an existing note updates bounding box. */
   cmd->sync.xfer_depth = 1;
   cmd->sync.xfer_dst = (struct hk_sync_xfer_dst){
      .lo = 0x90000, .hi = 0xa0000, .valid = true};
   hk_sync_note_xfer_write(cmd, w2);
   cmd->sync.xfer_depth = 0;
   T("xfer widen updates xfer_max_hi",
     cmd->sync.xfer_min_lo == 0x10000 && cmd->sync.xfer_max_hi == 0xa0000 &&
        hk_sync_xfer_match(cmd, 0x98000, 0x98001, NULL) == w2);

   /* Partial forget shrinks bounding box to remaining writes. */
   hk_sync_order_xfer(cmd, w2);
   T("xfer partial forget shrinks bounds to w3 only",
     cmd->sync.xfer_write_count == 1 && cmd->sync.xfer_min_lo == 0x10000 &&
        cmd->sync.xfer_max_hi == 0x18000 && cmd->sync.xfer_latest_cs == w3 &&
        hk_sync_xfer_match(cmd, 0x20000, 0xa0000, NULL) == NULL);

   /* xfer_any alongside xfer_writes: fast-reject outside bounds STILL returns
    * xfer_any and xfer_latest_cs tracks max(xfer_writes, xfer_any). */
   struct hk_cs *any = xfer_write(cmd, 0x500000, 0x501000, true);
   T("xfer_any updates latest and survives fast-reject",
     cmd->sync.xfer_any == any && cmd->sync.xfer_latest_cs == any &&
        hk_sync_xfer_match(cmd, 0x0, 0x1000, NULL) == any &&
        hk_sync_xfer_match(cmd, 0x14000, 0x14001, NULL) == any &&
        hk_sync_xfer_match_all(cmd, NULL) == any);

   /* Ordering latest clears bounds and xfer_latest_cs back to empty. */
   hk_sync_order_xfer(cmd, any);
   T("xfer full forget resets bounds to empty",
     cmd->sync.xfer_write_count == 0 && cmd->sync.xfer_any == NULL &&
        cmd->sync.xfer_min_lo == 0 && cmd->sync.xfer_max_hi == 0 &&
        cmd->sync.xfer_latest_cs == NULL);

   /* Merging / forgetting streams updates xfer_latest_cs and bounds:
    * 1) forgetting a non-first stream moves its notes onto its predecessor;
    * 2) forgetting the first stream drops all notes and resets bounds. */
   struct hk_cs *m1 = xfer_write(cmd, 0x40000, 0x50000, false);
   struct hk_cs *m2 = xfer_write(cmd, 0x60000, 0x70000, false);
   T("xfer before merge", cmd->sync.xfer_latest_cs == m2 &&
                             cmd->sync.xfer_min_lo == 0x40000 &&
                             cmd->sync.xfer_max_hi == 0x70000);
   hk_sync_merge(cmd, m1, m2);
   T("xfer after merge updates latest to m1",
     cmd->sync.xfer_latest_cs == m1 && cmd->sync.xfer_min_lo == 0x40000 &&
        cmd->sync.xfer_max_hi == 0x70000);
   hk_sync_forget_stream(cmd, m1);
   T("xfer after forget moves latest to predecessor",
     cmd->sync.xfer_write_count == 2 && cmd->sync.xfer_latest_cs == any &&
        cmd->sync.xfer_min_lo == 0x40000 && cmd->sync.xfer_max_hi == 0x70000);

   struct hk_cmd_buffer *fresh = new_cmd();
   struct hk_cs *f1 = xfer_write(fresh, 0x40000, 0x50000, false);
   struct hk_cs *f2 = xfer_write(fresh, 0x60000, 0x70000, false);
   hk_sync_merge(fresh, f1, f2);
   hk_sync_forget_stream(fresh, f1);
   T("xfer after forgetting first stream resets bounds",
     fresh->sync.xfer_write_count == 0 && fresh->sync.xfer_min_lo == 0 &&
        fresh->sync.xfer_max_hi == 0 && fresh->sync.xfer_latest_cs == NULL);
}

static void
test_multiview_layer_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *first = render_pass(cmd, image, 1, false);
   struct hk_cs *sparse = render_pass(cmd, image, 2, true);
   T("sparse layer store waits on full XY layer0 clear",
     sparse->sync.dep[HK_SYNC_VDM].cut == first);
   T("sparse layer store vertex half waits on the clear too",
     sparse->sync.dep_ta[HK_SYNC_VDM].cut == first);
   struct hk_queue *queue = new_queue(true);
   T("multiview same command buffer submit", submit(queue, cmd));
   T("layer preservation resolves to exact earlier render",
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == first->sync.resolved.index &&
     sparse->sync.resolved.barrier_ta[HK_SYNC_VDM] == first->sync.resolved.index);

   cmd = new_cmd();
   first = render_pass(cmd, image, 2, false);
   struct hk_cs *whole = render_pass(cmd, image, 2, false);
   T("complete layer writes do not add a tile dependency",
     !whole->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *different = render_pass(cmd, (void *)0x5678, 2, true);
   T("different attachment does not add a layer dependency",
     !different->sync.dep[HK_SYNC_VDM].cut);

   queue = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   first = render_pass(a, image, 1, false);
   sparse = render_pass(b, image, 2, true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("multiview across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("across command buffers keeps layer store ordered",
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == first->sync.resolved.index &&
     sparse->sync.resolved.barrier_ta[HK_SYNC_VDM] == first->sync.resolved.index);

   queue = new_queue(true);
   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   sparse = render_pass(b, image, 2, true);
   queue->drm.timeline_value = 1;
   T("multiview first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("multiview later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("across queue submissions waits on prior layer store",
     waits_on_history(sparse, HK_SYNC_VDM, start));
}

/* The empty-render optimizer executes the API clear on the compute engine. */
static struct hk_cs *
compute_clear_pass(struct hk_cmd_buffer *cmd, const void *image,
                   uint32_t base_layer, bool end)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, base_layer, base_layer + 1, 32, 32,
                         (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   struct hk_cs *clear = test_alloc(sizeof(*clear));
   clear->type = HK_CS_CDM;
   clear->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, clear, &cmd->current_cs.cs, true);
   list_addtail(&clear->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_pass_fill(cmd, image, 0, base_layer, base_layer + 1);
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   if (end)
      hk_sync_end_rendering(cmd, false);
   return clear;
}

/* The same over two attachments where every fill dispatch seals its stream
 * (G18G): one compute stream per fill, x first. With fill_y false, y is
 * bound but not cleared and gets no fill. A carrier is a timestamp stream
 * the first fill's creation can flush ahead of it. */
static void
compute_clear_pass2(struct hk_cmd_buffer *cmd, const void *x, const void *y,
                    bool fill_y, struct hk_cs **carrier, struct hk_cs *fills[2])
{
   const void *images[] = {x, y};
   hk_sync_begin_rendering(cmd, false);
   for (unsigned i = 0; i < 2; ++i)
      hk_sync_pass_footprint(cmd, images[i], 0, 0, 1, 32, 32,
                             (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   if (carrier) {
      *carrier = test_alloc(sizeof(**carrier));
      (*carrier)->type = HK_CS_CDM;
      (*carrier)->stats.cmds = 1;
      cmd->sync.kind_override = HK_SYNC_STAMP;
      hk_sync_stream_created(cmd, *carrier, &cmd->current_cs.cs, true);
      list_addtail(&(*carrier)->node, &cmd->control_streams);
   }
   for (unsigned i = 0; i < 2; ++i) {
      fills[i] = NULL;
      if (i && !fill_y)
         continue;
      hk_sync_pass_fill(cmd, images[i], 0, 0, 1);
      fills[i] = test_alloc(sizeof(*fills[i]));
      fills[i]->type = HK_CS_CDM;
      fills[i]->stats.cmds = 1;
      cmd->sync.kind_override = HK_SYNC_GFX;
      hk_sync_stream_created(cmd, fills[i], &cmd->current_cs.cs, true);
      list_addtail(&fills[i]->node, &cmd->control_streams);
   }
   cmd->sync.kind_override = 0;
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);
}

/* A clear-only instance that binds two views of one image at one level: it
 * clears the layers [fill0, fill1) and binds the layers [bound0, bound1)
 * through another view without clearing them. One fill. */
static struct hk_cs *
compute_clear_pass_views(struct hk_cmd_buffer *cmd, const void *image,
                         uint32_t fill0, uint32_t fill1, uint32_t bound0,
                         uint32_t bound1, bool bound_load)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, fill0, fill1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprint(cmd, image, 0, bound0, bound1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, bound_load);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   hk_sync_pass_fill(cmd, image, 0, fill0, fill1);
   struct hk_cs *fill = test_alloc(sizeof(*fill));
   fill->type = HK_CS_CDM;
   fill->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, fill, &cmd->current_cs.cs, true);
   list_addtail(&fill->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_replace_render(cmd, render, &render->node);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);
   return fill;
}

/* A pass that writes the layers [layer0, layer1) of an image whole. */
static struct hk_cs *
render_layers(struct hk_cmd_buffer *cmd, const void *image, uint32_t layer0,
              uint32_t layer1)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, layer0, layer1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

/* An empty suspended instance whose render was replaced by a compute clear:
 * the resuming instance continues the same render pass and loads what the
 * clear wrote, whatever its footprint. */
static void
test_resume_after_compute_clear(void)
{
   const void *image = (void *)0x4321;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, false);
   hk_sync_end_rendering(cmd, true);
   hk_sync_begin_rendering(cmd, true);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *resumed = add(cmd, false);
   T("resumed instance waits on the suspended instance's compute clear",
     resumed->sync.dep[HK_SYNC_CDM].cut == clear);
   struct hk_cs *next = add(cmd, false);
   T("later streams of the resumed instance chain on it",
     next->sync.dep[HK_SYNC_VDM].cut == resumed);
   hk_sync_end_rendering(cmd, false);
   T("resume after compute clear submit", submit(new_queue(true), cmd));
   T("resumed instance resolves to the clear's compute prefix",
     resumed->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index);

   /* A new instance is not a continuation: a whole-tile pass keeps
    * overlapping the earlier one. */
   cmd = new_cmd();
   compute_clear_pass(cmd, image, 0, true);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *fresh = add(cmd, false);
   T("a new instance does not wait as a continuation",
     fresh->sync.dep[HK_SYNC_CDM].cut == NULL);
   hk_sync_end_rendering(cmd, false);

   /* Resumed in a later command buffer: earlier graphics work on both
    * subqueues may have produced the attachments. */
   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, true);
   resumed = add(cmd, false);
   T("cross-buffer resume waits on earlier graphics on both subqueues",
     (resumed->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX) &&
        (resumed->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_GFX));
   hk_sync_end_rendering(cmd, false);
}

static void
test_loaded_color_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *load = render_pass(cmd, image, 1, true);
   T("full-area color load waits on its compute clear",
     load->sync.dep[HK_SYNC_CDM].cut == clear &&
     !load->sync.dep[HK_SYNC_VDM].cut);
   struct hk_queue *queue = new_queue(true);
   T("loaded color submit", submit(queue, cmd));
   T("loaded color names the exact compute producer",
     load->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *other = render_pass(cmd, (void *)0x5678, 1, true);
   T("unrelated loaded image remains independent",
     !other->sync.dep[HK_SYNC_CDM].cut &&
     !other->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *overwrite = render_pass(cmd, image, 1, false);
   T("complete clear or discard still lands after its compute clear",
     overwrite->sync.dep[HK_SYNC_CDM].cut == clear &&
     !overwrite->sync.dep[HK_SYNC_VDM].cut);

   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   load = render_pass(b, image, 1, true);
   queue = new_queue(true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("loaded color across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("loaded color across command buffers retains compute clear",
     load->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   load = render_pass(b, (void *)0x5678, 1, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("unrelated color across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("unrelated color across command buffers stays independent",
     load->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     load->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 1, true);
   load = render_pass(cmd, image, 1, true);
   T("loaded layer zero does not wait on disjoint layer one",
     !load->sync.dep[HK_SYNC_CDM].cut);
   load = render_pass(cmd, image, 2, true);
   T("loaded layer range waits on overlapping compute clear",
     load->sync.dep[HK_SYNC_CDM].cut == clear);

   a = new_cmd(); b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   load = render_pass(b, image, 1, true);
   queue = new_queue(true);
   queue->drm.timeline_value = 1;
   T("loaded color producer submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("loaded color consumer submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("loaded color waits on prior compute history",
     waits_on_history(load, HK_SYNC_CDM, start) &&
     waits_on_nothing(load, HK_SYNC_VDM));
}

static void
test_compute_clear_layer_preservation(void)
{
   const void *image = (void *)0x1234;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *sparse = render_pass(cmd, image, 2, true);
   T("sparse layer store waits on compute replacement clear",
     sparse->sync.dep[HK_SYNC_CDM].cut == clear);
   T("compute replacement does not fabricate render dependency",
     sparse->sync.dep[HK_SYNC_VDM].cut == NULL);
   struct hk_queue *queue = new_queue(true);
   T("compute clear same command buffer submit", submit(queue, cmd));
   T("compute clear resolves to correct engine prefix",
     sparse->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   queue = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   sparse = render_pass(b, image, 2, true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("compute clear across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("across command buffers names compute not render engine",
     sparse->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     sparse->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   queue = new_queue(true);
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   sparse = render_pass(b, image, 2, true);
   queue->drm.timeline_value = 1;
   T("compute clear first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   const uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("compute clear later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("prior compute clear hazard names only compute history",
     waits_on_history(sparse, HK_SYNC_CDM, start) &&
     waits_on_nothing(sparse, HK_SYNC_VDM));
   T("completed prior clear submission", hk_sync_resolve_submit(
      queue, single, 1, false, false, 1, NULL));
   T("completed prior clear has no remaining hazard",
     waits_on_nothing(sparse, HK_SYNC_CDM));

   /* Separate API layers are written on separate engines; preserving both
    * needs both producers, not just whichever has the larger sequence. */
   cmd = new_cmd();
   struct hk_cs *graphics = render_pass(cmd, image, 1, false);
   clear = compute_clear_pass(cmd, image, 1, true);
   sparse = render_pass(cmd, image, 3, true);
   T("sparse third layer waits on both physical producers",
     sparse->sync.dep[HK_SYNC_VDM].cut == graphics &&
     sparse->sync.dep[HK_SYNC_CDM].cut == clear);

   cmd = new_cmd();
   clear = compute_clear_pass(cmd, image, 0, false);
   struct hk_cs *continued = test_alloc(sizeof(*continued));
   continued->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, continued, &cmd->current_cs.gfx, false);
   list_addtail(&continued->node, &cmd->control_streams);
   T("render continuation waits on replaced clear",
     continued->sync.dep[HK_SYNC_CDM].cut == clear);
   hk_sync_end_rendering(cmd, false);
}

/* A clear done as a compute fill and a render that writes the same tiles
 * whole. Neither reads what the other wrote, but both write the same memory
 * and no ring holds both: the later one waits for the earlier one, whichever
 * it is, or the earlier write lands last. */
static void
test_compute_clear_complete_writes(void)
{
   const void *image = (void *)0x2468;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *write = render_pass(cmd, image, 1, false);
   T("complete write waits on an earlier compute clear of its tiles",
     write->sync.dep[HK_SYNC_CDM].cut == clear &&
     write->sync.dep_ta[HK_SYNC_CDM].cut == clear &&
     !write->sync.dep[HK_SYNC_VDM].cut);
   struct hk_queue *queue = new_queue(true);
   T("complete write after compute clear submit", submit(queue, cmd));
   T("complete write names the compute clear in both halves",
     write->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        clear->sync.resolved.index &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   cmd = new_cmd();
   compute_clear_pass(cmd, image, 1, true);
   write = render_pass(cmd, image, 1, false);
   T("complete write of another layer does not wait on the compute clear",
     !write->sync.dep[HK_SYNC_CDM].cut);
   write = render_pass(cmd, (void *)0x1357, 2, false);
   T("complete write of another image does not wait on the compute clear",
     !write->sync.dep[HK_SYNC_CDM].cut);

   cmd = new_cmd();
   write = render_pass(cmd, image, 1, false);
   struct hk_cs *second = render_pass(cmd, image, 1, false);
   T("two complete render writes stay unordered by the driver",
     !second->sync.dep[HK_SYNC_VDM].cut);
   clear = compute_clear_pass(cmd, image, 0, true);
   T("compute clear waits on the earlier complete writes of its tiles",
     clear->sync.dep[HK_SYNC_VDM].cut == second);
   queue = new_queue(true);
   T("compute clear after complete write submit", submit(queue, cmd));
   T("compute clear names the earlier render",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == second->sync.resolved.index);

   cmd = new_cmd();
   render_pass(cmd, image, 1, false);
   clear = compute_clear_pass(cmd, image, 1, true);
   T("compute clear of another layer does not wait on the render",
     !clear->sync.dep[HK_SYNC_VDM].cut);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   clear = compute_clear_pass(a, image, 0, true);
   write = render_pass(b, image, 1, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("compute clear then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the compute clear",
     write->sync.resolved.barrier[HK_SYNC_CDM] == clear->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        clear->sync.resolved.index &&
     write->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   a = new_cmd(); b = new_cmd();
   write = render_pass(a, image, 1, false);
   clear = compute_clear_pass(b, image, 0, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("complete write then compute clear across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("compute clear in a later command buffer names the render",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 1, true);
   write = render_pass(b, image, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("disjoint layers across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("disjoint layers across command buffers stay independent",
     write->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

   /* Against an earlier submission that may still run, both ways, with the
    * precise eviction rule the driver uses. */
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   write = render_pass(b, image, 1, false);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("compute clear first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("complete write later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("complete write waits on the running compute clear",
     waits_on_history(write, HK_SYNC_CDM, start) &&
     waits_on_nothing(write, HK_SYNC_VDM));

   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   clear = compute_clear_pass(b, image, 0, true);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   single[0] = b;
   start = queue->sync.submitted[HK_SYNC_VDM];
   T("compute clear later queue submission",
     hk_sync_resolve_submit(queue, single, 1, false, false, 0, NULL));
   T("compute clear waits on the running complete write",
     clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     clear->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
}

/* A clear-only instance done as several compute streams: the first fill
 * holds the waits on the earlier writers of every filled attachment, the
 * others follow it, and a later writer that waits on the last one waits on
 * them all. */
static void
test_compute_clear_fill_streams(void)
{
   const void *x = (void *)0x3690, *y = (void *)0x3691;
   struct hk_cs *fills[2], *carrier;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *write = render_pass(cmd, x, 1, false);
   compute_clear_pass2(cmd, x, y, true, &carrier, fills);
   T("first of two fills waits on the earlier complete write",
     fills[0]->sync.dep[HK_SYNC_VDM].cut == write);
   T("second fill follows the first",
     fills[1]->sync.dep[HK_SYNC_CDM].cut == fills[0]);
   T("a timestamp carrier ahead of the fills is not one of them",
     !carrier->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *later = render_pass(cmd, x, 1, false);
   T("complete write after two fills waits on the last, and so on both",
     later->sync.dep[HK_SYNC_CDM].cut == fills[1] &&
     later->sync.dep_ta[HK_SYNC_CDM].cut == fills[1]);
   struct hk_queue *queue = new_queue(true);
   T("two fills submit", submit(queue, cmd));
   T("first of two fills names the earlier render",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] ==
        write->sync.resolved.index);
   T("second fill names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   cmd = new_cmd();
   write = render_pass(cmd, y, 1, false);
   compute_clear_pass2(cmd, x, y, true, NULL, fills);
   T("an earlier write of the second attachment holds back the first fill",
     fills[0]->sync.dep[HK_SYNC_VDM].cut == write &&
     fills[1]->sync.dep[HK_SYNC_CDM].cut == fills[0]);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   write = render_pass(a, x, 1, false);
   compute_clear_pass2(b, x, y, true, NULL, fills);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("complete write then two fills across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("first of two fills in a later command buffer names the render",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] ==
        write->sync.resolved.index);
   T("second fill in a later command buffer names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   compute_clear_pass2(a, x, y, true, NULL, fills);
   write = render_pass(b, x, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("two fills then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the last fill",
     write->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[1]->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        fills[1]->sync.resolved.index);

   /* Against an earlier submission that may still run. */
   a = new_cmd(); b = new_cmd();
   render_pass(a, x, 1, false);
   compute_clear_pass2(b, x, y, true, NULL, fills);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write before two fills queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("two fills later queue submission", submit(queue, b));
   T("first of two fills waits on the running complete write",
     fills[0]->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     fills[0]->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
   T("second fill still names the first",
     fills[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
        fills[0]->sync.resolved.index);

   /* Only what a fill writes is ordered like this: an attachment the
    * instance binds without clearing keeps the rule for renders. */
   cmd = new_cmd();
   compute_clear_pass2(cmd, x, y, false, NULL, fills);
   write = render_pass(cmd, y, 1, false);
   T("complete write of an attachment the fill does not write does not wait",
     !write->sync.dep[HK_SYNC_CDM].cut);
   write = render_pass(cmd, x, 1, false);
   T("complete write of the filled attachment waits",
     write->sync.dep[HK_SYNC_CDM].cut == fills[0]);

   /* Two fills of the same tiles, in a command buffer, across command
    * buffers and across submissions. */
   const void *image = (void *)0x3692;
   cmd = new_cmd();
   struct hk_cs *one = compute_clear_pass(cmd, image, 0, true);
   struct hk_cs *two = compute_clear_pass(cmd, image, 0, true);
   T("a fill waits on an earlier fill of its tiles",
     two->sync.dep[HK_SYNC_CDM].cut == one);
   a = new_cmd(); b = new_cmd();
   one = compute_clear_pass(a, image, 0, true);
   two = compute_clear_pass(b, image, 0, true);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("fill then fill across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("a fill in a later command buffer names the earlier fill",
     two->sync.resolved.barrier[HK_SYNC_CDM] == one->sync.resolved.index);
   a = new_cmd(); b = new_cmd();
   compute_clear_pass(a, image, 0, true);
   two = compute_clear_pass(b, image, 0, true);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("fill first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   start = queue->sync.submitted[HK_SYNC_CDM];
   T("fill later queue submission", submit(queue, b));
   T("a fill waits on the running earlier fill",
     two->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     two->sync.resolved.prior[HK_SYNC_CDM] == start && start != 0);

   /* Where a pass that loads whole tiles waits in its fragment half alone
    * (hk_sync_queue::load_hazard_frag), a fill still waits whole on the
    * earlier render: it has no fragment half. */
   for (unsigned exact = 0; exact < 2; ++exact) {
      cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = true;
      write = render_pass(cmd, image, 1, false);
      one = compute_clear_pass(cmd, image, 0, true);
      T("fill waits whole on the earlier render (fragment-only loads)",
        one->sync.dep[HK_SYNC_VDM].cut == write);
      later = render_pass(cmd, image, 1, false);
      T("complete write waits whole on the fill (fragment-only loads)",
        later->sync.dep[HK_SYNC_CDM].cut == one &&
        later->sync.dep_ta[HK_SYNC_CDM].cut == one);

      a = new_cmd(); b = new_cmd();
      hk_cmd_buffer_device(a)->load_hazard_frag = true;
      hk_cmd_buffer_device(b)->load_hazard_frag = true;
      write = render_pass(a, image, 1, false);
      one = compute_clear_pass(b, image, 0, true);
      pair[0] = a; pair[1] = b;
      queue = new_queue(exact);
      queue->sync.precise_tile_evictions = true;
      queue->sync.load_hazard_frag = true;
      T("render then fill across command buffers submit (fragment-only loads)",
        hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
      T("fill in a later command buffer names the render (fragment-only loads)",
        one->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

      a = new_cmd(); b = new_cmd();
      hk_cmd_buffer_device(a)->load_hazard_frag = true;
      hk_cmd_buffer_device(b)->load_hazard_frag = true;
      render_pass(a, image, 1, false);
      one = compute_clear_pass(b, image, 0, true);
      queue = new_queue(exact);
      queue->sync.precise_tile_evictions = true;
      queue->sync.load_hazard_frag = true;
      queue->drm.timeline_value = 1;
      T("render first queue submission (fragment-only loads)",
        submit(queue, a));
      queue->drm.timeline_value = 2;
      start = queue->sync.submitted[HK_SYNC_VDM];
      T("fill later queue submission (fragment-only loads)", submit(queue, b));
      if (exact) {
         T("fill waits on the running render (fragment-only loads)",
           one->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
      } else {
         T("fill waits on earlier ioctls (fragment-only loads)",
           one->sync.resolved.barrier[HK_SYNC_VDM] == 0);
      }
   }
}

/* Two views of one array image bound in a clear-only instance, one cleared
 * and one not: only the layers the fill writes are ordered like a fill. The
 * other layers keep the rule for renders, so a complete write of them and
 * the fill do not wait for each other. */
static void
test_compute_clear_fill_layers(void)
{
   const void *image = (void *)0x3694;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *other = render_layers(cmd, image, 1, 2);
   struct hk_cs *fill =
      compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 does not wait on a complete write of bound layer 1",
     !fill->sync.dep[HK_SYNC_VDM].cut);
   struct hk_cs *write = render_layers(cmd, image, 1, 2);
   T("complete write of bound layer 1 does not wait on the fill of layer 0",
     !write->sync.dep[HK_SYNC_CDM].cut && !write->sync.dep_ta[HK_SYNC_CDM].cut);
   write = render_layers(cmd, image, 0, 1);
   T("complete write of the filled layer waits on the fill",
     write->sync.dep[HK_SYNC_CDM].cut == fill &&
     write->sync.dep_ta[HK_SYNC_CDM].cut == fill);
   (void)other;

   cmd = new_cmd();
   other = render_layers(cmd, image, 0, 1);
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 waits on an earlier complete write of layer 0",
     fill->sync.dep[HK_SYNC_VDM].cut == other);

   /* A pass that writes both layers shares the filled one. */
   cmd = new_cmd();
   other = render_layers(cmd, image, 0, 2);
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, false);
   T("fill of layer 0 waits on an earlier complete write of both layers",
     fill->sync.dep[HK_SYNC_VDM].cut == other);
   write = render_layers(cmd, image, 0, 2);
   T("complete write of both layers waits on the fill of layer 0",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* The cleared view covers the other one: a layered clear of both layers
    * with layer 1 also bound alone, and a fill of the upper layers with the
    * bound view reaching into them. Every footprint names a filled layer. */
   cmd = new_cmd();
   other = render_layers(cmd, image, 1, 2);
   fill = compute_clear_pass_views(cmd, image, 0, 2, 1, 2, false);
   T("layered fill waits on an earlier complete write of its second layer",
     fill->sync.dep[HK_SYNC_VDM].cut == other);
   write = render_layers(cmd, image, 1, 2);
   T("complete write of the second layer waits on the layered fill",
     write->sync.dep[HK_SYNC_CDM].cut == fill);
   cmd = new_cmd();
   fill = compute_clear_pass_views(cmd, image, 1, 3, 0, 2, false);
   write = render_layers(cmd, image, 0, 1);
   T("complete write under a bound view that reaches a filled layer waits",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* A bound layer the instance loads is preserved by it as by any render:
    * a later complete write of it waits for the instance. */
   cmd = new_cmd();
   fill = compute_clear_pass_views(cmd, image, 0, 1, 1, 2, true);
   write = render_layers(cmd, image, 1, 2);
   T("complete write of a loaded bound layer waits on the instance",
     write->sync.dep[HK_SYNC_CDM].cut == fill);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   fill = compute_clear_pass_views(a, image, 0, 1, 1, 2, false);
   write = render_layers(b, image, 1, 2);
   struct hk_cs *write0 = render_layers(b, image, 0, 1);
   struct hk_cmd_buffer *pair[] = {a, b};
   struct hk_queue *queue = new_queue(true);
   T("fill of layer 0 then writes across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write of bound layer 1 in a later command buffer stays free",
     write->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
   T("complete write of layer 0 in a later command buffer names the fill",
     write0->sync.resolved.barrier[HK_SYNC_CDM] == fill->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   render_layers(a, image, 1, 2);
   fill = compute_clear_pass_views(b, image, 0, 1, 1, 2, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("write of layer 1 then fill of layer 0 across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("fill of layer 0 in a later command buffer does not name the render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   /* Against an earlier submission that may still run, both ways. */
   a = new_cmd(); b = new_cmd();
   compute_clear_pass_views(a, image, 0, 1, 1, 2, false);
   write = render_layers(b, image, 1, 2);
   write0 = render_layers(b, image, 0, 1);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("fill of layer 0 first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   uint64_t start = queue->sync.submitted[HK_SYNC_CDM];
   T("writes later queue submission", submit(queue, b));
   T("complete write of bound layer 1 does not wait on the running fill",
     waits_on_nothing(write, HK_SYNC_CDM));
   T("complete write of layer 0 waits on the running fill",
     waits_on_history(write0, HK_SYNC_CDM, start));

   a = new_cmd(); b = new_cmd();
   render_layers(a, image, 1, 2);
   fill = compute_clear_pass_views(b, image, 0, 1, 1, 2, false);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("write of layer 1 first queue submission", submit(queue, a));
   queue->drm.timeline_value = 2;
   T("fill of layer 0 later queue submission", submit(queue, b));
   T("fill of layer 0 does not wait on the running write of layer 1",
     waits_on_nothing(fill, HK_SYNC_VDM));
}

/* A whole-image clear-only instance whose clear is deferred: its render is
 * dropped when the instance ends, and when nothing takes the clear it is
 * recorded as a compute fill later, outside any instance, followed by the
 * barrier that orders later work after it. */
static struct hk_cs *
deferred_clear_fill(struct hk_cmd_buffer *cmd, const void *image)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 32, 32,
                          (VkRect2D){{0, 0}, {32, 32}}, false, false);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *render = test_alloc(sizeof(*render));
   render->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, render, &cmd->current_cs.gfx, false);
   list_addtail(&render->node, &cmd->control_streams);
   hk_sync_forget_stream(cmd, render);
   list_del(&render->node);
   hk_sync_end_rendering(cmd, false);

   const struct list_head *after = cmd->control_streams.prev;
   struct hk_cs *fill = test_alloc(sizeof(*fill));
   fill->type = HK_CS_CDM;
   fill->stats.cmds = 1;
   cmd->sync.kind_override = HK_SYNC_GFX;
   hk_sync_stream_created(cmd, fill, &cmd->current_cs.cs, true);
   list_addtail(&fill->node, &cmd->control_streams);
   cmd->sync.kind_override = 0;
   hk_sync_flushed_fill(cmd, after, image, 32, 32);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_ALL);
   return fill;
}

/* Such a fill is a compute write of tiles earlier instances wrote: it waits
 * for them like a fill recorded inside its instance, complete writes
 * included. */
static void
test_deferred_clear_fill(void)
{
   const void *image = (void *)0x5791;
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *write = render_pass(cmd, image, 1, false);
   struct hk_cs *fill = deferred_clear_fill(cmd, image);
   T("deferred fill waits on the earlier complete write of its image",
     fill->sync.dep[HK_SYNC_VDM].cut == write);
   struct hk_cs *later = render_pass(cmd, image, 1, false);
   T("complete write after a deferred fill waits on it",
     later->sync.dep[HK_SYNC_CDM].cut == fill &&
     later->sync.dep_ta[HK_SYNC_CDM].cut == fill);
   struct hk_queue *queue = new_queue(true);
   T("deferred fill submit", submit(queue, cmd));
   T("deferred fill names the earlier render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   cmd = new_cmd();
   render_pass(cmd, (void *)0x5792, 1, false);
   fill = deferred_clear_fill(cmd, image);
   T("deferred fill does not wait on a write of another image",
     !fill->sync.dep[HK_SYNC_VDM].cut);

   cmd = new_cmd();
   fill = deferred_clear_fill(cmd, image);
   T("deferred fill in an empty command buffer waits on nothing in it",
     !fill->sync.dep[HK_SYNC_VDM].cut && !fill->sync.dep[HK_SYNC_CDM].cut);

   /* Across the command buffers of one submission, both ways. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   write = render_pass(a, image, 1, false);
   fill = deferred_clear_fill(b, image);
   struct hk_cmd_buffer *pair[] = {a, b};
   queue = new_queue(true);
   T("complete write then deferred fill across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("deferred fill in a later command buffer names the render",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == write->sync.resolved.index);

   a = new_cmd(); b = new_cmd();
   fill = deferred_clear_fill(a, image);
   write = render_pass(b, image, 1, false);
   pair[0] = a; pair[1] = b;
   queue = new_queue(true);
   T("deferred fill then complete write across command buffers submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("complete write in a later command buffer names the deferred fill",
     write->sync.resolved.barrier[HK_SYNC_CDM] == fill->sync.resolved.index &&
     write->sync.resolved.barrier_ta[HK_SYNC_CDM] ==
        fill->sync.resolved.index);

   /* Against an earlier submission that may still run. */
   a = new_cmd(); b = new_cmd();
   render_pass(a, image, 1, false);
   fill = deferred_clear_fill(b, image);
   queue = new_queue(true);
   queue->sync.precise_tile_evictions = true;
   queue->drm.timeline_value = 1;
   T("complete write before a deferred fill queue submission",
     submit(queue, a));
   queue->drm.timeline_value = 2;
   const uint64_t start = queue->sync.submitted[HK_SYNC_VDM];
   T("deferred fill later queue submission", submit(queue, b));
   T("deferred fill waits on the running complete write",
     fill->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     fill->sync.resolved.prior[HK_SYNC_VDM] == start && start != 0);
}

/* XFB counter copies can precede creation of their consuming render stream.
 * A self-dependency between captures must order both physical engines, and
 * must end with the pass rather than turn into a queue-wide requirement. */
static struct hk_cs *
add_slot(struct hk_cmd_buffer *cmd, struct hk_cs **slot, bool compute)
{
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = compute ? HK_CS_CDM : HK_CS_VDM;
   /* Match the real allocator when software work is introduced after the
    * consuming render has already been opened. */
   if (slot == &cmd->current_cs.pre_gfx && cmd->current_cs.gfx)
      list_addtail(&cs->node, &cmd->current_cs.gfx->node);
   else
      list_addtail(&cs->node, &cmd->control_streams);
   *slot = cs;
   hk_sync_stream_created(cmd, cs, slot, compute);
   return cs;
}

/* A render in a later ioctl of a split submission, with a live tile hazard
 * against an earlier submission and a fragment-only dependency on a render
 * in an earlier ioctl of its own submission. After rebasing its staged
 * packet, its tiling prefix covers the history without naming more than its
 * whole-render prefix (the kernel rejects a tiling prefix past the whole
 * one). */
static void
test_history_tile_hazard_split(void)
{
   const void *image = (void *)0x5151, *other = (void *)0x5252,
              *third = (void *)0x5353;
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   render_pass(a, image, 1, false);
   q->drm.timeline_value = 1;
   T("split history first submission", submit(q, a));

   struct hk_cs *x = render_pass(b, other, 1, false);
   hk_sync_barrier(b, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   struct hk_cs *z = render_pass(b, third, 1, false);
   struct hk_cs *y = render_pass(b, image, 1, true);
   const uint64_t initial[2] = {q->sync.submitted[HK_SYNC_VDM],
                                q->sync.submitted[HK_SYNC_CDM]};
   q->drm.timeline_value = 2;
   struct hk_cmd_buffer *single[] = {b};
   T("split history later submission",
     hk_sync_resolve_submit(q, single, 1, false, false, 0, NULL));
   T("split history whole render waits on X and history",
     y->sync.resolved.barrier[HK_SYNC_VDM] == x->sync.resolved.index &&
     y->sync.resolved.prior[HK_SYNC_VDM] == initial[HK_SYNC_VDM]);
   T("split history tiling waits on history alone",
     y->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     y->sync.resolved.prior_ta[HK_SYNC_VDM] == initial[HK_SYNC_VDM]);

   /* Y goes in a later ioctl than X and Z. */
   struct drm_asahi_cmd_render_staged staged = {0};
   staged.render.legacy.legacy.flags = DRM_ASAHI_RENDER_STAGE_PREFIXES;
   staged.render.legacy.prior_vdm = y->sync.resolved.prior[HK_SYNC_VDM];
   staged.render.legacy.prior_cdm = y->sync.resolved.prior[HK_SYNC_CDM];
   staged.stage_prefixes.ta_vdm_barrier = y->sync.resolved.barrier_ta[HK_SYNC_VDM];
   staged.stage_prefixes.ta_prior_vdm = y->sync.resolved.prior_ta[HK_SYNC_VDM];
   staged.stage_prefixes.ta_cdm_barrier = y->sync.resolved.barrier_ta[HK_SYNC_CDM];
   staged.stage_prefixes.ta_prior_cdm = y->sync.resolved.prior_ta[HK_SYNC_CDM];
   struct drm_asahi_cmd_header h = {
      .cmd_type = DRM_ASAHI_CMD_RENDER,
      .size = sizeof(staged),
      .vdm_barrier = y->sync.resolved.barrier[HK_SYNC_VDM],
      .cdm_barrier = y->sync.resolved.barrier[HK_SYNC_CDM],
   };
   const uint32_t vdm_before = z->sync.resolved.index;
   T("split history rebases",
     hk_drm_rebase_prior(&h, &staged, vdm_before, 0, initial, true));
   const uint64_t base = initial[HK_SYNC_VDM] + vdm_before;
   const uint64_t whole = hk_drm_render_prefix(
      base, h.vdm_barrier, staged.render.legacy.prior_vdm);
   const uint64_t tiling = hk_drm_render_prefix(
      base, staged.stage_prefixes.ta_vdm_barrier,
      staged.stage_prefixes.ta_prior_vdm);
   T("split history tiling covers history", tiling >= initial[HK_SYNC_VDM]);
   T("split history whole covers X",
     whole >= initial[HK_SYNC_VDM] + x->sync.resolved.index);
   T("split history tiling within whole", tiling <= whole);
}

/* A 64x64 pass instance of image over area, loading its attachment or not. */
static struct hk_cs *
load_pass(struct hk_cmd_buffer *cmd, const void *image, bool load,
          VkRect2D area)
{
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_footprint(cmd, image, 0, 0, 1, 64, 64, area, false, load);
   hk_sync_pass_footprints_done(cmd);
   struct hk_cs *cs = test_alloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   hk_sync_stream_created(cmd, cs, &cmd->current_cs.gfx, false);
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_end_rendering(cmd, false);
   return cs;
}

/* A pass that only loads whole tiles an earlier render stored waits for that
 * render in its fragment half alone when the kernel orders fragment work
 * after the previous render's (hk_sync_queue::load_hazard_frag), in the
 * command buffer, across command buffers and across submissions. Partly
 * covered tiles and compute producers keep both halves. */
static void
test_load_hazard_frag(void)
{
   const VkRect2D full = {{0, 0}, {64, 64}}, part = {{0, 0}, {40, 40}};
   for (unsigned frag = 0; frag < 2; ++frag) {
#define N(s) (frag ? s " (fragment-only)" : s " (both halves)")
      const void *image = (void *)0x7171;
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->load_hazard_frag = frag;
      struct hk_cs *a = load_pass(cmd, image, false, full);
      struct hk_cs *b = load_pass(cmd, image, true, full);
      T(N("a loading pass waits for the earlier render"),
        b->sync.dep[HK_SYNC_VDM].cut == a);
      T(N("its tiling waits for it unless only whole tiles are loaded"),
        b->sync.dep_ta[HK_SYNC_VDM].cut == (frag ? NULL : a));
      struct hk_cs *c = load_pass(cmd, image, true, part);
      T(N("a partly covered tile keeps both halves"),
        c->sync.dep[HK_SYNC_VDM].cut == b &&
           c->sync.dep_ta[HK_SYNC_VDM].cut == b);

      /* A clear the empty-render optimizer runs on compute. */
      struct hk_cmd_buffer *k = new_cmd();
      hk_cmd_buffer_device(k)->load_hazard_frag = frag;
      struct hk_cs *clear = compute_clear_pass(k, image, 0, true);
      struct hk_cs *after = load_pass(k, image, true, full);
      T(N("a compute producer keeps both halves"),
        after->sync.dep[HK_SYNC_CDM].cut == clear &&
           after->sync.dep_ta[HK_SYNC_CDM].cut == clear);

      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Across command buffers of one submission. */
         struct hk_queue *q = new_queue(exact);
         q->sync.precise_tile_evictions = true;
         q->sync.load_hazard_frag = frag;
         struct hk_cmd_buffer *x = new_cmd(), *y = new_cmd();
         struct hk_cs *xa = load_pass(x, image, false, full);
         struct hk_cs *yb = load_pass(y, image, true, full);
         struct hk_cmd_buffer *both[] = {x, y};
         T(N("two command buffers resolve"),
           hk_sync_resolve_submit(q, both, 2, false, false, 0, NULL));
         T(N("the loading pass's whole render waits for the earlier one"),
           yb->sync.resolved.barrier[HK_SYNC_VDM] == xa->sync.resolved.index);
         T(N("and its tiling unless only whole tiles are loaded"),
           yb->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
              (frag ? DRM_ASAHI_BARRIER_NONE : xa->sync.resolved.index));

         /* Across submissions, the earlier one possibly still running. */
         struct hk_queue *h = new_queue(exact);
         h->sync.precise_tile_evictions = true;
         h->sync.load_hazard_frag = frag;
         struct hk_cmd_buffer *first = new_cmd(), *later = new_cmd();
         load_pass(first, image, false, full);
         h->drm.timeline_value = 1;
         T(N("earlier submission"), submit(h, first));
         struct hk_cs *lb = load_pass(later, image, true, full);
         const uint64_t start = h->sync.submitted[HK_SYNC_VDM];
         h->drm.timeline_value = 2;
         T(N("later submission"), submit(h, later));
         if (exact) {
            T(N("whole render waits for the earlier submission"),
              lb->sync.resolved.prior[HK_SYNC_VDM] == start);
            T(N("tiling too unless only whole tiles are loaded"),
              lb->sync.resolved.prior_ta[HK_SYNC_VDM] == (frag ? 0 : start));
         } else {
            T(N("whole render waits for earlier ioctls"),
              lb->sync.resolved.barrier[HK_SYNC_VDM] == 0);
            T(N("tiling too unless only whole tiles are loaded"),
              lb->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
                 (frag ? DRM_ASAHI_BARRIER_NONE : 0));
         }
      }
#undef N
   }
}

static void
test_pass_software_graphics_dependencies(void)
{
   struct hk_cmd_buffer *local = new_cmd();
   hk_sync_begin_rendering(local, false);
   struct hk_cs *render = add_slot(local, &local->current_cs.gfx, false);
   hk_sync_pass_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   struct hk_cs *pre = add_slot(local, &local->current_cs.pre_gfx, true);
   T("software vertex work does not wait on fragment-only destination",
     !pre->sync.dep[HK_SYNC_VDM].cut);
   T("render still waits on its new pre-graphics producer",
     render->sync.dep[HK_SYNC_CDM].cut == pre);
   hk_sync_end_rendering(local, false);
   struct hk_queue *local_queue = new_queue(true);
   T("local barrier and later software draw resolve without cycle",
     submit(local_queue, local));

   local = new_cmd();
   struct hk_cs *external = add(local, false);
   hk_sync_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   hk_sync_begin_rendering(local, false);
   render = add_slot(local, &local->current_cs.gfx, false);
   hk_sync_pass_barrier(local, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
   pre = add_slot(local, &local->current_cs.pre_gfx, true);
   T("pre-graphics producer retains external fragment requirements",
     pre->sync.dep[HK_SYNC_VDM].cut == external);
   T("local requirement does not replace producer's external source",
     pre->sync.dep[HK_SYNC_VDM].cut != render);
   hk_sync_end_rendering(local, false);
   local_queue = new_queue(true);
   T("external and local requirements resolve without cycle",
     submit(local_queue, local));

   struct hk_cmd_buffer *cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *first_pre =
      add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   struct hk_cs *first = add_slot(cmd, &cmd->current_cs.gfx, false);
   T("render consumes pre-graphics stream opened by counter copy",
     first->sync.dep[HK_SYNC_CDM].cut == first_pre &&
     first->sync.dep_ta[HK_SYNC_CDM].cut == first_pre);

   hk_sync_pass_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   /* The API entry point ends both open streams at a memory dependency. */
   cmd->current_cs.gfx = cmd->current_cs.pre_gfx = NULL;
   struct hk_cs *resume = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("resumed software graphics waits for earlier capture on CDM",
     resume->sync.dep[HK_SYNC_CDM].cut == first_pre);
   T("resumed software graphics waits for earlier render on VDM",
     resume->sync.dep[HK_SYNC_VDM].cut == first);
   struct hk_cs *second = add_slot(cmd, &cmd->current_cs.gfx, false);
   T("second render consumes already-open resumed capture",
     second->sync.dep[HK_SYNC_CDM].cut == resume &&
     second->sync.dep_ta[HK_SYNC_CDM].cut == resume);
   hk_sync_end_rendering(cmd, false);
   cmd->current_cs.gfx = cmd->current_cs.pre_gfx = NULL;
   struct hk_cs *outside = add(cmd, false);
   T("self-dependency has no scope after the pass",
     !outside->sync.dep[HK_SYNC_CDM].cut &&
     !outside->sync.dep[HK_SYNC_VDM].cut &&
     !outside->sync.dep[HK_SYNC_CDM].prior &&
     !outside->sync.dep[HK_SYNC_VDM].prior);

   struct hk_queue *queue = new_queue(true);
   T("submit software graphics self-dependency", submit(queue, cmd));
   T("resumed capture resolves exact earlier CDM prefix",
     resume->sync.resolved.barrier[HK_SYNC_CDM] == first_pre->sync.resolved.index);
   T("render resolves exact resumed CDM prefix",
     second->sync.resolved.barrier[HK_SYNC_CDM] == resume->sync.resolved.index);

   cmd = new_cmd();
   add(cmd, true);
   add(cmd, false);
   hk_sync_begin_rendering(cmd, false);
   hk_sync_pass_barrier(cmd, HK_SYNC_ALL, HK_SYNC_GFX);
   struct hk_cs *unrelated = add(cmd, false);
   T("self-dependency has no source before the pass",
     !unrelated->sync.dep[HK_SYNC_CDM].cut &&
     !unrelated->sync.dep[HK_SYNC_VDM].cut &&
     !unrelated->sync.dep[HK_SYNC_CDM].prior &&
     !unrelated->sync.dep[HK_SYNC_VDM].prior);
   hk_sync_end_rendering(cmd, false);

   cmd = new_cmd();
   struct hk_cs *clear = compute_clear_pass(cmd, (void *)0x1234, 0, false);
   hk_sync_pass_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   struct hk_cs *after_clear = add(cmd, false);
   T("self-dependency follows an empty render replaced by compute clear",
     after_clear->sync.dep[HK_SYNC_CDM].cut == clear &&
     !after_clear->sync.dep[HK_SYNC_VDM].cut);
   hk_sync_end_rendering(cmd, false);
}

/* Kernels without per-command input syncs attach the ioctl's waits to the
 * first command only, so every later command is chained onto it. The first
 * command belongs to the first command buffer that emits a stream: chaining
 * onto a subqueue with no earlier command gives the kernel a barrier it
 * rejects with EINVAL. */
/* G17P, like M5: a dependency from graphics to every stage (Kyty records
 * ALL_COMMANDS -> ALL_COMMANDS for guest flushes) orders the next render's
 * vertex half only after renders that wrote memory other than their
 * attachments; its fragment half waits on everything. Other chips keep the
 * whole dependency for both halves. */
static void
test_g17p_vertex_after_memory_writers(void)
{
   for (unsigned writes = 0; writes < 2; ++writes) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *writer = add(cmd, false);
      hk_sync_note_memory_write(cmd, writer);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *plain = add(cmd, false);
      if (writes)
         hk_sync_note_memory_write(cmd, plain);
      hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *next = add(cmd, false);
      T("G17P fragment half waits on the previous render",
        next->sync.dep[HK_SYNC_VDM].cut == plain);
      T("G17P vertex half waits on the latest memory writer",
        next->sync.dep_ta[HK_SYNC_VDM].cut == (writes ? plain : writer));
      struct hk_queue *queue = new_queue(true);
      T("G17P memory-writer submit", submit(queue, cmd));
      T("G17P resolved vertex half",
        next->sync.resolved.barrier[HK_SYNC_VDM] == 2 &&
        next->sync.resolved.barrier_ta[HK_SYNC_VDM] == (writes ? 2 : 1) &&
        next->sync.resolved.ta_split == !writes);

      /* The requirement carried into a later submission (the second
       * barrier's) narrows the same way. */
      struct hk_cmd_buffer *later = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_cs *carried = add(later, false);
      T("G17P carried submit", submit(queue, later));
      T("G17P carried vertex half",
        carried->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
        carried->sync.resolved.prior_ta[HK_SYNC_VDM] == (writes ? 2 : 1));
   }

   /* A render whose attachments can alias other memory writes memory with
    * its loads and stores alone: a draw-less clear or resolve. */
   struct hk_cmd_buffer *clear = timestamp_cmd(AGX_CHIP_G17P, true);
   clear->state.gfx.render.m5_attachments_reach_memory = true;
   struct hk_cs *cleared = add(clear, false);
   clear->state.gfx.render.m5_attachments_reach_memory = false;
   hk_sync_barrier(clear, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *after_clear = add(clear, false);
   T("G17P aliasing attachments without a draw count as a memory writer",
     (cleared->sync.kind & HK_SYNC_GFX_MEM) &&
     after_clear->sync.dep_ta[HK_SYNC_VDM].cut == cleared);

   /* An optimal ALIAS_BIT attachment whose memory has no buffer binding is
    * exempted from HK_SYNC_GFX_MEM while buffer_alias_mem_gen is unchanged,
    * allowing vertex/fragment overlap; if a buffer is later bound to an
    * image-bearing memory (advancing buffer_alias_mem_gen), submit-time
    * resolution upgrades it conservatively and widens intra-CB vertex waits. */
   for (unsigned stale = 0; stale < 2; ++stale) {
      struct hk_cmd_buffer *ac = timestamp_cmd(AGX_CHIP_G17P, true);
      struct hk_device *adev = hk_cmd_buffer_device(ac);
      ac->sync.has_alias_image_render = true;
      ac->sync.buffer_alias_mem_gen = adev->buffer_alias_mem_gen;
      ac->state.gfx.render.m5_attachments_alias_image = true;
      struct hk_cs *aliased = add(ac, false);
      ac->state.gfx.render.m5_attachments_alias_image = false;
      hk_sync_barrier(ac, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *after_alias = add(ac, false);
      T("alias-image render skips HK_SYNC_GFX_MEM at record time",
        !(aliased->sync.kind & HK_SYNC_GFX_MEM) &&
        aliased->sync.alias_image_render &&
        after_alias->sync.dep_ta[HK_SYNC_VDM].cut == NULL);
      if (stale)
         adev->buffer_alias_mem_gen++;
      struct hk_queue *aq = new_queue(true);
      T("alias-image render submit", submit(aq, ac));
      T("alias-image render submit-time gen check",
        ((aliased->sync.kind & HK_SYNC_GFX_MEM) != 0) == (stale != 0) &&
        after_alias->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
        after_alias->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
           (stale ? 1 : DRM_ASAHI_BARRIER_NONE) &&
        after_alias->sync.resolved.ta_split == !stale);
   }

   /* All native AGX3 chips (G15G, G15S, G15C, G16G, and G17P above) share the
    * vertex/fragment split for render-to-render barriers. */
   const enum agx_chip native_chips[] = {
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(native_chips); ++i) {
      struct hk_cmd_buffer *ncmd = timestamp_cmd(native_chips[i], true);
      struct hk_cs *nwriter = add(ncmd, false);
      hk_sync_note_memory_write(ncmd, nwriter);
      hk_sync_barrier(ncmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *nplain = add(ncmd, false);
      hk_sync_barrier(ncmd, HK_SYNC_ALL, HK_SYNC_ALL);
      struct hk_cs *nnext = add(ncmd, false);
      T("native AGX3 fragment half waits on the previous render",
        nnext->sync.dep[HK_SYNC_VDM].cut == nplain);
      T("native AGX3 vertex half waits on the latest memory writer",
        nnext->sync.dep_ta[HK_SYNC_VDM].cut == nwriter);
      struct hk_queue *nqueue = new_queue(true);
      T("native AGX3 memory-writer submit", submit(nqueue, ncmd));
      T("native AGX3 resolved vertex half",
        nnext->sync.resolved.barrier[HK_SYNC_VDM] == 2 &&
        nnext->sync.resolved.barrier_ta[HK_SYNC_VDM] == 1 &&
        nnext->sync.resolved.ta_split);
   }

   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G14G, true);
   struct hk_cs *plain = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
   struct hk_cs *next = add(cmd, false);
   T("AGX2 chips: vertex half keeps the whole dependency",
     next->sync.dep_ta[HK_SYNC_VDM].cut == plain);
}

/* G17P tiling order: a render whose whole prefix holds the latest earlier
 * render may leave a vertex requirement the earlier tiling kicks already
 * covered to the fragment half. Writer W (ordinal 1), plain P (2), reader R
 * (3): P's vertex half needs W, which no tiling kick covered yet; R's needs W
 * too, which P's tiling kick (submitted with its whole prefix) covers. */
static void
test_g17p_tiling_order(void)
{
   T("render prefix of the header barrier",
     hk_drm_render_prefix(10, 2, 0) == 12 &&
     hk_drm_render_prefix(10, 0, 0) == 10 &&
     hk_drm_render_prefix(10, DRM_ASAHI_BARRIER_NONE, 7) == 7 &&
     hk_drm_render_prefix(10, 1, 12) == 12 &&
     hk_drm_render_prefix(10, DRM_ASAHI_BARRIER_NONE, 0) == 0);

   uint64_t cover = 0;
   /* W: no render dependency. */
   T("no render prefix is never fragment-ordered",
     !hk_drm_g17p_tiling_ordered(0, 0, 0, 0, false, &cover) && cover == 0);
   /* P: whole 1, vertex 1. */
   T("vertex half naming an uncovered render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 1, 1, 1, false, &cover));
   T("a render without the flag raises the cover", cover == 1);
   /* R: whole 2, vertex 1. */
   uint64_t c = cover;
   T("vertex half covered by earlier tiling",
     hk_drm_g17p_tiling_ordered(0, 2, 2, 1, false, &c) && c == 1);
   c = cover;
   T("vertex half naming the previous render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 2, 2, 2, false, &c) && c == 2);
   c = cover;
   T("whole prefix without the latest earlier render keeps the prefix",
     !hk_drm_g17p_tiling_ordered(0, 2, 1, 0, false, &c) && c == 1);
   c = cover;
   T("an already flagged render leaves the cover",
     hk_drm_g17p_tiling_ordered(0, 2, 2, 2, true, &c) && c == 1);
   c = 39;
   T("ordinals across submissions",
     hk_drm_g17p_tiling_ordered(40, 0, 40, 39, false, &c) && c == 39 &&
     !hk_drm_g17p_tiling_ordered(40, 0, 40, 40, false, &c) && c == 40);
}

/* Sibling kernel queues: once siblings have run compute work, the primary
 * kernel queue's compute ordinals run ahead of the queue's own (base 20,
 * kernel queue 50). Both prefixes of a split render, the whole one and the
 * tiling half's, are rewritten the same way. */
static void
test_sibling_prefix(void)
{
   const uint64_t base[2] = {10, 20};
   const uint64_t kq_base[2] = {10, 50};
   const uint16_t none[2] = {DRM_ASAHI_BARRIER_NONE, DRM_ASAHI_BARRIER_NONE};

   bool earlier = false;
   uint64_t whole[2] = {12, 23};
   hk_drm_sibling_prefix(whole, none, base, kq_base, &earlier);
   T("a command of this submission keeps its offset",
     whole[0] == 12 && whole[1] == 53 && !earlier);

   uint64_t tiling[2] = {0, 22};
   hk_drm_sibling_prefix(tiling, none, base, kq_base, &earlier);
   T("the tiling half's prior moves with the whole prior",
     tiling[0] == 0 && tiling[1] == 52 && !earlier);

   uint64_t older[2] = {0, 15};
   hk_drm_sibling_prefix(older, none, base, kq_base, &earlier);
   T("an earlier submission's command names the kernel queue's earlier work",
     older[0] == 0 && older[1] == 50 && earlier);

   earlier = false;
   const uint16_t zero_cdm[2] = {DRM_ASAHI_BARRIER_NONE, 0};
   uint64_t header0[2] = {0, 0};
   hk_drm_sibling_prefix(header0, zero_cdm, base, kq_base, &earlier);
   T("a zero tiling barrier waits for the siblings' work",
     header0[0] == 0 && header0[1] == 0 && earlier);
}

/* G17P image barriers order a render's vertex half only once it draws with a
 * pre-rasterization shader that reads images (HK_SYNC_GFX_IMG). */
static void
test_image_barrier_vertex_class(void)
{
   const VkImageMemoryBarrier2 image = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   };
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
   };
   const VkDependencyInfo image_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &image,
   };
   const VkDependencyInfo memory_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   uint8_t src, dst;
   hk_sync_dependency_kinds(&image_dep, true, &src, &dst);
   T("image barrier names the fragment and image classes",
     src == HK_SYNC_GFX && dst == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));
   hk_sync_dependency_kinds(&image_dep, false, &src, &dst);
   T("without the image class an image barrier names graphics",
     dst == HK_SYNC_GFX);
   hk_sync_dependency_kinds(&memory_dep, true, &src, &dst);
   T("memory barrier still names graphics", dst == HK_SYNC_GFX);

   /* One image barrier's scopes, as a driver-performed layout transition
    * takes them (brl_sync_transition_kinds()). */
   const VkImageMemoryBarrier2 compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   src = dst = 0;
   brl_sync_image_barrier_kinds(&image, true, &src, &dst);
   T("one image barrier names its own classes",
     src == HK_SYNC_GFX && dst == (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));
   src = dst = 0;
   brl_sync_image_barrier_kinds(&compute, true, &src, &dst);
   T("a compute image barrier from the top names compute only",
     src == 0 && dst == HK_SYNC_COMPUTE);
   brl_sync_image_barrier_kinds(&image, true, &src, &dst);
   T("image barrier scopes accumulate",
     src == HK_SYNC_GFX &&
        dst == (HK_SYNC_COMPUTE | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));

   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *plain = add(cmd, false);
   T("fragment half waits on the image producer",
     plain->sync.dep[HK_SYNC_VDM].cut == producer);
   T("vertex half without image reads does not",
     !plain->sync.dep_ta[HK_SYNC_VDM].cut);
   struct hk_cs *reader = add(cmd, false);
   hk_sync_vertex_images(cmd, reader);
   T("image-reading vertex half waits on the image producer",
     reader->sync.dep_ta[HK_SYNC_VDM].cut == producer);
   struct hk_queue *queue = new_queue(true);
   T("image class submit", submit(queue, cmd));
   T("plain render splits its vertex half off",
     plain->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     plain->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     (plain->sync.resolved.barrier[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE ||
      plain->sync.resolved.prior[HK_SYNC_VDM] != 0));
   T("image-reading render keeps its vertex half ordered",
     reader->sync.resolved.barrier_ta[HK_SYNC_VDM] ==
        reader->sync.resolved.barrier[HK_SYNC_VDM] &&
     reader->sync.resolved.prior_ta[HK_SYNC_VDM] == reader->sync.resolved.prior[HK_SYNC_VDM]);

   /* Carried into a later command buffer of the same submission. */
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   producer = add(a, false);
   hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   plain = add(b, false);
   reader = add(b, false);
   hk_sync_vertex_images(b, reader);
   queue = new_queue(true);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("carried image class submit",
     hk_sync_resolve_submit(queue, pair, 2, false, false, 0, NULL));
   T("carried image class leaves a plain vertex half unordered",
     plain->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     plain->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
   T("carried image class orders an image-reading vertex half",
     reader->sync.resolved.barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE ||
     reader->sync.resolved.prior_ta[HK_SYNC_VDM] != 0);

   /* Pre-graphics work without software pre-rasterization stages skips
    * HK_SYNC_GFX_IMG unless the render pass spills colour attachments and
    * therefore decompresses them in pre_gfx. */
   cmd = new_cmd();
   producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);
   hk_sync_begin_rendering(cmd, false);
   add_slot(cmd, &cmd->current_cs.gfx, false);
   struct hk_cs *pre_plain = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("non-spilling pre-graphics without pre-raster stages skips image class",
     !pre_plain->sync.dep[HK_SYNC_VDM].cut);
   hk_sync_end_rendering(cmd, false);

   cmd = new_cmd();
   producer = add(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_IMG);
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.tilebuffer.spilled[0] = true;
   add_slot(cmd, &cmd->current_cs.gfx, false);
   struct hk_cs *pre_spill = add_slot(cmd, &cmd->current_cs.pre_gfx, true);
   T("spilling pre-graphics honours image class",
     pre_spill->sync.dep[HK_SYNC_VDM].cut == producer);
   hk_sync_end_rendering(cmd, false);
}

static void
test_depth_only_pre_graphics(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16S, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); i++) {
      for (unsigned separate = 0; separate < 2; separate++) {
         for (unsigned color = 0; color < 2; color++) {
            struct hk_cmd_buffer *a = timestamp_cmd(chips[i], true);
            struct hk_cmd_buffer *b = separate ? timestamp_cmd(chips[i], true) : a;
            struct hk_cs *producer = add(a, false);
            hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);

            hk_sync_begin_rendering(b, false);
            b->state.gfx.render.color_att_count = color;
            b->state.gfx.render.depth_att.iview =
               (struct hk_image_view *)(uintptr_t)1;
            struct hk_cs *render = add_slot(b, &b->current_cs.gfx, false);
            struct hk_cs *pre = add_slot(b, &b->current_cs.pre_gfx, true);
            if (!separate) {
               T("the local fragment wait stays off depth-only pre-graphics",
                 pre->sync.dep[HK_SYNC_VDM].cut == (color ? producer : NULL));
            }
            hk_sync_end_rendering(b, false);

            struct hk_queue *queue = new_queue(true);
            struct hk_cmd_buffer *pair[] = {a, b};
            T("depth-only pre-graphics submit resolves",
              hk_sync_resolve_submit(queue, pair, separate ? 2 : 1,
                                     false, false, 0, NULL));
            T("fragment-only dependency does not reach depth-only CDM",
              waits_on_nothing(pre, HK_SYNC_VDM) == !color);
            T("the render keeps the fragment wait and its draw-data producer",
              render->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
              render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);
         }
      }
   }
}

static void
test_vertex_image_bloom(void)
{
   /* Find three distinct keys with pairwise-disjoint 64-bit bloom bits. */
   const uint64_t k_a = UINT64_C(0x100000);
   uint64_t k_b = UINT64_C(0x200000);
   while (hk_sync_image_bloom(k_b) == hk_sync_image_bloom(k_a))
      k_b += 0x10000;
   uint64_t k_c = k_b + 0x10000;
   while (hk_sync_image_bloom(k_c) == hk_sync_image_bloom(k_a) ||
          hk_sync_image_bloom(k_c) == hk_sync_image_bloom(k_b))
      k_c += 0x10000;
   const uint64_t b_a = hk_sync_image_bloom(k_a);
   const uint64_t b_b = hk_sync_image_bloom(k_b);
   const uint64_t b_c = hk_sync_image_bloom(k_c);

   /* In-CB: disjoint attachment vs VS bloom splits TA while fragment waits. */
   struct hk_cmd_buffer *cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_a;
   struct hk_cs *p1 = add(cmd, false);
   hk_sync_end_rendering(cmd, false);

   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_b;
   struct hk_cs *p2 = add(cmd, false);
   hk_sync_end_rendering(cmd, false);

   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);

   /* Disjoint reader (reads C): waits on neither P1 nor P2 in vertex half. */
   struct hk_cs *r_disjoint = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_disjoint, b_c);
   T("in-CB disjoint bloom splits vertex half",
     !r_disjoint->sync.dep_ta[HK_SYNC_VDM].cut &&
     r_disjoint->sync.dep[HK_SYNC_VDM].cut == p2);

   /* Reader of A: waits on P1, not P2. */
   struct hk_cs *r_match_a = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_match_a, b_a);
   T("in-CB bloom waits on matching earlier render only",
     r_match_a->sync.dep_ta[HK_SYNC_VDM].cut == p1 &&
     r_match_a->sync.dep[HK_SYNC_VDM].cut == p2);

   /* Adding a second draw reading B upgrades cut to P2. */
   hk_sync_vertex_images_bloom(cmd, r_match_a, b_b);
   T("in-CB second draw widens bloom cut to P2",
     r_match_a->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   /* Upgrading to unsafe forces full conservative HK_SYNC_GFX_IMG wait. */
   hk_sync_vertex_images(cmd, r_disjoint);
   T("in-CB unsafe upgrade forces full wait",
     r_disjoint->sync.vtx_img_unsafe &&
     r_disjoint->sync.dep_ta[HK_SYNC_VDM].cut == p2);

   /* In-CB HK_SYNC_GFX_MEM producer always orders even disjoint bloom. */
   cmd = new_cmd();
   hk_sync_begin_rendering(cmd, false);
   cmd->state.gfx.render.att_bloom = b_a;
   struct hk_cs *pmem = add(cmd, false);
   hk_sync_note_memory_write(cmd, pmem);
   hk_sync_end_rendering(cmd, false);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *r_after_mem = add(cmd, false);
   hk_sync_vertex_images_bloom(cmd, r_after_mem, b_c);
   T("in-CB memory-writing render orders disjoint bloom reader",
     r_after_mem->sync.dep_ta[HK_SYNC_VDM].cut == pmem);

   /* Cross-submit with exact_prior: disjoint splits, matching hits exact ordinal. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *s1 = new_cmd();
   hk_sync_begin_rendering(s1, false);
   s1->state.gfx.render.att_bloom = b_a;
   add(s1, false); /* ordinal 1: att A */
   hk_sync_end_rendering(s1, false);
   hk_sync_begin_rendering(s1, false);
   s1->state.gfx.render.att_bloom = b_b;
   add(s1, false); /* ordinal 2: att B */
   hk_sync_end_rendering(s1, false);
   hk_sync_barrier(s1, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("bloom cross-submit producer", submit(q, s1));

   struct hk_cmd_buffer *s2 = new_cmd();
   struct hk_cs *c_disjoint = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_disjoint, b_c);
   struct hk_cs *c_match_a = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_match_a, b_a);
   struct hk_cs *c_zero = add(s2, false);
   hk_sync_vertex_images_bloom(s2, c_zero, 0);
   struct hk_cs *c_unsafe = add(s2, false);
   hk_sync_vertex_images(s2, c_unsafe);
   T("bloom cross-submit consumers", submit(q, s2));

   T("cross-submit disjoint bloom skips prior renders on VDM TA",
     c_disjoint->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_disjoint->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     c_disjoint->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
     c_disjoint->sync.resolved.ta_split);
   T("cross-submit matching bloom waits on exact matching ordinal 1, not 2",
     c_match_a->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_match_a->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
     c_match_a->sync.resolved.prior[HK_SYNC_VDM] == 2 &&
     c_match_a->sync.resolved.ta_split);
   T("cross-submit empty bloom (null descriptors) skips prior renders",
     c_zero->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
     c_zero->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
     c_zero->sync.resolved.ta_split);
   T("cross-submit unsafe reader waits on full prior ordinal 2",
     c_unsafe->sync.resolved.prior_ta[HK_SYNC_VDM] == 2 &&
     !c_unsafe->sync.resolved.ta_split);

   /* Cross-submit ring eviction stays conservative at evicted ordinal. */
   struct hk_queue *qe = new_queue(true);
   struct hk_cmd_buffer *se = new_cmd();
   for (unsigned i = 0; i < HK_SYNC_RECENT_VDM_ATT + 4; ++i) {
      hk_sync_begin_rendering(se, false);
      se->state.gfx.render.att_bloom = b_a;
      add(se, false);
      hk_sync_end_rendering(se, false);
   }
   hk_sync_barrier(se, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   T("bloom eviction producer submit", submit(qe, se));
   struct hk_cmd_buffer *sc = new_cmd();
   struct hk_cs *c_ev = add(sc, false);
   hk_sync_vertex_images_bloom(sc, c_ev, b_c);
   T("bloom eviction consumer submit", submit(qe, sc));
   T("cross-submit ring eviction waits conservatively on evicted ordinal",
     c_ev->sync.resolved.prior_ta[HK_SYNC_VDM] == 4 &&
     c_ev->sync.resolved.prior[HK_SYNC_VDM] == HK_SYNC_RECENT_VDM_ATT + 4 &&
     c_ev->sync.resolved.ta_split);

   /* Legacy queue (exact_prior == false) falls back conservatively. */
   struct hk_queue *ql = new_queue(false);
   struct hk_cmd_buffer *la = new_cmd(), *lb = new_cmd();
   hk_sync_begin_rendering(la, false);
   la->state.gfx.render.att_bloom = b_a;
   add(la, false);
   hk_sync_end_rendering(la, false);
   hk_sync_barrier(la, HK_SYNC_GFX, HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
   struct hk_cs *lr = add(lb, false);
   hk_sync_vertex_images_bloom(lb, lr, b_c);
   struct hk_cmd_buffer *lpair[] = {la, lb};
   T("legacy bloom submit",
     hk_sync_resolve_submit(ql, lpair, 2, false, false, 0, NULL));
   T("legacy queue keeps conservative vertex wait",
     lr->sync.resolved.barrier_ta[HK_SYNC_VDM] == lr->sync.resolved.barrier[HK_SYNC_VDM] &&
     lr->sync.resolved.barrier_ta[HK_SYNC_VDM] != DRM_ASAHI_BARRIER_NONE);
}

/* A layout transition the driver performs as work (the metadata clear of a
 * discarded compressed storage image): brl_sync_transition_*(), recorded the
 * way brl_discard_init_prepare()/_record() and hk_CmdWaitEvents2() record it.
 */
static struct hk_cs *
transition(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info,
           const VkImageMemoryBarrier2 *bar, bool acquire, bool render_pass)
{
   uint8_t src = 0, dst = 0;
   brl_sync_transition_kinds(info, bar, true, acquire, render_pass, &src,
                             &dst);
   brl_sync_transition_prepare(cmd, src);

   uint8_t all_src, all_dst;
   hk_sync_dependency_kinds(info, true, &all_src, &all_dst);
   hk_sync_barrier(cmd, all_src, all_dst);

   brl_sync_transition_begin(cmd);
   struct hk_cs *clear = add(cmd, true);
   clear->stats.cmds = 1;
   brl_sync_transition_end(cmd, dst);
   return clear;
}

static void
test_discard_transition(void)
{
   const VkImageMemoryBarrier2 to_input = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkMemoryBarrier2 external = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
   };
   const VkDependencyInfo subpass = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &external,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_input,
   };

   /* An automatic render-pass transition (the common runtime's
    * runtime_rp_barrier): the image barrier names no source stage, the
    * VK_SUBPASS_EXTERNAL dependency comes as a memory barrier. */
   uint8_t src = 0, dst = 0;
   brl_sync_transition_kinds(&subpass, &to_input, true, false, false, &src,
                             &dst);
   T("automatic transition: the image barrier alone names no source",
     src == 0 && dst == HK_SYNC_GFX_FRAG);
   src = dst = 0;
   brl_sync_transition_kinds(&subpass, &to_input, true, false, true, &src,
                             &dst);
   T("automatic transition takes the subpass dependency's first scope",
     src == HK_SYNC_GFX && dst == HK_SYNC_GFX_FRAG);

   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *render = add(cmd, false);
   struct hk_cs *clear = transition(cmd, &subpass, &to_input, false, true);
   T("automatic transition: the clear waits on the earlier render",
     clear->sync.dep[HK_SYNC_VDM].cut == render);
   T("the clear is transfer-class work", clear->sync.kind & HK_SYNC_XFER);
   struct hk_cs *next = add(cmd, false);
   T("the subpass's render waits on the clear",
     next->sync.dep[HK_SYNC_CDM].cut == clear);
   T("automatic transition submits", submit(new_queue(true), cmd));

   /* A discard barrier next to an unrelated one in the same dependency. */
   const VkImageMemoryBarrier2 to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkMemoryBarrier2 frag_to_copy = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
   };
   const VkDependencyInfo mixed = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &frag_to_copy,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   clear = transition(cmd, &mixed, &to_compute, false, false);
   T("mixed dependency: the clear inherits no unrelated cut",
     !clear->sync.dep[HK_SYNC_VDM].cut && !clear->sync.dep[HK_SYNC_CDM].cut &&
        !(clear->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_GFX) &&
        !(clear->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_GFX));
   hk_sync_xfer_begin(cmd);
   struct hk_cs *copy = add(cmd, true);
   hk_sync_xfer_end(cmd);
   T("mixed dependency: a later copy keeps the application's dependency",
     copy->sync.dep[HK_SYNC_VDM].cut == render);
   T("mixed dependency: a later copy does not wait on the clear",
     copy->sync.dep[HK_SYNC_CDM].cut != clear);
   struct hk_cs *dispatch = add(cmd, true);
   T("mixed dependency: the second scope waits on the clear",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear);
   T("mixed dependency submits", submit(new_queue(true), cmd));

   /* A fragment-to-compute discard leaves no fragment requirement on later
    * transfer work. */
   const VkImageMemoryBarrier2 frag_to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo frag_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &frag_to_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   clear = transition(cmd, &frag_dep, &frag_to_compute, false, false);
   T("fragment-to-compute discard: the clear waits on the render",
     clear->sync.dep[HK_SYNC_VDM].cut == render);
   hk_sync_xfer_begin(cmd);
   copy = add(cmd, true);
   hk_sync_xfer_end(cmd);
   T("fragment-to-compute discard: no lasting fragment-to-transfer wait",
     !copy->sync.dep[HK_SYNC_VDM].cut && !copy->sync.dep[HK_SYNC_CDM].cut);

   /* An empty second scope. */
   const VkImageMemoryBarrier2 to_nothing = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo empty_dst = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_nothing,
   };
   const VkDependencyInfo compute_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *producer = add(a, true);
   struct hk_cs *first = transition(a, &empty_dst, &to_nothing, false, false);
   T("empty second scope: the clear waits on its first scope",
     first->sync.dep[HK_SYNC_CDM].cut == producer);
   render = add(a, false);
   dispatch = add(a, true);
   T("empty second scope: later work does not wait on the clear",
     render->sync.dep[HK_SYNC_CDM].cut != first &&
        dispatch->sync.dep[HK_SYNC_CDM].cut != first);
   struct hk_cs *second =
      transition(a, &compute_dep, &to_compute, false, false);
   T("layout transitions stay in submission order",
     second->sync.dep[HK_SYNC_CDM].cut == first);
   T("a transition follows earlier command buffers' transitions",
     (second->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_XFER) &&
        (second->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_XFER));
   struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *later = transition(b, &compute_dep, &to_compute, false, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("transitions across command buffers submit",
     hk_sync_resolve_submit(new_queue(true), pair, 2, false, false, 0, NULL));
   T("a later command buffer's transition waits on the earlier ones",
     later->sync.resolved.barrier[HK_SYNC_CDM] != DRM_ASAHI_BARRIER_NONE ||
        later->sync.resolved.prior[HK_SYNC_CDM] != 0);

   /* Queue family acquire: the source stages are ignored by default. */
   const VkImageMemoryBarrier2 acquire = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = 1,
      .dstQueueFamilyIndex = 0,
   };
   VkDependencyInfo acquire_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &acquire,
   };
   src = dst = 0;
   brl_sync_transition_kinds(&acquire_dep, &acquire, true, true, false, &src,
                             &dst);
   T("an acquire ignores its source stages",
     src == 0 && dst == HK_SYNC_COMPUTE);
   acquire_dep.dependencyFlags =
      VK_DEPENDENCY_QUEUE_FAMILY_OWNERSHIP_TRANSFER_USE_ALL_STAGES_BIT_KHR;
   src = dst = 0;
   brl_sync_transition_kinds(&acquire_dep, &acquire, true, true, false, &src,
                             &dst);
   T("an acquire with USE_ALL_STAGES keeps them",
     src == HK_SYNC_COMPUTE && dst == HK_SYNC_COMPUTE);

   /* Event waits. G17P polls the event: the transition follows the poll,
    * also when its barriers come in a later dependency (the legacy
    * vkCmdWaitEvents route) whose first scope names only the host, which
    * set the event before submitting the wait. */
   const VkImageMemoryBarrier2 from_host = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo host_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_host,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17P, true);
   cmd->sync.kind_override = HK_SYNC_ALL;
   struct hk_cs *poll = add(cmd, true);
   cmd->sync.kind_override = 0;
   poll->stats.cmds = 1;
   hk_sync_after_stream(cmd, poll, 0);
   brl_sync_event_poll(cmd, poll);
   clear = transition(cmd, &host_dep, &from_host, false, false);
   T("event wait: the clear follows the poll",
     clear->sync.dep[HK_SYNC_CDM].cut == poll);
   brl_sync_event_done(cmd);
   T("the event wait ends", !cmd->sync.brl_event_poll);
   dispatch = add(cmd, true);
   T("event wait: the second scope follows the clear",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear);

   /* Without a poll, a wait on an event the host set before submitting the
    * command buffer (VUID-vkSetEvent-event-09543) needs no GPU wait for the
    * host: unrelated earlier fragment work does not hold up the clear or the
    * compute work that consumes the image. */
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   render->stats.cmds = 1;
   clear = transition(cmd, &host_dep, &from_host, false, false);
   dispatch = add(cmd, true);
   T("host event set before submission: the clear waits on no render",
     !clear->sync.dep[HK_SYNC_VDM].cut && !clear->sync.dep[HK_SYNC_CDM].cut &&
        !(clear->sync.dep[HK_SYNC_VDM].prior & ~HK_SYNC_XFER) &&
        !(clear->sync.dep[HK_SYNC_CDM].prior & ~HK_SYNC_XFER));
   T("host event set before submission: the consumer waits on the clear only",
     dispatch->sync.dep[HK_SYNC_CDM].cut == clear &&
        !dispatch->sync.dep[HK_SYNC_VDM].cut);
   T("host event set before submission submits",
     submit(new_queue(true), cmd) &&
        clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);

   /* A device-set event, and a legacy wait on host and device events (the
    * common lowering's pipeline barrier names both source stages), keep the
    * device stages of the wait's first scope. */
   const VkImageMemoryBarrier2 from_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo device_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   producer = add(cmd, true);
   clear = transition(cmd, &device_dep, &from_compute, false, false);
   T("device-set event: the clear follows the wait's first scope",
     clear->sync.dep[HK_SYNC_CDM].cut == producer &&
        !clear->sync.dep[HK_SYNC_VDM].cut);

   const VkImageMemoryBarrier2 from_host_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask =
         VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo legacy_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &from_host_compute,
   };
   cmd = timestamp_cmd(AGX_CHIP_G17S, true);
   render = add(cmd, false);
   producer = add(cmd, true);
   clear = transition(cmd, &legacy_dep, &from_host_compute, false, false);
   T("host and device events: the clear keeps the device stages",
     clear->sync.dep[HK_SYNC_CDM].cut == producer &&
        !clear->sync.dep[HK_SYNC_VDM].cut);
}

/* A transition in a later command buffer than an unrelated
 * FRAGMENT_SHADER -> COPY dependency: it follows earlier transfer work, but
 * what that dependency asks of later transfer work stays with that work. */
static void
test_discard_transition_carry(void)
{
   const VkImageMemoryBarrier2 to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo discard = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &to_compute,
   };
   const VkImageMemoryBarrier2 compute_to_compute = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDependencyInfo chained = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &compute_to_compute,
   };
   const VkMemoryBarrier2 frag_to_copy = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
   };
   const VkMemoryBarrier2 frag_to_compute = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
   };
   const VkMemoryBarrier2 *const tails[] = {&frag_to_copy, &frag_to_compute};

   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned split = 0; split < 2; ++split) {
         /* Legacy priors carry requirements only within one submission. */
         if (split && !exact)
            continue;
         for (unsigned t = 0; t < 2; ++t) {
            /* A: earlier transfer work, an unrelated render, then a
             * dependency from fragment work to copies (t = 0), or to compute
             * work, which a discard from compute chains with (t = 1). */
            struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, exact);
            hk_sync_xfer_begin(a);
            struct hk_cs *copy = add(a, true);
            copy->stats.cmds = 1;
            hk_sync_xfer_end(a);
            struct hk_cs *render = add(a, false);
            render->stats.cmds = 1;
            const VkDependencyInfo tail = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = tails[t],
            };
            uint8_t src, dst;
            hk_sync_dependency_kinds(&tail, true, &src, &dst);
            hk_sync_barrier(a, src, dst);

            /* B: the discard, its consumer, and a later copy. */
            struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, exact);
            struct hk_cs *clear =
               t ? transition(b, &chained, &compute_to_compute, false, false)
                 : transition(b, &discard, &to_compute, false, false);
            struct hk_cs *dispatch = add(b, true);
            dispatch->stats.cmds = 1;
            hk_sync_xfer_begin(b);
            struct hk_cs *later = add(b, true);
            later->stats.cmds = 1;
            hk_sync_xfer_end(b);

            struct hk_queue *q = new_queue(exact);
            bool ok;
            if (split) {
               ok = submit(q, a) && submit(q, b);
            } else {
               struct hk_cmd_buffer *pair[] = {a, b};
               ok = hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL);
            }
            T("transition after a carried dependency submits", ok);

            /* The render is VDM command 1 and the copy CDM command 1, of
             * this ioctl or (split, exact) as an absolute position. */
            const bool waits_render =
               split ? clear->sync.resolved.prior[HK_SYNC_VDM] == 1
                     : clear->sync.resolved.barrier[HK_SYNC_VDM] == 1;
            const bool no_render =
               clear->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
               clear->sync.resolved.prior[HK_SYNC_VDM] == 0;
            if (t) {
               T("chained discard waits on the earlier render", waits_render);
            } else {
               T("discard does not take the carried transfer requirement",
                 no_render);
               T("its consumer does not wait on the render",
                 dispatch->sync.resolved.barrier[HK_SYNC_VDM] ==
                       DRM_ASAHI_BARRIER_NONE &&
                    dispatch->sync.resolved.prior[HK_SYNC_VDM] == 0);
            }
            T("discard follows earlier transfer work",
              split ? clear->sync.resolved.prior[HK_SYNC_CDM] == 1
                    : clear->sync.resolved.barrier[HK_SYNC_CDM] == copy->sync.resolved.index);
            T("a later copy keeps the carried requirement",
              t || (split ? later->sync.resolved.prior[HK_SYNC_VDM] == 1
                          : later->sync.resolved.barrier[HK_SYNC_VDM] ==
                               render->sync.resolved.index));
         }
      }
   }

   /* A transition merged into a compute stream: the merged stream takes the
    * carried requirements of compute work and of the transition's first
    * scope, still not those of transfer work. */
   struct hk_cmd_buffer *a = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *render = add(a, false);
   render->stats.cmds = 1;
   hk_sync_barrier(a, HK_SYNC_GFX, HK_SYNC_XFER);
   struct hk_cmd_buffer *b = timestamp_cmd(AGX_CHIP_G17S, true);
   struct hk_cs *dispatch = add(b, true);
   dispatch->stats.cmds = 1;
   struct hk_cs *clear = transition(b, &discard, &to_compute, false, false);
   hk_sync_merge(b, dispatch, clear);
   list_del(&clear->node);
   T("merged transition keeps an explicit carry",
     dispatch->sync.brl_transition &&
        (dispatch->sync.brl_carry & HK_SYNC_COMPUTE) &&
        !(dispatch->sync.brl_carry & HK_SYNC_XFER));
   struct hk_cmd_buffer *pair[] = {a, b};
   T("merged transition submits",
     hk_sync_resolve_submit(new_queue(true), pair, 2, false, false, 0, NULL));
   T("merged transition does not take the carried transfer requirement",
     dispatch->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        dispatch->sync.resolved.prior[HK_SYNC_VDM] == 0);

   /* Merging a pre-graphics CDM stream that carries a geometry heap slot into
    * a preceding compute stream preserves the heap slot and slot pointer. */
   struct hk_cmd_buffer *hc = new_cmd();
   struct hk_cs *api_cs = add(hc, true);
   struct hk_cs *pre_cs = add(hc, true);
   pre_cs->sync.heap_slot = 3;
   hc->sync.last_heap_slot[2][HK_SYNC_CDM] = pre_cs;
   hk_sync_merge(hc, api_cs, pre_cs);
   list_del(&pre_cs->node);
   T("merged pre-graphics stream preserves heap_slot and last_heap_slot",
     api_cs->sync.heap_slot == 3 &&
        hc->sync.last_heap_slot[2][HK_SYNC_CDM] == api_cs);
}

static void
test_timestamp_carrier_with_lowered_wait(void)
{
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *cmd = new_cmd();
   struct hk_cs *render = add(cmd, false);
   struct hk_cmd_buffer *cmds[] = {cmd};
   q->sync.submitted[HK_SYNC_VDM] = 14;
   q->sync.submitted[HK_SYNC_CDM] = 17;
   q->sync.wait_floor[HK_SYNC_VDM] = 10;
   q->sync.wait_floor[HK_SYNC_CDM] = 12;

   T("timestamp carrier permits lowering on the original exact queue",
     hk_queue_submit_can_lower_gpu_waits(true, true, false, false));
   T("legacy queues, segmented submits, queue replacement and SSTT flushes "
     "retain their kernel waits",
     !hk_queue_submit_can_lower_gpu_waits(false, true, false, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, false, false, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, true, true, false) &&
     !hk_queue_submit_can_lower_gpu_waits(true, true, false, true));
   T("timestamp carrier resolves without a kernel input wait",
     hk_sync_resolve_submit(q, cmds, 1, true, false, 0, NULL));
   T("both halves of the render follow the carrier",
     render->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
     render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);
   T("both halves retain the lowered render floor",
     render->sync.resolved.prior[HK_SYNC_VDM] == 10 &&
     render->sync.resolved.prior_ta[HK_SYNC_VDM] == 10);
}

static void
test_chain_first_skips_empty_buffers(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      struct hk_queue *q = new_queue(exact);
      struct hk_cmd_buffer *empty = new_cmd();
      struct hk_cmd_buffer *a = new_cmd();
      struct hk_cmd_buffer *b = new_cmd();
      struct hk_cs *compute = add(a, true);
      struct hk_cs *render = add(b, false);
      struct hk_cmd_buffer *ecr[] = {empty, a, b};
      T("chain [empty, compute, render]",
        hk_sync_resolve_submit(q, ecr, 3, false, true, 0, NULL));
      T("chain first command has no barrier",
        compute->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      T("chain no barrier on VDM before any render",
        render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("chain render follows the first compute",
        render->sync.resolved.barrier[HK_SYNC_CDM] == 1);
      T("chain vertex half matches",
        render->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier_ta[HK_SYNC_CDM] == 1);

      q = new_queue(exact);
      empty = new_cmd();
      a = new_cmd();
      b = new_cmd();
      render = add(a, false);
      compute = add(b, true);
      struct hk_cmd_buffer *erc[] = {empty, a, b};
      T("chain [empty, render, compute]",
        hk_sync_resolve_submit(q, erc, 3, false, true, 0, NULL));
      T("chain no barrier on CDM before any compute",
        compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           compute->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);

      /* Unchanged when the first command buffer has work. */
      q = new_queue(exact);
      a = new_cmd();
      b = new_cmd();
      compute = add(a, true);
      render = add(b, false);
      struct hk_cmd_buffer *cr[] = {a, b};
      T("chain [compute, render]",
        hk_sync_resolve_submit(q, cr, 2, false, true, 0, NULL));
      T("chain [compute, render] render follows compute",
        compute->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           render->sync.resolved.barrier[HK_SYNC_CDM] == 1);

      /* No command at all: nothing to chain. */
      q = new_queue(exact);
      struct hk_cmd_buffer *ee[] = {new_cmd(), new_cmd()};
      T("chain without commands",
        hk_sync_resolve_submit(q, ee, 2, false, true, 0, NULL) &&
           q->sync.submitted[HK_SYNC_VDM] == 0 &&
           q->sync.submitted[HK_SYNC_CDM] == 0);
   }
}

/* One simultaneous-use recording twice in a submission, {a, b, a}: each
 * occurrence resolves at its own position, so every stream waits on the one
 * just before it and never on itself or a later command. */
static void
test_repeated_recording(void)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      struct hk_queue *q = new_queue(mode & 1);
      struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
      for (unsigned i = 0; i < 4; ++i) {
         hk_sync_barrier(i < 2 ? a : b, HK_SYNC_ALL, HK_SYNC_ALL);
         add(i < 2 ? a : b, true);
      }
      a->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      hk_sync_assign_submit_slots(a);
      struct hk_cmd_buffer *cmds[] = {a, b, a};
      struct hk_sync_resolved out[6];
      T("repeated recording submission",
        hk_sync_resolve_submit(q, cmds, 3, false, mode & 2, 0, out));
      bool ordered = true;
      for (unsigned i = 0; i < 6; ++i) {
         ordered &= out[i].barrier[HK_SYNC_CDM] ==
                       (i ? i : DRM_ASAHI_BARRIER_NONE) &&
                    out[i].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                    !out[i].prior[HK_SYNC_CDM] && !out[i].prior[HK_SYNC_VDM];
      }
      T("repeated recording waits on the previous occurrence", ordered);
      T("repeated recording ordinals",
        !(mode & 1) || q->sync.submitted[HK_SYNC_CDM] == 6);
   }
}

/* The same recording can have a different compute prefix on each queue. */
static void
test_simultaneous_recording(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   cmd->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct hk_cs *producer = add(cmd, true);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *consumer = add(cmd, false);
   hk_sync_assign_submit_slots(cmd);

   unsigned char producer_sync[sizeof(producer->sync)];
   unsigned char consumer_sync[sizeof(consumer->sync)];
   memcpy(producer_sync, &producer->sync, sizeof(producer_sync));
   memcpy(consumer_sync, &consumer->sync, sizeof(consumer_sync));

   struct hk_queue *q1 = new_queue(true), *q2 = new_queue(true);
   struct hk_cmd_buffer *cmds[] = {cmd};
   struct hk_sync_resolved first[2], second[2];
   T("two queues resolve the same simultaneous-use recording",
     hk_sync_resolve_submit(q1, cmds, 1, false, false, 0, first) &&
     hk_sync_resolve_submit(q2, cmds, 1, true, false, 0, second));
   T("each queue reads its own positions and prefixes",
     first[0].index == 1 && first[1].barrier[HK_SYNC_CDM] == 1 &&
     second[0].index == 2 && second[1].barrier[HK_SYNC_CDM] == 2);
   T("simultaneous-use recording retains its full sync state",
     memcmp(producer_sync, &producer->sync, sizeof(producer_sync)) == 0 &&
     memcmp(consumer_sync, &consumer->sync, sizeof(consumer_sync)) == 0);
}

/* Native ray tracing sends the extended compute command, which only a
 * kernel advertising both the exact-prior layout and ray query state parses.
 * Anything less keeps ray tracing off. */
static void
test_rt_kernel_gate(void)
{
   struct agx_device *dev = test_alloc(sizeof(*dev));
   dev->chip = AGX_CHIP_G17P;
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                          DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt on with exact prior and ray query", hk_g17p_rt_enabled(dev));
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   T("rt off without ray query", !hk_g17p_rt_enabled(dev));
   dev->params.features = DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt off without exact prior", !hk_g17p_rt_enabled(dev));
   dev->params.features = 0;
   T("rt off on a kernel without either", !hk_g17p_rt_enabled(dev));
   dev->chip = AGX_CHIP_G13G;
   dev->params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                          DRM_ASAHI_FEATURE_RENDER_RAY_QUERY;
   T("rt off outside G17P", !hk_g17p_rt_enabled(dev));
}

/* Exercise the production payload helper against upstream's prefix contract.
 * A packet is private to an occurrence, even when its hk_cs is shared. */
static void
check_classic_packet(struct hk_cs *cs, const unsigned prefix[2],
                      const uint64_t base[2], bool exact)
{
   struct drm_asahi_cmd_header packet = agx_cmd_header(
      cs->type == HK_CS_CDM, cs->sync.resolved.barrier[0], cs->sync.resolved.barrier[1]);
   uint64_t prior[2] = {cs->sync.resolved.prior[0], cs->sync.resolved.prior[1]};
   T("classic payload prefix", hk_drm_serialize_prefix(
        &packet, prior, prefix[0], prefix[1], base, exact));
   const unsigned barriers[2] = {packet.vdm_barrier, packet.cdm_barrier};
   for (unsigned sq = 0; sq < 2; ++sq) {
      bool historical = exact && prefix[sq] == 0;
      T("classic upstream prefix", barriers[sq] ==
         (historical ? DRM_ASAHI_BARRIER_NONE : prefix[sq]));
      T("classic prior ordinal", prior[sq] == (historical ? base[sq] : 0));
   }
}

static void
test_classic_submission_order(void)
{
   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned groups = 1; groups <= 4; groups *= 2) {
         for (unsigned mix = 0; mix < 16; ++mix) {
            struct hk_queue *q = new_queue(exact);
            q->sync.serialize = true;
            q->sync.submitted[0] = 7;
            q->sync.submitted[1] = 11;
            struct hk_cmd_buffer *cmds[4];
            struct hk_cs *streams[4];
            for (unsigned i = 0; i < groups; ++i)
               cmds[i] = new_cmd();
            for (unsigned i = 0; i < 4; ++i)
               streams[i] = add(cmds[i * groups / 4], mix & (1u << i));
            T("classic mixed submission", hk_sync_resolve_submit(
                 q, cmds, groups, false, false, 0, NULL));
            unsigned prefix[2] = {0, 0};
            const uint64_t base[2] = {7, 11};
            for (unsigned i = 0; i < 4; ++i) {
               check_classic_packet(streams[i], prefix, base, exact);
               prefix[hk_sync_sq(streams[i])]++;
            }
            struct hk_cmd_buffer *next = new_cmd();
            struct hk_cs *read = add(next, true);
            const uint64_t next_base[2] = {7 + prefix[0], 11 + prefix[1]};
            const unsigned zero[2] = {0, 0};
            T("classic later read submission", submit(q, next));
            check_classic_packet(read, zero, next_base, exact);
         }
      }

      /* NONE event set/reset reuses one simultaneous-use recording in two
       * merged VkSubmitInfo2 entries. Include empty buffers and graphics too. */
      struct hk_queue *q = new_queue(exact);
      q->sync.serialize = true;
      q->sync.submitted[0] = 7;
      q->sync.submitted[1] = 11;
      struct hk_cmd_buffer *empty = new_cmd(), *event = new_cmd();
      struct hk_cmd_buffer *draw = new_cmd();
      add(event, true);
      add(draw, false);
      struct hk_cmd_buffer *cmds[] = {empty, event, event, draw, event};
      T("classic repeated recording", hk_sync_resolve_submit(
           q, cmds, 5, false, false, 0, NULL));
      unsigned prefix[2] = {0, 0};
      const uint64_t base[2] = {7, 11};
      for (unsigned i = 0; i < 5; ++i) {
         list_for_each_entry(struct hk_cs, cs, &cmds[i]->control_streams, node) {
            check_classic_packet(cs, prefix, base, exact);
            prefix[hk_sync_sq(cs)]++;
         }
      }
      T("classic repeated ordinals", !exact ||
         (q->sync.submitted[0] == 8 && q->sync.submitted[1] == 14));
   }

   struct drm_asahi_cmd_header packet = agx_cmd_header(true, 0, 0);
   struct drm_asahi_cmd_header saved = packet;
   uint64_t prior[2] = {3, 5}, base[2] = {7, 11};
   T("classic prefix overflow rejected", !hk_drm_serialize_prefix(
        &packet, prior, DRM_ASAHI_BARRIER_NONE, 0, base, true));
   T("classic prefix overflow no mutation", !memcmp(&packet, &saved,
      sizeof(packet)) && prior[0] == 3 && prior[1] == 5);

   /* Native independent streams keep their original graph policy. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *cmd = new_cmd();
   add(cmd, false);
   struct hk_cs *compute = add(cmd, true);
   T("native independent submission", submit(q, cmd));
   T("native remains unordered", compute->sync.resolved.barrier[0] ==
      DRM_ASAHI_BARRIER_NONE && compute->sync.resolved.prior[0] == 0);
}

static void
test_barrier_chains_without_work(void)
{
   struct hk_cmd_buffer *cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   struct hk_cs *copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *draw = add(cmd, false);
   T("transfer-compute-graphics chain retains transfer source",
     draw->sync.dep[HK_SYNC_CDM].cut == copy);
   T("transfer-compute-graphics chain reaches vertex work",
     draw->sync.dep_ta[HK_SYNC_CDM].cut == copy);

   cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_COMPUTE);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
   draw = add(cmd, false);
   T("disjoint barrier scopes do not serialize unrelated graphics",
     draw->sync.dep[HK_SYNC_CDM].cut == NULL);

   cmd = new_cmd();
   cmd->sync.kind_override = HK_SYNC_XFER;
   copy = add(cmd, true);
   cmd->sync.kind_override = 0;
   hk_sync_barrier(cmd, HK_SYNC_XFER, HK_SYNC_GFX_FRAG);
   hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
   struct hk_cs *compute = add(cmd, true);
   T("fragment destination chains into a later graphics source",
     compute->sync.dep[HK_SYNC_CDM].cut == copy);
}

/* Differential check of production resolution and history, including ring
 * wrap, retired points, mixed engines, empty buffers and multi-buffer fallback.
 * The two queues consume the same immutable recordings in the same order.
 */
static void
test_direct_single_footprints(void)
{
   const unsigned sizes[] = {0, 1, 2, HK_SYNC_RECENT_FOOTPRINTS + 1};
   for (unsigned exact = 0; exact < 2; ++exact) {
      for (unsigned serialized = 0; serialized < 2; ++serialized) {
         for (unsigned count = 0; count <= 2; ++count) {
            for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
               struct hk_queue *a = new_queue(exact), *b = new_queue(exact);
               a->sync.serialize = b->sync.serialize = serialized;
               a->sync.precise_tile_evictions = b->sync.precise_tile_evictions = true;
               b->sync.direct_single_footprints = true;
               struct hk_cmd_buffer *cmds[] = {new_cmd(), new_cmd()};
               struct hk_cs **streams = test_alloc(
                  sizeof(*streams) * MAX2(1, 2 * sizes[s]));
               struct hk_sync_resolved *saved = test_alloc(
                  sizeof(*saved) * MAX2(1, 2 * sizes[s]));
               unsigned n = 0;
               for (unsigned c = 0; c < count; ++c) {
                  for (unsigned p = 0; p < sizes[s]; ++p) {
                     const void *image = (void *)(uintptr_t)(0x1000 + (p % 3) * 16);
                     streams[n++] = (p & 1)
                        ? compute_clear_pass(cmds[c], image, 0, true)
                        : render_pass(cmds[c], image, 1, p % 3 == 0);
                  }
               }
               bool same = true;
               const unsigned rounds = sizes[s]
                  ? HK_SYNC_RECENT_FOOTPRINTS / sizes[s] + 3 : 3;
               for (unsigned r = 0; r < rounds; ++r) {
                  a->drm.timeline_value = b->drm.timeline_value = r + 1;
                  const uint64_t completed = r % 4 ? 0 : r;
                  const bool flush = r % 7 == 0, chain = r % 3 == 0;
                  same &= hk_sync_resolve_submit(a, cmds, count, flush, chain, completed, NULL);
                  for (unsigned j = 0; j < n; ++j)
                     saved[j] = streams[j]->sync.resolved;
                  same &= hk_sync_resolve_submit(b, cmds, count, flush, chain, completed, NULL);
                  for (unsigned j = 0; j < n; ++j) {
                     const struct hk_sync_resolved *sync =
                        &streams[j]->sync.resolved;
                     same &= saved[j].index == sync->index &&
                             saved[j].ta_split == sync->ta_split;
                     for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
                        same &= saved[j].barrier[sq] == sync->barrier[sq] &&
                                saved[j].prior[sq] == sync->prior[sq] &&
                                saved[j].barrier_ta[sq] == sync->barrier_ta[sq] &&
                                saved[j].prior_ta[sq] == sync->prior_ta[sq];
                     }
                  }
                  same &= a->sync.recent_count == b->sync.recent_count &&
                          a->sync.recent_next == b->sync.recent_next &&
                          a->sync.recent_max == b->sync.recent_max &&
                          a->sync.evicted == b->sync.evicted &&
                          a->sync.last_preserve == b->sync.last_preserve &&
                          a->sync.evicted_preserve == b->sync.evicted_preserve;
                  same &= memcmp(a->sync.ever, b->sync.ever, sizeof(a->sync.ever)) == 0 &&
                          memcmp(a->sync.tail, b->sync.tail, sizeof(a->sync.tail)) == 0 &&
                          memcmp(a->sync.last_absolute, b->sync.last_absolute,
                                 sizeof(a->sync.last_absolute)) == 0 &&
                          memcmp(a->sync.submitted, b->sync.submitted,
                                 sizeof(a->sync.submitted)) == 0;
                  for (unsigned j = 0; j < a->sync.recent_count; ++j) {
                     const struct hk_sync_recent *x = &a->sync.recent[j], *y = &b->sync.recent[j];
                     same &= x->point == y->point && x->sq == y->sq &&
                             x->fp.image == y->fp.image && x->fp.level == y->fp.level &&
                             x->fp.preserve == y->fp.preserve &&
                             x->fp.layer0 == y->fp.layer0 && x->fp.layer1 == y->fp.layer1 &&
                             x->fp.cx0 == y->fp.cx0 && x->fp.cx1 == y->fp.cx1 &&
                             x->fp.cy0 == y->fp.cy0 && x->fp.cy1 == y->fp.cy1;
                  }
               }
               T("direct single-buffer footprint resolution/history matches", same);
            }
         }
      }
   }
}

/* A dependency into DRAW_INDIRECT names every logically later graphics stage
 * too (Vulkan 1.4, 7.1.2), so a render of direct draws waits for the compute
 * work in its vertex half as in its fragment half. The same dependency
 * recorded by an acceleration-structure build between its own dispatches
 * orders only the build's compute work; the application's dependency on the
 * build still orders later renders. */
static void
test_draw_indirect_scope(void)
{
   const uint8_t src = hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   const uint8_t dst = hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
   T("DRAW_INDIRECT names graphics and compute work",
     (dst & HK_SYNC_GFX) && (dst & HK_SYNC_COMPUTE));

   for (unsigned build = 0; build < 2; ++build) {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *comp = add(cmd, true);
      cmd->sync.as_build = build;
      hk_sync_barrier(cmd, src, dst);
      struct hk_cs *next = add(cmd, true);
      cmd->sync.as_build = false;

      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *gfx = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("the dependency orders the next dispatch",
        next->sync.dep[HK_SYNC_CDM].cut == comp);
      if (!build) {
         T("a render of direct draws waits in its vertex half",
           gfx->sync.dep_ta[HK_SYNC_CDM].cut &&
              gfx->sync.dep_ta[HK_SYNC_CDM].cut->sync.seq >= comp->sync.seq);
         T("and in its fragment half",
           gfx->sync.dep[HK_SYNC_CDM].cut &&
              gfx->sync.dep[HK_SYNC_CDM].cut->sync.seq >= comp->sync.seq);
      } else {
         T("a build's own dependency leaves the render unordered",
           gfx->sync.dep_ta[HK_SYNC_CDM].cut == NULL &&
              gfx->sync.dep[HK_SYNC_CDM].cut == NULL);
      }

      /* The application's dependency after the build. */
      hk_sync_barrier(cmd, src, dst);
      hk_sync_begin_rendering(cmd, false);
      struct hk_cs *later = add(cmd, false);
      hk_sync_end_rendering(cmd, false);
      T("an application dependency after the build orders later renders",
        later->sync.dep_ta[HK_SYNC_CDM].cut == next &&
           later->sync.dep[HK_SYNC_CDM].cut == next);
   }
}

/* U1/U2: single-die AGX3 chips (native AGX3B and single-die M5) keep
 * compute streams split so later barriers do not retroactively stall earlier
 * compute behind a render or delay a graphics consumer behind independent
 * post-barrier compute, while pure compute ALL->ALL chains stay coalesced. */
static void
test_cdm_overlap_splits(void)
{
   unsigned tested = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(end_stamp_chips); ++i) {
      const enum agx_chip chip = end_stamp_chips[i];
      if (!agx_chip_is_agx3_single_die(chip))
         continue;
      tested++;

      /* U1 same-CB: R1 -> C1(indep) -> barrier(GFX->COMPUTE) -> C2 */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
         hk_sync_check_cs(cmd);
         T("U1 same-CB closes C1 before render-dependent C2",
           cmd->current_cs.cs == NULL);
         T("U1 same-CB C1 keeps no VDM wait",
           c1->sync.dep[HK_SYNC_VDM].cut == NULL &&
           c1->sync.dep[HK_SYNC_VDM].prior == 0);
         struct hk_cs *c2 = add(cmd, true);
         c2->stats.cmds = 1;
         T("U1 same-CB C2 waits for R1", c2->sync.dep[HK_SYNC_VDM].cut == r1);
         T("U1 same-CB merge_delays preserves split",
           hk_sync_merge_delays(cmd, c1, c2));
         T("U1 same-CB resolves", submit(q, cmd));
         T("U1 same-CB C1 has no VDM barrier, C2 waits for R1",
           c1->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           c1->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
           c2->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      }

      /* U1 cross-CB prior: CB1(R1), CB2(C1 -> barrier(GFX->COMPUTE) -> C2) */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cb1 = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cb1, false);
         r1->stats.cmds = 1;
         T("U1 cross-CB CB1 resolves", submit(q, cb1));

         struct hk_cmd_buffer *cb2 = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cb2, true);
         cb2->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cb2, HK_SYNC_GFX, HK_SYNC_COMPUTE);
         hk_sync_check_cs(cb2);
         T("U1 cross-CB closes C1 before prior-VDM-dependent C2",
           cb2->current_cs.cs == NULL);
         T("U1 cross-CB C1 keeps no prior VDM wait",
           c1->sync.dep[HK_SYNC_VDM].prior == 0);
         struct hk_cs *c2 = add(cb2, true);
         c2->stats.cmds = 1;
         T("U1 cross-CB C2 carries prior VDM wait",
           c2->sync.dep[HK_SYNC_VDM].prior != 0);
         T("U1 cross-CB merge_delays preserves split",
           hk_sync_merge_delays(cb2, c1, c2));
         T("U1 cross-CB CB2 resolves", submit(q, cb2));
         T("U1 cross-CB C1 prior_vdm=0, C2 prior_vdm=1",
           c1->sync.resolved.prior[HK_SYNC_VDM] == 0 &&
           c2->sync.resolved.prior[HK_SYNC_VDM] == 1);
      }

      /* U2 same-CB: C1 -> barrier(COMPUTE->GFX) -> C2(indep) -> R1 */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cmd);
         T("U2 same-CB closes C1 after COMPUTE->GFX barrier",
           cmd->current_cs.cs == NULL);
         struct hk_cs *c2 = add(cmd, true);
         cmd->current_cs.cs = c2;
         c2->stats.cmds = 1;
         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         T("U2 same-CB R1 waits on C1 not C2",
           r1->sync.dep[HK_SYNC_CDM].cut == c1);
         T("U2 same-CB merge_delays preserves C1/C2 split",
           hk_sync_merge_delays(cmd, c1, c2));
         T("U2 same-CB resolves", submit(q, cmd));
         T("U2 same-CB R1 barrier_cdm=1 while C2 index=2",
           r1->sync.resolved.barrier[HK_SYNC_CDM] == 1 && c2->sync.resolved.index == 2);
      }

      /* U2 cross-CB: CB1(C1 -> barrier(COMPUTE->GFX) -> C2), CB2(R1) */
      {
         struct hk_queue *q = new_queue(true);
         struct hk_cmd_buffer *cb1 = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cb1, true);
         cb1->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cb1, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cb1);
         T("U2 cross-CB closes C1", cb1->current_cs.cs == NULL);
         struct hk_cs *c2 = add(cb1, true);
         c2->stats.cmds = 1;
         T("U2 cross-CB merge_delays preserves C1/C2 split for tail GFX req",
           hk_sync_merge_delays(cb1, c1, c2));
         T("U2 cross-CB CB1 resolves", submit(q, cb1));

         struct hk_cmd_buffer *cb2 = timestamp_cmd(chip, true);
         struct hk_cs *r1 = add(cb2, false);
         r1->stats.cmds = 1;
         T("U2 cross-CB CB2 resolves", submit(q, cb2));
         T("U2 cross-CB R1 prior_cdm=1 (C1) not 2 (C2)",
           r1->sync.resolved.prior[HK_SYNC_CDM] == 1 && q->sync.submitted[HK_SYNC_CDM] == 2);
      }

      /* Pure compute chain with ALL_COMMANDS -> ALL_COMMANDS must NOT split C1
       * when no render stream waits on C1 (preserves stream coalescing & CDM
       * multi-CB packing). Once an actual render waits on C1, later compute
       * still splits so the render does not wait on it. */
      {
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_ALL, HK_SYNC_ALL);
         hk_sync_check_cs(cmd);
         T("ALL->ALL pure compute chain keeps C1 open (no spurious CDM split)",
           cmd->current_cs.cs == c1);

         struct hk_cs *r1 = add(cmd, false);
         r1->stats.cmds = 1;
         hk_sync_check_cs(cmd);
         T("ALL->ALL followed by actual render R1 still splits C1 before later compute",
           cmd->current_cs.cs == NULL);
      }

      /* U2 re-merge: C1 -> bar(C->G) -> C2 -> bar(C->G) allows merging C1+C2 */
      {
         struct hk_cmd_buffer *cmd = timestamp_cmd(chip, true);
         struct hk_cs *c1 = add(cmd, true);
         cmd->current_cs.cs = c1;
         c1->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         hk_sync_check_cs(cmd);
         struct hk_cs *c2 = add(cmd, true);
         cmd->current_cs.cs = c2;
         c2->stats.cmds = 1;
         hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
         T("U2 later COMPUTE->GFX barrier lets C1 and C2 merge",
           !hk_sync_merge_delays(cmd, c1, c2));
      }
   }

   T("at least one chip tests CDM overlap splits", tested > 0);

   /* Multi-die G17D does not enable compute overlap splits. */
   const enum agx_chip excluded[] = {AGX_CHIP_G17D};
   for (unsigned i = 0; i < ARRAY_SIZE(excluded); ++i) {
      struct hk_cmd_buffer *cmd = timestamp_cmd(excluded[i], true);
      struct hk_cs *c1 = add(cmd, true);
      cmd->current_cs.cs = c1;
      c1->stats.cmds = 1;
      hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      hk_sync_check_cs(cmd);
      T("multi-die G17D keeps C1 open (no extra CDM split)",
        cmd->current_cs.cs == c1);
   }
}

/* A compute barrier recorded while a compute stream is open names that stream
 * as its compute cut, and the cut covers every compute stream before it too.
 * Work after the barrier may go into the open stream only if the stream
 * already waits for the stream before it: the kernel may run earlier compute
 * streams of the queue on other firmware channels
 * (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL). */
static void
test_compute_self_cut(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17C,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      for (unsigned exact = 0; exact < 2; ++exact) {
         /* Dispatch A in c1, which a timestamp or a render pass ended, then
          * unrelated dispatch X' in c2, a compute barrier, and dispatch B. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut: c2 does not wait for c1",
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: the barrier ends c2", cmd->current_cs.cs == NULL);
            T("self cut: c2 keeps its own waits",
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
            struct hk_cs *c3 = add(cmd, true);
            c3->stats.cmds = 1;
            T("self cut: B waits for c2 and the streams before it",
              c3->sync.dep[HK_SYNC_CDM].cut == c2);
            T("self cut: resolves", submit(new_queue(exact), cmd));
            T("self cut: B's barrier names c2",
              c2->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
              c3->sync.resolved.barrier[HK_SYNC_CDM] == c2->sync.resolved.index);
         }

         /* c2 already waits for c1: B goes into c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: a stream waiting for the one before it stays open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
         }

         /* The first compute stream has nothing before it. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            cmd->current_cs.cs = c1;
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: the first compute stream stays open",
              cmd->current_cs.cs == c1);
         }

         /* Compute, a barrier to graphics, a render, a barrier back to
          * compute: the barriers chain, so c2 waits for c1 and B goes into
          * c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            cmd->current_cs.cs = c1;
            c1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
            hk_sync_check_cs(cmd);
            cmd->current_cs.cs = NULL;
            struct hk_cs *r1 = add(cmd, false);
            r1->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_COMPUTE);
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut after a render: c2 waits for r1 and c1",
              c2->sync.dep[HK_SYNC_VDM].cut == r1 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut after a render: c2 stays open",
              cmd->current_cs.cs == c2);
         }

         /* A command that needs a stream after the barrier
          * (hk_sync_get_cs_after()): c2 ends. The fixture records into an
          * errored command buffer, which opens no new stream. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            struct hk_sync_dep none[HK_SYNC_NUM_SQ] = {0};
            hk_sync_get_cs_after(cmd, none);
            T("self cut: a command after the barrier ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* A pinned stream cannot end: it waits for c1 instead. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->sync.pin_cs = true;
            struct hk_sync_dep none[HK_SYNC_NUM_SQ] = {0};
            T("self cut: a pinned stream is kept",
              hk_sync_get_cs_after(cmd, none) == c2);
            T("self cut: a pinned stream waits for the stream before it",
              c2->sync.dep[HK_SYNC_CDM].cut == c1);
         }

         /* A host-availability flush with c2 open. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c1 = add(cmd, true);
            c1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            const VkMemoryBarrier2 host = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
               .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            };
            const VkDependencyInfo info = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &host,
            };
            /* Recorded into c2, or deferred to the end of the submission
             * where it follows every stream. */
            struct hk_cs *flush = hk_sync_host_flush(cmd, &info);
            T("self cut: a host flush in c2 makes c2 wait for c1",
              flush == c2 ? c2->sync.dep[HK_SYNC_CDM].cut == c1
                          : !flush && (cmd->sync.host_flush_kinds &
                                       HK_SYNC_COMPUTE));
         }

         /* A pure query-memory predecessor (HK_SYNC_STAMP or HK_SYNC_QRESET)
          * is never named by an application barrier: c2 stays open across a
          * compute barrier when no earlier HK_SYNC_ALL compute stream sits
          * behind it. */
         const uint8_t non_app[] = {HK_SYNC_STAMP, HK_SYNC_QRESET};
         for (unsigned k = 0; k < ARRAY_SIZE(non_app); ++k) {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = non_app[k];
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: pure query-memory predecessor keeps c2 open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* An earlier unwaited application compute stream behind a pure
          * HK_SYNC_STAMP stream still forces c2 to end across a barrier. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c0 = add(cmd, true);
            c0->stats.cmds = 1;
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s1 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: unwaited compute behind stamp stream still ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }

         /* Once c2 already waits for the earlier application compute stream
          * c0, an intervening pure HK_SYNC_STAMP stream s1 does not split c2
          * across a compute barrier. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            struct hk_cs *c0 = add(cmd, true);
            c0->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s1 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s1->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            T("self cut: c2 waits on c0 and skips intervening stamp stream",
              c2->sync.dep[HK_SYNC_CDM].cut == c0);
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            hk_sync_check_cs(cmd);
            T("self cut: intervening stamp stream keeps waited c2 open",
              cmd->current_cs.cs == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == c0);
         }

         /* A query/event caller through hk_sync_get_cs_after() with a
          * dependency on an earlier HK_SYNC_STAMP stream must still end c2
          * (or make a pinned c2 wait on the stamp stream) when a compute
          * barrier produced a self cut at c2. */
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_sync_dep qdep[HK_SYNC_NUM_SQ];
            hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, c2, qdep);
            cmd->vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
            hk_sync_get_cs_after(cmd, qdep);
            T("self cut: query scope after stamp stream still ends c2",
              cmd->current_cs.cs == NULL &&
              c2->sync.dep[HK_SYNC_CDM].cut == NULL);
         }
         {
            struct hk_cmd_buffer *cmd = timestamp_cmd(chips[i], exact);
            cmd->sync.kind_override = HK_SYNC_STAMP;
            struct hk_cs *s0 = add(cmd, true);
            cmd->sync.kind_override = 0;
            s0->stats.cmds = 1;
            struct hk_cs *c2 = add(cmd, true);
            cmd->current_cs.cs = c2;
            c2->stats.cmds = 1;
            hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
            struct hk_sync_dep qdep[HK_SYNC_NUM_SQ];
            hk_sync_src_dep(cmd, HK_SYNC_QUERY_SCOPE, c2, qdep);
            cmd->sync.pin_cs = true;
            T("self cut: pinned query scope after stamp stream waits on s0",
              hk_sync_get_cs_after(cmd, qdep) == c2 &&
              c2->sync.dep[HK_SYNC_CDM].cut == s0);
         }
      }
   }
}

/* An end stamp on a compute command follows earlier compute commands through
 * the compute subqueue alone only while the kernel runs a queue's compute on
 * one firmware channel. */
static void
test_multi_channel_stamp(void)
{
   for (unsigned multi = 0; multi < 2; ++multi) {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *first = timestamp_cmd(AGX_CHIP_G17S, true);
      add(first, true)->stats.cmds = 1;
      T("multi-channel stamp: first submission resolves", submit(q, first));

      struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17S, true);
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (multi)
         dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      struct hk_cs *c1 = add(cmd, true);
      c1->stats.cmds = 1;
      struct hk_cs *c2 = add(cmd, true);
      cmd->current_cs.cs = c2;
      c2->stats.cmds = 1;
      end_timestamp(cmd, 0);
      T("multi-channel stamp: the stamp ends c2",
        c2->timestamp.end.handle == 1 && !cmd->current_cs.cs);
      T("multi-channel stamp: c2 waits for c1 only with several channels",
        multi ? c2->sync.dep[HK_SYNC_CDM].cut == c1
              : c2->sync.dep[HK_SYNC_CDM].cut == NULL);
      T("multi-channel stamp: resolves", submit(q, cmd));
      T("multi-channel stamp: c2 waits for the compute prefix through c1 "
        "only with several channels",
        multi ? c2->sync.resolved.barrier[HK_SYNC_CDM] == c1->sync.resolved.index
              : c2->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
                   c2->sync.resolved.prior[HK_SYNC_CDM] == 0);

      /* The stamp on the first compute command of a submission waits for
       * the earlier submission's compute only with several channels. */
      struct hk_cmd_buffer *next = timestamp_cmd(AGX_CHIP_G17S, true);
      if (multi)
         hk_cmd_buffer_device(next)->dev.params.features |=
            DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL;
      struct hk_cs *timed = add(next, true);
      next->current_cs.cs = timed;
      timed->stats.cmds = 1;
      end_timestamp(next, 1);
      T("multi-channel stamp: next submission resolves", submit(q, next));
      T("multi-channel stamp: the first stamp of a submission waits for the "
        "earlier one only with several channels",
        timed->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        (multi ? timed->sync.resolved.prior[HK_SYNC_CDM] != 0
               : timed->sync.resolved.prior[HK_SYNC_CDM] == 0));
   }
}

static void
test_retired_history(void)
{
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *compute = new_cmd();
   struct hk_cmd_buffer *render = new_cmd();
   add(compute, true);
   add(render, false);
   struct hk_cmd_buffer *empty = new_cmd();

   for (unsigned i = 1; i <= 2 * HK_SYNC_RETIRED_RING; ++i) {
      q->drm.timeline_value = i;
      struct hk_cmd_buffer *cb = (i & 1) ? compute : render;
      T("record a mixed-engine submission",
        hk_sync_resolve_submit(q, &cb, 1, false, false, 0, NULL));
   }
   uint64_t point = HK_SYNC_RETIRED_RING;
   T("an evicted point cannot credit a newer submission",
     hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
     q->sync.retired_ord[HK_SYNC_VDM] == 0 &&
     q->sync.retired_ord[HK_SYNC_CDM] == 0);
   for (unsigned i = 1; i <= HK_SYNC_RETIRED_RING; ++i) {
      ++point;
      T("consume only the completed prefix across wrap",
        hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
        q->sync.retired_ord[HK_SYNC_VDM] == point / 2 &&
        q->sync.retired_ord[HK_SYNC_CDM] == (point + 1) / 2 &&
        q->sync.retired_count == HK_SYNC_RETIRED_RING - i);
   }

   q->drm.timeline_value = point + 3;
   T("record higher point", hk_sync_resolve_submit(q, &render, 1, false, false, point, NULL));
   q->drm.timeline_value = point;
   T("record earlier point after completion check",
     hk_sync_resolve_submit(q, &compute, 1, false, false, point, NULL));
   T("repeated completion check sees the cumulative ordinals at the inserted point",
     hk_sync_resolve_submit(q, &empty, 1, false, false, point, NULL) &&
     q->sync.retired_ord[HK_SYNC_VDM] == point / 2 + 1 &&
     q->sync.retired_ord[HK_SYNC_CDM] == point / 2 + 1 &&
     q->sync.retired_count == 0);
}

static void
test_m5_as_update_barrier(void)
{
   struct hk_cmd_buffer *cmd = timestamp_cmd(AGX_CHIP_G17C, true);
   struct hk_cs *deform = add(cmd, true);
   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *grid = add(cmd, true);

   const VkDependencyInfo *dep = hk_m5_update_barrier_info();
   uint8_t src, dst;
   hk_sync_dependency_kinds(dep, false, &src, &dst);
   T("M5 refit grid publication is a compute-only memory dependency",
     src == HK_SYNC_COMPUTE && dst == HK_SYNC_COMPUTE &&
        dep->pMemoryBarriers[0].srcAccessMask == VK_ACCESS_2_SHADER_WRITE_BIT &&
        (dep->pMemoryBarriers[0].dstAccessMask & VK_ACCESS_2_SHADER_READ_BIT));
   hk_sync_barrier(cmd, src, dst);
   struct hk_cs *refit = add(cmd, true);
   T("M5 indirect refit waits for its grid",
     refit->sync.dep[HK_SYNC_CDM].cut == grid);

   hk_sync_barrier(cmd, HK_SYNC_COMPUTE, HK_SYNC_GFX_FRAG);
   hk_sync_begin_rendering(cmd, false);
   struct hk_cs *gfx = add(cmd, false);
   hk_sync_end_rendering(cmd, false);
   T("M5 refit leaves tiling waiting only for deformation",
     gfx->sync.dep_ta[HK_SYNC_CDM].cut == deform &&
        gfx->sync.dep[HK_SYNC_CDM].cut == refit);
   T("M5 refit preserves the resolved tiling split",
     submit(new_queue(true), cmd) && gfx->sync.resolved.ta_split);
}


int
main(void)
{
   test_context = ralloc_context(NULL);
   test_classic_submission_order();
   if (!test_context)
      return EXIT_FAILURE;
   test_submit_stream_count();
   test_retired_history();
   test_precise_tile_evictions();
   test_direct_single_footprints();
   test_xfer_write_order();
   test_xfer_bounds_and_fast_reject();
   test_draw_indirect_scope();
   test_m5_as_update_barrier();
   test_barrier_chains_without_work();
   test_multiview_layer_preservation();
   test_compute_clear_layer_preservation();
   test_compute_clear_complete_writes();
   test_compute_clear_fill_streams();
   test_compute_clear_fill_layers();
   test_deferred_clear_fill();
   test_resume_after_compute_clear();
   test_loaded_color_preservation();
   test_history_tile_hazard_split();
   test_load_hazard_frag();
   test_pass_software_graphics_dependencies();
   test_image_barrier_vertex_class();
   test_discard_transition();
   test_discard_transition_carry();
   test_g17p_vertex_after_memory_writers();
   test_g17p_tiling_order();
   test_sibling_prefix();
   test_chain_first_skips_empty_buffers();
   test_timestamp_carrier_with_lowered_wait();
   test_repeated_recording();
   test_simultaneous_recording();
   test_rt_kernel_gate();
   test_timestamp_execution_scopes();
   test_timestamp_reused_compute();
   test_timestamp_top_in_pass();
   test_timestamp_leading_top();
   test_stamp_kind_isolation();
   test_cdm_overlap_splits();
   test_compute_self_cut();
   test_multi_channel_stamp();
   {
      /* A submission longer than the 16-bit barrier field: a wait on a
       * command past it is named by its ordinal (that command went in an
       * earlier ioctl). vkd3d-proton's test_resolve_image_exhaustive_descriptors
       * records 65536 resolves in one command list. */
      struct hk_queue *lq = new_queue(true);
      struct hk_cmd_buffer *lc = new_cmd();
      const unsigned n = 70000;
      for (unsigned k = 0; k < n; ++k)
         add(lc, true);
      hk_sync_barrier(lc, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      struct hk_cs *g = add(lc, false);
      T("long submission resolves", submit(lq, lc));
      T("far wait becomes an ordinal",
        g->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE && g->sync.resolved.prior[1] == n);
   }

   /* Each matching destination retains the exact old source prefix, including
    * reuse of a recording and independent physical destinations on the queue. */
   struct hk_queue *q = new_queue(true);
   struct hk_cmd_buffer *a = new_cmd(), *b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cs *d = add(b, false);
   T("first submit", submit(q, a));
   T("later graphics submit", submit(q, b));
   T("exact old compute prefix",
     d->sync.resolved.prior[1] == 1 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   struct hk_cmd_buffer *c = new_cmd();
   struct hk_cs *i = add(c, true);
   T("unrelated compute submit", submit(q, c));
   T("unrelated compute no graphics dependency",
     i->sync.resolved.prior[0] == 0 && i->sync.resolved.barrier[0] == DRM_ASAHI_BARRIER_NONE);
   T("repeat recorded graphics", submit(q, b));
   T("repeat still names original1 not newer2",
     d->sync.resolved.prior[1] == 1 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   c = new_cmd();
   add(c, true);
   hk_sync_barrier(c, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("new tail submit", submit(q, c));
   T("repeat after new barrier", submit(q, b));
   T("new tail names compute3", d->sync.resolved.prior[1] == 3);
   struct hk_queue *isolated = new_queue(true);
   T("other queue same CB", submit(isolated, b));
   T("queue isolation no inherited dependency",
     d->sync.resolved.prior[1] == 0 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   T("original queue same CB again", submit(q, b));
   T("no baked queue-specific prior in recording", d->sync.resolved.prior[1] == 3);
   q = new_queue(true);
   a = new_cmd();
   b = new_cmd();
   c = new_cmd();
   add(a, false);
   hk_sync_barrier(b, HK_SYNC_GFX, HK_SYNC_COMPUTE);
   d = add(c, true);
   T("barrier-only source", submit(q, a));
   T("barrier-only submit", submit(q, b));
   T("barrier-only destination", submit(q, c));
   T("barrier-only prior render1",
     d->sync.resolved.prior[0] == 1 && d->sync.resolved.barrier[0] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   a = new_cmd();
   b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   d = add(b, false);
   struct hk_cmd_buffer *pair[] = {a, b};
   T("same-submit", hk_sync_resolve_submit(q, pair, 2, false, false, 0, NULL));
   T("same-submit keeps relative1",
     d->sync.resolved.barrier[1] == 1 && d->sync.resolved.prior[1] == 0);
   q = new_queue(true);
   a = new_cmd();
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("empty source barrier", submit(q, a));
   b = new_cmd();
   d = add(b, false);
   T("empty source destination", submit(q, b));
   T("empty source no future dependency",
     d->sync.resolved.prior[1] == 0 && d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   T("synthetic SSTT only", hk_sync_resolve_submit(q, NULL, 0, true, false, 0, NULL));
   T("SSTT increments actual CDM ordinal",
     q->sync.submitted[1] == 1 && q->sync.last_absolute[1][1] == 1);
   a = new_cmd();
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   T("tail after SSTT", submit(q, a));
   b = new_cmd();
   d = add(b, false);
   T("destination after SSTT tail", submit(q, b));
   T("SSTT historical dependency1", d->sync.resolved.prior[1] == 1);
   q = new_queue(false);
   a = new_cmd();
   b = new_cmd();
   add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   d = add(b, false);
   T("legacy source", submit(q, a));
   T("legacy destination", submit(q, b));
   T("legacy unchanged no new history",
     d->sync.resolved.prior[1] == 0 && q->sync.submitted[1] == 0 &&
        d->sync.resolved.barrier[1] == DRM_ASAHI_BARRIER_NONE);
   q = new_queue(true);
   q->sync.submitted[1] = UINT64_MAX;
   a = new_cmd();
   d = add(a, true);
   d->sync.resolved.index = 73;
   T("ordinal overflow rejected", !submit(q, a));
   T("overflow no counter/stream mutation",
     q->sync.submitted[1] == UINT64_MAX && d->sync.resolved.index == 73);
   struct drm_asahi_cmd_render_with_prior r = {0};
   struct drm_asahi_cmd_header h = {.cmd_type = DRM_ASAHI_CMD_RENDER,
                                    .size = sizeof(r),
                                    .vdm_barrier = 2,
                                    .cdm_barrier = 5};
   uint64_t base[] = {10, 20};
   T("split rebase", hk_drm_rebase_prior(&h, &r, 3, 4, base, true));
   T("prior slice gets exact global12",
     h.vdm_barrier == DRM_ASAHI_BARRIER_NONE && r.prior_vdm == 12);
   T("same slice keeps relative1", h.cdm_barrier == 1 && r.prior_cdm == 0);
   h.vdm_barrier = 0;
   h.cdm_barrier = DRM_ASAHI_BARRIER_NONE;
   T("deliberate zero rebase", hk_drm_rebase_prior(&h, &r, 7, 8, base, true));
   T("deliberate zero preserved", h.vdm_barrier == 0 && r.prior_vdm == 12);
   struct drm_asahi_cmd_compute_with_prior co = {0};
   h = (struct drm_asahi_cmd_header){.cmd_type = DRM_ASAHI_CMD_COMPUTE,
                                     .size = sizeof(co),
                                     .vdm_barrier = DRM_ASAHI_BARRIER_NONE,
                                     .cdm_barrier = 1};
   T("compute split layout", hk_drm_rebase_prior(&h, &co, 0, 1, base, true));
   T("compute prior21 scs remains zero",
     co.prior_cdm == 21 && co.scs_layout == 0 &&
        h.cdm_barrier == DRM_ASAHI_BARRIER_NONE);
   h.cdm_barrier = 1;
   base[1] = UINT64_MAX;
   struct drm_asahi_cmd_header before = h;
   T("split overflow rejected",
     !hk_drm_rebase_prior(&h, &co, 0, 1, base, true));
   T("split overflow no header mutation", !memcmp(&h, &before, sizeof(h)));
   h.size = 64;
   h.cdm_barrier = 1;
   base[1] = 20;
   T("legacy split", hk_drm_rebase_prior(&h, &co, 0, 1, base, false));
   T("legacy split old zero", h.cdm_barrier == 0);

   /* CDM 65536 is last in the slice after 65472 CDMs. An absolute
    * dependency on another CDM in that slice must become local. */
   const uint64_t zero_base[2] = {0, 0};
   const unsigned slice_base = 65472;
   const uint64_t in_slice_priors[] = {65535, 65500};
   h.size = sizeof(co);
   h.vdm_barrier = DRM_ASAHI_BARRIER_NONE;
   for (unsigned i = 0; i < ARRAY_SIZE(in_slice_priors); ++i) {
      h.cdm_barrier = i == 0 ? DRM_ASAHI_BARRIER_NONE : slice_base + 10;
      co.prior_cdm = in_slice_priors[i];
      T("in-slice absolute CDM dependency rebases",
        hk_drm_rebase_prior(&h, &co, 0, slice_base, zero_base, true));
      T("in-slice absolute CDM dependency folds into local barrier",
        h.cdm_barrier == in_slice_priors[i] - slice_base &&
        co.prior_cdm == slice_base);
   }

   /* Sparse maintenance contributes exactly one hardware ordinal before app
    * streams. */
   q = new_queue(true);
   a = new_cmd();
   d = add(a, true);
   hk_sync_barrier(a, HK_SYNC_COMPUTE, HK_SYNC_GFX);
   struct hk_cmd_buffer *single[] = {a};
   T("SSTT plus application",
     hk_sync_resolve_submit(q, single, 1, true, false, 0, NULL));
   T("SSTT plus app counters", q->sync.submitted[1] == 2 &&
                                  d->sync.resolved.index == 2 &&
                                  d->sync.resolved.barrier[1] == 1);
   b = new_cmd();
   d = add(b, false);
   T("SSTT app later destination", submit(q, b));
   T("SSTT app exact prefix2", d->sync.resolved.prior[1] == 2);
   /* A later barrier-only buffer with both source kinds keeps distinct engine
    * ordinals. */
   q = new_queue(true);
   a = new_cmd();
   add(a, true);
   add(a, false);
   T("both engine sources", submit(q, a));
   b = new_cmd();
   hk_sync_barrier(b, HK_SYNC_ALL, HK_SYNC_ALL);
   T("all-kind standalone barrier", submit(q, b));
   c = new_cmd();
   d = add(c, true);
   T("all-kind destination", submit(q, c));
   T("VDM CDM order",
     d->sync.resolved.prior[HK_SYNC_VDM] == 1 && d->sync.resolved.prior[HK_SYNC_CDM] == 1);
   /* A submission past the 16-bit relative fields resolves (far waits become
    * ordinals) and the queue counts every command. */
   q = new_queue(true);
   a = new_cmd();
   for (unsigned n = 0; n < 65535; n++)
      add(a, true);
   T("relative overflow resolves", submit(q, a));
   T("relative overflow counted", q->sync.submitted[1] == 65535);
   /* Legacy packet prefixes retain all original bytes, extensions are omitted.
    */
   struct drm_asahi_cmd_render lr;
   memset(&lr, 0xa5, sizeof(lr));
   struct drm_asahi_cmd_render_with_prior er = {.legacy = lr,
                                                .prior_vdm = 17,
                                                .prior_cdm = 29};
   T("legacy render bytes", memcmp(&lr, &er, sizeof(lr)) == 0);
   struct drm_asahi_cmd_compute lc;
   memset(&lc, 0x5a, sizeof(lc));
   struct drm_asahi_cmd_compute_with_prior ec = {.legacy = lc,
                                                 .prior_vdm = 17,
                                                 .prior_cdm = 29};
   T("legacy compute bytes", memcmp(&lc, &ec, sizeof(lc)) == 0);
   /* Do not merge a later independent compute stream into an earlier compute
    * stream that a subsequent graphics pass waits on (e.g. AS build after
    * deform ahead of a G-buffer pass). */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;
      struct hk_cs *deform = add(m, true);
      deform->stats.cmds = 1;
      struct hk_cs *as_build = add(m, true);
      as_build->stats.cmds = 1;
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      render->sync.dep[HK_SYNC_CDM].cut = deform;
      T("merge delays when later render waits on earlier compute",
        hk_sync_merge_delays(m, deform, as_build));
      render->sync.dep[HK_SYNC_CDM].cut = NULL;
      render->sync.dep_ta[HK_SYNC_CDM].cut = deform;
      T("merge delays when later render TA waits on earlier compute",
        hk_sync_merge_delays(m, deform, as_build));
      render->sync.dep_ta[HK_SYNC_CDM].cut = NULL;
      T("merge allowed when later render does not wait on earlier compute",
        !hk_sync_merge_delays(m, deform, as_build));
   }
   /* Full M5 deform -> AS build -> G-buffer -> RT sequence:
    * hk_sync_end_cs_if_gfx_waits() splits the deform stream before the build
    * and cmd->sync.as_build keeps internal DRAW_INDIRECT build barriers from
    * ordering the G-buffer render pass behind the AS build. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      struct hk_cs *deform = add(m, true);
      m->current_cs.cs = deform;
      deform->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                           VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));

      hk_sync_end_cs_if_gfx_waits(m);
      T("M5 AS build splits compute stream waited on by graphics",
        m->current_cs.cs == NULL);

      const bool was_as_build = m->sync.as_build;
      m->sync.as_build = true;
      struct hk_cs *as_build = add(m, true);
      m->current_cs.cs = as_build;
      as_build->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      m->sync.as_build = was_as_build;

      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));

      hk_sync_begin_rendering(m, false);
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      hk_sync_end_rendering(m, false);

      T("G-buffer render waits on deform only, overlapping M5 AS build",
        render->sync.dep[HK_SYNC_CDM].cut == deform &&
           render->sync.dep_ta[HK_SYNC_CDM].cut == deform);
      T("merge keeps deform separate from M5 AS build",
        hk_sync_merge_delays(m, deform, as_build));

      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                              VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                              VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      struct hk_cs *rt = add(m, true);
      T("post-render RT dispatch waits on both render and M5 AS build",
        rt->sync.dep[HK_SYNC_VDM].cut == render &&
           rt->sync.dep[HK_SYNC_CDM].cut == as_build);
   }
   /* Deferred clear flushed before an M5 AS build: flushing before
    * hk_sync_end_cs_if_gfx_waits() and cmd->sync.as_build keeps the clear's
    * graphics barrier intact so a later render pass waits on the clear stream
    * while still overlapping the AS build. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      /* Flush a deferred clear before the split: emits a compute fill and a
       * graphics-visible barrier while cmd->sync.as_build is still false. */
      hk_sync_xfer_begin(m);
      struct hk_cs *clear = add(m, true);
      m->current_cs.cs = clear;
      clear->stats.cmds = 1;
      hk_sync_xfer_end(m);
      hk_sync_barrier(m, HK_SYNC_XFER, HK_SYNC_ALL);

      hk_sync_end_cs_if_gfx_waits(m);
      T("deferred clear before AS build splits into its own stream",
        m->current_cs.cs == NULL);

      const bool was_as_build = m->sync.as_build;
      m->sync.as_build = true;
      struct hk_cs *as_build = add(m, true);
      m->current_cs.cs = as_build;
      as_build->stats.cmds = 1;
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
      m->sync.as_build = was_as_build;

      hk_sync_begin_rendering(m, false);
      struct hk_cs *render = add(m, false);
      render->stats.cmds = 1;
      hk_sync_end_rendering(m, false);

      T("render after deferred clear + AS build waits on clear only",
        render->sync.dep[HK_SYNC_CDM].cut == clear &&
           render->sync.dep_ta[HK_SYNC_CDM].cut == clear);
      T("merge keeps deferred clear separate from AS build",
        hk_sync_merge_delays(m, clear, as_build));
   }
   /* A run of acceleration-structure builds with an application barrier into
    * every stage after each, as for one build per bottom-level structure:
    * the stream that ends with the previous build stays open, so the run
    * shares one stream. Other compute work after a build still splits. */
   {
      struct hk_cmd_buffer *m = new_cmd();
      hk_cmd_buffer_device(m)->dev.chip = AGX_CHIP_G17C;

      struct hk_cs *builds = add(m, true);
      m->current_cs.cs = builds;
      builds->stats.cmds = 3;
      hk_sync_note_as_build_end(m);
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));

      hk_sync_end_cs_if_gfx_waits(m);
      T("AS build right after a build keeps the build stream open",
        m->current_cs.cs == builds);

      builds->stats.cmds = 6;
      hk_sync_note_as_build_end(m);
      hk_sync_barrier(
         m, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR),
         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
      /* An application dispatch after the build. */
      builds->stats.cmds = 7;
      hk_sync_end_cs_if_gfx_waits(m);
      T("AS build after other compute work splits the stream",
        m->current_cs.cs == NULL);
   }
   /* hk_sync_resolve_submit_ex() tail_raised_out and barrier-free empty CBs. */
   {
      struct hk_queue *eq = new_queue(true);
      struct hk_cmd_buffer *empty = new_cmd();
      T("barrier-free empty CB has epoch 0", empty->sync.epoch == 0);
      bool tail_raised = true;
      T("empty CB on idle queue",
        hk_sync_resolve_submit_ex(eq, &empty, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Barrier-only CB on idle queue cannot raise tail from 0. */
      struct hk_cmd_buffer *bar = new_cmd();
      hk_sync_barrier(bar, HK_SYNC_GFX, HK_SYNC_COMPUTE);
      T("barrier-only CB sets epoch", bar->sync.epoch != 0);
      tail_raised = true;
      T("barrier-only CB on idle queue does not raise tail",
        hk_sync_resolve_submit_ex(eq, &bar, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Non-empty render without trailing barrier does not raise tail. */
      struct hk_cmd_buffer *src = new_cmd();
      add(src, false);
      tail_raised = true;
      T("render without barrier does not raise tail",
        hk_sync_resolve_submit_ex(eq, &src, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Barrier-free empty CB after render does not change tail or ordinals. */
      uint64_t tail_before[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
      memcpy(tail_before, eq->sync.tail, sizeof(tail_before));
      tail_raised = true;
      T("barrier-free empty CB after render leaves tail unchanged",
        hk_sync_resolve_submit_ex(eq, &empty, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised &&
           memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) == 0 &&
           eq->sync.submitted[HK_SYNC_VDM] == 1 &&
           eq->sync.submitted[HK_SYNC_CDM] == 0);

      /* A barrier into compute shaders alone orders later dispatches, not a
       * later leading top-of-pipe timestamp: the queue tail rises, the
       * stamp's part of it does not. */
      tail_raised = true;
      T("compute-destination barrier after render does not raise the stamp tail",
        hk_sync_resolve_submit_ex(eq, &bar, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised &&
           memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) != 0);

      /* A TOP_OF_PIPE destination holds the stamp: raised once, not on
       * repeat. */
      struct hk_cmd_buffer *top = new_cmd();
      hk_sync_barrier(top, HK_SYNC_GFX,
                      hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT));
      tail_raised = false;
      T("top-of-pipe-destination barrier-only CB after render raises tail",
        hk_sync_resolve_submit_ex(eq, &top, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);
      tail_raised = true;
      T("repeated barrier-only CB with no new work does not raise tail again",
        hk_sync_resolve_submit_ex(eq, &top, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Back-to-back verified dispatches (GPUBench query kind=timestamp
       * --verify): every command buffer makes its dispatch wait for the
       * earlier one, ALL_COMMANDS into COMPUTE_SHADER. The compute tail
       * rises with each submission; the stamp's does not. */
      for (unsigned i = 0; i < 3; ++i) {
         struct hk_cmd_buffer *disp = new_cmd();
         hk_sync_barrier(disp,
                         hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                         hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT));
         add(disp, true);
         memcpy(tail_before, eq->sync.tail, sizeof(tail_before));
         tail_raised = true;
         T("dispatch after a compute-only barrier does not raise the stamp tail",
           hk_sync_resolve_submit_ex(eq, &disp, 1, false, false, 0, NULL,
                                     &tail_raised) &&
              !tail_raised &&
              (i == 0 ||
               memcmp(tail_before, eq->sync.tail, sizeof(tail_before)) != 0));
      }

      /* The same dispatches behind an ALL_COMMANDS destination raise it. */
      struct hk_cmd_buffer *all = new_cmd();
      hk_sync_barrier(all, hk_sync_kinds_src(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
                      hk_sync_kinds_dst(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
      add(all, true);
      tail_raised = false;
      T("dispatch after an all-commands barrier raises the stamp tail",
        hk_sync_resolve_submit_ex(eq, &all, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);

      /* So does a TOP_OF_PIPE image barrier, whose graphics class becomes the
       * fragment and image-reading classes (brl_sync_image_barrier_kinds()). */
      const VkImageMemoryBarrier2 image_top = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
      };
      uint8_t image_src = 0, image_dst = 0;
      brl_sync_image_barrier_kinds(&image_top, true, &image_src, &image_dst);
      T("top-of-pipe image barrier keeps compute and transfer classes",
        !(image_dst & HK_SYNC_GFX) &&
           (image_dst & (HK_SYNC_COMPUTE | HK_SYNC_XFER)) ==
              (HK_SYNC_COMPUTE | HK_SYNC_XFER));
      struct hk_cmd_buffer *img = new_cmd();
      add(img, true);
      hk_sync_barrier(img, image_src, image_dst);
      tail_raised = false;
      T("compute with a trailing top-of-pipe image barrier raises the stamp tail",
        hk_sync_resolve_submit_ex(eq, &img, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           tail_raised);

      /* A barrier into graphics stages alone does not. */
      struct hk_cmd_buffer *src2 = new_cmd();
      add(src2, true);
      hk_sync_barrier(src2, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      tail_raised = true;
      T("compute with a trailing graphics-only barrier does not raise the stamp tail",
        hk_sync_resolve_submit_ex(eq, &src2, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);

      /* Legacy queue (exact_prior == false) never sets tail_raised. */
      struct hk_queue *lq = new_queue(false);
      tail_raised = true;
      T("legacy queue never raises exact tail",
        hk_sync_resolve_submit_ex(lq, &src2, 1, false, false, 0, NULL,
                                  &tail_raised) &&
           !tail_raised);
   }
   /* ta_carry == carry dedup keeps identical TA fields on compute and split
    * fields on fragment-only graphics barriers. */
   {
      struct hk_queue *tq = new_queue(true);
      struct hk_cmd_buffer *s0 = new_cmd();
      add(s0, false);
      hk_sync_barrier(s0, HK_SYNC_GFX, HK_SYNC_COMPUTE | HK_SYNC_GFX_FRAG);
      T("ta dedup setup submit", submit(tq, s0));

      struct hk_cmd_buffer *s1 = new_cmd();
      struct hk_cs *cs_cdm = add(s1, true);
      struct hk_cs *cs_vdm = add(s1, false);
      T("ta dedup consumer submit", submit(tq, s1));
      T("compute dedup matches main and TA fields",
        cs_cdm->sync.resolved.prior[HK_SYNC_VDM] == 1 &&
           cs_cdm->sync.resolved.prior_ta[HK_SYNC_VDM] == 1 &&
           cs_cdm->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
           cs_cdm->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      T("render fragment-only barrier still splits TA",
        cs_vdm->sync.resolved.prior[HK_SYNC_VDM] == 1 &&
           cs_vdm->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 && cs_vdm->sync.resolved.ta_split);
   }
   /* hk_queue_note_signalled() advances monotonically without regressing. */
   {
      struct hk_queue *mq = new_queue(true);
      mq->drm.signalled_value = 0;
      hk_queue_note_signalled(mq, 5);
      T("signalled_value advances from 0 to 5",
        p_atomic_read(&mq->drm.signalled_value) == 5);
      hk_queue_note_signalled(mq, 12);
      T("signalled_value advances from 5 to 12",
        p_atomic_read(&mq->drm.signalled_value) == 12);
      hk_queue_note_signalled(mq, 7);
      T("signalled_value ignores lower point",
        p_atomic_read(&mq->drm.signalled_value) == 12);
      hk_queue_note_signalled(mq, 12);
      T("signalled_value ignores equal point",
        p_atomic_read(&mq->drm.signalled_value) == 12);
   }
   /* Same-queue semaphore waits (hk_gpu_waits.h): a wait floor makes every
    * command of the submission wait through the signalling submission's
    * ordinals, on both subqueues, whatever its own dependencies; it never
    * lowers a later in-submission wait, applies to a deferred host flush,
    * and is not carried to the next submission. */
   {
      struct hk_queue *q = new_queue(true);
      struct hk_cmd_buffer *first = new_cmd();
      add(first, false);
      add(first, true);
      add(first, false);
      T("floor: producer resolves", submit(q, first));
      T("floor: producer ordinals",
        q->sync.submitted[HK_SYNC_VDM] == 2 && q->sync.submitted[HK_SYNC_CDM] == 1);
      const uint64_t floor_vdm = q->sync.submitted[HK_SYNC_VDM];
      const uint64_t floor_cdm = q->sync.submitted[HK_SYNC_CDM];

      struct hk_cmd_buffer *mid = new_cmd();
      add(mid, true);
      T("floor: middle resolves", submit(q, mid));

      struct hk_cmd_buffer *c = new_cmd();
      struct hk_cs *r = add(c, false);
      struct hk_cs *k = add(c, true);
      hk_sync_barrier(c, HK_SYNC_COMPUTE, HK_SYNC_GFX);
      struct hk_cs *r2 = add(c, false);
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: consumer resolves", submit(q, c));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));

      T("floor: render waits through the producer",
        r->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        r->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm &&
        r->sync.resolved.prior_ta[HK_SYNC_VDM] >= floor_vdm &&
        r->sync.resolved.prior_ta[HK_SYNC_CDM] >= floor_cdm);
      T("floor: compute waits through the producer",
        k->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        k->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm);
      T("floor: in-submission wait kept",
        r2->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
        r2->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm);

      /* A render that samples images in its vertex half takes a vertex
       * prefix from the image bloom alone; the floor still applies to it. */
      struct hk_cmd_buffer *vi = new_cmd();
      struct hk_cs *v = add(vi, false);
      hk_sync_vertex_images_bloom(vi, v, 1);
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: vertex-image consumer resolves", submit(q, vi));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));
      T("floor: vertex-image render waits through the producer in both halves",
        v->sync.resolved.prior[HK_SYNC_VDM] >= floor_vdm &&
        v->sync.resolved.prior[HK_SYNC_CDM] >= floor_cdm &&
        v->sync.resolved.prior_ta[HK_SYNC_VDM] >= floor_vdm &&
        v->sync.resolved.prior_ta[HK_SYNC_CDM] >= floor_cdm);

      /* Deferred host flush on a barrier-only submission also respects
       * wait_floor when no stream ran on either subqueue. */
      uint16_t fb[HK_SYNC_NUM_SQ];
      uint64_t fp[HK_SYNC_NUM_SQ];
      const uint32_t zero_count[HK_SYNC_NUM_SQ] = {0, 0};
      const uint64_t base_now[HK_SYNC_NUM_SQ] = {
         q->sync.submitted[HK_SYNC_VDM], q->sync.submitted[HK_SYNC_CDM],
      };
      q->sync.wait_floor[HK_SYNC_VDM] = floor_vdm;
      q->sync.wait_floor[HK_SYNC_CDM] = floor_cdm;
      T("floor: host flush prefix resolves",
        hk_sync_host_flush_prefix(&q->sync, 0, base_now, zero_count, fb, fp));
      memset(q->sync.wait_floor, 0, sizeof(q->sync.wait_floor));
      T("floor: host flush respects wait_floor",
        fb[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        fb[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
        fp[HK_SYNC_VDM] >= floor_vdm && fp[HK_SYNC_CDM] >= floor_cdm);

      struct hk_cmd_buffer *next = new_cmd();
      struct hk_cs *n = add(next, true);
      T("floor: next resolves", submit(q, next));
      T("floor: not carried to the next submission",
        n->sync.resolved.prior[HK_SYNC_VDM] == 0 && n->sync.resolved.prior[HK_SYNC_CDM] == 0 &&
        n->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        n->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
   }
   test_depth_only_pre_graphics();
   test_vertex_image_bloom();
   /* Forgetting a singleton render pass (such as an absorbed deferred-clear
    * VDM render) drops its pass footprint instead of rebinding it to an
    * earlier unrelated render on the subqueue. */
   {
      const void *img_a = (const void *)0x1111;
      const void *img_b = (const void *)0x2222;
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *pass_a = render_pass(cmd, img_a, 1, false);
      struct hk_cs *clear_b = render_pass(cmd, img_b, 1, false);
      hk_sync_forget_stream(cmd, clear_b);
      list_del(&clear_b->node);

      hk_sync_begin_rendering(cmd, false);
      hk_sync_pass_footprint(cmd, img_b, 0, 0, 1, 32, 32,
                             (VkRect2D){{0, 0}, {32, 32}}, false, true);
      hk_sync_pass_footprints_done(cmd);
      struct hk_cs *draw_b = add(cmd, false);
      hk_sync_end_rendering(cmd, false);

      T("forgotten singleton clear leaves no false dependency on earlier pass",
        draw_b->sync.dep[HK_SYNC_VDM].cut == NULL &&
           draw_b->sync.dep_ta[HK_SYNC_VDM].cut == NULL &&
           pass_a->sync.seq != 0);
   }
   /* Retired exact prior pruning drops completed VDM/CDM ordinals while
    * preserving unretired dependencies and FRAGMENT_BARRIERS ta_split. */
   {
      struct hk_queue *rq = new_queue(true);
      /* Submit 1 (point 10): HK_SYNC_GFX_MEM render (ord 1) + barrier. */
      rq->drm.timeline_value = 10;
      struct hk_cmd_buffer *s1 = new_cmd();
      struct hk_cs *r_mem = add(s1, false);
      hk_sync_note_memory_write(s1, r_mem);
      hk_sync_barrier(s1, HK_SYNC_ALL, HK_SYNC_ALL);
      T("retired-prior setup s1",
        hk_sync_resolve_submit(rq, &s1, 1, false, false, 0, NULL));
      T("retired-prior reports unretired priors after s1",
        hk_sync_submit_has_unretired_priors(rq));

      /* Submit 2 (point 11): plain render (ord 2) + fragment-only barrier,
       * while point 10 is still in flight (completed = 0). */
      rq->drm.timeline_value = 11;
      struct hk_cmd_buffer *s2 = new_cmd();
      struct hk_cs *r2 = add(s2, false);
      hk_sync_barrier(s2, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      T("retired-prior s2 unretired",
        hk_sync_resolve_submit(rq, &s2, 1, false, false, 0, NULL));
      T("retired-prior keeps unretired GFX_MEM prior_ta",
        r2->sync.resolved.prior[HK_SYNC_VDM] == 1 && r2->sync.resolved.prior_ta[HK_SYNC_VDM] == 1);

      /* Submit 3 (point 12): point 10 has retired (completed = 10), point 11
       * is still live -> prior_ta[VDM] (1) prunes to 0 while prior[VDM] (2)
       * stays live with ta_split=true! */
      rq->drm.timeline_value = 12;
      struct hk_cmd_buffer *s3 = new_cmd();
      struct hk_cs *r3 = add(s3, false);
      T("retired-prior s3 partial retirement",
        hk_sync_resolve_submit(rq, &s3, 1, false, false, 10, NULL));
      T("retired-prior prunes retired prior_ta while keeping live fragment prior",
        r3->sync.resolved.prior[HK_SYNC_VDM] == 2 && r3->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
           r3->sync.resolved.ta_split);

      /* Submit 4 (point 13): everything through point 12 has retired -> both
       * prior and prior_ta prune to 0 and ta_split clears. */
      rq->drm.timeline_value = 13;
      struct hk_cmd_buffer *s4 = new_cmd();
      struct hk_cs *r4 = add(s4, false);
      T("retired-prior s4 full retirement",
        hk_sync_resolve_submit(rq, &s4, 1, false, false, 12, NULL));
      T("retired-prior clears both priors and ta_split when all retired",
        r4->sync.resolved.prior[HK_SYNC_VDM] == 0 && r4->sync.resolved.prior_ta[HK_SYNC_VDM] == 0 &&
           !r4->sync.resolved.ta_split);

      /* Independent submit with no tail, no wait_floor, no host_flush, and no
       * cross-submit prior dependency does not need a syncobj query to prune. */
      struct hk_queue *nq = new_queue(true);
      nq->drm.timeline_value = 20;
      struct hk_cmd_buffer *ind1 = new_cmd();
      add(ind1, true);
      T("prior-prune setup ind1",
        hk_sync_resolve_submit(nq, &ind1, 1, false, false, 0, NULL));
      struct hk_cmd_buffer *ind2 = new_cmd();
      add(ind2, true);
      const uint64_t zero_floor[HK_SYNC_NUM_SQ] = {0, 0};
      const uint64_t live_floor[HK_SYNC_NUM_SQ] = {0, 1};
      T("prior-prune skips query for independent compute submit",
        hk_sync_submit_has_unretired_priors(nq) &&
           !hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, false));
      T("prior-prune requests query when host_flush is set",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, true));
      T("prior-prune requests query when wait_floor is live",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, live_floor, false));

      struct hk_cmd_buffer *bar = new_cmd();
      hk_sync_barrier(bar, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      add(bar, true);
      T("prior-prune requests query when submit has cross-submit dep",
        hk_sync_submit_needs_prior_prune(nq, &bar, 1, zero_floor, false));

      nq->drm.timeline_value = 21;
      struct hk_cmd_buffer *tail_cb = new_cmd();
      add(tail_cb, true);
      hk_sync_barrier(tail_cb, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      T("prior-prune setup tail_cb",
        hk_sync_resolve_submit(nq, &tail_cb, 1, false, false, 0, NULL));
      T("prior-prune requests query when queue tail is live",
        hk_sync_submit_needs_prior_prune(nq, &ind2, 1, zero_floor, false));
   }
   /* Bounded live recent tile-hazard fast path (<= 16 live entries),
    * spill-to-hash (> 16 live entries), and non-monotonic fallback all detect
    * the exact same cross-submission tile hazards. */
   {
      const void *img_hit = (const void *)0xdead0100;
      const void *img_other = (const void *)0xdead0200;
      struct hk_queue *tq = new_queue(true);
      tq->sync.precise_tile_evictions = true;
      tq->sync.direct_single_footprints = true;

      /* Seed 30 retired submits so recent[] has stale history ahead of live. */
      for (unsigned i = 0; i < 30; ++i) {
         tq->drm.timeline_value = 10 + i;
         struct hk_cmd_buffer *c = new_cmd();
         render_pass(c, (const void *)(uintptr_t)(0x40000 + i * 0x100), 1, true);
         T("recent-fast seed", hk_sync_resolve_submit(tq, &c, 1, false, false, 0, NULL));
      }

      /* 11 live preserving footprints (<= 16 -> live_recent fast path). */
      tq->drm.timeline_value = 40;
      struct hk_cmd_buffer *live11 = new_cmd();
      render_pass(live11, img_hit, 1, true);
      for (unsigned i = 0; i < 10; ++i)
         render_pass(live11, (const void *)(uintptr_t)(0x50000 + i * 0x100), 1, true);
      T("recent-fast live11",
        hk_sync_resolve_submit(tq, &live11, 1, false, false, 39, NULL));
      const uint64_t expected_ord = tq->sync.submitted[HK_SYNC_VDM];

      /* Matching footprint at completed=39 hits live_recent fast path. */
      tq->drm.timeline_value = 41;
      struct hk_cmd_buffer *probe_hit = new_cmd();
      struct hk_cs *ph = render_pass(probe_hit, img_hit, 1, true);
      T("recent-fast probe hit",
        hk_sync_resolve_submit(tq, &probe_hit, 1, false, false, 39, NULL));
      T("recent-fast detects live conflict",
        ph->sync.resolved.prior[HK_SYNC_VDM] == expected_ord);

      /* Non-matching footprint at completed=39 sees no conflict. */
      tq->drm.timeline_value = 42;
      struct hk_cmd_buffer *probe_miss = new_cmd();
      struct hk_cs *pm = render_pass(probe_miss, img_other, 1, true);
      T("recent-fast probe miss",
        hk_sync_resolve_submit(tq, &probe_miss, 1, false, false, 39, NULL));
      T("recent-fast ignores disjoint image",
        pm->sync.resolved.prior[HK_SYNC_VDM] == 0);

      /* Exceed 16 live footprints (> 16 -> hash table spill) and verify hit. */
      tq->drm.timeline_value = 43;
      struct hk_cmd_buffer *live20 = new_cmd();
      for (unsigned i = 0; i < 20; ++i)
         render_pass(live20, (const void *)(uintptr_t)(0x60000 + i * 0x100), 1, true);
      T("recent-fast live20",
        hk_sync_resolve_submit(tq, &live20, 1, false, false, 39, NULL));
      const uint64_t expected_ord2 = tq->sync.submitted[HK_SYNC_VDM];

      tq->drm.timeline_value = 44;
      struct hk_cmd_buffer *probe_spill = new_cmd();
      struct hk_cs *ps = render_pass(probe_spill, img_hit, 1, true);
      T("recent-fast spill probe",
        hk_sync_resolve_submit(tq, &probe_spill, 1, false, false, 39, NULL));
      T("recent-fast spill detects conflict",
        ps->sync.resolved.prior[HK_SYNC_VDM] == expected_ord2);

      /* Non-monotonic timeline point falls back to full scan safely. */
      tq->drm.timeline_value = 41;
      struct hk_cmd_buffer *nonmono = new_cmd();
      render_pass(nonmono, img_other, 1, true);
      T("recent-fast non-monotonic submit",
        hk_sync_resolve_submit(tq, &nonmono, 1, false, false, 39, NULL));
      T("recent-fast records non-monotonic flag", tq->sync.recent_non_monotonic);

      tq->drm.timeline_value = 45;
      struct hk_cmd_buffer *probe_nm = new_cmd();
      struct hk_cs *pnm = render_pass(probe_nm, img_other, 1, true);
      T("recent-fast non-monotonic probe",
        hk_sync_resolve_submit(tq, &probe_nm, 1, false, false, 40, NULL));
      T("recent-fast non-monotonic detects conflict",
        pnm->sync.resolved.prior[HK_SYNC_VDM] > 0);
   }
   {
      /* Serialized AGX2 queue with stage_overlap: fragment-only end-of-render
       * and fragment-only pipeline barriers keep the next render's tiling half
       * free of render-subqueue dependencies (so DRM_ASAHI_RENDER_FRAGMENT_BARRIERS
       * fires), while a vertex-destination barrier still blocks tiling. */
      struct hk_queue *sq = new_queue(false);
      sq->sync.serialize = true;
      sq->sync.stage_overlap = true;

      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *r0 = add(cmd, false);
      (void)r0;
      /* End-of-render implicit fragment ordering (hk_cmd_draw.c). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      /* Fragment-only application barrier (e.g. COLOR_ATTACHMENT_OUTPUT -> FRAGMENT_SHADER). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      struct hk_cs *r1 = add(cmd, false);
      /* Vertex-reading application barrier (e.g. COLOR_ATTACHMENT_OUTPUT -> VERTEX_SHADER). */
      hk_sync_barrier(cmd, HK_SYNC_GFX, HK_SYNC_GFX);
      struct hk_cs *r2 = add(cmd, false);

      T("agx2 stage_overlap resolve",
        hk_sync_resolve_submit(sq, &cmd, 1, false, false, 0, NULL));
      T("agx2 stage_overlap r1 keeps fragment dep on r0",
        r1->sync.resolved.barrier[HK_SYNC_VDM] == 1);
      T("agx2 stage_overlap r1 tiling stays clear for fragment barriers",
        r1->sync.resolved.ta_split &&
        r1->sync.resolved.barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
        r1->sync.resolved.prior_ta[HK_SYNC_VDM] == 0);
      T("agx2 stage_overlap r2 vertex barrier blocks tiling",
        r2->sync.resolved.barrier_ta[HK_SYNC_VDM] == 2);
   }
   {
      /* Per-slot sync_undo rollback restores hk_sync_queue byte-for-byte
       * across inline ring writes with wraparound, inline-cap overflow
       * fallback, non-monotonic retired-ring pops, and scalar mutations. */
      struct hk_queue *uq = new_queue(true);
      uq->sync.precise_tile_evictions = true;
      uq->sync.direct_single_footprints = true;

      /* Pre-fill all three rings so recent[] is 2 slots shy of wrapping. */
      for (unsigned i = 0; i < HK_SYNC_RECENT_FOOTPRINTS - 2; ++i) {
         uq->drm.timeline_value = 10 + i;
         struct hk_cmd_buffer *c = new_cmd();
         render_pass(c, (const void *)(uintptr_t)(0x80000 + i * 0x100), 1,
                     (i & 3) == 0);
         T("undo seed",
           hk_sync_resolve_submit(uq, &c, 1, false, false, 0, NULL));
      }

      /* 1. Inline undo log across recent[] wraparound + host flush + ta_cover. */
      struct hk_sync_queue before;
      memcpy(&before, &uq->sync, sizeof(before));
      T("undo detached before submit", uq->sync.undo == NULL);

      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 400;
      struct hk_cmd_buffer *small = new_cmd();
      for (unsigned i = 0; i < 4; ++i)
         render_pass(small, (const void *)(uintptr_t)(0x90000 + i * 0x100), 1,
                     true);
      add(small, true);
      add(small, true);
      const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
         uq->sync.submitted[HK_SYNC_VDM], uq->sync.submitted[HK_SYNC_CDM],
      };
      const uint32_t sq_count[HK_SYNC_NUM_SQ] = {4, 2};
      T("undo small resolve",
        hk_sync_resolve_submit(uq, &small, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);
      uint16_t fb[HK_SYNC_NUM_SQ];
      uint64_t fp[HK_SYNC_NUM_SQ];
      T("undo small host flush",
        hk_sync_host_flush_prefix(&uq->sync, HK_SYNC_GFX, prior_base, sq_count,
                                  fb, fp));
      uq->sync.ta_cover = 999;

      T("undo detached after resolve", uq->sync.undo == NULL);
      T("undo small stays inline",
        !uq->sync_undo.recent_full_saved && !uq->sync_undo.vdm_att_full_saved &&
        !uq->sync_undo.retired_full_saved && uq->sync_undo.recent_count == 4 &&
        uq->sync_undo.vdm_att_count == 4 && uq->sync_undo.retired_count == 1);
      T("undo small mutated queue state",
        memcmp(&uq->sync, &before, sizeof(before)) != 0);

      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo small rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);

      /* 2. Inline-cap overflow fallback (> 32 footprints and > 64 VDM renders,
       * wrapping recent_vdm_att[] past a full ring). */
      memcpy(&before, &uq->sync, sizeof(before));
      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 401;
      struct hk_cmd_buffer *giant = new_cmd();
      for (unsigned i = 0; i < HK_SYNC_RECENT_VDM_ATT + 10; ++i)
         render_pass(giant, (const void *)(uintptr_t)(0xa0000 + i * 0x100), 1,
                     (i & 1) == 0);
      T("undo giant resolve",
        hk_sync_resolve_submit(uq, &giant, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);

      T("undo giant triggers full fallback for recent and vdm_att",
        uq->sync_undo.recent_full_saved && uq->sync_undo.vdm_att_full_saved &&
        !uq->sync_undo.retired_full_saved);
      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo giant rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);

      /* 3. Non-monotonic retired-ring pop + overwrite rolls back cleanly. */
      memcpy(&before, &uq->sync, sizeof(before));
      hk_sync_queue_undo_begin(&uq->sync, &uq->sync_undo);
      uq->drm.timeline_value = 250;
      struct hk_cmd_buffer *nonmono = new_cmd();
      render_pass(nonmono, (const void *)0xb0000, 1, true);
      T("undo nonmono resolve",
        hk_sync_resolve_submit(uq, &nonmono, 1, false, false, 0, NULL));
      hk_sync_queue_undo_end(&uq->sync);
      T("undo nonmono popped retired entries",
        uq->sync.retired_count < before.retired_count);

      hk_sync_queue_undo_rollback(&uq->sync, &uq->sync_undo);
      T("undo nonmono rollback byte-identical",
        memcmp(&uq->sync, &before, sizeof(before)) == 0);
   }
   /* Differential check: single-stream exact-prior fast path (count == 1)
    * matches the general resolver (count == 2 with a leading empty CB)
    * bit-for-bit across compute, render (ta_split, m5_vertex_tps,
    * dep_ta_img_prior, retired pruning, wait_floor, tail_raised_out, out),
    * undo rollback, overflow refusal, and general-path heap_slot / legacy. */
   {
      struct hk_queue *qf = new_queue(true);
      struct hk_queue *qg = new_queue(true);
      qf->sync.precise_tile_evictions = true;
      qf->sync.direct_single_footprints = true;
      qf->sync.wait_floor[HK_SYNC_CDM] = 1;
      *qg = *qf;

      struct hk_cmd_buffer *empty = new_cmd();

      /* 1. Compute stream with tail barrier raising COMPUTE only (tail_raised=false). */
      struct hk_cmd_buffer *c1f = new_cmd(), *c1g = new_cmd();
      struct hk_cs *s1f = add(c1f, true), *s1g = add(c1g, true);
      hk_sync_barrier(c1f, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      hk_sync_barrier(c1g, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE);
      qf->drm.timeline_value = qg->drm.timeline_value = 1;
      struct hk_sync_resolved out1f = {0}, out1g = {0};
      bool tr1f = true, tr1g = true;
      struct hk_cmd_buffer *g1[] = {empty, c1g};
      T("single-fast step 1 compute resolve",
        hk_sync_resolve_submit_ex(qf, &c1f, 1, false, false, 0, &out1f, &tr1f) &&
        hk_sync_resolve_submit_ex(qg, g1, 2, false, false, 0, &out1g, &tr1g));
      T("single-fast step 1 exact parity",
        tr1f == false && tr1f == tr1g &&
        memcmp(&out1f, &out1g, sizeof(out1f)) == 0 &&
        memcmp(&s1f->sync.resolved, &s1g->sync.resolved, sizeof(out1f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 2. Compute stream raising BOTH COMPUTE & XFER tails (tail_raised=true)
       *    and consuming carried prior from step 1. */
      struct hk_cmd_buffer *c2f = new_cmd(), *c2g = new_cmd();
      struct hk_cs *s2f = add(c2f, true), *s2g = add(c2g, true);
      hk_sync_barrier(c2f, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE | HK_SYNC_XFER);
      hk_sync_barrier(c2g, HK_SYNC_COMPUTE, HK_SYNC_COMPUTE | HK_SYNC_XFER);
      qf->drm.timeline_value = qg->drm.timeline_value = 2;
      struct hk_sync_resolved out2f = {0}, out2g = {0};
      bool tr2f = false, tr2g = false;
      struct hk_cmd_buffer *g2[] = {empty, c2g};
      T("single-fast step 2 compute tail raise",
        hk_sync_resolve_submit_ex(qf, &c2f, 1, false, false, 0, &out2f, &tr2f) &&
        hk_sync_resolve_submit_ex(qg, g2, 2, false, false, 0, &out2g, &tr2g));
      T("single-fast step 2 exact parity",
        tr2f == true && tr2f == tr2g &&
        s2f->sync.resolved.prior[HK_SYNC_CDM] == 1 &&
        memcmp(&out2f, &out2g, sizeof(out2f)) == 0 &&
        memcmp(&s2f->sync.resolved, &s2g->sync.resolved, sizeof(out2f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 3. Render pass (non-preserving) with fragment-only end-of-render tail
       *    and att_bloom recording, plus completed=1 retiring step 1 priors. */
      const void *img_r = (const void *)0xbeef0100;
      struct hk_cmd_buffer *r1f = new_cmd(), *r1g = new_cmd();
      struct hk_cs *rs1f = render_pass(r1f, img_r, 1, false);
      struct hk_cs *rs1g = render_pass(r1g, img_r, 1, false);
      rs1f->sync.att_bloom = rs1g->sync.att_bloom = 0x55aaULL;
      hk_sync_barrier(r1f, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      hk_sync_barrier(r1g, HK_SYNC_GFX, HK_SYNC_GFX_FRAG);
      qf->drm.timeline_value = qg->drm.timeline_value = 3;
      struct hk_sync_resolved out3f = {0}, out3g = {0};
      bool tr3f = true, tr3g = true;
      struct hk_cmd_buffer *g3[] = {empty, r1g};
      T("single-fast step 3 render pass",
        hk_sync_resolve_submit_ex(qf, &r1f, 1, false, false, 1, &out3f, &tr3f) &&
        hk_sync_resolve_submit_ex(qg, g3, 2, false, false, 1, &out3g, &tr3g));
      T("single-fast step 3 exact parity",
        tr3f == tr3g &&
        memcmp(&out3f, &out3g, sizeof(out3f)) == 0 &&
        memcmp(&rs1f->sync.resolved, &rs1g->sync.resolved, sizeof(out3f)) == 0 &&
        memcmp(&qf->sync, &qg->sync, sizeof(qf->sync)) == 0);

      /* 4. Next render pass sees GFX_FRAG tail -> ta_split == true;
       *    test both normal (ta_split=true) and m5_vertex_tps (ta_split=false). */
      for (unsigned tps = 0; tps < 2; ++tps) {
         struct hk_queue qf_copy = *qf, qg_copy = *qg;
         struct hk_cmd_buffer *r2f = new_cmd(), *r2g = new_cmd();
         struct hk_cs *rs2f = render_pass(r2f, img_r, 1, false);
         struct hk_cs *rs2g = render_pass(r2g, img_r, 1, false);
         rs2f->m5_vertex_tps = rs2g->m5_vertex_tps = (tps != 0);
         if (!tps) {
            rs2f->sync.dep_ta_img_prior = HK_SYNC_GFX_IMG;
            rs2g->sync.dep_ta_img_prior = HK_SYNC_GFX_IMG;
         }
         qf_copy.drm.timeline_value = qg_copy.drm.timeline_value = 4;
         struct hk_sync_resolved out4f = {0}, out4g = {0};
         bool tr4f = true, tr4g = true;
         struct hk_cmd_buffer *g4[] = {empty, r2g};
         T("single-fast step 4 render ta_split",
           hk_sync_resolve_submit_ex(&qf_copy, &r2f, 1, false, false, 1, &out4f, &tr4f) &&
           hk_sync_resolve_submit_ex(&qg_copy, g4, 2, false, false, 1, &out4g, &tr4g));
         T("single-fast step 4 exact parity",
           rs2f->sync.resolved.ta_split == !tps &&
           tr4f == tr4g &&
           memcmp(&out4f, &out4g, sizeof(out4f)) == 0 &&
           memcmp(&rs2f->sync.resolved, &rs2g->sync.resolved, sizeof(out4f)) == 0 &&
           memcmp(&qf_copy.sync, &qg_copy.sync, sizeof(qf_copy.sync)) == 0);
      }

      /* 5. Overflow refusal on single-stream path returns false cleanly. */
      struct hk_queue q_ovf = *qf;
      q_ovf.sync.submitted[HK_SYNC_CDM] = UINT64_MAX;
      struct hk_cmd_buffer *ovf_cb = new_cmd();
      add(ovf_cb, true);
      T("single-fast overflow refusal",
        !hk_sync_resolve_submit_ex(&q_ovf, &ovf_cb, 1, false, false, 0, NULL, NULL));

      /* 6. General-path heap_slot bitmask tracking across exact & legacy queues. */
      for (unsigned exact = 0; exact < 2; ++exact) {
         struct hk_queue *hq = new_queue(exact != 0);
         struct hk_cmd_buffer *ha = new_cmd(), *hb = new_cmd();
         struct hk_cs *hsa = add(ha, true), *hsb = add(hb, true);
         hsa->sync.heap_slot = 2;
         hsb->sync.heap_slot = 2;
         struct hk_cmd_buffer *pair[] = {ha, hb};
         hq->drm.timeline_value = 1;
         T("heap_mask multi-CB resolve",
           hk_sync_resolve_submit(hq, pair, 2, false, false, 0, NULL));
         T("heap_mask orders second CB on same slot",
           hsb->sync.resolved.barrier[HK_SYNC_CDM] == 1 &&
           (hq->sync.heap_slot_ever[HK_SYNC_CDM] & BITFIELD_BIT(1)) &&
           (!exact || hq->sync.last_heap_slot[1][HK_SYNC_CDM] == 2));
      }
      /* 7. Single-stream fast path integrates cleanly with per-slot sync_undo. */
      {
         struct hk_sync_queue before;
         memcpy(&before, &qf->sync, sizeof(before));
         hk_sync_queue_undo_begin(&qf->sync, &qf->sync_undo);
         qf->drm.timeline_value = 9;
         struct hk_cmd_buffer *ru = new_cmd();
         struct hk_cs *rsu = render_pass(ru, img_r, 1, false);
         rsu->sync.att_bloom = 0x1234ULL;
         hk_sync_barrier(ru, HK_SYNC_GFX, HK_SYNC_ALL);
         T("single-fast undo resolve",
           hk_sync_resolve_submit_ex(qf, &ru, 1, false, false, 1, NULL, NULL));
         hk_sync_queue_undo_end(&qf->sync);
         T("single-fast undo logged inline slots",
           !qf->sync_undo.recent_full_saved && !qf->sync_undo.vdm_att_full_saved &&
           !qf->sync_undo.retired_full_saved && qf->sync_undo.recent_count == 1 &&
           qf->sync_undo.vdm_att_count == 1 && qf->sync_undo.retired_count == 1);
         hk_sync_queue_undo_rollback(&qf->sync, &qf->sync_undo);
         T("single-fast undo rollback byte-identical",
           memcmp(&qf->sync, &before, sizeof(before)) == 0);
      }
   }
   /* Attachment-only VDM image barriers narrow VDM->CDM and VDM->FRG waits
    * both within a command buffer and across submits using att_bloom. */
   {
      struct hk_image img_a = {0}, img_b = {0};
      img_a.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_b.vk.base.type = VK_OBJECT_TYPE_IMAGE;
      img_a.plane_count = 1;
      img_a.planes[0].addr = 0x20000000ULL;
      img_b.plane_count = 1;
      img_b.planes[0].addr = 0x20010000ULL;
      while (hk_image_att_bloom(&img_a.vk) == hk_image_att_bloom(&img_b.vk))
         img_b.planes[0].addr += 0x10000ULL;

      const VkImageMemoryBarrier2 bar_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_cdm,
      };
      const VkImageMemoryBarrier2 bar_a_frg = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_a_frg = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_frg,
      };
      const VkImageMemoryBarrier2 bar_nonatt_cdm = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      const VkDependencyInfo dep_nonatt_cdm = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_nonatt_cdm,
      };

      /* In-CB: R1(A), R2(B), barrier(A -> CDM) => C waits on R1, not R2. */
      struct hk_cmd_buffer *cb = new_cmd();
      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *r1 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_begin_rendering(cb, false);
      cb->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *r2 = add(cb, false);
      hk_sync_end_rendering(cb, false);

      hk_sync_pipeline_barrier_info(cb, &dep_a_cdm, true);
      struct hk_cs *c1 = add(cb, true);
      T("in-CB VDM->CDM attachment barrier narrows to matching render",
        c1->sync.dep[HK_SYNC_VDM].cut == r1 && c1->sync.dep[HK_SYNC_VDM].cut != r2);

      hk_sync_pipeline_barrier_info(cb, &dep_a_frg, true);
      struct hk_cs *r3 = add(cb, false);
      T("in-CB VDM->FRG attachment barrier narrows to matching render",
        r3->sync.dep[HK_SYNC_VDM].cut == r1 && r3->sync.dep[HK_SYNC_VDM].cut != r2);

      /* Non-attachment srcStage stays conservative (waits on latest render R3). */
      hk_sync_pipeline_barrier_info(cb, &dep_nonatt_cdm, true);
      struct hk_cs *c2 = add(cb, true);
      T("in-CB non-attachment srcStage stays conservative",
        c2->sync.dep[HK_SYNC_VDM].cut == r3);

      /* Cross-submit with exact_prior: Submit 1 [R1(A), R2(B)], Submit 2 [bar(A->CDM), C]. */
      struct hk_queue *vq = new_queue(true);
      struct hk_cmd_buffer *s1 = new_cmd();
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      add(s1, false); /* ordinal 1 */
      hk_sync_end_rendering(s1, false);
      hk_sync_begin_rendering(s1, false);
      s1->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      add(s1, false); /* ordinal 2 */
      hk_sync_end_rendering(s1, false);
      T("vdm-bloom cross-submit producer", submit(vq, s1));

      struct hk_cmd_buffer *s2 = new_cmd();
      hk_sync_pipeline_barrier_info(s2, &dep_a_cdm, true);
      struct hk_cs *c_x = add(s2, true);
      T("vdm-bloom cross-submit consumer", submit(vq, s2));
      T("cross-submit VDM->CDM attachment barrier resolves exact matching ordinal",
        c_x->sync.resolved.prior[HK_SYNC_VDM] == 1);

      struct hk_cmd_buffer *s3 = new_cmd();
      hk_sync_pipeline_barrier_info(s3, &dep_nonatt_cdm, true);
      struct hk_cs *c_nonatt = add(s3, true);
      T("vdm-bloom cross-submit non-att consumer", submit(vq, s3));
      T("cross-submit non-attachment barrier resolves latest ordinal",
        c_nonatt->sync.resolved.prior[HK_SYNC_VDM] == 2);

      /* Mixed batch: COMPUTE buffer barrier + COLOR_ATTACHMENT image barrier
       * targeting FRAGMENT_SHADER must NOT poison vdm_bloom_ok for img_a. */
      struct hk_cmd_buffer *cbm = new_cmd();
      hk_sync_begin_rendering(cbm, false);
      cbm->state.gfx.render.att_bloom = hk_image_att_bloom(&img_a.vk);
      struct hk_cs *rm1 = add(cbm, false);
      hk_sync_end_rendering(cbm, false);
      hk_sync_begin_rendering(cbm, false);
      cbm->state.gfx.render.att_bloom = hk_image_att_bloom(&img_b.vk);
      struct hk_cs *rm2 = add(cbm, false);
      hk_sync_end_rendering(cbm, false);
      VkBufferMemoryBarrier2 buf_cdm_frg = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      };
      VkDependencyInfo dep_mixed_cdm_att = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .bufferMemoryBarrierCount = 1,
         .pBufferMemoryBarriers = &buf_cdm_frg,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_a_frg,
      };
      hk_sync_pipeline_barrier_info(cbm, &dep_mixed_cdm_att, true);
      struct hk_cs *rm3 = add(cbm, false);
      T("mixed COMPUTE buffer + COLOR_ATTACHMENT image barrier preserves VDM bloom",
        rm3->sync.dep[HK_SYNC_VDM].cut == rm1 && rm3->sync.dep[HK_SYNC_VDM].cut != rm2);

      /* Cross-submit mixed batch preserves exact matching ordinal 1. */
      struct hk_cmd_buffer *s4 = new_cmd();
      hk_sync_pipeline_barrier_info(s4, &dep_mixed_cdm_att, true);
      struct hk_cs *r_mixed = add(s4, false);
      T("mixed cross-submit consumer", submit(vq, s4));
      T("cross-submit mixed COMPUTE buffer + attachment barrier resolves ordinal 1",
        r_mixed->sync.resolved.prior[HK_SYNC_VDM] == 1);

      /* WS38: TRANSFER image barrier skips pure buffer transfer and unrelated image transfer. */
      struct hk_cmd_buffer *cbx = new_cmd();
      struct hk_cs *x_img_a = add(cbx, true);
      x_img_a->sync.kind = HK_SYNC_XFER;
      x_img_a->sync.xfer_img_bloom = hk_image_att_bloom(&img_a.vk);
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_img_a;
      struct hk_cs *x_buf = add(cbx, true);
      x_buf->sync.kind = HK_SYNC_XFER;
      x_buf->sync.xfer_img_bloom = 0; /* pure buffer copy */
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_buf;
      struct hk_cs *x_img_b = add(cbx, true);
      x_img_b->sync.kind = HK_SYNC_XFER;
      x_img_b->sync.xfer_img_bloom = hk_image_att_bloom(&img_b.vk);
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_img_b;

      VkImageMemoryBarrier2 bar_xfer_a = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .image = hk_image_to_handle(&img_a),
      };
      VkDependencyInfo dep_xfer_a = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &bar_xfer_a,
      };
      hk_sync_pipeline_barrier_info(cbx, &dep_xfer_a, true);
      struct hk_cs *rx = add(cbx, false);
      T("TRANSFER image barrier narrows CDM cut past buffer & unrelated image transfers",
        rx->sync.dep[HK_SYNC_CDM].cut == x_img_a &&
        rx->sync.dep[HK_SYNC_CDM].cut != x_img_b &&
        rx->sync.dep[HK_SYNC_CDM].cut != x_buf);

      struct hk_cs *x_trans = add(cbx, true);
      x_trans->sync.kind = HK_SYNC_XFER;
      x_trans->sync.brl_transition = true;
      x_trans->sync.xfer_img_bloom = 0;
      cbx->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM] = x_trans;
      hk_sync_pipeline_barrier_info(cbx, &dep_xfer_a, true);
      struct hk_cs *rx2 = add(cbx, false);
      T("TRANSFER image barrier never skips a layout-transition CDM stream",
        rx2->sync.dep[HK_SYNC_CDM].cut == x_trans);

      /* hk_sync_after_stream() on CDM marks cdm_img_bloom = UINT64_MAX so a
       * following vertex-image render TA does not drop its CDM wait, both
       * within a CB and across submissions. */
      struct hk_cmd_buffer *cb_after = new_cmd();
      struct hk_cs *c_after = add(cb_after, true);
      hk_sync_after_stream(cb_after, c_after, HK_SYNC_GFX_IMG);
      T("hk_sync_after_stream sets cdm_img_bloom to UINT64_MAX",
        cb_after->sync.cdm_img_bloom == UINT64_MAX);
      struct hk_cs *r_after = add(cb_after, false);
      hk_sync_vertex_images_bloom(cb_after, r_after, hk_image_att_bloom(&img_a.vk));
      T("hk_sync_after_stream keeps CDM TA cut for vertex-image render",
        r_after->sync.dep_ta[HK_SYNC_CDM].cut == c_after);

      struct hk_queue *qa = new_queue(true);
      struct hk_cmd_buffer *cb_prod = new_cmd();
      struct hk_cs *c_prod = add(cb_prod, true);
      hk_sync_after_stream(cb_prod, c_prod, HK_SYNC_GFX_IMG);
      T("hk_sync_after_stream cross-submit prod resolve",
        hk_sync_resolve_submit(qa, &cb_prod, 1, false, false, 0, NULL));
      T("hk_sync_after_stream cross-submit sets tail_cdm_img_bloom",
        qa->sync.tail_cdm_img_bloom == UINT64_MAX);
      struct hk_cmd_buffer *cb_cons = new_cmd();
      struct hk_cs *r_cons = add(cb_cons, false);
      hk_sync_vertex_images_bloom(cb_cons, r_cons, hk_image_att_bloom(&img_a.vk));
      T("hk_sync_after_stream cross-submit cons resolve",
        hk_sync_resolve_submit(qa, &cb_cons, 1, false, false, 0, NULL));
      T("hk_sync_after_stream cross-submit preserves CDM TA prior wait",
        r_cons->sync.resolved.prior_ta[HK_SYNC_CDM] == 1);

      /* Merging narrowed and unnarrowed VDM priors widens rpack_vdm_img_bloom
       * to UINT64_MAX rather than keeping only the narrowed bloom. */
      struct hk_sync_dep d_narrow = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = hk_image_att_bloom(&img_a.vk),
      };
      hk_sync_dep_merge_prior(&d_narrow, HK_SYNC_GFX, 0);
      T("narrowed + unnarrowed VDM prior widens bloom to UINT64_MAX",
        d_narrow.rpack_vdm_img_bloom == UINT64_MAX);

      struct hk_sync_dep d_wide = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = 0,
      };
      hk_sync_dep_merge_prior(&d_wide, HK_SYNC_GFX, hk_image_att_bloom(&img_a.vk));
      T("unnarrowed + narrowed VDM prior widens bloom to UINT64_MAX",
        d_wide.rpack_vdm_img_bloom == UINT64_MAX);

      struct hk_sync_dep d_two = {
         .prior = HK_SYNC_GFX,
         .rpack_vdm_img_bloom = hk_image_att_bloom(&img_a.vk),
      };
      hk_sync_dep_merge_prior(&d_two, HK_SYNC_GFX, hk_image_att_bloom(&img_b.vk));
      T("two narrowed VDM priors union their blooms",
        d_two.rpack_vdm_img_bloom ==
           (hk_image_att_bloom(&img_a.vk) | hk_image_att_bloom(&img_b.vk)));

      /* Pure ring-heap-slot post-graphics reset deferral behind disjoint CDM
       * work, promotion on non-heap work, same-slot flush, and cross-submit
       * last_heap_slot writeback. */
      {
         struct hk_queue *hq = new_queue(true);
         struct hk_cmd_buffer *hc = new_cmd();

         /* Pass 1 on ring slot 0 (encoded heap_slot = 1) with a pure
          * heap_reset_only post_gfx CDM. */
         hk_sync_begin_rendering(hc, false);
         struct hk_cs *r1 = test_alloc(sizeof(*r1));
         r1->type = HK_CS_VDM;
         list_addtail(&r1->node, &hc->control_streams);
         hk_sync_stream_created(hc, r1, &hc->current_cs.gfx, false);
         hc->current_cs.gfx = r1;
         hk_sync_heap_slot_used(hc, 0);

         hc->sync.heap_reset_recording = true;
         struct hk_cs *hr1 = test_alloc(sizeof(*hr1));
         hr1->type = HK_CS_CDM;
         list_addtail(&hr1->node, &hc->control_streams);
         hk_sync_stream_created(hc, hr1, &hc->current_cs.post_gfx, true);
         hc->sync.heap_reset_recording = false;
         hc->current_cs.post_gfx = hr1;
         hr1->stats.cmds = 1;
         hk_sync_end_rendering(hc, false);
         hc->current_cs.gfx = NULL;
         hc->current_cs.post_gfx = NULL;

         T("pure ring-heap-slot post_gfx marks heap_reset_only and kind 0",
           hr1->sync.heap_reset_only && hr1->sync.kind == 0 &&
           hr1->sync.heap_slot == 1 &&
           hk_sync_cs_is_deferrable_heap_reset(hq, hr1));
         T("heap_reset_only post_gfx does not advance last_any[CDM]",
           hc->sync.last_any[HK_SYNC_CDM] == NULL);

         /* Independent CDM dispatch after the pass does not wait on hr1. */
         struct hk_cs *c1 = add(hc, true);
         c1->stats.cmds = 1;
         T("independent CDM after heap_reset_only does not cut on hr1",
           c1->sync.dep[HK_SYNC_CDM].cut == NULL);

         /* Resolve: c1 gets CDM ordinal 1, deferred hr1 flushes at submit end
          * as CDM ordinal 2, waiting only on r1 (VDM 1), not on c1! */
         T("deferred heap_reset_only submit resolves", submit(hq, hc));
         T("disjoint CDM runs before deferred heap_reset_only",
           c1->sync.resolved.index == 1 && hr1->sync.resolved.index == 2 &&
           hr1->sync.resolved.barrier[HK_SYNC_VDM] == 1 &&
           hr1->sync.resolved.barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
         T("deferred heap_reset_only updates queue last_heap_slot[0][CDM]",
           hq->sync.last_heap_slot[0][HK_SYNC_CDM] == 2);

         /* Next submit reusing slot 0 waits on previous submit's deferred
          * heap reset (CDM ordinal 2). */
         struct hk_cmd_buffer *hc2 = new_cmd();
         hk_sync_begin_rendering(hc2, false);
         struct hk_cs *r2 = test_alloc(sizeof(*r2));
         r2->type = HK_CS_VDM;
         list_addtail(&r2->node, &hc2->control_streams);
         hk_sync_stream_created(hc2, r2, &hc2->current_cs.gfx, false);
         hc2->current_cs.gfx = r2;
         hk_sync_heap_slot_used(hc2, 0);
         hk_sync_end_rendering(hc2, false);
         T("cross-submit slot-1 reuse resolves", submit(hq, hc2));
         T("cross-submit slot-1 reuse waits on prior deferred reset ordinal",
           r2->sync.resolved.prior[HK_SYNC_CDM] == 2 &&
           r2->sync.resolved.prior_ta[HK_SYNC_CDM] == 2);

         /* Same-submit slot-1 reuse flushes hr_a before r_b, while disjoint
          * CDM c_mid still overtakes hr_a. */
         struct hk_queue *hq2 = new_queue(true);
         struct hk_cmd_buffer *hc3 = new_cmd();
         hk_sync_begin_rendering(hc3, false);
         struct hk_cs *r_a = test_alloc(sizeof(*r_a));
         r_a->type = HK_CS_VDM;
         list_addtail(&r_a->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, r_a, &hc3->current_cs.gfx, false);
         hc3->current_cs.gfx = r_a;
         hk_sync_heap_slot_used(hc3, 1);
         hc3->sync.heap_reset_recording = true;
         struct hk_cs *hr_a = test_alloc(sizeof(*hr_a));
         hr_a->type = HK_CS_CDM;
         list_addtail(&hr_a->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, hr_a, &hc3->current_cs.post_gfx, true);
         hc3->sync.heap_reset_recording = false;
         hr_a->stats.cmds = 1;
         hk_sync_end_rendering(hc3, false);
         hc3->current_cs.gfx = NULL;
         hc3->current_cs.post_gfx = NULL;

         struct hk_cs *c_mid = add(hc3, true);
         c_mid->stats.cmds = 1;

         hk_sync_begin_rendering(hc3, false);
         struct hk_cs *r_b = test_alloc(sizeof(*r_b));
         r_b->type = HK_CS_VDM;
         list_addtail(&r_b->node, &hc3->control_streams);
         hk_sync_stream_created(hc3, r_b, &hc3->current_cs.gfx, false);
         hc3->current_cs.gfx = r_b;
         hk_sync_heap_slot_used(hc3, 1);
         hk_sync_end_rendering(hc3, false);

         T("same-submit slot-1 reuse resolves", submit(hq2, hc3));
         T("same-submit slot-1 reuse flushes deferred reset after disjoint CDM and before r_b",
           c_mid->sync.resolved.index == 1 && hr_a->sync.resolved.index == 2 &&
           r_b->sync.resolved.barrier[HK_SYNC_CDM] == 2 &&
           r_b->sync.resolved.barrier_ta[HK_SYNC_CDM] == 2);

         /* Promotion turns heap_reset_only into a regular GFX|GFX_MEM post_gfx
          * stream and advances last_any[CDM] so later barriers see it. */
         struct hk_cmd_buffer *hc4 = new_cmd();
         hk_sync_begin_rendering(hc4, false);
         struct hk_cs *r_p = test_alloc(sizeof(*r_p));
         r_p->type = HK_CS_VDM;
         list_addtail(&r_p->node, &hc4->control_streams);
         hk_sync_stream_created(hc4, r_p, &hc4->current_cs.gfx, false);
         hc4->current_cs.gfx = r_p;
         hk_sync_heap_slot_used(hc4, 2);
         hc4->sync.heap_reset_recording = true;
         struct hk_cs *hr_p = test_alloc(sizeof(*hr_p));
         hr_p->type = HK_CS_CDM;
         list_addtail(&hr_p->node, &hc4->control_streams);
         hk_sync_stream_created(hc4, hr_p, &hc4->current_cs.post_gfx, true);
         hc4->sync.heap_reset_recording = false;
         hk_sync_promote_heap_reset(hc4, hr_p);
         T("hk_sync_promote_heap_reset clears heap_reset_only and restores GFX|GFX_MEM",
           !hr_p->sync.heap_reset_only &&
           hr_p->sync.kind == (HK_SYNC_GFX | HK_SYNC_GFX_MEM) &&
           hc4->sync.last_any[HK_SYNC_CDM] == hr_p &&
           !hk_sync_cs_is_deferrable_heap_reset(hq2, hr_p));

         /* Untracked query access or vtx_end timestamp prevents deferral. */
         struct hk_cs hr_bad = *hr1;
         hr_bad.query_access_untracked = true;
         T("query_access_untracked blocks heap-reset deferral",
           !hk_sync_cs_is_deferrable_heap_reset(hq2, &hr_bad));
         hr_bad = *hr1;
         hr_bad.timestamp.vtx_end.handle = 1;
         T("vtx_end timestamp blocks heap-reset deferral",
           !hk_sync_cs_is_deferrable_heap_reset(hq2, &hr_bad));

         /* A query ended after its render pass (a secondary command buffer
          * inheriting the query) writes availability in a new post-graphics
          * stream, which hk_cmd_buffer_merge_control_streams() folds into
          * the pass's pure heap reset. A later WAIT copy polls that
          * availability on the same subqueue, so the merged stream must not
          * be deferred behind it. */
         struct hk_queue *hq3 = new_queue(true);
         struct hk_cmd_buffer *hc5 = new_cmd();
         hk_sync_begin_rendering(hc5, false);
         struct hk_cs *r_q = test_alloc(sizeof(*r_q));
         r_q->type = HK_CS_VDM;
         list_addtail(&r_q->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, r_q, &hc5->current_cs.gfx, false);
         hc5->current_cs.gfx = r_q;
         hk_sync_heap_slot_used(hc5, 3);
         hc5->sync.heap_reset_recording = true;
         struct hk_cs *hr_q = test_alloc(sizeof(*hr_q));
         hr_q->type = HK_CS_CDM;
         list_addtail(&hr_q->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, hr_q, &hc5->current_cs.post_gfx, true);
         hc5->sync.heap_reset_recording = false;
         hr_q->stats.cmds = 1;
         hk_sync_end_rendering(hc5, false);
         hc5->current_cs.gfx = NULL;
         hc5->current_cs.post_gfx = NULL;

         hc5->sync.kind_override = HK_SYNC_STAMP;
         struct hk_cs *avail = test_alloc(sizeof(*avail));
         avail->type = HK_CS_CDM;
         list_addtail(&avail->node, &hc5->control_streams);
         hk_sync_stream_created(hc5, avail, &hc5->current_cs.post_gfx, true);
         hc5->sync.kind_override = HK_SYNC_ALL;
         avail->stats.cmds = 1;
         hc5->current_cs.post_gfx = NULL;

         struct hk_cs *copy = add(hc5, true);
         hc5->sync.kind_override = 0;
         copy->stats.calls = 1;
         copy->stats.cmds = 1;

         T("pure heap reset before the availability merge is deferrable",
           hr_q->sync.heap_reset_only &&
           hk_sync_cs_is_deferrable_heap_reset(hq3, hr_q));
         hk_sync_merge(hc5, hr_q, avail);
         list_del(&avail->node);
         T("heap reset that takes in availability is no longer deferrable",
           !hr_q->sync.heap_reset_only &&
           (hr_q->sync.kind & HK_SYNC_STAMP) && hr_q->sync.heap_slot == 4 &&
           !hk_sync_cs_is_deferrable_heap_reset(hq3, hr_q));
         T("merged availability submit resolves", submit(hq3, hc5));
         T("merged availability runs before the copy that polls it",
           hr_q->sync.resolved.index == 1 && copy->sync.resolved.index == 2);
      }
   }
   printf("RESULT checks=%u failures=%u\n", tests, failures);
   ralloc_free(test_context);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
