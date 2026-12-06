/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* CPU regression: production batch retirement, real BOs and cache, replacing
 * only kernel submission/completion. No command executes on a GPU. Model the
 * public G17 Outputs/aggregate contract, including failures before publication.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include "util/driconf.h"
#include "util/xmlconfig.h"
#include "agx_state.h"
#include "agx_fence.h"
#include "agx_public.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static const size_t probe_size = 8 * 1024 * 1024;
static const enum agx_bo_flags probe_flags = AGX_BO_READONLY | AGX_BO_WRITEBACK;
enum mode {
   SPLIT_PENDING,
   SPLIT_COMPLETE,
   MIXED_PENDING,
   MIXED_COMPLETE,
   FIRST_FAILURE,
   PREPUBLICATION,
   STALE_GENERATION,
   COMPLETED_ERROR,
   FIRST_PARTIAL,
   SPLIT_WAIT_ERROR,
   MIXED_WAIT_ERROR,
   PROBE_WAIT_ERROR,
   INTERRUPTED_WAIT,
   SPLIT_REFUSED,
   POLL_WAIT_ERROR,
   SYNC_EINTR,
   ALL_QUARANTINED,
   POLL_EINTR,
   ANCHOR_RESET_EINTR,
   SUCCESS,
};
enum completion { ABSENT, PENDING, COMPLETE };
static struct {
   uint32_t handle;
   enum completion state;
   bool live;
} fences[256];
static unsigned fence_count, calls, blocking_waits, resets, interruptions;
static unsigned timeline_waits, timeline_interruptions;
static enum mode mode;
static bool split, wait_error, use_libdrm_errno;
static struct agx_device *device;
static struct agx_bo *probe, *during_wait;
static uint32_t compute_fence, private_fence, aggregate_batch;
static uint32_t anchor_handle;

static int
drm_err(int err)
{
   if (use_libdrm_errno) {
      errno = err;
      return -1;
   }
   return -err;
}

static unsigned
track(uint32_t handle)
{
   for (unsigned i = 0; i < fence_count; ++i) {
      if (fences[i].handle == handle && fences[i].live)
         return i;
   }
   CHECK(fence_count < ARRAY_SIZE(fences));
   unsigned i = fence_count++;
   fences[i].handle = handle;
   fences[i].state = ABSENT;
   fences[i].live = true;
   return i;
}

/* The generic no-op shim returns handle 1 for every syncobj. Give this
 * completion fixture distinct object identities so a batch's old fence cannot
 * stand in for a newly published aggregate or a split compute fence.
 */
int
drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   static uint32_t next_handle = 100;
   *handle = next_handle++;
   return 0;
}

int
drmSyncobjDestroy(int fd, uint32_t handle)
{
   for (unsigned i = 0; i < fence_count; ++i) {
      if (fences[i].handle == handle && fences[i].live) {
         CHECK(fences[i].state != PENDING);
         fences[i].live = false;
      }
   }
   int (*real_destroy)(int, uint32_t) = dlsym(RTLD_NEXT, "drmSyncobjDestroy");
   CHECK(real_destroy);
   return real_destroy(fd, handle);
}

int
drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                       unsigned num_points, int64_t timeout_nsec,
                       unsigned flags, uint32_t *first_signaled)
{
   if (anchor_handle && num_points == 1 && handles[0] == anchor_handle) {
      timeline_waits++;
      if (mode == ANCHOR_RESET_EINTR && !timeline_interruptions++)
         return drm_err(EINTR);
      if (first_signaled)
         *first_signaled = 0;
      return 0;
   }
   int (*real_wait)(int, uint32_t *, uint64_t *, unsigned, int64_t, unsigned,
                    uint32_t *) = dlsym(RTLD_NEXT, "drmSyncobjTimelineWait");
   CHECK(real_wait);
   return real_wait(fd, handles, points, num_points, timeout_nsec, flags,
                    first_signaled);
}

int
drmSyncobjTimelineSignal(int fd, const uint32_t *handles, uint64_t *points,
                         uint32_t handle_count)
{
   if (mode == ANCHOR_RESET_EINTR)
      return 0;
   int (*real_sig)(int, const uint32_t *, uint64_t *, uint32_t) =
      dlsym(RTLD_NEXT, "drmSyncobjTimelineSignal");
   CHECK(real_sig);
   return real_sig(fd, handles, points, handle_count);
}

int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   /* Driver setup/ordinary successful retirement belongs to the shim. */
   for (unsigned j = 0; j < count; ++j) {
      for (unsigned i = 0; i < fence_count; ++i) {
         if (!fences[i].live || fences[i].handle != handles[j])
            continue;
         if (fences[i].state == ABSENT)
            return drm_err(EINVAL);
         if (fences[i].state == COMPLETE) {
            if (!timeout && mode == POLL_EINTR && interruptions == 0) {
               interruptions++;
               return drm_err(EINTR);
            }
            continue;
         }
         if (mode != ALL_QUARANTINED) {
            CHECK(count == 1);
            CHECK(probe && probe->refcnt == 1);
            if (!during_wait) {
               during_wait = agx_bo_create(device, probe_size, 0x4000,
                                           probe_flags,
                                           "retirement allocation while pending");
               CHECK(during_wait && during_wait != probe);
            }
         }
         if (!timeout) {
            if (mode == PROBE_WAIT_ERROR)
               return drm_err(ENOMEM);
            if (mode == POLL_WAIT_ERROR)
               return !interruptions++ ? drm_err(EINTR) : drm_err(EIO);
            if (mode == INTERRUPTED_WAIT && use_libdrm_errno &&
                interruptions == 0) {
               interruptions++;
               return drm_err(EINTR);
            }
            return drm_err(ETIME);
         }
         CHECK(timeout == INT64_MAX);
         blocking_waits++;
         if (wait_error)
            return drm_err(EIO);
         if ((mode == INTERRUPTED_WAIT &&
              (!use_libdrm_errno ? !interruptions++ : interruptions++ == 1)) ||
             (mode == SYNC_EINTR && !interruptions++))
            return drm_err(EINTR);
         fences[i].state = COMPLETE;
         if (handles[j] == private_fence && aggregate_batch)
            fences[track(aggregate_batch)].state = COMPLETE;
         if (handles[j] == aggregate_batch && private_fence)
            fences[track(private_fence)].state = COMPLETE;
      }
   }
   if (first_signaled)
      *first_signaled = 0;
   return 0;
}

static int
submit(struct agx_device *dev, struct drm_asahi_submit *s,
       struct agx_submit_virt *virt)
{
   calls++;
   const struct drm_asahi_sync *out =
      (const void *)((uintptr_t)s->syncs + s->in_sync_count * sizeof(*out));
   CHECK(s->out_sync_count == 1 || s->out_sync_count == 3 ||
         (mode == ANCHOR_RESET_EINTR && s->out_sync_count == 4));
   unsigned idx;
   if (s->out_sync_count == 1) {
      CHECK(split && calls == 1);
      compute_fence = out[0].handle;
      idx = track(compute_fence);
   } else {
      private_fence = out[2].handle;
      aggregate_batch = out[0].handle;
      CHECK(private_fence != out[0].handle);
      idx = track(private_fence);
   }
   CHECK(mode == ALL_QUARANTINED ||
         fences[idx].state == ABSENT); /* fresh, never a prior generation */
   if (mode == SUCCESS || mode == POLL_WAIT_ERROR || mode == SYNC_EINTR ||
       mode == ALL_QUARANTINED || mode == POLL_EINTR) {
      enum completion st = mode == SUCCESS ? COMPLETE : PENDING;
      fences[idx].state = st;
      if (s->out_sync_count >= 3)
         fences[track(out[0].handle)].state = st;
      return 0;
   }
   if (mode == ANCHOR_RESET_EINTR)
      return drm_err(524); /* ENOTSUPP refusal with active sibling anchor */
   if (mode == SPLIT_REFUSED && split && calls == 2)
      return -524; /* ENOTSUPP after split compute was accepted */
   if (mode == FIRST_FAILURE || mode == PREPUBLICATION ||
       mode == STALE_GENERATION || (split && calls == 2))
      return drm_err(EINVAL); /* no output published by this ioctl */

   CHECK(s->out_sync_count == 1 || calls == 1);
   fences[idx].state = (mode == SPLIT_COMPLETE || mode == MIXED_COMPLETE ||
                        mode == COMPLETED_ERROR)
                          ? COMPLETE
                          : PENDING;
   if (s->out_sync_count == 3)
      fences[track(out[0].handle)].state = fences[idx].state;
   /* Split compute succeeds; modern mixed returns an error after publishing
    * the actual aggregate and enqueueing compute, before render enqueue.
    */
   return split && mode != FIRST_PARTIAL ? 0 : drm_err(ENOMEM);
}

static void
reset(void *data, enum pipe_reset_status status)
{
   CHECK(status == PIPE_GUILTY_CONTEXT_RESET);
   resets++;
}

static void
run(struct pipe_screen *screen, enum mode scenario)
{
   mode = scenario;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = mode == SPLIT_PENDING || mode == SPLIT_COMPLETE ||
           mode == FIRST_FAILURE || mode == FIRST_PARTIAL ||
           mode == SPLIT_WAIT_ERROR;
   wait_error = mode == SPLIT_WAIT_ERROR || mode == MIXED_WAIT_ERROR;
   bool quarantine = wait_error || mode == PROBE_WAIT_ERROR;
   device = agx_device(screen);
   device->params.max_commands_per_submission = split ? 1 : 64;
   device->ops.submit = submit;
   agx_bo_cache_evict_all(device);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);
   struct agx_batch *batch = agx_get_batch(ctx);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};

   if (mode == STALE_GENERATION) {
      mode = SUCCESS;
      agx_batch_submit(ctx, batch, &c, &r);
      agx_sync_all(ctx, "previous output generation");
      struct agx_batch *next = agx_get_batch(ctx);
      CHECK(next == batch); /* retain the previous signalled batch output */
      CHECK(ctx->syncobj == batch->syncobj);
      mode = scenario;
      calls = 0;
   }

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "accepted compute sole batch owner");
   CHECK(probe && probe->refcnt == 1);
   uintptr_t original = (uintptr_t)probe;
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);
   CHECK(probe->refcnt == 1);
   uint32_t last_fence = ctx->syncobj;
   uint64_t last_seqid = ctx->flush_last_seqid;
   agx_batch_submit(ctx, batch, &c, &r);
   CHECK(calls ==
         (split && mode != FIRST_FAILURE && mode != FIRST_PARTIAL ? 2 : 1));
   CHECK(ctx->any_faults && resets == 1);
   CHECK(pctx->get_device_reset_status(pctx) == PIPE_GUILTY_CONTEXT_RESET);
   CHECK(ctx->syncobj == last_fence && ctx->flush_last_seqid == last_seqid);
   CHECK(!agx_fence_create(ctx)); /* never export an older success for render */
   CHECK(!agx_batch_is_active(batch));
   CHECK(agx_batch_is_submitted(batch) == quarantine);
   CHECK(batch->submit_quarantined == quarantine);
   if (quarantine) {
      CHECK(probe->refcnt == 1 && ctx->submit_quarantined);
      CHECK(agx_cleanup_batches(ctx) == -1);
      CHECK(!agx_poll_batch(ctx, batch));
   } else if (mode == SPLIT_PENDING || mode == MIXED_PENDING ||
              mode == FIRST_PARTIAL) {
      CHECK(blocking_waits == 1 && during_wait);
   } else if (mode == INTERRUPTED_WAIT) {
      CHECK(blocking_waits == 2 && during_wait);
   } else {
      CHECK(blocking_waits == 0);
   }
   struct agx_bo *next = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                                       "retirement allocation after failure");
   CHECK(next && (((uintptr_t)next == original) != quarantine));

   agx_sync_all(ctx, "failed batch must not replay");
   pctx->flush(pctx, NULL, 0);
   unsigned old_calls = calls;
   /* Once lost, further batches are discarded without submitting or another
    * reset callback, including a context with quarantined accepted work. */
   agx_batch_submit(ctx, agx_get_batch(ctx), &c, &r);
   CHECK(calls == old_calls && resets == 1);
   pctx->destroy(pctx);
   if (quarantine) {
      CHECK(probe->refcnt == 1);
      CHECK(batch->failed_syncobjs[0] || batch->failed_syncobjs[1]);
   }

   /* A new context still uses the positive mixed/dense path on this device. */
   mode = SUCCESS;
   split = false;
   device->params.max_commands_per_submission = 64;
   struct pipe_context *fresh = screen->context_create(screen, NULL, 0);
   CHECK(fresh);
   struct agx_batch *fb = agx_get_batch(agx_context(fresh));
   agx_batch_add_bo(fb, next);
   agx_batch_add_bo(fb, next);
   CHECK(next->refcnt == 2 && fb->bo_list.set->entries == 1);
   agx_batch_submit(agx_context(fresh), fb, &c, &r);
   agx_sync_all(agx_context(fresh), "fresh context dense BO reuse");
   CHECK(next->refcnt == 1 && !agx_context(fresh)->any_faults);
   fresh->destroy(fresh);
   agx_bo_unreference(device, next);
   agx_bo_unreference(device, during_wait);
   probe = NULL;
   printf("retirement scenario %u: PASS (waits=%u quarantine=%u)\n", scenario,
          blocking_waits, quarantine);
}

static void
check_split_refused(struct pipe_screen *screen)
{
   /* Split compute succeeds (PENDING), then render is refused with ENOTSUPP
    * (524). agx_retire_failed_submit() must still wait for the earlier
    * accepted compute fence before destroying it or releasing batch BOs. */
   mode = SPLIT_REFUSED;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = true;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 1;
   device->ops.submit = submit;
   agx_bo_cache_evict_all(device);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "split refused compute owner");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);
   CHECK(probe->refcnt == 1);

   agx_batch_submit(ctx, batch, &c, &r);
   CHECK(calls == 2);
   CHECK(blocking_waits == 1 && during_wait != NULL);
   CHECK(!ctx->any_faults);
   CHECK(!agx_batch_is_submitted(batch));

   pctx->destroy(pctx);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
   device->params.max_commands_per_submission = 64;
   split = false;
   mode = SUCCESS;
}

static void
check_sampler_heap_leak(struct pipe_screen *screen)
{
   mode = SUCCESS;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;
   agx_bo_cache_evict_all(device);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   struct agx_bo *heap_bo = agx_bo_create(device, 0x4000, 0x4000, 0,
                                          "test sampler heap");
   CHECK(heap_bo && heap_bo->refcnt == 1);
   /* Hold an extra ref so we can inspect refcnt after batch retirement. */
   agx_bo_reference(heap_bo);
   CHECK(heap_bo->refcnt == 2);
   batch->sampler_heap.bo = heap_bo;
   batch->sampler_heap.count = 1;

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, NULL, &r);
   agx_sync_all(ctx, "retire sampler heap");

   CHECK(batch->sampler_heap.bo == NULL);
   CHECK(batch->sampler_heap.count == 0);
   CHECK(heap_bo->refcnt == 1);

   agx_bo_unreference(device, heap_bo);
   pctx->destroy(pctx);
}

static void
check_range_overflow(struct pipe_screen *screen)
{
   mode = SUCCESS;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource *pbuf =
      pipe_buffer_create(screen, PIPE_BIND_GLOBAL, PIPE_USAGE_DEFAULT, 8192);
   CHECK(pbuf);
   struct agx_resource *rsrc = agx_resource(pbuf);

   /* 1. 32-bit offset + size wrap-around in agx_batch_writes_buffer_range(). */
   util_range_set_empty(&rsrc->valid_buffer_range);
   struct agx_batch *b1 = agx_get_batch(ctx);
   b1->initialized = true;
   agx_batch_writes_range(b1, rsrc, 0xfffffff0u, 0x20u);
   CHECK(rsrc->valid_buffer_range.start <= rsrc->valid_buffer_range.end);
   CHECK(agx_valid_buffer_range_intersects(rsrc, 0xfffffff0u, 0xffffffffu));

   /* Retire b1 before the WAR read-range test. */
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, b1, NULL, &r);
   agx_sync_all(ctx, "clear b1");

   /* 2. 64-bit offset + size wrap-around in agx_batch_reads_range().
    * Batch A reads [0x1000, 0x1000 + (UINT64_MAX - 0x800)) which wraps to
    * end=0x7ff < start=0x1000 without saturation. Batch B then writes
    * [0x1000, 0x1100) and MUST flush active reader Batch A. */
   struct pipe_framebuffer_state fb_a = {.width = 16, .height = 16};
   ctx->framebuffer = fb_a;
   ctx->batch = NULL;
   struct agx_batch *ba = agx_get_batch(ctx);
   agx_batch_reads_range(ba, rsrc, 0x1000u, UINT64_MAX - 0x800u);
   CHECK(agx_batch_is_active(ba));

   struct pipe_framebuffer_state fb_b = {.width = 32, .height = 32};
   ctx->framebuffer = fb_b;
   ctx->batch = NULL;
   struct agx_batch *bb = agx_get_batch(ctx);
   CHECK(bb != ba);
   bb->initialized = true;
   agx_batch_writes_range(bb, rsrc, 0x1000u, 0x100u);
   /* Batch A must have been flushed (no longer active) by the overlapping write. */
   CHECK(!agx_batch_is_active(ba));

   agx_batch_submit(ctx, bb, NULL, &r);
   agx_sync_all(ctx, "range overflow cleanup");
   pipe_resource_reference(&pbuf, NULL);
   pctx->destroy(pctx);
}

static void
check_null_ts(struct pipe_screen *screen)
{
   mode = SUCCESS;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* Simulate failed/absent timestamp BO while a batch recorded a query. */
   if (ctx->timestamps) {
      agx_bo_unreference(device, ctx->timestamps);
      ctx->timestamps = NULL;
   }

   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
   CHECK(pq);
   struct agx_batch *batch = agx_get_batch(ctx);
   agx_batch_add_timestamp_query(batch, (struct agx_query *)pq);
   CHECK(batch->timestamps.size > 0);

   agx_batch_reset(ctx, batch);
   pctx->destroy_query(pctx, pq);
   pctx->destroy(pctx);
}

static void
check_vdm_alias_null_va(struct pipe_screen *screen)
{
   device = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   struct agx_bo fake_bo = {.size = 0x4000, .va = NULL};
   CHECK(agx_batch_get_g17p_vdm_alias(batch, &fake_bo, 0x1000) == 0);

   agx_batch_reset(ctx, batch);
   pctx->destroy(pctx);
}

static void
check_tile_prog_null(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   agx_batch_set_m5_tile_program(batch, NULL, 1);
   const struct asahi_bg_eot *arr[1] = {NULL};
   agx_batch_set_m5_tile_program(batch, arr, 1);

   agx_batch_reset(ctx, batch);
   pctx->destroy(pctx);
}

static void
check_poll_wait_err(struct pipe_screen *screen)
{
   mode = POLL_WAIT_ERROR;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "poll wait error probe");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, NULL, &r);
   /* agx_batch_submit() calls agx_cleanup_batches(), which hits -EINTR then
    * -EIO; neither must abort. Poll must also return false cleanly on -EIO. */
   CHECK(!agx_poll_batch(ctx, batch));
   CHECK(agx_cleanup_batches(ctx) == -1);
   CHECK(agx_batch_is_submitted(batch));

   /* Now let completion succeed cleanly so teardown doesn't quarantine screen. */
   mode = SUCCESS;
   for (unsigned i = 0; i < fence_count; ++i)
      fences[i].state = COMPLETE;
   agx_sync_all(ctx, "poll wait error finish");
   pctx->destroy(pctx);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
}

static void
check_sync_eintr(struct pipe_screen *screen)
{
   mode = SYNC_EINTR;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "sync eintr probe");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, NULL, &r);
   CHECK(agx_batch_is_submitted(batch));

   /* First blocking wait returns -EINTR, second completes; must retry and
    * retire cleanly without aborting. */
   agx_sync_batch(ctx, batch);
   CHECK(blocking_waits == 2);
   CHECK(!agx_batch_is_submitted(batch));

   pctx->destroy(pctx);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
   mode = SUCCESS;
}

static void
check_all_quarantined(struct pipe_screen *screen)
{
   mode = ALL_QUARANTINED;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = true;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "all-quarantined probe");
   CHECK(probe && probe->refcnt == 1);

   /* Fill every batch slot with a submitted batch whose syncobj wait will fail
    * permanently with -EIO. */
   struct drm_asahi_cmd_render r = {0};
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      struct agx_batch *batch = agx_get_batch(ctx);
      CHECK(batch);
      agx_batch_add_bo(batch, probe);
      agx_batch_submit(ctx, batch, NULL, &r);
      CHECK(agx_batch_is_submitted(batch));
   }
   agx_bo_unreference(device, probe);
   CHECK(probe->refcnt == AGX_MAX_BATCHES);
   unsigned submits_before = calls;

   /* Acquiring another batch must quarantine every slot during eviction and
    * return NULL without asserting, crashing, or reusing quarantined slots. */
   CHECK(agx_get_batch(ctx) == NULL);
   CHECK(agx_get_compute_batch(ctx) == NULL);
   CHECK(ctx->submit_quarantined && ctx->any_faults && resets == 1);
   CHECK(blocking_waits == AGX_MAX_BATCHES);
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      CHECK(ctx->batches.slots[i].submit_quarantined);
      CHECK(BITSET_TEST(ctx->batches.submitted, i));
   }
   CHECK(probe->refcnt == AGX_MAX_BATCHES);

   /* Callers must propagate the fault cleanly without crashing or submitting. */
   union pipe_color_union zero = {0};
   pctx->clear(pctx, PIPE_CLEAR_COLOR0, 0xf, 0, NULL, &zero, 0.0, 0);
   struct pipe_resource tmpl = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 64,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_CUSTOM,
   };
   struct pipe_resource *buf = screen->resource_create(screen, &tmpl);
   CHECK(buf);
   uint32_t fill = 0x12345678u;
   pctx->clear_buffer(pctx, buf, 0, 64, &fill, sizeof(fill));
   agx_copy_buffer_range(pctx, buf, 0, buf, 0, 64);
   agx_batch_submit(ctx, agx_get_batch(ctx), NULL, &r);
   CHECK(calls == submits_before && resets == 1);
   CHECK(probe->refcnt == AGX_MAX_BATCHES);
   pipe_resource_reference(&buf, NULL);

   pctx->destroy(pctx);
   CHECK(probe->refcnt == AGX_MAX_BATCHES);
   probe = NULL;
   wait_error = false;
   mode = SUCCESS;
}

static void
check_errno_sync_eintr(struct pipe_screen *screen)
{
   mode = SYNC_EINTR;
   use_libdrm_errno = true;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);
   struct agx_batch *batch = agx_get_batch(ctx);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "errno sync eintr probe");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);

   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, NULL, &r);
   CHECK(agx_batch_is_submitted(batch));

   /* Standard libdrm returns -1 with errno == EINTR on signal interruption;
    * agx_sync_batch() must retry instead of quarantining the context. */
   agx_sync_batch(ctx, batch);
   CHECK(blocking_waits == 2);
   CHECK(!agx_batch_is_submitted(batch));
   CHECK(!batch->submit_quarantined && !ctx->submit_quarantined);
   CHECK(!ctx->any_faults && resets == 0);

   pctx->destroy(pctx);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
   use_libdrm_errno = false;
   mode = SUCCESS;
}

static void
check_errno_prepub_einval(struct pipe_screen *screen)
{
   mode = PREPUBLICATION;
   use_libdrm_errno = true;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;
   agx_bo_cache_evict_all(device);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);
   struct agx_batch *batch = agx_get_batch(ctx);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "errno prepub einval probe");
   CHECK(probe && probe->refcnt == 1);
   uintptr_t original = (uintptr_t)probe;
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);

   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, &c, &r);

   /* Standard libdrm returns -1 with errno == EINVAL when the private syncobj
    * has no fence (pre-publication refusal). Must retire cleanly without
    * quarantining the context or screen. */
   CHECK(!batch->submit_quarantined && !ctx->submit_quarantined);
   CHECK(!p_atomic_read(&agx_screen(screen)->submit_quarantined));
   CHECK(!agx_batch_is_submitted(batch));
   CHECK(blocking_waits == 0);
   struct agx_bo *next = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                                       "prepub reuse probe");
   CHECK(next && (uintptr_t)next == original);

   pctx->destroy(pctx);
   agx_bo_unreference(device, next);
   probe = NULL;
   use_libdrm_errno = false;
   mode = SUCCESS;
}

static void
check_errno_failed_pending_etime(struct pipe_screen *screen)
{
   mode = INTERRUPTED_WAIT;
   use_libdrm_errno = true;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;
   agx_bo_cache_evict_all(device);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);
   struct agx_batch *batch = agx_get_batch(ctx);

   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "errno pending etime probe");
   CHECK(probe && probe->refcnt == 1);
   uintptr_t original = (uintptr_t)probe;
   agx_batch_add_bo(batch, probe);
   agx_bo_unreference(device, probe);

   struct drm_asahi_cmd_compute c = {0};
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, &c, &r);

   /* Zero-timeout poll returns -1/EINTR then -1/ETIME, followed by a blocking
    * wait that returns -1/EINTR then 0. Must wait for completion and retire
    * cleanly instead of quarantining on -1/ETIME. */
   CHECK(!batch->submit_quarantined && !ctx->submit_quarantined);
   CHECK(!p_atomic_read(&agx_screen(screen)->submit_quarantined));
   CHECK(!agx_batch_is_submitted(batch));
   CHECK(blocking_waits == 2 && during_wait != NULL);
   struct agx_bo *next = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                                       "pending reuse probe");
   CHECK(next && (uintptr_t)next == original);

   pctx->destroy(pctx);
   agx_bo_unreference(device, next);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
   use_libdrm_errno = false;
   mode = SUCCESS;
}

static void
check_errno_anchor_reset_eintr(struct pipe_screen *screen)
{
   mode = ANCHOR_RESET_EINTR;
   use_libdrm_errno = true;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   timeline_waits = timeline_interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_device_reset_callback cb = {.reset = reset};
   pctx->set_device_reset_callback(pctx, &cb);

   uint32_t old_anchor = 0;
   CHECK(drmSyncobjCreate(device->fd, 0, &old_anchor) == 0);
   anchor_handle = old_anchor;
   ctx->sib.anchor = old_anchor;
   ctx->sib.anchor_point = 2;
   ctx->sib.anchor_signalled = 1;
   ctx->sib.anchored = true;

   struct agx_batch *batch = agx_get_batch(ctx);
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, batch, NULL, &r);

   /* Refused batch with an active sibling anchor calls
    * agx_reset_sibling_anchor(); drmSyncobjTimelineWait returning -1 with
    * errno == EINTR must retry instead of quarantining the context. */
   CHECK(timeline_waits == 2);
   CHECK(!batch->submit_quarantined && !ctx->submit_quarantined);
   CHECK(!p_atomic_read(&agx_screen(screen)->submit_quarantined));
   CHECK(!ctx->any_faults && resets == 0);
   CHECK(!ctx->sib.anchored && ctx->sib.anchor != old_anchor &&
         ctx->sib.anchor_point == 1);

   anchor_handle = 0;
   ctx->sib.anchor = 0;
   pctx->destroy(pctx);
   use_libdrm_errno = false;
   mode = SUCCESS;
}

static void
check_errno_poll_and_cleanup_eintr(struct pipe_screen *screen)
{
   mode = POLL_EINTR;
   use_libdrm_errno = true;
   fence_count = calls = blocking_waits = resets = interruptions = 0;
   compute_fence = private_fence = aggregate_batch = 0;
   during_wait = NULL;
   split = false;
   wait_error = false;
   device = agx_device(screen);
   device->params.max_commands_per_submission = 64;
   device->ops.submit = submit;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* Case 1: agx_poll_batch() must retry on -1 / errno == EINTR. */
   struct agx_batch *b1 = agx_get_batch(ctx);
   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "poll eintr probe 1");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(b1, probe);
   agx_bo_unreference(device, probe);
   struct drm_asahi_cmd_render r = {0};
   agx_batch_submit(ctx, b1, NULL, &r);
   CHECK(agx_batch_is_submitted(b1));
   for (unsigned i = 0; i < fence_count; ++i)
      fences[i].state = COMPLETE;
   interruptions = 0;
   CHECK(agx_poll_batch(ctx, b1));
   CHECK(!agx_batch_is_submitted(b1));
   CHECK(interruptions == 1);

   /* Case 2: agx_cleanup_batches() must retry on -1 / errno == EINTR. */
   struct agx_batch *b2 = agx_get_batch(ctx);
   probe = agx_bo_create(device, probe_size, 0x4000, probe_flags,
                         "poll eintr probe 2");
   CHECK(probe && probe->refcnt == 1);
   agx_batch_add_bo(b2, probe);
   agx_bo_unreference(device, probe);
   agx_batch_submit(ctx, b2, NULL, &r);
   CHECK(agx_batch_is_submitted(b2));
   for (unsigned i = 0; i < fence_count; ++i)
      fences[i].state = COMPLETE;
   interruptions = 0;
   int freed = agx_cleanup_batches(ctx);
   CHECK(freed == (int)agx_batch_idx(b2));
   CHECK(!agx_batch_is_submitted(b2));
   CHECK(interruptions == 1);

   pctx->destroy(pctx);
   agx_bo_unreference(device, during_wait);
   during_wait = NULL;
   probe = NULL;
   use_libdrm_errno = false;
   mode = SUCCESS;
}

static void
run_batch_hardening_checks(struct pipe_screen *screen)
{
   check_split_refused(screen);
   check_sampler_heap_leak(screen);
   check_range_overflow(screen);
   check_null_ts(screen);
   check_vdm_alias_null_va(screen);
   check_tile_prog_null(screen);
   check_poll_wait_err(screen);
   check_sync_eintr(screen);
   check_errno_sync_eintr(screen);
   check_errno_prepub_einval(screen);
   check_errno_failed_pending_etime(screen);
   check_errno_anchor_reset_eintr(screen);
   check_errno_poll_and_cleanup_eintr(screen);
   check_all_quarantined(screen);
   printf("batch hardening checks: 14/14 PASS\n");
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen && agx_device(screen)->chip == AGX_CHIP_G17P);

   if (argv[1][0] == '-') {
      if (strcmp(argv[1], "--check-split-refused") == 0)
         check_split_refused(screen);
      else if (strcmp(argv[1], "--check-sampler-heap-leak") == 0)
         check_sampler_heap_leak(screen);
      else if (strcmp(argv[1], "--check-range-overflow") == 0)
         check_range_overflow(screen);
      else if (strcmp(argv[1], "--check-null-ts") == 0)
         check_null_ts(screen);
      else if (strcmp(argv[1], "--check-vdm-alias-null-va") == 0)
         check_vdm_alias_null_va(screen);
      else if (strcmp(argv[1], "--check-tile-prog-null") == 0)
         check_tile_prog_null(screen);
      else if (strcmp(argv[1], "--check-poll-wait-err") == 0)
         check_poll_wait_err(screen);
      else if (strcmp(argv[1], "--check-sync-eintr") == 0)
         check_sync_eintr(screen);
      else if (strcmp(argv[1], "--check-all-quarantined") == 0)
         check_all_quarantined(screen);
      else if (strcmp(argv[1], "--check-errno-sync-eintr") == 0)
         check_errno_sync_eintr(screen);
      else if (strcmp(argv[1], "--check-errno-prepub-einval") == 0)
         check_errno_prepub_einval(screen);
      else if (strcmp(argv[1], "--check-errno-failed-pending-etime") == 0)
         check_errno_failed_pending_etime(screen);
      else if (strcmp(argv[1], "--check-errno-anchor-reset-eintr") == 0)
         check_errno_anchor_reset_eintr(screen);
      else if (strcmp(argv[1], "--check-errno-poll-and-cleanup-eintr") == 0)
         check_errno_poll_and_cleanup_eintr(screen);
      else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         return 2;
      }
      screen->destroy(screen);
      driDestroyOptionInfo(&info);
      close(fd);
      return 0;
   }

   unsigned scenario = strtoul(argv[1], NULL, 0);
   CHECK(scenario <= INTERRUPTED_WAIT);
   run(screen, scenario);
   if (scenario == SPLIT_COMPLETE)
      run_batch_hardening_checks(screen);
   bool quarantined = scenario == SPLIT_WAIT_ERROR ||
                      scenario == MIXED_WAIT_ERROR ||
                      scenario == PROBE_WAIT_ERROR;
   int device_fd = agx_device(screen)->fd;
   screen->destroy(screen);
   if (quarantined)
      CHECK(fcntl(device_fd, F_GETFD) >= 0);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
