/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#include "hk_gpu_waits.h"

#include <string.h>

#include "util/macros.h"
#include "vk_drm_syncobj.h"

#include "hk_device.h"
#include "hk_physical_device.h"
#include "hk_queue.h"

static VkResult gw_signal(struct vk_device *vk, struct vk_sync *sync,
                          uint64_t value);

static inline struct hk_device *
gw_dev(struct vk_device *vk)
{
   return container_of(vk, struct hk_device, vk);
}

static inline const struct vk_sync_type *
gw_base(struct vk_device *vk)
{
   return &hk_device_physical(gw_dev(vk))->syncobj_base_type;
}

/* Lock held. */
static struct hk_gpu_wait_tag *
gw_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i) {
      if (gw->tags[i].sync == sync)
         return &gw->tags[i];
   }
   return NULL;
}

/* Lock held. */
static struct hk_sync_done_tag *
gw_done_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].sync == sync)
         return &gw->done_tags[i];
   }
   return NULL;
}

/* Lock held. */
static struct hk_gpu_wait_timeline *
gw_timeline_find(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      if (gw->timelines[i].sync == sync)
         return &gw->timelines[i];
   }
   return NULL;
}

/* Lock held. A timeline sync's payload starts at initial_value with no
 * signal yet: track it from here. A full table gives up the entry used
 * least recently; that timeline has no entry from then on, so it is never
 * lowered again. */
static void
gw_timeline_create_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                          uint64_t initial_value)
{
   struct hk_gpu_wait_timeline *slot = NULL;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      struct hk_gpu_wait_timeline *tl = &gw->timelines[i];
      if (!tl->sync) {
         slot = tl;
         break;
      }
      if (!slot || tl->lru < slot->lru)
         slot = tl;
   }
   *slot = (struct hk_gpu_wait_timeline){
      .sync = sync,
      .last_value = initial_value,
      .lru = ++gw->timeline_clock,
   };
}

/* Lock held. The payload changed, or may change, in a way the records cannot
 * follow: the timeline is never lowered again until it is destroyed. */
static void
gw_timeline_disqualify_locked(struct hk_gpu_waits *gw,
                              const struct vk_sync *sync)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (!tl)
      return;
   tl->foreign = true;
   tl->queue = NULL;
   tl->count = 0;
}

/* Lock held. The sync is destroyed, or initialized anew at this address. */
static void
gw_timeline_drop_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (tl)
      *tl = (struct hk_gpu_wait_timeline){0};
}

/* A timeline sync whose payload only the wrapped operations change. */
static bool
gw_timeline_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & VK_SYNC_IS_SHARED);
}

static bool
gw_timeline_eligible_sync(const struct vk_sync *sync)
{
   return gw_timeline_eligible(sync->type->signal == gw_signal,
                               vk_sync_get_flags(sync));
}

/* Lock held. A submission of queue signals value: append its record, or
 * disqualify the timeline when the records could no longer describe every
 * signal (see hk_gpu_waits.h). r is a current reservation; r->sync is not
 * dereferenced. */
static void
gw_timeline_note_signal_locked(struct hk_gpu_waits *gw,
                               const struct hk_queue *queue, bool ordered,
                               const struct hk_gpu_wait_reservation *r,
                               uint64_t value)
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, r->sync);
   if (!tl || tl->foreign)
      return;

   tl->lru = ++gw->timeline_clock;
   if (!ordered || !gw_timeline_eligible(r->wrapped, r->flags) ||
       (tl->queue && tl->queue != queue) || value <= tl->last_value) {
      gw_timeline_disqualify_locked(gw, r->sync);
      return;
   }

   tl->queue = queue;
   tl->last_value = value;
   if (tl->count == HK_GPU_WAIT_TIMELINE_RECORDS) {
      memmove(&tl->records[0], &tl->records[1],
              (HK_GPU_WAIT_TIMELINE_RECORDS - 1) * sizeof(tl->records[0]));
      tl->count--;
   }
   struct hk_gpu_wait_record *rec = &tl->records[tl->count++];
   rec->value = value;
   rec->generation = queue->gpu_wait_generation;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      rec->submitted[sq] = queue->sync.submitted[sq];
}

/* Lock held. A wait of a submission to queue for value: raise floor to the
 * smallest record >= value of queue's current generation. Records are in
 * increasing value order. A later record than the smallest one >= value is
 * still sound (it orders after a payload at least as large), so records of
 * an older generation are just skipped. */
static bool
gw_timeline_take_locked(struct hk_gpu_waits *gw, const struct hk_queue *queue,
                        const struct vk_sync *sync, uint64_t value,
                        uint64_t floor[HK_SYNC_NUM_SQ])
{
   struct hk_gpu_wait_timeline *tl = gw_timeline_find(gw, sync);
   if (!tl || tl->foreign || !queue || tl->queue != queue ||
       !gw_timeline_eligible_sync(sync))
      return false;

   tl->lru = ++gw->timeline_clock;
   for (unsigned i = 0; i < tl->count; ++i) {
      const struct hk_gpu_wait_record *rec = &tl->records[i];
      if (rec->value < value || rec->generation != queue->gpu_wait_generation)
         continue;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         floor[sq] = MAX2(floor[sq], rec->submitted[sq]);
      return true;
   }
   return false;
}

/* Lock held. The payload changed or left: a submission between begin and
 * end must not publish its records over it. */
static void
gw_unreserve_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (gw->reserved[i].sync == sync)
         gw->reserved[i].sync = NULL;
   }
}

/* Lock held. Opaque FD operations can fail without replacing the payload.
 * Keep the timeline disqualified so later signals cannot restart its
 * producer history. Every invalidation also makes a tracked timeline
 * foreign (hk_gpu_waits.h). */
static void
gw_invalidate_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                     bool disqualify_timeline)
{
   gw_timeline_disqualify_locked(gw, sync);
   gw_unreserve_locked(gw, sync);
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (tag)
      tag->sync = NULL;
   struct hk_sync_done_tag *dtag = gw_done_find(gw, sync);
   if (!dtag)
      return;

   if (disqualify_timeline && dtag->is_timeline) {
      *dtag = (struct hk_sync_done_tag){
         .sync = sync,
         .is_timeline = true,
         .multi_queue = true,
      };
   } else {
      dtag->sync = NULL;
   }
}

static void
gw_forget_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync)
{
   gw_invalidate_locked(gw, sync, false);
}

static void
gw_forget(struct vk_device *vk, const struct vk_sync *sync)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   simple_mtx_unlock(&gw->lock);
}

/* The sync is destroyed: forget its records and drop its timeline entry. */
static void
gw_drop(struct vk_device *vk, const struct vk_sync *sync)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   gw_timeline_drop_locked(gw, sync);
   simple_mtx_unlock(&gw->lock);
}

/* Re-initializing a vk_sync (including at an allocator-reused address) clears
 * any stale record before creating the underlying syncobj. A new timeline
 * payload is tracked from its initial value (hk_gpu_waits.h). */
static VkResult
gw_init(struct vk_device *vk, struct vk_sync *sync, uint64_t initial_value)
{
   gw_drop(vk, sync);
   VkResult result = gw_base(vk)->init(vk, sync, initial_value);

   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (result == VK_SUCCESS && gw->enabled &&
       (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)) {
      simple_mtx_lock(&gw->lock);
      gw_timeline_create_locked(gw, sync, initial_value);
      simple_mtx_unlock(&gw->lock);
   }
   return result;
}

/* The base payload operations call the DRM sync provider directly without
 * waiting for fences or calling back into the wrapper. Keep invalidation and
 * the operation under one lock so a submit cannot insert a tag between them. */
static VkResult
gw_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->signal(vk, sync, value);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->signal(vk, sync, value);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_signal_many(struct vk_device *vk, uint32_t count,
               const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->signal_many(vk, count, signals);

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < count; ++i)
      gw_forget_locked(gw, signals[i].sync);
   VkResult result = gw_base(vk)->signal_many(vk, count, signals);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_reset(struct vk_device *vk, struct vk_sync *sync)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->reset(vk, sync);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->reset(vk, sync);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_reset_many(struct vk_device *vk, uint32_t count,
              struct vk_sync *const *syncs)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->reset_many(vk, count, syncs);

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < count; ++i)
      gw_forget_locked(gw, syncs[i]);
   VkResult result = gw_base(vk)->reset_many(vk, count, syncs);
   simple_mtx_unlock(&gw->lock);
   return result;
}

/* The payload moves from src to dst, and its record with it unless shared. */
static VkResult
gw_move(struct vk_device *vk, struct vk_sync *dst, struct vk_sync *src)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->move(vk, dst, src);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, dst);
   /* Timeline records never carry: the source's payload leaves it. */
   gw_timeline_disqualify_locked(gw, src);
   VkResult result = gw_base(vk)->move(vk, dst, src);
   /* A shared payload can change elsewhere: its record never carries. */
   const bool carry =
      result == VK_SUCCESS &&
      !((vk_sync_get_flags(src) | vk_sync_get_flags(dst)) & VK_SYNC_IS_SHARED);
   struct hk_gpu_wait_tag *s = gw_find(gw, src);
   if (s)
      s->sync = carry ? dst : NULL;
   struct hk_sync_done_tag *ds = gw_done_find(gw, src);
   if (ds)
      ds->sync = carry ? dst : NULL;
   /* A wait can move the payload before its signalling submission ends
    * (threaded submit): that end publishes to the destination. */
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (gw->reserved[i].sync == src)
         gw->reserved[i].sync = carry ? dst : NULL;
   }
   simple_mtx_unlock(&gw->lock);
   return result;
}

static bool
gw_done_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & VK_SYNC_IS_SHARED);
}

static bool
gw_done_eligible_sync(const struct vk_sync *sync, enum vk_sync_flags flags)
{
   return gw_done_eligible(sync->type->signal == gw_signal, flags);
}

/* Lock held. The queue history of an evicted timeline payload is unknown. */
static void
gw_disable_timeline_locked(struct hk_gpu_waits *gw)
{
   gw->done_timeline_disabled = true;
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].is_timeline)
         gw->done_tags[i] = (struct hk_sync_done_tag){0};
   }
}

/* Lock held. Caller verified sync has completed up to `value` (ignored for
 * binary syncs). */
static void
gw_done_observe_locked(struct hk_gpu_waits *gw, const struct vk_sync *sync,
                       uint64_t value, uint64_t pre_seq)
{
   const enum vk_sync_flags flags = vk_sync_get_flags(sync);
   const bool is_timeline = flags & VK_SYNC_IS_TIMELINE;
   if (is_timeline && gw->done_timeline_disabled)
      return;

   struct hk_sync_done_tag *tag = gw_done_find(gw, sync);
   if (!tag || !tag->queue || tag->multi_queue)
      return;
   if (!gw_done_eligible_sync(sync, flags)) {
      tag->sync = NULL;
      return;
   }
   if (is_timeline) {
      if (!tag->is_timeline) {
         tag->sync = NULL;
         return;
      }
      uint64_t best_point = 0;
      for (uint8_t i = 0; i < tag->hist_count; ++i) {
         const struct hk_sync_done_entry *run = &tag->hist[i];
         if (value >= run->first_value) {
            uint64_t reached = MIN2(value, run->last_value);
            uint64_t point = run->last_point - (run->last_value - reached);
            best_point = MAX2(best_point, point);
         }
      }
      if (best_point)
         hk_queue_note_signalled(tag->queue, best_point);
   } else {
      if (tag->is_timeline) {
         tag->sync = NULL;
         return;
      }
      /* The wait may have completed on the previous binary payload. */
      if (tag->binary_point && tag->seq <= pre_seq)
         hk_queue_note_signalled(tag->queue, tag->binary_point);
   }
}

static VkResult
gw_wait(struct vk_device *vk, struct vk_sync *sync, uint64_t wait_value,
        enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   const uint64_t pre_seq = p_atomic_read(&gw->done_seq);
   VkResult result =
      gw_base(vk)->wait(vk, sync, wait_value, wait_flags, abs_timeout_ns);
   if (result == VK_SUCCESS && gw->done_enabled &&
       !(wait_flags & VK_SYNC_WAIT_PENDING)) {
      simple_mtx_lock(&gw->lock);
      gw_done_observe_locked(gw, sync, wait_value, pre_seq);
      simple_mtx_unlock(&gw->lock);
   }
   return result;
}

static VkResult
gw_wait_many(struct vk_device *vk, uint32_t wait_count,
             const struct vk_sync_wait *waits,
             enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   const uint64_t pre_seq = p_atomic_read(&gw->done_seq);
   VkResult result = gw_base(vk)->wait_many(vk, wait_count, waits, wait_flags,
                                          abs_timeout_ns);
   if (result == VK_SUCCESS && gw->done_enabled && wait_count > 0 &&
       !(wait_flags & VK_SYNC_WAIT_PENDING) &&
       (wait_count == 1 || !(wait_flags & VK_SYNC_WAIT_ANY))) {
      simple_mtx_lock(&gw->lock);
      for (uint32_t i = 0; i < wait_count; ++i)
         gw_done_observe_locked(gw, waits[i].sync, waits[i].wait_value, pre_seq);
      simple_mtx_unlock(&gw->lock);
   }
   return result;
}

static VkResult
gw_get_value(struct vk_device *vk, struct vk_sync *sync, uint64_t *value)
{
   VkResult result = gw_base(vk)->get_value(vk, sync, value);
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (result == VK_SUCCESS && gw->done_enabled) {
      simple_mtx_lock(&gw->lock);
      /* Only timeline syncs have a counter value. */
      gw_done_observe_locked(gw, sync, *value, 0);
      simple_mtx_unlock(&gw->lock);
   }
   return result;
}

static VkResult
gw_import_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->import_opaque_fd(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_invalidate_locked(gw, sync, true);
   VkResult result = gw_base(vk)->import_opaque_fd(vk, sync, fd);
   if (result == VK_SUCCESS)
      vk_sync_add_flags(sync, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_export_opaque_fd(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->export_opaque_fd(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_invalidate_locked(gw, sync, true);
   VkResult result = gw_base(vk)->export_opaque_fd(vk, sync, fd);
   /* Publish sharing before a completion tag can be added again. */
   if (result == VK_SUCCESS)
      vk_sync_add_flags(sync, VK_SYNC_IS_SHARED);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_import_sync_file(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->import_sync_file(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->import_sync_file(vk, sync, fd);
   simple_mtx_unlock(&gw->lock);
   return result;
}

static VkResult
gw_export_sync_file(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   struct hk_gpu_waits *gw = &gw_dev(vk)->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return gw_base(vk)->export_sync_file(vk, sync, fd);

   simple_mtx_lock(&gw->lock);
   gw_forget_locked(gw, sync);
   VkResult result = gw_base(vk)->export_sync_file(vk, sync, fd);
   simple_mtx_unlock(&gw->lock);
   return result;
}

void
hk_gpu_waits_wrap_type(struct vk_sync_type *type,
                       const struct vk_sync_type *base)
{
   /* vk_sync_type_is_drm_syncobj() identifies the type by its finish
    * operation, so finish stays the original: destruction is covered by
    * hk_gpu_waits_forget_destroyed(), waits consuming the record, and
    * gw_init() clearing any reused address. */
   assert(type->finish == base->finish);
   if (base->init)
      type->init = gw_init;
   if (base->signal)
      type->signal = gw_signal;
   if (base->signal_many)
      type->signal_many = gw_signal_many;
   if (base->reset)
      type->reset = gw_reset;
   if (base->reset_many)
      type->reset_many = gw_reset_many;
   if (base->move)
      type->move = gw_move;
   if (base->get_value)
      type->get_value = gw_get_value;
   if (base->wait)
      type->wait = gw_wait;
   if (base->wait_many)
      type->wait_many = gw_wait_many;
   if (base->import_opaque_fd)
      type->import_opaque_fd = gw_import_opaque_fd;
   if (base->export_opaque_fd)
      type->export_opaque_fd = gw_export_opaque_fd;
   if (base->import_sync_file)
      type->import_sync_file = gw_import_sync_file;
   if (base->export_sync_file)
      type->export_sync_file = gw_export_sync_file;
}

void
hk_gpu_waits_init(struct hk_device *dev)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   simple_mtx_init(&gw->lock, mtx_plain);
   gw->next = 0;
   gw->done_next = 0;
   p_atomic_set(&gw->done_seq, 0);
   gw->done_timeline_queue = NULL;
   gw->done_timeline_multi_queue_seen = false;
   gw->done_timeline_evicted = false;
   gw->done_timeline_disabled = false;
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i)
      gw->tags[i].sync = NULL;
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i)
      gw->done_tags[i].sync = NULL;
   gw->timeline_clock = 0;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i)
      gw->timelines[i] = (struct hk_gpu_wait_timeline){0};
   gw->reserve_next = 0;
   gw->reserve_token = 0;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i)
      gw->reserved[i].sync = NULL;

   const bool wrapped =
      hk_device_physical(dev)->syncobj_sync_type.signal == gw_signal;

   /* Needs the wrapped sync type and exact prior ordinals, which each queue
    * checks again at submission (serialized G13/G14 queues keep exact_prior
    * off). */
   gw->enabled = !dev->dev.is_virtio &&
                 (dev->dev.params.features &
                  DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) &&
                 wrapped;
   gw->done_enabled = wrapped;
}

void
hk_gpu_waits_finish(struct hk_device *dev)
{
   simple_mtx_destroy(&dev->gpu_waits.lock);
}

VkResult
hk_gpu_waits_copy_sync_payloads(struct vk_device *vk, uint32_t wait_count,
                                const struct vk_sync_wait *waits,
                                uint32_t signal_count,
                                const struct vk_sync_signal *signals)
{
   struct hk_device *dev = gw_dev(vk);
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   hk_gpu_waits_forget_waits(dev, wait_count, waits);
   if (!gw->enabled && !gw->done_enabled)
      return vk_drm_syncobj_copy_payloads(vk, wait_count, waits, signal_count,
                                          signals);

   /* The DRM copy attaches fences via transfer or sync-file ioctls without
    * calling the wrapped operations or waiting on the fences. */
   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i)
      gw_forget_locked(gw, signals[i].sync);
   VkResult result = vk_drm_syncobj_copy_payloads(vk, wait_count, waits,
                                                  signal_count, signals);
   simple_mtx_unlock(&gw->lock);
   return result;
}

/* Only a sync of the wrapped type: any other type's operations would change
 * its payload unseen. */
static bool
gw_eligible(bool wrapped, enum vk_sync_flags flags)
{
   return wrapped && !(flags & (VK_SYNC_IS_TIMELINE | VK_SYNC_IS_SHARED));
}

static bool
gw_eligible_sync(const struct vk_sync *sync)
{
   return gw_eligible(sync->type->signal == gw_signal, vk_sync_get_flags(sync));
}

void
hk_gpu_waits_forget_signals(struct hk_device *dev, uint32_t signal_count,
                            const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; ++i)
      gw_forget(&dev->vk, signals[i].sync);
}

void
hk_gpu_waits_forget_waits(struct hk_device *dev, uint32_t wait_count,
                          const struct vk_sync_wait *waits)
{
   for (uint32_t i = 0; i < wait_count; ++i)
      hk_gpu_waits_take(dev, NULL, waits[i].sync, waits[i].wait_value, NULL);
}

void
hk_gpu_waits_forget_destroyed(struct hk_device *dev, struct vk_sync *permanent,
                              struct vk_sync *temporary)
{
   if (permanent)
      gw_drop(&dev->vk, permanent);
   if (temporary)
      gw_drop(&dev->vk, temporary);
}

/* Lock held. r is a current reservation; r->sync is not dereferenced. */
static void
gw_note_signal_locked(struct hk_gpu_waits *gw, const struct hk_queue *queue,
                      unsigned ordered,
                      const struct hk_gpu_wait_reservation *r, uint64_t value)
{
   if (!gw->enabled)
      return;

   if (r->flags & VK_SYNC_IS_TIMELINE) {
      gw_timeline_note_signal_locked(
         gw, queue, ordered & HK_GPU_WAITS_ORDERED_TIMELINE, r, value);
      return;
   }

   const bool eligible = ordered & HK_GPU_WAITS_ORDERED_BINARY;
   const struct vk_sync *sync = r->sync;
   struct hk_gpu_wait_tag *tag = gw_find(gw, sync);
   if (!eligible || !gw_eligible(r->wrapped, r->flags)) {
      if (tag)
         tag->sync = NULL;
      return;
   }

   if (!tag) {
      tag = &gw->tags[gw->next];
      gw->next = (gw->next + 1) % HK_GPU_WAIT_TAGS;
   }
   *tag = (struct hk_gpu_wait_tag){
      .sync = sync,
      .queue = queue,
      .generation = queue->gpu_wait_generation,
   };
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      tag->submitted[sq] = queue->sync.submitted[sq];
}

bool
hk_gpu_waits_take(struct hk_device *dev, const struct hk_queue *queue,
                  const struct vk_sync *sync, uint64_t wait_value,
                  uint64_t floor[HK_SYNC_NUM_SQ])
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if ((!gw->enabled && !gw->done_enabled) ||
       sync->type->signal != gw_signal)
      return false;

   bool taken = false;
   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      /* A timeline wait consumes nothing: only a wait of a queue can take. */
      if (!gw->enabled || !queue)
         return false;
      simple_mtx_lock(&gw->lock);
      taken = gw_timeline_take_locked(gw, queue, sync, wait_value, floor);
      simple_mtx_unlock(&gw->lock);
      return taken;
   }

   simple_mtx_lock(&gw->lock);
   /* The wait consumes the payload before its signalling submission ends:
    * that end publishes nothing. */
   gw_unreserve_locked(gw, sync);
   const bool private = gw_eligible_sync(sync);
   struct hk_sync_done_tag *done = gw_done_find(gw, sync);
   if (done) {
      /* This payload was installed from the same cumulative queue prefix
       * that signalled_value describes. Only use observed completion:
       * a producer on another queue may still be running. */
      taken = !dev->dev.is_virtio && private && !done->is_timeline &&
              done->queue && done->binary_point &&
              p_atomic_read(&done->queue->drm.signalled_value) >=
                 done->binary_point;
      done->sync = NULL;
   }

   struct hk_gpu_wait_tag *tag = gw->enabled ? gw_find(gw, sync) : NULL;
   if (tag) {
      if (!taken && private && queue && tag->queue == queue &&
          tag->generation == queue->gpu_wait_generation) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            floor[sq] = MAX2(floor[sq], tag->submitted[sq]);
         taken = true;
      }
      /* A binary wait consumes the payload, on whichever queue it is: the
       * record never outlives it, also for a temporary payload the runtime
       * destroys after the submission. */
      tag->sync = NULL;
   }
   simple_mtx_unlock(&gw->lock);
   return taken;
}

/* Lock held. r is a current reservation; r->sync is not dereferenced. */
static void
gw_note_completion_locked(struct hk_gpu_waits *gw, struct hk_queue *queue,
                          uint64_t queue_point,
                          const struct hk_gpu_wait_reservation *r,
                          uint64_t value)
{
   if (!gw->done_enabled)
      return;

   const struct vk_sync *sync = r->sync;
   struct hk_sync_done_tag *tag = gw_done_find(gw, sync);
   const bool is_timeline = r->flags & VK_SYNC_IS_TIMELINE;
   if (!gw_done_eligible(r->wrapped, r->flags) ||
       (!is_timeline && !queue_point)) {
      if (tag)
         tag->sync = NULL;
      return;
   }

   if (is_timeline) {
      if (gw->done_timeline_disabled)
         return;
      if (!gw->done_timeline_queue)
         gw->done_timeline_queue = queue;
      else if (gw->done_timeline_queue != queue) {
         gw->done_timeline_multi_queue_seen = true;
         if (gw->done_timeline_evicted) {
            gw_disable_timeline_locked(gw);
            return;
         }
      }
   }

   if (!tag) {
      tag = &gw->done_tags[gw->done_next];
      if (tag->sync && tag->is_timeline) {
         gw->done_timeline_evicted = true;
         if (tag->multi_queue || gw->done_timeline_multi_queue_seen) {
            gw_disable_timeline_locked(gw);
            if (is_timeline)
               return;
         }
      }
      gw->done_next = (gw->done_next + 1) % HK_SYNC_DONE_TAGS;
      *tag = (struct hk_sync_done_tag){
         .sync = sync,
         .queue = queue,
         .is_timeline = is_timeline,
      };
   } else if (tag->is_timeline != is_timeline) {
      *tag = (struct hk_sync_done_tag){
         .sync = sync,
         .queue = queue,
         .is_timeline = is_timeline,
      };
   }

   if (is_timeline) {
      if (tag->queue != queue) {
         /* A second queue signalling the same timeline semaphore may
          * complete out of order relative to the first queue's points. */
         tag->multi_queue = true;
         tag->hist_count = 0;
         tag->hist_next = 0;
         return;
      }
      if (tag->multi_queue)
         return;
      /* Track the producer even when the fence does not cover a full
       * queue prefix. Such a signal can supersede earlier tracked ones. */
      if (!queue_point) {
         tag->hist_count = 0;
         tag->hist_next = 0;
         return;
      }
      if (tag->hist_count) {
         unsigned prev = (tag->hist_next + HK_SYNC_DONE_HIST - 1) %
                         HK_SYNC_DONE_HIST;
         struct hk_sync_done_entry *run = &tag->hist[prev];
         if (value && value - 1 == run->last_value &&
             queue_point - 1 == run->last_point) {
            run->last_value = value;
            run->last_point = queue_point;
            return;
         }
      }
      tag->hist[tag->hist_next] = (struct hk_sync_done_entry){
         .first_value = value,
         .last_value = value,
         .last_point = queue_point,
      };
      tag->hist_next = (tag->hist_next + 1) % HK_SYNC_DONE_HIST;
      if (tag->hist_count < HK_SYNC_DONE_HIST)
         tag->hist_count++;
   } else {
      tag->queue = queue;
      tag->multi_queue = false;
      tag->binary_point = queue_point;
      tag->seq = p_atomic_inc_return(&gw->done_seq);
   }
}

/* Lock held. */
static void
gw_reserve_locked(struct hk_gpu_waits *gw, uint64_t token,
                  const struct vk_sync *sync)
{
   struct hk_gpu_wait_reservation *r = NULL;
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      if (!gw->reserved[i].sync) {
         r = &gw->reserved[i];
         break;
      }
   }
   if (!r) {
      r = &gw->reserved[gw->reserve_next];
      gw->reserve_next = (gw->reserve_next + 1) % HK_GPU_WAIT_RESERVATIONS;
      /* The evicted signal's end publishes nothing. For a timeline that
       * could hide a second queue signalling it. */
      if (r->flags & VK_SYNC_IS_TIMELINE) {
         gw_timeline_disqualify_locked(gw, r->sync);
         if (!gw->done_timeline_disabled)
            gw_disable_timeline_locked(gw);
      }
   }
   *r = (struct hk_gpu_wait_reservation){
      .sync = sync,
      .signal = sync,
      .token = token,
      .wrapped = sync->type->signal == gw_signal,
      .flags = vk_sync_get_flags(sync),
   };
}

/* Lock held. The current reservation of a signal of the submission. */
static struct hk_gpu_wait_reservation *
gw_reservation_find(struct hk_gpu_waits *gw, uint64_t token,
                    const struct vk_sync *signal)
{
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      struct hk_gpu_wait_reservation *r = &gw->reserved[i];
      if (r->sync && r->token == token && r->signal == signal)
         return r;
   }
   return NULL;
}

uint64_t
hk_gpu_waits_begin_submit(struct hk_device *dev, uint32_t signal_count,
                          const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return 0;

   simple_mtx_lock(&gw->lock);
   const uint64_t token = ++gw->reserve_token;
   for (uint32_t i = 0; i < signal_count; ++i) {
      const struct vk_sync *sync = signals[i].sync;
      /* A binary signal also drops the reservation of an earlier signal of
       * the payload it replaces. */
      if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
         gw_forget_locked(gw, sync);
      gw_reserve_locked(gw, token, sync);
   }
   simple_mtx_unlock(&gw->lock);
   return token;
}

static void
gw_forget_submit_signals_locked(struct hk_gpu_waits *gw, uint32_t signal_count,
                                const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; ++i) {
      const struct vk_sync *sync = signals[i].sync;
      gw_forget_locked(gw, sync);
      /* A failed transfer can have installed some of the output fences. */
      if (!gw->done_timeline_disabled &&
          (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
         gw_disable_timeline_locked(gw);
   }
}

void
hk_gpu_waits_forget_submit_signals(struct hk_device *dev, uint32_t signal_count,
                                  const struct vk_sync_signal *signals)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   gw_forget_submit_signals_locked(gw, signal_count, signals);
   simple_mtx_unlock(&gw->lock);
}

/* The signals' payloads are installed (or failed) and the application may
 * already have destroyed their vk_syncs: only the reservations are read. */
void
hk_gpu_waits_end_submit(struct hk_device *dev, struct hk_queue *queue,
                        uint64_t token, uint32_t signal_count,
                        const struct vk_sync_signal *signals, VkResult result,
                        unsigned ordered, uint64_t queue_point)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!signal_count || (!gw->enabled && !gw->done_enabled))
      return;

   simple_mtx_lock(&gw->lock);
   for (uint32_t i = 0; i < signal_count; ++i) {
      struct hk_gpu_wait_reservation *r =
         token ? gw_reservation_find(gw, token, signals[i].sync) : NULL;
      if (result == VK_SUCCESS) {
         if (!r)
            continue;
         gw_note_signal_locked(gw, queue, ordered, r, signals[i].signal_value);
         gw_note_completion_locked(gw, queue, queue_point, r,
                                   signals[i].signal_value);
         r->sync = NULL;
         continue;
      }

      /* A failed transfer can have installed some of the output fences.
       * Without a reservation the signal may have been a timeline; with
       * token 0 the caller forgot the signals before installing them. */
      const bool timeline = r ? (r->flags & VK_SYNC_IS_TIMELINE) : token != 0;
      gw_forget_locked(gw, r ? r->sync : signals[i].sync);
      if (timeline && !gw->done_timeline_disabled)
         gw_disable_timeline_locked(gw);
   }
   simple_mtx_unlock(&gw->lock);
}

void
hk_gpu_waits_clear_queue(struct hk_device *dev, const struct hk_queue *queue)
{
   struct hk_gpu_waits *gw = &dev->gpu_waits;
   if (!gw->enabled && !gw->done_enabled)
      return;

   simple_mtx_lock(&gw->lock);
   if (gw->done_timeline_queue == queue) {
      gw->done_timeline_queue = NULL;
      gw->done_timeline_multi_queue_seen = true;
      if (gw->done_timeline_evicted)
         gw_disable_timeline_locked(gw);
   }
   for (unsigned i = 0; i < HK_GPU_WAIT_TAGS; ++i) {
      if (gw->tags[i].queue == queue) {
         gw->tags[i].sync = NULL;
         gw->tags[i].queue = NULL;
      }
   }
   /* A queue created later at this address restarts its generations. */
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      struct hk_gpu_wait_timeline *tl = &gw->timelines[i];
      if (tl->sync && tl->queue == queue)
         gw_timeline_disqualify_locked(gw, tl->sync);
   }
   for (unsigned i = 0; i < HK_SYNC_DONE_TAGS; ++i) {
      if (gw->done_tags[i].queue == queue) {
         struct hk_sync_done_tag *tag = &gw->done_tags[i];
         /* Keep multi-queue provenance until the payload changes or the
          * ring evicts this record and disables timeline tracking. */
         if (!tag->multi_queue)
            tag->sync = NULL;
         tag->queue = NULL;
      }
   }
   simple_mtx_unlock(&gw->lock);
}
