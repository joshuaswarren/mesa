/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/simple_mtx.h"
#include "vk_sync.h"

#include "hk_sync.h"

struct hk_device;
struct hk_queue;

/* Binary semaphore waits on work of the same queue, ordered on the GPU.
 *
 * A binary semaphore wait is an input sync of the kernel submission, which
 * the kernel holds on the host until the fence signals: the GPU finishes the
 * producer, the interrupt signals the fence, a scheduler worker wakes and
 * only then passes the consumer to the firmware. Layers and workloads that
 * chain submissions on one queue through binary semaphores (for instance an
 * overlay drawing after the frame and waiting on the frame's semaphore) pay
 * that host round trip on every wait.
 *
 * When the semaphore was last signalled by a submission of this same queue,
 * the wait means "after all commands this queue had submitted then". With
 * exact prior ordinals (DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) that is a
 * prefix the kernel orders on the GPU (in firmware, for producers already
 * published). Such a wait is left out of the kernel's input syncs and becomes
 * a prior floor of every command of the waiting submission
 * (hk_sync_queue::wait_floor).
 *
 * The device remembers, per binary vk_sync, the queue and ordinals of the
 * submission that signalled it last. Every other way a payload can change or
 * leave the device forgets it: the sync type's init, signal, reset, move
 * (which carries it to the destination for non-shared payloads), imports, and
 * exports; the device's copy_sync_payloads; and empty submissions, whose
 * signals also cover their waits. Every binary wait, on any queue, consumes
 * it. Destroying a semaphore or fence forgets its payloads
 * (hk_DestroySemaphore, hk_DestroyFence); the sync type's finish stays the
 * original one, because vk_sync_type_is_drm_syncobj() compares it. Shared
 * payloads (opaque FD export or import: VK_SYNC_IS_SHARED) can change
 * elsewhere and never take this path.
 *
 * Timeline semaphore waits on work of the same queue take the same path.
 * vkd3d-proton backs every D3D12 fence with a timeline semaphore, so a
 * queue waiting on a fence it signalled itself pays the host round trip of
 * a kernel input sync on every such wait. A timeline wait for value v is
 * satisfied once the payload reaches v, and a valid payload only grows: a
 * signal operation must set a value above the current one. So once a
 * submission S that signals a value w >= v completes, the payload is at
 * least w >= v, and a wait ordered after all of S's commands is ordered
 * after the payload reaching v (or later, never earlier). When S was
 * submitted to this same queue, earlier than the waiting submission, that
 * order costs no deadlock: the kernel runs the queue's jobs in submission
 * order anyway, so S never waits for the waiter.
 *
 * The device keeps an entry per timeline vk_sync from its init, holding the
 * last HK_GPU_WAIT_TIMELINE_RECORDS signals of HK submissions with their
 * queue generation and ordinals. A wait for v takes the record with the
 * smallest value >= v in the queue's current generation. Being strict, a
 * timeline is lowered only while every signal since its init came from
 * submissions of one queue whose ordinals cover them, in increasing value
 * order. Anything else marks it foreign until it is destroyed: a host
 * signal, a signal from another queue or from a submission whose ordinals do
 * not cover it, a value at or below an earlier one, a failed submission, a
 * reset, a move, a payload copy, an import, an export, and the destruction
 * of its queue. A timeline whose entry the table evicted, or that was
 * initialized while the tracker was off, has no entry and is never lowered.
 * Waits never consume a timeline record. CPU waits are unchanged.
 */

#define HK_GPU_WAIT_TAGS 32
#define HK_SYNC_DONE_TAGS 32
#define HK_SYNC_DONE_HIST 8
#define HK_GPU_WAIT_TIMELINES 64
#define HK_GPU_WAIT_TIMELINE_RECORDS 4

/* Which signals of a submission its ordinals cover, for
 * hk_gpu_waits_end_submit(). A submission without control streams covers
 * its timeline signals while exact prior tracking is active on the primary
 * queue; any waits it transferred remain enforced by empty_wait_point until
 * observed complete. */
#define HK_GPU_WAITS_ORDERED_BINARY   (1u << 0)
#define HK_GPU_WAITS_ORDERED_TIMELINE (1u << 1)
#define HK_GPU_WAITS_ORDERED_ALL \
   (HK_GPU_WAITS_ORDERED_BINARY | HK_GPU_WAITS_ORDERED_TIMELINE)

struct hk_gpu_wait_tag {
   const struct vk_sync *sync;
   const struct hk_queue *queue;
   uint64_t generation;
   uint64_t submitted[HK_SYNC_NUM_SQ];
};

/* One signal of a timeline by a submission of hk_gpu_wait_timeline::queue:
 * the payload is at least value once every command up to these ordinals of
 * that queue's generation has completed. */
struct hk_gpu_wait_record {
   uint64_t value;
   uint64_t generation;
   uint64_t submitted[HK_SYNC_NUM_SQ];
};

struct hk_gpu_wait_timeline {
   const struct vk_sync *sync;
   /* The only queue that has signalled the payload, NULL before the first
    * signal and once foreign. */
   const struct hk_queue *queue;
   /* The initial value, then the highest value signalled. */
   uint64_t last_value;
   /* Table replacement: the tracker clock at the last use. */
   uint64_t lru;
   /* Never lowered again until destroyed (or initialized anew). */
   bool foreign;
   /* Records in increasing value order, oldest first. */
   uint8_t count;
   struct hk_gpu_wait_record records[HK_GPU_WAIT_TIMELINE_RECORDS];
};

struct hk_sync_done_entry {
   /* Every value in this interval was signalled at consecutive queue points. */
   uint64_t first_value;
   uint64_t last_value;
   uint64_t last_point;
};

struct hk_sync_done_tag {
   const struct vk_sync *sync;
   struct hk_queue *queue;
   bool is_timeline;
   bool multi_queue;
   uint64_t binary_point;
   uint64_t seq;
   uint8_t hist_next;
   uint8_t hist_count;
   struct hk_sync_done_entry hist[HK_SYNC_DONE_HIST];
};

struct hk_gpu_waits {
   bool enabled;
   bool done_enabled;
   simple_mtx_t lock;
   unsigned next;
   unsigned done_next;
   uint64_t done_seq;
   const struct hk_queue *done_timeline_queue;
   bool done_timeline_multi_queue_seen;
   bool done_timeline_evicted;
   bool done_timeline_disabled;
   struct hk_gpu_wait_tag tags[HK_GPU_WAIT_TAGS];
   struct hk_sync_done_tag done_tags[HK_SYNC_DONE_TAGS];
   uint64_t timeline_clock;
   struct hk_gpu_wait_timeline timelines[HK_GPU_WAIT_TIMELINES];
};

/* Wrap a drm_syncobj sync type's payload-changing operations. The finish
 * operation stays vk_drm_syncobj_finish, so vk_sync_type_is_drm_syncobj()
 * still holds. base keeps the original operations. */
void hk_gpu_waits_wrap_type(struct vk_sync_type *type,
                            const struct vk_sync_type *base);

void hk_gpu_waits_init(struct hk_device *dev);
void hk_gpu_waits_finish(struct hk_device *dev);

/* The device's copy_sync_payloads: forgets the signals, consumes waits, then
 * copies. */
VkResult hk_gpu_waits_copy_sync_payloads(struct vk_device *vk,
                                         uint32_t wait_count,
                                         const struct vk_sync_wait *waits,
                                         uint32_t signal_count,
                                         const struct vk_sync_signal *signals);

void hk_gpu_waits_forget_signals(struct hk_device *dev, uint32_t signal_count,
                                 const struct vk_sync_signal *signals);

/* Binary waits consume their records, whatever queue signalled them. */
void hk_gpu_waits_forget_waits(struct hk_device *dev, uint32_t wait_count,
                               const struct vk_sync_wait *waits);

/* A semaphore or fence is destroyed: forget its payloads, and drop the
 * entries of its timelines. */
void hk_gpu_waits_forget_destroyed(struct hk_device *dev,
                                   struct vk_sync *permanent,
                                   struct vk_sync *temporary);

/* A wait of a submission to queue. Binary: if queue signalled it last, raise
 * floor to that submission's ordinals and return true; the wait then needs
 * no input sync. Any record of the sync is consumed. Timeline: if a record
 * of queue's current generation has a value >= wait_value, raise floor to
 * the ordinals of the smallest such and return true; nothing is consumed.
 * queue may be NULL. */
bool hk_gpu_waits_take(struct hk_device *dev, const struct hk_queue *queue,
                       const struct vk_sync *sync, uint64_t wait_value,
                       uint64_t floor[HK_SYNC_NUM_SQ]);

/* Hold the tracker lock across fence installation and publication of its
 * tags. This also orders observation, reset, export and destruction with
 * the publication. A zero queue_point records timeline provenance only. */
void hk_gpu_waits_begin_submit(struct hk_device *dev, uint32_t signal_count);
void hk_gpu_waits_forget_submit_signals(struct hk_device *dev,
                                       uint32_t signal_count,
                                       const struct vk_sync_signal *signals);
/* ordered: HK_GPU_WAITS_ORDERED_* for the signals queue's ordinals cover. */
void hk_gpu_waits_end_submit(struct hk_device *dev, struct hk_queue *queue,
                             uint32_t signal_count,
                             const struct vk_sync_signal *signals,
                             VkResult result, unsigned ordered,
                             uint64_t queue_point);

/* A queue is being destroyed: drop every record referencing it. */
void hk_gpu_waits_clear_queue(struct hk_device *dev,
                              const struct hk_queue *queue);
