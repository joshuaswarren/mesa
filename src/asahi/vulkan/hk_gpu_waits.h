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
 */

#define HK_GPU_WAIT_TAGS 32
#define HK_SYNC_DONE_TAGS 32
#define HK_SYNC_DONE_HIST 8

struct hk_gpu_wait_tag {
   const struct vk_sync *sync;
   const struct hk_queue *queue;
   uint64_t generation;
   uint64_t submitted[HK_SYNC_NUM_SQ];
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

/* A signal of a submission between hk_gpu_waits_begin_submit() and
 * hk_gpu_waits_end_submit(). Records and observers ignore it. */
struct hk_gpu_wait_reservation {
   /* Holds the payload now: the signal, or the temporary it moved to. NULL
    * when the slot is free. Only ever compared, never dereferenced. */
   const struct vk_sync *sync;
   /* The submission's signal, which end looks the reservation up by. */
   const struct vk_sync *signal;
   uint64_t token;
   /* The signal's type and flags at begin, while the submission still
    * holds it: end must not read the vk_sync, which the application can
    * destroy once the payload is installed. */
   bool wrapped;
   enum vk_sync_flags flags;
};

#define HK_GPU_WAIT_RESERVATIONS 64

struct hk_gpu_waits {
   bool enabled;
   bool done_enabled;
   simple_mtx_t lock;
   unsigned next;
   unsigned done_next;
   unsigned reserve_next;
   uint64_t reserve_token;
   uint64_t done_seq;
   const struct hk_queue *done_timeline_queue;
   bool done_timeline_multi_queue_seen;
   bool done_timeline_evicted;
   bool done_timeline_disabled;
   struct hk_gpu_wait_tag tags[HK_GPU_WAIT_TAGS];
   struct hk_sync_done_tag done_tags[HK_SYNC_DONE_TAGS];
   struct hk_gpu_wait_reservation reserved[HK_GPU_WAIT_RESERVATIONS];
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

/* A semaphore or fence is destroyed: forget its payloads. */
void hk_gpu_waits_forget_destroyed(struct hk_device *dev,
                                   struct vk_sync *permanent,
                                   struct vk_sync *temporary);

/* Consume the records of a binary wait. No input sync is needed when
 * the producer's completion has been observed, or when the waiting queue
 * can express the dependency by raising floor to its own ordinals. Pass
 * NULL for queue and floor when only the completion proof is usable. */
bool hk_gpu_waits_take(struct hk_device *dev, const struct hk_queue *queue,
                       const struct vk_sync *sync,
                       uint64_t floor[HK_SYNC_NUM_SQ]);

/* Around a submission that installs signal payloads: begin drops the
 * records of its binary signals before the payloads can change and reserves
 * each signal; end publishes the new records once they are installed (or
 * forgets them on failure). Each takes the tracker lock briefly; the lock is
 * not held across the installation, so submissions to other queues and host
 * waits do not wait for the kernel. Until end, a wait that completes on a
 * new binary payload finds no record and credits nothing. Timeline records
 * are kept: a timeline reaches a value only after every earlier point, so a
 * wait credits only points it has passed. A zero queue_point records
 * timeline provenance only.
 *
 * Without the lock across the installation, ends can run out of payload
 * order (threaded submit: a later submission on another queue waits on the
 * new payload, signals the semaphore again and ends first), and the
 * application can destroy a signalled fence before end. So end publishes a
 * signal's records only while its reservation is current, and then reads
 * only what begin saved. Every other change of the payload drops the
 * reservation, like the records: init, signal, reset, imports, exports,
 * copies, destruction, a wait taking it, and a later begin of a binary
 * signal. A move carries it to the destination with the records. begin
 * returns the submission's token for end; 0 when nothing is tracked. */
uint64_t hk_gpu_waits_begin_submit(struct hk_device *dev,
                                   uint32_t signal_count,
                                   const struct vk_sync_signal *signals);
void hk_gpu_waits_forget_submit_signals(struct hk_device *dev,
                                       uint32_t signal_count,
                                       const struct vk_sync_signal *signals);
void hk_gpu_waits_end_submit(struct hk_device *dev, struct hk_queue *queue,
                             uint64_t token, uint32_t signal_count,
                             const struct vk_sync_signal *signals,
                             VkResult result, bool binary_eligible,
                             uint64_t queue_point);

/* A queue is being destroyed: drop every record referencing it. */
void hk_gpu_waits_clear_queue(struct hk_device *dev,
                              const struct hk_queue *queue);
