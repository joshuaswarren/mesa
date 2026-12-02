/*
 * Copyright © 2021 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "vk_sync.h"

#include <assert.h>
#include <string.h>

#include "util/futex.h"
#if !UTIL_FUTEX_SUPPORTED
#include "c11/threads.h"
#endif
#include "util/stack_array.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/macros.h"
#include "util/os_time.h"

#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_sync_binary.h"
#include "vk_sync_dummy.h"
#include "vk_sync_timeline.h"

static void
vk_sync_type_validate(const struct vk_sync_type *type)
{
   assert(type->init);
   assert(type->finish);

   assert(type->features & (VK_SYNC_FEATURE_BINARY |
                            VK_SYNC_FEATURE_TIMELINE));

   if (type->features & VK_SYNC_FEATURE_TIMELINE) {
      assert(type->features & VK_SYNC_FEATURE_GPU_WAIT);
      assert(type->features & VK_SYNC_FEATURE_CPU_WAIT);
      assert(type->features & VK_SYNC_FEATURE_CPU_SIGNAL);
      assert(type->features & (VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL |
                               VK_SYNC_FEATURE_WAIT_PENDING));
      assert(type->signal);
      assert(type->get_value);
   }

   if (!(type->features & VK_SYNC_FEATURE_BINARY)) {
      assert(!(type->features & (VK_SYNC_FEATURE_GPU_MULTI_WAIT |
                                 VK_SYNC_FEATURE_CPU_RESET)));
      assert(!type->import_sync_file);
      assert(!type->export_sync_file);
   }

   if (type->features & VK_SYNC_FEATURE_CPU_WAIT) {
      assert(type->wait || type->wait_many);
   } else {
      assert(!(type->features & (VK_SYNC_FEATURE_WAIT_ANY |
                                 VK_SYNC_FEATURE_WAIT_PENDING)));
   }

   if (type->features & VK_SYNC_FEATURE_GPU_MULTI_WAIT)
      assert(type->features & VK_SYNC_FEATURE_GPU_WAIT);

   if (type->features & VK_SYNC_FEATURE_CPU_RESET)
      assert(type->reset);

   if (type->features & VK_SYNC_FEATURE_CPU_SIGNAL)
      assert(type->signal);
}

bool
vk_sync_is_private(const struct vk_sync *sync)
{
   return !(vk_sync_get_flags(sync) & (VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED)) &&
          !vk_sync_type_is_vk_sync_timeline(sync->type) &&
          !vk_sync_type_is_vk_sync_binary(sync->type);
}

#define VK_SYNC_PENDING_WAITERS_BIT (1u << 31)

#if UTIL_FUTEX_SUPPORTED
static uint32_t vk_sync_pending_wake_seq;
#endif

uint64_t
vk_sync_pending_token(struct vk_sync *sync)
{
   return p_atomic_read_u64(&sync->pending_value);
}

uint64_t
vk_sync_pending_begin(struct vk_sync *sync)
{
   ASSERTED uint32_t cur = p_atomic_inc_return(&sync->pending_submit_count);
   assert((cur & ~VK_SYNC_PENDING_WAITERS_BIT) > 0);
   return vk_sync_pending_token(sync);
}

void
vk_sync_note_pending(struct vk_sync *sync, uint64_t value, uint64_t token)
{
   if (!vk_sync_is_private(sync))
      return;

   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      uint64_t cur = p_atomic_read_u64(&sync->pending_value);
      while (value > cur) {
         uint64_t prev = p_atomic_cmpxchg(&sync->pending_value, cur, value);
         if (prev == cur)
            break;
         cur = prev;
      }
   } else {
      /* Only mark the generation the signal started in.  If a reset, move
       * or import cleared the sync after the token was taken, the payload
       * may no longer hold this signal and the clear wins.
       */
      p_atomic_cmpxchg(&sync->pending_value, token, token | 1);
   }
}

void
vk_sync_pending_end(struct vk_sync *sync, bool note, uint64_t value,
                    uint64_t token)
{
   if (note)
      vk_sync_note_pending(sync, value, token);

   uint32_t cur = p_atomic_dec_return(&sync->pending_submit_count);
   assert((cur & ~VK_SYNC_PENDING_WAITERS_BIT) !=
          (VK_SYNC_PENDING_WAITERS_BIT - 1));

   if (unlikely(cur == VK_SYNC_PENDING_WAITERS_BIT)) {
      /* sync may be destroyed and freed as soon as our decrement becomes
       * visible, so do not touch sync after this point.  Wake any waiting
       * vk_sync_finish() through the shared wake sequence instead.
       */
#if UTIL_FUTEX_SUPPORTED
      p_atomic_inc(&vk_sync_pending_wake_seq);
      futex_wake(&vk_sync_pending_wake_seq, INT32_MAX);
#endif
   }
}

static void
vk_sync_wait_pending_notes(struct vk_sync *sync)
{
   if (likely((p_atomic_read(&sync->pending_submit_count) &
               ~VK_SYNC_PENDING_WAITERS_BIT) == 0))
      return;

   for (;;) {
#if UTIL_FUTEX_SUPPORTED
      uint32_t wake_seq = p_atomic_read(&vk_sync_pending_wake_seq);
#endif
      uint32_t cur = p_atomic_read(&sync->pending_submit_count);

      while ((cur & ~VK_SYNC_PENDING_WAITERS_BIT) != 0 &&
             !(cur & VK_SYNC_PENDING_WAITERS_BIT)) {
         uint32_t prev = p_atomic_cmpxchg(&sync->pending_submit_count, cur,
                                          cur | VK_SYNC_PENDING_WAITERS_BIT);
         if (prev == cur) {
            cur |= VK_SYNC_PENDING_WAITERS_BIT;
            break;
         }
         cur = prev;
      }

      if ((cur & ~VK_SYNC_PENDING_WAITERS_BIT) == 0)
         return;

#if UTIL_FUTEX_SUPPORTED
      futex_wait(&vk_sync_pending_wake_seq, wake_seq, NULL);
#else
      thrd_yield();
#endif
   }
}

static void
vk_sync_note_cpu_signal(struct vk_sync *sync, uint64_t value)
{
   if (!vk_sync_is_private(sync) ||
       !(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
      return;

   uint64_t cur = p_atomic_read_u64(&sync->cpu_signaled_value);
   while (value > cur) {
      uint64_t prev = p_atomic_cmpxchg(&sync->cpu_signaled_value, cur, value);
      if (prev == cur)
         break;
      cur = prev;
   }
}

void
vk_sync_note_gpu_signal(struct vk_sync *sync)
{
   if (!p_atomic_read_relaxed(&sync->has_gpu_signal))
      p_atomic_set(&sync->has_gpu_signal, 1);
}

void
vk_sync_clear_pending(struct vk_sync *sync)
{
   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      p_atomic_set(&sync->has_gpu_signal, 1);
      p_atomic_set_u64(&sync->pending_value, 0);
      return;
   }

   /* Move to the next unmarked generation, so that any signal whose token
    * predates this clear can no longer mark the sync pending.
    */
   uint64_t cur = p_atomic_read_u64(&sync->pending_value);
   for (;;) {
      uint64_t prev = p_atomic_cmpxchg(&sync->pending_value, cur,
                                       (cur | 1) + 1);
      if (prev == cur)
         break;
      cur = prev;
   }
}

bool
vk_sync_wait_is_known_pending(struct vk_sync *sync,
                              uint64_t wait_value)
{
   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE) {
      if (wait_value == 0)
         return true;
      if (!vk_sync_is_private(sync))
         return false;
      return p_atomic_read_u64(&sync->pending_value) >= wait_value;
   }

   if (!vk_sync_is_private(sync))
      return false;

   return p_atomic_read_u64(&sync->pending_value) & 1;
}

VkResult
vk_sync_init(struct vk_device *device,
             struct vk_sync *sync,
             const struct vk_sync_type *type,
             enum vk_sync_flags flags,
             uint64_t initial_value)
{
   vk_sync_type_validate(type);

   if (flags & VK_SYNC_IS_TIMELINE)
      assert(type->features & VK_SYNC_FEATURE_TIMELINE);
   else
      assert(type->features & VK_SYNC_FEATURE_BINARY);

   assert(type->size >= sizeof(*sync));
   memset(sync, 0, type->size);
   sync->type = type;
   sync->flags = flags;

   VkResult result = type->init(device, sync, initial_value);
   if (likely(result == VK_SUCCESS) && initial_value != 0) {
      vk_sync_note_cpu_signal(sync, initial_value);
      vk_sync_note_pending(sync, initial_value, 0);
   }

   return result;
}

void
vk_sync_finish(struct vk_device *device,
               struct vk_sync *sync)
{
   vk_sync_wait_pending_notes(sync);
   sync->type->finish(device, sync);
}

VkResult
vk_sync_create(struct vk_device *device,
               const struct vk_sync_type *type,
               enum vk_sync_flags flags,
               uint64_t initial_value,
               struct vk_sync **sync_out)
{
   struct vk_sync *sync;

   sync = vk_alloc(&device->alloc, type->size, 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (sync == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_sync_init(device, sync, type, flags, initial_value);
   if (result != VK_SUCCESS) {
      vk_free(&device->alloc, sync);
      return result;
   }

   *sync_out = sync;

   return VK_SUCCESS;
}

void
vk_sync_destroy(struct vk_device *device,
                struct vk_sync *sync)
{
   vk_sync_finish(device, sync);
   vk_free(&device->alloc, sync);
}

static void
assert_signal_valid(struct vk_sync *sync, uint64_t value)
{
   assert(sync->type->features & VK_SYNC_FEATURE_CPU_SIGNAL);

   if (vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)
      assert(value > 0);
   else
      assert(value == 0);
}

VkResult
vk_sync_signal(struct vk_device *device,
               struct vk_sync *sync,
               uint64_t value)
{
   assert_signal_valid(sync, value);
   const uint64_t token = vk_sync_pending_begin(sync);
   VkResult result = sync->type->signal(device, sync, value);
   if (likely(result == VK_SUCCESS))
      vk_sync_note_cpu_signal(sync, value);
   vk_sync_pending_end(sync, likely(result == VK_SUCCESS), value, token);
   return result;
}

static bool
can_signal_many(struct vk_device *device,
                uint32_t signal_count,
                const struct vk_sync_signal *signals)
{
   if (signals[0].sync->type->signal_many == NULL)
      return false;

   /* If we only have one sync type, there's no need to check everything */
   if (device->physical->supported_sync_types[1] == NULL) {
      assert(signals[0].sync->type == device->physical->supported_sync_types[0]);
      return true;
   }

   for (uint32_t i = 1; i < signal_count; i++) {
      if (signals[i].sync->type != signals[0].sync->type)
         return false;
   }

   return true;
}

VkResult
vk_sync_signal_many(struct vk_device *device,
                    uint32_t signal_count,
                    const struct vk_sync_signal *signals)
{
   if (signal_count == 0)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < signal_count; i++)
      assert_signal_valid(signals[i].sync, signals[i].signal_value);

   if (can_signal_many(device, signal_count, signals)) {
      STACK_ARRAY(uint64_t, tokens, signal_count);
      for (uint32_t i = 0; i < signal_count; i++)
         tokens[i] = vk_sync_pending_begin(signals[i].sync);

      VkResult result =
         signals[0].sync->type->signal_many(device, signal_count, signals);
      for (uint32_t i = 0; i < signal_count; i++) {
         if (likely(result == VK_SUCCESS))
            vk_sync_note_cpu_signal(signals[i].sync, signals[i].signal_value);
         vk_sync_pending_end(signals[i].sync, likely(result == VK_SUCCESS),
                             signals[i].signal_value, tokens[i]);
      }
      STACK_ARRAY_FINISH(tokens);
      return result;
   }

   for (uint32_t i = 0; i < signal_count; i++) {
      VkResult result = vk_sync_signal(device, signals[i].sync,
                                       signals[i].signal_value);
      if (unlikely(result != VK_SUCCESS))
         return result;
   }

   return VK_SUCCESS;
}

VkResult
vk_sync_get_value(struct vk_device *device,
                  struct vk_sync *sync,
                  uint64_t *value)
{
   assert(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE);
   return sync->type->get_value(device, sync, value);
}

static void
assert_reset_valid(struct vk_sync *sync)
{
   assert(sync->type->features & VK_SYNC_FEATURE_CPU_RESET);
   assert(!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE));
}

VkResult
vk_sync_reset(struct vk_device *device,
              struct vk_sync *sync)
{
   assert_reset_valid(sync);
   vk_sync_clear_pending(sync);
   VkResult result = sync->type->reset(device, sync);
   vk_sync_clear_pending(sync);
   return result;
}

static bool
can_reset_many(struct vk_device *device,
               uint32_t sync_count,
               struct vk_sync *const *syncs)
{
   if (syncs[0]->type->reset_many == NULL)
      return false;

   if (device->physical->supported_sync_types[1] == NULL) {
      assert(syncs[0]->type == device->physical->supported_sync_types[0]);
      return true;
   }

   for (uint32_t i = 1; i < sync_count; i++) {
      if (syncs[i]->type != syncs[0]->type)
         return false;
   }

   return true;
}

VkResult
vk_sync_reset_many(struct vk_device *device,
                   uint32_t sync_count,
                   struct vk_sync *const *syncs)
{
   if (sync_count == 0)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < sync_count; i++) {
      assert_reset_valid(syncs[i]);
      vk_sync_clear_pending(syncs[i]);
   }

   VkResult result = VK_SUCCESS;
   if (can_reset_many(device, sync_count, syncs)) {
      result = syncs[0]->type->reset_many(device, sync_count, syncs);
   } else {
      for (uint32_t i = 0; i < sync_count; i++) {
         result = syncs[i]->type->reset(device, syncs[i]);
         if (unlikely(result != VK_SUCCESS))
            break;
      }
   }

   for (uint32_t i = 0; i < sync_count; i++)
      vk_sync_clear_pending(syncs[i]);

   return result;
}

VkResult vk_sync_move(struct vk_device *device,
                      struct vk_sync *dst,
                      struct vk_sync *src)
{
   assert(!(vk_sync_get_flags(dst) & VK_SYNC_IS_TIMELINE));
   assert(!(vk_sync_get_flags(src) & VK_SYNC_IS_TIMELINE));
   assert(dst->type == src->type);

   vk_sync_clear_pending(dst);
   vk_sync_clear_pending(src);
   VkResult result = src->type->move(device, dst, src);
   vk_sync_clear_pending(dst);
   vk_sync_clear_pending(src);
   return result;
}

static void
assert_valid_wait(struct vk_sync *sync,
                  uint64_t wait_value,
                  enum vk_sync_wait_flags wait_flags)
{
   assert(sync->type->features & VK_SYNC_FEATURE_CPU_WAIT);

   if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
      assert(wait_value == 0);

   if (wait_flags & VK_SYNC_WAIT_PENDING)
      assert(sync->type->features & VK_SYNC_FEATURE_WAIT_PENDING);
}

static uint64_t
get_max_abs_timeout_ns(void)
{
   /* Submit workers and host waits can read the option concurrently. */
   static int max_timeout_ms = -1;
   int timeout_ms = p_atomic_read(&max_timeout_ms);
   if (timeout_ms < 0) {
      timeout_ms = debug_get_num_option("MESA_VK_MAX_TIMEOUT", 0);
      p_atomic_set(&max_timeout_ms, timeout_ms);
   }

   if (timeout_ms == 0)
      return UINT64_MAX;
   else
      return os_time_get_absolute_timeout(timeout_ms * 1000000ull);
}

/* A sync backend can report loss before the device status callback sees it.
 * Publish it here, including for polls. Only host entrypoints can join
 * submitters, since a worker or inline flusher can itself be waiting here.
 */
static VkResult
vk_sync_wait_result(struct vk_device *device, VkResult result)
{
   if (unlikely(result == VK_ERROR_DEVICE_LOST && !vk_device_is_lost_no_report(device)))
      return vk_device_set_lost(device, "Sync wait reported device loss");

   return result;
}

static VkResult
__vk_sync_wait(struct vk_device *device,
               struct vk_sync *sync,
               uint64_t wait_value,
               enum vk_sync_wait_flags wait_flags,
               uint64_t abs_timeout_ns)
{
   assert_valid_wait(sync, wait_value, wait_flags);

   /* This doesn't make sense for a single wait */
   assert(!(wait_flags & VK_SYNC_WAIT_ANY));

   VkResult result;
   if (sync->type->wait) {
      result = sync->type->wait(device, sync, wait_value, wait_flags, abs_timeout_ns);
   } else {
      struct vk_sync_wait wait = {
         .sync = sync,
         .stage_mask = ~(VkPipelineStageFlags2)0,
         .wait_value = wait_value,
      };
      result = sync->type->wait_many(device, 1, &wait, wait_flags, abs_timeout_ns);
   }
   return vk_sync_wait_result(device, result);
}

VkResult
vk_sync_wait(struct vk_device *device,
             struct vk_sync *sync,
             uint64_t wait_value,
             enum vk_sync_wait_flags wait_flags,
             uint64_t abs_timeout_ns)
{
   uint64_t max_abs_timeout_ns = get_max_abs_timeout_ns();
   if (abs_timeout_ns > max_abs_timeout_ns) {
      VkResult result =
         __vk_sync_wait(device, sync, wait_value, wait_flags,
                        max_abs_timeout_ns);
      if (unlikely(result == VK_TIMEOUT))
         return vk_device_set_lost(device, "Maximum timeout exceeded!");
      return result;
   } else {
      return __vk_sync_wait(device, sync, wait_value, wait_flags,
                            abs_timeout_ns);
   }
}

static bool
can_wait_many(struct vk_device *device,
              uint32_t wait_count,
              const struct vk_sync_wait *waits,
              enum vk_sync_wait_flags wait_flags)
{
   if (waits[0].sync->type->wait_many == NULL)
      return false;

   if ((wait_flags & VK_SYNC_WAIT_ANY) &&
       !(waits[0].sync->type->features & VK_SYNC_FEATURE_WAIT_ANY))
      return false;

   /* If we only have one sync type, there's no need to check everything */
   if (device->physical->supported_sync_types[1] == NULL) {
      assert(waits[0].sync->type == device->physical->supported_sync_types[0]);
      return true;
   }

   for (uint32_t i = 0; i < wait_count; i++) {
      assert_valid_wait(waits[i].sync, waits[i].wait_value, wait_flags);
      if (waits[i].sync->type != waits[0].sync->type)
         return false;
   }

   return true;
}

static VkResult
__vk_sync_wait_many(struct vk_device *device,
                    uint32_t wait_count,
                    const struct vk_sync_wait *waits,
                    enum vk_sync_wait_flags wait_flags,
                    uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;

   if (wait_count == 1) {
      return __vk_sync_wait(device, waits[0].sync, waits[0].wait_value,
                            wait_flags & ~VK_SYNC_WAIT_ANY, abs_timeout_ns);
   }

   if (can_wait_many(device, wait_count, waits, wait_flags)) {
      VkResult result = waits[0].sync->type->wait_many(device, wait_count, waits,
                                                       wait_flags, abs_timeout_ns);
      return vk_sync_wait_result(device, result);
   } else if (wait_flags & VK_SYNC_WAIT_ANY) {
      /* If we have multiple syncs and they don't support wait_any or they're
       * not all the same type, there's nothing better we can do than spin.
       */
      do {
         for (uint32_t i = 0; i < wait_count; i++) {
            VkResult result = __vk_sync_wait(device, waits[i].sync,
                                             waits[i].wait_value,
                                             wait_flags & ~VK_SYNC_WAIT_ANY,
                                             0 /* abs_timeout_ns */);
            if (result != VK_TIMEOUT)
               return result;
         }
      } while (os_time_get_nano() < abs_timeout_ns);

      return VK_TIMEOUT;
   } else {
      for (uint32_t i = 0; i < wait_count; i++) {
         VkResult result = __vk_sync_wait(device, waits[i].sync,
                                          waits[i].wait_value,
                                          wait_flags, abs_timeout_ns);
         if (result != VK_SUCCESS)
            return result;
      }
      return VK_SUCCESS;
   }
}

VkResult
vk_sync_wait_many(struct vk_device *device,
                  uint32_t wait_count,
                  const struct vk_sync_wait *waits,
                  enum vk_sync_wait_flags wait_flags,
                  uint64_t abs_timeout_ns)
{
   uint64_t max_abs_timeout_ns = get_max_abs_timeout_ns();
   if (abs_timeout_ns > max_abs_timeout_ns) {
      VkResult result =
         __vk_sync_wait_many(device, wait_count, waits, wait_flags,
                             max_abs_timeout_ns);
      if (unlikely(result == VK_TIMEOUT))
         return vk_device_set_lost(device, "Maximum timeout exceeded!");
      return result;
   } else {
      return __vk_sync_wait_many(device, wait_count, waits, wait_flags,
                                 abs_timeout_ns);
   }
}

/* Interval at which a wait that a device loss could strand looks for it. */
#define VK_SYNC_LOSS_POLL_NS 100000000ull

/* A submission parked in userspace never reaches the kernel once the device
 * is lost. Whoever observes the loss through a submit, signal or wait
 * entrypoint drops it and signals its payloads on the CPU, which wakes its
 * waiters. A loss recorded on any other path is not reaped, so a waiter
 * blocked on a parked payload must notice that loss by itself: bound each
 * kernel wait while anything is parked inline, and also always in a submit
 * worker, which vk_queue_wait_lost_submissions() joins after loss even when
 * its dependency never materializes. Waits with nothing parked block in a
 * single call and never wake up on a timer.
 */
static VkResult
vk_sync_wait_many_bounded(struct vk_device *device,
                          uint32_t wait_count,
                          const struct vk_sync_wait *waits,
                          enum vk_sync_wait_flags wait_flags,
                          uint64_t abs_timeout_ns,
                          bool always_poll)
{
   if (abs_timeout_ns == 0)
      return vk_sync_wait_many(device, wait_count, waits, wait_flags, 0);

   const uint64_t max_timeout = get_max_abs_timeout_ns();
   const uint64_t deadline = MIN2(max_timeout, abs_timeout_ns);

   for (;;) {
      if (unlikely(vk_device_is_lost_no_report(device)))
         return VK_ERROR_DEVICE_LOST;

      uint64_t slice = deadline;
      if (always_poll || p_atomic_read(&device->deferred_submit_count) > 0)
         slice = MIN2(deadline, os_time_get_absolute_timeout(VK_SYNC_LOSS_POLL_NS));
      VkResult result =
         __vk_sync_wait_many(device, wait_count, waits, wait_flags, slice);
      if (result != VK_TIMEOUT)
         return result;
      result = vk_device_check_status(device);
      if (unlikely(result != VK_SUCCESS))
         return result;
      if (slice == deadline)
         return abs_timeout_ns > max_timeout ?
            vk_device_set_lost(device, "Maximum timeout exceeded!") : VK_TIMEOUT;
   }
}

VkResult
vk_sync_wait_many_loss_aware(struct vk_device *device,
                            uint32_t wait_count,
                            const struct vk_sync_wait *waits,
                            enum vk_sync_wait_flags wait_flags,
                            uint64_t abs_timeout_ns)
{
   return vk_sync_wait_many_bounded(device, wait_count, waits, wait_flags,
                                    abs_timeout_ns, false);
}

VkResult
vk_sync_wait_many_loss_polled(struct vk_device *device,
                              uint32_t wait_count,
                              const struct vk_sync_wait *waits,
                              enum vk_sync_wait_flags wait_flags,
                              uint64_t abs_timeout_ns)
{
   return vk_sync_wait_many_bounded(device, wait_count, waits, wait_flags,
                                    abs_timeout_ns, true);
}

VkResult
vk_sync_wait_pending_from_host(struct vk_device *device, uint32_t count,
                               const struct vk_sync_wait *waits)
{
   VkResult result = vk_sync_wait_many_loss_aware(device, count, waits,
                                                  VK_SYNC_WAIT_PENDING, UINT64_MAX);
   if (unlikely(result == VK_ERROR_DEVICE_LOST))
      vk_device_reap_lost_submissions(device);
   return result;
}

VkResult
vk_sync_import_opaque_fd(struct vk_device *device,
                         struct vk_sync *sync,
                         int fd)
{
   VkResult result = vk_device_escalate_deferred_queues(device);
   if (unlikely(result != VK_SUCCESS))
      return result;

   vk_sync_clear_pending(sync);

   result = sync->type->import_opaque_fd(device, sync, fd);
   vk_sync_clear_pending(sync);
   if (unlikely(result != VK_SUCCESS))
      return result;

   /* A provider may have published sharing under its payload lock. */
   vk_sync_add_flags(sync, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED);

   return VK_SUCCESS;
}

VkResult
vk_sync_export_opaque_fd(struct vk_device *device,
                         struct vk_sync *sync,
                         int *fd)
{
   assert(vk_sync_get_flags(sync) & VK_SYNC_IS_SHAREABLE);

   VkResult result = vk_device_escalate_deferred_queues(device);
   if (unlikely(result != VK_SUCCESS))
      return result;

   result = sync->type->export_opaque_fd(device, sync, fd);
   if (unlikely(result != VK_SUCCESS))
      return result;

   vk_sync_add_flags(sync, VK_SYNC_IS_SHARED);

   return VK_SUCCESS;
}

VkResult
vk_sync_import_sync_file(struct vk_device *device,
                         struct vk_sync *sync,
                         int sync_file)
{
   assert(!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE));
   vk_sync_clear_pending(sync);

   /* Silently handle negative file descriptors in case the driver doesn't
    * want to bother.
    */
   VkResult result;
   if (sync_file < 0 && sync->type->signal)
      result = sync->type->signal(device, sync, 0);
   else
      result = sync->type->import_sync_file(device, sync, sync_file);

   vk_sync_clear_pending(sync);
   return result;
}

VkResult
vk_sync_export_sync_file(struct vk_device *device,
                         struct vk_sync *sync,
                         int *sync_file)
{
   assert(!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE));
   vk_sync_clear_pending(sync);
   VkResult result = sync->type->export_sync_file(device, sync, sync_file);
   vk_sync_clear_pending(sync);
   return result;
}

VkResult
vk_sync_import_win32_handle(struct vk_device *device,
                            struct vk_sync *sync,
                            void *handle,
                            const wchar_t *name)
{
   VkResult result = vk_device_escalate_deferred_queues(device);
   if (unlikely(result != VK_SUCCESS))
      return result;

   vk_sync_clear_pending(sync);

   result = sync->type->import_win32_handle(device, sync, handle, name);
   vk_sync_clear_pending(sync);
   if (unlikely(result != VK_SUCCESS))
      return result;

   vk_sync_add_flags(sync, VK_SYNC_IS_SHAREABLE | VK_SYNC_IS_SHARED);

   return VK_SUCCESS;
}

VkResult
vk_sync_export_win32_handle(struct vk_device *device,
                            struct vk_sync *sync,
                            void **handle)
{
   assert(vk_sync_get_flags(sync) & VK_SYNC_IS_SHAREABLE);

   VkResult result = vk_device_escalate_deferred_queues(device);
   if (unlikely(result != VK_SUCCESS))
      return result;

   result = sync->type->export_win32_handle(device, sync, handle);
   if (unlikely(result != VK_SUCCESS))
      return result;

   vk_sync_add_flags(sync, VK_SYNC_IS_SHARED);

   return VK_SUCCESS;
}

VkResult
vk_sync_set_win32_export_params(struct vk_device *device,
                                struct vk_sync *sync,
                                const void *security_attributes,
                                uint32_t access,
                                const wchar_t *name)
{
   assert(vk_sync_get_flags(sync) & VK_SYNC_IS_SHARED);

   return sync->type->set_win32_export_params(device, sync, security_attributes, access, name);
}

/**
 * Unwraps a vk_sync_wait, removing any vk_sync_timeline or vk_sync_binary
 * and replacing the sync with the actual driver primitive.
 *
 * After this is returns, wait->sync may be NULL, indicating no actual wait
 * is needed and this wait can be discarded.
 *
 * If the sync is a timeline, the point will be returned in point_out.
 * Otherwise point_out will be set to NULL.
 */
VkResult
vk_sync_wait_unwrap(struct vk_device *device,
                    struct vk_sync_wait *wait,
                    struct vk_sync_timeline_point **point_out)
{
   *point_out = NULL;

   if (vk_sync_get_flags(wait->sync) & VK_SYNC_IS_TIMELINE) {
      if (wait->wait_value == 0 ||
          (vk_sync_is_private(wait->sync) &&
           wait->wait_value <= p_atomic_read_u64(&wait->sync->cpu_signaled_value) &&
           !p_atomic_read(&wait->sync->has_gpu_signal))) {
         *wait = (struct vk_sync_wait) { .sync = NULL };
         return VK_SUCCESS;
      }
   } else {
      assert(wait->wait_value == 0);
   }

   struct vk_sync_timeline *timeline = vk_sync_as_timeline(wait->sync);
   if (timeline) {
      assert(device->timeline_mode == VK_DEVICE_TIMELINE_MODE_EMULATED);
      VkResult result = vk_sync_timeline_get_point(device, timeline,
                                                   wait->wait_value,
                                                   point_out);
      if (unlikely(result != VK_SUCCESS)) {
         /* vk_sync_timeline_get_point() returns VK_NOT_READY if no time
          * point can be found.  Turn that into an actual error.
          */
         return vk_errorf(device, VK_ERROR_UNKNOWN,
                          "Time point >= %"PRIu64" not found",
                          wait->wait_value);
      }

      /* This can happen if the point is long past */
      if (*point_out == NULL) {
         *wait = (struct vk_sync_wait) { .sync = NULL };
         return VK_SUCCESS;
      }

      wait->sync = &(*point_out)->sync;
      wait->wait_value = 0;
   }

   struct vk_sync_binary *binary = vk_sync_as_binary(wait->sync);
   if (binary) {
      wait->sync = &binary->timeline;
      wait->wait_value = binary->next_point;
   }

   if (vk_sync_type_is_dummy(wait->sync->type)) {
      if (*point_out != NULL) {
         vk_sync_timeline_point_unref(device, *point_out);
         *point_out = NULL;
      }
      *wait = (struct vk_sync_wait) { .sync = NULL };
      return VK_SUCCESS;
   }

   return VK_SUCCESS;
}

/**
 * Unwraps a vk_sync_signal, removing any vk_sync_timeline or vk_sync_binary
 * and replacing the sync with the actual driver primitive.
 *
 * If the sync is a timeline, the point will be returned in point_out.  This
 * point must be installed in the timeline after the actual signal has been
 * submitted to the kernel driver.  Otherwise point_out will be set to NULL.
 */
VkResult
vk_sync_signal_unwrap(struct vk_device *device,
                      struct vk_sync_signal *signal,
                      struct vk_sync_timeline_point **point_out)
{
   if (vk_sync_get_flags(signal->sync) & VK_SYNC_IS_TIMELINE)
      assert(signal->signal_value > 0);
   else
      assert(signal->signal_value == 0);

   *point_out = NULL;

   struct vk_sync_timeline *timeline = vk_sync_as_timeline(signal->sync);
   if (timeline) {
      assert(device->timeline_mode == VK_DEVICE_TIMELINE_MODE_EMULATED);
      VkResult result = vk_sync_timeline_alloc_point(device, timeline,
                                                     signal->signal_value,
                                                     point_out);
      if (unlikely(result != VK_SUCCESS))
         return result;

      signal->sync = &(*point_out)->sync;
      signal->signal_value = 0;
   }

   struct vk_sync_binary *binary = vk_sync_as_binary(signal->sync);
   if (binary) {
      signal->sync = &binary->timeline;
      signal->signal_value = ++binary->next_point;
   }

   assert(!vk_sync_type_is_dummy(signal->sync->type));

   return VK_SUCCESS;
}
