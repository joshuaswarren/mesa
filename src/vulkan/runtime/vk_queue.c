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

#include "vk_queue.h"

#include "util/perf/cpu_trace.h"
#include "util/u_debug.h"
#include <inttypes.h>

#include "util/os_time.h"

#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_binary.h"
#include "vk_sync_dummy.h"
#include "vk_sync_timeline.h"
#include "vk_util.h"

static VkResult
vk_queue_start_submit_thread(struct vk_queue *queue);

static VkResult
vk_queue_init_impl(struct vk_queue *queue, struct vk_device *device,
                   const VkDeviceQueueCreateInfo *pCreateInfo,
                   uint32_t index_in_family, bool listed)
{
   VkResult result = VK_SUCCESS;
   int ret;

   memset(queue, 0, sizeof(*queue));
   vk_object_base_init(device, &queue->base, VK_OBJECT_TYPE_QUEUE);

   simple_mtx_init(&queue->lock, mtx_plain);

   queue->flags = pCreateInfo->flags;
   queue->queue_family_index = pCreateInfo->queueFamilyIndex;

   assert(index_in_family < pCreateInfo->queueCount);
   queue->index_in_family = index_in_family;

   queue->submit.mode = device->submit_mode;
   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND)
      queue->submit.mode = VK_QUEUE_SUBMIT_MODE_IMMEDIATE;

   queue->internally_synchronized =
      pCreateInfo->flags & VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR;

   list_inithead(&queue->submit.submits);

   ret = mtx_init(&queue->submit.mutex, mtx_plain);
   if (ret == thrd_error) {
      result = vk_errorf(queue, VK_ERROR_UNKNOWN, "mtx_init failed");
      goto fail_mutex;
   }

   ret = cnd_init(&queue->submit.push);
   if (ret == thrd_error) {
      result = vk_errorf(queue, VK_ERROR_UNKNOWN, "cnd_init failed");
      goto fail_push;
   }

   ret = cnd_init(&queue->submit.pop);
   if (ret == thrd_error) {
      result = vk_errorf(queue, VK_ERROR_UNKNOWN, "cnd_init failed");
      goto fail_pop;
   }

   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      result = vk_queue_start_submit_thread(queue);
      if (result != VK_SUCCESS)
         goto fail_thread;
   }

   queue->labels = UTIL_DYNARRAY_INIT;
   queue->region_begin = true;
   queue->listed = listed;
   if (listed)
      vk_device_add_queue(device, queue);

   return VK_SUCCESS;

fail_thread:
   cnd_destroy(&queue->submit.pop);
fail_pop:
   cnd_destroy(&queue->submit.push);
fail_push:
   mtx_destroy(&queue->submit.mutex);
fail_mutex:
   simple_mtx_destroy(&queue->lock);
   vk_object_base_finish(&queue->base);
   return result;
}

VkResult
vk_queue_init(struct vk_queue *queue, struct vk_device *device,
              const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   return vk_queue_init_impl(queue, device, pCreateInfo, index_in_family, true);
}

VkResult
vk_queue_init_unlisted(struct vk_queue *queue, struct vk_device *device,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family)
{
   return vk_queue_init_impl(queue, device, pCreateInfo, index_in_family, false);
}

VkResult
_vk_queue_set_lost(struct vk_queue *queue,
                   const char *file, int line,
                   const char *msg, ...)
{
   if (queue->_lost.lost)
      return VK_ERROR_DEVICE_LOST;

   queue->_lost.lost = true;
   queue->_lost.error_file = file;
   queue->_lost.error_line = line;

   va_list ap;
   va_start(ap, msg);
   vsnprintf(queue->_lost.error_msg, sizeof(queue->_lost.error_msg), msg, ap);
   va_end(ap);

   p_atomic_inc(&queue->base.device->_lost.lost);

   if (debug_get_bool_option("MESA_VK_ABORT_ON_DEVICE_LOSS", false)) {
      _vk_device_report_lost(queue->base.device);
      abort();
   }

   return VK_ERROR_DEVICE_LOST;
}

struct vk_queue_wait_owner {
   struct vk_semaphore *temporary;
   struct vk_sync *permanent;
};

struct vk_queue_submit_alloc {
   struct vk_queue_submit submit;
   struct vk_queue_wait_owner *wait_owners;
   struct vk_sync_wait *driver_waits;

   /* QueueWaitIdle and the submit path each hold a reference to the marker.
    * Claiming and unlinking the marker are serialized by submit.mutex.
    */
   int idle_refs;
   bool idle_claimed;
};

static struct vk_queue_submit_alloc *
vk_queue_submit_storage(struct vk_queue_submit *submit)
{
   return container_of(submit, struct vk_queue_submit_alloc, submit);
}

static struct vk_queue_submit *
vk_queue_submit_alloc(struct vk_queue *queue,
                      uint32_t wait_count,
                      uint32_t command_buffer_count,
                      uint32_t buffer_bind_count,
                      uint32_t image_opaque_bind_count,
                      uint32_t image_bind_count,
                      uint32_t bind_entry_count,
                      uint32_t image_bind_entry_count,
                      uint32_t signal_count,
                      bool is_protected)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct vk_queue_submit_alloc, alloc, 1);
   VK_MULTIALLOC_DECL(&ma, struct vk_sync_wait, waits, wait_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_command_buffer *, command_buffers,
                      command_buffer_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_sync_wait, driver_waits, wait_count);
   VK_MULTIALLOC_DECL(&ma, VkSparseBufferMemoryBindInfo, buffer_binds,
                      buffer_bind_count);
   VK_MULTIALLOC_DECL(&ma, VkSparseImageOpaqueMemoryBindInfo,
                      image_opaque_binds, image_opaque_bind_count);
   VK_MULTIALLOC_DECL(&ma, VkSparseImageMemoryBindInfo, image_binds,
                      image_bind_count);
   VK_MULTIALLOC_DECL(&ma, VkSparseMemoryBind,
                      bind_entries, bind_entry_count);
   VK_MULTIALLOC_DECL(&ma, VkSparseImageMemoryBind, image_bind_entries,
                      image_bind_entry_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_sync_signal, signals, signal_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_sync *, wait_temps, wait_count);
   VK_MULTIALLOC_DECL(&ma, struct vk_queue_wait_owner, wait_owners, wait_count);

   struct vk_sync_timeline_point **wait_points = NULL, **signal_points = NULL;
   if (queue->base.device->timeline_mode == VK_DEVICE_TIMELINE_MODE_EMULATED) {
      vk_multialloc_add(&ma, &wait_points,
                        struct vk_sync_timeline_point *, wait_count);
      vk_multialloc_add(&ma, &signal_points,
                        struct vk_sync_timeline_point *, signal_count);
   }

   if (!vk_multialloc_zalloc(&ma, &queue->base.device->alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   alloc->wait_owners = wait_owners;
   alloc->driver_waits = driver_waits;
   struct vk_queue_submit *submit = &alloc->submit;
   submit->waits           = waits;
   submit->command_buffers = command_buffers;
   submit->signals         = signals;
   submit->buffer_binds    = buffer_binds;
   submit->image_opaque_binds = image_opaque_binds;
   submit->image_binds     = image_binds;

   submit->_bind_entries = bind_entries;
   submit->_image_bind_entries = image_bind_entries;
   submit->_wait_temps     = wait_temps;
   submit->_wait_points    = wait_points;
   submit->_signal_points  = signal_points;
   submit->is_protected    = is_protected;

   return submit;
}

static void
vk_queue_submit_cleanup(struct vk_queue *queue,
                        struct vk_queue_submit *submit)
{
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      if (submit->_wait_temps[i] != NULL)
         vk_sync_destroy(queue->base.device, submit->_wait_temps[i]);
   }

   if (submit->_wait_points != NULL) {
      for (uint32_t i = 0; i < submit->wait_count; i++) {
         if (unlikely(submit->_wait_points[i] != NULL)) {
            vk_sync_timeline_point_unref(queue->base.device,
                                         submit->_wait_points[i]);
         }
      }
   }

   if (submit->_signal_points != NULL) {
      for (uint32_t i = 0; i < submit->signal_count; i++) {
         if (unlikely(submit->_signal_points[i] != NULL)) {
            vk_sync_timeline_point_unref(queue->base.device,
                                         submit->_signal_points[i]);
         }
      }
   }
}

/* A submission that will never execute on a lost queue still owns its
 * signal operations. Signal them on the CPU so that host and device waiters
 * (including WAIT_FOR_SUBMIT waits on timeline points) wake up and observe the
 * lost device through check_status, instead of waiting forever for a payload
 * that is never submitted. The device is already lost, so no result produced
 * after this point is trusted.
 */
static void
vk_queue_submit_signal_dropped(struct vk_queue *queue,
                               struct vk_queue_submit *submit)
{
   if (submit->_signals_dropped)
      return;
   submit->_signals_dropped = true;

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct vk_sync *sync = submit->signals[i].sync;
      if (sync == NULL || !(sync->type->features & VK_SYNC_FEATURE_CPU_SIGNAL))
         continue;

      /* After vk_sync_signal_unwrap, an emulated timeline signal targets the
       * binary sync of a new time point that must also be installed.
       */
      VkResult result = vk_sync_signal(queue->base.device, sync,
                                      submit->signals[i].signal_value);
      if (unlikely(result != VK_SUCCESS))
         vk_queue_set_lost(queue, "Failed to signal a dropped submission");

      /* Publish the point even if the best-effort CPU signal failed. A
       * waiter may already be blocked on the timeline's condition variable;
       * it must reach the underlying sync/device-loss checks. The payload
       * is untrusted on the lost device, as are all subsequent results.
       */
      if (submit->_signal_points != NULL &&
          submit->_signal_points[i] != NULL) {
         vk_sync_timeline_point_install(queue->base.device,
                                        submit->_signal_points[i]);
         submit->_signal_points[i] = NULL;
      }
   }
}

static void
vk_queue_submit_free(struct vk_queue *queue,
                     struct vk_queue_submit *submit)
{
   struct vk_device *device = queue->base.device;
   if (submit->_idle_sync) {
      struct vk_queue_submit_alloc *alloc = vk_queue_submit_storage(submit);
      if (!p_atomic_dec_zero(&alloc->idle_refs))
         return;
      vk_sync_destroy(device, submit->_idle_sync);
   }
   vk_free(&device->alloc, submit);
}

static void
vk_queue_submit_destroy(struct vk_queue *queue,
                        struct vk_queue_submit *submit)
{
   vk_queue_submit_cleanup(queue, submit);
   vk_queue_submit_free(queue, submit);
}

/* A rejected batch must leave its binary wait payloads available for retry. */
static VkResult
vk_queue_submit_reject(struct vk_queue *queue, struct vk_queue_submit *submit,
                       VkResult result)
{
   struct vk_device *device = queue->base.device;
   struct vk_queue_wait_owner *owners = vk_queue_submit_storage(submit)->wait_owners;
   for (uint32_t i = submit->wait_count; i-- > 0;) {
      if (owners[i].temporary) {
         assert(owners[i].temporary->temporary == NULL);
         owners[i].temporary->temporary = submit->_wait_temps[i];
         submit->_wait_temps[i] = NULL;
      } else if (owners[i].permanent) {
         struct vk_sync *sync = owners[i].permanent;
         VkResult restore = vk_sync_move(device, sync, submit->_wait_temps[i]);
         if (unlikely(restore != VK_SUCCESS))
            result = vk_queue_set_lost(queue, "Cannot restore binary semaphore payload");
         else
            vk_sync_note_pending(sync, 0, vk_sync_pending_token(sync));
      }
   }
   vk_queue_submit_destroy(queue, submit);
   return result;
}

static void
vk_queue_submit_add_semaphore_wait(struct vk_queue *queue,
                                   struct vk_queue_submit *submit,
                                   const VkSemaphoreSubmitInfo *wait_info)
{
   VK_FROM_HANDLE(vk_semaphore, semaphore, wait_info->semaphore);

   /* From the Vulkan 1.2.194 spec:
    *
    *    "Applications can import a semaphore payload into an existing
    *    semaphore using an external semaphore handle. The effects of the
    *    import operation will be either temporary or permanent, as
    *    specified by the application. If the import is temporary, the
    *    implementation must restore the semaphore to its prior permanent
    *    state after submitting the next semaphore wait operation."
    *
    * and
    *
    *    VUID-VkImportSemaphoreFdInfoKHR-flags-03323
    *
    *    "If flags contains VK_SEMAPHORE_IMPORT_TEMPORARY_BIT, the
    *    VkSemaphoreTypeCreateInfo::semaphoreType field of the semaphore
    *    from which handle or name was exported must not be
    *    VK_SEMAPHORE_TYPE_TIMELINE"
    */
   struct vk_sync *sync;
   if (semaphore->temporary) {
      assert(semaphore->type == VK_SEMAPHORE_TYPE_BINARY);
      /* Only heap submits may consume imported payloads. */
      vk_queue_submit_storage(submit)->wait_owners[submit->wait_count].temporary =
         semaphore;
      sync = submit->_wait_temps[submit->wait_count] = semaphore->temporary;
      semaphore->temporary = NULL;
   } else {
      if (semaphore->type == VK_SEMAPHORE_TYPE_BINARY) {
         if (vk_device_supports_threaded_submit(queue->base.device))
            assert(semaphore->permanent.type->move);
         submit->_has_binary_permanent_semaphore_wait = true;
      }

      sync = &semaphore->permanent;
   }

   uint64_t wait_value = semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE ?
                         wait_info->value : 0;

   submit->waits[submit->wait_count] = (struct vk_sync_wait) {
      .sync = sync,
      .stage_mask = wait_info->stageMask,
      .wait_value = wait_value,
   };

   submit->wait_count++;
}

static VkResult MUST_CHECK
vk_queue_submit_add_semaphore_signal(struct vk_queue *queue,
                                     struct vk_queue_submit *submit,
                                     const VkSemaphoreSubmitInfo *signal_info)
{
   VK_FROM_HANDLE(vk_semaphore, semaphore, signal_info->semaphore);

   struct vk_sync *sync = vk_semaphore_get_active_sync(semaphore);
   uint64_t signal_value = signal_info->value;
   if (semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE) {
      if (signal_value == 0) {
         return vk_queue_set_lost(queue,
            "Tried to signal a timeline with value 0");
      }
   } else {
      signal_value = 0;
   }

   submit->signals[submit->signal_count] = (struct vk_sync_signal) {
      .sync = sync,
      .stage_mask = signal_info->stageMask,
      .signal_value = signal_value,
   };

   submit->signal_count++;

   return VK_SUCCESS;
}

static void
vk_queue_submit_add_sync_signal(struct vk_queue *queue,
                                struct vk_queue_submit *submit,
                                struct vk_sync *sync,
                                uint64_t signal_value)
{
   submit->signals[submit->signal_count++] = (struct vk_sync_signal) {
      .sync = sync,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .signal_value = signal_value,
   };
}

static void
vk_queue_submit_add_fence_signal(struct vk_queue *queue,
                                 struct vk_queue_submit *submit,
                                 struct vk_fence *fence)
{
   vk_queue_submit_add_sync_signal(queue, submit,
                                   vk_fence_get_active_sync(fence), 0);
}

static void
vk_queue_submit_add_command_buffer(struct vk_queue *queue,
                                   struct vk_queue_submit *submit,
                                   const VkCommandBufferSubmitInfo *info)
{
   VK_FROM_HANDLE(vk_command_buffer, cmd_buffer, info->commandBuffer);

   assert(info->deviceMask == 0 || info->deviceMask == 1);
   assert(cmd_buffer->pool->queue_family_index == queue->queue_family_index);

   submit->command_buffers[submit->command_buffer_count++] = cmd_buffer;
}

static void
vk_queue_submit_mark_pending(struct vk_queue_submit *submit)
{
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct vk_command_buffer *cmd = submit->command_buffers[i];
      simple_mtx_lock(&cmd->pool->submit_lock);
      if (cmd->state != MESA_VK_COMMAND_BUFFER_STATE_PENDING) {
         /* Drivers that do not implement common begin/end may submit INITIAL. */
         assert(cmd->state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL ||
                cmd->state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE);
         cmd->state_before_pending = cmd->state;
         cmd->pending_submits = 0;
         cmd->state = MESA_VK_COMMAND_BUFFER_STATE_PENDING;
      }
      cmd->pending_submits++;
      simple_mtx_unlock(&cmd->pool->submit_lock);
   }
}

static void
vk_queue_submit_add_buffer_bind(
   struct vk_queue *queue,
   struct vk_queue_submit *submit,
   const VkSparseBufferMemoryBindInfo *info)
{
   VkSparseMemoryBind *entries = submit->_bind_entries +
                                 submit->_bind_entry_count;
   submit->_bind_entry_count += info->bindCount;

   typed_memcpy(entries, info->pBinds, info->bindCount);

   VkSparseBufferMemoryBindInfo info_tmp = *info;
   info_tmp.pBinds = entries;
   submit->buffer_binds[submit->buffer_bind_count++] = info_tmp;
}

static void
vk_queue_submit_add_image_opaque_bind(
   struct vk_queue *queue,
   struct vk_queue_submit *submit,
   const VkSparseImageOpaqueMemoryBindInfo *info)
{
   VkSparseMemoryBind *entries = submit->_bind_entries +
                                 submit->_bind_entry_count;
   submit->_bind_entry_count += info->bindCount;

   typed_memcpy(entries, info->pBinds, info->bindCount);

   VkSparseImageOpaqueMemoryBindInfo info_tmp = *info;
   info_tmp.pBinds = entries;
   submit->image_opaque_binds[submit->image_opaque_bind_count++] = info_tmp;
}

static void
vk_queue_submit_add_image_bind(
   struct vk_queue *queue,
   struct vk_queue_submit *submit,
   const VkSparseImageMemoryBindInfo *info)
{
   VkSparseImageMemoryBind *entries = submit->_image_bind_entries +
                                      submit->_image_bind_entry_count;
   submit->_image_bind_entry_count += info->bindCount;

   typed_memcpy(entries, info->pBinds, info->bindCount);

   VkSparseImageMemoryBindInfo info_tmp = *info;
   info_tmp.pBinds = entries;
   submit->image_binds[submit->image_bind_count++] = info_tmp;
}

/* Attempts to merge two submits into one.  If the merge succeeds, the merged
 * submit is return and the two submits passed in are destroyed.
 */
static struct vk_queue_submit *
vk_queue_submits_merge(struct vk_queue *queue,
                       struct vk_queue_submit *first,
                       struct vk_queue_submit *second)
{
   /* Don't merge if there are signals in between: see 'Signal operation order' */
   if (first->signal_count > 0 &&
       (second->command_buffer_count ||
        second->buffer_bind_count ||
        second->image_opaque_bind_count ||
        second->image_bind_count ||
        second->wait_count))
      return NULL;

   if (vk_queue_submit_has_bind(first) != vk_queue_submit_has_bind(second))
      return NULL;

   if (first->perf_pass_index != second->perf_pass_index)
      return NULL;

   /* noop submits can always do a no-op merge */
   if (!second->command_buffer_count &&
       !second->buffer_bind_count &&
       !second->image_opaque_bind_count &&
       !second->image_bind_count &&
       !second->wait_count &&
       !second->signal_count) {
      vk_queue_submit_destroy(queue, second);
      return first;
   }
   if (!first->command_buffer_count &&
       !first->buffer_bind_count &&
       !first->image_opaque_bind_count &&
       !first->image_bind_count &&
       !first->wait_count &&
       !first->signal_count) {
      vk_queue_submit_destroy(queue, first);
      return second;
   }

   if (first->is_protected != second->is_protected)
      return NULL;

   struct vk_queue_submit *merged = vk_queue_submit_alloc(queue,
      first->wait_count + second->wait_count,
      first->command_buffer_count + second->command_buffer_count,
      first->buffer_bind_count + second->buffer_bind_count,
      first->image_opaque_bind_count + second->image_opaque_bind_count,
      first->image_bind_count + second->image_bind_count,
      first->_bind_entry_count + second->_bind_entry_count,
      first->_image_bind_entry_count + second->_image_bind_entry_count,
      first->signal_count + second->signal_count,
      first->is_protected);
   if (merged == NULL)
      return NULL;

   merged->wait_count = first->wait_count + second->wait_count;
   typed_memcpy(merged->waits, first->waits, first->wait_count);
   typed_memcpy(&merged->waits[first->wait_count], second->waits, second->wait_count);

   merged->command_buffer_count = first->command_buffer_count +
                                  second->command_buffer_count;
   typed_memcpy(merged->command_buffers,
                first->command_buffers, first->command_buffer_count);
   typed_memcpy(&merged->command_buffers[first->command_buffer_count],
                second->command_buffers, second->command_buffer_count);

   merged->signal_count = first->signal_count + second->signal_count;
   typed_memcpy(merged->signals, first->signals, first->signal_count);
   typed_memcpy(&merged->signals[first->signal_count], second->signals, second->signal_count);

   for (uint32_t i = 0; i < first->buffer_bind_count; i++)
      vk_queue_submit_add_buffer_bind(queue, merged, &first->buffer_binds[i]);
   for (uint32_t i = 0; i < second->buffer_bind_count; i++)
      vk_queue_submit_add_buffer_bind(queue, merged, &second->buffer_binds[i]);

   for (uint32_t i = 0; i < first->image_opaque_bind_count; i++) {
      vk_queue_submit_add_image_opaque_bind(queue, merged,
                                            &first->image_opaque_binds[i]);
   }
   for (uint32_t i = 0; i < second->image_opaque_bind_count; i++) {
      vk_queue_submit_add_image_opaque_bind(queue, merged,
                                            &second->image_opaque_binds[i]);
   }

   for (uint32_t i = 0; i < first->image_bind_count; i++)
      vk_queue_submit_add_image_bind(queue, merged, &first->image_binds[i]);
   for (uint32_t i = 0; i < second->image_bind_count; i++)
      vk_queue_submit_add_image_bind(queue, merged, &second->image_binds[i]);

   merged->perf_pass_index = first->perf_pass_index;
   assert(second->perf_pass_index == merged->perf_pass_index);

   assert(merged->_bind_entry_count ==
          first->_bind_entry_count + second->_bind_entry_count);
   assert(merged->_image_bind_entry_count ==
          first->_image_bind_entry_count + second->_image_bind_entry_count);

   merged->_has_binary_permanent_semaphore_wait =
      first->_has_binary_permanent_semaphore_wait ||
      second->_has_binary_permanent_semaphore_wait;

   struct vk_queue_wait_owner *owners = vk_queue_submit_storage(merged)->wait_owners;
   typed_memcpy(owners, vk_queue_submit_storage(first)->wait_owners,
                first->wait_count);
   typed_memcpy(owners + first->wait_count,
                vk_queue_submit_storage(second)->wait_owners, second->wait_count);

   typed_memcpy(merged->_wait_temps, first->_wait_temps, first->wait_count);
   typed_memcpy(&merged->_wait_temps[first->wait_count], second->_wait_temps, second->wait_count);

   if (queue->base.device->timeline_mode == VK_DEVICE_TIMELINE_MODE_EMULATED) {
      typed_memcpy(merged->_wait_points,
                   first->_wait_points, first->wait_count);
      typed_memcpy(&merged->_wait_points[first->wait_count],
                   second->_wait_points, second->wait_count);

      typed_memcpy(merged->_signal_points,
                   first->_signal_points, first->signal_count);
      typed_memcpy(&merged->_signal_points[first->signal_count],
                   second->_signal_points, second->signal_count);
   } else {
      assert(first->_wait_points == NULL && second->_wait_points == NULL);
      assert(first->_signal_points == NULL && second->_signal_points == NULL);
   }
   vk_queue_submit_free(queue, first);
   vk_queue_submit_free(queue, second);

   return merged;
}

static VkResult
vk_queue_push_submit(struct vk_queue *queue,
                     struct vk_queue_submit *submit)
{
   mtx_lock(&queue->submit.mutex);
   if (vk_device_is_lost_no_report(queue->base.device)) {
      /* A submit worker may have already stopped after device loss. */
      vk_queue_submit_signal_dropped(queue, submit);
      vk_queue_submit_destroy(queue, submit);
      mtx_unlock(&queue->submit.mutex);
      return VK_ERROR_DEVICE_LOST;
   }
   vk_queue_submit_mark_pending(submit);
   list_addtail(&submit->link, &queue->submit.submits);
   cnd_signal(&queue->submit.push);
   mtx_unlock(&queue->submit.mutex);
   return VK_SUCCESS;
}

/* The queue is lost: every queued submission will never be processed. Drop
 * them, signalling their signal operations. Caller holds submit.mutex.
 */
static void
vk_queue_drop_pending_locked(struct vk_queue *queue)
{
   assert(queue->_lost.lost);
   uint32_t dropped = 0;
   while (!list_is_empty(&queue->submit.submits)) {
      struct vk_queue_submit *submit =
         list_first_entry(&queue->submit.submits,
                          struct vk_queue_submit, link);
      list_del(&submit->link);
      vk_queue_submit_signal_dropped(queue, submit);
      vk_queue_submit_destroy(queue, submit);
      dropped++;
   }
   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE && dropped) {
      uint32_t prev = p_atomic_read(&queue->submit.deferred_count);
      uint32_t dec = MIN2(prev, dropped);
      if (dec) {
         p_atomic_add(&queue->submit.deferred_count, -(int32_t)dec);
         p_atomic_add(&queue->base.device->deferred_submit_count, -(int32_t)dec);
      }
   }
   cnd_broadcast(&queue->submit.pop);
}

static VkResult
vk_queue_drain(struct vk_queue *queue)
{
   VkResult result = VK_SUCCESS;

   mtx_lock(&queue->submit.mutex);
   while (!list_is_empty(&queue->submit.submits) || queue->submit.flushing) {
      if (vk_device_is_lost(queue->base.device)) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }

      int ret = cnd_wait(&queue->submit.pop, &queue->submit.mutex);
      if (ret == thrd_error) {
         result = vk_queue_set_lost(queue, "cnd_wait failed");
         break;
      }
   }
   mtx_unlock(&queue->submit.mutex);

   return result;
}

/* Device loss permits command-buffer teardown, but it does not imply that
 * the submit worker has stopped reading command-buffer metadata. Unlike drain,
 * this waits for host submission cleanup even after loss. It never waits for
 * GPU completion. Drivers using this must have loss-aware WAIT_PENDING waits.
 */
void
vk_queue_wait_lost_submissions(struct vk_queue *queue)
{
   assert(vk_device_is_lost_no_report(queue->base.device));

   mtx_lock(&queue->submit.mutex);
   /* An escalation may take ownership as the inline flusher exits. Sample
    * the mode after joining the flusher, with the mutex still held.
    */
   while (queue->submit.flushing) {
      if (cnd_wait(&queue->submit.pop, &queue->submit.mutex) == thrd_error)
         abort();
   }
   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      while (!list_is_empty(&queue->submit.submits)) {
         if (cnd_wait(&queue->submit.pop, &queue->submit.mutex) == thrd_error)
            abort();
      }
   } else if (!list_is_empty(&queue->submit.submits)) {
      vk_queue_set_lost(queue, "Device lost before deferred submission");
      vk_queue_drop_pending_locked(queue);
   }
   mtx_unlock(&queue->submit.mutex);
}

static VkResult
vk_queue_submit_final(struct vk_queue *queue,
                      struct vk_queue_submit *submit,
                      bool asynchronous,
                      struct vk_sync_wait *driver_waits)
{
   VkResult result;

   /* Now that we know all our time points exist, fetch the time point syncs
    * from any vk_sync_timelines.  While we're here, also compact down the
    * list of waits to get rid of any trivial timeline waits.
    */
   uint32_t wait_count = 0;
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct vk_sync_timeline_point *wait_point;
      result = vk_sync_wait_unwrap(queue->base.device,
                                   &submit->waits[i], &wait_point);
      if (wait_point != NULL)
         submit->_wait_points[i] = wait_point;
      if (unlikely(result != VK_SUCCESS))
         result = vk_queue_set_lost(queue, "Failed to unwrap sync wait");

      if (submit->waits[i].sync != NULL) {
         assert((vk_sync_get_flags(submit->waits[i].sync) & VK_SYNC_IS_TIMELINE) ||
                submit->waits[i].wait_value == 0);
         driver_waits[wait_count++] = submit->waits[i];
      }
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct vk_sync_timeline_point *signal_point;
      result = vk_sync_signal_unwrap(queue->base.device,
                                     &submit->signals[i], &signal_point);
      if (signal_point != NULL)
         submit->_signal_points[i] = signal_point;
      if (unlikely(result != VK_SUCCESS))
         result = vk_queue_set_lost(queue, "Failed to unwrap sync signal");
   }

   /* A waiter may consume a binary signal, or destroy the sync after observing
    * completion, as soon as the kernel installs it — which can happen before
    * driver_submit returns.  Pin each signal sync and take its pending token
    * now so that vk_sync_finish() waits until we are done noting pending
    * state, and any concurrent consume wins over vk_sync_note_pending().
    */
   STACK_ARRAY(uint64_t, pending_tokens, submit->signal_count);
   if (unlikely(!pending_tokens))
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
   for (uint32_t i = 0; i < submit->signal_count; i++) {
      if (submit->signals[i].sync != NULL) {
         vk_sync_note_gpu_signal(submit->signals[i].sync);
         pending_tokens[i] = vk_sync_pending_begin(submit->signals[i].sync);
      } else {
         pending_tokens[i] = 0;
      }
   }

   /* Keep temporary payloads, timeline references and their owners indexed
    * by the original wait list until the submission is accepted or rejected.
    */
   struct vk_sync_wait *original_waits = submit->waits;
   const uint32_t original_count = submit->wait_count;
   submit->waits = driver_waits;
   submit->wait_count = wait_count;

   /* For queues participating in emulation, redirect the submission to the
    * real underlying queue so that driver_submit always sees the queue with
    * actual hardware resources. The lock on the real queue unconditionally
    * serializes submissions across all aliases.
    */
   if (queue->real_queue) {
      struct vk_queue *real_queue = queue->real_queue;

      simple_mtx_lock(&real_queue->lock);
      result = real_queue->driver_submit(real_queue, submit);
      simple_mtx_unlock(&real_queue->lock);
   } else {
      vk_queue_lock(queue);
      result = queue->driver_submit(queue, submit);
      vk_queue_unlock(queue);
   }

   submit->waits = original_waits;
   submit->wait_count = original_count;

   if (unlikely(result != VK_SUCCESS)) {
      /* Nothing of this submission will run. Its signal operations are
       * published below so that waiters wake up, and those waiters must then
       * see the loss through check_status, so record it first. An immediate
       * submission that failed without losing the device (out of memory)
       * returns its error with the semaphores untouched, as vkQueueSubmit
       * requires; the deferred and threaded callers lose the queue anyway.
       */
      if (result == VK_ERROR_DEVICE_LOST ||
          vk_device_is_lost_no_report(queue->base.device) || asynchronous) {
         result = vk_queue_set_lost(queue, "queue::driver_submit failed");
         vk_queue_submit_signal_dropped(queue, submit);
      }
      for (uint32_t i = 0; i < submit->signal_count; i++) {
         if (submit->signals[i].sync != NULL)
            vk_sync_pending_end(submit->signals[i].sync, false, 0, 0);
      }
      STACK_ARRAY_FINISH(pending_tokens);
      return result;
   }

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      if (submit->signals[i].sync != NULL) {
         vk_sync_pending_end(submit->signals[i].sync, true,
                             submit->signals[i].signal_value,
                             pending_tokens[i]);
      }
   }
   STACK_ARRAY_FINISH(pending_tokens);

   if (submit->_signal_points) {
      for (uint32_t i = 0; i < submit->signal_count; i++) {
         if (submit->_signal_points[i] == NULL)
            continue;

         vk_sync_timeline_point_install(queue->base.device,
                                        submit->_signal_points[i]);

         /* Installing the point consumes our reference */
         submit->_signal_points[i] = NULL;
      }
   }

   return VK_SUCCESS;
}

static VkResult
vk_queue_submit_immediate(struct vk_queue *queue, struct vk_queue_submit *submit,
                          struct vk_sync_wait *driver_waits)
{
   vk_queue_submit_mark_pending(submit);
   VkResult result = vk_queue_submit_final(queue, submit, false, driver_waits);
   if (unlikely(result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST)) {
      for (uint32_t i = submit->command_buffer_count; i-- > 0;) {
         struct vk_command_buffer *cmd = submit->command_buffers[i];
         simple_mtx_lock(&cmd->pool->submit_lock);
         assert(cmd->pending_submits > 0);
         if (--cmd->pending_submits == 0)
            cmd->state = cmd->state_before_pending;
         simple_mtx_unlock(&cmd->pool->submit_lock);
      }
   }
   return result;
}

VkResult
vk_queue_flush(struct vk_queue *queue, uint32_t *submit_count_out)
{
   VkResult result = VK_SUCCESS;

   assert(queue->submit.mode == VK_QUEUE_SUBMIT_MODE_DEFERRED);

   mtx_lock(&queue->submit.mutex);

   uint32_t submit_count = 0;
   while (!list_is_empty(&queue->submit.submits)) {
      struct vk_queue_submit *submit =
         list_first_entry(&queue->submit.submits,
                          struct vk_queue_submit, link);

      for (uint32_t i = 0; i < submit->wait_count; i++) {
         /* In emulated timeline mode, only emulated timelines are allowed */
         if (!vk_sync_type_is_vk_sync_timeline(submit->waits[i].sync->type)) {
            assert(!(vk_sync_get_flags(submit->waits[i].sync) & VK_SYNC_IS_TIMELINE));
            continue;
         }

         result = vk_sync_wait(queue->base.device,
                               submit->waits[i].sync,
                               submit->waits[i].wait_value,
                               VK_SYNC_WAIT_PENDING, 0);
         if (result == VK_TIMEOUT) {
            /* This one's not ready yet */
            result = VK_SUCCESS;
            goto done;
         } else if (result != VK_SUCCESS) {
            result = vk_queue_set_lost(queue, "Wait for time points failed");
            vk_queue_drop_pending_locked(queue);
            goto done;
         }
      }

      result = vk_queue_submit_final(queue, submit, true,
                                     vk_queue_submit_storage(submit)->driver_waits);
      if (unlikely(result != VK_SUCCESS)) {
         result = vk_queue_set_lost(queue, "queue::driver_submit failed");
         vk_queue_drop_pending_locked(queue);
         goto done;
      }

      submit_count++;

      list_del(&submit->link);

      vk_queue_submit_destroy(queue, submit);
   }

done:
   if (submit_count)
      cnd_broadcast(&queue->submit.pop);

   mtx_unlock(&queue->submit.mutex);

   if (submit_count_out)
      *submit_count_out = submit_count;

   return result;
}

static VkResult
vk_queue_wait_pending(struct vk_device *device,
                      uint32_t wait_count,
                      const struct vk_sync_wait *waits,
                      uint64_t abs_timeout_ns)
{
   if (wait_count == 0)
      return VK_SUCCESS;

   uint32_t first_unknown = wait_count;
   for (uint32_t i = 0; i < wait_count; i++) {
      if (!vk_sync_wait_is_known_pending(waits[i].sync, waits[i].wait_value)) {
         first_unknown = i;
         break;
      }
   }

   if (first_unknown == wait_count)
      return VK_SUCCESS;

   STACK_ARRAY(struct vk_sync_wait, pending_waits, wait_count - first_unknown);
   if (unlikely(!pending_waits))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   uint32_t pending_count = 0;
   for (uint32_t i = first_unknown; i < wait_count; i++) {
      if (!vk_sync_wait_is_known_pending(waits[i].sync, waits[i].wait_value))
         pending_waits[pending_count++] = waits[i];
   }

   /* Only the submit worker blocks here. It must observe device loss even
    * if its dependency never materializes: vk_queue_wait_lost_submissions()
    * joins it.
    */
   VkResult result = abs_timeout_ns == 0 ?
      vk_sync_wait_many(device, pending_count, pending_waits, VK_SYNC_WAIT_PENDING, 0) :
      vk_sync_wait_many_loss_polled(device, pending_count, pending_waits,
                                    VK_SYNC_WAIT_PENDING, abs_timeout_ns);
   STACK_ARRAY_FINISH(pending_waits);
   return result;
}

static int
vk_queue_submit_thread_func(void *_data)
{
   struct vk_queue *queue = _data;
   VkResult result;

   mtx_lock(&queue->submit.mutex);

   while (queue->submit.thread_run || !list_is_empty(&queue->submit.submits)) {
      if (vk_device_is_lost_no_report(queue->base.device)) {
         vk_queue_set_lost(queue, "Device lost before threaded submission");
         goto lost_locked;
      }

      if (list_is_empty(&queue->submit.submits)) {
         int ret = cnd_wait(&queue->submit.push, &queue->submit.mutex);
         if (ret == thrd_error) {
            vk_queue_set_lost(queue, "cnd_wait failed");
            goto lost_locked;
         }
         continue;
      }

      struct vk_queue_submit *submit =
         list_first_entry(&queue->submit.submits,
                          struct vk_queue_submit, link);

      if (submit->_idle_sync)
         vk_queue_submit_storage(submit)->idle_claimed = true;

      /* Drop the lock while we wait */
      mtx_unlock(&queue->submit.mutex);

      result = vk_queue_wait_pending(queue->base.device,
                                     submit->wait_count, submit->waits,
                                     UINT64_MAX);
      if (unlikely(result != VK_SUCCESS)) {
         vk_queue_set_lost(queue, "Wait for time points failed");
         mtx_lock(&queue->submit.mutex);
         goto lost_locked;
      }

      const bool had_signals = submit->signal_count > 0;

      /* The callback may walk sibling queues under driver locks. Register
       * before taking those locks, with submit.mutex already released.
       */
      vk_device_begin_queue_walk(queue->base.device);
      result = vk_queue_submit_final(queue, submit, true,
                                     vk_queue_submit_storage(submit)->driver_waits);
      vk_device_end_queue_walk(queue->base.device);
      if (unlikely(result != VK_SUCCESS)) {
         vk_queue_set_lost(queue, "queue::driver_submit failed");
         mtx_lock(&queue->submit.mutex);
         goto lost_locked;
      }

      /* Do all our cleanup of individual fences etc. outside the lock.
       * We can't actually remove it from the list yet.  We have to do
       * that under the lock.
       */
      vk_queue_submit_cleanup(queue, submit);

      if (had_signals &&
          unlikely(p_atomic_read(&queue->base.device->deferred_submit_count) > 0))
         vk_device_flush_deferred(queue->base.device);

      mtx_lock(&queue->submit.mutex);

      /* Only remove the submit from from the list and free it after
       * queue->submit() has completed.  This ensures that, when
       * vk_queue_drain() completes, there are no more pending jobs.
       */
      list_del(&submit->link);
      vk_queue_submit_free(queue, submit);

      cnd_broadcast(&queue->submit.pop);
   }

   mtx_unlock(&queue->submit.mutex);
   return 0;

lost_locked:
   vk_queue_drop_pending_locked(queue);
   mtx_unlock(&queue->submit.mutex);
   vk_device_flush_deferred(queue->base.device);
   return 1;
}

static VkResult
vk_queue_enable_submit_thread_locked(struct vk_queue *queue)
{
   assert(vk_device_supports_threaded_submit(queue->base.device));

   while (queue->submit.flushing)
      cnd_wait(&queue->submit.pop, &queue->submit.mutex);

   if (unlikely(vk_device_is_lost_no_report(queue->base.device)))
      return VK_ERROR_DEVICE_LOST;

   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED)
      return VK_SUCCESS;

   queue->submit.thread_run = true;
   int ret = thrd_create(&queue->submit.thread,
                         vk_queue_submit_thread_func,
                         queue);
   if (ret != thrd_success) {
      queue->submit.thread_run = false;
      return vk_errorf(queue, ret == thrd_nomem ? VK_ERROR_OUT_OF_HOST_MEMORY :
                                                VK_ERROR_UNKNOWN,
                       "thrd_create failed");
   }

   /* Publish the new owner before clearing the count used by admission. */
   p_atomic_set(&queue->submit.mode, VK_QUEUE_SUBMIT_MODE_THREADED);
   uint32_t deferred = p_atomic_read(&queue->submit.deferred_count);
   if (deferred) {
#if defined(PIPE_ATOMIC_MSVC_INTRINSIC) || \
    (defined(PIPE_ATOMIC_GCC_INTRINSIC) && !defined(USE_GCC_ATOMIC_BUILTINS))
      (void)p_atomic_xchg(&queue->submit.deferred_count, 0);
#else
      p_atomic_set(&queue->submit.deferred_count, 0);
#endif
      p_atomic_add(&queue->base.device->deferred_submit_count,
                   -(int32_t)deferred);
   }
   cnd_signal(&queue->submit.push);
   return VK_SUCCESS;
}

/* Only private timeline waits can stay parked inline: this device alone can
 * signal them, and their pending state survives until the flush. A binary
 * wait never can, even one known pending at park time: parking moves its
 * payload to a temporary (vk_sync_move()), which carries no pending state,
 * so a later flush could only escalate after the batch was already parked.
 */
static bool
vk_queue_submit_waits_private_deferrable(const struct vk_queue_submit *submit)
{
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct vk_sync *sync = submit->waits[i].sync;
      if (!(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE))
         return false;
      if (vk_sync_wait_is_known_pending(sync, submit->waits[i].wait_value))
         continue;
      if (!vk_sync_is_private(sync))
         return false;
   }
   return true;
}

VkResult
vk_queue_escalate_deferred(struct vk_queue *queue)
{
   if (likely(p_atomic_read(&queue->submit.deferred_count) == 0))
      return VK_SUCCESS;

   mtx_lock(&queue->submit.mutex);
   VkResult result = VK_SUCCESS;
   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
       p_atomic_read(&queue->submit.deferred_count) > 0)
      result = vk_queue_enable_submit_thread_locked(queue);
   mtx_unlock(&queue->submit.mutex);
   return result;
}

VkResult
vk_queue_flush_deferred(struct vk_queue *queue, uint32_t *submit_count_out)
{
   struct vk_device *device = queue->base.device;
   uint32_t submit_count = 0;
   VkResult result = VK_SUCCESS;

   if (likely(p_atomic_read(&queue->submit.deferred_count) == 0)) {
      *submit_count_out = 0;
      return VK_SUCCESS;
   }

   mtx_lock(&queue->submit.mutex);
   if (queue->submit.mode != VK_QUEUE_SUBMIT_MODE_IMMEDIATE) {
      mtx_unlock(&queue->submit.mutex);
      *submit_count_out = 0;
      return VK_SUCCESS;
   }

   if (queue->submit.flushing) {
      queue->submit.flush_needed = true;
      mtx_unlock(&queue->submit.mutex);
      *submit_count_out = 0;
      return VK_SUCCESS;
   }

   queue->submit.flushing = true;

   for (;;) {
      queue->submit.flush_needed = false;

      if (vk_device_is_lost_no_report(device)) {
         vk_queue_set_lost(queue, "Device lost before deferred submission");
         vk_queue_drop_pending_locked(queue);
         result = VK_ERROR_DEVICE_LOST;
         break;
      }

      if (list_is_empty(&queue->submit.submits))
         break;

      struct vk_queue_submit *submit =
         list_first_entry(&queue->submit.submits,
                          struct vk_queue_submit, link);

      if (submit->_idle_sync)
         vk_queue_submit_storage(submit)->idle_claimed = true;
      mtx_unlock(&queue->submit.mutex);

      result = vk_queue_wait_pending(device, submit->wait_count,
                                     submit->waits, 0);
      if (result == VK_TIMEOUT) {
         const bool still_deferrable =
            vk_queue_submit_waits_private_deferrable(submit);
         mtx_lock(&queue->submit.mutex);
         if (vk_device_is_lost_no_report(device))
            continue;

         result = VK_SUCCESS;
         if (!still_deferrable &&
             queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE) {
            queue->submit.flushing = false;
            cnd_broadcast(&queue->submit.pop);
            result = vk_queue_enable_submit_thread_locked(queue);
            if (unlikely(result != VK_SUCCESS)) {
               result = vk_queue_set_lost(queue, "Cannot advance deferred submissions");
               vk_queue_drop_pending_locked(queue);
            }
            mtx_unlock(&queue->submit.mutex);
            *submit_count_out = submit_count;
            return result;
         }
         if (queue->submit.flush_needed &&
             queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE)
            continue;
         break;
      }
      if (unlikely(result != VK_SUCCESS)) {
         result = vk_queue_set_lost(queue, "Wait for time points failed");
         mtx_lock(&queue->submit.mutex);
         vk_queue_drop_pending_locked(queue);
         break;
      }

      result = vk_queue_submit_final(queue, submit, true,
                                     vk_queue_submit_storage(submit)->driver_waits);
      if (unlikely(result != VK_SUCCESS)) {
         result = vk_queue_set_lost(queue, "queue::driver_submit failed");
         mtx_lock(&queue->submit.mutex);
         vk_queue_drop_pending_locked(queue);
         break;
      }

      vk_queue_submit_cleanup(queue, submit);
      submit_count++;

      mtx_lock(&queue->submit.mutex);
      list_del(&submit->link);
      vk_queue_submit_free(queue, submit);
      p_atomic_dec(&queue->submit.deferred_count);
      p_atomic_dec(&device->deferred_submit_count);

      if (queue->submit.mode != VK_QUEUE_SUBMIT_MODE_IMMEDIATE)
         break;
   }

   queue->submit.flushing = false;
   cnd_broadcast(&queue->submit.pop);
   mtx_unlock(&queue->submit.mutex);

   *submit_count_out = submit_count;
   return result;
}

static VkResult
vk_queue_push_deferred(struct vk_queue *queue,
                       struct vk_queue_submit *submit)
{
   struct vk_device *device = queue->base.device;

   mtx_lock(&queue->submit.mutex);
   if (vk_device_is_lost_no_report(device)) {
      vk_queue_submit_signal_dropped(queue, submit);
      vk_queue_submit_destroy(queue, submit);
      mtx_unlock(&queue->submit.mutex);
      return VK_ERROR_DEVICE_LOST;
   }

   vk_queue_submit_mark_pending(submit);
   list_addtail(&submit->link, &queue->submit.submits);
   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      cnd_signal(&queue->submit.push);
      mtx_unlock(&queue->submit.mutex);
      return VK_SUCCESS;
   }

   p_atomic_inc(&queue->submit.deferred_count);
   p_atomic_inc(&device->deferred_submit_count);

   mtx_unlock(&queue->submit.mutex);

   return vk_device_flush_deferred(device);
}

static VkResult
vk_queue_start_submit_thread(struct vk_queue *queue)
{
   int ret;

   mtx_lock(&queue->submit.mutex);
   queue->submit.thread_run = true;
   mtx_unlock(&queue->submit.mutex);

   ret = thrd_create(&queue->submit.thread,
                     vk_queue_submit_thread_func,
                     queue);
   if (ret != thrd_success)
      return vk_errorf(queue, ret == thrd_nomem ? VK_ERROR_OUT_OF_HOST_MEMORY :
                                                VK_ERROR_UNKNOWN,
                       "thrd_create failed");

   return VK_SUCCESS;
}

static void
vk_queue_stop_submit_thread(struct vk_queue *queue)
{
   vk_queue_drain(queue);

   /* Kick the thread to disable it */
   mtx_lock(&queue->submit.mutex);
   queue->submit.thread_run = false;
   cnd_signal(&queue->submit.push);
   mtx_unlock(&queue->submit.mutex);

   thrd_join(queue->submit.thread, NULL);

   assert(list_is_empty(&queue->submit.submits));
   p_atomic_set(&queue->submit.mode, VK_QUEUE_SUBMIT_MODE_IMMEDIATE);
}

VkResult
vk_queue_enable_submit_thread(struct vk_queue *queue)
{
   assert(vk_device_supports_threaded_submit(queue->base.device));

   mtx_lock(&queue->submit.mutex);
   VkResult result = vk_queue_enable_submit_thread_locked(queue);
   mtx_unlock(&queue->submit.mutex);

   return result;
}

struct vulkan_submit_info {
   const void *pNext;

   uint32_t command_buffer_count;
   const VkCommandBufferSubmitInfo *command_buffers;

   uint32_t wait_count;
   const VkSemaphoreSubmitInfo *waits;

   uint32_t signal_count;
   const VkSemaphoreSubmitInfo *signals;

   uint32_t buffer_bind_count;
   const VkSparseBufferMemoryBindInfo *buffer_binds;

   uint32_t image_opaque_bind_count;
   const VkSparseImageOpaqueMemoryBindInfo *image_opaque_binds;

   uint32_t image_bind_count;
   const VkSparseImageMemoryBindInfo *image_binds;

   struct vk_fence *fence;

   bool is_protected;
};

static VkResult
vk_queue_submit_create(struct vk_queue *queue,
                       const struct vulkan_submit_info *info,
                       struct vk_queue_submit **submit_out)
{
   VkResult result;
   uint32_t sparse_memory_bind_entry_count = 0;
   uint32_t sparse_memory_image_bind_entry_count = 0;

   for (uint32_t i = 0; i < info->buffer_bind_count; ++i)
      sparse_memory_bind_entry_count += info->buffer_binds[i].bindCount;

   for (uint32_t i = 0; i < info->image_opaque_bind_count; ++i)
      sparse_memory_bind_entry_count += info->image_opaque_binds[i].bindCount;

   for (uint32_t i = 0; i < info->image_bind_count; ++i)
      sparse_memory_image_bind_entry_count += info->image_binds[i].bindCount;

   uint32_t signal_count = info->signal_count +
                           (info->fence != NULL);

   struct vk_queue_submit *submit =
      vk_queue_submit_alloc(queue, info->wait_count,
                            info->command_buffer_count,
                            info->buffer_bind_count,
                            info->image_opaque_bind_count,
                            info->image_bind_count,
                            sparse_memory_bind_entry_count,
                            sparse_memory_image_bind_entry_count,
                            signal_count,
                            info->is_protected);
   if (unlikely(submit == NULL))
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* From the Vulkan 1.2.194 spec:
    *
    *    "If the VkSubmitInfo::pNext chain does not include this structure,
    *    the batch defaults to use counter pass index 0."
    */
   const VkPerformanceQuerySubmitInfoKHR *perf_info =
      vk_find_struct_const(info->pNext, PERFORMANCE_QUERY_SUBMIT_INFO_KHR);
   submit->perf_pass_index = perf_info ? perf_info->counterPassIndex : 0;

   for (uint32_t i = 0; i < info->wait_count; i++)
      vk_queue_submit_add_semaphore_wait(queue, submit, &info->waits[i]);

   for (uint32_t i = 0; i < info->command_buffer_count; i++) {
      vk_queue_submit_add_command_buffer(queue, submit,
                                         &info->command_buffers[i]);
   }

   for (uint32_t i = 0; i < info->buffer_bind_count; ++i)
      vk_queue_submit_add_buffer_bind(queue, submit, &info->buffer_binds[i]);

   for (uint32_t i = 0; i < info->image_opaque_bind_count; ++i) {
      vk_queue_submit_add_image_opaque_bind(queue, submit,
                                            &info->image_opaque_binds[i]);
   }

   for (uint32_t i = 0; i < info->image_bind_count; ++i)
      vk_queue_submit_add_image_bind(queue, submit, &info->image_binds[i]);

   for (uint32_t i = 0; i < info->signal_count; i++) {
      result = vk_queue_submit_add_semaphore_signal(queue, submit,
                                                    &info->signals[i]);
      if (unlikely(result != VK_SUCCESS))
         goto fail;
   }

   if (info->fence != NULL)
      vk_queue_submit_add_fence_signal(queue, submit, info->fence);

   assert(signal_count == submit->signal_count);

   *submit_out = submit;

   return VK_SUCCESS;

fail:
   return vk_queue_submit_reject(queue, submit, result);
}

static VkResult
vk_queue_submit_move_binary_waits_to_temps(struct vk_device *device,
                                           struct vk_queue_submit *submit,
                                           bool move_non_shared)
{
   VkResult result;

   if (!submit->_has_binary_permanent_semaphore_wait)
      return VK_SUCCESS;

   /* Prepare every replacement before moving any permanent payload. */
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      if (vk_sync_get_flags(submit->waits[i].sync) & VK_SYNC_IS_TIMELINE)
         continue;

      /* From the Vulkan 1.2.194 spec:
       *
       *    "When a batch is submitted to a queue via a queue
       *    submission, and it includes semaphores to be waited on,
       *    it defines a memory dependency between prior semaphore
       *    signal operations and the batch, and defines semaphore
       *    wait operations.
       *
       *    Such semaphore wait operations set the semaphores
       *    created with a VkSemaphoreType of
       *    VK_SEMAPHORE_TYPE_BINARY to the unsignaled state."
       *
       * For threaded submit, we depend on tracking the unsignaled
       * state of binary semaphores to determine when we can safely
       * submit.  The VK_SYNC_WAIT_PENDING check above as well as the
       * one in the sumbit thread depend on all binary semaphores
       * being reset when they're not in active use from the point
       * of view of the client's CPU timeline.  This means we need to
       * reset them inside vkQueueSubmit and cannot wait until the
       * actual submit which happens later in the thread.
       *
       * We've already stolen temporary semaphore payloads above as
       * part of basic semaphore processing.  We steal permanent
       * semaphore payloads here by way of vk_sync_move.  For shared
       * semaphores, this can be a bit expensive (sync file import
       * and export) but, for non-shared semaphores, it can be made
       * fairly cheap.  Also, we only do this semaphore swapping in
       * the case where you have real timelines AND the client is
       * using timeline semaphores with wait-before-signal (that's
       * the only way to get a submit thread) AND mixing those with
       * waits on binary semaphores AND said binary semaphore is
       * using its permanent payload.  In other words, this code
       * should basically only ever get executed in CTS tests.
       */
      if (submit->_wait_temps[i] != NULL)
         continue;

      if (!move_non_shared &&
          !(vk_sync_get_flags(submit->waits[i].sync) & VK_SYNC_IS_SHARED))
         continue;

      /* From the Vulkan 1.2.194 spec:
       *
       *    VUID-vkQueueSubmit-pWaitSemaphores-03238
       *
       *    "All elements of the pWaitSemaphores member of all
       *    elements of pSubmits created with a VkSemaphoreType of
       *    VK_SEMAPHORE_TYPE_BINARY must reference a semaphore
       *    signal operation that has been submitted for execution
       *    and any semaphore signal operations on which it depends
       *    (if any) must have also been submitted for execution."
       *
       * Therefore, we can safely do a blocking wait here and it
       * won't actually block for long.  This ensures that the
       * vk_sync_move below will succeed.
       */
      if (!vk_sync_wait_is_known_pending(submit->waits[i].sync, 0)) {
         result = vk_sync_wait_pending_from_host(device, 1, &submit->waits[i]);
         if (unlikely(result != VK_SUCCESS))
            return result;
      }

      result = vk_sync_create(device,
                              submit->waits[i].sync->type,
                              0 /* flags */,
                              0 /* initial value */,
                              &submit->_wait_temps[i]);
      if (unlikely(result != VK_SUCCESS))
         return result;
   }

   struct vk_queue_wait_owner *owners = vk_queue_submit_storage(submit)->wait_owners;
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct vk_sync *sync = submit->waits[i].sync;
      struct vk_sync *temp = submit->_wait_temps[i];
      if (temp == NULL || temp == sync)
         continue;

      result = vk_sync_move(device, temp, sync);
      if (unlikely(result != VK_SUCCESS))
         return result;

      owners[i].permanent = sync;
      submit->waits[i].sync = temp;
   }

   return VK_SUCCESS;
}

static VkResult
vk_queue_reset_binary_waits(struct vk_queue *queue,
                            struct vk_queue_submit *submit)
{
   /* If threaded submit is possible on this device, we need to ensure that
    * binary semaphore payloads get reset so that any other threads can
    * properly wait on them for dependency checking.  Because we don't
    * currently have a submit thread, we can directly reset those binary
    * semaphore payloads.
    *
    * If the vk_sync is in our signal set, we can consider it to have been
    * both reset and signaled by queue_submit_final().  A reset in this case
    * would be wrong because it would throw away our signal operation.  If we
    * don't signal the vk_sync, then we need to reset it.
    */
   if (!vk_device_supports_threaded_submit(queue->base.device) ||
       !submit->_has_binary_permanent_semaphore_wait)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < submit->wait_count; i++) {
      if (submit->waits[i].sync == NULL ||
          (vk_sync_get_flags(submit->waits[i].sync) & VK_SYNC_IS_TIMELINE) ||
          submit->_wait_temps[i] != NULL)
         continue;

      bool was_signaled = false;
      for (uint32_t j = 0; j < submit->signal_count; j++) {
         if (submit->signals[j].sync == submit->waits[i].sync) {
            was_signaled = true;
            break;
         }
      }

      if (!was_signaled) {
         VkResult result = vk_sync_reset(queue->base.device,
                                         submit->waits[i].sync);
         if (unlikely(result != VK_SUCCESS))
            return result;
      }
   }

   return VK_SUCCESS;
}

static VkResult
vk_queue_defer_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   VkResult result;

   /* Starting the worker can fail or wait for a flusher. Do it before
    * enqueuing this submit or moving any binary wait payloads. */
   if (!vk_queue_submit_waits_private_deferrable(submit)) {
      result = vk_queue_enable_submit_thread(queue);
      if (unlikely(result != VK_SUCCESS))
         goto fail;
   }

   result = vk_queue_submit_move_binary_waits_to_temps(queue->base.device,
                                                       submit, true);
   if (unlikely(result != VK_SUCCESS))
      goto fail;

   return vk_queue_push_deferred(queue, submit);

fail:
   return vk_queue_submit_reject(queue, submit, result);
}

static VkResult
vk_queue_submit(struct vk_queue *queue,
                struct vk_queue_submit *submit)
{
   struct vk_device *device = queue->base.device;
   VkResult result;

   /* If this device supports threaded submit, we can't rely on the client
    * ordering requirements to ensure submits happen in the right order.  Even
    * if this queue doesn't have a submit thread, another queue (possibly in a
    * different process) may and that means we our dependencies may not have
    * been submitted to the kernel yet.  Do a quick zero-timeout WAIT_PENDING
    * on any wait semaphores not already known pending to see if we need to
    * start up our own thread.
    */
   const bool has_deferred = vk_queue_has_deferred_submit(queue);
   const enum vk_queue_submit_mode mode = p_atomic_read(&queue->submit.mode);
   if (device->submit_mode == VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND &&
       mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE) {
      if (has_deferred)
         return vk_queue_defer_submit(queue, submit);

      result = vk_queue_wait_pending(device, submit->wait_count, submit->waits, 0);
      if (result == VK_TIMEOUT)
         return vk_queue_defer_submit(queue, submit);
      if (unlikely(result != VK_SUCCESS))
         goto reject;
   }

   switch (mode) {
   case VK_QUEUE_SUBMIT_MODE_IMMEDIATE: {
      /* If threaded submit is possible on this device, we need to ensure that
       * binary semaphore payloads get reset so that any other threads can
       * properly wait on them for dependency checking.  Because we don't
       * currently have a submit thread, we can directly reset most binary
       * semaphore payloads.  However, for shared semaphores the loop below
       * doesn't work because we we can't reliably check that a wait was never
       * signaled since two different vk_sync structs can refer to the same
       * underlying sync primitive.  For shared semaphores, we have to fall
       * back to moving them to temporaries like we do in the threaded case.
       */
      if (vk_device_supports_threaded_submit(device)) {
         result = vk_queue_submit_move_binary_waits_to_temps(device, submit, false);
         if (unlikely(result != VK_SUCCESS))
            goto reject;
      }

      const bool had_signals = submit->signal_count > 0;
      struct vk_queue_submit_alloc *alloc = vk_queue_submit_storage(submit);
      result = vk_queue_submit_immediate(queue, submit, alloc->driver_waits);
      if (unlikely(result != VK_SUCCESS)) {
         if (result == VK_ERROR_OUT_OF_HOST_MEMORY ||
             result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
            goto reject;
         goto fail;
      }

      result = vk_queue_reset_binary_waits(queue, submit);
      if (unlikely(result != VK_SUCCESS)) {
         result = vk_queue_set_lost(queue, "Cannot reset submitted binary wait");
         goto fail;
      }

      vk_queue_submit_destroy(queue, submit);
      if (had_signals &&
          unlikely(p_atomic_read(&device->deferred_submit_count) > 0))
         return vk_device_flush_deferred(device);
      return result;
   }

   case VK_QUEUE_SUBMIT_MODE_DEFERRED:
      result = vk_queue_push_submit(queue, submit);
      if (unlikely(result != VK_SUCCESS))
         return result;
      return vk_device_flush(queue->base.device);

   case VK_QUEUE_SUBMIT_MODE_THREADED:
      result = vk_queue_submit_move_binary_waits_to_temps(device, submit, true);
      if (unlikely(result != VK_SUCCESS))
         goto reject;

      return vk_queue_push_submit(queue, submit);

   case VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND:
      UNREACHABLE("Invalid vk_queue::submit.mode");
   }
   UNREACHABLE("Invalid submit mode");

fail:
   vk_queue_submit_destroy(queue, submit);
   return result;

reject:
   return vk_queue_submit_reject(queue, submit, result);
}

/* The batches of a vkQueueSubmit2 or vkQueueBindSparse call, read through
 * the application's structures before any batch is built.
 */
struct vk_queue_batches {
   uint32_t count;
   const VkSubmitInfo2 *submits;
   const VkBindSparseInfo *binds;
};

static uint32_t
vk_queue_batch_semaphore_count(const struct vk_queue_batches *batches,
                               uint32_t batch, bool signal)
{
   if (batches->submits != NULL) {
      const VkSubmitInfo2 *info = &batches->submits[batch];
      return signal ? info->signalSemaphoreInfoCount :
                      info->waitSemaphoreInfoCount;
   }

   const VkBindSparseInfo *info = &batches->binds[batch];
   return signal ? info->signalSemaphoreCount : info->waitSemaphoreCount;
}

static struct vk_semaphore *
vk_queue_batch_semaphore(const struct vk_queue_batches *batches,
                         uint32_t batch, uint32_t index, bool signal,
                         uint64_t *value_out)
{
   if (batches->submits != NULL) {
      const VkSubmitInfo2 *info = &batches->submits[batch];
      const VkSemaphoreSubmitInfo *sem = signal ?
         &info->pSignalSemaphoreInfos[index] : &info->pWaitSemaphoreInfos[index];
      VK_FROM_HANDLE(vk_semaphore, semaphore, sem->semaphore);
      *value_out = semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE ? sem->value : 0;
      return semaphore;
   }

   const VkBindSparseInfo *info = &batches->binds[batch];
   VK_FROM_HANDLE(vk_semaphore, semaphore, signal ? info->pSignalSemaphores[index] :
                                                    info->pWaitSemaphores[index]);
   *value_out = 0;
   if (semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE) {
      const VkTimelineSemaphoreSubmitInfo *timeline =
         vk_find_struct_const(info->pNext, TIMELINE_SEMAPHORE_SUBMIT_INFO);
      if (timeline != NULL) {
         *value_out = signal ? timeline->pSignalSemaphoreValues[index] :
                               timeline->pWaitSemaphoreValues[index];
      }
   }
   return semaphore;
}

/* Whether the batch would start a submit worker if it were deferred. Only a
 * batch whose waits are all on private timelines can be parked inline; see
 * vk_queue_submit_waits_private_deferrable().
 */
static bool
vk_queue_batch_needs_worker_if_deferred(const struct vk_queue_batches *batches,
                                        uint32_t batch)
{
   const uint32_t count = vk_queue_batch_semaphore_count(batches, batch, false);
   for (uint32_t i = 0; i < count; i++) {
      uint64_t value;
      struct vk_semaphore *semaphore =
         vk_queue_batch_semaphore(batches, batch, i, false, &value);
      if (semaphore->type != VK_SEMAPHORE_TYPE_TIMELINE ||
          (value != 0 && !vk_sync_is_private(vk_semaphore_get_active_sync(semaphore))))
         return true;
   }
   return false;
}

/* Whether a batch before `batch` signals `semaphore` with at least `value`. */
static bool
vk_queue_batch_signaled_earlier(const struct vk_queue_batches *batches,
                                uint32_t batch,
                                const struct vk_semaphore *semaphore,
                                uint64_t value)
{
   for (uint32_t b = 0; b < batch; b++) {
      const uint32_t count = vk_queue_batch_semaphore_count(batches, b, true);
      for (uint32_t i = 0; i < count; i++) {
         uint64_t signal_value;
         if (vk_queue_batch_semaphore(batches, b, i, true, &signal_value) == semaphore &&
             signal_value >= value)
            return true;
      }
   }
   return false;
}

/* Whether every wait of the batch will be pending when it is admitted,
 * provided that no earlier batch of the call is deferred: each wait is
 * pending now, known locally or found by a zero-timeout query, or signaled
 * by an earlier batch of the call, which is then already submitted.
 */
static bool
vk_queue_batch_waits_ready(struct vk_queue *queue,
                           const struct vk_queue_batches *batches,
                           uint32_t batch)
{
   const uint32_t count = vk_queue_batch_semaphore_count(batches, batch, false);
   for (uint32_t i = 0; i < count; i++) {
      uint64_t value;
      struct vk_semaphore *semaphore =
         vk_queue_batch_semaphore(batches, batch, i, false, &value);
      const struct vk_sync_wait wait = {
         .sync = vk_semaphore_get_active_sync(semaphore),
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .wait_value = value,
      };
      if (vk_sync_wait_is_known_pending(wait.sync, value) ||
          vk_queue_batch_signaled_earlier(batches, batch, semaphore, value))
         continue;

      if (vk_queue_wait_pending(queue->base.device, 1, &wait, 0) != VK_SUCCESS)
         return false;
   }
   return true;
}

/* Admission cannot roll back a batch that was already submitted, so a call
 * whose later batch could start the submit worker starts it before building
 * any batch. A later batch is deferred when an earlier batch of the call is
 * parked or one of its own waits is not pending. A concurrent call on an
 * internally synchronized queue can park work at any time. The first batch
 * starts any worker it needs itself, before anything is admitted.
 */
static VkResult
vk_queue_preflight_batches(struct vk_queue *queue,
                           const struct vk_queue_batches *batches)
{
   if (batches->count < 2 ||
       queue->base.device->submit_mode != VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND ||
       p_atomic_read(&queue->submit.mode) != VK_QUEUE_SUBMIT_MODE_IMMEDIATE)
      return VK_SUCCESS;

   uint32_t last = 0;
   for (uint32_t i = batches->count; i-- > 1;) {
      if (vk_queue_batch_needs_worker_if_deferred(batches, i)) {
         last = i;
         break;
      }
   }
   if (last == 0)
      return VK_SUCCESS;

   bool may_defer = queue->internally_synchronized ||
                    vk_queue_has_deferred_submit(queue);
   for (uint32_t i = 0; i <= last; i++) {
      if (!may_defer)
         may_defer = !vk_queue_batch_waits_ready(queue, batches, i);
      if (may_defer && i > 0 &&
          vk_queue_batch_needs_worker_if_deferred(batches, i))
         return vk_queue_enable_submit_thread(queue);
   }

   return VK_SUCCESS;
}

static void
vk_queue_stage_submit(struct vk_queue *queue, struct list_head *staged,
                      struct vk_queue_submit *submit)
{
   if (!list_is_empty(staged)) {
      struct vk_queue_submit *last =
         list_last_entry(staged, struct vk_queue_submit, link);
      list_del(&last->link);
      struct vk_queue_submit *merged = vk_queue_submits_merge(queue, last, submit);
      if (merged != NULL) {
         submit = merged;
      } else {
         list_addtail(&last->link, staged);
      }
   }

   list_addtail(&submit->link, staged);
}

static void
vk_queue_reject_staged(struct vk_queue *queue, struct list_head *staged)
{
   while (!list_is_empty(staged)) {
      struct vk_queue_submit *submit =
         list_last_entry(staged, struct vk_queue_submit, link);
      list_del(&submit->link);
      vk_queue_submit_reject(queue, submit, VK_SUCCESS);
   }
}

static VkResult
vk_queue_admit_staged(struct vk_queue *queue, struct list_head *staged)
{
   bool admitted = false;

   while (!list_is_empty(staged)) {
      struct vk_queue_submit *submit =
         list_first_entry(staged, struct vk_queue_submit, link);
      list_del(&submit->link);

      VkResult result = vk_queue_submit(queue, submit);
      if (unlikely(result != VK_SUCCESS)) {
         vk_queue_reject_staged(queue, staged);
         /* Driver submission and binary payload moves may still fail.
          * Once an earlier batch is admitted those effects cannot be
          * rolled back and the application cannot retry the call.
          */
         if (admitted && result != VK_ERROR_DEVICE_LOST)
            result = vk_queue_set_lost(queue, "Cannot complete queue submission");
         return result;
      }

      admitted = true;
   }

   return VK_SUCCESS;
}

/* A submission that observes device loss drops the submissions parked inline
 * on every queue and publishes their signals. A host wait that started while
 * nothing was parked blocks in a single backend call and never polls for the
 * loss, so it would otherwise wait for a payload that is never submitted.
 */
static VkResult
vk_queue_submit_result(struct vk_queue *queue, VkResult result)
{
   if (unlikely(result == VK_ERROR_DEVICE_LOST))
      vk_device_flush_deferred(queue->base.device);
   return result;
}

static VkResult
vk_queue_submit_signal(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   VkResult result;
   const bool has_deferred = vk_queue_has_deferred_submit(queue);
   switch (p_atomic_read(&queue->submit.mode)) {
   case VK_QUEUE_SUBMIT_MODE_IMMEDIATE:
      if (unlikely(has_deferred)) {
         result = vk_queue_push_deferred(queue, submit);
         break;
      }

      result = vk_queue_submit_final(queue, submit, false, NULL);
      vk_queue_submit_destroy(queue, submit);
      if (likely(result == VK_SUCCESS) &&
          unlikely(p_atomic_read(&queue->base.device->deferred_submit_count) > 0))
         result = vk_device_flush_deferred(queue->base.device);
      break;

   case VK_QUEUE_SUBMIT_MODE_DEFERRED:
      result = vk_queue_push_submit(queue, submit);
      if (likely(result == VK_SUCCESS))
         result = vk_device_flush(queue->base.device);
      break;

   case VK_QUEUE_SUBMIT_MODE_THREADED:
      result = vk_queue_push_submit(queue, submit);
      break;

   case VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND:
   default:
      UNREACHABLE("Invalid vk_queue::submit.mode");
   }

   return vk_queue_submit_result(queue, result);
}

static struct vk_queue_submit *
vk_queue_signal_submit_alloc(struct vk_queue *queue, struct vk_sync *sync)
{
   struct vk_queue_submit *submit = vk_queue_submit_alloc(queue, 0, 0, 0, 0, 0,
                                                          0, 0, 1, false);
   if (submit != NULL)
      vk_queue_submit_add_sync_signal(queue, submit, sync, 0);
   return submit;
}

static VkResult
vk_queue_signal_sync(struct vk_queue *queue, struct vk_sync *sync)
{
   struct vk_queue_submit *submit = vk_queue_signal_submit_alloc(queue, sync);
   if (unlikely(submit == NULL))
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   return vk_queue_submit_signal(queue, submit);
}

void
vk_queue_finish(struct vk_queue *queue)
{
   /* Wait for sibling workers to release their references before destroying
    * the queue. Never hold the list mutex while draining or joining. */
   if (queue->listed)
      vk_device_remove_queue(queue->base.device, queue);

   if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      vk_queue_stop_submit_thread(queue);
   } else if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
              p_atomic_read(&queue->submit.deferred_count) > 0) {
      mtx_lock(&queue->submit.mutex);
      while (queue->submit.flushing)
         cnd_wait(&queue->submit.pop, &queue->submit.mutex);
      uint32_t remaining = p_atomic_read(&queue->submit.deferred_count);
      if (remaining) {
         p_atomic_set(&queue->submit.deferred_count, 0);
         p_atomic_add(&queue->base.device->deferred_submit_count,
                      -(int32_t)remaining);
      }
      mtx_unlock(&queue->submit.mutex);
   }

   while (!list_is_empty(&queue->submit.submits)) {
      assert(vk_device_is_lost_no_report(queue->base.device));

      struct vk_queue_submit *submit =
         list_first_entry(&queue->submit.submits,
                          struct vk_queue_submit, link);

      list_del(&submit->link);
      vk_queue_submit_destroy(queue, submit);
   }

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   if (queue->anb_semaphore != VK_NULL_HANDLE) {
      struct vk_device *device = queue->base.device;
      device->dispatch_table.DestroySemaphore(vk_device_to_handle(device),
                                              queue->anb_semaphore, NULL);
   }
#endif

   cnd_destroy(&queue->submit.pop);
   cnd_destroy(&queue->submit.push);
   mtx_destroy(&queue->submit.mutex);

   util_dynarray_foreach (&queue->labels, VkDebugUtilsLabelEXT, label)
      vk_free(&queue->base.device->alloc, (void *)label->pLabelName);
   util_dynarray_fini(&queue->labels);

   simple_mtx_destroy(&queue->lock);
   vk_object_base_finish(&queue->base);
}

void
vk_queue_set_emulated(struct vk_queue *emulated, struct vk_queue *real)
{
   assert(emulated != real);
   assert(emulated->driver_submit == NULL);
   assert(real->real_queue == NULL || real->real_queue == real);

   /* Mark the real queue as owning emulated aliases. Runs at device-init
    * time, single-threaded with respect to other queue setup, so no
    * synchronization is needed here.
    */
   real->real_queue = real;
   emulated->real_queue = real;
}

static VkResult
vk_queue_submit2(struct vk_queue *queue, uint32_t submitCount,
                 const VkSubmitInfo2 *pSubmits, struct vk_fence *fence)
{
   VkResult result;

   if (vk_device_is_lost(queue->base.device))
      return VK_ERROR_DEVICE_LOST;

   if (submitCount == 0) {
      if (fence == NULL) {
         return VK_SUCCESS;
      } else {
         return vk_queue_signal_sync(queue, vk_fence_get_active_sync(fence));
      }
   }

   /* Fast path for a single immediate submit with small arrays: keep the
    * submission descriptor and small arrays on the stack instead of hitting
    * the device allocator on every queue submission.  Wait semaphores can
    * stay on this path when every wait uses a non-shared permanent payload
    * and (for THREADED_ON_DEMAND) is already known pending.
    */
   if (submitCount == 1 &&
       vk_queue_has_immediate_submit(queue) &&
       queue->base.device->timeline_mode != VK_DEVICE_TIMELINE_MODE_EMULATED &&
       pSubmits[0].waitSemaphoreInfoCount <= 4 &&
       pSubmits[0].commandBufferInfoCount <= 4 &&
       pSubmits[0].signalSemaphoreInfoCount <= 4u - (fence != NULL)) {
      const bool check_pending =
         queue->base.device->submit_mode == VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND;
      bool can_fast_path = true;

      for (uint32_t j = 0; j < pSubmits[0].waitSemaphoreInfoCount; j++) {
         const VkSemaphoreSubmitInfo *wait_info =
            &pSubmits[0].pWaitSemaphoreInfos[j];
         VK_FROM_HANDLE(vk_semaphore, semaphore, wait_info->semaphore);
         const uint64_t wait_value =
            semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE ? wait_info->value : 0;

         if (semaphore->temporary != NULL ||
             (vk_sync_get_flags(&semaphore->permanent) & VK_SYNC_IS_SHARED) ||
             (check_pending &&
              !vk_sync_wait_is_known_pending(&semaphore->permanent, wait_value))) {
            can_fast_path = false;
            break;
         }
      }

      if (can_fast_path) {
         struct vk_sync_wait waits[4];
         struct vk_sync *wait_temps[4] = { NULL };
         struct vk_command_buffer *cmd_bufs[4];
         struct vk_sync_signal signals[4];
         struct vk_queue_submit stack_submit = {
            .waits = waits,
            ._wait_temps = wait_temps,
            .command_buffers = cmd_bufs,
            .signals = signals,
            .is_protected = !!(pSubmits[0].flags & VK_SUBMIT_PROTECTED_BIT),
         };
         const VkPerformanceQuerySubmitInfoKHR *perf_info =
            vk_find_struct_const(pSubmits[0].pNext,
                                 PERFORMANCE_QUERY_SUBMIT_INFO_KHR);
         stack_submit.perf_pass_index =
            perf_info ? perf_info->counterPassIndex : 0;

         for (uint32_t j = 0; j < pSubmits[0].waitSemaphoreInfoCount; j++) {
            vk_queue_submit_add_semaphore_wait(queue, &stack_submit,
                                               &pSubmits[0].pWaitSemaphoreInfos[j]);
         }

         for (uint32_t j = 0; j < pSubmits[0].commandBufferInfoCount; j++) {
            vk_queue_submit_add_command_buffer(queue, &stack_submit,
                                               &pSubmits[0].pCommandBufferInfos[j]);
         }

         for (uint32_t j = 0; j < pSubmits[0].signalSemaphoreInfoCount; j++) {
            result = vk_queue_submit_add_semaphore_signal(
               queue, &stack_submit, &pSubmits[0].pSignalSemaphoreInfos[j]);
            if (unlikely(result != VK_SUCCESS))
               return result;
         }

         if (fence != NULL)
            vk_queue_submit_add_fence_signal(queue, &stack_submit, fence);

         struct vk_sync_wait driver_waits[ARRAY_SIZE(waits)];
         result = vk_queue_submit_immediate(queue, &stack_submit, driver_waits);
         if (unlikely(result != VK_SUCCESS))
            return result;

         result = vk_queue_reset_binary_waits(queue, &stack_submit);
         if (unlikely(result != VK_SUCCESS))
            return vk_queue_set_lost(queue, "Cannot reset submitted binary wait");

         if (stack_submit.signal_count > 0 &&
             unlikely(p_atomic_read(&queue->base.device->deferred_submit_count) > 0))
            return vk_device_flush_deferred(queue->base.device);

         return VK_SUCCESS;
      }
   }

   const struct vk_queue_batches batches = {
      .count = submitCount,
      .submits = pSubmits,
   };
   result = vk_queue_preflight_batches(queue, &batches);
   if (unlikely(result != VK_SUCCESS))
      return result;

   struct list_head staged;
   list_inithead(&staged);
   for (uint32_t i = 0; i < submitCount; i++) {
      struct vulkan_submit_info info = {
         .pNext = pSubmits[i].pNext,
         .command_buffer_count = pSubmits[i].commandBufferInfoCount,
         .command_buffers = pSubmits[i].pCommandBufferInfos,
         .wait_count = pSubmits[i].waitSemaphoreInfoCount,
         .waits = pSubmits[i].pWaitSemaphoreInfos,
         .signal_count = pSubmits[i].signalSemaphoreInfoCount,
         .signals = pSubmits[i].pSignalSemaphoreInfos,
         .fence = i == submitCount - 1 ? fence : NULL,
         .is_protected = !!(pSubmits[i].flags & VK_SUBMIT_PROTECTED_BIT),
      };
      struct vk_queue_submit *submit;
      result = vk_queue_submit_create(queue, &info, &submit);
      if (unlikely(result != VK_SUCCESS)) {
         vk_queue_reject_staged(queue, &staged);
         return result;
      }

      vk_queue_stage_submit(queue, &staged, submit);
   }

   return vk_queue_admit_staged(queue, &staged);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_QueueSubmit2(VkQueue _queue,
                          uint32_t submitCount,
                          const VkSubmitInfo2 *pSubmits,
                          VkFence _fence)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   VK_FROM_HANDLE(vk_fence, fence, _fence);

   return vk_queue_submit_result(queue,
      vk_queue_submit2(queue, submitCount, pSubmits, fence));
}

static VkResult
vk_queue_bind_sparse(struct vk_queue *queue, uint32_t bindInfoCount,
                     const VkBindSparseInfo *pBindInfo, struct vk_fence *fence)
{
   VkResult result;

   if (vk_device_is_lost(queue->base.device))
      return VK_ERROR_DEVICE_LOST;

   if (bindInfoCount == 0) {
      if (fence == NULL) {
         return VK_SUCCESS;
      } else {
         return vk_queue_signal_sync(queue, vk_fence_get_active_sync(fence));
      }
   }

   const struct vk_queue_batches batches = {
      .count = bindInfoCount,
      .binds = pBindInfo,
   };
   result = vk_queue_preflight_batches(queue, &batches);
   if (unlikely(result != VK_SUCCESS))
      return result;

   struct list_head staged;
   list_inithead(&staged);
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      const VkTimelineSemaphoreSubmitInfo *timeline_info =
         vk_find_struct_const(pBindInfo[i].pNext, TIMELINE_SEMAPHORE_SUBMIT_INFO);

      STACK_ARRAY(VkSemaphoreSubmitInfo, wait_semaphore_infos,
                  pBindInfo[i].waitSemaphoreCount);
      STACK_ARRAY(VkSemaphoreSubmitInfo, signal_semaphore_infos,
                  pBindInfo[i].signalSemaphoreCount);

      if (!wait_semaphore_infos || !signal_semaphore_infos) {
         STACK_ARRAY_FINISH(wait_semaphore_infos);
         STACK_ARRAY_FINISH(signal_semaphore_infos);
         vk_queue_reject_staged(queue, &staged);
         return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      for (uint32_t j = 0; j < pBindInfo[i].waitSemaphoreCount; j++) {
         VK_FROM_HANDLE(vk_semaphore, semaphore, pBindInfo[i].pWaitSemaphores[j]);

         uint64_t wait_value = 0;
         if (timeline_info && semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            /* From the Vulkan 1.3.204 spec:
             *
             *    VUID-VkBindSparseInfo-pNext-03248
             *
             *    "If the pNext chain of this structure includes a VkTimelineSemaphoreSubmitInfo structure
             *    and any element of pSignalSemaphores was created with a VkSemaphoreType of
             *    VK_SEMAPHORE_TYPE_TIMELINE, then its signalSemaphoreValueCount member must equal
             *    signalSemaphoreCount"
             */
            assert(timeline_info->waitSemaphoreValueCount == pBindInfo[i].waitSemaphoreCount);
            wait_value = timeline_info->pWaitSemaphoreValues[j];
         }

         wait_semaphore_infos[j] = (VkSemaphoreSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = pBindInfo[i].pWaitSemaphores[j],
            .value = wait_value,
         };
      }

      for (uint32_t j = 0; j < pBindInfo[i].signalSemaphoreCount; j++) {
         VK_FROM_HANDLE(vk_semaphore, semaphore, pBindInfo[i].pSignalSemaphores[j]);

         uint64_t signal_value = 0;
         if (timeline_info && semaphore->type == VK_SEMAPHORE_TYPE_TIMELINE) {
            /* From the Vulkan 1.3.204 spec:
             *
             * VUID-VkBindSparseInfo-pNext-03247
             *
             *    "If the pNext chain of this structure includes a VkTimelineSemaphoreSubmitInfo structure
             *    and any element of pWaitSemaphores was created with a VkSemaphoreType of
             *    VK_SEMAPHORE_TYPE_TIMELINE, then its waitSemaphoreValueCount member must equal
             *    waitSemaphoreCount"
             */
            assert(timeline_info->signalSemaphoreValueCount == pBindInfo[i].signalSemaphoreCount);
            signal_value = timeline_info->pSignalSemaphoreValues[j];
         }

         signal_semaphore_infos[j] = (VkSemaphoreSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = pBindInfo[i].pSignalSemaphores[j],
            .value = signal_value,
         };
      }
      struct vulkan_submit_info info = {
         .pNext = pBindInfo[i].pNext,
         .wait_count = pBindInfo[i].waitSemaphoreCount,
         .waits = wait_semaphore_infos,
         .signal_count = pBindInfo[i].signalSemaphoreCount,
         .signals = signal_semaphore_infos,
         .buffer_bind_count = pBindInfo[i].bufferBindCount,
         .buffer_binds = pBindInfo[i].pBufferBinds,
         .image_opaque_bind_count = pBindInfo[i].imageOpaqueBindCount,
         .image_opaque_binds = pBindInfo[i].pImageOpaqueBinds,
         .image_bind_count = pBindInfo[i].imageBindCount,
         .image_binds = pBindInfo[i].pImageBinds,
         .fence = i == bindInfoCount - 1 ? fence : NULL
      };
      struct vk_queue_submit *submit;
      result = vk_queue_submit_create(queue, &info, &submit);

      STACK_ARRAY_FINISH(wait_semaphore_infos);
      STACK_ARRAY_FINISH(signal_semaphore_infos);

      if (unlikely(result != VK_SUCCESS)) {
         vk_queue_reject_staged(queue, &staged);
         return result;
      }

      vk_queue_stage_submit(queue, &staged, submit);
   }

   return vk_queue_admit_staged(queue, &staged);
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_QueueBindSparse(VkQueue _queue,
                          uint32_t bindInfoCount,
                          const VkBindSparseInfo *pBindInfo,
                          VkFence _fence)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   VK_FROM_HANDLE(vk_fence, fence, _fence);

   return vk_queue_submit_result(queue,
      vk_queue_bind_sparse(queue, bindInfoCount, pBindInfo, fence));
}

static const struct vk_sync_type *
get_cpu_wait_type(struct vk_physical_device *pdevice)
{
   for (const struct vk_sync_type *const *t =
        pdevice->supported_sync_types; *t; t++) {
      if (((*t)->features & VK_SYNC_FEATURE_BINARY) &&
          ((*t)->features & VK_SYNC_FEATURE_CPU_WAIT))
         return *t;
   }

   UNREACHABLE("You must have a non-timeline CPU wait sync type");
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_QueueWaitIdle(VkQueue _queue)
{
   MESA_TRACE_FUNC();

   VK_FROM_HANDLE(vk_queue, queue, _queue);
   VkResult result;

   if (vk_device_is_lost(queue->base.device))
      return vk_device_check_status_after_wait(queue->base.device);

   const struct vk_sync_type *sync_type =
      get_cpu_wait_type(queue->base.device->physical);

   struct vk_sync *sync;
   result = vk_sync_create(queue->base.device, sync_type, 0, 0, &sync);
   if (unlikely(result != VK_SUCCESS))
      return result;

   struct vk_device *device = queue->base.device;
   struct vk_queue_submit *submit = vk_queue_signal_submit_alloc(queue, sync);
   if (unlikely(submit == NULL)) {
      vk_sync_destroy(device, sync);
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct vk_queue_submit_alloc *alloc = vk_queue_submit_storage(submit);
   submit->_idle_sync = sync;
   alloc->idle_refs = 2;

   result = vk_queue_submit_signal(queue, submit);
   if (likely(result == VK_SUCCESS)) {
      const struct vk_sync_wait wait = { .sync = sync };
      result = vk_sync_wait_many_loss_aware(device, 1, &wait,
                                           VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
   }

   VkResult device_status = vk_device_check_status_after_wait(device);
   if (device_status != VK_SUCCESS)
      result = device_status;

   if (unlikely(result != VK_SUCCESS)) {
      mtx_lock(&queue->submit.mutex);
      if (list_is_linked(&submit->link) && !alloc->idle_claimed) {
         list_del(&submit->link);
         if (queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE) {
            p_atomic_dec(&queue->submit.deferred_count);
            p_atomic_dec(&device->deferred_submit_count);
         }
         vk_queue_submit_destroy(queue, submit);
         cnd_broadcast(&queue->submit.pop);
      }
      mtx_unlock(&queue->submit.mutex);
   }

   /* A worker or flusher that already claimed the marker keeps it alive. */
   vk_queue_submit_free(queue, submit);
   return result;
}
