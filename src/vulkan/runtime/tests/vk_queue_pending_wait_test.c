/* SPDX-License-Identifier: MIT */

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_fence.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef VK_QUEUE_TEST_WRAP_THREAD
#include <fcntl.h>
#include <unistd.h>
#endif

struct mock_sync {
   struct vk_sync base;
   uint64_t pending_point;
};

static int pending_wait_calls;
static int pending_wait_items;
static int reset_calls;
static int driver_submit_calls;
static int last_driver_submit_wait_count;
static int alloc_calls;
static int free_calls;
static bool fail_next_submit_oom;
static int track_allocs;
static int fail_alloc_at;

#ifdef VK_QUEUE_TEST_WRAP_THREAD
static uintptr_t expected_temporary;
static int temporary_seen;
static int pause_complete_wait;
static int complete_wait_entered;
static int fail_complete_wait;
static int observe_complete_wait;
static int ignore_complete_signals;
static struct vk_sync *observed_idle_sync;
static int idle_sync_finished;
static int fail_move_at;
static int move_calls;
static uint64_t observed_binary_payloads;
static int observe_binary_payloads;
static struct vk_queue *paused_oom_queue;
static int expire_one_slice;
static unsigned backend_loss_count;
static bool backend_loss_poll;
static int driver_fault;
static struct vk_queue *lose_in_callback;
static struct vk_queue *walk_queue;
static int walked_queues;
#endif

/* Gate for holding a submit inside driver_submit, the way a real submit
 * ioctl returns some time after the kernel made its fence visible to other
 * waiters.
 */
enum gate_mode {
   GATE_NONE,
   GATE_AFTER_SIGNAL,
   GATE_BEFORE_SIGNAL,
};
static int gate_mode;
static int in_gate;
static int gate_open;
static struct vk_queue *gate_queue;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "%s\n", message);
      exit(EXIT_FAILURE);
   }
}

static void *VKAPI_CALL
counting_alloc(void *user_data, size_t size, size_t alignment,
               VkSystemAllocationScope scope)
{
   if (p_atomic_read(&track_allocs) &&
       p_atomic_inc_return(&alloc_calls) == p_atomic_read(&fail_alloc_at))
      return NULL;
   return vk_default_allocator()->pfnAllocation(user_data, size, alignment, scope);
}

static void *VKAPI_CALL
counting_realloc(void *user_data, void *orig, size_t size, size_t alignment,
                 VkSystemAllocationScope scope)
{
   return vk_default_allocator()->pfnReallocation(user_data, orig, size,
                                                  alignment, scope);
}

static void VKAPI_CALL
counting_free(void *user_data, void *mem)
{
   if (mem && p_atomic_read(&track_allocs))
      p_atomic_inc(&free_calls);
   vk_default_allocator()->pfnFree(user_data, mem);
}

static VkResult
mock_init(struct vk_device *device, struct vk_sync *sync, uint64_t initial_value)
{
   struct mock_sync *ms = (struct mock_sync *)sync;
   if (sync->flags & VK_SYNC_IS_TIMELINE)
      p_atomic_set(&ms->pending_point, initial_value);
   else
      p_atomic_set(&ms->pending_point, initial_value ? 1 : 0);
   return VK_SUCCESS;
}

static void
mock_finish(struct vk_device *device, struct vk_sync *sync)
{
#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (sync == p_atomic_read(&observed_idle_sync))
      p_atomic_inc(&idle_sync_finished);
#endif
}

static VkResult
mock_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   struct mock_sync *ms = (struct mock_sync *)sync;
   if (sync->flags & VK_SYNC_IS_TIMELINE) {
      uint64_t cur = p_atomic_read(&ms->pending_point);
      while (value > cur) {
         uint64_t prev = p_atomic_cmpxchg(&ms->pending_point, cur, value);
         if (prev == cur)
            break;
         cur = prev;
      }
   } else {
      p_atomic_set(&ms->pending_point, 1);
   }
   return VK_SUCCESS;
}

static VkResult
mock_get_value(struct vk_device *device, struct vk_sync *sync, uint64_t *value)
{
   struct mock_sync *ms = (struct mock_sync *)sync;
   *value = p_atomic_read(&ms->pending_point);
   return VK_SUCCESS;
}

static VkResult
mock_reset(struct vk_device *device, struct vk_sync *sync)
{
   struct mock_sync *ms = (struct mock_sync *)sync;
   p_atomic_inc(&reset_calls);
   p_atomic_set(&ms->pending_point, 0);
   return VK_SUCCESS;
}

static VkResult
mock_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *src)
{
#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (p_atomic_read(&fail_move_at) &&
       p_atomic_inc_return(&move_calls) == p_atomic_read(&fail_move_at))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
#endif
   struct mock_sync *mdst = (struct mock_sync *)dst;
   struct mock_sync *msrc = (struct mock_sync *)src;
   uint64_t val = p_atomic_read(&msrc->pending_point);
   p_atomic_set(&mdst->pending_point, val);
   p_atomic_set(&msrc->pending_point, 0);
   return VK_SUCCESS;
}

static bool
mock_wait_satisfied(const struct vk_sync_wait *w)
{
   struct mock_sync *ms = (struct mock_sync *)w->sync;
   uint64_t cur = p_atomic_read(&ms->pending_point);
   if (w->sync->flags & VK_SYNC_IS_TIMELINE)
      return w->wait_value == 0 || cur >= w->wait_value;
   return cur != 0;
}

static VkResult
mock_wait_many(struct vk_device *device, uint32_t wait_count,
               const struct vk_sync_wait *waits,
               enum vk_sync_wait_flags wait_flags,
               uint64_t abs_timeout_ns)
{
#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (backend_loss_count && !(wait_flags & VK_SYNC_WAIT_PENDING)) {
      require(!vk_device_is_lost_no_report(device) && wait_count == backend_loss_count &&
              (abs_timeout_ns == 0) == backend_loss_poll, "unexpected backend loss probe");
      return VK_ERROR_DEVICE_LOST;
   }
   if (p_atomic_read(&expire_one_slice) && abs_timeout_ns != 0) {
      require(abs_timeout_ns <= os_time_get_absolute_timeout(100000000),
              "backend wait exceeded the loss poll interval");
      require(!p_atomic_xchg(&driver_fault, 1),
              "wait retried without checking driver status");
      return VK_TIMEOUT;
   }
   const bool observe = !(wait_flags & VK_SYNC_WAIT_PENDING) &&
                        p_atomic_read(&observe_complete_wait);
   if (!(wait_flags & VK_SYNC_WAIT_PENDING) &&
       p_atomic_read(&pause_complete_wait)) {
      if (p_atomic_read(&fail_complete_wait))
         p_atomic_set(&observed_idle_sync, waits[0].sync);
      p_atomic_set(&complete_wait_entered, 1);
      while (p_atomic_read(&pause_complete_wait))
         thrd_yield();
      if (p_atomic_xchg(&fail_complete_wait, 0))
         return VK_ERROR_UNKNOWN;
   }
   if (observe)
      p_atomic_inc(&complete_wait_entered);
#endif

   if (wait_flags & VK_SYNC_WAIT_PENDING) {
      p_atomic_inc(&pending_wait_calls);
      p_atomic_add(&pending_wait_items, (int)wait_count);
   }

   for (;;) {
      bool all_ready = true;
      for (uint32_t i = 0; i < wait_count; i++) {
         if (!mock_wait_satisfied(&waits[i])) {
            all_ready = false;
            break;
         }
      }
#ifdef VK_QUEUE_TEST_WRAP_THREAD
      if (observe && p_atomic_read(&ignore_complete_signals))
         all_ready = false;
#endif
      if (all_ready)
         return VK_SUCCESS;

      if (abs_timeout_ns == 0 || os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;

      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
}

#ifdef VK_QUEUE_TEST_WRAP_THREAD
static int fd_export_calls;
static int fd_import_calls;
static int fd_export_source;

static VkResult
mock_export_fd(struct vk_device *device, struct vk_sync *sync, int *fd)
{
   fd_export_calls++;
   *fd = dup(fd_export_source);
   return *fd < 0 ? VK_ERROR_TOO_MANY_OBJECTS : VK_SUCCESS;
}

static VkResult
mock_import_fd(struct vk_device *device, struct vk_sync *sync, int fd)
{
   fd_import_calls++;
   p_atomic_set(&((struct mock_sync *)sync)->pending_point, 37);
   return VK_SUCCESS;
}
#endif

static const struct vk_sync_type mock_sync_type = {
   .size = sizeof(struct mock_sync),
   .features = VK_SYNC_FEATURE_BINARY |
               VK_SYNC_FEATURE_TIMELINE |
               VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = mock_init,
   .finish = mock_finish,
   .signal = mock_signal,
   .get_value = mock_get_value,
   .reset = mock_reset,
   .move = mock_move,
   .wait_many = mock_wait_many,
#ifdef VK_QUEUE_TEST_WRAP_THREAD
   .import_opaque_fd = mock_import_fd,
   .export_opaque_fd = mock_export_fd,
#endif
};

static void
gate_hold(void)
{
   p_atomic_set(&in_gate, 1);
   while (!p_atomic_read(&gate_open)) {
      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
   p_atomic_set(&in_gate, 0);
}

static void
gate_close(enum gate_mode mode)
{
   p_atomic_set(&gate_open, 0);
   p_atomic_set(&gate_mode, mode);
}

static void
gate_release(void)
{
   p_atomic_set(&gate_open, 1);
}

static void
wait_in_gate(void)
{
   const int64_t deadline = os_time_get_nano() + 2 * ONE_SECOND_IN_NS;
   while (!p_atomic_read(&in_gate)) {
      require(os_time_get_nano() < deadline, "submit never reached the gate");
      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
}

static int
release_gate_later(void *data)
{
   const struct timespec delay = { .tv_nsec = 100000000 };
   thrd_sleep(&delay, NULL);
   gate_release();
   return 0;
}

static VkResult
mock_driver_submit(struct vk_queue *queue, struct vk_queue_submit *submit)
{
   if (fail_next_submit_oom) {
      fail_next_submit_oom = false;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (queue == paused_oom_queue) {
      gate_hold();
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (queue == p_atomic_read(&lose_in_callback)) {
      /* Loss recording is also used while a queue lock is held. */
      mtx_lock(&queue->submit.mutex);
      VkResult result = vk_device_set_lost(queue->base.device, "loss in submit callback");
      mtx_unlock(&queue->submit.mutex);
      return result;
   }
#endif

   struct vk_queue *target = p_atomic_read(&gate_queue);
   const int mode = target && queue != target ?
                    GATE_NONE : p_atomic_read(&gate_mode);
   if (mode == GATE_BEFORE_SIGNAL && submit->signal_count)
      gate_hold();

   for (uint32_t i = 0; i < submit->signal_count; i++)
      mock_signal(queue->base.device, submit->signals[i].sync,
                  submit->signals[i].signal_value);

   if (mode == GATE_AFTER_SIGNAL && submit->signal_count)
      gate_hold();

#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (queue == p_atomic_read(&walk_queue)) {
      unsigned count = 0;
      vk_foreach_queue(sibling, queue->base.device)
         count++;
      p_atomic_set(&walked_queues, count);
   }
   const uintptr_t temporary = p_atomic_read(&expected_temporary);
   for (uint32_t i = 0; i < submit->wait_count; i++) {
      struct vk_sync *sync = submit->waits[i].sync;
      if ((uintptr_t)sync == temporary)
         p_atomic_set(&temporary_seen, 1);
      if (p_atomic_read(&observe_binary_payloads) &&
          !(vk_sync_get_flags(sync) & VK_SYNC_IS_TIMELINE)) {
         uint64_t payload = p_atomic_read(&((struct mock_sync *)sync)->pending_point);
         if (payload < 64)
            p_atomic_set(&observed_binary_payloads,
                         p_atomic_read(&observed_binary_payloads) | BITFIELD64_BIT(payload));
      }
   }
#endif

   p_atomic_set(&last_driver_submit_wait_count, (int)submit->wait_count);
   p_atomic_inc(&driver_submit_calls);
   return VK_SUCCESS;
}

static VkResult
mock_copy_sync_payloads(struct vk_device *device, uint32_t wait_count,
                        const struct vk_sync_wait *waits, uint32_t signal_count,
                        const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; i++)
      mock_signal(device, signals[i].sync, signals[i].signal_value);
   return VK_SUCCESS;
}

static struct vk_semaphore *
create_sem(struct vk_device *device, VkSemaphoreType type,
           enum vk_sync_flags extra_flags, uint64_t initial_value)
{
   size_t size = offsetof(struct vk_semaphore, permanent) + mock_sync_type.size;
   struct vk_semaphore *sem = calloc(1, size);
   require(sem != NULL, "semaphore alloc failed");
   vk_object_base_init(device, &sem->base, VK_OBJECT_TYPE_SEMAPHORE);
   sem->type = type;

   enum vk_sync_flags flags = extra_flags;
   if (type == VK_SEMAPHORE_TYPE_TIMELINE)
      flags |= VK_SYNC_IS_TIMELINE;

   require(vk_sync_init(device, &sem->permanent, &mock_sync_type, flags,
                        initial_value) == VK_SUCCESS,
           "vk_sync_init failed");
   return sem;
}

static void
destroy_sem(struct vk_device *device, struct vk_semaphore *sem)
{
   if (sem->temporary)
      vk_sync_destroy(device, sem->temporary);
   vk_sync_finish(device, &sem->permanent);
   vk_object_base_finish(&sem->base);
   free(sem);
}

static void
wait_for_submits(int target, const char *msg)
{
   const int64_t deadline = os_time_get_nano() + 2 * ONE_SECOND_IN_NS;
   while (p_atomic_read(&driver_submit_calls) < target) {
      require(os_time_get_nano() < deadline, msg);
      const struct timespec delay = { .tv_nsec = 1000000 };
      thrd_sleep(&delay, NULL);
   }
}

static VkResult
submit_binary(struct vk_queue *q, struct vk_semaphore *wait_sem,
              struct vk_semaphore *signal_sem)
{
   const VkSemaphoreSubmitInfo w = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = wait_sem ? vk_semaphore_to_handle(wait_sem) : VK_NULL_HANDLE,
   };
   const VkSemaphoreSubmitInfo s = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = signal_sem ? vk_semaphore_to_handle(signal_sem) : VK_NULL_HANDLE,
   };
   const VkSubmitInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait_sem ? 1 : 0,
      .pWaitSemaphoreInfos = &w,
      .signalSemaphoreInfoCount = signal_sem ? 1 : 0,
      .pSignalSemaphoreInfos = &s,
   };
   return vk_common_QueueSubmit2(vk_queue_to_handle(q), 1, &info,
                                 VK_NULL_HANDLE);
}

struct immediate_signal {
   struct vk_queue *queue;
   struct vk_semaphore *sem;
   VkResult result;
};

static int
immediate_signal_thread(void *data)
{
   struct immediate_signal *args = data;
   args->result = submit_binary(args->queue, NULL, args->sem);
   return 0;
}

static void
queue_wait_idle(struct vk_queue *q)
{
   require(vk_common_QueueWaitIdle(vk_queue_to_handle(q)) == VK_SUCCESS,
           "vkQueueWaitIdle failed");
}

/* A sync must never be known pending while its payload is empty. */
static void
require_pending_has_payload(struct vk_semaphore *sem, const char *msg)
{
   struct mock_sync *ms = (struct mock_sync *)&sem->permanent;
   require(!vk_sync_wait_is_known_pending(&sem->permanent, 0) ||
           p_atomic_read(&ms->pending_point) != 0, msg);
}

#ifdef VK_QUEUE_TEST_WRAP_THREAD
static struct vk_queue *wrapped_queue;
static int create_failure;
static int pause_handoff;
static int handoff_entered;
static int handoff_release;
static int racing_queue_locked;
static thread_local bool track_submitter;
static cnd_t *teardown_condition;
static int teardown_waiting;
static struct vk_semaphore *inspect_temporary;
static int worker_starts;
static int release_gate_on_start;

int __real_thrd_create(thrd_t *, thrd_start_t, void *);
int __real_cnd_signal(cnd_t *);
int __real_cnd_wait(cnd_t *, mtx_t *);
int __real_mtx_lock(mtx_t *);

int __wrap_thrd_create(thrd_t *, thrd_start_t, void *);
int __wrap_cnd_signal(cnd_t *);
int __wrap_cnd_wait(cnd_t *, mtx_t *);
int __wrap_mtx_lock(mtx_t *);

int
__wrap_thrd_create(thrd_t *thread, thrd_start_t start, void *data)
{
   if (wrapped_queue && data == wrapped_queue) {
      p_atomic_inc(&worker_starts);
      if (create_failure == thrd_success && p_atomic_xchg(&release_gate_on_start, 0))
         gate_release();
   }
   if (wrapped_queue && data == wrapped_queue && create_failure != thrd_success) {
      if (inspect_temporary) {
         require((uintptr_t)inspect_temporary->temporary ==
                 p_atomic_read(&expected_temporary),
                 "worker creation was attempted after detaching a temporary payload");
      }
      return create_failure;
   }
   return __real_thrd_create(thread, start, data);
}

int
__wrap_cnd_signal(cnd_t *condition)
{
   if (p_atomic_read(&pause_handoff) && condition == &wrapped_queue->submit.push) {
      p_atomic_set(&handoff_entered, 1);
      while (!p_atomic_read(&handoff_release))
         thrd_yield();
      p_atomic_set(&pause_handoff, 0);
   }
   return __real_cnd_signal(condition);
}

int
__wrap_cnd_wait(cnd_t *condition, mtx_t *mutex)
{
   if (condition == p_atomic_read(&teardown_condition))
      p_atomic_set(&teardown_waiting, 1);
   return __real_cnd_wait(condition, mutex);
}

int
__wrap_mtx_lock(mtx_t *mutex)
{
   if (track_submitter && mutex == &wrapped_queue->submit.mutex)
      p_atomic_set(&racing_queue_locked, 1);
   return __real_mtx_lock(mutex);
}

static void
wait_for_flag(const int *flag, const int *early_exit, const char *message)
{
   const int64_t deadline = os_time_get_nano() + 2 * ONE_SECOND_IN_NS;
   const struct timespec delay = { .tv_nsec = 1000000 };
   while (!p_atomic_read(flag)) {
      require((!early_exit || !p_atomic_read(early_exit)) &&
              os_time_get_nano() < deadline, message);
      thrd_sleep(&delay, NULL);
   }
}

static VkResult
submit_timeline(struct vk_queue *queue, struct vk_semaphore *wait,
                uint64_t wait_value, struct vk_semaphore *signal,
                uint64_t signal_value)
{
   const VkSemaphoreSubmitInfo waits = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(wait),
      .value = wait_value,
   };
   const VkSemaphoreSubmitInfo signals = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(signal),
      .value = signal_value,
   };
   const VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = wait != NULL,
      .pWaitSemaphoreInfos = &waits,
      .signalSemaphoreInfoCount = signal != NULL,
      .pSignalSemaphoreInfos = &signals,
   };
   return vk_common_QueueSubmit2(vk_queue_to_handle(queue), 1, &submit,
                                VK_NULL_HANDLE);
}

static VkResult
export_fd(struct vk_device *device, struct vk_semaphore *sem, int *fd)
{
   const VkSemaphoreGetFdInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
      .semaphore = vk_semaphore_to_handle(sem),
      .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   return vk_common_GetSemaphoreFdKHR(vk_device_to_handle(device), &info, fd);
}

struct export_args {
   struct vk_device *device;
   struct vk_semaphore *sem;
   VkResult result;
   int fd;
};

static int
export_thread(void *data)
{
   struct export_args *args = data;
   args->result = export_fd(args->device, args->sem, &args->fd);
   return 0;
}

struct submit_idle_args {
   struct vk_queue *queue;
   struct vk_semaphore *first;
   struct vk_semaphore *second;
   int submitted;
   int idle;
};

static int
submit_then_wait_idle(void *data)
{
   struct submit_idle_args *args = data;
   track_submitter = true;
   if (args->second) {
      require(submit_binary(args->queue, NULL, args->second) == VK_SUCCESS,
              "submit racing the handoff failed");
      p_atomic_set(&args->submitted, 1);
   }
   queue_wait_idle(args->queue);
   require(p_atomic_read(&((struct mock_sync *)&args->first->permanent)->pending_point),
           "QueueWaitIdle overtook the handed-off FIFO");
   p_atomic_set(&args->idle, 1);
   return 0;
}

static void
test_opaque_handoff(struct vk_device *device, struct vk_queue *queue,
                    bool submit_during_handoff)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *first = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *second = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *external = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE,
                                             VK_SYNC_IS_SHAREABLE, 0);
   int pipe_fds[2];
   require(pipe(pipe_fds) == 0, "pipe failed");
   fd_export_source = pipe_fds[0];

   require(submit_timeline(queue, block, 1, first, 0) == VK_SUCCESS,
           "could not defer the first submit");
   struct export_args exporting = { .device = device, .sem = external, .fd = -1 };
   wrapped_queue = queue;
   p_atomic_set(&pause_handoff, 1);
   thrd_t exporter;
   require(thrd_create(&exporter, export_thread, &exporting) == thrd_success,
           "could not start export thread");
   wait_for_flag(&handoff_entered, NULL, "export did not reach worker handoff");
   require(!vk_queue_has_immediate_submit(queue),
           "handoff permitted direct submit or idle wait with older work queued");

   struct submit_idle_args racing = {
      .queue = queue,
      .first = first,
      .second = submit_during_handoff ? second : NULL,
   };
   thrd_t submitter;
   require(thrd_create(&submitter, submit_then_wait_idle, &racing) == thrd_success,
           "could not start submit thread");
   wait_for_flag(&racing_queue_locked,
                 submit_during_handoff ? &racing.submitted : &racing.idle,
                 "queue operation bypassed the handoff lock");
   p_atomic_set(&handoff_release, 1);
   thrd_join(exporter, NULL);
   require(exporting.result == VK_SUCCESS && exporting.fd >= 0, "opaque export failed");
   close(exporting.fd);

   if (submit_during_handoff) {
      wait_for_flag(&racing.submitted, NULL, "later submit was not queued");
      require(!p_atomic_read(&((struct mock_sync *)&second->permanent)->pending_point),
              "later submit overtook the deferred FIFO");
   }
   require(!p_atomic_read(&racing.idle), "queue went idle before its pending wait");
   require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS,
           "failed to signal the older submit");
   thrd_join(submitter, NULL);
   if (submit_during_handoff)
      require(p_atomic_read(&((struct mock_sync *)&second->permanent)->pending_point),
              "later submit did not complete before QueueWaitIdle");

   wrapped_queue = NULL;
   close(pipe_fds[0]);
   close(pipe_fds[1]);
   destroy_sem(device, external);
   destroy_sem(device, second);
   destroy_sem(device, first);
   destroy_sem(device, block);
}

struct finish_args {
   struct vk_queue *queue;
   int done;
};

static int
finish_thread(void *data)
{
   struct finish_args *args = data;
   vk_queue_finish(args->queue);
   p_atomic_set(&args->done, 1);
   return 0;
}

static void
test_sibling_teardown(struct vk_device *device, struct vk_queue *worker,
                      struct vk_queue *flushed, const VkDeviceQueueCreateInfo *qinfo,
                      bool walk_in_callback)
{
   struct vk_queue victim;
   require(vk_queue_init(&victim, device, qinfo, 2) == VK_SUCCESS, "victim init");
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *published = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(vk_queue_enable_submit_thread(worker) == VK_SUCCESS, "worker start failed");
   require(submit_timeline(flushed, block, 1, published, 0) == VK_SUCCESS,
           "could not defer sibling submit");

   p_atomic_set(&gate_queue, walk_in_callback ? worker : flushed);
   if (walk_in_callback)
      p_atomic_set(&walk_queue, worker);
   gate_close(GATE_AFTER_SIGNAL);
   require(submit_timeline(worker, NULL, 0, block, 1) == VK_SUCCESS,
           "could not submit signal to worker");
   wait_in_gate();
   if (!walk_in_callback) {
      require(p_atomic_read(&((struct mock_sync *)&published->permanent)->pending_point),
              "sibling worker did not publish the completion");
   }
   struct vk_queue unlisted;
   require(vk_queue_init_unlisted(&unlisted, device, qinfo, 2) == VK_SUCCESS,
           "unlisted queue init blocked on the active walk");
   vk_queue_finish(&unlisted);

   p_atomic_set(&teardown_condition, &device->queues_idle);
   struct finish_args finish = { .queue = &victim };
   thrd_t destroyer;
   require(thrd_create(&destroyer, finish_thread, &finish) == thrd_success,
           "could not start teardown");
   wait_for_flag(&teardown_waiting, &finish.done,
                 "teardown unlinked a queue during a sibling worker traversal");
   require(victim.link.prev == &flushed->link,
           "victim unlinked before the sibling released the queue list");
   gate_release();
   thrd_join(destroyer, NULL);
   if (walk_in_callback) {
      require(p_atomic_read(&walked_queues) == 3,
              "worker callback lost a sibling during its walk");
      p_atomic_set(&walk_queue, NULL);
   }
   queue_wait_idle(worker);

   p_atomic_set(&teardown_condition, NULL);
   p_atomic_set(&gate_queue, NULL);
   gate_close(GATE_NONE);
   destroy_sem(device, published);
   destroy_sem(device, block);
}

static void
test_escalation_failures(struct vk_device *device, struct vk_queue *queue)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *first = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *external = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE,
                                             VK_SYNC_IS_SHAREABLE, 5);
   struct vk_semaphore *rejected = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   const enum vk_sync_flags initial_flags = vk_sync_get_flags(&external->permanent);
   p_atomic_set_u64(&external->permanent.pending_value, 5);
   int pipe_fds[2];
   require(pipe(pipe_fds) == 0, "pipe failed");
   fd_export_source = pipe_fds[0];
   const VkImportSemaphoreFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
      .semaphore = vk_semaphore_to_handle(external),
      .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
      .fd = pipe_fds[1],
   };

   require(submit_timeline(queue, block, 1, first, 0) == VK_SUCCESS,
           "could not defer the original submit");
   wrapped_queue = queue;
   const int failures[] = { thrd_nomem, thrd_error };
   for (unsigned i = 0; i < ARRAY_SIZE(failures); i++) {
      create_failure = failures[i];
      p_atomic_set(&alloc_calls, 0);
      p_atomic_set(&free_calls, 0);
      p_atomic_set(&track_allocs, true);
      VkResult result = submit_timeline(queue, external, 6, rejected, 0);
      p_atomic_set(&track_allocs, false);
      require(result != VK_SUCCESS, "submit ignored thread creation failure");
      require(alloc_calls == 1 && free_calls == 1, "failed submit was not freed");
      require(queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
              !queue->submit.thread_run && queue->submit.deferred_count == 1 &&
              device->deferred_submit_count == 1,
              "failed escalation changed the original deferred FIFO");

      int fd = -1;
      require(export_fd(device, external, &fd) != VK_SUCCESS,
              "export ignored thread creation failure");
      require(fd == -1 && fd_export_calls == 0, "failed export created an FD");
      require(vk_common_ImportSemaphoreFdKHR(vk_device_to_handle(device),
                                             &import) != VK_SUCCESS,
              "import ignored thread creation failure");
      require(fd_import_calls == 0 && fcntl(import.fd, F_GETFD) >= 0,
              "failed import called provider or consumed caller's FD");
      require(vk_sync_get_flags(&external->permanent) == initial_flags &&
              p_atomic_read_u64(&external->permanent.pending_value) == 5 &&
              p_atomic_read(&((struct mock_sync *)&external->permanent)->pending_point) == 5,
              "failed opaque operation changed the original payload");
   }

   create_failure = thrd_success;
   wrapped_queue = NULL;
   require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS &&
           vk_device_flush_deferred(device) == VK_SUCCESS,
           "older submit failed after rollback");
   require(p_atomic_read(&((struct mock_sync *)&first->permanent)->pending_point) &&
           !p_atomic_read(&((struct mock_sync *)&rejected->permanent)->pending_point) &&
           device->deferred_submit_count == 0,
           "rollback did not preserve only the original submit");

   close(pipe_fds[0]);
   close(pipe_fds[1]);
   destroy_sem(device, rejected);
   destroy_sem(device, external);
   destroy_sem(device, first);
   destroy_sem(device, block);
}
static VkResult
submit_temp_batches(struct vk_queue *queue, struct vk_semaphore *block,
                    struct vk_semaphore *published, struct vk_semaphore *external,
                    struct vk_semaphore *temporary, bool sparse, bool multi)
{
   const VkSemaphoreSubmitInfo first_wait = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(block),
      .value = 1,
   };
   const VkSemaphoreSubmitInfo first_signal = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(published),
   };
   const VkSemaphoreSubmitInfo waits[] = {
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(external),
         .value = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(temporary),
      },
   };

   const VkQueue handle = vk_queue_to_handle(queue);
   if (!sparse) {
      const VkSubmitInfo2 batches[] = {
         {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .waitSemaphoreInfoCount = 1,
            .pWaitSemaphoreInfos = &first_wait,
            .signalSemaphoreInfoCount = 1,
            .pSignalSemaphoreInfos = &first_signal,
         },
         {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .waitSemaphoreInfoCount = ARRAY_SIZE(waits),
            .pWaitSemaphoreInfos = waits,
         },
      };
      return vk_common_QueueSubmit2(handle, multi ? 2 : 1,
                                   batches + !multi, VK_NULL_HANDLE);
   }

   const VkSemaphore wait_handles[] = { waits[0].semaphore, waits[1].semaphore };
   const uint64_t values[] = { 1, 0 };
   const VkTimelineSemaphoreSubmitInfo timeline[] = {
      {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1,
         .pWaitSemaphoreValues = values,
      },
      {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = ARRAY_SIZE(values),
         .pWaitSemaphoreValues = values,
      },
   };
   const VkBindSparseInfo batches[] = {
      {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
         .pNext = &timeline[0],
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &first_wait.semaphore,
         .signalSemaphoreCount = 1,
         .pSignalSemaphores = &first_signal.semaphore,
      },
      {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
         .pNext = &timeline[1],
         .waitSemaphoreCount = ARRAY_SIZE(wait_handles),
         .pWaitSemaphores = wait_handles,
      },
   };
   return vk_common_QueueBindSparse(handle, multi ? 2 : 1,
                                    batches + !multi, VK_NULL_HANDLE);
}

static void
test_rejected_batches(struct vk_device *device, struct vk_queue *queue,
                      bool sparse, bool multi)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *published = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *external = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE,
                                              VK_SYNC_IS_SHAREABLE, 0);
   struct vk_semaphore *temporary = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(vk_sync_create(device, &mock_sync_type, VK_SYNC_IS_SHARED, 1,
                          &temporary->temporary) == VK_SUCCESS,
           "could not create temporary imported payload");
   p_atomic_set(&expected_temporary, (uintptr_t)temporary->temporary);

   wrapped_queue = queue;
   create_failure = thrd_nomem;
   VkResult result = submit_temp_batches(queue, block, published, external,
                                        temporary, sparse, multi);
   require(!p_atomic_read(&((struct mock_sync *)&published->permanent)->pending_point),
           "rejected call published the first batch's signal");
   require(result == VK_ERROR_OUT_OF_HOST_MEMORY,
           "worker creation failure must reject the call with OOM");
   require((uintptr_t)temporary->temporary == p_atomic_read(&expected_temporary),
           "rejected call destroyed the temporary wait payload");
   require(vk_queue_is_empty(queue) && queue->submit.deferred_count == 0 &&
           device->deferred_submit_count == 0 && driver_submit_calls == 0 &&
           vk_queue_has_immediate_submit(queue),
           "rejected call admitted a batch");

   if (multi) {
      /* Check the payload is still attached at the worker creation point. */
      inspect_temporary = temporary;
      require(submit_temp_batches(queue, block, published, external, temporary,
                                  sparse, multi) == VK_ERROR_OUT_OF_HOST_MEMORY,
              "preflight stopped reporting worker creation failure");
      inspect_temporary = NULL;
   }

   create_failure = thrd_success;
   wrapped_queue = NULL;
   require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS &&
           vk_sync_signal(device, &external->permanent, 1) == VK_SUCCESS,
           "could not signal retry dependencies");
   require(submit_temp_batches(queue, block, published, external, temporary,
                               sparse, multi) == VK_SUCCESS,
           "retry failed after worker creation failure");
   queue_wait_idle(queue);
   require(p_atomic_read(&temporary_seen) && temporary->temporary == NULL,
           "retry did not wait on the original temporary payload");
   if (multi)
      require(p_atomic_read(&((struct mock_sync *)&published->permanent)->pending_point),
              "successful retry did not submit its first batch");

   destroy_sem(device, temporary);
   destroy_sem(device, external);
   destroy_sem(device, published);
   destroy_sem(device, block);
}

static void
test_batch_allocation_failure(struct vk_device *device, struct vk_queue *queue)
{
   struct vk_semaphore *published = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *temporary = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(vk_sync_create(device, &mock_sync_type, 0, 1,
                          &temporary->temporary) == VK_SUCCESS,
           "could not create a temporary payload");
   const uintptr_t payload = (uintptr_t)temporary->temporary;
   const VkSemaphoreSubmitInfo wait = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(temporary),
   };
   const VkSemaphoreSubmitInfo signals[] = {
      { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = vk_semaphore_to_handle(published), .value = 1 },
      { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = vk_semaphore_to_handle(published), .value = 2 },
   };
   const VkSubmitInfo2 batches[] = {
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait,
        .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signals[0] },
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait,
        .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signals[1] },
   };
   /* Use a second wait on the first batch's signal to keep the batches
    * unmergeable without requiring a worker. */
   VkSemaphoreSubmitInfo after_first = signals[0];
   VkSubmitInfo2 submits[3] = { batches[0], batches[1], batches[1] };
   submits[1].pWaitSemaphoreInfos = &after_first;
   submits[2].pWaitSemaphoreInfos = &after_first;

   p_atomic_set(&alloc_calls, 0);
   p_atomic_set(&free_calls, 0);
   p_atomic_set(&fail_alloc_at, 3);
   p_atomic_set(&track_allocs, 1);
   VkResult result = vk_common_QueueSubmit2(vk_queue_to_handle(queue),
                                            ARRAY_SIZE(submits), submits,
                                            VK_NULL_HANDLE);
   p_atomic_set(&track_allocs, 0);
   require(result == VK_ERROR_OUT_OF_HOST_MEMORY && free_calls == 2,
           "allocation failure did not unwind staged batches");
   require(vk_queue_is_empty(queue) && device->deferred_submit_count == 0 &&
           driver_submit_calls == 0 &&
           (uintptr_t)temporary->temporary == payload,
           "allocation failure admitted a batch or consumed a payload");

   vk_sync_destroy(device, temporary->temporary);
   temporary->temporary = NULL;
   destroy_sem(device, temporary);
   destroy_sem(device, published);
}

struct idle_args {
   struct vk_queue *queue;
   VkResult result;
   int done;
};

static int
idle_thread(void *data)
{
   struct idle_args *args = data;
   args->result = vk_common_QueueWaitIdle(vk_queue_to_handle(args->queue));
   p_atomic_set(&args->done, 1);
   return 0;
}

static void
test_idle_wait_error(struct vk_device *device, struct vk_queue *queue,
                     bool threaded, bool claimed)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   require(submit_timeline(queue, block, 1, NULL, 0) == VK_SUCCESS,
           "could not park the work before the idle marker");

   p_atomic_set(&pause_complete_wait, 1);
   p_atomic_set(&fail_complete_wait, 1);
   struct idle_args args = { .queue = queue };
   thrd_t waiter;
   require(thrd_create(&waiter, idle_thread, &args) == thrd_success,
           "could not start queue idle waiter");
   wait_for_flag(&complete_wait_entered, &args.done, "idle marker was not parked");

   if (threaded)
      require(vk_queue_enable_submit_thread(queue) == VK_SUCCESS,
              "could not hand off the parked marker to a worker");

   if (claimed) {
      p_atomic_set(&gate_queue, queue);
      gate_close(GATE_BEFORE_SIGNAL);
      require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS,
              "could not release the worker");
      wait_for_flag(&in_gate, NULL, "worker did not claim the idle marker");
   }

   p_atomic_set(&pause_complete_wait, 0);
   wait_for_flag(&args.done, NULL, "idle waiter did not return its backend error");
   thrd_join(waiter, NULL);
   require(args.result == VK_ERROR_UNKNOWN && !vk_device_is_lost(device),
           "idle wait did not return the healthy device's backend error");

   if (claimed) {
      require(!p_atomic_read(&idle_sync_finished),
              "the idle waiter destroyed a sync still held by the worker");
      gate_release();
      wait_for_flag(&idle_sync_finished, NULL, "claimed idle sync was not released");
   } else {
      require(p_atomic_read(&idle_sync_finished) == 1,
              "the rejected idle marker still holds its sync");
      require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS,
              "could not release the parked submit");
   }

   p_atomic_set(&observed_idle_sync, NULL);
   require(vk_device_flush_deferred(device) == VK_SUCCESS,
           "flush after the idle error failed");
   queue_wait_idle(queue);
   require(p_atomic_read(&driver_submit_calls) == (claimed ? 3 : 2),
           "flush submitted an unclaimed marker after its waiter returned");
   require(p_atomic_read(&idle_sync_finished) == 1 &&
           !p_atomic_read(&device->deferred_submit_count),
           "idle marker cleanup did not release its reference or pending count");
   destroy_sem(device, block);
}

struct test_sem {
   struct vk_semaphore *sem;
   uint64_t value;
};

#define TEST_BATCH_SEMS 5

struct test_batch {
   uint32_t wait_count;
   uint32_t signal_count;
   struct test_sem waits[TEST_BATCH_SEMS];
   struct test_sem signals[TEST_BATCH_SEMS];
};

static VkResult
submit_test_batches(struct vk_queue *queue, bool sparse, uint32_t count,
                    const struct test_batch *batches)
{
   VkSemaphore wait_handles[3][TEST_BATCH_SEMS], signal_handles[3][TEST_BATCH_SEMS];
   uint64_t wait_values[3][TEST_BATCH_SEMS], signal_values[3][TEST_BATCH_SEMS];
   VkSemaphoreSubmitInfo waits[3][TEST_BATCH_SEMS], signals[3][TEST_BATCH_SEMS];
   VkTimelineSemaphoreSubmitInfo timelines[3];
   VkSubmitInfo2 submits[3];
   VkBindSparseInfo binds[3];
   require(count <= ARRAY_SIZE(submits), "too many test batches");

   for (uint32_t i = 0; i < count; i++) {
      const struct test_batch *batch = &batches[i];
      for (uint32_t j = 0; j < batch->wait_count; j++) {
         wait_handles[i][j] = vk_semaphore_to_handle(batch->waits[j].sem);
         wait_values[i][j] = batch->waits[j].value;
         waits[i][j] = (VkSemaphoreSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = wait_handles[i][j],
            .value = wait_values[i][j],
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         };
      }
      for (uint32_t j = 0; j < batch->signal_count; j++) {
         signal_handles[i][j] = vk_semaphore_to_handle(batch->signals[j].sem);
         signal_values[i][j] = batch->signals[j].value;
         signals[i][j] = (VkSemaphoreSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = signal_handles[i][j],
            .value = signal_values[i][j],
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         };
      }
      submits[i] = (VkSubmitInfo2) {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .waitSemaphoreInfoCount = batch->wait_count,
         .pWaitSemaphoreInfos = waits[i],
         .signalSemaphoreInfoCount = batch->signal_count,
         .pSignalSemaphoreInfos = signals[i],
      };
      timelines[i] = (VkTimelineSemaphoreSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = batch->wait_count,
         .pWaitSemaphoreValues = wait_values[i],
         .signalSemaphoreValueCount = batch->signal_count,
         .pSignalSemaphoreValues = signal_values[i],
      };
      binds[i] = (VkBindSparseInfo) {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
         .pNext = &timelines[i],
         .waitSemaphoreCount = batch->wait_count,
         .pWaitSemaphores = wait_handles[i],
         .signalSemaphoreCount = batch->signal_count,
         .pSignalSemaphores = signal_handles[i],
      };
   }

   const VkQueue handle = vk_queue_to_handle(queue);
   return sparse ? vk_common_QueueBindSparse(handle, count, binds, VK_NULL_HANDLE) :
                   vk_common_QueueSubmit2(handle, count, submits, VK_NULL_HANDLE);
}

static uint64_t
mock_payload(struct vk_sync *sync)
{
   return p_atomic_read(&((struct mock_sync *)sync)->pending_point);
}

static void
require_immediate_and_idle(struct vk_device *device, struct vk_queue *queue,
                           const char *msg)
{
   require(queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
           vk_queue_has_immediate_submit(queue) && vk_queue_is_empty(queue) &&
           !p_atomic_read(&queue->submit.deferred_count) &&
           !p_atomic_read(&device->deferred_submit_count), msg);
}

/* Waits that are ready, or that an earlier batch of the same call signals,
 * never need a submit worker: a multi-batch call (as Zink flushes one) must
 * stay on the immediate path call after call. Every worker start fails here,
 * so a needless one would fail the call.
 */
static void
test_multibatch_ready(struct vk_device *device, struct vk_queue *queue, bool sparse)
{
   /* WSI acquire (dummy payload) and sync file import (shared temporary). */
   struct vk_semaphore *acquire = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *imported = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   /* Signaled before the call; neither carries local pending state. */
   struct vk_semaphore *shared_ready =
      create_sem(device, VK_SEMAPHORE_TYPE_BINARY, VK_SYNC_IS_SHARED, 0);
   struct vk_semaphore *external_ready =
      create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, VK_SYNC_IS_SHAREABLE, 5);
   /* Signaled by the first batch and waited on by the last one. */
   struct vk_semaphore *private_bin = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *shared_bin =
      create_sem(device, VK_SEMAPHORE_TYPE_BINARY, VK_SYNC_IS_SHARED, 0);
   struct vk_semaphore *private_tl = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *external_tl =
      create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, VK_SYNC_IS_SHAREABLE, 0);
   /* Signaled by the middle batch, which keeps the three batches unmerged. */
   struct vk_semaphore *relay = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);

   wrapped_queue = queue;
   create_failure = thrd_nomem;
   for (uint64_t iter = 1; iter <= 3; iter++) {
      const uint64_t a = 3 * iter - 2, b = 3 * iter - 1, c = 3 * iter;
      require(vk_sync_create(device, &mock_sync_type, VK_SYNC_IS_SHARED, 1,
                             &imported->temporary) == VK_SUCCESS,
              "could not create the imported wait payload");
      p_atomic_set(&((struct mock_sync *)&shared_ready->permanent)->pending_point, 1);

      const struct test_batch three[] = {
         {
            .signal_count = 4,
            .signals = { { private_bin }, { shared_bin },
                         { private_tl, a }, { external_tl, a } },
         },
         {
            .wait_count = 3,
            .waits = { { imported }, { shared_ready }, { external_ready, 5 } },
            .signal_count = 1,
            .signals = { { relay } },
         },
         {
            .wait_count = 5,
            .waits = { { private_bin }, { shared_bin }, { private_tl, a },
                       { external_tl, a }, { relay } },
         },
      };
      int before = p_atomic_read(&driver_submit_calls);
      require(submit_test_batches(queue, sparse, ARRAY_SIZE(three), three) == VK_SUCCESS,
              "ready three-batch call needed a submit worker");
      require(!p_atomic_read(&worker_starts) &&
              p_atomic_read(&driver_submit_calls) == before + 3,
              "ready three-batch call did not submit every batch inline");
      require_immediate_and_idle(device, queue,
                                 "ready three-batch call left the immediate path");
      require(imported->temporary == NULL &&
              !mock_payload(&shared_ready->permanent) &&
              !mock_payload(&shared_bin->permanent) &&
              !vk_sync_wait_is_known_pending(&private_bin->permanent, 0) &&
              !vk_sync_wait_is_known_pending(&relay->permanent, 0),
              "ready three-batch call did not consume its binary waits");

      /* Two batches: the second waits on a WSI acquire (a dummy payload,
       * which carries no pending state) and on what the first signals.
       */
      require(vk_sync_create(device, &vk_sync_dummy_type, 0, 0,
                             &acquire->temporary) == VK_SUCCESS,
              "could not create the acquire payload");
      const struct test_batch wsi[] = {
         {
            .signal_count = 2,
            .signals = { { private_bin }, { private_tl, b } },
         },
         {
            .wait_count = 3,
            .waits = { { acquire }, { private_bin }, { private_tl, b } },
         },
      };
      before = p_atomic_read(&driver_submit_calls);
      require(submit_test_batches(queue, sparse, ARRAY_SIZE(wsi), wsi) == VK_SUCCESS,
              "WSI acquire in a later batch needed a submit worker");
      require(!p_atomic_read(&worker_starts) &&
              p_atomic_read(&driver_submit_calls) == before + 2,
              "WSI acquire call did not submit both batches inline");
      require_immediate_and_idle(device, queue,
                                 "WSI acquire call left the immediate path");
      require(acquire->temporary == NULL &&
              !vk_sync_wait_is_known_pending(&private_bin->permanent, 0) &&
              vk_sync_wait_is_known_pending(&private_tl->permanent, b),
              "WSI acquire call did not consume its binary waits");

      /* Two batches: the second waits on shared payloads, ready or signaled
       * by the first.
       */
      require(vk_sync_create(device, &mock_sync_type, VK_SYNC_IS_SHARED, 1,
                             &imported->temporary) == VK_SUCCESS,
              "could not create the imported wait payload");
      p_atomic_set(&((struct mock_sync *)&shared_ready->permanent)->pending_point, 1);
      const struct test_batch shared[] = {
         {
            .signal_count = 2,
            .signals = { { shared_bin }, { external_tl, c } },
         },
         {
            .wait_count = 5,
            .waits = { { imported }, { shared_ready }, { external_ready, 5 },
                       { shared_bin }, { external_tl, c } },
         },
      };
      before = p_atomic_read(&driver_submit_calls);
      require(submit_test_batches(queue, sparse, ARRAY_SIZE(shared), shared) == VK_SUCCESS,
              "shared waits in a later batch needed a submit worker");
      require(!p_atomic_read(&worker_starts) &&
              p_atomic_read(&driver_submit_calls) == before + 2,
              "shared wait call did not submit both batches inline");
      require_immediate_and_idle(device, queue,
                                 "shared wait call left the immediate path");
      require(imported->temporary == NULL &&
              !mock_payload(&shared_ready->permanent) &&
              !mock_payload(&shared_bin->permanent),
              "shared wait call did not consume its binary waits");
   }

   create_failure = thrd_success;
   wrapped_queue = NULL;
   destroy_sem(device, relay);
   destroy_sem(device, external_tl);
   destroy_sem(device, private_tl);
   destroy_sem(device, shared_bin);
   destroy_sem(device, private_bin);
   destroy_sem(device, external_ready);
   destroy_sem(device, shared_ready);
   destroy_sem(device, imported);
   destroy_sem(device, acquire);
}

/* Submit a multi-batch call that needs a submit worker. A failure to start
 * it must reject the whole call before any batch is admitted; once it
 * starts, the call waits on it.
 */
static void
submit_needing_worker(struct vk_device *device, struct vk_queue *queue, bool sparse,
                      uint32_t count, const struct test_batch *batches,
                      struct vk_semaphore *published, bool release_gate,
                      const char *what)
{
   wrapped_queue = queue;
   p_atomic_set(&worker_starts, 0);
   create_failure = thrd_nomem;
   const int before = p_atomic_read(&driver_submit_calls);
   require(submit_test_batches(queue, sparse, count, batches) ==
           VK_ERROR_OUT_OF_HOST_MEMORY, what);
   require(p_atomic_read(&worker_starts) == 1 &&
           p_atomic_read(&driver_submit_calls) == before &&
           !mock_payload(&published->permanent),
           "worker creation failure admitted part of the call");
   require_immediate_and_idle(device, queue, "rejected call changed the queue");

   create_failure = thrd_success;
   p_atomic_set(&release_gate_on_start, release_gate);
   require(submit_test_batches(queue, sparse, count, batches) == VK_SUCCESS &&
           p_atomic_read(&worker_starts) == 2 &&
           queue->submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED &&
           !p_atomic_read(&queue->submit.deferred_count) &&
           !p_atomic_read(&device->deferred_submit_count),
           "the call did not start its submit worker up front");
   wrapped_queue = NULL;
}

/* A later batch that could park and then needs a worker starts it before
 * any batch is admitted, so that a failure to start it is returned with
 * nothing submitted. A call that can only park on private timelines stays
 * inline.
 */
static void
test_multibatch_unready(struct vk_device *device, struct vk_queue *q0,
                        struct vk_queue *q1, const VkDeviceQueueCreateInfo *qinfo,
                        bool sparse)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *chain = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *done = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *ready = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 1);
   struct vk_semaphore *foreign = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *marker = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *external =
      create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, VK_SYNC_IS_SHAREABLE, 0);
   const VkDevice handle = vk_device_to_handle(device);

   /* Wait-before-signal on private timelines only: the call parks inline,
    * in order, without a worker.
    */
   wrapped_queue = q0;
   create_failure = thrd_nomem;
   const struct test_batch parked[] = {
      { .wait_count = 1, .waits = { { block, 1 } },
        .signal_count = 1, .signals = { { chain, 1 } } },
      { .wait_count = 1, .waits = { { chain, 1 } },
        .signal_count = 1, .signals = { { done } } },
   };
   int before = p_atomic_read(&driver_submit_calls);
   require(submit_test_batches(q0, sparse, ARRAY_SIZE(parked), parked) == VK_SUCCESS &&
           !p_atomic_read(&worker_starts) &&
           q0->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
           p_atomic_read(&q0->submit.deferred_count) == 2 &&
           p_atomic_read(&driver_submit_calls) == before,
           "private wait-before-signal call was not parked inline");
   const VkSemaphoreSignalInfo signal1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(block), .value = 1,
   };
   require(vk_common_SignalSemaphore(handle, &signal1) == VK_SUCCESS &&
           p_atomic_read(&driver_submit_calls) == before + 2 &&
           mock_payload(&done->permanent),
           "the parked call was not flushed in order");
   require_immediate_and_idle(device, q0, "flushed call left the immediate path");

   /* The first batch parks, so the later binary wait, although pending,
    * would be deferred behind it.
    */
   const struct test_batch behind_parked[] = {
      { .wait_count = 1, .waits = { { block, 2 } },
        .signal_count = 1, .signals = { { marker } } },
      { .wait_count = 1, .waits = { { ready } } },
   };
   before = p_atomic_read(&driver_submit_calls);
   submit_needing_worker(device, q0, sparse, ARRAY_SIZE(behind_parked), behind_parked,
                         marker, false,
                         "binary wait behind a parked batch did not need a worker");
   require(p_atomic_read(&driver_submit_calls) == before,
           "the worker ran a batch before its wait was signaled");
   const VkSemaphoreSignalInfo signal2 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(block), .value = 2,
   };
   require(vk_common_SignalSemaphore(handle, &signal2) == VK_SUCCESS,
           "could not release the parked batch");
   wait_for_submits(before + 2, "the worker did not run the call");
   queue_wait_idle(q0);
   require(mock_payload(&marker->permanent) && !mock_payload(&ready->permanent),
           "the worker did not run the call in order");

   /* A later binary wait whose signal is still inside another queue's
    * driver_submit: neither pending nor signaled by the call.
    */
   p_atomic_set(&gate_queue, q0);
   gate_close(GATE_BEFORE_SIGNAL);
   require(submit_binary(q0, NULL, foreign) == VK_SUCCESS,
           "could not submit the foreign binary signal");
   wait_in_gate();
   p_atomic_set(&((struct mock_sync *)&marker->permanent)->pending_point, 0);
   const struct test_batch waits_foreign[] = {
      { .signal_count = 1, .signals = { { marker } } },
      { .wait_count = 1, .waits = { { foreign } } },
   };
   before = p_atomic_read(&driver_submit_calls);
   submit_needing_worker(device, q1, sparse, ARRAY_SIZE(waits_foreign), waits_foreign,
                         marker, true, "unready binary wait did not need a worker");
   wait_for_submits(before + 3, "the worker did not run the foreign wait");
   queue_wait_idle(q1);
   queue_wait_idle(q0);
   p_atomic_set(&gate_queue, NULL);
   gate_close(GATE_NONE);

   /* A later wait-before-signal on a shareable timeline. */
   struct vk_queue q2;
   require(vk_queue_init(&q2, device, qinfo, 2) == VK_SUCCESS, "q2 init");
   q2.driver_submit = mock_driver_submit;
   p_atomic_set(&((struct mock_sync *)&marker->permanent)->pending_point, 0);
   const struct test_batch waits_external[] = {
      { .signal_count = 1, .signals = { { marker } } },
      { .wait_count = 1, .waits = { { external, 1 } } },
   };
   before = p_atomic_read(&driver_submit_calls);
   submit_needing_worker(device, &q2, sparse, ARRAY_SIZE(waits_external), waits_external,
                         marker, false,
                         "shareable wait-before-signal did not need a worker");
   const VkSemaphoreSignalInfo signal_external = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(external), .value = 1,
   };
   require(vk_common_SignalSemaphore(handle, &signal_external) == VK_SUCCESS,
           "could not signal the shareable timeline");
   wait_for_submits(before + 2, "the worker did not run the shareable wait");
   queue_wait_idle(&q2);
   vk_queue_finish(&q2);

   create_failure = thrd_success;
   destroy_sem(device, external);
   destroy_sem(device, marker);
   destroy_sem(device, foreign);
   destroy_sem(device, ready);
   destroy_sem(device, done);
   destroy_sem(device, chain);
   destroy_sem(device, block);
}

enum submit_api {
   SUBMIT2,
   SUBMIT_LEGACY,
   BIND_SPARSE,
};

static VkResult
submit_binary_waits(struct vk_queue *queue, enum submit_api api,
                    uint32_t count, const VkSemaphore *handles)
{
   const VkQueue handle = vk_queue_to_handle(queue);
   const VkPipelineStageFlags stages[] = {
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
   };
   const VkBindSparseInfo sparse = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .waitSemaphoreCount = count,
      .pWaitSemaphores = handles,
   };
   const VkSubmitInfo legacy = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .waitSemaphoreCount = count,
      .pWaitSemaphores = handles,
      .pWaitDstStageMask = stages,
   };
   VkSemaphoreSubmitInfo waits[ARRAY_SIZE(stages)];
   for (uint32_t i = 0; i < count; i++) {
      waits[i] = (VkSemaphoreSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = handles[i],
         .stageMask = stages[i],
      };
   }
   const VkSubmitInfo2 submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = count,
      .pWaitSemaphoreInfos = waits,
   };

   switch (api) {
   case SUBMIT2:
      return vk_common_QueueSubmit2(handle, 1, &submit, VK_NULL_HANDLE);
   case SUBMIT_LEGACY:
      return vk_common_QueueSubmit(handle, 1, &legacy, VK_NULL_HANDLE);
   case BIND_SPARSE:
      return vk_common_QueueBindSparse(handle, 1, &sparse, VK_NULL_HANDLE);
   }
   UNREACHABLE("Invalid submit API");
}

enum binary_oom {
   DRIVER_OOM,
   ALLOC_OOM,
   MOVE_OOM,
};

static void
test_binary_wait_oom(struct vk_device *device, struct vk_queue *queue,
                     enum submit_api api, enum binary_oom failure)
{
   const bool threaded = failure != DRIVER_OOM;
   struct vk_semaphore *temporary = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *first = create_sem(device, VK_SEMAPHORE_TYPE_BINARY,
                                           threaded ? 0 : VK_SYNC_IS_SHARED, 1);
   struct vk_semaphore *second = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 1);
   int pipe_fds[2];
   require(pipe(pipe_fds) == 0, "could not open mock semaphore import handle");
   const VkImportSemaphoreFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
      .semaphore = vk_semaphore_to_handle(temporary),
      .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
      .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
      .fd = pipe_fds[0],
   };
   require(vk_common_ImportSemaphoreFdKHR(vk_device_to_handle(device), &import) == VK_SUCCESS,
           "could not import the temporary payload");
   close(pipe_fds[1]);

   struct vk_sync *imported = temporary->temporary;
   struct mock_sync *payloads[] = {
      (struct mock_sync *)imported,
      (struct mock_sync *)&first->permanent,
      (struct mock_sync *)&second->permanent,
   };
   for (uint32_t i = 0; i < ARRAY_SIZE(payloads); i++)
      p_atomic_set(&payloads[i]->pending_point, 11 + i);

   const VkSemaphore waits[] = {
      vk_semaphore_to_handle(temporary),
      vk_semaphore_to_handle(first),
      vk_semaphore_to_handle(second),
   };
   if (threaded)
      require(vk_queue_enable_submit_thread(queue) == VK_SUCCESS,
              "could not start the submit worker");

   p_atomic_set(&track_allocs, failure == ALLOC_OOM);
   p_atomic_set(&fail_alloc_at, 3); /* Submit and first move allocation succeed. */
   p_atomic_set(&fail_move_at, failure == MOVE_OOM ? 2 : 0);
   fail_next_submit_oom = failure == DRIVER_OOM;
   require(submit_binary_waits(queue, api, ARRAY_SIZE(waits), waits) ==
           VK_ERROR_OUT_OF_HOST_MEMORY, "submit did not return retryable OOM");
   p_atomic_set(&track_allocs, 0);
   p_atomic_set(&fail_move_at, 0);

   require(!driver_submit_calls && temporary->temporary == imported,
           "OOM admitted the submit or consumed the imported payload");
   for (uint32_t i = 0; i < ARRAY_SIZE(payloads); i++)
      require(p_atomic_read(&payloads[i]->pending_point) == 11 + i,
              "OOM consumed a binary payload");

   p_atomic_set(&expected_temporary, (uintptr_t)imported);
   p_atomic_set(&observe_binary_payloads, 1);
   require(submit_binary_waits(queue, api, ARRAY_SIZE(waits), waits) == VK_SUCCESS,
           "retry did not accept the original wait payloads");
   queue_wait_idle(queue);
   require(p_atomic_read(&temporary_seen) &&
           p_atomic_read(&observed_binary_payloads) ==
           (BITFIELD64_BIT(11) | BITFIELD64_BIT(12) | BITFIELD64_BIT(13)),
           "retry did not submit the exact original binary payloads");
   require(temporary->temporary == NULL, "retry did not consume the temporary payload");

   destroy_sem(device, second);
   destroy_sem(device, first);
   destroy_sem(device, temporary);
}

static void
test_dummy_wait_oom(struct vk_device *device, struct vk_queue *queue)
{
   struct vk_semaphore *acquire = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   struct vk_semaphore *other = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 1);
   struct vk_sync *dummy;
   require(vk_sync_create(device, &vk_sync_dummy_type, 0, 0, &dummy) == VK_SUCCESS,
           "could not create WSI acquire payload");
   acquire->temporary = dummy;
   const VkSemaphore waits[] = { vk_semaphore_to_handle(acquire),
                                 vk_semaphore_to_handle(other) };
   fail_next_submit_oom = true;
   require(submit_binary_waits(queue, SUBMIT2, 2, waits) == VK_ERROR_OUT_OF_HOST_MEMORY,
           "driver did not reject the WSI wait");
   require(acquire->temporary == dummy, "rejection lost the WSI acquire payload");
   require(submit_binary_waits(queue, SUBMIT2, 2, waits) == VK_SUCCESS &&
           acquire->temporary == NULL && last_driver_submit_wait_count == 1 &&
           !((struct mock_sync *)&other->permanent)->pending_point,
           "retry did not consume the dummy and the following binary wait");
   destroy_sem(device, other);
   destroy_sem(device, acquire);
}

static VkResult
submit_command_batches(struct vk_queue *queue, VkCommandBuffer cmd, bool legacy)
{
   const VkQueue handle = vk_queue_to_handle(queue);
   const VkSubmitInfo submit[] = {
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cmd },
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO },
   };
   const VkCommandBufferSubmitInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
   };
   const VkSubmitInfo2 submit2[] = {
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1, .pCommandBufferInfos = &buffer },
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2 },
   };
   return legacy ? vk_common_QueueSubmit(handle, ARRAY_SIZE(submit), submit, VK_NULL_HANDLE) :
                   vk_common_QueueSubmit2(handle, ARRAY_SIZE(submit2), submit2, VK_NULL_HANDLE);
}

static void
test_rejected_command_batch(struct vk_device *device, struct vk_queue *queue, bool legacy)
{
   struct vk_command_pool pool = { .queue_family_index = queue->queue_family_index };
   struct vk_command_buffer cmd = {
      .pool = &pool,
      .state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE,
   };
   vk_object_base_init(device, &cmd.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   p_atomic_set(&fail_alloc_at, 2);
   p_atomic_set(&track_allocs, 1);
   require(submit_command_batches(queue, vk_command_buffer_to_handle(&cmd), legacy) ==
           VK_ERROR_OUT_OF_HOST_MEMORY, "second batch allocation did not fail");
   p_atomic_set(&track_allocs, 0);
   require(cmd.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE && !driver_submit_calls,
           "a rejected batch changed the command buffer's state");
   fail_next_submit_oom = true;
   require(submit_command_batches(queue, vk_command_buffer_to_handle(&cmd), legacy) ==
           VK_ERROR_OUT_OF_HOST_MEMORY &&
           cmd.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE && !driver_submit_calls,
           "driver OOM changed the command buffer's state");
   require(submit_command_batches(queue, vk_command_buffer_to_handle(&cmd), legacy) ==
           VK_SUCCESS && cmd.state == MESA_VK_COMMAND_BUFFER_STATE_PENDING &&
           driver_submit_calls > 0, "the command buffer was not admitted on retry");
   vk_object_base_finish(&cmd.base);
}

struct command_args {
   struct vk_queue *queue;
   VkCommandBuffer cmd;
   VkResult result;
};

static int
submit_command_thread(void *data)
{
   struct command_args *args = data;
   args->result = submit_command_batches(args->queue, args->cmd, false);
   return 0;
}

static void
test_simultaneous_oom(struct vk_device *device, struct vk_queue *a,
                      struct vk_queue *b, bool threaded)
{
   struct vk_command_pool pool = { .queue_family_index = a->queue_family_index };
   struct vk_command_buffer cmd = {
      .pool = &pool, .state = MESA_VK_COMMAND_BUFFER_STATE_INITIAL,
   };
   vk_object_base_init(device, &cmd.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
   };
   vk_command_buffer_begin(&cmd, &begin);
   require(vk_command_buffer_end(&cmd) == VK_SUCCESS, "recording failed");
   if (threaded)
      require(vk_queue_enable_submit_thread(b) == VK_SUCCESS, "worker start failed");

   struct command_args args = { .queue = a, .cmd = vk_command_buffer_to_handle(&cmd) };
   paused_oom_queue = a;
   thrd_t thread;
   require(thrd_create(&thread, submit_command_thread, &args) == thrd_success,
           "could not start first submission");
   wait_in_gate();
   require(submit_command_batches(b, args.cmd, false) == VK_SUCCESS,
           "second queue did not admit the command buffer");
   gate_release();
   thrd_join(thread, NULL);
   require(args.result == VK_ERROR_OUT_OF_HOST_MEMORY &&
           cmd.state == MESA_VK_COMMAND_BUFFER_STATE_PENDING,
           "rollback discarded the second queue's admission");
   queue_wait_idle(b);
   vk_object_base_finish(&cmd.base);
}

struct host_wait_args {
   /* vk_device_to_handle() writes the device, so waiters take the handle. */
   VkDevice device;
   VkFence fence;
   VkFence second_fence;
   bool poll_status;
   bool zero_timeout;
   VkSemaphore semaphore;
   VkResult result;
   int done;
};

static int
host_wait_thread(void *data)
{
   struct host_wait_args *args = data;
   VkDevice device = args->device;
   if (args->poll_status) {
      args->result = vk_common_GetFenceStatus(device, args->fence);
   } else if (args->fence != VK_NULL_HANDLE) {
      VkFence fences[] = { args->fence, args->second_fence };
      args->result = vk_common_WaitForFences(device, args->second_fence ? 2 : 1,
                                             fences, true, args->zero_timeout ? 0 : UINT64_MAX);
   } else {
      const uint64_t value = 1;
      const VkSemaphoreWaitInfo wait = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
         .semaphoreCount = 1,
         .pSemaphores = &args->semaphore,
         .pValues = &value,
      };
      args->result = vk_common_WaitSemaphores(device, &wait, UINT64_MAX);
   }
   p_atomic_set(&args->done, 1);
   return 0;
}

static int
flush_thread(void *data)
{
   vk_device_flush_deferred(data);
   return 0;
}

static void
test_loss_while_flushing(struct vk_device *device, struct vk_queue *queue, const char *op)
{
   VkDevice handle = vk_device_to_handle(device);
   const VkFenceCreateInfo create = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   require(vk_common_CreateFence(handle, &create, NULL, &fence) == VK_SUCCESS,
           "fence creation failed");
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *signal = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(submit_timeline(queue, block, 1, signal, 0) == VK_SUCCESS &&
           vk_common_QueueSubmit2(vk_queue_to_handle(queue), 0, NULL, fence) == VK_SUCCESS,
           "could not park both batches");
   gate_close(GATE_BEFORE_SIGNAL);
   require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS, "signal failed");
   thrd_t flusher, waiter;
   require(thrd_create(&flusher, flush_thread, device) == thrd_success, "flush start failed");
   wait_in_gate();
   struct host_wait_args args = {
      .device = handle, .fence = fence,
      .poll_status = strstr(op, "status") != NULL,
      .zero_timeout = strstr(op, "zero") != NULL,
   };
   if (strstr(op, "backend")) {
      if (args.zero_timeout)
         require(vk_common_CreateFence(handle, &create, NULL, &args.second_fence) == VK_SUCCESS,
                 "second fence creation failed");
      backend_loss_count = args.second_fence ? 2 : 1;
      backend_loss_poll = args.zero_timeout || args.poll_status;
   } else {
      vk_device_set_lost(device, "loss during inline submission");
   }
   p_atomic_set(&teardown_condition, &queue->submit.pop);
   require(thrd_create(&waiter, host_wait_thread, &args) == thrd_success, "wait start failed");
   wait_for_flag(&teardown_waiting, &args.done, "host wait skipped active inline flusher");
   require(!p_atomic_read(&args.done), "host wait returned before the flusher");
   gate_release();
   thrd_join(waiter, NULL);
   thrd_join(flusher, NULL);
   require(args.result == VK_ERROR_DEVICE_LOST && vk_device_is_lost_no_report(device) &&
           vk_queue_is_empty(queue) && !device->deferred_submit_count,
           "parked fence was not released");
   vk_common_DestroyFence(handle, args.second_fence, NULL);
   vk_common_DestroyFence(handle, fence, NULL);
   destroy_sem(device, signal);
   destroy_sem(device, block);
}

static VkResult
mock_driver_status(struct vk_device *device)
{
   if (!p_atomic_read(&driver_fault))
      return VK_SUCCESS;
   require(!vk_device_is_lost_no_report(device), "fault was already reported");
   return VK_ERROR_DEVICE_LOST; /* The fault is visible only to the driver. */
}

static VkResult
unexpected_copy(struct vk_device *device, uint32_t wait_count,
                const struct vk_sync_wait *waits, uint32_t signal_count,
                const struct vk_sync_signal *signals)
{
   require(false, "payload copy ran after device loss");
   return VK_ERROR_UNKNOWN;
}

static void
test_driver_loss(struct vk_device *device, struct vk_queue *queue,
                 struct vk_queue *other, const char *op)
{
   VkDevice handle = vk_device_to_handle(device);
   const VkFenceCreateInfo create = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence;
   require(vk_common_CreateFence(handle, &create, NULL, &fence) == VK_SUCCESS,
           "could not create fence");
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *binary = create_sem(device, VK_SEMAPHORE_TYPE_BINARY, VK_SYNC_IS_SHARED, 0);
   require(submit_timeline(queue, block, 1, NULL, 0) == VK_SUCCESS, "could not park queue");
   VkSemaphore sem = vk_semaphore_to_handle(binary);
   const VkSemaphoreSubmitInfo wait = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sem,
   };
   device->check_status = mock_driver_status;
   p_atomic_set(&expire_one_slice, 1);

   VkResult result;
   if (strcmp(op, "idle") == 0) {
      result = vk_common_QueueWaitIdle(vk_queue_to_handle(queue));
   } else if (strcmp(op, "worker") == 0) {
      require(vk_queue_enable_submit_thread(other) == VK_SUCCESS,
              "worker start failed");
      require(submit_timeline(other, block, 2, NULL, 0) == VK_SUCCESS,
              "could not park a worker wait");
      wait_for_flag(&device->_lost.lost, NULL, "worker did not poll driver status");
      result = vk_device_check_status_after_wait(device);
   } else if (strcmp(op, "prepare") == 0) {
      result = submit_binary_waits(other, SUBMIT2, 1, &sem);
   } else if (strcmp(op, "copy") == 0) {
      device->copy_sync_payloads = unexpected_copy;
      result = vk_device_copy_semaphore_payloads(device, 1, &wait, 0, NULL, 1, &fence);
   } else if (strcmp(op, "fence_fd") == 0) {
      const VkFenceGetFdInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, .fence = fence,
         .handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
      };
      int fd = -1;
      result = vk_common_GetFenceFdKHR(handle, &info, &fd);
   } else if (strcmp(op, "semaphore_fd") == 0) {
      const VkSemaphoreGetFdInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, .semaphore = sem,
         .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
      };
      int fd = -1;
      result = vk_common_GetSemaphoreFdKHR(handle, &info, &fd);
   } else {
      struct host_wait_args args = {
         .device = handle, .semaphore = vk_semaphore_to_handle(block),
         .fence = strcmp(op, "fence") == 0 ? fence : VK_NULL_HANDLE,
      };
      host_wait_thread(&args);
      result = args.result;
   }

   require(result == VK_ERROR_DEVICE_LOST && vk_queue_is_empty(queue) &&
           !device->deferred_submit_count, "host wait did not drain on driver loss");
   vk_common_DestroyFence(handle, fence, NULL);
   destroy_sem(device, binary);
   destroy_sem(device, block);
}

/* A submission that returns VK_ERROR_DEVICE_LOST releases every parked
 * submission. The host wait starts while nothing is parked, so it blocks in
 * a single backend call and never polls for the loss by itself.
 */
static void
test_submit_loss_releases_parked(struct vk_device *device, struct vk_queue *queue,
                                 struct vk_queue *parked, const char *op)
{
   VkDevice handle = vk_device_to_handle(device);
   const VkFenceCreateInfo create = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence, signal_fence;
   require(vk_common_CreateFence(handle, &create, NULL, &fence) == VK_SUCCESS &&
           vk_common_CreateFence(handle, &create, NULL, &signal_fence) == VK_SUCCESS,
           "could not create fences");
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);

   p_atomic_set(&observe_complete_wait, 1);
   struct host_wait_args args = { .device = handle, .fence = fence };
   thrd_t waiter;
   require(thrd_create(&waiter, host_wait_thread, &args) == thrd_success,
           "could not start the host wait");
   wait_for_flag(&complete_wait_entered, &args.done, "host wait did not enter the backend");

   const VkSemaphoreSubmitInfo wait = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(block),
      .value = 1,
   };
   const VkSubmitInfo2 parked_submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait,
   };
   require(vk_common_QueueSubmit2(vk_queue_to_handle(parked), 1, &parked_submit,
                                  fence) == VK_SUCCESS &&
           p_atomic_read(&device->deferred_submit_count) == 1,
           "could not park the fence signal");

   const VkSubmitInfo2 empty[] = {
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2 },
      { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2 },
   };
   const VkQueue queue_handle = vk_queue_to_handle(queue);
   p_atomic_set(&lose_in_callback, queue);
   VkResult result;
   if (strcmp(op, "fast_path") == 0) {
      result = vk_common_QueueSubmit2(queue_handle, 1, empty, VK_NULL_HANDLE);
   } else if (strcmp(op, "signal") == 0) {
      result = vk_common_QueueSubmit2(queue_handle, 0, NULL, signal_fence);
   } else if (strcmp(op, "batches") == 0) {
      result = vk_common_QueueSubmit2(queue_handle, ARRAY_SIZE(empty), empty,
                                      VK_NULL_HANDLE);
   } else if (strcmp(op, "sparse") == 0) {
      const VkBindSparseInfo bind = { .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO };
      result = vk_common_QueueBindSparse(queue_handle, 1, &bind, VK_NULL_HANDLE);
   } else {
      require(strcmp(op, "already_lost") == 0, "unknown loss operation");
      vk_device_set_lost(device, "loss outside any submission");
      result = vk_common_QueueSubmit2(queue_handle, 1, empty, VK_NULL_HANDLE);
   }
   p_atomic_set(&lose_in_callback, NULL);
   require(result == VK_ERROR_DEVICE_LOST, "submission did not return device loss");

   wait_for_flag(&args.done, NULL, "device loss stranded the host wait on a parked fence");
   thrd_join(waiter, NULL);
   require(args.result == VK_ERROR_DEVICE_LOST && vk_queue_is_empty(parked) &&
           !p_atomic_read(&device->deferred_submit_count),
           "device loss did not release the parked submission");

   p_atomic_set(&observe_complete_wait, 0);
   vk_common_DestroyFence(handle, signal_fence, NULL);
   vk_common_DestroyFence(handle, fence, NULL);
   destroy_sem(device, block);
}

static void
test_lost_host_waits(struct vk_device *device, struct vk_queue *first,
                     struct vk_queue *second, bool callback, bool cannot_signal)
{
   VkDevice handle = vk_device_to_handle(device);
   VkFence fence;
   const VkFenceCreateInfo create = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   require(vk_common_CreateFence(handle, &create, NULL, &fence) == VK_SUCCESS,
           "could not create the wait fence");
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *never = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *signal = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);

   require(submit_timeline(first, block, 1, NULL, 0) == VK_SUCCESS &&
           vk_common_QueueSubmit2(vk_queue_to_handle(first), 0, NULL, fence) == VK_SUCCESS &&
           submit_timeline(second, never, 1, signal, 1) == VK_SUCCESS &&
           p_atomic_read(&device->deferred_submit_count) == 3,
           "could not park the fence and timeline signal");

   p_atomic_set(&observe_complete_wait, 1);
   p_atomic_set(&ignore_complete_signals, cannot_signal);
   struct host_wait_args args[] = {
      { .device = handle, .fence = fence },
      { .device = handle, .semaphore = vk_semaphore_to_handle(signal) },
   };
   thrd_t waiters[ARRAY_SIZE(args)];
   for (uint32_t i = 0; i < ARRAY_SIZE(args); i++)
      require(thrd_create(&waiters[i], host_wait_thread, &args[i]) == thrd_success,
              "could not start a host wait");

   const uint64_t deadline = os_time_get_absolute_timeout(2 * ONE_SECOND_IN_NS);
   while (p_atomic_read(&complete_wait_entered) < ARRAY_SIZE(args)) {
      require(os_time_get_nano() < deadline, "host wait did not enter the backend");
      thrd_yield();
   }

   if (callback) {
      p_atomic_set(&lose_in_callback, first);
      require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS &&
              vk_device_flush_deferred(device) == VK_ERROR_DEVICE_LOST,
              "driver callback did not report loss during the flush");
   } else {
      vk_device_set_lost(device, "loss from an unrelated API");
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(args); i++) {
      wait_for_flag(&args[i].done, NULL, "device loss stranded a host waiter");
      thrd_join(waiters[i], NULL);
      require(args[i].result == VK_ERROR_DEVICE_LOST,
              "host wait did not return device loss");
   }

   require(!p_atomic_read(&device->deferred_submit_count) &&
           vk_queue_is_empty(first) && vk_queue_is_empty(second),
           "device loss did not abort all inline queues");
   vk_common_DestroyFence(handle, fence, NULL);
   destroy_sem(device, signal);
   destroy_sem(device, never);
   destroy_sem(device, block);
}

static void
test_lost_idle(struct vk_device *device, struct vk_queue *first,
               struct vk_queue *idle, bool fail_during_flush)
{
   struct vk_semaphore *block = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *never = create_sem(device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   require(submit_timeline(first, block, 1, NULL, 0) == VK_SUCCESS &&
           submit_timeline(idle, never, 1, NULL, 0) == VK_SUCCESS,
           "could not park both queues");

   p_atomic_set(&pause_complete_wait, 1);
   struct idle_args args = { .queue = idle };
   thrd_t waiter;
   require(thrd_create(&waiter, idle_thread, &args) == thrd_success,
           "could not start queue idle waiter");
   wait_for_flag(&complete_wait_entered, &args.done, "idle marker was not parked");
   require(p_atomic_read(&idle->submit.deferred_count) == 2,
           "idle marker did not follow its older batch");

   if (fail_during_flush) {
      fail_next_submit_oom = true;
      require(vk_sync_signal(device, &block->permanent, 1) == VK_SUCCESS &&
              vk_device_flush_deferred(device) == VK_ERROR_DEVICE_LOST,
              "could not lose the first queue during flush");
      require(p_atomic_read(&device->deferred_submit_count) == 0 &&
              vk_queue_is_empty(idle),
              "device flush left a later queue's idle marker parked");
   } else {
      vk_queue_set_lost(first, "Device loss outside the deferred flush");
   }

   p_atomic_set(&pause_complete_wait, 0);
   wait_for_flag(&args.done, NULL, "device loss stranded the idle waiter");
   thrd_join(waiter, NULL);
   require(args.result == VK_ERROR_DEVICE_LOST && vk_queue_is_empty(idle),
           "idle waiter did not report loss and release its marker");

   vk_queue_wait_lost_submissions(first);
   destroy_sem(device, never);
   destroy_sem(device, block);
}
#endif

int
main(int argc, char **argv)
{
   static const struct vk_sync_type *const sync_types[] = {
      &mock_sync_type,
      NULL,
   };
   struct vk_instance instance = {0};
   vk_object_base_instance_init(&instance, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   (void)vk_instance_to_handle(&instance);
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_utils.instance_callbacks);
   list_inithead(&instance.debug_report.callbacks);
   struct vk_physical_device pdev = {
      .instance = &instance,
      .supported_sync_types = sync_types,
   };
   struct vk_device device = {
      .physical = &pdev,
      .alloc = {
         .pfnAllocation = counting_alloc,
         .pfnReallocation = counting_realloc,
         .pfnFree = counting_free,
      },
      .dispatch_table.QueueSubmit2 = vk_common_QueueSubmit2,
      .submit_mode = VK_QUEUE_SUBMIT_MODE_THREADED_ON_DEMAND,
      .timeline_mode = VK_DEVICE_TIMELINE_MODE_ASSISTED,
   };
   vk_object_base_init(&device, &device.base, VK_OBJECT_TYPE_DEVICE);
   device._lost.reported = true;
   require(vk_device_queue_list_init(&device) == VK_SUCCESS,
           "queue list init failed");

   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 3,
   };
   struct vk_queue q0, q1;
   require(vk_queue_init(&q0, &device, &qinfo, 0) == VK_SUCCESS, "q0 init");
   require(vk_queue_init(&q1, &device, &qinfo, 1) == VK_SUCCESS, "q1 init");
   q0.driver_submit = mock_driver_submit;
   q1.driver_submit = mock_driver_submit;

#ifdef VK_QUEUE_TEST_WRAP_THREAD
   if (argc == 2) {
      if (strcmp(argv[1], "handoff") == 0)
         test_opaque_handoff(&device, &q0, true);
      else if (strcmp(argv[1], "wait_idle") == 0)
         test_opaque_handoff(&device, &q0, false);
      else if (strcmp(argv[1], "teardown") == 0)
         test_sibling_teardown(&device, &q0, &q1, &qinfo, false);
      else if (strcmp(argv[1], "threaded_teardown") == 0)
         test_sibling_teardown(&device, &q0, &q1, &qinfo, true);
      else if (strcmp(argv[1], "failure") == 0)
         test_escalation_failures(&device, &q0);
      else if (strcmp(argv[1], "temporary_submit2") == 0)
         test_rejected_batches(&device, &q0, false, false);
      else if (strcmp(argv[1], "temporary_bind_sparse") == 0)
         test_rejected_batches(&device, &q0, true, false);
      else if (strcmp(argv[1], "multibatch_submit2") == 0)
         test_rejected_batches(&device, &q0, false, true);
      else if (strcmp(argv[1], "multibatch_bind_sparse") == 0)
         test_rejected_batches(&device, &q0, true, true);
      else if (strcmp(argv[1], "batch_alloc_failure") == 0)
         test_batch_allocation_failure(&device, &q0);
      else if (strcmp(argv[1], "idle_wait_error") == 0)
         test_idle_wait_error(&device, &q0, false, false);
      else if (strcmp(argv[1], "idle_wait_error_threaded") == 0)
         test_idle_wait_error(&device, &q0, true, false);
      else if (strcmp(argv[1], "idle_wait_error_claimed") == 0)
         test_idle_wait_error(&device, &q0, true, true);
      else if (strcmp(argv[1], "dummy_oom") == 0)
         test_dummy_wait_oom(&device, &q0);
      else if (strncmp(argv[1], "loss_while_flushing", 19) == 0)
         test_loss_while_flushing(&device, &q0, argv[1]);
      else if (strcmp(argv[1], "simultaneous_oom") == 0 ||
               strcmp(argv[1], "simultaneous_oom_threaded") == 0)
         test_simultaneous_oom(&device, &q0, &q1, strstr(argv[1], "threaded") != NULL);
      else if (strncmp(argv[1], "driver_loss_", 12) == 0)
         test_driver_loss(&device, &q0, &q1, argv[1] + 12);
      else if (strcmp(argv[1], "driver_oom_submit2") == 0)
         test_binary_wait_oom(&device, &q0, SUBMIT2, DRIVER_OOM);
      else if (strcmp(argv[1], "driver_oom_legacy") == 0)
         test_binary_wait_oom(&device, &q0, SUBMIT_LEGACY, DRIVER_OOM);
      else if (strcmp(argv[1], "driver_oom_sparse") == 0)
         test_binary_wait_oom(&device, &q0, BIND_SPARSE, DRIVER_OOM);
      else if (strcmp(argv[1], "alloc_oom_submit2") == 0)
         test_binary_wait_oom(&device, &q0, SUBMIT2, ALLOC_OOM);
      else if (strcmp(argv[1], "alloc_oom_legacy") == 0)
         test_binary_wait_oom(&device, &q0, SUBMIT_LEGACY, ALLOC_OOM);
      else if (strcmp(argv[1], "alloc_oom_sparse") == 0)
         test_binary_wait_oom(&device, &q0, BIND_SPARSE, ALLOC_OOM);
      else if (strcmp(argv[1], "move_oom") == 0)
         test_binary_wait_oom(&device, &q0, SUBMIT2, MOVE_OOM);
      else if (strcmp(argv[1], "command_batch_submit2") == 0)
         test_rejected_command_batch(&device, &q0, false);
      else if (strcmp(argv[1], "command_batch_legacy") == 0)
         test_rejected_command_batch(&device, &q0, true);
      else if (strcmp(argv[1], "lost_host_waits") == 0)
         test_lost_host_waits(&device, &q0, &q1, false, false);
      else if (strcmp(argv[1], "lost_host_waits_no_signal") == 0)
         test_lost_host_waits(&device, &q0, &q1, false, true);
      else if (strcmp(argv[1], "lost_host_waits_callback") == 0)
         test_lost_host_waits(&device, &q0, &q1, true, true);
      else if (strcmp(argv[1], "multibatch_ready_submit2") == 0)
         test_multibatch_ready(&device, &q0, false);
      else if (strcmp(argv[1], "multibatch_ready_bind_sparse") == 0)
         test_multibatch_ready(&device, &q0, true);
      else if (strcmp(argv[1], "multibatch_unready_submit2") == 0)
         test_multibatch_unready(&device, &q0, &q1, &qinfo, false);
      else if (strcmp(argv[1], "multibatch_unready_bind_sparse") == 0)
         test_multibatch_unready(&device, &q0, &q1, &qinfo, true);
      else if (strncmp(argv[1], "submit_loss_", 12) == 0)
         test_submit_loss_releases_parked(&device, &q0, &q1, argv[1] + 12);
      else if (strcmp(argv[1], "lost_idle") == 0)
         test_lost_idle(&device, &q0, &q1, true);
      else if (strcmp(argv[1], "lost_idle_unrelated") == 0)
         test_lost_idle(&device, &q0, &q1, false);
      else
         require(false, "unknown test case");

      vk_queue_finish(&q1);
      vk_queue_finish(&q0);
      vk_device_queue_list_finish(&device);
      vk_object_base_finish(&device.base);
      vk_object_base_finish(&instance.base);
      return EXIT_SUCCESS;
   }
#endif

   /* 1. Private timeline ping-pong across queues skips WAIT_PENDING and
    * stays on the zero-allocation stack fast path. */
   struct vk_semaphore *tl =
      create_sem(&device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   VkSemaphoreSubmitInfo sig1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 1,
   };
   VkSubmitInfo2 s0 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig1,
   };
   p_atomic_set(&pending_wait_calls, 0);
   p_atomic_set(&alloc_calls, 0);
   p_atomic_set(&track_allocs, true);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s0,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "q0 timeline signal failed");

   VkSemaphoreSubmitInfo wait1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 1,
   };
   VkSemaphoreSubmitInfo sig2 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 2,
   };
   VkSubmitInfo2 s1 = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait1,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig2,
   };
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s1,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "q1 timeline wait+signal failed");
   p_atomic_set(&track_allocs, false);

   require(p_atomic_read(&pending_wait_calls) == 0,
           "known-pending private timeline invoked WAIT_PENDING");
   require(p_atomic_read(&alloc_calls) == 0,
           "known-pending private timeline allocated on heap");
   require(q1.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE,
           "known-pending timeline started submit thread");
   printf("private timeline fast path: PASS\n");

   /* 2. Timeline wait_value == 0 on stack fast path (exercises compaction). */
   VkSemaphoreSubmitInfo wait0 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 0,
   };
   VkSemaphoreSubmitInfo waits_zero[2] = { wait0, wait1 };
   VkSubmitInfo2 s_zero = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 2,
      .pWaitSemaphoreInfos = waits_zero,
   };
   p_atomic_set(&alloc_calls, 0);
   p_atomic_set(&track_allocs, true);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_zero,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "zero-value timeline wait failed");
   p_atomic_set(&track_allocs, false);
   require(p_atomic_read(&pending_wait_calls) == 0,
           "zero-value timeline wait invoked WAIT_PENDING");
   require(p_atomic_read(&alloc_calls) == 0,
           "zero-value timeline wait allocated on heap");
   printf("zero-value timeline compaction: PASS\n");

   /* 3. Non-zero initial_value and host vkSignalSemaphore advance pending. */
   struct vk_semaphore *tl_init =
      create_sem(&device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 5);
   require(vk_sync_wait_is_known_pending(&tl_init->permanent, 5),
           "initial_value was not noted as pending");
   require(!vk_sync_wait_is_known_pending(&tl_init->permanent, 6),
           "value past initial_value was falsely known pending");
   VkSemaphoreSignalInfo host_sig = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl_init),
      .value = 10,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device), &host_sig) ==
              VK_SUCCESS,
           "host SignalSemaphore failed");
   require(vk_sync_wait_is_known_pending(&tl_init->permanent, 10),
           "host signal was not noted as pending");
   printf("initial value and host signal: PASS\n");

   /* 4. >4 waits (heap path) skips WAIT_PENDING when all are known pending,
    * and only passes unknown waits when mixed. */
   VkSemaphoreSubmitInfo five_waits[5];
   for (unsigned i = 0; i < 5; i++) {
      five_waits[i] = (VkSemaphoreSubmitInfo) {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(tl_init),
         .value = 10,
      };
   }
   VkSubmitInfo2 s_five = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 5,
      .pWaitSemaphoreInfos = five_waits,
   };
   p_atomic_set(&pending_wait_calls, 0);
   p_atomic_set(&pending_wait_items, 0);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_five,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "5 known waits failed");
   require(p_atomic_read(&pending_wait_calls) == 0,
           "5 known waits invoked WAIT_PENDING");

   /* Mixed: 4 known + 1 shareable (unknown) -> only 1 wait passed to backend. */
   struct vk_semaphore *tl_share =
      create_sem(&device, VK_SEMAPHORE_TYPE_TIMELINE, VK_SYNC_IS_SHAREABLE, 1);
   five_waits[3].semaphore = vk_semaphore_to_handle(tl_share);
   five_waits[3].value = 1;
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_five,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "mixed 5 waits failed");
   require(p_atomic_read(&pending_wait_calls) == 1 &&
           p_atomic_read(&pending_wait_items) == 1,
           "mixed waits did not filter known-pending entries");
   printf("filtered multi-wait and shareable bypass: PASS\n");

   /* 5. Failed OOM submit must NOT advance pending_value. */
   VkSemaphoreSubmitInfo sig30 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 30,
   };
   VkSubmitInfo2 s_oom = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig30,
   };
   fail_next_submit_oom = true;
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_oom,
                                  VK_NULL_HANDLE) == VK_ERROR_OUT_OF_HOST_MEMORY,
           "injected OOM was not returned");
   require(!vk_sync_wait_is_known_pending(&tl->permanent, 30),
           "failed OOM submit advanced pending_value");
   printf("OOM submit leaves pending untouched: PASS\n");

   /* 6. Private binary semaphore: signal -> wait skips WAIT_PENDING, resets
    * after submit, and a wait+signal on the same semaphore keeps it pending. */
   struct vk_semaphore *bin =
      create_sem(&device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   VkSemaphoreSubmitInfo bin_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(bin),
   };
   VkSubmitInfo2 s_bin_sig = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &bin_info,
   };
   VkSubmitInfo2 s_bin_wait_sig = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &bin_info,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &bin_info,
   };
   VkSubmitInfo2 s_bin_wait = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &bin_info,
   };
   p_atomic_set(&pending_wait_calls, 0);
   p_atomic_set(&reset_calls, 0);
   p_atomic_set(&alloc_calls, 0);
   p_atomic_set(&track_allocs, true);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_bin_sig,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "binary signal failed");
   require(vk_sync_wait_is_known_pending(&bin->permanent, 0),
           "binary signal did not mark pending");
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_bin_wait_sig,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "binary wait+signal failed");
   require(p_atomic_read(&reset_calls) == 0,
           "binary wait+signal unexpectedly reset semaphore");
   require(vk_sync_wait_is_known_pending(&bin->permanent, 0),
           "binary wait+signal lost pending state");
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_bin_wait,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "binary wait failed");
   p_atomic_set(&track_allocs, false);

   require(p_atomic_read(&pending_wait_calls) == 0,
           "known-pending private binary invoked WAIT_PENDING");
   require(p_atomic_read(&alloc_calls) == 0,
           "known-pending private binary allocated on heap");
   require(p_atomic_read(&reset_calls) == 1,
           "binary wait did not reset permanent semaphore");
   require(!vk_sync_wait_is_known_pending(&bin->permanent, 0),
           "binary wait left semaphore marked pending after reset");
   printf("private binary fast path and reset: PASS\n");

   /* 7a. Wait-before-signal on a private timeline defers without starting a
    * submit thread, does not advance queued signals until driver_submit runs,
    * and flushes inline when signaled from vkSignalSemaphore or another queue.
    */
   struct vk_semaphore *tl_out =
      create_sem(&device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 0);
   struct vk_semaphore *bin_out =
      create_sem(&device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   VkSemaphoreSubmitInfo wait20 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 20,
   };
   VkSemaphoreSubmitInfo queued_sigs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(tl_out),
         .value = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(bin_out),
      },
   };
   VkSubmitInfo2 s_wbs = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait20,
      .signalSemaphoreInfoCount = 2,
      .pSignalSemaphoreInfos = queued_sigs,
   };
   const int submits_before = p_atomic_read(&driver_submit_calls);
   p_atomic_set(&pending_wait_calls, 0);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_wbs,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "wait-before-signal submit failed");
   require(p_atomic_read(&pending_wait_calls) >= 1,
           "wait-before-signal did not invoke WAIT_PENDING");
   require(q1.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE,
           "private wait-before-signal unexpectedly started submit thread");
   require(p_atomic_read(&q1.submit.deferred_count) == 1 &&
           p_atomic_read(&device.deferred_submit_count) == 1,
           "private wait-before-signal did not record deferred submit");
   require(p_atomic_read(&driver_submit_calls) == submits_before,
           "wait-before-signal ran driver_submit prematurely");
   require(!vk_sync_wait_is_known_pending(&tl_out->permanent, 1),
           "queued timeline signal marked pending before driver_submit");
   require(!vk_sync_wait_is_known_pending(&bin_out->permanent, 0),
           "queued binary signal marked pending before driver_submit");

   /* Signal tl = 20 on q0 and confirm q1 flushes inline immediately. */
   VkSemaphoreSubmitInfo sig20 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 20,
   };
   VkSubmitInfo2 s_unblock = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig20,
   };
   p_atomic_set(&pending_wait_calls, 0);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_unblock,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "unblock signal failed");
   require(p_atomic_read(&driver_submit_calls) == submits_before + 2,
           "private deferred submit did not flush inline on queue signal");
   require(p_atomic_read(&pending_wait_calls) == 0,
           "inline flush invoked WAIT_PENDING for known-pending timeline");
   require(p_atomic_read(&q1.submit.deferred_count) == 0 &&
           p_atomic_read(&device.deferred_submit_count) == 0,
           "deferred submit count did not drain to zero");
   require(vk_sync_wait_is_known_pending(&tl_out->permanent, 1),
           "deferred timeline signal did not note pending after inline flush");
   require(vk_sync_wait_is_known_pending(&bin_out->permanent, 0),
           "deferred binary signal did not note pending after inline flush");

   /* Also verify vkSignalSemaphore flushes a private deferred submit inline
    * without any WAIT_PENDING call. */
   VkSemaphoreSubmitInfo wait25 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 25,
   };
   VkSemaphoreSubmitInfo sig_out2 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_out),
      .value = 2,
   };
   VkSubmitInfo2 s_wbs_host = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait25,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig_out2,
   };
   const int host_submits_before = p_atomic_read(&driver_submit_calls);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_wbs_host,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "host wait-before-signal submit failed");
   require(q1.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
           p_atomic_read(&q1.submit.deferred_count) == 1,
           "host wait-before-signal did not stay private-deferred");
   p_atomic_set(&pending_wait_calls, 0);
   VkSemaphoreSignalInfo sig25 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 25,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device), &sig25) ==
              VK_SUCCESS,
           "vkSignalSemaphore failed");
   require(p_atomic_read(&driver_submit_calls) == host_submits_before + 1,
           "vkSignalSemaphore did not flush private deferred submit inline");
   require(p_atomic_read(&pending_wait_calls) == 0,
           "vkSignalSemaphore inline flush invoked WAIT_PENDING");
   require(vk_sync_wait_is_known_pending(&tl_out->permanent, 2),
           "host-flushed timeline signal did not note pending");
   printf("private wait-before-signal inline flush: PASS\n");

   /* 7a-2. Purely CPU-signaled private timeline waits are elided in
    * vk_sync_wait_unwrap, whereas GPU-signaled or shareable timelines are
    * never elided. */
   struct vk_semaphore *tl_cpu =
      create_sem(&device, VK_SEMAPHORE_TYPE_TIMELINE, 0, 3);
   VkSemaphoreSubmitInfo wait_cpu3 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 3,
   };
   VkSubmitInfo2 s_cpu_init = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_cpu3,
   };
   p_atomic_set(&last_driver_submit_wait_count, -1);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_cpu_init,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "initial-value CPU timeline wait submit failed");
   require(p_atomic_read(&last_driver_submit_wait_count) == 0,
           "initial-value private timeline wait was not elided");

   VkSemaphoreSubmitInfo wait_cpu7 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 7,
   };
   VkSubmitInfo2 s_cpu_wbs = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_cpu7,
   };
   p_atomic_set(&last_driver_submit_wait_count, -1);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_cpu_wbs,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "CPU timeline wait-before-signal submit failed");
   VkSemaphoreSignalInfo sig_cpu7 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 7,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device), &sig_cpu7) ==
              VK_SUCCESS,
           "CPU timeline SignalSemaphore failed");
   require(p_atomic_read(&last_driver_submit_wait_count) == 0,
           "host-signaled private timeline wait was not elided");

   /* Once any GPU submit signals tl_cpu, later waits must stay attached even
    * after a higher host signal. */
   VkSemaphoreSubmitInfo sig_cpu8 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 8,
   };
   VkSubmitInfo2 s_cpu_gpu_sig = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .signalSemaphoreInfoCount = 1,
      .pSignalSemaphoreInfos = &sig_cpu8,
   };
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q0), 1, &s_cpu_gpu_sig,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "GPU signal on tl_cpu failed");
   VkSemaphoreSignalInfo sig_cpu9 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 9,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device), &sig_cpu9) ==
              VK_SUCCESS,
           "post-GPU host signal on tl_cpu failed");
   VkSemaphoreSubmitInfo wait_cpu9 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_cpu),
      .value = 9,
   };
   VkSubmitInfo2 s_cpu_post_gpu = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_cpu9,
   };
   p_atomic_set(&last_driver_submit_wait_count, -1);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_cpu_post_gpu,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "post-GPU wait on tl_cpu failed");
   require(p_atomic_read(&last_driver_submit_wait_count) == 1,
           "GPU-signaled timeline wait was incorrectly elided");

   /* Shareable timelines are never elided even when purely CPU-signaled. */
   VkSemaphoreSubmitInfo wait_share1 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_share),
      .value = 1,
   };
   VkSubmitInfo2 s_share_wait = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_share1,
   };
   p_atomic_set(&last_driver_submit_wait_count, -1);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_share_wait,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "shareable CPU-signaled wait failed");
   require(p_atomic_read(&last_driver_submit_wait_count) == 1,
           "shareable timeline wait was incorrectly elided");
   destroy_sem(&device, tl_cpu);
   printf("CPU-signaled private timeline wait elision: PASS\n");

   /* 7b. Wait-before-signal on a shareable timeline escalates to a submit
    * thread because another process may signal it. */
   VkSemaphoreSubmitInfo wait_share = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl_share),
      .value = 10,
   };
   VkSubmitInfo2 s_wbs_share = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait_share,
   };
   const int share_submits_before = p_atomic_read(&driver_submit_calls);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q1), 1, &s_wbs_share,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "shareable wait-before-signal submit failed");
   require(q1.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED,
           "shareable wait-before-signal did not enable submit thread");
   VkSemaphoreSignalInfo sig_share10 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl_share),
      .value = 10,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device),
                                     &sig_share10) == VK_SUCCESS,
           "shareable timeline signal failed");
   wait_for_submits(share_submits_before + 1,
                    "threaded submit did not finish after shareable signal");
   queue_wait_idle(&q1);
   printf("shareable wait-before-signal threaded escalation: PASS\n");

   struct vk_queue q2;
   require(vk_queue_init(&q2, &device, &qinfo, 2) == VK_SUCCESS, "q2 init");
   q2.driver_submit = mock_driver_submit;

   /* 7c. A timeline payload copy releases a submission parked inline on
    * the timeline, like vkSignalSemaphore does. */
   VkSemaphoreSubmitInfo wait30 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 30,
   };
   VkSubmitInfo2 s_wbs_copy = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 1,
      .pWaitSemaphoreInfos = &wait30,
   };
   const int copy_submits_before = p_atomic_read(&driver_submit_calls);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q2), 1, &s_wbs_copy,
                                  VK_NULL_HANDLE) == VK_SUCCESS &&
           q2.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE &&
           p_atomic_read(&q2.submit.deferred_count) == 1,
           "private wait-before-signal was not parked inline for the copy");
   device.copy_sync_payloads = mock_copy_sync_payloads;
   require(vk_device_copy_semaphore_payloads(&device, 0, NULL, 1, &wait30,
                                             0, NULL) == VK_SUCCESS,
           "timeline payload copy failed");
   device.copy_sync_payloads = NULL;
   require(p_atomic_read(&driver_submit_calls) == copy_submits_before + 1 &&
           p_atomic_read(&q2.submit.deferred_count) == 0 &&
           p_atomic_read(&device.deferred_submit_count) == 0,
           "timeline payload copy did not flush the parked submission");
   printf("timeline payload copy flushes parked submission: PASS\n");

   /* 7d. A binary wait never parks inline, even when it is known pending at
    * park time: parking moves its payload to a temporary that carries no
    * pending state. A batch that also waits for a private timeline must
    * hand both waits to a submit thread up front. */
   struct vk_semaphore *bin_pend =
      create_sem(&device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(submit_binary(&q0, NULL, bin_pend) == VK_SUCCESS &&
           vk_sync_wait_is_known_pending(&bin_pend->permanent, 0),
           "binary signal was not known pending");
   VkSemaphoreSubmitInfo mixed_waits[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(tl),
         .value = 31,
      },
      {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = vk_semaphore_to_handle(bin_pend),
      },
   };
   VkSubmitInfo2 s_mixed = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = 2,
      .pWaitSemaphoreInfos = mixed_waits,
   };
   const int mixed_submits_before = p_atomic_read(&driver_submit_calls);
   require(vk_common_QueueSubmit2(vk_queue_to_handle(&q2), 1, &s_mixed,
                                  VK_NULL_HANDLE) == VK_SUCCESS,
           "mixed timeline and pending binary wait failed");
   require(q2.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED,
           "pending binary wait was parked inline");
   require(p_atomic_read(&q2.submit.deferred_count) == 0 &&
           p_atomic_read(&device.deferred_submit_count) == 0,
           "pending binary wait was counted as an inline deferral");
   require(p_atomic_read(&driver_submit_calls) == mixed_submits_before,
           "mixed wait ran before its timeline was signaled");
   VkSemaphoreSignalInfo sig31 = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
      .semaphore = vk_semaphore_to_handle(tl),
      .value = 31,
   };
   require(vk_common_SignalSemaphore(vk_device_to_handle(&device), &sig31) ==
              VK_SUCCESS,
           "timeline signal for the mixed wait failed");
   wait_for_submits(mixed_submits_before + 1,
                    "threaded mixed wait did not run after its signal");
   queue_wait_idle(&q2);
   vk_queue_finish(&q2);
   destroy_sem(&device, bin_pend);
   printf("pending binary wait is never deferred inline: PASS\n");

   /* 8. A binary signal consumed while its submit is still inside
    * driver_submit must not be marked pending afterwards.
    *
    * q1 is threaded now.  Its submit thread installs X's payload and is held
    * inside driver_submit; the wait on X, submitted from this thread, sees
    * the payload through WAIT_PENDING and moves it to a temporary.  Once
    * driver_submit returns, X is empty and must not be known pending, or
    * the next wait on X skips WAIT_PENDING and moves an empty payload,
    * which on a threaded queue waits forever.
    */
   struct vk_semaphore *x = create_sem(&device, VK_SEMAPHORE_TYPE_BINARY, 0, 0);
   require(q1.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED,
           "q1 is not threaded");

   gate_close(GATE_AFTER_SIGNAL);
   require(submit_binary(&q1, NULL, x) == VK_SUCCESS,
           "threaded binary signal failed");
   wait_in_gate();
   require(submit_binary(&q1, x, NULL) == VK_SUCCESS,
           "threaded binary wait failed");
   gate_release();
   queue_wait_idle(&q1);
   gate_close(GATE_NONE);
   require_pending_has_payload(x, "consumed threaded binary signal "
                                  "left an empty payload marked pending");

   /* The next signal of X is still queued on q1's thread when the next wait
    * on X comes in; the wait must reach driver_submit.
    */
   int before = p_atomic_read(&driver_submit_calls);
   gate_close(GATE_BEFORE_SIGNAL);
   require(submit_binary(&q1, NULL, x) == VK_SUCCESS,
           "second threaded binary signal failed");
   wait_in_gate();
   thrd_t releaser;
   require(thrd_create(&releaser, release_gate_later, NULL) == thrd_success,
           "thrd_create failed");
   require(submit_binary(&q1, x, NULL) == VK_SUCCESS,
           "second threaded binary wait failed");
   wait_for_submits(before + 2,
                    "wait on a reused binary semaphore never reached "
                    "driver_submit");
   thrd_join(releaser, NULL);
   queue_wait_idle(&q1);
   gate_close(GATE_NONE);
   require_pending_has_payload(x, "reused threaded binary semaphore left "
                                  "an empty payload marked pending");

   /* Same race across queues: q1's thread installs X and is held inside
    * driver_submit while an immediate submit on q0 waits on X and resets
    * it.  X must not be known pending afterwards, and the next immediate
    * wait on X must probe it instead of taking the fast path.
    */
   require(q0.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE,
           "q0 is not immediate");
   gate_close(GATE_AFTER_SIGNAL);
   require(submit_binary(&q1, NULL, x) == VK_SUCCESS,
           "cross-queue binary signal failed");
   wait_in_gate();
   require(submit_binary(&q0, x, NULL) == VK_SUCCESS,
           "cross-queue immediate binary wait failed");
   require(q0.submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE,
           "cross-queue wait unexpectedly started q0's submit thread");
   gate_release();
   queue_wait_idle(&q1);
   gate_close(GATE_NONE);
   require(!vk_sync_wait_is_known_pending(&x->permanent, 0),
           "cross-queue consumed binary signal left X marked pending");
   require_pending_has_payload(x, "cross-queue consumed binary signal left "
                                  "an empty payload marked pending");

   /* And with the signal on the immediate queue: q0's driver_submit runs
    * on another application thread and is held after installing X while a
    * wait on threaded q1 moves X's payload away.
    */
   gate_close(GATE_AFTER_SIGNAL);
   thrd_t signaler;
   struct immediate_signal sig_args = { .queue = &q0, .sem = x };
   require(thrd_create(&signaler, immediate_signal_thread,
                       &sig_args) == thrd_success,
           "thrd_create failed");
   wait_in_gate();
   require(submit_binary(&q1, x, NULL) == VK_SUCCESS,
           "threaded wait on immediate binary signal failed");
   gate_release();
   thrd_join(signaler, NULL);
   require(sig_args.result == VK_SUCCESS, "immediate binary signal failed");
   queue_wait_idle(&q1);
   gate_close(GATE_NONE);
   require(!vk_sync_wait_is_known_pending(&x->permanent, 0),
           "immediate binary signal consumed inside driver_submit left X "
           "marked pending");

   /* A clear that overlaps a host signal also wins. */
   const uint64_t token = vk_sync_pending_token(&x->permanent);
   vk_sync_clear_pending(&x->permanent);
   vk_sync_note_pending(&x->permanent, 0, token);
   require(!vk_sync_wait_is_known_pending(&x->permanent, 0),
           "stale token marked a cleared binary sync pending");
   printf("binary signal consumed inside driver_submit: PASS\n");
   destroy_sem(&device, x);

   vk_queue_finish(&q1);
   vk_queue_finish(&q0);
   destroy_sem(&device, bin_out);
   destroy_sem(&device, tl_out);
   destroy_sem(&device, bin);
   destroy_sem(&device, tl_share);
   destroy_sem(&device, tl_init);
   destroy_sem(&device, tl);
   vk_device_queue_list_finish(&device);
   vk_object_base_finish(&device.base);
   vk_object_base_finish(&instance.base);
   return EXIT_SUCCESS;
}
