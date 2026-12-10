/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

/* Same-queue timeline waits lowered to prior floors (hk_gpu_waits.h): which
 * waits take a record, which floor they raise, and every event that must
 * disqualify a timeline. CPU-only, with a mock DRM sync type. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hk_device.h"
#include "hk_gpu_waits.h"
#include "hk_physical_device.h"
#include "hk_queue.h"

static unsigned checks = 0;
static unsigned failures = 0;

#define T(name, cond)                                                          \
   do {                                                                        \
      checks++;                                                                \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL: %s (%s:%d)\n", (name), __FILE__, __LINE__);    \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static VkResult
mock_init(struct vk_device *vk, struct vk_sync *sync, uint64_t initial_value)
{
   return VK_SUCCESS;
}

static void
mock_finish(struct vk_device *vk, struct vk_sync *sync)
{
}

static VkResult
mock_signal(struct vk_device *vk, struct vk_sync *sync, uint64_t value)
{
   return VK_SUCCESS;
}

static VkResult
mock_signal_many(struct vk_device *vk, uint32_t count,
                 const struct vk_sync_signal *signals)
{
   return VK_SUCCESS;
}

static VkResult
mock_reset(struct vk_device *vk, struct vk_sync *sync)
{
   return VK_SUCCESS;
}

static VkResult
mock_reset_many(struct vk_device *vk, uint32_t count,
                struct vk_sync *const *syncs)
{
   return VK_SUCCESS;
}

static VkResult
mock_move(struct vk_device *vk, struct vk_sync *dst, struct vk_sync *src)
{
   return VK_SUCCESS;
}

static VkResult
mock_wait(struct vk_device *vk, struct vk_sync *sync, uint64_t wait_value,
          enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   return VK_SUCCESS;
}

static VkResult
mock_wait_many(struct vk_device *vk, uint32_t wait_count,
               const struct vk_sync_wait *waits,
               enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   return VK_SUCCESS;
}

static VkResult
mock_get_value(struct vk_device *vk, struct vk_sync *sync, uint64_t *value)
{
   *value = 0;
   return VK_SUCCESS;
}

static VkResult mock_fd_result = VK_SUCCESS;

static VkResult
mock_import_fd(struct vk_device *vk, struct vk_sync *sync, int fd)
{
   return mock_fd_result;
}

static VkResult
mock_export_fd(struct vk_device *vk, struct vk_sync *sync, int *fd)
{
   *fd = -1;
   return mock_fd_result;
}

struct fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_queue q1;
   struct hk_queue q2;
   const struct vk_sync_type *type;
};

static struct fixture *
new_fixture(void)
{
   struct fixture *f = calloc(1, sizeof(*f));
   if (!f)
      abort();

   f->pdev.syncobj_base_type = (struct vk_sync_type){
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_TIMELINE |
                  VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_WAIT_ANY |
                  VK_SYNC_FEATURE_WAIT_PENDING | VK_SYNC_FEATURE_CPU_RESET |
                  VK_SYNC_FEATURE_CPU_SIGNAL,
      .init = mock_init,
      .finish = mock_finish,
      .signal = mock_signal,
      .signal_many = mock_signal_many,
      .reset = mock_reset,
      .reset_many = mock_reset_many,
      .move = mock_move,
      .wait = mock_wait,
      .wait_many = mock_wait_many,
      .get_value = mock_get_value,
      .import_opaque_fd = mock_import_fd,
      .export_opaque_fd = mock_export_fd,
      .import_sync_file = mock_import_fd,
      .export_sync_file = mock_export_fd,
   };
   f->pdev.syncobj_sync_type = f->pdev.syncobj_base_type;
   hk_gpu_waits_wrap_type(&f->pdev.syncobj_sync_type,
                          &f->pdev.syncobj_base_type);
   f->type = &f->pdev.syncobj_sync_type;

   f->dev.vk.physical = &f->pdev.vk;
   f->dev.dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   hk_gpu_waits_init(&f->dev);
   return f;
}

static void
free_fixture(struct fixture *f)
{
   hk_gpu_waits_finish(&f->dev);
   free(f);
}

/* A timeline semaphore's payload as vk_sync_init() creates it. */
static void
init_timeline(struct fixture *f, struct vk_sync *sync, uint64_t initial)
{
   memset(sync, 0, sizeof(*sync));
   sync->type = f->type;
   sync->flags = VK_SYNC_IS_TIMELINE;
   if (f->type->init(&f->dev.vk, sync, initial) != VK_SUCCESS)
      abort();
}

/* A successful submission of queue with `cdm` CDM and `vdm` VDM commands
 * in total so far that signals sync = value. */
static void
submit_signal(struct fixture *f, struct hk_queue *queue, uint64_t vdm,
              uint64_t cdm, struct vk_sync *sync, uint64_t value,
              unsigned ordered, VkResult result)
{
   queue->sync.submitted[HK_SYNC_VDM] = vdm;
   queue->sync.submitted[HK_SYNC_CDM] = cdm;
   const struct vk_sync_signal signal = {.sync = sync, .signal_value = value};
   const uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &signal);
   hk_gpu_waits_end_submit(&f->dev, queue, token, 1, &signal, result, ordered,
                           0);
}

static void
signal_ok(struct fixture *f, struct hk_queue *queue, uint64_t cdm,
          struct vk_sync *sync, uint64_t value)
{
   submit_signal(f, queue, 0, cdm, sync, value, HK_GPU_WAITS_ORDERED_ALL,
                 VK_SUCCESS);
}

/* take() on a fresh floor; *cdm receives the CDM floor. */
static bool
take(struct fixture *f, struct hk_queue *queue, struct vk_sync *sync,
     uint64_t value, uint64_t *cdm)
{
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};
   const bool taken = hk_gpu_waits_take(&f->dev, queue, sync, value, floor);
   if (cdm)
      *cdm = floor[HK_SYNC_CDM];
   return taken;
}

static void
test_same_queue_lowered(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);

   uint64_t cdm = 0;
   T("a wait before any signal keeps its input sync",
     !take(f, &f->q1, &tl, 1, NULL));

   submit_signal(f, &f->q1, 3, 5, &tl, 1, HK_GPU_WAITS_ORDERED_ALL,
                 VK_SUCCESS);
   uint64_t floor[HK_SYNC_NUM_SQ] = {0};
   T("same-queue signal then wait: lowered to the signal's ordinals",
     hk_gpu_waits_take(&f->dev, &f->q1, &tl, 1, floor) &&
     floor[HK_SYNC_VDM] == 3 && floor[HK_SYNC_CDM] == 5);
   T("the record is not consumed by a wait",
     take(f, &f->q1, &tl, 1, &cdm) && cdm == 5);
   T("a wait for a value no signal reached keeps its input sync",
     !take(f, &f->q1, &tl, 2, NULL));

   uint64_t raised[HK_SYNC_NUM_SQ] = {[HK_SYNC_VDM] = 9, [HK_SYNC_CDM] = 1};
   T("take only raises the floor",
     hk_gpu_waits_take(&f->dev, &f->q1, &tl, 1, raised) &&
     raised[HK_SYNC_VDM] == 9 && raised[HK_SYNC_CDM] == 5);

   T("another queue cannot take this queue's record",
     !take(f, &f->q2, &tl, 1, NULL));
   T("a wait without gpu_waits takes nothing",
     !take(f, NULL, &tl, 1, NULL));

   const struct vk_sync_wait wait = {.sync = &tl, .wait_value = 1};
   hk_gpu_waits_forget_waits(&f->dev, 1, &wait);
   T("an empty submission's wait does not consume a timeline record",
     take(f, &f->q1, &tl, 1, &cdm) && cdm == 5);

   T("an ordered-timeline-only submission records the signal",
     (submit_signal(f, &f->q1, 0, 6, &tl, 2, HK_GPU_WAITS_ORDERED_TIMELINE,
                    VK_SUCCESS),
      take(f, &f->q1, &tl, 2, &cdm)) && cdm == 6);
   free_fixture(f);
}

static void
test_between_records(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 10, &tl, 5);
   signal_ok(f, &f->q1, 20, &tl, 10);
   signal_ok(f, &f->q1, 30, &tl, 15);

   uint64_t cdm = 0;
   T("a value below every record takes the oldest record",
     take(f, &f->q1, &tl, 3, &cdm) && cdm == 10);
   T("a value equal to a record takes that record",
     take(f, &f->q1, &tl, 5, &cdm) && cdm == 10);
   T("a value between two records takes the tightest larger one",
     take(f, &f->q1, &tl, 7, &cdm) && cdm == 20);
   T("the largest value takes the newest record",
     take(f, &f->q1, &tl, 15, &cdm) && cdm == 30);
   T("a value above every record keeps its input sync",
     !take(f, &f->q1, &tl, 16, NULL));

   /* Only the newest HK_GPU_WAIT_TIMELINE_RECORDS are kept: a value the
    * oldest dropped one covered falls to the oldest kept record, later and
    * still sound. */
   signal_ok(f, &f->q1, 40, &tl, 20);
   signal_ok(f, &f->q1, 50, &tl, 25);
   T("the record cap drops the oldest record",
     take(f, &f->q1, &tl, 5, &cdm) && cdm == 20);
   T("records past the cap stay ordered",
     take(f, &f->q1, &tl, 21, &cdm) && cdm == 50);
   free_fixture(f);
}

static void
test_host_signal(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 4, &tl, 1);
   T("host signal: precondition lowered",
     take(f, &f->q1, &tl, 1, NULL));

   T("host signal succeeds", f->type->signal(&f->dev.vk, &tl, 2) == VK_SUCCESS);
   T("a host signal disqualifies the timeline",
     !take(f, &f->q1, &tl, 1, NULL) && !take(f, &f->q1, &tl, 2, NULL));
   signal_ok(f, &f->q1, 8, &tl, 3);
   T("a host signal keeps the timeline foreign for later queue signals",
     !take(f, &f->q1, &tl, 3, NULL));

   struct vk_sync tl2;
   init_timeline(f, &tl2, 0);
   signal_ok(f, &f->q1, 9, &tl2, 1);
   const struct vk_sync_signal host = {.sync = &tl2, .signal_value = 2};
   T("host signal_many succeeds",
     f->type->signal_many(&f->dev.vk, 1, &host) == VK_SUCCESS);
   T("a host signal_many disqualifies the timeline",
     !take(f, &f->q1, &tl2, 1, NULL));
   free_fixture(f);
}

static void
test_other_queue(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q2, 7, &tl, 1);
   uint64_t cdm = 0;
   T("other-queue signal: the waiting queue keeps its input sync",
     !take(f, &f->q1, &tl, 1, NULL));
   T("other-queue signal: the signalling queue itself lowers",
     take(f, &f->q2, &tl, 1, &cdm) && cdm == 7);

   signal_ok(f, &f->q1, 3, &tl, 2);
   T("a second signalling queue disqualifies the timeline for both",
     !take(f, &f->q1, &tl, 2, NULL) && !take(f, &f->q2, &tl, 1, NULL));
   signal_ok(f, &f->q2, 8, &tl, 3);
   T("a multi-queue timeline stays foreign",
     !take(f, &f->q2, &tl, 3, NULL));
   free_fixture(f);
}

static void
test_out_of_order(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 1, &tl, 5);
   signal_ok(f, &f->q1, 2, &tl, 3);
   T("a signal below an earlier one disqualifies the timeline",
     !take(f, &f->q1, &tl, 3, NULL) && !take(f, &f->q1, &tl, 5, NULL));

   struct vk_sync same;
   init_timeline(f, &same, 0);
   signal_ok(f, &f->q1, 1, &same, 4);
   signal_ok(f, &f->q1, 2, &same, 4);
   T("a repeated value disqualifies the timeline",
     !take(f, &f->q1, &same, 4, NULL));

   struct vk_sync init;
   init_timeline(f, &init, 10);
   signal_ok(f, &f->q1, 3, &init, 10);
   T("a signal at the initial value disqualifies the timeline",
     !take(f, &f->q1, &init, 10, NULL));

   struct vk_sync above;
   init_timeline(f, &above, 10);
   signal_ok(f, &f->q1, 3, &above, 11);
   uint64_t cdm = 0;
   T("a signal above the initial value records",
     take(f, &f->q1, &above, 11, &cdm) && cdm == 3);
   T("a wait at or below the initial value takes the oldest record",
     take(f, &f->q1, &above, 4, &cdm) && cdm == 3);
   free_fixture(f);
}

static void
test_generation(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 6, &tl, 1);
   f->q1.gpu_wait_generation++;
   T("a generation bump invalidates earlier records",
     !take(f, &f->q1, &tl, 1, NULL));

   signal_ok(f, &f->q1, 2, &tl, 2);
   uint64_t cdm = 0;
   T("a record of the new generation lowers a wait",
     take(f, &f->q1, &tl, 2, &cdm) && cdm == 2);
   T("an older-generation record is skipped for a later valid one",
     take(f, &f->q1, &tl, 1, &cdm) && cdm == 2);
   free_fixture(f);
}

static void
test_import_export(void)
{
   const struct {
      const char *name;
      int op;
   } cases[] = {
      {"an opaque FD import disqualifies the timeline", 0},
      {"an opaque FD export disqualifies the timeline", 1},
      {"a sync file import disqualifies the timeline", 2},
      {"a sync file export disqualifies the timeline", 3},
      {"a failed opaque FD import disqualifies the timeline", 4},
      {"a failed opaque FD export disqualifies the timeline", 5},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct fixture *f = new_fixture();
      struct vk_sync tl;
      init_timeline(f, &tl, 0);
      signal_ok(f, &f->q1, 2, &tl, 1);
      int fd = -1;
      mock_fd_result = cases[i].op >= 4 ? VK_ERROR_INVALID_EXTERNAL_HANDLE
                                        : VK_SUCCESS;
      switch (cases[i].op) {
      case 0:
      case 4:
         f->type->import_opaque_fd(&f->dev.vk, &tl, 3);
         break;
      case 1:
      case 5:
         f->type->export_opaque_fd(&f->dev.vk, &tl, &fd);
         break;
      case 2:
         f->type->import_sync_file(&f->dev.vk, &tl, 3);
         break;
      case 3:
         f->type->export_sync_file(&f->dev.vk, &tl, &fd);
         break;
      }
      mock_fd_result = VK_SUCCESS;
      T(cases[i].name, !take(f, &f->q1, &tl, 1, NULL));
      signal_ok(f, &f->q1, 4, &tl, 2);
      T("an imported or exported timeline stays foreign",
        !take(f, &f->q1, &tl, 2, NULL));
      free_fixture(f);
   }

   struct fixture *f = new_fixture();
   struct vk_sync shared;
   init_timeline(f, &shared, 0);
   shared.flags |= VK_SYNC_IS_SHARED;
   signal_ok(f, &f->q1, 2, &shared, 1);
   T("a shared timeline is never lowered", !take(f, &f->q1, &shared, 1, NULL));
   free_fixture(f);
}

static void
test_payload_changes(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync reset;
   init_timeline(f, &reset, 0);
   signal_ok(f, &f->q1, 2, &reset, 1);
   f->type->reset(&f->dev.vk, &reset);
   T("a reset disqualifies the timeline", !take(f, &f->q1, &reset, 1, NULL));

   struct vk_sync reset_many;
   init_timeline(f, &reset_many, 0);
   signal_ok(f, &f->q1, 2, &reset_many, 1);
   struct vk_sync *resets[] = {&reset_many};
   f->type->reset_many(&f->dev.vk, 1, resets);
   T("reset_many disqualifies the timeline",
     !take(f, &f->q1, &reset_many, 1, NULL));

   struct vk_sync src, dst;
   init_timeline(f, &src, 0);
   init_timeline(f, &dst, 0);
   signal_ok(f, &f->q1, 2, &src, 1);
   signal_ok(f, &f->q1, 3, &dst, 1);
   f->type->move(&f->dev.vk, &dst, &src);
   T("a move disqualifies the source", !take(f, &f->q1, &src, 1, NULL));
   T("a move disqualifies the destination", !take(f, &f->q1, &dst, 1, NULL));

   struct vk_sync failed;
   init_timeline(f, &failed, 0);
   signal_ok(f, &f->q1, 2, &failed, 1);
   submit_signal(f, &f->q1, 0, 3, &failed, 2, HK_GPU_WAITS_ORDERED_ALL,
                 VK_ERROR_DEVICE_LOST);
   T("a failed submission disqualifies the timeline",
     !take(f, &f->q1, &failed, 1, NULL));

   struct vk_sync dropped;
   init_timeline(f, &dropped, 0);
   signal_ok(f, &f->q1, 2, &dropped, 1);
   const struct vk_sync_signal fwd = {.sync = &dropped, .signal_value = 2};
   hk_gpu_waits_forget_signals(&f->dev, 1, &fwd);
   T("forgotten signals disqualify the timeline",
     !take(f, &f->q1, &dropped, 1, NULL));

   struct vk_sync unordered;
   init_timeline(f, &unordered, 0);
   signal_ok(f, &f->q1, 2, &unordered, 1);
   submit_signal(f, &f->q1, 0, 3, &unordered, 2, HK_GPU_WAITS_ORDERED_BINARY,
                 VK_SUCCESS);
   T("a signal the ordinals do not cover disqualifies the timeline",
     !take(f, &f->q1, &unordered, 1, NULL) &&
     !take(f, &f->q1, &unordered, 2, NULL));

   struct vk_sync gone;
   init_timeline(f, &gone, 0);
   signal_ok(f, &f->q1, 2, &gone, 1);
   hk_gpu_waits_clear_queue(&f->dev, &f->q1);
   T("destroying the signalling queue disqualifies the timeline",
     !take(f, &f->q1, &gone, 1, NULL));
   signal_ok(f, &f->q1, 4, &gone, 2);
   T("a timeline of a destroyed queue stays foreign",
     !take(f, &f->q1, &gone, 2, NULL));
   free_fixture(f);
}

static void
test_destroy(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 2, &tl, 1);
   f->type->signal(&f->dev.vk, &tl, 2);
   T("destroy: precondition foreign", !take(f, &f->q1, &tl, 1, NULL));

   hk_gpu_waits_forget_destroyed(&f->dev, &tl, NULL);
   bool any = false;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i)
      any |= f->dev.gpu_waits.timelines[i].sync == &tl;
   T("destroy drops the timeline entry", !any);

   signal_ok(f, &f->q1, 3, &tl, 3);
   T("a destroyed timeline without a new init is never lowered",
     !take(f, &f->q1, &tl, 3, NULL));

   init_timeline(f, &tl, 0);
   signal_ok(f, &f->q1, 4, &tl, 1);
   uint64_t cdm = 0;
   T("a new timeline at the same address starts clean",
     take(f, &f->q1, &tl, 1, &cdm) && cdm == 4);

   struct vk_sync temp;
   init_timeline(f, &temp, 0);
   signal_ok(f, &f->q1, 5, &temp, 1);
   hk_gpu_waits_forget_destroyed(&f->dev, NULL, &temp);
   T("destroying a temporary payload drops its entry",
     !take(f, &f->q1, &temp, 1, NULL));

   /* A binary sync re-initialized at a timeline's address loses the
    * timeline entry. */
   struct vk_sync reuse;
   init_timeline(f, &reuse, 0);
   signal_ok(f, &f->q1, 6, &reuse, 1);
   memset(&reuse, 0, sizeof(reuse));
   reuse.type = f->type;
   f->type->init(&f->dev.vk, &reuse, 0);
   any = false;
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i)
      any |= f->dev.gpu_waits.timelines[i].sync == &reuse;
   T("init at a reused address drops the old timeline entry", !any);
   free_fixture(f);
}

static void
test_untracked(void)
{
   struct fixture *f = new_fixture();
   /* Built without init(): no entry, as for a sync created while the
    * tracker was off. */
   struct vk_sync raw = {.type = f->type, .flags = VK_SYNC_IS_TIMELINE};
   signal_ok(f, &f->q1, 2, &raw, 1);
   T("a timeline without an entry is never lowered",
     !take(f, &f->q1, &raw, 1, NULL));

   /* Fill the table past capacity: the least recently used entry goes. */
   struct vk_sync *many = calloc(HK_GPU_WAIT_TIMELINES + 1, sizeof(*many));
   if (!many)
      abort();
   for (unsigned i = 0; i < HK_GPU_WAIT_TIMELINES; ++i) {
      init_timeline(f, &many[i], 0);
      signal_ok(f, &f->q1, 10 + i, &many[i], 1);
   }
   /* Touch entry 0 so entry 1 is the least recently used. */
   T("eviction: precondition", take(f, &f->q1, &many[0], 1, NULL));
   init_timeline(f, &many[HK_GPU_WAIT_TIMELINES], 0);
   signal_ok(f, &f->q1, 99, &many[HK_GPU_WAIT_TIMELINES], 1);
   uint64_t cdm = 0;
   T("a full table evicts the least recently used timeline",
     !take(f, &f->q1, &many[1], 1, NULL));
   T("an evicted timeline is never lowered again",
     (signal_ok(f, &f->q1, 120, &many[1], 2), !take(f, &f->q1, &many[1], 2, NULL)));
   T("a recently used timeline survives eviction",
     take(f, &f->q1, &many[0], 1, &cdm) && cdm == 10);
   T("the new timeline is tracked",
     take(f, &f->q1, &many[HK_GPU_WAIT_TIMELINES], 1, &cdm) && cdm == 99);
   free(many);

   /* Without exact prior ordinals the tracker is off: no entries. */
   struct fixture *g = new_fixture();
   g->dev.dev.params.features = 0;
   hk_gpu_waits_finish(&g->dev);
   hk_gpu_waits_init(&g->dev);
   struct vk_sync off;
   init_timeline(g, &off, 0);
   signal_ok(g, &g->q1, 2, &off, 1);
   T("without exact priors nothing is lowered", !take(g, &g->q1, &off, 1, NULL));
   free_fixture(g);
   free_fixture(f);
}

static void
test_binary_unchanged(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync binary = {.type = f->type};
   f->type->init(&f->dev.vk, &binary, 0);
   const struct vk_sync_signal signal = {.sync = &binary};
   f->q1.sync.submitted[HK_SYNC_CDM] = 12;
   uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &signal);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &signal, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   uint64_t cdm = 0;
   T("a same-queue binary wait is still lowered",
     take(f, &f->q1, &binary, 0, &cdm) && cdm == 12);
   T("a binary wait still consumes its record",
     !take(f, &f->q1, &binary, 0, NULL));

   token = hk_gpu_waits_begin_submit(&f->dev, 1, &signal);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &signal, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_TIMELINE, 0);
   T("a submission covering only timelines records no binary signal",
     !take(f, &f->q1, &binary, 0, NULL));
   free_fixture(f);
}

/* Empty submission with waits (e.g. D3D12 cross-queue wait + fence signal on
 * the same queue): queue_submit_empty() records empty_wait_point for the
 * kernel input sync and passes HK_GPU_WAITS_ORDERED_TIMELINE so the queue's
 * timeline semaphore is not permanently marked foreign. */
static void
test_empty_wait_signal(void)
{
   struct fixture *f = new_fixture();
   struct vk_sync tl, other_tl;
   init_timeline(f, &tl, 0);
   init_timeline(f, &other_tl, 0);

   signal_ok(f, &f->q2, 4, &other_tl, 1);
   submit_signal(f, &f->q1, 3, 5, &tl, 1, HK_GPU_WAITS_ORDERED_ALL, VK_SUCCESS);

   const struct vk_sync_wait ext_wait = {.sync = &other_tl, .wait_value = 1};
   hk_gpu_waits_forget_waits(&f->dev, 1, &ext_wait);
   submit_signal(f, &f->q1, 3, 5, &tl, 2, HK_GPU_WAITS_ORDERED_TIMELINE,
                 VK_SUCCESS);

   uint64_t floor[HK_SYNC_NUM_SQ] = {0};
   T("empty wait+signal preserves timeline lowering at prior ordinals",
     hk_gpu_waits_take(&f->dev, &f->q1, &tl, 2, floor) &&
     floor[HK_SYNC_VDM] == 3 && floor[HK_SYNC_CDM] == 5);
   T("other queue still keeps kernel input sync for empty wait+signal",
     !take(f, &f->q2, &tl, 2, NULL));

   uint64_t cdm = 0;
   submit_signal(f, &f->q1, 7, 9, &tl, 3, HK_GPU_WAITS_ORDERED_ALL, VK_SUCCESS);
   T("subsequent same-queue signals after empty wait+signal keep lowering",
     take(f, &f->q1, &tl, 3, &cdm) && cdm == 9);
   T("external timeline wait was not consumed or poisoned",
     take(f, &f->q2, &other_tl, 1, &cdm) && cdm == 4);

   /* Without ORDERED_TIMELINE (e.g. sibling queue or no exact_prior), the
    * timeline is still disqualified as foreign. */
   submit_signal(f, &f->q1, 7, 9, &tl, 4, 0, VK_SUCCESS);
   T("empty submit with ordered=0 still disqualifies timeline",
     !take(f, &f->q1, &tl, 4, NULL));
   submit_signal(f, &f->q1, 8, 10, &tl, 5, HK_GPU_WAITS_ORDERED_ALL, VK_SUCCESS);
   T("disqualified timeline stays foreign on later signals",
     !take(f, &f->q1, &tl, 5, NULL));
   free_fixture(f);
}


/* begin and end take the tracker lock only briefly (hk_gpu_waits.h): every
 * change of the payload between them, on another thread, must still keep a
 * timeline from being lowered on a record it can no longer describe. */
static void
test_between_begin_and_end(void)
{
   struct fixture *f = new_fixture();
   f->q1.sync.submitted[HK_SYNC_CDM] = 4;

   /* A host signal while the submission installs its payload. */
   struct vk_sync tl;
   init_timeline(f, &tl, 0);
   const struct vk_sync_signal s1 = {.sync = &tl, .signal_value = 1};
   uint64_t token = hk_gpu_waits_begin_submit(&f->dev, 1, &s1);
   T("in flight: host signal succeeds",
     f->type->signal(&f->dev.vk, &tl, 2) == VK_SUCCESS);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &s1, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   T("in flight: a host signal before end leaves the timeline foreign",
     !take(f, &f->q1, &tl, 1, NULL));

   /* Destroyed and initialized anew at the same address before end: the old
    * submission's signal is not the new payload's. */
   struct vk_sync reuse;
   init_timeline(f, &reuse, 0);
   const struct vk_sync_signal s2 = {.sync = &reuse, .signal_value = 5};
   token = hk_gpu_waits_begin_submit(&f->dev, 1, &s2);
   hk_gpu_waits_forget_destroyed(&f->dev, &reuse, NULL);
   init_timeline(f, &reuse, 0);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, token, 1, &s2, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   T("in flight: a re-initialized timeline gets no stale record",
     !take(f, &f->q1, &reuse, 1, NULL));
   uint64_t cdm = 0;
   T("in flight: the re-initialized timeline still lowers its own signals",
     (signal_ok(f, &f->q1, 6, &reuse, 1), take(f, &f->q1, &reuse, 1, &cdm)) &&
        cdm == 6);

   /* A second queue signals while the first one installs, and ends first. */
   struct vk_sync race;
   init_timeline(f, &race, 0);
   const struct vk_sync_signal r1 = {.sync = &race, .signal_value = 1};
   const struct vk_sync_signal r2 = {.sync = &race, .signal_value = 2};
   const uint64_t t1 = hk_gpu_waits_begin_submit(&f->dev, 1, &r1);
   const uint64_t t2 = hk_gpu_waits_begin_submit(&f->dev, 1, &r2);
   hk_gpu_waits_end_submit(&f->dev, &f->q2, t2, 1, &r2, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   hk_gpu_waits_end_submit(&f->dev, &f->q1, t1, 1, &r1, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   T("in flight: two queues ending out of order leave the timeline foreign",
     !take(f, &f->q1, &race, 1, NULL) && !take(f, &f->q2, &race, 2, NULL));

   /* An evicted reservation publishes nothing at its end, which could hide
    * a signal from a second queue: the timeline stops being lowered. */
   struct vk_sync ev;
   init_timeline(f, &ev, 0);
   signal_ok(f, &f->q1, 7, &ev, 1);
   T("eviction: precondition lowered", take(f, &f->q1, &ev, 1, NULL));
   const struct vk_sync_signal e2 = {.sync = &ev, .signal_value = 2};
   const uint64_t te = hk_gpu_waits_begin_submit(&f->dev, 1, &e2);
   struct vk_sync *bin = calloc(HK_GPU_WAIT_RESERVATIONS, sizeof(*bin));
   uint64_t *tokens = calloc(HK_GPU_WAIT_RESERVATIONS, sizeof(*tokens));
   if (!bin || !tokens)
      abort();
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      bin[i].type = f->type;
      f->type->init(&f->dev.vk, &bin[i], 0);
      const struct vk_sync_signal b = {.sync = &bin[i]};
      tokens[i] = hk_gpu_waits_begin_submit(&f->dev, 1, &b);
   }
   hk_gpu_waits_end_submit(&f->dev, &f->q2, te, 1, &e2, VK_SUCCESS,
                           HK_GPU_WAITS_ORDERED_ALL, 0);
   T("eviction: an evicted in-flight signal leaves the timeline foreign",
     !take(f, &f->q1, &ev, 1, NULL) && !take(f, &f->q2, &ev, 2, NULL));
   for (unsigned i = 0; i < HK_GPU_WAIT_RESERVATIONS; ++i) {
      const struct vk_sync_signal b = {.sync = &bin[i]};
      hk_gpu_waits_end_submit(&f->dev, &f->q1, tokens[i], 1, &b, VK_SUCCESS,
                              HK_GPU_WAITS_ORDERED_ALL, 0);
   }
   free(tokens);
   free(bin);
   free_fixture(f);
}

int
main(void)
{
   test_same_queue_lowered();
   test_empty_wait_signal();
   test_between_records();
   test_host_signal();
   test_other_queue();
   test_out_of_order();
   test_generation();
   test_import_export();
   test_payload_changes();
   test_destroy();
   test_untracked();
   test_binary_unchanged();
   test_between_begin_and_end();
   printf("RESULT checks=%u failures=%u\n", checks, failures);
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
