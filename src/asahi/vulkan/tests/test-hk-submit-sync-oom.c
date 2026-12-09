/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that queue_submit_recordings() reserves its sync storage during
 * preflight (before DRM queue replacement or synchronization state changes)
 * so host OOM on >28 waits stays retryable, and that split submissions reuse
 * that storage for per-chunk pinned completion syncobjs without allocating.
 */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>

#include "asahi/lib/agx_bo.h"
#include "drm-uapi/asahi_drm.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_pack.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_drm_syncobj.h"
#include "vk_queue.h"
#include "vk_sync.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fail_all_mallocs = false;                                             \
         fail_malloc_size = 0;                                                 \
         fprintf(stderr, "line %d: %s\n", __LINE__, #x);                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

void *__real_malloc(size_t size);
void *__wrap_malloc(size_t size);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned alignment,
                                    enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle);
int __wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                    uint64_t *points, uint32_t handle_count);
int __wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                                  unsigned num_handles, int64_t timeout_nsec,
                                  unsigned flags, uint32_t *first_signaled);
int __wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                              uint32_t src_handle, uint64_t src_point,
                              uint32_t flags);
int __wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                           uint32_t handle_count);
int __wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                            uint32_t handle_count, uint32_t flags);
int __wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                          int64_t timeout_nsec, unsigned flags,
                          uint32_t *first_signaled);

static size_t fail_malloc_size;
static unsigned fail_malloc_hits;
static bool fail_all_mallocs;
static unsigned fail_all_malloc_hits;

void *
__wrap_malloc(size_t size)
{
   if (fail_all_mallocs) {
      fail_all_malloc_hits++;
      return NULL;
   }
   if (fail_malloc_size && size == fail_malloc_size) {
      fail_malloc_hits++;
      return NULL;
   }
   return __real_malloc(size);
}

static struct {
   struct agx_bo bo;
   struct agx_va va;
} fake_bos[16];
static unsigned num_fake_bos;

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned alignment,
                     enum agx_bo_flags flags, const char *label)
{
   (void)alignment;
   (void)label;
   CHECK(num_fake_bos < ARRAY_SIZE(fake_bos));
   unsigned i = num_fake_bos++;
   size = ALIGN_POT(MAX2(size, 4096), 4096);
   void *map = NULL;
   CHECK(posix_memalign(&map, 4096, size) == 0);
   memset(map, 0, size);
   fake_bos[i].va = (struct agx_va){
      .addr = dev->shader_base + (uint64_t)(i + 1) * UINT64_C(0x100000),
      .size_B = size,
   };
   fake_bos[i].bo = (struct agx_bo){
      .dev = dev,
      .va = &fake_bos[i].va,
      .size = size,
      ._map = map,
      .flags = flags,
      .refcnt = 1,
   };
   return &fake_bos[i].bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   if (!bo)
      return;
   CHECK(bo->dev == dev && bo->refcnt > 0);
   if (--bo->refcnt == 0) {
      free(bo->_map);
      bo->_map = NULL;
   }
}

static uint32_t next_syncobj = 1000;
static unsigned syncobj_creates;
static unsigned syncobj_destroys;
static unsigned arm_oom_at_syncobj_create;
static uint32_t created_syncobjs[16];
static unsigned created_syncobj_count;

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   (void)flags;
   uint32_t h = next_syncobj++;
   *handle = h;
   syncobj_creates++;
   if (created_syncobj_count < ARRAY_SIZE(created_syncobjs))
      created_syncobjs[created_syncobj_count++] = h;
   if (arm_oom_at_syncobj_create && syncobj_creates == arm_oom_at_syncobj_create)
      fail_all_mallocs = true;
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   syncobj_destroys++;
   return 0;
}

int
__wrap_drmSyncobjTimelineSignal(int fd, const uint32_t *handles,
                                uint64_t *points, uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   (void)points;
   (void)handle_count;
   return 0;
}

static int mock_timeline_wait_ret;

int
__wrap_drmSyncobjTimelineWait(int fd, uint32_t *handles, uint64_t *points,
                              unsigned num_handles, int64_t timeout_nsec,
                              unsigned flags, uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)points;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   return mock_timeline_wait_ret;
}

int
__wrap_drmSyncobjTransfer(int fd, uint32_t dst_handle, uint64_t dst_point,
                          uint32_t src_handle, uint64_t src_point,
                          uint32_t flags)
{
   (void)fd;
   (void)dst_handle;
   (void)dst_point;
   (void)src_handle;
   (void)src_point;
   (void)flags;
   return 0;
}

int
__wrap_drmSyncobjQuery(int fd, uint32_t *handles, uint64_t *points,
                       uint32_t handle_count)
{
   (void)fd;
   (void)handles;
   for (uint32_t i = 0; i < handle_count; i++)
      points[i] = 0;
   return 0;
}

int
__wrap_drmSyncobjQuery2(int fd, uint32_t *handles, uint64_t *points,
                        uint32_t handle_count, uint32_t flags)
{
   (void)fd;
   (void)handles;
   (void)flags;
   for (uint32_t i = 0; i < handle_count; i++)
      points[i] = 0;
   return 0;
}

int
__wrap_drmSyncobjWait(int fd, uint32_t *handles, unsigned num_handles,
                      int64_t timeout_nsec, unsigned flags,
                      uint32_t *first_signaled)
{
   (void)fd;
   (void)handles;
   (void)num_handles;
   (void)timeout_nsec;
   (void)flags;
   (void)first_signaled;
   return -ETIME;
}

static void *VKAPI_CALL
test_vk_alloc(void *user_data, size_t size, size_t alignment,
              VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return __real_malloc(size);
}

static void *VKAPI_CALL
test_vk_realloc(void *user_data, void *original, size_t size, size_t alignment,
                VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   return realloc(original, size);
}

static void VKAPI_CALL
test_vk_free(void *user_data, void *memory)
{
   (void)user_data;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_vk_alloc,
   .pfnReallocation = test_vk_realloc,
   .pfnFree = test_vk_free,
};

struct recorded_submit {
   uint32_t queue_id;
   uint32_t in_sync_count;
   uint32_t out_sync_count;
   uint32_t cmdbuf_size;
   struct drm_asahi_sync syncs[64];
};

static struct recorded_submit recorded[8];
static unsigned recorded_count;
static unsigned queue_create_calls;
static unsigned queue_destroy_calls;
static uint32_t next_queue_id = 50;
static int mock_submit_err;

static int
mock_ioctl(struct agx_device *dev, unsigned request, void *arg)
{
   (void)dev;
   const unsigned nr = _IOC_NR(request);
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_CREATE) {
      queue_create_calls++;
      ((struct drm_asahi_queue_create *)arg)->queue_id = next_queue_id++;
      return 0;
   }
   if (nr == DRM_COMMAND_BASE + DRM_ASAHI_QUEUE_DESTROY) {
      queue_destroy_calls++;
      return 0;
   }
   CHECK(false && "unexpected drm ioctl");
   return -EINVAL;
}

static int
mock_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
            struct agx_submit_virt *virt)
{
   (void)dev;
   (void)virt;
   if (mock_submit_err) {
      errno = mock_submit_err;
      return -1;
   }
   CHECK(recorded_count < ARRAY_SIZE(recorded));
   struct recorded_submit *r = &recorded[recorded_count++];
   memset(r, 0, sizeof(*r));
   r->queue_id = submit->queue_id;
   r->in_sync_count = submit->in_sync_count;
   r->out_sync_count = submit->out_sync_count;
   r->cmdbuf_size = submit->cmdbuf_size;
   const unsigned total = submit->in_sync_count + submit->out_sync_count;
   CHECK(total <= ARRAY_SIZE(r->syncs));
   if (total) {
      memcpy(r->syncs, (const void *)(uintptr_t)submit->syncs,
             total * sizeof(struct drm_asahi_sync));
   }
   return 0;
}

static const struct vk_sync_type fake_syncobj_type = {
   .size = sizeof(struct vk_drm_syncobj),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_GPU_MULTI_WAIT | VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .finish = vk_drm_syncobj_finish,
};

struct test_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo oq_bo;
   struct agx_va oq_va;
   struct hk_queue *queue;
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint64_t features)
{
   memset(f, 0, sizeof(*f));
   num_fake_bos = 0;
   recorded_count = 0;
   queue_create_calls = 0;
   queue_destroy_calls = 0;
   next_queue_id = 50;
   next_syncobj = 1000;
   syncobj_creates = 0;
   syncobj_destroys = 0;
   created_syncobj_count = 0;
   arm_oom_at_syncobj_create = 0;
   fail_malloc_size = 0;
   fail_malloc_hits = 0;
   fail_all_mallocs = false;
   fail_all_malloc_hits = 0;

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = test_allocator;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.queue_family_count = 1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = test_allocator;
   list_inithead(&f->dev.vk.queues);
   f->dev.dev.chip = chip;
   f->dev.dev.fd = -1;
   f->dev.dev.shader_base = UINT64_C(0x10000000);
   f->oq_va = (struct agx_va){.addr = UINT64_C(0x40000000), .size_B = 4096};
   f->oq_bo = (struct agx_bo){.dev = &f->dev.dev, .va = &f->oq_va, .size = 4096, .refcnt = 1};
   f->dev.occlusion_queries.bo = &f->oq_bo;
   f->dev.gen1_rq_ift = &f->oq_bo;
   f->dev.dev.params.features = features;
   f->dev.dev.params.max_commands_per_submission = 64;
   f->dev.dev.params.max_attachments = 16;
   f->dev.dev.params.num_clusters_total = 2;
   f->dev.dev.params.num_cores_per_cluster = 10;
   f->dev.dev.ops.simple_ioctl = mock_ioctl;
   f->dev.dev.ops.submit = mock_submit;
   f->dev.dev.debug = 0;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.gpu_waits.lock, mtx_plain);
   hk_cmd_pending_init(&f->dev);

   float prio = 0.5f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   CHECK(hk_queue_init(&f->dev, &qi, 0) == VK_SUCCESS);
   f->queue = container_of(list_first_entry(&f->dev.vk.queues, struct vk_queue,
                                            link),
                           struct hk_queue, vk);
   /* Queue starts with an already-admitted kernel queue. */
   f->queue->drm.id = 7;
   f->queue->drm.render_rq = 0;
   f->queue->drm.timeline_value = 10;
   f->queue->sync.submitted[HK_SYNC_VDM] = 5;
   f->queue->sync.submitted[HK_SYNC_CDM] = 3;
   f->queue->gpu_wait_generation = 4;
}

static void
fixture_finish(struct test_fixture *f)
{
   fail_all_mallocs = false;
   fail_malloc_size = 0;
   hk_queue_finish(&f->dev, f->queue);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.cmd_pending_lock);
   simple_mtx_destroy(&f->dev.gpu_waits.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   vk_object_base_finish(&f->dev.vk.base);
   vk_object_base_finish(&f->pdev.vk.base);
   vk_object_base_finish(&f->inst.vk.base);
}

static void
init_vdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
             struct hk_cmd_buffer *cmd, struct hk_cs *cs, bool frag_rq)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(cs, 0, sizeof(*cs));
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->alias_link);
   list_inithead(&cmd->uploader.main.bos);
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x10000);
   cs->stats.cmds = 1;
   cs->gen1_native_fragment_rq = frag_rq;
   cs->sync.kind = HK_SYNC_GFX;
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
init_packable_cdm_cmd(struct hk_device *dev, struct vk_command_pool *pool,
                      struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      uint8_t *stream_buf, size_t stream_buf_size)
{
   memset(cmd, 0, sizeof(*cmd));
   memset(cs, 0, sizeof(*cs));
   memset(stream_buf, 0, stream_buf_size);
   vk_object_base_init(&dev->vk, &cmd->vk.base, VK_OBJECT_TYPE_COMMAND_BUFFER);
   cmd->vk.pool = pool;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   list_inithead(&cmd->control_streams);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->alias_link);
   list_inithead(&cmd->uploader.main.bos);

   uint8_t terminate[HK_PACK_CDM_TERMINATE_MAX];
   const size_t terminate_size =
      hk_pack_cdm_terminate(dev->dev.chip, terminate);
   CHECK(terminate_size > 0 && terminate_size <= sizeof(terminate));
   const size_t body = 64;
   CHECK(body + terminate_size + HK_CS_SPACE_PADDING <= stream_buf_size);
   memcpy(stream_buf + body, terminate, terminate_size);

   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->addr = UINT64_C(0x30000000);
   cs->start = stream_buf;
   cs->current = stream_buf + body + terminate_size;
   cs->end = (uint8_t *)cs->current + HK_CS_SPACE_PADDING;
   if (agx_chip_g17_m5(dev->dev.chip)) {
      cs->visible_completion = true;
      cs->strong_flush_end = cs->memory_flush_end = stream_buf + body;
   } else {
      cs->weak_barrier_end = stream_buf + body;
   }
   cs->stats.cmds = 1;
   cs->stats.calls = 1;
   cs->pack_dispatches = 1;
   cs->pack_threads = 64;
   cs->pack_static_work = 64 * 16;
   cs->sync.kind = HK_SYNC_COMPUTE;
   list_addtail(&cs->node, &cmd->control_streams);
}

static void
test_preflight_sync_oom_preserves_retryable_state(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS);
   /* Enable render ray-query queue replacement so we prove the sync-array
    * allocation happens BEFORE hk_queue_ensure_drm_for_submit() can replace
    * the kernel queue or reset queue->sync ordering state. */
   f.dev.gen1_native_fragment_rq = true;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cmd;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cmd, &cs, true);

   /* 29 waits + 0 signals -> sync_cap = 29 + 0 + 4 = 33 > 32 (heap path). */
   enum { WAIT_COUNT = 29 };
   struct vk_drm_syncobj wait_syncobjs[WAIT_COUNT];
   struct vk_sync_wait waits[WAIT_COUNT];
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      memset(&wait_syncobjs[i], 0, sizeof(wait_syncobjs[i]));
      wait_syncobjs[i].base.type = &fake_syncobj_type;
      wait_syncobjs[i].syncobj = 200 + i;
      waits[i] = (struct vk_sync_wait){
         .sync = &wait_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }

   struct vk_command_buffer *cmds[1] = {&cmd.vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = cmds,
      .wait_count = WAIT_COUNT,
      .waits = waits,
      .signal_count = 0,
      .signals = NULL,
   };

   /* Inject OOM specifically on the 33-entry sync heap allocation. */
   fail_malloc_size = (WAIT_COUNT + 4) * sizeof(struct drm_asahi_sync);
   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(fail_malloc_hits == 1);
   CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));

   /* Neither DRM queue replacement nor sync/timeline state may have changed. */
   CHECK(queue_create_calls == 0);
   CHECK(queue_destroy_calls == 0);
   CHECK(recorded_count == 0);
   CHECK(f.queue->drm.id == 7);
   CHECK(f.queue->drm.render_rq == 0);
   CHECK(f.queue->drm.timeline_value == 10);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 5);
   CHECK(f.queue->sync.submitted[HK_SYNC_CDM] == 3);
   CHECK(f.queue->gpu_wait_generation == 4);

   /* Clearing OOM lets the exact same submission retry and succeed cleanly. */
   fail_malloc_size = 0;
   res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   CHECK(res == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(queue_destroy_calls == 1);
   CHECK(queue_create_calls == 1);
   CHECK(f.queue->drm.id == 50);
   CHECK(f.queue->drm.render_rq == HK_RENDER_RQ_FRAGMENT);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(recorded_count == 1);
   CHECK(recorded[0].queue_id == 50);
   /* 1 own-timeline wait for replaced queue (point 10) + 29 app waits. */
   CHECK(recorded[0].in_sync_count == WAIT_COUNT + 1);
   CHECK(recorded[0].syncs[0].sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
   CHECK(recorded[0].syncs[0].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[0].timeline_value == 10);
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      CHECK(recorded[0].syncs[1 + i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(recorded[0].syncs[1 + i].handle == 200 + i);
   }
   CHECK(recorded[0].out_sync_count == 1);
   CHECK(recorded[0].syncs[WAIT_COUNT + 1].handle == f.queue->drm.syncobj);
   CHECK(recorded[0].syncs[WAIT_COUNT + 1].timeline_value == 11);

   vk_object_base_finish(&cmd.vk.base);
   fixture_finish(&f);
   printf("preflight sync OOM (29 waits, 0 signals): PASS\n");
}

static void
run_split_submit_case(const char *name, enum agx_chip chip, uint64_t features,
                      bool expect_per_cmd_in, bool expect_chunk_timelines)
{
   struct test_fixture f;
   fixture_init(&f, chip, features);
   /* Force 1 command per ioctl so a 3-command submission splits into 3 chunks
    * through queue_submit_looped() with pending != NULL. */
   f.dev.submit_batch_size = 1;

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cb[4];
   struct hk_cs cs[4];
   uint8_t cdm_buf[2][4096];
   /* CB0 + CB1 pack into 1 packed compute command (allocating a packet BO in
    * extra_bos so hk_cmd_pending_begin pins it across all 3 chunks); CB2 and
    * CB3 are VDM commands, yielding 3 total commands -> 3 chunks. */
   init_packable_cdm_cmd(&f.dev, &pool, &cb[0], &cs[0], cdm_buf[0],
                         sizeof(cdm_buf[0]));
   init_packable_cdm_cmd(&f.dev, &pool, &cb[1], &cs[1], cdm_buf[1],
                         sizeof(cdm_buf[1]));
   init_vdm_cmd(&f.dev, &pool, &cb[2], &cs[2], false);
   init_vdm_cmd(&f.dev, &pool, &cb[3], &cs[3], false);

   enum { WAIT_COUNT = 29, SIGNAL_COUNT = 2 };
   struct vk_drm_syncobj wait_syncobjs[WAIT_COUNT];
   struct vk_sync_wait waits[WAIT_COUNT];
   for (unsigned i = 0; i < WAIT_COUNT; i++) {
      memset(&wait_syncobjs[i], 0, sizeof(wait_syncobjs[i]));
      wait_syncobjs[i].base.type = &fake_syncobj_type;
      wait_syncobjs[i].syncobj = 200 + i;
      waits[i] = (struct vk_sync_wait){
         .sync = &wait_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }
   struct vk_drm_syncobj sig_syncobjs[SIGNAL_COUNT];
   struct vk_sync_signal signals[SIGNAL_COUNT];
   for (unsigned i = 0; i < SIGNAL_COUNT; i++) {
      memset(&sig_syncobjs[i], 0, sizeof(sig_syncobjs[i]));
      sig_syncobjs[i].base.type = &fake_syncobj_type;
      sig_syncobjs[i].syncobj = 300 + i;
      signals[i] = (struct vk_sync_signal){
         .sync = &sig_syncobjs[i].base,
         .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
   }

   struct vk_command_buffer *cmds[4] = {&cb[0].vk, &cb[1].vk, &cb[2].vk,
                                        &cb[3].vk};
   struct vk_queue_submit submit = {
      .command_buffer_count = 4,
      .command_buffers = cmds,
      .wait_count = WAIT_COUNT,
      .waits = waits,
      .signal_count = SIGNAL_COUNT,
      .signals = signals,
   };

   /* hk_queue_init() created 1 syncobj (queue->drm.syncobj). Next 3 creates
    * are the 3 chunk completion syncobjs in hk_cmd_pending_begin(). Right
    * after the 3rd chunk syncobj is created, forbid ALL mallocs for the
    * entire duration of command emission and all 3 split submit ioctls! */
   const unsigned pre_creates = syncobj_creates;
   arm_oom_at_syncobj_create = pre_creates + 3;

   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   fail_all_mallocs = false;
   arm_oom_at_syncobj_create = 0;

   CHECK(res == VK_SUCCESS);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(fail_all_malloc_hits == 0);
   CHECK(syncobj_creates == pre_creates + 3);
   CHECK(recorded_count == 3);

   const uint32_t pending_handles[3] = {
      created_syncobjs[pre_creates + 0],
      created_syncobjs[pre_creates + 1],
      created_syncobjs[pre_creates + 2],
   };

   const unsigned expected_kernel_signals =
      expect_chunk_timelines ? 0 : SIGNAL_COUNT;

   for (unsigned c = 0; c < 3; c++) {
      const bool first = c == 0;
      const bool last = c == 2;
      const bool has_in = first || expect_per_cmd_in;
      const bool has_out = last || expect_chunk_timelines;
      const struct recorded_submit *r = &recorded[c];

      const unsigned exp_in = has_in ? WAIT_COUNT : 0;
      const unsigned exp_out =
         (has_out ? expected_kernel_signals + 1 : 0) + 1;
      CHECK(r->in_sync_count == exp_in);
      CHECK(r->out_sync_count == exp_out);

      for (unsigned i = 0; i < exp_in; i++) {
         CHECK(r->syncs[i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
         CHECK(r->syncs[i].handle == 200 + i);
      }

      unsigned out_off = exp_in;
      if (has_out) {
         for (unsigned i = 0; i < expected_kernel_signals; i++) {
            CHECK(r->syncs[out_off + i].sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
            CHECK(r->syncs[out_off + i].handle == 300 + i);
         }
         const struct drm_asahi_sync *qsig =
            &r->syncs[out_off + expected_kernel_signals];
         CHECK(qsig->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ);
         CHECK(qsig->handle == f.queue->drm.syncobj);
         CHECK(qsig->timeline_value ==
               (expect_chunk_timelines ? 10 + 1 + c : 11));
         out_off += expected_kernel_signals + 1;
      }

      const struct drm_asahi_sync *psig = &r->syncs[out_off];
      CHECK(psig->sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
      CHECK(psig->handle == pending_handles[c]);
   }

   CHECK(f.queue->drm.timeline_value == (expect_chunk_timelines ? 13 : 11));

   for (unsigned i = 0; i < 4; i++)
      vk_object_base_finish(&cb[i].vk.base);
   fixture_finish(&f);
   printf("split submit sync reuse (%s): PASS\n", name);
}

static void
test_submit_refusal_restores_sync_state(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17S,
                DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                   DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                   DRM_ASAHI_FEATURE_SUBMIT_REFUSAL_UNTOUCHED);

   struct vk_command_pool pool = {.queue_family_index = 0};
   struct hk_cmd_buffer cb;
   struct hk_cs cs;
   init_vdm_cmd(&f.dev, &pool, &cb, &cs, false);

   struct vk_command_buffer *cmd = &cb.vk;
   struct vk_queue_submit submit = {
      .command_buffer_count = 1,
      .command_buffers = &cmd,
   };

   /* First submit succeeds so sync rings and ordinals are non-empty. */
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 6);
   CHECK(f.queue->drm.timeline_value == 11);

   struct hk_sync_queue before;
   memcpy(&before, &f.queue->sync, sizeof(before));

   /* Refused submit (ENOMEM) with SUBMIT_REFUSAL_UNTOUCHED rolls back
    * queue->sync byte-for-byte without losing the device. */
   mock_submit_err = ENOMEM;
   mock_timeline_wait_ret = -ETIME;
   VkResult res = f.queue->vk.driver_submit(&f.queue->vk, &submit);
   mock_submit_err = 0;
   mock_timeline_wait_ret = 0;

   CHECK(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(!vk_device_is_lost_no_report(&f.dev.vk));
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->drm.timeline_value == 11);
   CHECK(memcmp(&f.queue->sync, &before, sizeof(before)) == 0);

   /* Retry succeeds and advances ordinals cleanly from the restored state. */
   CHECK(f.queue->vk.driver_submit(&f.queue->vk, &submit) == VK_SUCCESS);
   CHECK(f.queue->sync.undo == NULL);
   CHECK(f.queue->sync.submitted[HK_SYNC_VDM] == 7);
   CHECK(f.queue->drm.timeline_value == 12);

   vk_object_base_finish(&cb.vk.base);
   fixture_finish(&f);
   printf("submit refusal restores sync state: PASS\n");
}

int
main(void)
{
   test_preflight_sync_oom_preserves_retryable_state();
   test_submit_refusal_restores_sync_state();

   /* 1. Legacy split: chunk 0 (in only -> save/restore out[0]),
    *    chunk 1 (neither in nor out -> pending only),
    *    chunk 2 (out only -> restored out[0..] + pending). */
   run_split_submit_case("legacy", AGX_CHIP_G16G,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS,
                         false, false);

   /* 2. Per-command input syncs without chunk timelines:
    *    chunks 0 & 1 (in only -> save/restore out[0]),
    *    chunk 2 (in + restored out[0..] + pending). */
   run_split_submit_case("per-cmd-in", AGX_CHIP_G16G,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                            DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS,
                         true, false);

   /* 3. Chunk timelines (M5 / G17S with cumulative signals + per-command
    *    input syncs): all 3 chunks carry waits + per-chunk timeline point +
    *    per-chunk pending syncobj. */
   run_split_submit_case("chunk-timelines", AGX_CHIP_G17S,
                         DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS |
                            DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                            DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES |
                            DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION,
                         true, true);

   printf("hk_submit_sync_oom: all tests passed\n");
   return 0;
}
