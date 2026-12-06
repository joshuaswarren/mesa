/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_chip_caps.h"
#include "drm-uapi/drm_fourcc.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_g17p_compression.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_queue.h"
#include "util/u_atomic.h"
#include "vk_cmd_enqueue_entrypoints.h"

/* Wrapped libdrm syncobj entrypoints for unit-testing hk_cmd_pending pooling. */
static uint32_t next_fake_syncobj = 100;
static unsigned fake_syncobj_creates = 0;
static unsigned fake_syncobj_destroys = 0;

int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle);

int
__wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   (void)fd;
   (void)flags;
   fake_syncobj_creates++;
   *handle = next_fake_syncobj++;
   return 0;
}

int
__wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   (void)fd;
   (void)handle;
   fake_syncobj_destroys++;
   return 0;
}

static unsigned alloc_count;
static unsigned free_count;

static void *VKAPI_CALL
test_alloc(void *user_data, size_t size, size_t alignment,
           VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   alloc_count++;
   return malloc(size);
}

static void *VKAPI_CALL
test_realloc(void *user_data, void *original, size_t size, size_t alignment,
             VkSystemAllocationScope scope)
{
   (void)user_data;
   (void)alignment;
   (void)scope;
   alloc_count++;
   return realloc(original, size);
}

static void VKAPI_CALL
test_free(void *user_data, void *memory)
{
   (void)user_data;
   if (memory)
      free_count++;
   free(memory);
}

static const VkAllocationCallbacks test_allocator = {
   .pfnAllocation = test_alloc,
   .pfnReallocation = test_realloc,
   .pfnFree = test_free,
};

static void
init_mock_device(struct hk_instance *inst, struct hk_physical_device *pdev,
                 struct hk_device *dev, enum agx_chip chip, bool is_virtio)
{
   memset(inst, 0, sizeof(*inst));
   memset(pdev, 0, sizeof(*pdev));
   memset(dev, 0, sizeof(*dev));

   vk_object_base_init(NULL, &inst->vk.base, VK_OBJECT_TYPE_INSTANCE);
   inst->vk.alloc = test_allocator;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   pdev->vk.instance = &inst->vk;
   pdev->dev.chip = chip;
   pdev->dev.is_virtio = is_virtio;
   pdev->dev.fd = -1;
   pdev->vk.properties.maxImageDimension3D = 2048;
   pdev->vk.properties.framebufferColorSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   pdev->vk.properties.framebufferDepthSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
   pdev->vk.properties.framebufferStencilSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = test_allocator;
   dev->dev.chip = chip;
   dev->dev.is_virtio = is_virtio;
   dev->dev.fd = -1;
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   hk_cmd_pending_init(dev);
}

static void
finish_mock_device(struct hk_device *dev)
{
   hk_cmd_pending_finish(dev);
   simple_mtx_destroy(&dev->cmd_pending_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
}

static void
init_mock_pool(struct hk_cmd_pool *pool, struct hk_device *dev)
{
   memset(pool, 0, sizeof(*pool));
   pool->vk.base.device = &dev->vk;
   pool->vk.alloc = test_allocator;
   list_inithead(&pool->dirty_cmds);
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&pool->free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&pool->free_spans[t][b]);
   }
   list_inithead(&pool->free_ioto_spans);
   list_inithead(&pool->free_vdm_spans);
   list_inithead(&pool->free_cs);
}

static void
test_cmd_pool_lifo_and_caps(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   static const enum agx_chip chips[] = {
      AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      init_mock_device(&inst, &pdev, &dev, chips[c], false);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_G17P_CMD_POOL_MAIN_BO_MAX);
      finish_mock_device(&dev);

      init_mock_device(&inst, &pdev, &dev, chips[c], true);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_bo_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_MAIN) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_ROOT) ==
             HK_CMD_POOL_BO_MAX);
      assert(hk_cmd_pool_span_cache_max(&dev.dev, HK_CMD_BO_USC) ==
             HK_CMD_POOL_BO_MAX);
      finish_mock_device(&dev);
   }

   /* Verify LIFO order in hk_cmd_pool_free_bo_list() / hk_cmd_pool_alloc_bo(). */
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);
   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);

   struct agx_bo backing_a = { .refcnt = 2 };
   struct agx_bo backing_b = { .refcnt = 2 };
   struct hk_cmd_bo *bo_a = calloc(1, sizeof(*bo_a));
   struct hk_cmd_bo *bo_b = calloc(1, sizeof(*bo_b));
   assert(bo_a && bo_b);
   bo_a->bo = &backing_a;
   bo_b->bo = &backing_b;

   struct list_head bos;
   list_inithead(&bos);
   list_addtail(&bo_a->link, &bos);
   list_addtail(&bo_b->link, &bos);
   hk_cmd_pool_free_bo_list(&pool, HK_CMD_BO_ROOT, &bos);
   assert(list_is_empty(&bos));
   assert(pool.num_free_bos[HK_CMD_BO_ROOT] == 2);

   struct hk_cmd_bo *first = NULL, *second = NULL;
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_ROOT, &first) == VK_SUCCESS);
   assert(hk_cmd_pool_alloc_bo(&pool, HK_CMD_BO_ROOT, &second) == VK_SUCCESS);
   /* bo_b was freed last, so LIFO hands bo_b back first. */
   assert(first == bo_b);
   assert(second == bo_a);
   assert(pool.num_free_bos[HK_CMD_BO_ROOT] == 0);

   free(bo_a);
   free(bo_b);
   finish_mock_device(&dev);
}

static void
test_hk_cs_warm_dynarrays(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);

   struct hk_cmd_buffer cmd;
   memset(&cmd, 0, sizeof(cmd));
   cmd.vk.base.device = &dev.vk;
   cmd.vk.pool = &pool.vk;

   uint8_t root_buf[4096];
   struct agx_ptr root = { .gpu = 0x100000, .cpu = root_buf };
   struct hk_cs *cs = hk_cs_create_at(&cmd, false, root);
   assert(cs != NULL);

   /* Populate all 8 dynarrays with small payloads. */
   uint32_t dummy = 0xdeadbeef;
   util_dynarray_append(&cs->compute_resources, dummy);
   util_dynarray_append(&cs->render_resources, dummy);
   util_dynarray_append(&cs->imm_writes, dummy);
   util_dynarray_append(&cs->imm_write_query_ranges, dummy);
   util_dynarray_append(&cs->oq_stamps, dummy);
   util_dynarray_append(&cs->query_access_ranges, dummy);
   util_dynarray_append(&cs->scissor, dummy);
   util_dynarray_append(&cs->depth_bias, dummy);

   void *p_cr = cs->compute_resources.data;
   void *p_rr = cs->render_resources.data;
   void *p_iw = cs->imm_writes.data;
   void *p_iq = cs->imm_write_query_ranges.data;
   void *p_oq = cs->oq_stamps.data;
   void *p_qa = cs->query_access_ranges.data;
   void *p_sc = cs->scissor.data;
   void *p_db = cs->depth_bias.data;
   assert(p_cr && p_rr && p_iw && p_iq && p_oq && p_qa && p_sc && p_db);

   hk_cs_recycle(&pool, cs);
   assert(pool.num_free_cs == 1);

   struct hk_cs *cs2 = hk_cs_create_at(&cmd, true, root);
   assert(cs2 == cs);
   assert(pool.num_free_cs == 0);
   assert(cs2->compute_resources.size == 0 && cs2->compute_resources.data == p_cr);
   assert(cs2->render_resources.size == 0 && cs2->render_resources.data == p_rr);
   assert(cs2->imm_writes.size == 0 && cs2->imm_writes.data == p_iw);
   assert(cs2->imm_write_query_ranges.size == 0 &&
          cs2->imm_write_query_ranges.data == p_iq);
   assert(cs2->oq_stamps.size == 0 && cs2->oq_stamps.data == p_oq);
   assert(cs2->query_access_ranges.size == 0 &&
          cs2->query_access_ranges.data == p_qa);
   assert(cs2->scissor.size == 0 && cs2->scissor.data == p_sc);
   assert(cs2->depth_bias.size == 0 && cs2->depth_bias.data == p_db);

   /* Oversized (> 64 KiB) dynarray must be freed on recycle so huge one-shot
    * passes do not pin memory in the pool cache. */
   assert(util_dynarray_ensure_cap(&cs2->render_resources,
                                   HK_CS_DYNARRAY_MAX_RETAIN + 4096));
   hk_cs_recycle(&pool, cs2);
   struct hk_cs *cs3 = hk_cs_create_at(&cmd, false, root);
   assert(cs3 == cs2);
   assert(cs3->render_resources.data == NULL &&
          cs3->render_resources.capacity == 0);
   assert(cs3->compute_resources.data == p_cr);

   hk_cs_destroy(cs3);

   /* Verify hk_cs_recycle() caches up to HK_CMD_POOL_CS_CACHE_MAX streams
    * (with warm dynarrays) and destroys any overflow beyond the cap. */
   enum { EXTRA_CS = 8 };
   const unsigned total_cs = HK_CMD_POOL_CS_CACHE_MAX + EXTRA_CS;
   struct hk_cs **batch = calloc(total_cs, sizeof(*batch));
   void **saved_rr = calloc(total_cs, sizeof(*saved_rr));
   assert(batch && saved_rr);

   for (unsigned i = 0; i < total_cs; ++i) {
      batch[i] = hk_cs_create_at(&cmd, false, root);
      assert(batch[i] != NULL);
      util_dynarray_append(&batch[i]->render_resources, dummy);
      saved_rr[i] = batch[i]->render_resources.data;
      assert(saved_rr[i] != NULL);
   }
   assert(pool.num_free_cs == 0);

   for (unsigned i = 0; i < total_cs; ++i)
      hk_cs_recycle(&pool, batch[i]);
   assert(pool.num_free_cs == HK_CMD_POOL_CS_CACHE_MAX);

   /* Re-acquire all HK_CMD_POOL_CS_CACHE_MAX cached streams in LIFO order and
    * verify every single one retains its warm render_resources allocation. */
   struct hk_cs **reused_batch = calloc(HK_CMD_POOL_CS_CACHE_MAX,
                                        sizeof(*reused_batch));
   assert(reused_batch != NULL);
   for (unsigned i = 0; i < HK_CMD_POOL_CS_CACHE_MAX; ++i) {
      const unsigned expect_idx = HK_CMD_POOL_CS_CACHE_MAX - 1 - i;
      struct hk_cs *reused = hk_cs_create_at(&cmd, false, root);
      assert(reused == batch[expect_idx]);
      assert(reused->render_resources.size == 0);
      assert(reused->render_resources.data == saved_rr[expect_idx]);
      reused_batch[i] = reused;
   }
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));

   for (unsigned i = 0; i < HK_CMD_POOL_CS_CACHE_MAX; ++i)
      hk_cs_recycle(&pool, reused_batch[i]);
   assert(pool.num_free_cs == HK_CMD_POOL_CS_CACHE_MAX);

   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);
   hk_TrimCommandPool(hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool), 0);
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));

   free(reused_batch);
   free(saved_rr);
   free(batch);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_cmd_buffer_pristine_and_release_bos(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_cmd = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);
   /* Freshly created command buffer must already be marked pristine. */
   assert(cmd->g17p_pristine);

   /* Idle release_bos must not touch recent_retained_bos when no BOs retained. */
   struct agx_bo sentinel = {0};
   cmd->recent_retained_bos[0] = &sentinel;
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->recent_retained_bos[0] == &sentinel);
   cmd->recent_retained_bos[0] = NULL;

   /* Small recordings (<= HK_RETAINED_INLINE_MAX unique BOs) stay inline in
    * recent_retained_bos[] without allocating retained_set. */
   struct agx_bo bos[HK_RETAINED_INLINE_MAX + 2];
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      bos[i] = (struct agx_bo){ .refcnt = 2 };

   for (unsigned i = 0; i < HK_RETAINED_INLINE_MAX; ++i) {
      hk_cmd_buffer_retain_bo(cmd, &bos[i]);
      hk_cmd_buffer_retain_bo(cmd, &bos[i]); /* duplicate ignored */
      assert(cmd->retained_inline_count == i + 1);
      assert(cmd->retained_set_count == 0);
      assert(cmd->retained_set == NULL);
      assert(p_atomic_read(&bos[i].refcnt) == 3);
   }
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set_count == 0);
   assert(cmd->retained_set == NULL);
   for (unsigned i = 0; i < HK_RETAINED_INLINE_MAX; ++i)
      assert(p_atomic_read(&bos[i].refcnt) == 2);

   /* Exceeding HK_RETAINED_INLINE_MAX migrates all inline entries into
    * retained_set and clears both tables on release. */
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      hk_cmd_buffer_retain_bo(cmd, &bos[i]);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set != NULL);
   assert(cmd->retained_set_count == ARRAY_SIZE(bos));
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i) {
      hk_cmd_buffer_retain_bo(cmd, &bos[i]); /* hash/cache dedup */
      assert(p_atomic_read(&bos[i].refcnt) == 3);
   }
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(cmd->retained_set_count == 0);
   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i)
      assert(p_atomic_read(&bos[i].refcnt) == 2);
   for (unsigned i = 0; i < ARRAY_SIZE(cmd->recent_retained_bos); ++i)
      assert(cmd->recent_retained_bos[i] == NULL);

   /* After release, a small recording uses inline mode again without zeroing
    * retained_set. */
   hk_cmd_buffer_retain_bo(cmd, &bos[0]);
   assert(cmd->retained_inline_count == 1);
   assert(cmd->retained_set_count == 0);
   hk_cmd_buffer_release_bos(cmd, &dev.dev);
   assert(cmd->retained_inline_count == 0);
   assert(p_atomic_read(&bos[0].refcnt) == 2);

   /* Push descriptor set pool recycling & dirty_size tracking: seed a push
    * set on the cmdbuf, reset it (which recycles into pool.free_push_sets),
    * then verify hk_TrimCommandPool frees cached push sets cleanly. */
   struct hk_push_descriptor_set *push =
      vk_zalloc(&pool.vk.alloc, sizeof(*push), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(push != NULL);
   push->size = 128;
   push->dirty_size = 256;
   memset(push->data, 0xab, 256);
   cmd->g17p_pristine = false;
   cmd->used_gfx = true;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->state.gfx.descriptors.push[0] = push;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(cmd->state.gfx.descriptors.push[0] == NULL);
   assert(pool.num_free_push_sets == 1);
   assert(pool.free_push_sets[0] == push);
   assert(cmd->g17p_pristine);

   hk_TrimCommandPool(hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool), 0);
   assert(pool.num_free_push_sets == 0);

   hk_cmd_buffer_ops.destroy(vk_cmd);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_reset_command_pool_and_pristine_skip(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_pristine = NULL;
   struct vk_command_buffer *vk_recorded = NULL;
   struct vk_command_buffer *vk_secondary = NULL;
   struct vk_command_buffer *vk_freed = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_pristine) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_recorded) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_secondary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_freed) == VK_SUCCESS);

   /* Move vk_freed onto pool's recycled free_command_buffers list to verify
    * VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT trims it cleanly. */
   list_del(&vk_freed->pool_link);
   list_add(&vk_freed->pool_link,
            &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]);

   struct hk_cmd_buffer *pristine =
      container_of(vk_pristine, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *recorded =
      container_of(vk_recorded, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *secondary =
      container_of(vk_secondary, struct hk_cmd_buffer, vk);

   /* 1. Direct hk_cmd_buffer_ops.reset(..., 0) must early-out on an already
    * pristine INITIAL buffer without running the reset/memset body. */
   assert(pristine->g17p_pristine);
   assert(pristine->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   pristine->render_pack.head_epoch = 0x1234;
   hk_cmd_buffer_ops.reset(&pristine->vk, 0);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(pristine->g17p_pristine);

   /* 2. Seed recorded primary buffer with 12 control streams + push set +
    * dirty state, and begin secondary buffer so both sit on pool.dirty_cmds. */
   uint8_t root_buf[4096];
   struct agx_ptr root = { .gpu = 0x200000, .cpu = root_buf };
   uint32_t dummy = 0x12345678;

   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(recorded),
                                &begin_info) == VK_SUCCESS);
   recorded->used_gfx = true;
   recorded->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   recorded->geom_index_count = 42;
   recorded->render_pack.head_epoch = 0x5678;
   for (unsigned i = 0; i < 12; ++i) {
      struct hk_cs *cs = hk_cs_create_at(recorded, (i & 1) != 0, root);
      assert(cs != NULL);
      util_dynarray_append(&cs->render_resources, dummy);
      list_addtail(&cs->node, &recorded->control_streams);
   }
   struct hk_push_descriptor_set *push =
      vk_zalloc(&pool.vk.alloc, sizeof(*push), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(push != NULL);
   recorded->state.gfx.descriptors.push[0] = push;

   VkCommandBufferInheritanceConditionalRenderingInfoEXT sec_cond = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_TRUE,
   };
   VkCommandBufferInheritanceInfo sec_inh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &sec_cond,
   };
   VkCommandBufferBeginInfo sec_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &sec_inh_info,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(secondary),
                                &sec_begin) == VK_SUCCESS);
   assert(list_length(&pool.dirty_cmds) == 2);

   /* 3. hk_ResetCommandPool(dev, pool, 0): skips pristine, resets recorded &
    * secondary, recycles all 12 control streams and push set into pool. */
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(pristine->g17p_pristine);

   assert(recorded->g17p_pristine);
   assert(recorded->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(recorded->geom_index_count == 0);
   assert(recorded->render_pack.head_epoch == 0);
   assert(recorded->state.gfx.descriptors.push[0] == NULL);
   assert(list_is_empty(&recorded->control_streams));
   assert(pool.num_free_cs == 12);
   assert(pool.num_free_push_sets == 1);

   assert(secondary->g17p_pristine);
   assert(secondary->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(secondary->usage_flags == 0);
   assert(!secondary->state.conditional.inherited);
   assert(!list_is_empty(
      &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]));

   /* 4. Second hk_ResetCommandPool(..., 0) skips all pristine buffers and
    * preserves the pool's warm caches. */
   recorded->render_pack.head_epoch = 0xfeed;
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0x1234);
   assert(recorded->render_pack.head_epoch == 0xfeed);
   assert(pool.num_free_cs == 12);
   assert(pool.num_free_push_sets == 1);

   /* 5. Re-record recorded buffer with 4 recycled streams, then reset with
    * VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT: resets buffers AND releases
    * all cached CS, push sets, and recycled free command buffers. */
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(recorded),
                                &begin_info) == VK_SUCCESS);
   recorded->used_gfx = true;
   recorded->vk.state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   for (unsigned i = 0; i < 4; ++i) {
      struct hk_cs *cs = hk_cs_create_at(recorded, false, root);
      assert(cs != NULL);
      list_addtail(&cs->node, &recorded->control_streams);
   }
   assert(pool.num_free_cs == 8);

   assert(hk_ResetCommandPool(
             hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool),
             VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
   assert(pristine->render_pack.head_epoch == 0);
   assert(pristine->g17p_pristine);
   assert(recorded->render_pack.head_epoch == 0);
   assert(recorded->g17p_pristine);
   assert(recorded->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(list_is_empty(&recorded->control_streams));
   assert(pool.num_free_cs == 0);
   assert(list_is_empty(&pool.free_cs));
   assert(pool.num_free_push_sets == 0);
   assert(list_is_empty(
      &pool.vk.free_command_buffers[VK_COMMAND_BUFFER_LEVEL_PRIMARY]));

   hk_cmd_buffer_ops.destroy(vk_secondary);
   hk_cmd_buffer_ops.destroy(vk_recorded);
   hk_cmd_buffer_ops.destroy(vk_pristine);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_cmd_pending_pooling(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_queue queue;
   memset(&queue, 0, sizeof(queue));
   list_inithead(&queue.cmd_pending);

   struct agx_bo bo1 = { .refcnt = 2 };
   struct agx_bo bo2 = { .refcnt = 2 };
   struct agx_bo *extras[2] = { &bo1, &bo2 };

   /* First single-chunk pending record allocates ONCE (single allocation, not
    * two), creates 1 syncobj, and returns both record + syncobj to pools when
    * ended with attempted == 0. */
   alloc_count = 0;
   free_count = 0;
   fake_syncobj_creates = 0;
   fake_syncobj_destroys = 0;

   struct hk_cmd_pending *p1 = NULL;
   assert(hk_cmd_pending_begin(&dev, 1, extras, 2, &queue, NULL, NULL, true,
                               &p1) == VK_SUCCESS);
   assert(p1 != NULL);
   assert(alloc_count == 1);
   assert(fake_syncobj_creates == 1);
   assert(p_atomic_read(&bo1.refcnt) == 3);
   assert(p_atomic_read(&bo2.refcnt) == 3);

   hk_cmd_pending_end(&dev, p1, &queue, VK_SUCCESS);
   assert(p_atomic_read(&bo1.refcnt) == 2);
   assert(p_atomic_read(&bo2.refcnt) == 2);
   assert(dev.cmd_pending_free_count == 1);
   assert(dev.cmd_syncobj_count == 1);
   assert(free_count == 0);

   /* Second single-chunk pending record reuses BOTH the pooled record AND the
    * recycled syncobj -> ZERO heap allocations and ZERO drmSyncobjCreate calls. */
   struct hk_cmd_pending *p2 = NULL;
   assert(hk_cmd_pending_begin(&dev, 1, extras, 2, &queue, NULL, NULL, true,
                               &p2) == VK_SUCCESS);
   assert(p2 == p1);
   assert(alloc_count == 1);
   assert(fake_syncobj_creates == 1);
   assert(dev.cmd_pending_free_count == 0);
   assert(dev.cmd_syncobj_count == 0);
   hk_cmd_pending_end(&dev, p2, &queue, VK_SUCCESS);
   assert(dev.cmd_pending_free_count == 1);
   assert(dev.cmd_syncobj_count == 1);

   /* Multi-chunk / >4 BO record allocates ONCE (single combined slab) and
    * frees directly on release without polluting cmd_pending_free. */
   struct agx_bo *many[6] = { &bo1, &bo2, &bo1, &bo2, &bo1, &bo2 };
   unsigned allocs_before = alloc_count;
   unsigned frees_before = free_count;
   struct hk_cmd_pending *p3 = NULL;
   assert(hk_cmd_pending_begin(&dev, 3, many, 6, &queue, NULL, NULL, true,
                               &p3) == VK_SUCCESS);
   assert(p3 != NULL);
   assert(alloc_count == allocs_before + 1);
   hk_cmd_pending_end(&dev, p3, &queue, VK_SUCCESS);
   assert(free_count == frees_before + 1);
   assert(dev.cmd_pending_free_count == 1);

   /* Teardown frees the pooled record and all cached syncobjs cleanly. */
   finish_mock_device(&dev);
   assert(dev.cmd_pending_free_count == 0);
   assert(dev.cmd_syncobj_count == 0);
   assert(free_count == alloc_count);
   assert(fake_syncobj_destroys == fake_syncobj_creates);
}

static bool
image_compresses(enum agx_chip chip, const VkImageCreateInfo *info)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, chip, false);

   VkImage handle = VK_NULL_HANDLE;
   VkResult res = hk_CreateImage(hk_device_to_handle(&dev), info, NULL, &handle);
   assert(res == VK_SUCCESS);
   VK_FROM_HANDLE(hk_image, img, handle);
   const bool compressed = img->planes[0].layout.compressed;
   hk_DestroyImage(hk_device_to_handle(&dev), handle, NULL);
   finish_mock_device(&dev);
   return compressed;
}

static void
test_compression_admission(void)
{
   /* 1. Format-class-exhaustive mutable helper. */
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_UNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_SNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R8_SINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_SFLOAT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_R32G32B32A32_SINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D16_UNORM));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D32_SFLOAT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_D32_SFLOAT_S8_UINT));
   assert(hk_format_mutable_class_always_compatible(VK_FORMAT_S8_UINT));

   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R8G8B8A8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_B8G8R8A8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16G16_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R32_SFLOAT));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16G16B16A16_SFLOAT));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R8G8_UNORM));
   assert(!hk_format_mutable_class_always_compatible(VK_FORMAT_R16_UNORM));

   /* 2. Mutable images without a format list compress across ALL generations
    * when their entire Vulkan compatibility class shares one AIL layout. */
   static const enum agx_chip all_gens[] = {
      AGX_CHIP_G14G, AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
   };
   for (unsigned g = 0; g < ARRAY_SIZE(all_gens); ++g) {
      VkImageCreateInfo r8 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8_UNORM,
         .extent = { 256, 256, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      assert(image_compresses(all_gens[g], &r8));

      VkImageCreateInfo rgba32 = r8;
      rgba32.format = VK_FORMAT_R32G32B32A32_SFLOAT;
      assert(image_compresses(all_gens[g], &rgba32));

      VkImageCreateInfo depth = r8;
      depth.format = VK_FORMAT_D32_SFLOAT;
      depth.usage =
         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      assert(image_compresses(all_gens[g], &depth));

      /* Multi-layout 32-bit class without format list stays plain. */
      VkImageCreateInfo rgba8 = r8;
      rgba8.format = VK_FORMAT_R8G8B8A8_UNORM;
      assert(!image_compresses(all_gens[g], &rgba8));
   }

   /* 3. M5 storage compression admits newly enabled 4-byte non-atomic formats,
    * TRANSIENT_ATTACHMENT_BIT, and mutable class-exhaustive formats without a
    * format list, while keeping storage-only R8 uncompressed. */
   static const VkFormat m5_storage_fmts[] = {
      VK_FORMAT_R8G8B8A8_SRGB,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_A8B8G8R8_UNORM_PACK32,
      VK_FORMAT_A8B8G8R8_SNORM_PACK32,
      VK_FORMAT_A8B8G8R8_UINT_PACK32,
      VK_FORMAT_A8B8G8R8_SINT_PACK32,
      VK_FORMAT_A8B8G8R8_SRGB_PACK32,
      VK_FORMAT_A2B10G10R10_UNORM_PACK32,
      VK_FORMAT_A2B10G10R10_UINT_PACK32,
      VK_FORMAT_A2R10G10B10_UNORM_PACK32,
   };
   for (unsigned f = 0; f < ARRAY_SIZE(m5_storage_fmts); ++f) {
      VkImageCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .flags = VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = m5_storage_fmts[f],
         .extent = { 1280, 720, 1 },
         .mipLevels = 1,
         .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT,
      };
      assert(image_compresses(AGX_CHIP_G17S, &info));
      /* Native HAL200 (G15/G16/G17P) keeps storage images plain. */
      assert(!image_compresses(AGX_CHIP_G17P, &info));
   }

   /* M5 mutable R8 (RT+storage) and RGBA32F (storage) without format list. */
   VkImageCreateInfo m5_r8_rt_uav = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_ALIAS_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8_UNORM,
      .extent = { 512, 512, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(image_compresses(AGX_CHIP_G17S, &m5_r8_rt_uav));

   /* Storage-only R8 remains uncompressed on M5. */
   VkImageCreateInfo m5_r8_uav_only = m5_r8_rt_uav;
   m5_r8_uav_only.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   assert(!image_compresses(AGX_CHIP_G17S, &m5_r8_uav_only));

   /* 4. M5 MSAA compression accepts zero-handle external memory info in pNext
    * (matching host-image-copy queries) while still rejecting real exports. */
   VkExternalMemoryImageCreateInfo ext0 = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = 0,
   };
   VkImageCreateInfo msaa = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &ext0,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 1920, 1080, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_4_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
   };
   assert(hk_m5_msaa_color_compression_eligible(AGX_CHIP_G17S, 0, &msaa));
   ext0.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
   assert(!hk_m5_msaa_color_compression_eligible(AGX_CHIP_G17S, 0, &msaa));

   /* 5. Interchange format list ignores VK_FORMAT_UNDEFINED entries. */
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   const VkFormat ix_views[] = {
      VK_FORMAT_UNDEFINED,
      VK_FORMAT_B8G8R8A8_SRGB,
      VK_FORMAT_B8G8R8A8_UNORM,
   };
   VkImageFormatListCreateInfo ix_list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      .viewFormatCount = ARRAY_SIZE(ix_views),
      .pViewFormats = ix_views,
   };
   VkPhysicalDeviceImageDrmFormatModifierInfoEXT ix_mod = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .pNext = &ix_list,
      .drmFormatModifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VkPhysicalDeviceImageFormatInfo2 ix_info = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .pNext = &ix_mod,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
   };
   VkImageFormatProperties2 ix_props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   assert(hk_GetPhysicalDeviceImageFormatProperties2(
             hk_physical_device_to_handle(&pdev), &ix_info, &ix_props) ==
          VK_SUCCESS);
   finish_mock_device(&dev);
}

static void
test_partial_reset_and_cs_create_poisoning(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17S, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_cmd = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_cmd) == VK_SUCCESS);
   struct hk_cmd_buffer *cmd = container_of(vk_cmd, struct hk_cmd_buffer, vk);

   /* 1. hk_sync_reset() zeroes prefix & counts without zeroing tail arrays. */
   memset(&cmd->sync, 0xaa, sizeof(cmd->sync));
   hk_sync_reset(cmd);
   assert(cmd->sync.next_seq == 0);
   assert(cmd->sync.stamp_copy_count == 0);
   assert(cmd->sync.pass_fp_count == 0);
   assert(cmd->sync.xfer_write_count == 0);
   assert(((const uint8_t *)&cmd->sync.stamp_copies[0])[0] == 0xaa);
   assert(((const uint8_t *)&cmd->sync.pass_fp[0])[0] == 0xaa);
   assert(((const uint8_t *)&cmd->sync.xfer_writes[0])[0] == 0xaa);

   /* 2. hk_render_pack_reset() zeroes prefix & guards, leaves tail untouched. */
   memset(&cmd->render_pack, 0xbb, sizeof(cmd->render_pack));
   hk_render_pack_reset(&cmd->render_pack);
   assert(!cmd->render_pack.head);
   assert(!cmd->render_pack.tail);
   assert(!cmd->render_pack.empty_resume);
   assert(!cmd->render_pack.empty_suspend);
   assert(cmd->render_pack.transition_count == 0);
   assert(((const uint8_t *)&cmd->render_pack.head_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.tail_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.empty_pass)[0] == 0xbb);
   assert(((const uint8_t *)&cmd->render_pack.transitions[0])[0] == 0xbb);

   /* 3. hk_drm_attachment_set_init() + can_add() ignore poisoned tail slots. */
   struct hk_drm_attachment_set att;
   memset(&att, 0xcc, sizeof(att));
   hk_drm_attachment_set_init(&att);
   assert(att.count == 0 && att.complete);
   assert(((const uint8_t *)&att.list[0])[0] == 0xcc);
   assert(hk_drm_attachment_set_add(&att, 0x10000, 0x1000));
   assert(att.count == 1 && att.list[0].pointer == 0x10000);
   const struct drm_asahi_attachment extra = { .pointer = 0x20000, .size = 0x1000 };
   assert(hk_drm_attachment_set_can_add(&att, &extra, 1, 2));
   assert(!hk_drm_attachment_set_can_add(&att, &extra, 1, 1));

   /* 4. hk_cmd_buffer reset skips guarded caches, dynbuf_ranges, deferred_clear,
    * pending_msaa_resolve body, and unused state.cs while clearing guards. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->used_gfx = true;
   cmd->state.gfx.root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x1234;
   cmd->state.gfx.fs_root_fragment_snapshot_cpu =
      (const struct hk_root_descriptor_table *)(uintptr_t)0x5678;
   memset(&cmd->state.gfx.root_fragment_snapshot, 0x55,
          sizeof(cmd->state.gfx.root_fragment_snapshot));
   cmd->state.gfx.vb_format_memo[0].vk_format = VK_FORMAT_R32G32B32A32_SFLOAT;
   cmd->state.gfx.vb_format_memo[0].interchange_align = 16;
   cmd->state.gfx.g17p_bind_tail.valid = true;
   cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid = true;
   cmd->state.gfx.g17p_bind_tail_memo.valid = true;
   cmd->state.gfx.g17p_bind_tail_memo.viewport_valid = true;
   cmd->state.gfx.g17p_vdm_update_memo.valid = true;
   cmd->state.gfx.fast_link_vs.valid = true;
   cmd->state.gfx.fast_link_fs.valid = true;
   cmd->state.gfx.fast_link_fs.color_written = 0x3;
   cmd->state.gfx.fast_link_fs.app_color_written = 0x1;
   memset(&cmd->state.gfx.direct_draw_fast.dynbuf_ranges, 0x66,
          sizeof(cmd->state.gfx.direct_draw_fast.dynbuf_ranges));
   cmd->state.gfx.direct_draw_fast.dyn_generation = 0x12345678ull;
   cmd->state.gfx.direct_draw_fast.dynbuf_range_count = 3;
   cmd->state.gfx.direct_draw_fast.valid = true;
   cmd->state.gfx.direct_draw_fast.unsupported_linked_vs =
      (const struct hk_linked_shader *)(uintptr_t)0x9999;
   cmd->state.gfx._dynamic_vi.bindings[0].stride = 0x44;
   cmd->state.gfx._dynamic_sl.grid_size.width = 4;
   cmd->state.deferred_clear_count = 2;
   memset(&cmd->state.deferred_clear, 0x77, sizeof(cmd->state.deferred_clear));
   cmd->state.pending_msaa_resolve.cs = (struct hk_cs *)(uintptr_t)0x100;
   cmd->state.pending_msaa_resolve.src_mip_level = 7;
   cmd->state.cs.cdm_barrier_pending = true;
   cmd->state.cs.cdm_barrier_full_needed = true;
   cmd->state.cs.cdm_stream_has_images = true;
   cmd->state.cs.descriptors.generation = 42; /* untouched when !used_cs */
   cmd->used_cs = false;

   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_gfx);
   assert(cmd->state.gfx.root_fragment_snapshot_cpu == NULL);
   assert(cmd->state.gfx.fs_root_fragment_snapshot_cpu == NULL);
   assert(cmd->state.gfx.root_fragment_snapshot.bytes[0] == 0x55);
   assert(cmd->state.gfx.vb_format_memo[0].vk_format ==
          VK_FORMAT_R32G32B32A32_SFLOAT);
   assert(cmd->state.gfx.vb_format_memo[0].interchange_align == 16);
   assert(!cmd->state.gfx.g17p_bind_tail.valid);
   assert(!cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid);
   assert(!cmd->state.gfx.g17p_bind_tail_memo.valid);
   assert(!cmd->state.gfx.g17p_bind_tail_memo.viewport_valid);
   assert(!cmd->state.gfx.g17p_vdm_update_memo.valid);
   assert(!cmd->state.gfx.fast_link_vs.valid);
   assert(!cmd->state.gfx.fast_link_fs.valid);
   assert(cmd->state.gfx.fast_link_fs.color_written == 0);
   assert(cmd->state.gfx.fast_link_fs.app_color_written == 0);
   assert(!cmd->state.gfx.direct_draw_fast.valid);
   assert(cmd->state.gfx.direct_draw_fast.unsupported_linked_vs == NULL);
   assert(cmd->state.gfx.direct_draw_fast.dyn_generation == 0x12345678ull);
   assert(cmd->state.gfx.direct_draw_fast.dynbuf_range_count == 3);
   assert(((const uint8_t *)&cmd->state.gfx.direct_draw_fast.dynbuf_ranges)[0] ==
          0x66);
   /* Unused _dynamic_vi / _dynamic_sl storage is not redundantly zeroed. */
   assert(cmd->state.gfx._dynamic_vi.bindings[0].stride == 0x44);
   assert(cmd->state.gfx._dynamic_sl.grid_size.width == 4);
   assert(cmd->state.deferred_clear_count == 0);
   assert(((const uint8_t *)&cmd->state.deferred_clear[0])[0] == 0x77);
   assert(cmd->state.pending_msaa_resolve.cs == NULL);
   assert(cmd->state.pending_msaa_resolve.src_mip_level == 7);
   assert(!cmd->state.cs.cdm_barrier_pending);
   assert(!cmd->state.cs.cdm_barrier_full_needed);
   assert(!cmd->state.cs.cdm_stream_has_images);
   assert(cmd->state.cs.descriptors.generation == 42);

   /* When dynamic VI or sample locations were active, reset clears them. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   BITSET_SET(vk_cmd->dynamic_graphics_state.set, MESA_VK_DYNAMIC_VI);
   BITSET_SET(vk_cmd->dynamic_graphics_state.set,
              MESA_VK_DYNAMIC_MS_SAMPLE_LOCATIONS);
   cmd->state.gfx._dynamic_vi.bindings_valid = 1;
   cmd->state.gfx._dynamic_vi.bindings[0].stride = 32;
   cmd->state.gfx._dynamic_sl.per_pixel = 4;
   cmd->state.gfx._dynamic_sl.grid_size.width = 2;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(cmd->state.gfx._dynamic_vi.bindings_valid == 0);
   assert(cmd->state.gfx._dynamic_vi.bindings[0].stride == 0);
   assert(cmd->state.gfx._dynamic_sl.per_pixel == 0);
   assert(cmd->state.gfx._dynamic_sl.grid_size.width == 0);

   /* vk_dynamic_graphics_state_copy() disjoint and overlapping paths. */
   struct vk_dynamic_graphics_state src;
   vk_dynamic_graphics_state_init(&src);
   struct vk_vertex_input_state src_vi = { 0 };
   struct vk_sample_locations_state src_sl = { 0 };
   src.vi = &src_vi;
   src.ms.sample_locations = &src_sl;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   src.ia.primitive_topology = MESA_PRIM_TRIANGLE_STRIP;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_RS_CULL_MODE);
   src.rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
   src.vp.viewport_count = 1;
   BITSET_SET(src.set, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   src.vp.viewports[0] = (VkViewport){ .width = 1280.0f, .height = 720.0f, .maxDepth = 1.0f };
   src.vertex_input_robustness = 1;

   struct vk_dynamic_graphics_state *dst = &vk_cmd->dynamic_graphics_state;
   assert(dst->generation == 0);
   /* Empty src is a no-op. */
   struct vk_dynamic_graphics_state empty;
   vk_dynamic_graphics_state_init(&empty);
   vk_dynamic_graphics_state_copy(dst, &empty);
   assert(dst->generation == 0 && BITSET_IS_EMPTY(dst->set));

   /* Disjoint copy (first pipeline bind after reset). */
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 1);
   assert(dst->ia.primitive_topology == MESA_PRIM_TRIANGLE_STRIP);
   assert(dst->rs.cull_mode == VK_CULL_MODE_BACK_BIT);
   assert(dst->vp.viewport_count == 1 && dst->vp.viewports[0].width == 1280.0f);
   assert(dst->vertex_input_robustness == 1);
   assert(BITSET_TEST(dst->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS));

   /* Overlapping identical copy must not bump generation or dirty bits. */
   vk_dynamic_graphics_state_clear_dirty(dst);
   BITSET_ZERO(dst->changed_since_pipeline_bind);
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 1);
   assert(BITSET_IS_EMPTY(dst->dirty));
   assert(BITSET_IS_EMPTY(dst->changed_since_pipeline_bind));

   /* Overlapping delta copy marks only changed fields dirty and bumps generation once. */
   src.rs.cull_mode = VK_CULL_MODE_FRONT_BIT;
   src.vp.viewports[0].width = 1920.0f;
   vk_dynamic_graphics_state_copy(dst, &src);
   assert(dst->generation == 2);
   assert(dst->rs.cull_mode == VK_CULL_MODE_FRONT_BIT);
   assert(dst->vp.viewports[0].width == 1920.0f);
   assert(!BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_RS_CULL_MODE));
   assert(BITSET_TEST(dst->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS));
   assert(BITSET_TEST(dst->changed_since_pipeline_bind, MESA_VK_DYNAMIC_RS_CULL_MODE));
   assert(BITSET_TEST(dst->changed_since_pipeline_bind, MESA_VK_DYNAMIC_VP_VIEWPORTS));
   /* Clean up dynamic state back to defaults before subsequent subtests. */
   vk_dynamic_graphics_state_clear(dst);
   assert(dst->generation == 0 && BITSET_IS_EMPTY(dst->set));

   /* When used_cs is true, reset clears state.cs and clears used_cs, while
    * leaving state.gfx completely untouched when !used_gfx. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   cmd->used_cs = true;
   cmd->used_gfx = false;
   cmd->state.gfx.descriptors.generation = 99; /* untouched when !used_gfx */
   cmd->state.gfx.dirty = HK_DIRTY_VB;         /* untouched when !used_gfx */
   cmd->state.cs.shader = (struct hk_api_shader *)(uintptr_t)0x200;
   cmd->state.cs.descriptors.root.cs.group_count_addr = 0xdeadbeefull;
   cmd->state.cs.descriptors.dynamic_buffer_end = 2;
   cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr = 0x1000;
   cmd->state.cs.descriptors.root.dynamic_buffers[1].base_addr = 0x2000;
   cmd->state.cs.descriptors.root.dynamic_buffers[2].base_addr = 0x3000; /* sentinel beyond end */
   cmd->state.cs.descriptors.root.push[0] = 0xab; /* sentinel when push_written_dwords == 0 */
   cmd->state.cs.descriptors.push_written_dwords = 0;
   /* Sentinel in unused root.draw union tail past root.cs. */
   const size_t cs_end_off =
      offsetof(struct hk_root_descriptor_table, cs) +
      sizeof(cmd->state.cs.descriptors.root.cs);
   const size_t push_off = offsetof(struct hk_root_descriptor_table, push);
   assert(cs_end_off < push_off);
   ((uint8_t *)&cmd->state.cs.descriptors.root)[cs_end_off] = 0xcd;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_cs);
   assert(!cmd->used_gfx);
   assert(cmd->state.cs.shader == NULL);
   assert(cmd->state.cs.descriptors.generation == 0);
   assert(cmd->state.cs.descriptors.root.cs.group_count_addr == 0);
   assert(cmd->state.cs.descriptors.dynamic_buffer_end == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[0].base_addr == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[1].base_addr == 0);
   assert(cmd->state.cs.descriptors.root.dynamic_buffers[2].base_addr == 0x3000);
   assert(cmd->state.cs.descriptors.root.push[0] == 0xab);
   assert(((uint8_t *)&cmd->state.cs.descriptors.root)[cs_end_off] == 0xcd);
   assert(cmd->state.gfx.descriptors.generation == 99);
   assert(cmd->state.gfx.dirty == HK_DIRTY_VB);
   /* Clean up sentinels before subsequent subtests. */
   memset(&cmd->state.cs.descriptors, 0, sizeof(cmd->state.cs.descriptors));
   memset(&cmd->state.gfx.descriptors, 0, sizeof(cmd->state.gfx.descriptors));
   cmd->state.gfx.dirty = 0;

   /* hk_cmd_mark_gfx_used() marks graphics state dirty on first touch only. */
   cmd->used_gfx = false;
   vk_dynamic_graphics_state_clear_dirty(dst);
   hk_cmd_mark_gfx_used(cmd);
   assert(cmd->used_gfx);
   assert(cmd->state.gfx.dirty == ~0u);
   assert(cmd->state.gfx.shaders_dirty == ~0u);
   assert(cmd->state.gfx.linked_dirty == ~0u);
   assert(hk_root_dirty(&cmd->state.gfx.descriptors));
   assert(!BITSET_IS_EMPTY(dst->dirty));
   /* Repeat call is a no-op and preserves cleared dirty masks. */
   cmd->state.gfx.dirty = 0;
   vk_dynamic_graphics_state_clear_dirty(dst);
   hk_cmd_mark_gfx_used(cmd);
   assert(cmd->state.gfx.dirty == 0);
   assert(BITSET_IS_EMPTY(dst->dirty));

   /* hk_descriptor_state_reset() byte-identical equivalence to full memset
    * across compute-only and graphics, with/without push and dynamic buffers. */
   for (unsigned mode = 0; mode < 2; ++mode) {
      const bool compute_only = mode == 0;
      for (unsigned has_push = 0; has_push < 2; ++has_push) {
         for (unsigned dyn_end = 0; dyn_end <= 3; dyn_end += 3) {
            struct hk_descriptor_state d = { 0 };
            struct hk_descriptor_state zero = { 0 };
            d.root_change.dirty_mask = 0xff;
            d.generation = 7;
            d.non_push_generation = 5;
            d.non_dynbuf_generation = 3;
            d.root.root_desc_addr = 0x10000;
            d.root.sets[0] = 0x20000;
            if (compute_only) {
               d.root.cs.constant_data_addr = 0x30000;
               d.root.cs.trace_rays_addr = 0x40000;
            } else {
               d.root.draw.view_index = 2;
               d.root.draw.attrib_base[AGX_MAX_VBUFS - 1] = 0x50000;
            }
            if (has_push) {
               memset(d.root.push, 0x7e, sizeof(d.root.push));
               d.push_written_dwords = 1;
            }
            for (unsigned i = 0; i < dyn_end; ++i) {
               d.root.dynamic_buffers[i].base_addr = 0x60000 + i * 0x100;
               d.root.dynamic_buffers[i].size = 256;
            }
            d.dynamic_buffer_end = dyn_end;
            d.root.set_dynamic_buffer_start[0] = dyn_end;
            d.root.printf_buffer_address = 0x70000;
            d.uploaded_root_generation = 7;
            d.sets_dirty = 1;
            hk_descriptor_state_reset(&d, compute_only);
            assert(memcmp(&d, &zero, sizeof(d)) == 0);
         }
      }
   }
   /* Reset back to pristine before test 5. */
   cmd->g17p_pristine = false;
   vk_cmd->state = MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE;
   hk_cmd_buffer_ops.reset(vk_cmd, 0);
   assert(!cmd->used_gfx);

   /* 5. hk_cs_create_at() on recycled poisoned hk_cs zeroes only [0..tib) for
    * CDM and [0..m5_ppp_emitted) for VDM, preserving warm dynarrays. */
   uint8_t root_buf[4096];
   struct agx_ptr root = { .cpu = root_buf, .gpu = 0x80000000ull };
   struct hk_cs *cs = hk_cs_create_at(cmd, false, root);
   assert(cs != NULL);
   uint32_t dummy = 1;
   util_dynarray_append(&cs->render_resources, dummy);
   util_dynarray_append(&cs->compute_resources, dummy);
   void *rr_data = cs->render_resources.data;
   void *cr_data = cs->compute_resources.data;
   hk_cs_recycle(&pool, cs);
   assert(pool.num_free_cs == 1);

   /* Poison sections 1..3 of the pooled hk_cs (leave node + section 4 intact). */
   memset((uint8_t *)cs + sizeof(cs->node), 0xdd,
          offsetof(struct hk_cs, compute_resources) - sizeof(cs->node));

   /* Compute reuse: zeroes section 1, preserves sections 2, 3, and 4. */
   struct hk_cs *cdm = hk_cs_create_at(cmd, true, root);
   assert(cdm == cs);
   assert(cdm->type == HK_CS_CDM);
   assert(!cdm->m5_ppp_emitted_valid);
   assert(!cdm->render_pack_has_full_programs);
   assert(cdm->oq_pending_count == 0);
   assert(cdm->m5_render_resources_last_size == 0);
   assert(cdm->compute_attachments.count == 0 &&
          !cdm->compute_attachments.complete);
   assert(cdm->fragment_attachments.count == 0 &&
          !cdm->fragment_attachments.complete);
   assert(((const uint8_t *)&cdm->tib)[0] == 0xdd);
   assert(((const uint8_t *)&cdm->m5_ppp_emitted)[0] == 0xdd);
   assert(cdm->render_resources.data == rr_data &&
          cdm->render_resources.size == 0);
   assert(cdm->compute_resources.data == cr_data &&
          cdm->compute_resources.size == 0);

   /* Recycle, poison again, and reuse for graphics: zeroes sections 1 + 2,
    * preserves sections 3 and 4. */
   hk_cs_recycle(&pool, cdm);
   memset((uint8_t *)cs + sizeof(cs->node), 0xee,
          offsetof(struct hk_cs, compute_resources) - sizeof(cs->node));
   struct hk_cs *vdm = hk_cs_create_at(cmd, false, root);
   assert(vdm == cs);
   assert(vdm->type == HK_CS_VDM);
   assert(!vdm->m5_ppp_emitted_valid);
   assert(vdm->area_x1 == 0 && !vdm->restart_index_set);
   assert(!vdm->g17p_bind_tail.valid);
   assert(((const uint8_t *)&vdm->tib)[0] == 0);
   assert(((const uint8_t *)&vdm->m5_ppp_emitted)[0] == 0xee);
   assert(vdm->compute_attachments.count == 0 &&
          !vdm->compute_attachments.complete);
   assert(vdm->fragment_attachments.count == 0 &&
          !vdm->fragment_attachments.complete);
   assert(vdm->render_resources.data == rr_data &&
          vdm->render_resources.size == 0);
   hk_cs_destroy(vdm);

   hk_cmd_buffer_ops.destroy(vk_cmd);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static unsigned secondary_replay_calls;
static bool secondary_replay_cond_active[4];
static uint64_t secondary_replay_cond_addr[4];
static float secondary_replay_line_width[4];

static VKAPI_ATTR void VKAPI_CALL
mock_replay_cmd_set_line_width(VkCommandBuffer commandBuffer, float lineWidth)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   assert(secondary_replay_calls < ARRAY_SIZE(secondary_replay_cond_active));
   secondary_replay_cond_active[secondary_replay_calls] =
      cmd->state.conditional.active;
   secondary_replay_cond_addr[secondary_replay_calls] =
      cmd->state.conditional.address;
   secondary_replay_line_width[secondary_replay_calls] = lineWidth;
   secondary_replay_calls++;
}

static void
test_secondary_cmd_buffer_lifecycle(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);
   dev.cmd_dispatch.CmdSetLineWidth = mock_replay_cmd_set_line_width;
   dev.vk.command_dispatch_table = &dev.cmd_dispatch;

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_primary = NULL;
   struct vk_command_buffer *vk_sec_inh = NULL;
   struct vk_command_buffer *vk_sec_noinh = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_primary) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec_inh) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec_noinh) == VK_SUCCESS);

   struct hk_cmd_buffer *primary =
      container_of(vk_primary, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec_inh =
      container_of(vk_sec_inh, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec_noinh =
      container_of(vk_sec_noinh, struct hk_cmd_buffer, vk);

   /* Secondary with RENDER_PASS_CONTINUE_BIT + dynamic rendering inheritance +
    * conditional rendering inheritance must NOT materialize gfx/BO/stream state. */
   VkFormat color_fmt = VK_FORMAT_B8G8R8A8_UNORM;
   VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_TRUE,
   };
   VkCommandBufferInheritanceRenderingInfo render_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .pNext = &cond_inh,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &color_fmt,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkCommandBufferInheritanceInfo inh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &render_inh,
   };
   VkCommandBufferBeginInfo begin_inh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT |
               VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      .pInheritanceInfo = &inh_info,
   };

   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec_inh),
                                &begin_inh) == VK_SUCCESS);
   assert(!sec_inh->g17p_pristine);
   assert(sec_inh->usage_flags == begin_inh.flags);
   assert(sec_inh->state.conditional.inherited);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));
   assert(list_is_empty(&sec_inh->uploader.usc.bos));
   assert(list_is_empty(&sec_inh->uploader.root.bos));
   assert(list_is_empty(&sec_inh->vdm_allocations));
   assert(sec_inh->current_cs.gfx == NULL);

   vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec_inh), 2.5f);
   assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(sec_inh)) == VK_SUCCESS);
   assert(sec_inh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_EXECUTABLE);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));
   assert(sec_inh->state.conditional.inherited);

   /* Second secondary without conditional inheritance. */
   VkCommandBufferInheritanceConditionalRenderingInfoEXT cond_noinh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT,
      .conditionalRenderingEnable = VK_FALSE,
   };
   VkCommandBufferInheritanceRenderingInfo render_noinh = render_inh;
   render_noinh.pNext = &cond_noinh;
   VkCommandBufferInheritanceInfo noinh_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &render_noinh,
   };
   VkCommandBufferBeginInfo begin_noinh = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &noinh_info,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec_noinh),
                                &begin_noinh) == VK_SUCCESS);
   assert(!sec_noinh->state.conditional.inherited);
   assert(!sec_noinh->used_gfx);
   vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec_noinh), 4.0f);
   assert(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(sec_noinh)) == VK_SUCCESS);

   /* Execute both into primary with active conditional rendering. */
   VkCommandBufferBeginInfo primary_begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(primary),
                                &primary_begin) == VK_SUCCESS);
   primary->state.conditional.active = true;
   primary->state.conditional.address = 0xdeadbeef00ULL;
   primary->state.conditional.inverted = false;

   secondary_replay_calls = 0;
   VkCommandBuffer secs[2] = {
      hk_cmd_buffer_to_handle(sec_inh),
      hk_cmd_buffer_to_handle(sec_noinh),
   };
   hk_CmdExecuteCommands(hk_cmd_buffer_to_handle(primary), 2, secs);
   assert(secondary_replay_calls == 2);
   assert(secondary_replay_cond_active[0]);
   assert(secondary_replay_cond_addr[0] == 0xdeadbeef00ULL);
   assert(secondary_replay_line_width[0] == 2.5f);
   assert(!secondary_replay_cond_active[1]);
   assert(secondary_replay_line_width[1] == 4.0f);
   assert(primary->state.conditional.active);
   assert(primary->state.conditional.address == 0xdeadbeef00ULL);

   /* Reset secondary via ops.reset and verify pristine + cleared state. */
   hk_cmd_buffer_ops.reset(&sec_inh->vk, 0);
   assert(sec_inh->g17p_pristine);
   assert(sec_inh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(sec_inh->usage_flags == 0);
   assert(!sec_inh->state.conditional.inherited);
   assert(!sec_inh->used_gfx && !sec_inh->used_cs && !sec_inh->used_rt);
   assert(list_is_empty(&sec_inh->control_streams));
   assert(list_is_empty(&sec_inh->uploader.main.bos));

   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(sec_noinh->g17p_pristine);
   assert(sec_noinh->vk.state == MESA_VK_COMMAND_BUFFER_STATE_INITIAL);
   assert(sec_noinh->usage_flags == 0);

   hk_cmd_buffer_ops.destroy(vk_sec_noinh);
   hk_cmd_buffer_ops.destroy(vk_sec_inh);
   hk_cmd_buffer_ops.destroy(vk_primary);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

static void
test_dirty_cmds_pool_reset_and_destroy(void)
{
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   init_mock_device(&inst, &pdev, &dev, AGX_CHIP_G17P, false);

   struct hk_cmd_pool pool;
   init_mock_pool(&pool, &dev);
   vk_object_base_init(&dev.vk, &pool.vk.base, VK_OBJECT_TYPE_COMMAND_POOL);
   list_inithead(&pool.vk.command_buffers);
   list_inithead(&pool.vk.free_command_buffers[0]);
   list_inithead(&pool.vk.free_command_buffers[1]);

   struct vk_command_buffer *vk_pristine[8];
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                      &vk_pristine[i]) == VK_SUCCESS);
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      p->render_pack.head_epoch = 0x7000 + i;
      assert(!list_is_linked(&p->dirty_link));
   }

   struct vk_command_buffer *vk_dirty_keep = NULL;
   struct vk_command_buffer *vk_dirty_destroy = NULL;
   struct vk_command_buffer *vk_sec = NULL;
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_dirty_keep) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                   &vk_dirty_destroy) == VK_SUCCESS);
   assert(hk_cmd_buffer_ops.create(&pool.vk, VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                                   &vk_sec) == VK_SUCCESS);

   struct hk_cmd_buffer *dirty_keep =
      container_of(vk_dirty_keep, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *dirty_destroy =
      container_of(vk_dirty_destroy, struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *sec = container_of(vk_sec, struct hk_cmd_buffer, vk);

   linear_ctx *orig_sec_ctx = sec->vk.cmd_queue.ctx;
   assert(orig_sec_ctx != NULL);

   VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(dirty_keep),
                                &begin_info) == VK_SUCCESS);
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(dirty_destroy),
                                &begin_info) == VK_SUCCESS);
   assert(hk_BeginCommandBuffer(hk_cmd_buffer_to_handle(sec),
                                &begin_info) == VK_SUCCESS);
   assert(list_length(&pool.dirty_cmds) == 3);

   /* Populate launch and combined sampler valid bitmasks on dirty_keep. */
   dirty_keep->used_gfx = true;
   dirty_keep->g17p_gfx_caches_used = true;
   hk_g17p_launch_slot_set_valid(&dirty_keep->state.gfx, 0, 3, true);
   hk_g17p_launch_slot_set_valid(&dirty_keep->state.gfx, 1, 29, true);
   hk_g17p_combined_sampler_set_valid(&dirty_keep->state.gfx, 17, true);
   assert(hk_g17p_launch_slot_valid(&dirty_keep->state.gfx, 0, 3));
   assert(hk_g17p_launch_slot_valid(&dirty_keep->state.gfx, 1, 29));
   assert(hk_g17p_combined_sampler_valid(&dirty_keep->state.gfx, 17));

   /* Enqueue enough commands to overflow secondary's 64 KiB linear buffer. */
   for (unsigned i = 0; i < 2000; ++i)
      vk_cmd_enqueue_CmdSetLineWidth(hk_cmd_buffer_to_handle(sec), (float)i);

   /* Destroying a dirty CB unlinks it from pool.dirty_cmds cleanly. */
   hk_cmd_buffer_ops.destroy(vk_dirty_destroy);
   assert(list_length(&pool.dirty_cmds) == 2);

   /* hk_ResetCommandPool(..., 0) resets only dirty CBs, preserves pristine
    * sentinels, clears bitmasks, and reuses secondary linear_ctx in place. */
   assert(hk_ResetCommandPool(hk_device_to_handle(&dev),
                              hk_cmd_pool_to_handle(&pool), 0) == VK_SUCCESS);
   assert(list_is_empty(&pool.dirty_cmds));
   assert(!list_is_linked(&dirty_keep->dirty_link));
   assert(!list_is_linked(&sec->dirty_link));
   assert(dirty_keep->g17p_pristine);
   assert(dirty_keep->state.gfx.g17p_launch_valid_mask[0] == 0);
   assert(dirty_keep->state.gfx.g17p_launch_valid_mask[1] == 0);
   assert(dirty_keep->state.gfx.g17p_combined_sampler_valid_mask == 0);
   assert(sec->g17p_pristine);
   assert(sec->vk.cmd_queue.ctx == orig_sec_ctx);
   assert(list_is_empty(&sec->vk.cmd_queue.cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      assert(p->render_pack.head_epoch == 0x7000 + i);
   }

   /* RELEASE_RESOURCES_BIT still resets pristine CBs as well. */
   assert(hk_ResetCommandPool(
             hk_device_to_handle(&dev), hk_cmd_pool_to_handle(&pool),
             VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) == VK_SUCCESS);
   assert(list_is_empty(&pool.dirty_cmds));
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i) {
      struct hk_cmd_buffer *p =
         container_of(vk_pristine[i], struct hk_cmd_buffer, vk);
      assert(p->render_pack.head_epoch == 0);
      assert(p->g17p_pristine);
   }

   hk_cmd_buffer_ops.destroy(vk_sec);
   hk_cmd_buffer_ops.destroy(vk_dirty_keep);
   for (unsigned i = 0; i < ARRAY_SIZE(vk_pristine); ++i)
      hk_cmd_buffer_ops.destroy(vk_pristine[i]);
   vk_object_base_finish(&pool.vk.base);
   finish_mock_device(&dev);
}

int
main(void)
{
   test_cmd_pool_lifo_and_caps();
   test_hk_cs_warm_dynarrays();
   test_cmd_buffer_pristine_and_release_bos();
   test_partial_reset_and_cs_create_poisoning();
   test_reset_command_pool_and_pristine_skip();
   test_secondary_cmd_buffer_lifecycle();
   test_dirty_cmds_pool_reset_and_destroy();
   test_cmd_pending_pooling();
   test_compression_admission();
   printf("hk_cmdpool_submit_comp: all tests passed (sizeof(struct hk_cs)=%zu)\n",
          sizeof(struct hk_cs));
   return 0;
}
