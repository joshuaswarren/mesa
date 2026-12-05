/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_copy_opt.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "asahi/libagx/query.h"
#include "c11/threads.h"
#include "drm-uapi/asahi_drm.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Subsystem 1: Copy / Update / Compressed-Upload ---------------- */

static void
test_copy_update_opt(void)
{
   /* Small update coalescing window: 4..64 B, 4-byte aligned. */
   assert(!hk_update_buffer_use_imm_writes(0, 0));
   assert(hk_update_buffer_use_imm_writes(0, 4));
   assert(hk_update_buffer_use_imm_writes(4, 16));
   assert(hk_update_buffer_use_imm_writes(128, 64));
   assert(!hk_update_buffer_use_imm_writes(0, 68));
   assert(!hk_update_buffer_use_imm_writes(2, 16));
   assert(!hk_update_buffer_use_imm_writes(0, 6));

   /* Bulk/tail split preserves 16 B uvec4 bulk copies for aligned updates. */
   uint64_t bulk = 0, tail = 0;
   assert(!hk_update_buffer_split_bulk_tail(0x1000, 0x2000, 16, &bulk, &tail));
   assert(!hk_update_buffer_split_bulk_tail(0x1000, 0x2000, 64, &bulk, &tail));
   assert(!hk_update_buffer_split_bulk_tail(0x1004, 0x2000, 20, &bulk, &tail));
   assert(!hk_update_buffer_split_bulk_tail(0x1000, 0x2004, 20, &bulk, &tail));
   assert(hk_update_buffer_split_bulk_tail(0x1000, 0x2000, 20, &bulk, &tail));
   assert(bulk == 16 && tail == 4);
   assert(hk_update_buffer_split_bulk_tail(0x1000, 0x2000, 65532, &bulk, &tail));
   assert(bulk == 65520 && tail == 12);

   /* Contiguous VkBufferCopy2 region coalescing. */
   VkBufferCopy2 a = {.srcOffset = 0, .dstOffset = 1024, .size = 256};
   VkBufferCopy2 b = {.srcOffset = 256, .dstOffset = 1280, .size = 512};
   VkBufferCopy2 gap = {.srcOffset = 260, .dstOffset = 1284, .size = 64};
   VkBufferCopy2 dst_gap = {.srcOffset = 256, .dstOffset = 2048, .size = 64};
   VkBufferCopy2 zero = {.srcOffset = 256, .dstOffset = 1280, .size = 0};
   VkBufferCopy2 huge = {.srcOffset = 256, .dstOffset = 1280, .size = UINT32_MAX};
   assert(hk_copy_buffer_can_coalesce(&a, &b));
   assert(!hk_copy_buffer_can_coalesce(&a, &gap));
   assert(!hk_copy_buffer_can_coalesce(&a, &dst_gap));
   assert(!hk_copy_buffer_can_coalesce(&a, &zero));
   assert(!hk_copy_buffer_can_coalesce(&a, &huge));

   /* Both operands are VkDeviceSize, but the merged byte count is 32-bit. */
   huge.size = UINT32_MAX - a.size;
   assert(hk_copy_buffer_can_coalesce(&a, &huge));
   huge.size = (uint64_t)UINT32_MAX + 1;
   assert(!hk_copy_buffer_can_coalesce(&a, &huge));

   a.size = (uint64_t)UINT32_MAX + 1;
   b.srcOffset = a.srcOffset + a.size;
   b.dstOffset = a.dstOffset + a.size;
   assert(!hk_copy_buffer_can_coalesce(&a, &b));

   /* Reject offset wrap even when a wrapped next region appears contiguous. */
   a = (VkBufferCopy2){.srcOffset = UINT64_MAX, .dstOffset = 0, .size = 1};
   b = (VkBufferCopy2){.srcOffset = 0, .dstOffset = 1, .size = 1};
   assert(!hk_copy_buffer_can_coalesce(&a, &b));
   a = (VkBufferCopy2){.srcOffset = 0, .dstOffset = UINT64_MAX, .size = 1};
   b = (VkBufferCopy2){.srcOffset = 1, .dstOffset = 0, .size = 1};
   assert(!hk_copy_buffer_can_coalesce(&a, &b));

   /* Compressed 2D upload barrier planner: distinct mip levels never conflict. */
   struct hk_agx3_compressed_buf2img_rect batch[64];
   uint32_t batch_count = 0;
   for (uint32_t mip = 0; mip < 10; ++mip) {
      struct hk_agx3_compressed_buf2img_rect r = {
         .level = mip, .tile_x0 = 0, .tile_y0 = 0, .groups_x = 4, .groups_y = 4,
      };
      assert(!hk_agx3_compressed_buf2img_needs_barrier(
         batch, batch_count, ARRAY_SIZE(batch), &r));
      batch[batch_count++] = r;
   }

   /* Same mip level, disjoint 32x16 tiles: no barrier needed. */
   batch_count = 0;
   struct hk_agx3_compressed_buf2img_rect t0 = {
      .level = 0, .tile_x0 = 0, .tile_y0 = 0, .groups_x = 1, .groups_y = 1,
   };
   struct hk_agx3_compressed_buf2img_rect t1 = {
      .level = 0, .tile_x0 = 32, .tile_y0 = 0, .groups_x = 1, .groups_y = 1,
   };
   struct hk_agx3_compressed_buf2img_rect t2 = {
      .level = 0, .tile_x0 = 0, .tile_y0 = 16, .groups_x = 2, .groups_y = 1,
   };
   assert(!hk_agx3_compressed_buf2img_needs_barrier(batch, batch_count, 64, &t0));
   batch[batch_count++] = t0;
   assert(!hk_agx3_compressed_buf2img_needs_barrier(batch, batch_count, 64, &t1));
   batch[batch_count++] = t1;
   assert(!hk_agx3_compressed_buf2img_needs_barrier(batch, batch_count, 64, &t2));
   batch[batch_count++] = t2;

   /* Same mip level, overlapping 32x16 tile footprint: barrier required. */
   struct hk_agx3_compressed_buf2img_rect overlap = {
      .level = 0, .tile_x0 = 32, .tile_y0 = 16, .groups_x = 1, .groups_y = 1,
   };
   assert(hk_agx3_compressed_buf2img_needs_barrier(batch, batch_count, 64,
                                                   &overlap));

   /* Capacity cap forces a conservative barrier. */
   assert(hk_agx3_compressed_buf2img_needs_barrier(batch, 3, 3, &t0));

   /* View cache key equality. */
   struct hk_meta_copy_view_key vk0 = {
      .aspect = VK_IMAGE_ASPECT_COLOR_BIT, .mip_level = 1,
      .base_layer = 2, .layer_count = 1, .format = VK_FORMAT_R32_UINT,
   };
   struct hk_meta_copy_view_key vk1 = vk0;
   assert(hk_meta_copy_view_key_equal(&vk0, &vk1));
   vk1.mip_level = 2;
   assert(!hk_meta_copy_view_key_equal(&vk0, &vk1));
}

/* ---------------- Subsystem 2: Query Host Resets & Stamp Conflicts ---------------- */

static void
test_query_host_resets(void)
{
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;

   /* 1. Timestamp pool partial host reset (bulk 0xff memset). */
   uint64_t ts_mem[32];
   for (uint32_t i = 0; i < 32; ++i)
      ts_mem[i] = 1000u + i;

   struct agx_bo ts_bo = { ._map = ts_mem, .size = sizeof(ts_mem) };
   struct hk_query_pool ts_pool = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_QUERY_POOL }, .query_type = VK_QUERY_TYPE_TIMESTAMP, .query_count = 32 },
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
      .bo = &ts_bo,
      .bo_map = ts_mem,
   };

   hk_ResetQueryPool(hk_device_to_handle(&dev),
                     hk_query_pool_to_handle(&ts_pool), 4, 16);

   for (uint32_t i = 0; i < 32; ++i) {
      if (i >= 4 && i < 20)
         assert(ts_mem[i] == LIBAGX_QUERY_UNAVAILABLE);
      else
         assert(ts_mem[i] == 1000u + i);
   }

   /* 2. Multi-report (XFB: 2 u64 reports/query) partial host reset. */
   struct {
      uint32_t avail[16];
      uint64_t reports[16][2];
   } xfb_mem;
   for (uint32_t i = 0; i < 16; ++i) {
      xfb_mem.avail[i] = 1;
      xfb_mem.reports[i][0] = 0xaaaa0000u + i;
      xfb_mem.reports[i][1] = 0xbbbb0000u + i;
   }
   struct agx_bo xfb_bo = { ._map = &xfb_mem, .size = sizeof(xfb_mem) };
   struct hk_query_pool xfb_pool = {
      .vk = {
         .base = { .type = VK_OBJECT_TYPE_QUERY_POOL },
         .query_type = VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT,
         .query_count = 16,
      },
      .query_start = offsetof(__typeof__(xfb_mem), reports),
      .query_stride = 2 * sizeof(uint64_t),
      .bo = &xfb_bo,
      .bo_map = &xfb_mem,
      .avail_shift = 0,
   };

   hk_ResetQueryPool(hk_device_to_handle(&dev),
                     hk_query_pool_to_handle(&xfb_pool), 3, 6);
   for (uint32_t i = 0; i < 16; ++i) {
      if (i >= 3 && i < 9) {
         assert(xfb_mem.avail[i] == 0);
         assert(xfb_mem.reports[i][0] == 0 && xfb_mem.reports[i][1] == 0);
      } else {
         assert(xfb_mem.avail[i] == 1);
         assert(xfb_mem.reports[i][0] == 0xaaaa0000u + i);
         assert(xfb_mem.reports[i][1] == 0xbbbb0000u + i);
      }
   }

   /* 3. Occlusion query pool host reset with 64-bit avail_shift=1 and oq_submit. */
   uint64_t oq_counters[16];
   for (uint32_t i = 0; i < 16; ++i)
      oq_counters[i] = 777u + i;
   struct agx_bo oq_table_bo = { ._map = oq_counters, .size = sizeof(oq_counters) };
   dev.occlusion_queries.bo = &oq_table_bo;

   struct {
      uint64_t avail[8];
      uint16_t idx[8];
   } oq_mem;
   struct hk_oq_submit oq_submits[8];
   for (uint32_t i = 0; i < 8; ++i) {
      oq_mem.avail[i] = 9999;
      oq_mem.idx[i] = (i & 1) ? LIBAGX_QUERY_INDEX_UNUSED : (uint16_t)(i + 2);
      oq_submits[i].queue = NULL;
      oq_submits[i].point = 42 + i;
   }
   struct agx_bo oq_bo = { ._map = &oq_mem, .size = sizeof(oq_mem) };
   struct hk_query_pool oq_pool = {
      .vk = { .base = { .type = VK_OBJECT_TYPE_QUERY_POOL }, .query_type = VK_QUERY_TYPE_OCCLUSION, .query_count = 8 },
      .query_start = offsetof(__typeof__(oq_mem), idx),
      .query_stride = sizeof(uint64_t),
      .bo = &oq_bo,
      .bo_map = &oq_mem,
      .avail_shift = 1,
      .oq_queries = 8,
      .oq_any_allocated = true,
      .oq_submit = oq_submits,
   };

   hk_ResetQueryPool(hk_device_to_handle(&dev),
                     hk_query_pool_to_handle(&oq_pool), 2, 4);
   for (uint32_t i = 0; i < 8; ++i) {
      if (i >= 2 && i < 6) {
         assert(oq_mem.avail[i] == 0);
         assert(oq_submits[i].point == 0);
      } else {
         assert(oq_mem.avail[i] == 9999);
         assert(oq_submits[i].point == 42 + i);
      }
   }
   /* Assigned counters for queries 2 (idx=4) and 4 (idx=6) were zeroed;
    * query 0 (idx=2) and query 6 (idx=8) were untouched. */
   assert(oq_counters[2] == 779u);
   assert(oq_counters[4] == 0);
   assert(oq_counters[6] == 0);
   assert(oq_counters[8] == 785u);
}

static void
test_query_stamps_conflict_fast_paths(void)
{
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   hk_query_stamps_init(&dev);

   struct hk_queue q;
   memset(&q, 0, sizeof(q));
   q.drm.signalled_value = 10;

   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));
   cs.query_access_ranges = UTIL_DYNARRAY_INIT;
   /* 32 ranges on handle 11: previously 500 pending stamps would charge
    * 500 * 32 = 16000 > 4096 and falsely fail closed. */
   for (uint32_t r = 0; r < 32; ++r) {
      struct hk_query_access_range rng = {
         .handle = 11,
         .start_B = 64 + r * 64u,
         .end_B = 72 + r * 64u,
      };
      util_dynarray_append(&cs.query_access_ranges, rng);
   }

   /* 1. Empty fast path must be lock-free: hold query_stamps.lock and call it. */
   simple_mtx_lock(&dev.query_stamps.lock);
   assert(!hk_query_stamps_conflict(&dev, &q, 20, &cs));
   simple_mtx_unlock(&dev.query_stamps.lock);

   /* 2. 500 live stamps on unrelated pool handle 10 are bloom-rejected at cost 1
    *    each (500 <= 4096) instead of charging 500 * 32 = 16000. */
   for (uint32_t i = 0; i < 500; ++i)
      hk_query_stamps_note_req(&dev, &q, 15, 10, i * 8u);
   assert(!hk_query_stamps_conflict(&dev, &q, 20, &cs));

   /* 3. 500 already-retired stamps (point <= signalled_value=10) on matching
    *    handle 11 are skipped at cost 1 each (1000 <= 4096). */
   for (uint32_t i = 0; i < 500; ++i)
      hk_query_stamps_note_req(&dev, &q, 5, 11, i * 8u);
   assert(!hk_query_stamps_conflict(&dev, &q, 20, &cs));

   /* 4. A live overlapping stamp on handle 11 MUST report a conflict. */
   hk_query_stamps_note_req(&dev, &q, 12, 11, 64);
   assert(hk_query_stamps_conflict(&dev, &q, 20, &cs));

   /* 5. Disjoint offset on handle 11 reports no conflict once handle 11 is
    *    rebound with only a non-overlapping live stamp. */
   hk_query_stamps_unbind(&dev, 11);
   hk_query_stamps_note_req(&dev, &q, 12, 11, 80);
   assert(!hk_query_stamps_conflict(&dev, &q, 20, &cs));

   /* 6. Unbinding both handles restores lock-free empty fast path. */
   hk_query_stamps_unbind(&dev, 10);
   hk_query_stamps_unbind(&dev, 11);
   simple_mtx_lock(&dev.query_stamps.lock);
   assert(!hk_query_stamps_conflict(&dev, &q, 20, &cs));
   simple_mtx_unlock(&dev.query_stamps.lock);

   util_dynarray_fini(&cs.query_access_ranges);
   hk_query_stamps_finish(&dev);
}

/* ---------------- Subsystem 3: Concurrent Unlocked hk_code_alloc ---------------- */

static struct {
   struct hk_device *dev;
   uint32_t next_handle;
   uint32_t alloc_calls;
   uint32_t free_calls;
   bool check_unlocked;
} code_mock;

static struct agx_bo *
code_mock_bo_alloc(struct agx_device *adev, size_t size, size_t align,
                   enum agx_bo_flags flags, struct agx_va *va)
{
   (void)align;
   (void)va;
   /* Prove code_heap.lock is NEVER held across BO creation. */
   if (code_mock.check_unlocked) {
      simple_mtx_lock(&code_mock.dev->code_heap.lock);
      simple_mtx_unlock(&code_mock.dev->code_heap.lock);
   }

   uint32_t handle = p_atomic_inc_return(&code_mock.next_handle);
   p_atomic_inc(&code_mock.alloc_calls);

   simple_mtx_lock(&adev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(adev, handle);
   memset(bo, 0, sizeof(*bo));
   bo->dev = adev;
   bo->handle = handle;
   bo->size = size;
   bo->align = AIL_PAGESIZE;
   bo->flags = flags;
   simple_mtx_unlock(&adev->bo_map_lock);
   return bo;
}

static void
code_mock_bo_mmap(struct agx_device *adev, struct agx_bo *bo, void *fixed_addr,
                  size_t length)
{
   (void)adev;
   (void)fixed_addr;
   if (code_mock.check_unlocked) {
      simple_mtx_lock(&code_mock.dev->code_heap.lock);
      simple_mtx_unlock(&code_mock.dev->code_heap.lock);
   }
   bo->_map_size = length ? length : bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
code_mock_bo_munmap(struct agx_device *adev, struct agx_bo *bo)
{
   (void)adev;
   if (code_mock.check_unlocked) {
      simple_mtx_lock(&code_mock.dev->code_heap.lock);
      simple_mtx_unlock(&code_mock.dev->code_heap.lock);
   }
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
code_mock_bo_free(struct agx_device *adev, uint32_t handle)
{
   (void)adev;
   (void)handle;
   if (code_mock.check_unlocked) {
      simple_mtx_lock(&code_mock.dev->code_heap.lock);
      simple_mtx_unlock(&code_mock.dev->code_heap.lock);
   }
   p_atomic_inc(&code_mock.free_calls);
}

struct code_worker_arg {
   struct hk_device *dev;
   uint32_t tid;
};

static int
code_alloc_worker(void *arg_)
{
   struct code_worker_arg *arg = arg_;
   struct hk_device *dev = arg->dev;

   for (uint32_t i = 0; i < 200; ++i) {
      /* Mix normal shader sizes and periodic >1 MiB oversized allocations. */
      size_t sz = (i % 64 == 31) ? ((1024 * 1024) + 4096)
                                 : (256u + ((arg->tid * 37u + i * 193u) % 16384u));
      uint32_t offset = UINT32_MAX;
      struct agx_bo *bo = hk_code_alloc(dev, sz, &offset);
      assert(bo != NULL);
      assert((offset & 255u) == 0);
      assert((size_t)offset + sz <= bo->size);
      if (sz > 1024 * 1024)
         assert(offset == 0);
      /* Touch first and last byte of our slice to validate mapping. */
      uint8_t *p = (uint8_t *)bo->_map + offset;
      p[0] = (uint8_t)arg->tid;
      p[sz - 1] = (uint8_t)i;
      agx_bo_unreference(&dev->dev, bo);
   }
   return 0;
}

static void
test_hk_code_alloc_concurrent(void)
{
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));
   memset(&code_mock, 0, sizeof(code_mock));
   code_mock.dev = &dev;
   code_mock.check_unlocked = true;

   util_sparse_array_init(&dev.dev.bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev.dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev.dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev.dev.usc_vma_lock, mtx_plain);
   simple_mtx_init(&dev.code_heap.lock, mtx_plain);
   list_inithead(&dev.dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev.dev.bo_cache.buckets); ++i)
      list_inithead(&dev.dev.bo_cache.buckets[i]);

   dev.dev.ops.bo_alloc = code_mock_bo_alloc;
   dev.dev.ops.bo_mmap = code_mock_bo_mmap;
   dev.dev.ops.bo_munmap = code_mock_bo_munmap;
   dev.dev.ops.bo_mmap_independent = true;
   dev.dev.ops.bo_free = code_mock_bo_free;

   /* Oversized allocation must NOT discard remaining space in active chunk. */
   uint32_t off0 = 0, off_big = 0, off1 = 0;
   struct agx_bo *b0 = hk_code_alloc(&dev, 512, &off0);
   assert(b0 && off0 == 0);
   struct agx_bo *active_chunk = dev.code_heap.chunk;

   struct agx_bo *big = hk_code_alloc(&dev, (1024 * 1024) + 8192, &off_big);
   assert(big && big != active_chunk && off_big == 0);
   assert(dev.code_heap.chunk == active_chunk);

   struct agx_bo *b1 = hk_code_alloc(&dev, 512, &off1);
   assert(b1 == active_chunk && off1 == 512);

   agx_bo_unreference(&dev.dev, b0);
   agx_bo_unreference(&dev.dev, big);
   agx_bo_unreference(&dev.dev, b1);

   /* Force a single-threaded chunk rollover while check_unlocked is true. */
   uint32_t off_roll = 0;
   struct agx_bo *b_roll = hk_code_alloc(&dev, 1024 * 1024, &off_roll);
   assert(b_roll && b_roll != active_chunk && off_roll == 0);
   agx_bo_unreference(&dev.dev, b_roll);

   /* 8-thread concurrent allocation stress test. */
   code_mock.check_unlocked = false;
   thrd_t threads[8];
   struct code_worker_arg args[8];
   for (uint32_t t = 0; t < 8; ++t) {
      args[t] = (struct code_worker_arg){ .dev = &dev, .tid = t };
      assert(thrd_create(&threads[t], code_alloc_worker, &args[t]) == thrd_success);
   }
   for (uint32_t t = 0; t < 8; ++t) {
      int res = -1;
      assert(thrd_join(threads[t], &res) == thrd_success && res == 0);
   }

   agx_bo_unreference(&dev.dev, dev.code_heap.chunk);
   dev.code_heap.chunk = NULL;
   agx_bo_cache_evict_all(&dev.dev);
   assert(code_mock.alloc_calls > 0);
   assert(code_mock.alloc_calls == code_mock.free_calls);

   simple_mtx_destroy(&dev.code_heap.lock);
   simple_mtx_destroy(&dev.dev.usc_vma_lock);
   simple_mtx_destroy(&dev.dev.vma_lock);
   simple_mtx_destroy(&dev.dev.bo_cache.lock);
   simple_mtx_destroy(&dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&dev.dev.bo_map_lock);
   util_sparse_array_finish(&dev.dev.bo_map);
}

int
main(void)
{
   test_copy_update_opt();
   test_query_host_resets();
   test_query_stamps_conflict_fast_paths();
   test_hk_code_alloc_concurrent();
   printf("hk copy/query/heap opt: ok\n");
   return 0;
}
