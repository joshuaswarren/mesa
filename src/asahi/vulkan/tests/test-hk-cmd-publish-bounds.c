/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify cached command-buffer upload publication bounds:
 * - Retired and burned main/USC/VDM BOs flush only their written bytes
 *   (used_size), never their full allocated capacity, and recycle cleanly.
 * - Per-BO stream_linked isolation lets unlinked stream_only BOs keep exact
 *   hk_cmd_bo_clean_unlinked_streams() bounds even when another BO holds a
 *   linked stream, while cross-BO jump targets remain conservatively flushed.
 * - Root BOs skip bytes already flushed inline (uploads with dynamic_buffers
 *   holes) and flush only deferred contiguous dirty ranges.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_chip_caps.h"
#include "asahi/lib/agx_va_runtime_hole.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#define MAX_FLUSHES 64

struct flush_rec {
   const void *start;
   size_t size;
};

static struct flush_rec flushes[MAX_FLUSHES];
static unsigned flush_count;
static unsigned fence_count;

void __wrap_util_flush_range_no_fence(void *start, size_t size);
void
__wrap_util_flush_range_no_fence(void *start, size_t size)
{
   if (flush_count < MAX_FLUSHES) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
   }
   flush_count++;
}

void __wrap_util_post_flush_fence(void);
void
__wrap_util_post_flush_fence(void)
{
   fence_count++;
}

static void
reset_flushes(void)
{
   flush_count = 0;
   fence_count = 0;
   memset(flushes, 0, sizeof(flushes));
}

static bool
find_flush(const void *start, size_t size)
{
   for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
      if (flushes[i].start == start && flushes[i].size == size)
         return true;
   }
   return false;
}

static bool
any_flush_in(const void *base, size_t len)
{
   const uintptr_t lo = (uintptr_t)base;
   const uintptr_t hi = lo + len;
   for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
      const uintptr_t s = (uintptr_t)flushes[i].start;
      const uintptr_t e = s + flushes[i].size;
      if (s < hi && lo < e)
         return true;
   }
   return false;
}

/* Mock agx_bo backend backed by host RAM (no DRM fd needed). */
struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   void *storage;
};

static uint64_t next_fake_va = 0x8000100000ULL;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   struct fake_bo *fb = calloc(1, sizeof(*fb));
   assert(fb);
   fb->storage = calloc(1, size);
   assert(fb->storage);
   fb->va.addr = next_fake_va;
   fb->va.size_B = size;
   next_fake_va += ALIGN_POT(size, 0x100000ULL);
   fb->bo.dev = dev;
   fb->bo.size = size;
   fb->bo.flags = flags;
   fb->bo.va = &fb->va;
   fb->bo._map = fb->storage;
   fb->bo._map_size = size;
   fb->bo.refcnt = 1;
   return &fb->bo;
}

void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   if (--bo->refcnt == 0) {
      struct fake_bo *fb = (struct fake_bo *)bo;
      free(fb->storage);
      free(fb);
   }
}

int __wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                       size_t size_B, uint64_t offset_B, uint32_t flags);
int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t addr,
                   size_t size_B, uint64_t offset_B, uint32_t flags)
{
   (void)dev;
   (void)bo;
   (void)addr;
   (void)size_B;
   (void)offset_B;
   (void)flags;
   return 0;
}

struct fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct fixture *f)
{
   memset(f, 0, sizeof(*f));
   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.alloc = *vk_default_allocator();
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = AGX_CHIP_G17P;
   f->pdev.dev.fd = -1;

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   f->dev.dev.fd = -1;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.vma_lock, mtx_plain);
   simple_mtx_init(&f->dev.vdm.lock, mtx_plain);
   util_vma_heap_init(&f->dev.dev.g17p_vdm_alias_heap, AGX_G17P_VDM_ALIAS_BASE,
                      0x1000000ULL);
   for (unsigned c = 0; c < HK_CMD_SLAB_COUNT; ++c) {
      list_inithead(&f->dev.vdm.slabs[c]);
      list_inithead(&f->dev.vdm.full[c]);
   }
   hk_cmd_pending_init(&f->dev);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
}

static void
fixture_fini(struct fixture *f)
{
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_MAIN, &f->cmd.uploader.main.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_USC, &f->cmd.uploader.usc.bos);
   hk_cmd_pool_free_bo_list(&f->pool, HK_CMD_BO_ROOT, &f->cmd.uploader.root.bos);
   list_for_each_entry_safe(struct hk_vdm_allocation, a, &f->cmd.vdm_allocations,
                            link) {
      list_del(&a->link);
      hk_cmd_pool_free_vdm_span(&f->pool, a);
   }
   list_for_each_entry_safe(struct hk_cs, cs, &f->cmd.control_streams, node) {
      list_del(&cs->node);
      hk_cs_destroy(cs);
   }
   /* Drain pool caches before tearing down slabs. */
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_for_each_entry_safe(struct hk_cmd_bo, bo, &f->pool.free_bos[t], link) {
         list_del(&bo->link);
         agx_bo_unreference(&f->dev.dev, bo->bo);
         vk_free(&f->dev.vk.alloc, bo);
      }
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b) {
         list_for_each_entry_safe(struct hk_cmd_bo, bo,
                                  &f->pool.free_spans[t][b], link) {
            list_del(&bo->link);
            hk_device_free_span(&f->dev, bo->span);
            vk_free(&f->dev.vk.alloc, bo);
         }
      }
   }
   list_for_each_entry_safe(struct hk_vdm_allocation, a,
                            &f->pool.free_vdm_spans, link) {
      list_del(&a->link);
      hk_device_free_span(&f->dev, a);
   }
   hk_device_finish_vdm_slabs(&f->dev);
   util_vma_heap_finish(&f->dev.dev.g17p_vdm_alias_heap);
   hk_cmd_pending_finish(&f->dev);
   simple_mtx_destroy(&f->dev.vdm.lock);
   simple_mtx_destroy(&f->dev.dev.vma_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
}

/* 1. Retired BOs, burned BOs, and current BOs flush exact written bytes;
 *    recycling clears used_size / dirty / stream flags. */
static void
test_retired_and_burned_bo_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* First allocation > HK_CMD_SPAN_SIZE (16 KiB) takes a full 128 KiB BO. */
   struct agx_ptr p1 = hk_pool_alloc(&f.cmd, 20000, 16);
   assert(p1.cpu);
   struct hk_cmd_bo *bo1 = f.cmd.uploader.main.current_bo;
   assert(bo1 && bo1->size == HK_CMD_BO_SIZE);

   /* Large allocation (112 KiB): remaining in bo1 is ~108 KiB > (128 KiB - 112 KiB = 16 KiB),
    * so bo2 is burned for this single upload while bo1 stays current. */
   const uint32_t burned_size = 112 * 1024;
   struct agx_ptr p2 = hk_pool_alloc(&f.cmd, burned_size, 16);
   assert(p2.cpu);
   assert(f.cmd.uploader.main.current_bo == bo1);
   struct hk_cmd_bo *bo2 =
      list_last_entry(&f.cmd.uploader.main.bos, struct hk_cmd_bo, link);
   assert(bo2 != bo1 && bo2->map == p2.cpu && bo2->used_size == burned_size);

   /* Bump bo1 to 40 KiB, then allocate 96 KiB -> doesn't fit in bo1 (~88 KiB left),
    * and new bo3 has 32 KiB left < 88 KiB? Wait: 96 KiB > 88 KiB, so first bump
    * bo1 past 64 KiB (to 70 KiB) so bo1 has ~58 KiB left, then alloc 60 KiB:
    * bo3 has 68 KiB left > 58 KiB, retiring bo1 and making bo3 current. */
   assert(hk_pool_alloc(&f.cmd, 50000, 16).cpu);
   const uint32_t bo1_written = f.cmd.uploader.main.offset;
   assert(bo1_written == 70000);

   const uint32_t bo3_written = 62000;
   struct agx_ptr p3 = hk_pool_alloc(&f.cmd, bo3_written, 16);
   assert(p3.cpu);
   struct hk_cmd_bo *bo3 = f.cmd.uploader.main.current_bo;
   assert(bo3 != bo1 && bo3 != bo2);
   assert(bo1->used_size == bo1_written);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 3);
   assert(find_flush(bo1->map, bo1_written));
   assert(find_flush(bo2->map, burned_size));
   assert(find_flush(bo3->map, bo3_written));

   /* Recycle all three BOs and confirm used_size/flags reset to 0. */
   hk_cmd_pool_free_bo_list(&f.pool, HK_CMD_BO_MAIN, &f.cmd.uploader.main.bos);
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_cmd_bo *recycled = NULL;
      assert(hk_cmd_pool_alloc_bo(&f.pool, HK_CMD_BO_MAIN, &recycled) ==
             VK_SUCCESS);
      assert(recycled->used_size == 0);
      assert(recycled->dirty_start == 0 && recycled->dirty_end == 0);
      assert(!recycled->stream_only && !recycled->stream_linked);
      list_addtail(&recycled->link, &f.cmd.uploader.main.bos);
   }

   fixture_fini(&f);
   printf("PASS test_retired_and_burned_bo_bounds\n");
}

/* 2. Retired VDM spans flush exact written bytes even if g17p_vdm_last_allocation
 *    was shifted to an older span, and recycle cleanly. */
static void
test_retired_vdm_span_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   struct agx_ptr v1 = hk_pool_vdm_primary_alloc(&f.cmd, 512, 16);
   assert(v1.cpu);
   struct hk_vdm_allocation *alloc1 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc1 && alloc1->size == HK_G17P_VDM_UPLOAD_CHUNK_SIZE);

   /* Request 4000 B -> does not fit in remaining 3584 B of alloc1; retires alloc1
    * at used_size = 512 and opens alloc2 with offset = 4000. */
   struct agx_ptr v2 = hk_pool_vdm_primary_alloc(&f.cmd, 4000, 16);
   assert(v2.cpu);
   struct hk_vdm_allocation *alloc2 = f.cmd.uploader.vdm.current_vdm;
   assert(alloc2 && alloc2 != alloc1);
   assert(alloc1->used_size == 512);

   /* Simulate hk_g17p_vdm_alias() shifting g17p_vdm_last_allocation back to alloc1. */
   f.cmd.g17p_vdm_last_allocation = alloc1;

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 2);
   assert(find_flush(v1.cpu, 512));
   assert(find_flush(v2.cpu, 4000));

   /* Recycle VDM spans and confirm used_size resets to 0. */
   list_del(&alloc1->link);
   hk_cmd_pool_free_vdm_span(&f.pool, alloc1);
   struct agx_ptr r_ptr = {0};
   struct hk_vdm_allocation *recycled = NULL;
   assert(hk_cmd_pool_alloc_vdm_span(&f.pool, HK_G17P_VDM_UPLOAD_CHUNK_SIZE,
                                     HK_G17P_VDM_UPLOAD_CHUNK_SIZE, &r_ptr,
                                     &recycled) == VK_SUCCESS);
   assert(recycled == alloc1);
   assert(recycled->used_size == 0);
   list_addtail(&recycled->link, &f.cmd.vdm_allocations);

   fixture_fini(&f);
   printf("PASS test_retired_vdm_span_bounds\n");
}

/* 3. Per-BO stream_linked isolation: one linked stream BO does not disable
 *    exact unlinked-stream cleaning on other stream_only BOs, and cross-BO
 *    CDM jump targets still get marked stream_linked so they are never skipped. */
static void
test_per_bo_stream_linked_isolation(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Stream BO A (64 KiB stream span): allocate one 64 KiB stream root. */
   const uint32_t root_sz = hk_cs_root_size(AGX_CHIP_G17P, true);
   struct agx_ptr s1_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s1_ptr.cpu);
   struct hk_cmd_bo *bo_a = f.cmd.uploader.streams.current_bo;
   assert(bo_a && bo_a->stream_only && !bo_a->stream_linked);
   struct hk_cs *cs1 = hk_cs_create_at(&f.cmd, true, s1_ptr);
   assert(cs1);
   list_addtail(&cs1->node, &f.cmd.control_streams);
   cs1->current = (uint8_t *)cs1->start + 128;

   /* Allocate stream roots until we get a second stream_only BO B. */
   struct agx_ptr s2_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s2_ptr.cpu);
   struct hk_cmd_bo *bo_b = f.cmd.uploader.streams.current_bo;
   assert(bo_b && bo_b != bo_a && bo_b->stream_only && !bo_b->stream_linked);
   struct hk_cs *cs2 = hk_cs_create_at(&f.cmd, true, s2_ptr);
   assert(cs2);
   list_addtail(&cs2->node, &f.cmd.control_streams);
   cs2->current = (uint8_t *)cs2->start + 256;

   /* Fill remaining slots of BO B naturally, then allocate a third stream_only
    * BO C to act as a cross-BO CDM jump target whose hk_cs is removed from
    * control_streams (simulating a linked hk_cs_merge_cdm_until). */
   while (f.cmd.uploader.streams.capacity - f.cmd.uploader.streams.offset >= root_sz) {
      struct agx_ptr filler = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
      assert(filler.cpu);
   }
   const uint32_t bo_b_used = f.cmd.uploader.streams.offset;
   struct agx_ptr s3_ptr = hk_pool_cs_alloc(&f.cmd, root_sz, 1024);
   assert(s3_ptr.cpu);
   struct hk_cmd_bo *bo_c = f.cmd.uploader.streams.current_bo;
   assert(bo_c && bo_c != bo_b && bo_c->stream_only && !bo_c->stream_linked);
   assert(bo_b->used_size == bo_b_used);

   /* Emit a real CDM jump from cs1 (in BO A) to s3_ptr.gpu (in BO C). */
   void *jump_end = hk_cmd_buffer_emit_cs_jump(&f.cmd, cs1->current, s3_ptr.gpu,
                                               false);
   assert(jump_end != cs1->current);
   cs1->current = jump_end;
   cs1->stream_linked = true;
   assert(bo_a->stream_linked);
   assert(bo_c->stream_linked);
   assert(!bo_b->stream_linked);

   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   /* BO A (linked) flushes its used_size (root_sz);
    * BO B (unlinked!) flushes ONLY 256 + HK_CS_SPACE_PADDING;
    * BO C (jump target, no hk_cs in control_streams) flushes its used_size (root_sz). */
   assert(flush_count == 3);
   assert(find_flush(bo_a->map, root_sz));
   assert(find_flush(cs2->start, 256 + HK_CS_SPACE_PADDING));
   assert(find_flush(bo_c->map, root_sz));

   fixture_fini(&f);
   printf("PASS test_per_bo_stream_linked_isolation\n");
}

/* 4. Root BOs do not re-flush inline-flushed hole uploads and flush only the
 *    deferred contiguous [dirty_start, dirty_end) slice. */
static void
test_root_bo_inline_vs_deferred_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   /* Build a compute shader whose measured root_size fits before tail_B
    * (contiguous upload -> deferred), and pass NULL shader for full root_size
    * with dynamic_buffer_end == 0 (hole upload -> flushed inline). */
   struct hk_shader small_cs = {0};
   small_cs.root_descriptor_size = 128;

   /* Root BO #1: ONLY hole uploads (flushed inline). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = 0;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r1 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r1 != 0);
   struct hk_cmd_bo *root_bo1 = f.cmd.uploader.root.current_bo;
   assert(root_bo1);
   /* Inline flush emitted two ranges (head_B and tail) and did NOT mark dirty. */
   assert(flush_count == 2);
   assert(root_bo1->dirty_start == 0 && root_bo1->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   /* Publishing now must emit 0 additional range flushes and 1 completion fence. */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(flush_count == 0);
   assert(fence_count == 1);

   /* Force Root BO #2, then mix:
    *   [0 .. full_root)           : hole upload (inline-flushed)
    *   [off1 .. off1 + 128)       : contiguous upload (deferred!)
    *   [off2 .. off2 + full_root) : hole upload (inline-flushed)
    */
   f.cmd.uploader.root.offset = f.cmd.uploader.root.capacity;
   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2a = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r2a != 0);
   struct hk_cmd_bo *root_bo2 = f.cmd.uploader.root.current_bo;
   assert(root_bo2 && root_bo2 != root_bo1);
   assert(flush_count == 2);
   assert(root_bo2->dirty_start == 0 && root_bo2->dirty_end == 0);

   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2b = hk_cmd_buffer_upload_compute_root(&f.cmd, &small_cs);
   assert(r2b != 0);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   const uint32_t off1 = (uint32_t)(r2b - root_bo2->addr);
   assert(off1 > 0);
   assert(root_bo2->dirty_start == off1 && root_bo2->dirty_end == off1 + 128);

   f.cmd.state.cs.descriptors.generation++;
   reset_flushes();
   uint64_t r2c = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r2c != 0);
   assert(flush_count == 2);
   /* Subsequent hole upload must NOT widen [dirty_start, dirty_end). */
   assert(root_bo2->dirty_start == off1 && root_bo2->dirty_end == off1 + 128);

   /* Publish: Root BO #1 gets 0 flushes; Root BO #2 flushes ONLY [off1, off1+128). */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(!any_flush_in(root_bo1->map, root_bo1->size));
   assert(find_flush((const uint8_t *)root_bo2->map + off1, 128));
   assert(root_bo2->dirty_start == 0 && root_bo2->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_root_bo_inline_vs_deferred_bounds\n");
}

/* 5. Root BO small-hole deferral: when tail_B < root_size and hole_B <= 256,
 *    hk_cmd_buffer_upload_root_for_shader() defers cleaning via
 *    hk_cmd_bo_mark_dirty(root_bo, rel_off, root_size) instead of two inline
 *    flushes; holes > 256 B keep two inline flushes without widening dirty. */
static void
test_root_bo_small_hole_deferred_bounds(void)
{
   struct fixture f;
   fixture_init(&f);

   const size_t full_root = sizeof(struct hk_root_descriptor_table);
   const size_t dyn_elem = sizeof(f.cmd.state.cs.descriptors.root.dynamic_buffers[0]);
   assert(dyn_elem == 16);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 16 -> hole_B == 256 (deferred). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 16;
   f.cmd.state.cs.descriptors.generation = 1;
   uint64_t r_256 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_256 != 0);
   struct hk_cmd_bo *root_bo = f.cmd.uploader.root.current_bo;
   assert(root_bo);
   const uint32_t off_256 = (uint32_t)(r_256 - root_bo->addr);
   assert(flush_count == 0);
   assert(f.cmd.uploader.root.needs_clean);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_256 + full_root);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS -> hole_B == 0 (deferred, coalesces). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS;
   f.cmd.state.cs.descriptors.generation = 2;
   uint64_t r_0 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_0 != 0);
   assert(f.cmd.uploader.root.current_bo == root_bo);
   const uint32_t off_0 = (uint32_t)(r_0 - root_bo->addr);
   assert(flush_count == 0);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_0 + full_root);

   /* dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 17 -> hole_B == 272 > 256
    * (2 inline flushes, must NOT widen dirty_end). */
   reset_flushes();
   f.cmd.state.cs.descriptors.dynamic_buffer_end = HK_MAX_DYNAMIC_BUFFERS - 17;
   f.cmd.state.cs.descriptors.generation = 3;
   uint64_t r_272 = hk_cmd_buffer_upload_compute_root(&f.cmd, NULL);
   assert(r_272 != 0);
   assert(f.cmd.uploader.root.current_bo == root_bo);
   assert(flush_count == 2);
   assert(root_bo->dirty_start == off_256 &&
          root_bo->dirty_end == off_0 + full_root);

   /* Publish cleans ONLY the deferred [off_256, off_0 + full_root) span once. */
   reset_flushes();
   assert(hk_cmd_buffer_publish_cached_uploads(&f.cmd));
   assert(fence_count == 1);
   assert(flush_count == 1);
   assert(find_flush((const uint8_t *)root_bo->map + off_256,
                     off_0 + full_root - off_256));
   assert(root_bo->dirty_start == 0 && root_bo->dirty_end == 0);
   assert(!f.cmd.uploader.root.needs_clean);

   fixture_fini(&f);
   printf("PASS test_root_bo_small_hole_deferred_bounds\n");
}

int
main(void)
{
   test_retired_and_burned_bo_bounds();
   test_retired_vdm_span_bounds();
   test_per_bo_stream_linked_isolation();
   test_root_bo_inline_vs_deferred_bounds();
   test_root_bo_small_hole_deferred_bounds();
   return 0;
}
