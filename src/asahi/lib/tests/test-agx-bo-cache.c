/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Every check in this test is an assert(); keep them in NDEBUG builds. */
#undef NDEBUG

#include <assert.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/os_time.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_va_runtime_hole.h"
#include "pool.h"
#include "agx_scratch.h"

#define MIB (1024ull * 1024ull)

struct mock_state {
   uint32_t next_handle;
   uint32_t freed_handles[64];
   unsigned freed_count;
   unsigned alloc_calls;
   unsigned bind_calls;
   struct drm_asahi_gem_bind_op last_bind;
   bool bind_fail;
   bool expect_bo_map_locked;
   bool expect_willneed_unlocked;
   bool madvise_retain;
   unsigned dontneed_calls;
   unsigned willneed_calls;
   uint32_t last_dontneed_handle;
   uint32_t last_willneed_handle;
   unsigned mmap_offset_queries;
   unsigned mmap_calls;
   unsigned munmap_calls;
   bool alloc_va;
   bool alloc_fail;
   bool map_fail;
   bool real_maps;
};

static struct mock_state mock;

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   assert(va == NULL);
   mock.alloc_calls++;
   if (mock.alloc_fail)
      return NULL;

   const uint32_t handle = ++mock.next_handle;

   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));
   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   if (mock.alloc_va) {
      bo->va = agx_va_alloc(dev, size, align, 0, 0);
      assert(bo->va != NULL);
   }
   return bo;
}

static int
mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             uint32_t count)
{
   assert(count >= 1);
   mock.bind_calls += count;
   mock.last_bind = ops[count - 1];
   return mock.bind_fail ? -1 : 0;
}

static void
mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
             size_t length)
{
   assert(bo->_map == NULL);
   mock.mmap_calls++;
   if (mock.map_fail)
      return;
   if (!bo->has_mmap_offset) {
      mock.mmap_offset_queries++;
      bo->mmap_offset = UINT64_C(0x100000000) + (uint64_t)bo->handle * 0x10000ull;
      bo->has_mmap_offset = true;
   }
   bo->_map_size = length ?: bo->size;
   if (mock.real_maps) {
      bo->_map = calloc(1, bo->_map_size);
      assert(bo->_map != NULL);
      return;
   }
   bo->_map = fixed_addr ? fixed_addr : (void *)(uintptr_t)(0x20000000ull + bo->handle * 0x10000ull);
}

static void
mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   mock.munmap_calls++;
   if (mock.real_maps)
      free(bo->_map);
   bo->_map_size = 0;
}

static void
assert_bo_cache_unlocked(struct agx_device *dev)
{
   /* Acquire and release bo_cache.lock without touching simple_mtx_t
    * internals; if the caller erroneously held the non-recursive lock, this
    * deadlocks cleanly and fails the test timeout. */
   simple_mtx_lock(&dev->bo_cache.lock);
   simple_mtx_unlock(&dev->bo_cache.lock);
   (void)agx_bo_cache_has(dev, AIL_PAGESIZE, AIL_PAGESIZE, 0);
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   /* Deferred free invariant: bo_cache.lock must never be held across
    * agx_bo_free(), while eviction from agx_bo_unreference() preserves
    * bo_map_lock. */
   assert_bo_cache_unlocked(dev);

   if (mock.expect_bo_map_locked)
      simple_mtx_assert_locked(&dev->bo_map_lock);

   assert(mock.freed_count < ARRAY_SIZE(mock.freed_handles));
   mock.freed_handles[mock.freed_count++] = handle;
}

static int
mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                bool *retained)
{
   if (dontneed) {
      mock.dontneed_calls++;
      mock.last_dontneed_handle = handle;
      *retained = true;
   } else {
      if (mock.expect_willneed_unlocked) {
         simple_mtx_lock(&dev->bo_cache.lock);
         simple_mtx_unlock(&dev->bo_cache.lock);
      }
      mock.willneed_calls++;
      mock.last_willneed_handle = handle;
      *retained = mock.madvise_retain;
   }
   return 0;
}

static void
init_mock_device(struct agx_device *dev)
{
   memset(dev, 0, sizeof(*dev));
   memset(&mock, 0, sizeof(mock));
   mock.madvise_retain = true;

   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);

   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);

   dev->guard_size = AIL_PAGESIZE;
   dev->sparse_ro_offset = UINT64_C(1) << 36;
   util_vma_heap_init(&dev->main_heap, UINT64_C(0x2000000000),
                      UINT64_C(1) << 36);

   dev->ops.bo_alloc = mock_bo_alloc;
   dev->ops.bo_bind = mock_bo_bind;
   dev->ops.bo_mmap = mock_bo_mmap;
   dev->ops.bo_munmap = mock_bo_munmap;
   dev->ops.bo_mmap_independent = true;
   dev->ops.bo_free = mock_bo_free;
   dev->ops.bo_madvise = mock_bo_madvise;
}

static void
finish_mock_device(struct agx_device *dev)
{
   mock.expect_bo_map_locked = false;
   agx_bo_cache_evict_all(dev);
   assert(dev->bo_cache.size == 0);
   assert(list_is_empty(&dev->bo_cache.lru));

   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
   simple_mtx_destroy(&dev->bo_mmap_lock);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
}

static void
test_lifo_bucket_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");
   struct agx_bo *bo3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo3");
   assert(bo1 && bo2 && bo3);

   const uint32_t h1 = bo1->handle;
   const uint32_t h2 = bo2->handle;
   const uint32_t h3 = bo3->handle;

   /* Put in order bo1, bo2, bo3. */
   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   agx_bo_unreference(&dev, bo3);
   assert(dev.bo_cache.size == 3 * sz);

   /* LIFO: most-recently-put BO must come back first. */
   struct agx_bo *f1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f1");
   struct agx_bo *f2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f2");
   struct agx_bo *f3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f3");
   assert(f1->handle == h3);
   assert(f2->handle == h2);
   assert(f3->handle == h1);
   assert(dev.bo_cache.size == 0);

   agx_bo_unreference(&dev, f1);
   agx_bo_unreference(&dev, f2);
   agx_bo_unreference(&dev, f3);
   finish_mock_device(&dev);
}

static void
test_lifo_avoids_purgeable_willneed(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   const size_t sz = 64 * 1024;
   struct agx_bo *old_bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "old");
   struct agx_bo *fresh_bo = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "fresh");
   const uint32_t old_h = old_bo->handle;
   const uint32_t fresh_h = fresh_bo->handle;

   agx_bo_unreference(&dev, old_bo);

   /* Age old_bo past AGX_BO_CACHE_ADVISE_NS (250 ms) while keeping it fresh
    * enough not to be evicted as stale (> 2 s). */
   simple_mtx_lock(&dev.bo_cache.lock);
   old_bo->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Putting fresh_bo triggers agx_bo_cache_advise_aged() on old_bo. */
   agx_bo_unreference(&dev, fresh_bo);
   assert(mock.dontneed_calls == 1);
   assert(mock.last_dontneed_handle == old_h);
   assert(old_bo->purgeable);
   assert(!fresh_bo->purgeable);

   /* LIFO fetch returns fresh_bo first with zero WILLNEED ioctls. */
   struct agx_bo *got1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got1");
   assert(got1->handle == fresh_h);
   assert(mock.willneed_calls == 0);

   /* Next fetch falls back to the older purgeable BO and reclaims it. */
   struct agx_bo *got2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got2");
   assert(got2->handle == old_h);
   assert(mock.willneed_calls == 1);
   assert(mock.last_willneed_handle == old_h);
   assert(!got2->purgeable);

   /* Also verify purged old_bo is skipped when a fresh entry exists, and freed
    * cleanly when eventually reached. */
   mock.madvise_retain = false;
   mock.willneed_calls = 0;
   mock.freed_count = 0;
   mock.expect_bo_map_locked = true;

   agx_bo_unreference(&dev, got2);
   simple_mtx_lock(&dev.bo_cache.lock);
   got2->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   agx_bo_unreference(&dev, got1);
   assert(got2->purgeable && !got1->purgeable);

   struct agx_bo *got3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got3");
   assert(got3->handle == fresh_h);
   assert(mock.willneed_calls == 0);
   assert(mock.freed_count == 0);

   /* Fetching again hits purged old_bo, frees it outside bo_cache.lock (under
    * bo_map_lock), and allocates a new BO. */
   struct agx_bo *got4 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "got4");
   assert(got4 != NULL);
   assert(got4->handle != old_h);
   assert(mock.willneed_calls == 1);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == old_h);

   agx_bo_unreference(&dev, got3);
   agx_bo_unreference(&dev, got4);
   finish_mock_device(&dev);
}

static void
test_lru_stale_eviction_drops_oldest(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_bo_map_locked = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");
   struct agx_bo *bo3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo3");
   struct agx_bo *bo4 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo4");
   const uint32_t h1 = bo1->handle;
   const uint32_t h2 = bo2->handle;
   const uint32_t h3 = bo3->handle;
   const uint32_t h4 = bo4->handle;

   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   agx_bo_unreference(&dev, bo3);

   /* Backdate only the oldest entry past the 2-second stale threshold. */
   simple_mtx_lock(&dev.bo_cache.lock);
   bo1->last_used -= 5;
   simple_mtx_unlock(&dev.bo_cache.lock);

   /* Putting bo4 triggers stale eviction: bo1 (oldest on LRU) must be evicted
    * and freed outside bo_cache.lock while bo2..bo4 remain cached. */
   agx_bo_unreference(&dev, bo4);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == h1);
   assert(dev.bo_cache.size == 3 * sz);

   /* Remaining entries still pop in LIFO order: bo4, bo3, bo2. */
   struct agx_bo *f1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f1");
   struct agx_bo *f2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f2");
   struct agx_bo *f3 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "f3");
   assert(f1->handle == h4);
   assert(f2->handle == h3);
   assert(f3->handle == h2);

   agx_bo_unreference(&dev, f1);
   agx_bo_unreference(&dev, f2);
   agx_bo_unreference(&dev, f3);
   finish_mock_device(&dev);
}

static void
test_lru_capacity_eviction_drops_oldest(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_bo_map_locked = true;

   /* Cache max size is 256 MiB. Put two 128 MiB BOs, then a 64 MiB BO. */
   struct agx_bo *bo1 = agx_bo_create(&dev, 128 * MIB, AIL_PAGESIZE, 0, "a");
   struct agx_bo *bo2 = agx_bo_create(&dev, 128 * MIB, AIL_PAGESIZE, 0, "b");
   struct agx_bo *bo3 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "c");
   const uint32_t h1 = bo1->handle;
   const uint32_t h2 = bo2->handle;
   const uint32_t h3 = bo3->handle;

   agx_bo_unreference(&dev, bo1);
   agx_bo_unreference(&dev, bo2);
   assert(dev.bo_cache.size == 256 * MIB);
   assert(mock.freed_count == 0);

   /* Putting bo3 must evict bo1 (oldest on LRU) outside bo_cache.lock. */
   agx_bo_unreference(&dev, bo3);
   assert(mock.freed_count == 1);
   assert(mock.freed_handles[0] == h1);
   assert(dev.bo_cache.size == 192 * MIB);

   struct agx_bo *f3 = agx_bo_create(&dev, 64 * MIB, AIL_PAGESIZE, 0, "fc");
   struct agx_bo *f2 = agx_bo_create(&dev, 128 * MIB, AIL_PAGESIZE, 0, "fb");
   assert(f3->handle == h3);
   assert(f2->handle == h2);

   agx_bo_unreference(&dev, f3);
   agx_bo_unreference(&dev, f2);
   finish_mock_device(&dev);
}

static void
test_idle_pending_wake_protocol(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* Set up idle_lock/idle_cond without spawning the background thread so the
    * test stays deterministic and sleep-free. */
   assert(mtx_init(&dev.bo_cache.idle_lock, mtx_plain) == thrd_success);
   assert(u_cnd_monotonic_init(&dev.bo_cache.idle_cond) == thrd_success);
   dev.bo_cache.idle_started = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo1 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo1");
   struct agx_bo *bo2 = agx_bo_create(&dev, sz, AIL_PAGESIZE, 0, "bo2");

   /* Slow path: idle_pending == false must acquire idle_lock and set it. */
   p_atomic_set(&dev.bo_cache.idle_pending, false);
   agx_bo_unreference(&dev, bo1);
   assert(p_atomic_read(&dev.bo_cache.idle_pending) == true);

   /* Fast path: when idle_pending is already true, put must not touch
    * idle_lock (holding idle_lock here would deadlock if it tried). */
   mtx_lock(&dev.bo_cache.idle_lock);
   agx_bo_unreference(&dev, bo2);
   assert(p_atomic_read(&dev.bo_cache.idle_pending) == true);
   mtx_unlock(&dev.bo_cache.idle_lock);

   dev.bo_cache.idle_started = false;
   u_cnd_monotonic_destroy(&dev.bo_cache.idle_cond);
   mtx_destroy(&dev.bo_cache.idle_lock);
   finish_mock_device(&dev);
}

static bool
deny_alloc(size_t size, void *data)
{
   unsigned *calls = data;
   (*calls)++;
   return false;
}

static void
test_ro_shadow_cache_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;

   const size_t sz = 64 * 1024;
   struct agx_bo *bo = agx_bo_create(&dev, sz, 64 * 1024, 0, "app");
   assert(bo && !bo->ro_shadow_bound);

   /* First bind maps the read-only shadow once and records the state. */
   assert(agx_bo_ensure_ro_shadow(&dev, bo) == 0);
   assert(bo->ro_shadow_bound);
   assert(mock.bind_calls == 1);
   assert(mock.last_bind.addr == agx_rw_addr_to_ro(&dev, bo->va->addr));
   assert(mock.last_bind.range == bo->size);
   assert(mock.last_bind.offset == 0);
   assert(mock.last_bind.handle == bo->uapi_handle);
   assert(mock.last_bind.flags == DRM_ASAHI_BIND_READ);

   /* Repeated ensure on the same BO skips VM_BIND. */
   assert(agx_bo_ensure_ro_shadow(&dev, bo) == 0);
   assert(mock.bind_calls == 1);

   /* Returning to cache and reusing preserves the RO shadow with zero binds. */
   const uint32_t cached_handle = bo->handle;
   agx_bo_unreference(&dev, bo);
   struct agx_bo *reused = agx_bo_create(&dev, sz, 64 * 1024, 0, "app2");
   assert(reused && reused->handle == cached_handle);
   assert(reused->ro_shadow_bound);
   assert(agx_bo_ensure_ro_shadow(&dev, reused) == 0);
   assert(mock.bind_calls == 1);

   /* Evicting and freeing clears the slot so a fresh BO binds again. */
   agx_bo_unreference(&dev, reused);
   agx_bo_cache_evict_all(&dev);
   assert(mock.freed_count == 1 && mock.freed_handles[0] == cached_handle);

   /* A failed shadow bind must leave ro_shadow_bound false so a retry binds. */
   struct agx_bo *fresh = agx_bo_create(&dev, sz, 64 * 1024, 0, "fresh");
   assert(fresh && !fresh->ro_shadow_bound);
   mock.bind_fail = true;
   assert(agx_bo_ensure_ro_shadow(&dev, fresh) != 0);
   assert(!fresh->ro_shadow_bound);
   assert(mock.bind_calls == 2);
   mock.bind_fail = false;
   assert(agx_bo_ensure_ro_shadow(&dev, fresh) == 0);
   assert(fresh->ro_shadow_bound);
   assert(mock.bind_calls == 3);
   agx_bo_unreference(&dev, fresh);

   /* Shareable/shared BOs take bo_map_lock cleanly and still bind once. */
   struct agx_bo *shared =
      agx_bo_create(&dev, sz, 64 * 1024, AGX_BO_SHAREABLE, "shared");
   assert(shared && !shared->ro_shadow_bound);
   assert(agx_bo_ensure_ro_shadow(&dev, shared) == 0);
   assert(shared->ro_shadow_bound);
   assert(mock.bind_calls == 4);
   assert(agx_bo_ensure_ro_shadow(&dev, shared) == 0);
   assert(mock.bind_calls == 4);
   agx_bo_unreference(&dev, shared);

   finish_mock_device(&dev);
}

static void
test_create_checked_admission_and_purged_miss(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   struct agx_bo *bo = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m");
   assert(bo);
   const uint32_t h = bo->handle;
   agx_bo_unreference(&dev, bo);

   /* Cache hit must succeed without invoking the admission callback. */
   unsigned check_calls = 0;
   unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *hit = agx_bo_create_checked(&dev, 64 * MIB, 64 * 1024, 0,
                                              "hit", deny_alloc, &check_calls);
   assert(hit && hit->handle == h);
   assert(check_calls == 0);
   assert(mock.alloc_calls == allocs_before);

   /* Cache miss must invoke admission check and stop before bo_alloc(). */
   struct agx_bo *miss = agx_bo_create_checked(&dev, 16 * MIB, 64 * 1024, 0,
                                               "miss", deny_alloc, &check_calls);
   assert(miss == NULL);
   assert(check_calls == 1);
   assert(mock.alloc_calls == allocs_before);

   /* A kernel-purged cached BO must be freed and still consult admission. */
   agx_bo_unreference(&dev, hit);
   simple_mtx_lock(&dev.bo_cache.lock);
   hit->cached_ns -= INT64_C(500) * 1000 * 1000;
   simple_mtx_unlock(&dev.bo_cache.lock);
   struct agx_bo *poke = agx_bo_create(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, "poke");
   agx_bo_unreference(&dev, poke);
   assert(hit->purgeable);

   mock.madvise_retain = false;
   check_calls = 0;
   allocs_before = mock.alloc_calls;
   struct agx_bo *purged_miss =
      agx_bo_create_checked(&dev, 64 * MIB, 64 * 1024, 0, "purged",
                            deny_alloc, &check_calls);
   assert(purged_miss == NULL);
   /* The idle "poke" BO is still cached, so the refusal evicts it and asks
    * once more. */
   assert(check_calls == 2);
   assert(mock.alloc_calls == allocs_before);
   assert(mock.freed_count == 2 && mock.freed_handles[0] == h);
   assert(dev.bo_cache.size == 0);

   finish_mock_device(&dev);
}

/* Admission that only fits once the BO cache holds nothing, like free system
 * memory that idle cached BOs are still using. */
struct cache_gated_admission {
   struct agx_device *dev;
   unsigned calls;
   bool cache_empty_at_call[4];
};

static bool
admit_when_cache_empty(size_t size, void *data)
{
   struct cache_gated_admission *a = data;
   simple_mtx_lock(&a->dev->bo_cache.lock);
   const bool empty = a->dev->bo_cache.size == 0;
   simple_mtx_unlock(&a->dev->bo_cache.lock);
   assert(a->calls < ARRAY_SIZE(a->cache_empty_at_call));
   a->cache_empty_at_call[a->calls++] = empty;
   return empty;
}

static void
test_create_checked_evicts_cache_before_refusing(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* 128 MiB sits idle in the cache; a 64 MiB request cannot reuse it. */
   struct agx_bo *cached = agx_bo_create(&dev, 128 * MIB, 64 * 1024, 0, "128m");
   assert(cached);
   const uint32_t h = cached->handle;
   agx_bo_unreference(&dev, cached);
   assert(dev.bo_cache.size == 128 * MIB);
   assert(!agx_bo_cache_has(&dev, 48 * MIB, 64 * 1024, 0));

   /* The first check refuses, the cache is evicted, the second check fits
    * and the BO is allocated. */
   struct cache_gated_admission a = {.dev = &dev};
   unsigned allocs_before = mock.alloc_calls;
   struct agx_bo *bo = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0,
                                             "after-evict",
                                             admit_when_cache_empty, &a);
   assert(bo && bo->size == 48 * MIB);
   assert(a.calls == 2);
   assert(!a.cache_empty_at_call[0] && a.cache_empty_at_call[1]);
   assert(mock.alloc_calls == allocs_before + 1);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == 1 && mock.freed_handles[0] == h);
   agx_bo_unreference(&dev, bo);
   agx_bo_cache_evict_all(&dev);

   /* Negative control: admission still refuses after eviction, so the call
    * returns NULL without reaching bo_alloc(). */
   cached = agx_bo_create(&dev, 128 * MIB, 64 * 1024, 0, "128m-again");
   const uint32_t h2 = cached->handle;
   agx_bo_unreference(&dev, cached);
   const unsigned freed_before = mock.freed_count;
   unsigned check_calls = 0;
   allocs_before = mock.alloc_calls;
   struct agx_bo *refused = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0,
                                                  "refused", deny_alloc,
                                                  &check_calls);
   assert(refused == NULL);
   assert(check_calls == 2);
   assert(mock.alloc_calls == allocs_before);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == freed_before + 1 &&
          mock.freed_handles[freed_before] == h2);

   /* With an empty cache there is nothing to free: one check, no retry. */
   check_calls = 0;
   refused = agx_bo_create_checked(&dev, 48 * MIB, 64 * 1024, 0, "refused-empty",
                                   deny_alloc, &check_calls);
   assert(refused == NULL);
   assert(check_calls == 1);
   assert(mock.alloc_calls == allocs_before);

   finish_mock_device(&dev);
}

static void
test_large_buckets_flag_isolation_and_cross_pot_reuse(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   /* Cache 16 MiB, 64 MiB, 128 MiB (flags=0) and 16 MiB (AGX_BO_WRITEBACK).
    * Total = 224 MiB <= 256 MiB cap -> zero evictions. */
   struct agx_bo *b16 = agx_bo_create(&dev, 16 * MIB, 64 * 1024, 0, "16m");
   struct agx_bo *b64 = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "64m");
   struct agx_bo *b128 = agx_bo_create(&dev, 128 * MIB, 64 * 1024, 0, "128m");
   struct agx_bo *b16_wb =
      agx_bo_create(&dev, 16 * MIB, 64 * 1024, AGX_BO_WRITEBACK, "16m-wb");
   const uint32_t h16 = b16->handle, h64 = b64->handle, h128 = b128->handle;
   const uint32_t h16_wb = b16_wb->handle;

   agx_bo_unreference(&dev, b16);
   agx_bo_unreference(&dev, b64);
   agx_bo_unreference(&dev, b128);
   agx_bo_unreference(&dev, b16_wb);
   assert(dev.bo_cache.size == 224 * MIB);
   assert(mock.freed_count == 0);

   /* Flag isolation + dedicated large buckets hit exact BOs. */
   struct agx_bo *g16_wb =
      agx_bo_create(&dev, 16 * MIB, 64 * 1024, AGX_BO_WRITEBACK, "g16-wb");
   struct agx_bo *g16 = agx_bo_create(&dev, 16 * MIB, 64 * 1024, 0, "g16");
   struct agx_bo *g64 = agx_bo_create(&dev, 64 * MIB, 64 * 1024, 0, "g64");
   struct agx_bo *g128 = agx_bo_create(&dev, 128 * MIB, 64 * 1024, 0, "g128");
   assert(g16_wb->handle == h16_wb);
   assert(g16->handle == h16);
   assert(g64->handle == h64);
   assert(g128->handle == h128);
   assert(dev.bo_cache.size == 0);

   agx_bo_unreference(&dev, g16_wb);
   agx_bo_unreference(&dev, g16);
   agx_bo_unreference(&dev, g64);
   agx_bo_unreference(&dev, g128);
   agx_bo_cache_evict_all(&dev);
   assert(dev.bo_cache.size == 0);

   /* Cross-POT <= 2x reuse: 6 MiB reuses cached 8 MiB, while 3 MiB misses. */
   struct agx_bo *b8 = agx_bo_create(&dev, 8 * MIB, 64 * 1024, 0, "8m");
   const uint32_t h8 = b8->handle;
   agx_bo_unreference(&dev, b8);
   assert(!agx_bo_cache_has(&dev, 3 * MIB, 64 * 1024, 0));
   assert(agx_bo_cache_has(&dev, 6 * MIB, 64 * 1024, 0));
   struct agx_bo *g6 = agx_bo_create(&dev, 6 * MIB, 64 * 1024, 0, "6m");
   assert(g6->handle == h8);
   agx_bo_unreference(&dev, g6);
   agx_bo_cache_evict_all(&dev);

   /* Uncacheable flags and > 256 MiB allocations bypass cache completely. */
   const unsigned freed_before = mock.freed_count;
   struct agx_bo *nc =
      agx_bo_create(&dev, 64 * 1024, 64 * 1024, AGX_BO_NO_CACHE, "nocache");
   struct agx_bo *sh =
      agx_bo_create(&dev, 64 * 1024, 64 * 1024, AGX_BO_SHARED, "shared");
   struct agx_bo *huge =
      agx_bo_create(&dev, 300 * MIB, 64 * 1024, 0, "huge");
   agx_bo_unreference(&dev, nc);
   agx_bo_unreference(&dev, sh);
   agx_bo_unreference(&dev, huge);
   assert(dev.bo_cache.size == 0);
   assert(mock.freed_count == freed_before + 3);
   assert(!agx_bo_cache_has(&dev, 64 * 1024, 64 * 1024, AGX_BO_NO_CACHE));
   assert(!agx_bo_cache_has(&dev, 300 * MIB, 64 * 1024, 0));

   finish_mock_device(&dev);
}

static void
test_mmap_offset_cache_propagation(void)
{
   struct agx_device dev;
   init_mock_device(&dev);

   struct agx_bo *bo = agx_bo_create(&dev, 64 * 1024, 64 * 1024, 0, "map");
   assert(bo && !bo->has_mmap_offset);

   /* First agx_bo_map() queries the mmap offset once and caches it on bo. */
   void *p1 = agx_bo_map(bo);
   assert(p1 != NULL);
   assert(bo->has_mmap_offset && bo->mmap_offset != 0);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 1);

   /* Simulate vkUnmapMemory + cache round trip: remap skips offset query. */
   bo->_map = NULL;
   bo->_map_size = 0;
   const uint32_t h = bo->handle;
   agx_bo_unreference(&dev, bo);
   struct agx_bo *reused = agx_bo_create(&dev, 64 * 1024, 64 * 1024, 0, "map2");
   assert(reused && reused->handle == h && reused->has_mmap_offset);

   void *p2 = agx_bo_map(reused);
   assert(p2 != NULL);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 2);

   /* Owned mapping also reuses the cached offset without another query. */
   size_t owned_size = 0;
   void *p3 = agx_bo_map_owned(reused, NULL, 0, &owned_size);
   assert(p3 != NULL && owned_size == reused->size);
   assert(mock.mmap_offset_queries == 1);
   assert(mock.mmap_calls == 3);
   agx_bo_unmap_owned(reused, p3, owned_size);
   assert(mock.munmap_calls == 1);

   agx_bo_unreference(&dev, reused);
   finish_mock_device(&dev);
}

/* Out of GPU memory, a pool hands out zeroed host memory at GPU address 0
 * with no BO and marks itself failed, instead of aborting; it allocates BOs
 * again once memory is back. */
static void
test_pool_alloc_failure(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "test", 0, false);

   struct agx_bo *bo = NULL;
   struct agx_ptr ok = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo);
   assert(bo && ok.gpu && !pool.failed);

   const size_t big = 1024 * 1024;
   mock.alloc_fail = true;
   struct agx_ptr sink = agx_pool_alloc_aligned_with_bo(&pool, big, 64, &bo);
   assert(pool.failed && !bo && sink.cpu && sink.gpu == 0);
   for (size_t i = 0; i < big; ++i)
      assert(((const uint8_t *)sink.cpu)[i] == 0);
   memset(sink.cpu, 0xff, big);

   static uint8_t data[1024 * 1024];
   assert(agx_pool_upload_aligned(&pool, data, sizeof(data), 64) == 0);

   assert(util_dynarray_num_elements(&pool.host, void *) == 1);
   mock.alloc_fail = false;
   mock.map_fail = true;
   assert(agx_pool_upload_aligned(&pool, data, sizeof(data), 64) == 0);
   assert(util_dynarray_num_elements(&pool.host, void *) == 1);
   assert(pool.transient_bo->va->addr == ok.gpu);
   mock.map_fail = false;
   pool.failed = false;
   struct agx_ptr again = agx_pool_alloc_aligned_with_bo(&pool, big, 64, &bo);
   assert(bo && again.gpu && !pool.failed);

   agx_pool_cleanup(&pool);
   finish_mock_device(&dev);
}

static void
test_scratch_map_failure(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   struct agx_scratch scratch;
   agx_scratch_init(&dev, &scratch);
   assert(agx_scratch_alloc(&scratch, 8, 1));
   struct agx_bo *old = scratch.buf;
   void *old_header = scratch.header;
   unsigned old_size = scratch.size_dwords;
   mock.map_fail = true;
   assert(!agx_scratch_alloc(&scratch, old_size * 2, 2));
   assert(scratch.buf == old && scratch.header == old_header);
   assert(scratch.size_dwords == old_size && scratch.subgroups == 1);
   mock.map_fail = false;
   assert(agx_scratch_alloc(&scratch, old_size * 2, 2));
   assert(scratch.buf != old);
   agx_scratch_fini(&scratch);
   finish_mock_device(&dev);
}

static void
test_willneed_runs_outside_bo_cache_lock(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.expect_willneed_unlocked = true;

   struct agx_bo *first = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "a");
   struct agx_bo *second = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "b");
   assert(first && second);

   agx_bo_unreference(&dev, first);
   agx_bo_unreference(&dev, second);

   /* Mark both cached entries purgeable so fetch must issue WILLNEED. */
   first->purgeable = true;
   second->purgeable = true;

   /* Case 1: retained BO reclaimed outside bo_cache.lock. */
   mock.madvise_retain = true;
   struct agx_bo *reused = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "c");
   assert(reused == second);
   assert(mock.willneed_calls == 1);

   /* Case 2: purged BO discarded outside bo_cache.lock, falling back to alloc. */
   mock.madvise_retain = false;
   mock.expect_bo_map_locked = true;
   struct agx_bo *fresh = agx_bo_create(&dev, 4 * AIL_PAGESIZE, 0, 0, "d");
   assert(fresh && fresh != first && fresh != second);
   assert(mock.willneed_calls == 2);
   mock.expect_bo_map_locked = false;

   agx_bo_unreference(&dev, reused);
   agx_bo_unreference(&dev, fresh);
   finish_mock_device(&dev);
}

static void
test_usc_vma_lock_independent_of_main_vma_lock(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));

   /* Holding main vma_lock must not block AGX_VA_USC allocation or free. */
   simple_mtx_lock(&dev.vma_lock);
   struct agx_va *usc_va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_USC, 0);
   assert(usc_va && usc_va->addr >= UINT64_C(0x100000000));
   agx_va_free(&dev, usc_va, false);
   simple_mtx_unlock(&dev.vma_lock);

   /* Holding usc_vma_lock must not block main_heap allocation or free. */
   simple_mtx_lock(&dev.usc_vma_lock);
   struct agx_va *main_va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(main_va && main_va->addr >= UINT64_C(0x2000000000));
   agx_va_free(&dev, main_va, false);
   simple_mtx_unlock(&dev.usc_vma_lock);

   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

static void
test_extra_user_heap_spill_and_sparse_isolation(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_finish(&dev.main_heap);

   /* Reproduce 96 GiB M2 Max user VA geometry. */
   const uint64_t raw_start = UINT64_C(0x1200000000);
   const uint64_t user_limit = UINT64_C(0x77ffff8000);
   const uint64_t main_start = UINT64_C(0x2000000000);
   const uint64_t main_size = UINT64_C(0x1000000000); /* 64 GiB */
   dev.main_heap_base = main_start;
   dev.main_heap_size = main_size;
   dev.sparse_ro_offset = main_size;
   util_vma_heap_init(&dev.main_heap, main_start, main_size);
   dev.extra_heap_initialized = agx_extra_user_heap_init(
      AGX_CHIP_G14X, &dev.extra_heap, raw_start, user_limit, main_start,
      main_size);
   assert(dev.extra_heap_initialized);
   dev.extra_heap_size = dev.extra_heap.free_size;

   /* Single process allocates 100 GiB of ordinary non-sparse VAs (past the
    * 64 GiB main_heap cap): first fills main_heap, then spills cleanly into
    * extra_heap without ever touching [main_start + main_size, main_start +
    * 2 * main_size). */
   const uint64_t chunk = (UINT64_C(1) << 30) - dev.guard_size;
   struct agx_va *vas[100];
   unsigned in_main = 0, in_extra = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(vas); ++i) {
      vas[i] = agx_va_alloc(&dev, chunk, AIL_PAGESIZE, 0, 0);
      assert(vas[i] != NULL);
      if (vas[i]->flags & AGX_VA_EXTRA) {
         assert(vas[i]->addr < main_start ||
                vas[i]->addr >= main_start + 2 * main_size);
         in_extra++;
      } else {
         assert(vas[i]->addr >= main_start &&
                vas[i]->addr + vas[i]->size_B <= main_start + main_size);
         in_main++;
      }
   }
   assert(in_main == 64 && in_extra == 36);

   /* Negative control: with main_heap exhausted, a sparse-alias VA must refuse
    * rather than spilling into extra_heap where +sparse_ro_offset is invalid. */
   assert(agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_SPARSE_ALIAS,
                       0) == NULL);

   /* Free one main_heap VA: sparse-alias allocation succeeds in main_heap and
    * carries a valid lower-half address (!agx_addr_is_ro). */
   agx_va_free(&dev, vas[0], false);
   vas[0] = NULL;
   struct agx_va *sparse = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_SPARSE_ALIAS, 0);
   assert(sparse != NULL);
   assert(!(sparse->flags & AGX_VA_EXTRA));
   assert(!agx_addr_is_ro(&dev, sparse->addr));
   agx_va_free(&dev, sparse, false);

   for (unsigned i = 1; i < ARRAY_SIZE(vas); ++i)
      agx_va_free(&dev, vas[i], false);
   assert(dev.main_heap.free_size == main_size);
   assert(dev.extra_heap.free_size == dev.extra_heap_size);

   util_vma_heap_finish(&dev.extra_heap);
   dev.extra_heap_initialized = false;
   finish_mock_device(&dev);
}

static uint64_t
scratch_header_core_blocklist(const void *header, unsigned core_id)
{
   /* Matches struct agx_helper_header in src/asahi/libagx/helper.h:
    * 8-byte header followed by 88-byte per-core records whose first field is
    * the 64-bit blocklist GPU VA. */
   uint64_t va = 0;
   memcpy(&va, (const uint8_t *)header + 8u + (size_t)core_id * 88u, sizeof(va));
   return va;
}

static void
test_scratch_max_log4_block(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = 1;
   dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   /* dwords in [98305, 131072] (3 * 32768 + 1 .. AGX_MAX_SCRATCH_DWORDS) must
    * stay at AGX_MAX_SCRATCH_BLOCK_LOG4 (6 -> 4 MiB blocks, 4 blocks, mask
    * 0x7f) instead of incrementing log4 to 7 (16 MiB block, mask 0xff). */
   const uint32_t cases[] = { 98305u, 131071u, 131072u };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      assert(agx_scratch_alloc(&scratch, cases[i], 1));
      assert(scratch.size_dwords == 131072u);
      assert(scratch.buf != NULL && scratch.buf->va != NULL);
      if (scratch.buf->align != 4 * MIB) {
         fprintf(stderr, "FAIL: dwords=%u got align=0x%zx expected 0x%llx\n",
                 cases[i], scratch.buf->align, (unsigned long long)(4 * MIB));
         exit(1);
      }

      const uint64_t bl_va = scratch_header_core_blocklist(scratch.header, 0);
      assert(bl_va >= scratch.buf->va->addr);
      const uint64_t bl_off = bl_va - scratch.buf->va->addr;
      assert(bl_off + 16u <= scratch.buf->size);
      uint32_t blocks[4];
      memcpy(blocks, (const uint8_t *)scratch.buf->_map + bl_off,
             sizeof(blocks));
      if ((blocks[0] & 0xffu) != 0x7fu || !blocks[1] || !blocks[2] ||
          !blocks[3]) {
         fprintf(stderr,
                 "FAIL: dwords=%u got blocks=[0x%x, 0x%x, 0x%x, 0x%x] "
                 "(mask=0x%x)\n",
                 cases[i], blocks[0], blocks[1], blocks[2], blocks[3],
                 blocks[0] & 0xffu);
         exit(1);
      }
      agx_scratch_fini(&scratch);
   }

   finish_mock_device(&dev);
}

static void
test_scratch_dwords_bounds(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   mock.alloc_va = true;
   mock.real_maps = true;
   dev.params.num_cores_per_cluster = 1;
   dev.params.num_clusters_total = 1;
   dev.params.core_masks[0] = 1;

   struct agx_scratch scratch;
   agx_scratch_init(&dev, &scratch);
   assert(agx_scratch_alloc(&scratch, 8, 1));
   struct agx_bo *old_buf = scratch.buf;
   const uint32_t old_size = scratch.size_dwords;

   /* Oversized requests must be rejected cleanly without truncating size,
    * wrapping DIV_ROUND_UP, or triggering C11 shift UB. */
   const uint32_t bad_dwords[] = { 131072u + 1u, 1u << 31, UINT32_MAX };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_dwords); ++i) {
      if (agx_scratch_alloc(&scratch, bad_dwords[i], 1)) {
         fprintf(stderr, "FAIL: accepted oversized dwords=%u (size=%u)\n",
                 bad_dwords[i], scratch.size_dwords);
         exit(1);
      }
      assert(scratch.buf == old_buf && scratch.size_dwords == old_size);
   }

   /* Bucket calculation must saturate at AGX_SPILL_SIZE_BUCKETS - 1 (15)
    * instead of wrapping DIV_ROUND_UP. */
   const uint32_t max_bucket = agx_scratch_get_bucket(UINT32_MAX);
   if (max_bucket != 15u) {
      fprintf(stderr, "FAIL: bucket(UINT32_MAX)=%u expected 15\n", max_bucket);
      exit(1);
   }
   assert(agx_scratch_get_bucket(131072u + 1u) == 15u);

   agx_scratch_fini(&scratch);
   finish_mock_device(&dev);
}

static void
test_scratch_core_mask_and_bounds(void)
{
   /* Case 1: core index >= 32 in 64-bit core_masks must not trigger 32-bit
    * BITFIELD_BIT shift UB and must populate hdr->cores[33].blocklist. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 36;
      dev.params.core_masks[0] = UINT64_C(1) << 33;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (scratch.num_cores != 1 || !agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: high core_mask bit 33 failed (num_cores=%u)\n",
                 scratch.num_cores);
         exit(1);
      }
      assert(scratch_header_core_blocklist(scratch.header, 33) != 0);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 2: num_clusters_total > DRM_ASAHI_MAX_CLUSTERS must clamp to
    * ARRAY_SIZE(core_masks) rather than reading core_masks out of bounds. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = DRM_ASAHI_MAX_CLUSTERS + 4;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (scratch.num_cores != 1 || !agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: oversized num_clusters_total failed (num_cores=%u)\n",
                 scratch.num_cores);
         exit(1);
      }
      assert(scratch_header_core_blocklist(scratch.header, 0) != 0);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 3: zero active cores must refuse allocation cleanly. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 0;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: allocated scratch with zero active cores\n");
         exit(1);
      }
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }
}

static void
test_scratch_va_and_null_guards(void)
{
   /* Case 1: NULL pointers must not crash. */
   assert(!agx_scratch_alloc(NULL, 8, 1));
   agx_scratch_init(NULL, NULL);
   agx_scratch_fini(NULL);

   /* Case 2: BO without VA (bo->va == NULL) must fail cleanly instead of
    * dereferencing NULL. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      mock.alloc_va = false;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: accepted BO without VA\n");
         exit(1);
      }
      assert(scratch.buf == NULL);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }

   /* Case 3: GPU VA >= 1 TiB (1ULL << 40) cannot fit in 32-bit >>8 hardware
    * blocklist fields and must be rejected rather than silently truncated. */
   {
      struct agx_device dev;
      init_mock_device(&dev);
      util_vma_heap_finish(&dev.main_heap);
      util_vma_heap_init(&dev.main_heap, UINT64_C(1) << 40, UINT64_C(1) << 30);
      mock.alloc_va = true;
      mock.real_maps = true;
      dev.params.num_clusters_total = 1;
      dev.params.num_cores_per_cluster = 1;
      dev.params.core_masks[0] = 1;

      struct agx_scratch scratch;
      agx_scratch_init(&dev, &scratch);
      if (agx_scratch_alloc(&scratch, 8, 1)) {
         fprintf(stderr, "FAIL: accepted >40-bit VA 0x%llx (truncated)\n",
                 (unsigned long long)scratch.buf->va->addr);
         exit(1);
      }
      assert(scratch.buf == NULL);
      agx_scratch_fini(&scratch);
      finish_mock_device(&dev);
   }
}

static void
test_va_size_overflow_and_zero(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: normal allocation includes guard_size and frees cleanly. */
   struct agx_va *ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(ok != NULL);
   assert(ok->addr >= dev.main_heap_base);
   assert(ok->size_B == AIL_PAGESIZE + dev.guard_size);
   agx_va_free(&dev, ok, false);
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 1: size_B + dev.guard_size uint64 wraparound must be
    * rejected rather than allocating a tiny wrapped VA. */
   const uint64_t wrap_to_page = UINT64_MAX - (dev.guard_size / 2) + 1;
   struct agx_va *wrapped = agx_va_alloc(&dev, wrap_to_page, AIL_PAGESIZE, 0, 0);
   if (wrapped != NULL) {
      fprintf(stderr,
              "FAIL: accepted wrapping size_B=0x%llx (got addr=0x%llx size_B=0x%llx)\n",
              (unsigned long long)wrap_to_page,
              (unsigned long long)wrapped->addr,
              (unsigned long long)wrapped->size_B);
      agx_va_free(&dev, wrapped, false);
      finish_mock_device(&dev);
      exit(1);
   }
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 2: size_B == 0 must be rejected cleanly both with and
    * without a guard page. */
   struct agx_va *zero = agx_va_alloc(&dev, 0, AIL_PAGESIZE, 0, 0);
   if (zero != NULL) {
      fprintf(stderr, "FAIL: accepted zero size_B with guard_size=%llu\n",
              (unsigned long long)dev.guard_size);
      agx_va_free(&dev, zero, false);
      finish_mock_device(&dev);
      exit(1);
   }
   const uint64_t saved_guard = dev.guard_size;
   dev.guard_size = 0;
   zero = agx_va_alloc(&dev, 0, AIL_PAGESIZE, 0, 0);
   if (zero != NULL) {
      fprintf(stderr, "FAIL: accepted zero size_B with guard_size=0\n");
      agx_va_free(&dev, zero, false);
      finish_mock_device(&dev);
      exit(1);
   }
   dev.guard_size = saved_guard;

   /* Negative control 3: AGX_VA_FIXED with fixed_va + total_size_B overflow
    * must be rejected cleanly. */
   const uint64_t high_fixed = UINT64_MAX - AIL_PAGESIZE + 1;
   struct agx_va *fixed_ovf =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, high_fixed);
   if (fixed_ovf != NULL) {
      fprintf(stderr, "FAIL: accepted overflowing fixed_va=0x%llx\n",
              (unsigned long long)high_fixed);
      agx_va_free(&dev, fixed_ovf, false);
      finish_mock_device(&dev);
      exit(1);
   }
   assert(dev.main_heap.free_size == initial_free);

   finish_mock_device(&dev);
}

static void
test_va_align_and_fixed_guards(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: aligned AGX_VA_FIXED allocation succeeds at the exact
    * requested address. */
   const uint64_t fixed_target = UINT64_C(0x2000100000);
   struct agx_va *fixed_ok = agx_va_alloc(
      &dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, fixed_target);
   assert(fixed_ok != NULL && fixed_ok->addr == fixed_target);
   agx_va_free(&dev, fixed_ok, false);
   assert(dev.main_heap.free_size == initial_free);

   /* align_B == 0 must return NULL instead of crashing with SIGFPE. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, 0, 0, 0) != NULL) {
      fprintf(stderr, "FAIL: accepted align_B == 0\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* Non-power-of-two align_B (including >32-bit values whose low 32 bits are
    * a power of two) must return NULL instead of aborting. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, 3, 0, 0) != NULL ||
       agx_va_alloc(&dev, AIL_PAGESIZE, 4096 + 1, 0, 0) != NULL ||
       agx_va_alloc(&dev, AIL_PAGESIZE, (UINT64_C(1) << 32) | AIL_PAGESIZE, 0,
                    0) != NULL) {
      fprintf(stderr, "FAIL: accepted non-power-of-two align_B\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* AGX_VA_FIXED requires non-zero, aligned fixed_va; non-fixed requires 0. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED, 0) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted AGX_VA_FIXED with fixed_va == 0\n");
      finish_mock_device(&dev);
      exit(1);
   }
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_FIXED,
                    fixed_target + 4096) != NULL) {
      fprintf(stderr, "FAIL: accepted misaligned AGX_VA_FIXED\n");
      finish_mock_device(&dev);
      exit(1);
   }
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, fixed_target) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted non-fixed alloc with non-zero fixed_va\n");
      finish_mock_device(&dev);
      exit(1);
   }

   assert(dev.main_heap.free_size == initial_free);
   finish_mock_device(&dev);
}

static void
test_va_uninitialized_heap_and_flags(void)
{
   struct agx_device dev;
   init_mock_device(&dev);
   const uint64_t initial_free = dev.main_heap.free_size;

   /* NULL device must not crash. */
   assert(agx_va_alloc(NULL, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0) == NULL);

   /* Positive control: once replay_heap is initialized, AGX_VA_CAPTURE_REPLAY
    * allocates inside replay_heap and frees cleanly. */
   const uint64_t replay_base = UINT64_C(0x3000000000);
   const uint64_t replay_size = UINT64_C(0x10000000);
   util_vma_heap_init(&dev.replay_heap, replay_base, replay_size);
   dev.replay_heap_initialized = true;
   struct agx_va *rep_ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                                        AGX_VA_CAPTURE_REPLAY, 0);
   assert(rep_ok != NULL && rep_ok->addr >= replay_base &&
          rep_ok->addr + rep_ok->size_B <= replay_base + replay_size);
   agx_va_free(&dev, rep_ok, false);
   assert(dev.replay_heap.free_size == replay_size);
   util_vma_heap_finish(&dev.replay_heap);
   memset(&dev.replay_heap, 0, sizeof(dev.replay_heap));
   dev.replay_heap_initialized = false;

   /* Uninitialized replay_heap must return NULL rather than abort/SIGSEGV. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_CAPTURE_REPLAY,
                    0) != NULL) {
      fprintf(stderr, "FAIL: accepted AGX_VA_CAPTURE_REPLAY on uninitialized heap\n");
      finish_mock_device(&dev);
      exit(1);
   }

   /* Caller-supplied AGX_VA_EXTRA and conflicting heap flags must return NULL. */
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_EXTRA, 0) !=
       NULL) {
      fprintf(stderr, "FAIL: accepted caller-supplied AGX_VA_EXTRA\n");
      finish_mock_device(&dev);
      exit(1);
   }

   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));
   util_vma_heap_init(&dev.replay_heap, replay_base, replay_size);
   dev.replay_heap_initialized = true;
   if (agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE,
                    AGX_VA_USC | AGX_VA_CAPTURE_REPLAY, 0) != NULL) {
      fprintf(stderr, "FAIL: accepted conflicting AGX_VA_USC | AGX_VA_CAPTURE_REPLAY\n");
      util_vma_heap_finish(&dev.replay_heap);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }
   util_vma_heap_finish(&dev.replay_heap);
   dev.replay_heap_initialized = false;
   util_vma_heap_finish(&dev.usc_heap);

   assert(dev.main_heap.free_size == initial_free);
   finish_mock_device(&dev);
}

static void
test_va_free_unbind_leak_and_guards(void)
{
   /* NULL dev/va must not crash. */
   agx_va_free(NULL, NULL, false);
   agx_va_free(NULL, NULL, true);

   struct agx_device dev;
   init_mock_device(&dev);
   util_vma_heap_init(&dev.usc_heap, UINT64_C(0x100000000), UINT64_C(0x10000000));
   const uint64_t initial_free = dev.main_heap.free_size;

   /* Positive control: normal unbind invokes bo_bind with RW+RO unbind ops and
    * recycles the VA range. */
   struct agx_va *ok = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(ok != NULL);
   const uint64_t ok_addr = ok->addr;
   mock.bind_calls = 0;
   mock.bind_fail = false;
   agx_va_free(&dev, ok, true);
   assert(mock.bind_calls == 2);
   assert(mock.last_bind.flags == DRM_ASAHI_BIND_UNBIND);
   assert(mock.last_bind.range == AIL_PAGESIZE);
   assert(mock.last_bind.addr == agx_rw_addr_to_ro(&dev, ok_addr));
   assert(dev.main_heap.free_size == initial_free);

   /* Negative control 1: failed bo_bind must quarantine the VA address (never
    * recycle it into main_heap) while STILL freeing struct agx_va on the host. */
   mock.bind_fail = true;
   const unsigned iters = 2048;
   const uint64_t free_before_fail = dev.main_heap.free_size;
   const struct mallinfo2 mi_before = mallinfo2();
   for (unsigned i = 0; i < iters; ++i) {
      struct agx_va *va = agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
      assert(va != NULL);
      agx_va_free(&dev, va, true);
   }
   const struct mallinfo2 mi_after = mallinfo2();
   mock.bind_fail = false;

   /* Every failed-unbind VA must stay quarantined in main_heap. */
   assert(dev.main_heap.free_size ==
          free_before_fail - (uint64_t)iters * (AIL_PAGESIZE + dev.guard_size));
   /* Host heap must not leak 2048 * sizeof(struct agx_va) (~64 KiB). */
   const size_t leaked = mi_after.uordblks > mi_before.uordblks
                            ? mi_after.uordblks - mi_before.uordblks
                            : 0;
   if (leaked >= 4096) {
      fprintf(stderr,
              "FAIL: failed unbind leaked %zu bytes over %u iterations\n",
              leaked, iters);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 2: unbind on AGX_VA_USC must not abort or unbind a bogus
    * RO shadow address. */
   struct agx_va *usc_va =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, AGX_VA_USC, 0);
   assert(usc_va != NULL);
   mock.bind_calls = 0;
   agx_va_free(&dev, usc_va, true);
   if (mock.bind_calls != 0) {
      fprintf(stderr, "FAIL: unbind on AGX_VA_USC called bo_bind (%u)\n",
              mock.bind_calls);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 3: corrupted size_B < guard_size must not underflow
    * bound_size_B or pass huge range to bo_bind. */
   struct agx_va *short_va = malloc(sizeof(*short_va));
   assert(short_va != NULL);
   *short_va = (struct agx_va){
      .flags = 0,
      .size_B = dev.guard_size - 1,
      .addr = UINT64_C(0x2000000000),
   };
   mock.bind_calls = 0;
   agx_va_free(&dev, short_va, true);
   if (mock.bind_calls != 0) {
      fprintf(stderr, "FAIL: size_B < guard_size called bo_bind (%u)\n",
              mock.bind_calls);
      util_vma_heap_finish(&dev.usc_heap);
      finish_mock_device(&dev);
      exit(1);
   }

   /* Negative control 4: NULL dev->ops.bo_bind with unbind=true must not
    * crash with SIGSEGV. */
   struct agx_va *nobind_va =
      agx_va_alloc(&dev, AIL_PAGESIZE, AIL_PAGESIZE, 0, 0);
   assert(nobind_va != NULL);
   dev.ops.bo_bind = NULL;
   agx_va_free(&dev, nobind_va, true);
   dev.ops.bo_bind = mock_bo_bind;

   /* Negative control 5: freeing a VA tagged with an uninitialized heap must
    * not crash with SIGSEGV/SIGABRT. */
   struct agx_va *orphan_replay = malloc(sizeof(*orphan_replay));
   assert(orphan_replay != NULL);
   *orphan_replay = (struct agx_va){
      .flags = AGX_VA_CAPTURE_REPLAY,
      .size_B = AIL_PAGESIZE + dev.guard_size,
      .addr = UINT64_C(0x3000000000),
   };
   agx_va_free(&dev, orphan_replay, false);

   util_vma_heap_finish(&dev.usc_heap);
   finish_mock_device(&dev);
}

int
main(int argc, char **argv)
{
   if (argc == 2) {
      if (!strcmp(argv[1], "--check-scratch-max-log4-block")) {
         test_scratch_max_log4_block();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-dwords-bounds")) {
         test_scratch_dwords_bounds();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-core-mask-and-bounds")) {
         test_scratch_core_mask_and_bounds();
         return 0;
      }
      if (!strcmp(argv[1], "--check-scratch-va-and-null-guards")) {
         test_scratch_va_and_null_guards();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-size-overflow-and-zero")) {
         test_va_size_overflow_and_zero();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-align-and-fixed-guards")) {
         test_va_align_and_fixed_guards();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-uninitialized-heap-and-flags")) {
         test_va_uninitialized_heap_and_flags();
         return 0;
      }
      if (!strcmp(argv[1], "--check-va-free-unbind-leak-and-guards")) {
         test_va_free_unbind_leak_and_guards();
         return 0;
      }
      fprintf(stderr, "unknown option: %s\n", argv[1]);
      return 2;
   }

   test_lifo_bucket_reuse();
   test_lifo_avoids_purgeable_willneed();
   test_lru_stale_eviction_drops_oldest();
   test_lru_capacity_eviction_drops_oldest();
   test_idle_pending_wake_protocol();
   test_ro_shadow_cache_reuse();
   test_create_checked_admission_and_purged_miss();
   test_create_checked_evicts_cache_before_refusing();
   test_large_buckets_flag_isolation_and_cross_pot_reuse();
   test_mmap_offset_cache_propagation();
   test_pool_alloc_failure();
   test_scratch_map_failure();
   test_scratch_max_log4_block();
   test_scratch_dwords_bounds();
   test_scratch_core_mask_and_bounds();
   test_scratch_va_and_null_guards();
   test_willneed_runs_outside_bo_cache_lock();
   test_usc_vma_lock_independent_of_main_vma_lock();
   test_extra_user_heap_spill_and_sparse_isolation();
   test_va_size_overflow_and_zero();
   test_va_align_and_fixed_guards();
   test_va_uninitialized_heap_and_flags();
   test_va_free_unbind_leak_and_guards();

   printf("agx bo cache: ok\n");
   return 0;
}
