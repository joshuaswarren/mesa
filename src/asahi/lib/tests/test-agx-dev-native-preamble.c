/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* agx_dev_native_compute_preamble(): the chip table's qualified chips, plus G15 whose
 * firmware takes the spill-carrying compute launch, which the kernel reports
 * as DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH. The HAL generation does not
 * decide it. */

#include "agx_bo.h"
#include "agx_device.h"
#include "pool.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;
static unsigned checks;

#define CHECK(condition)                                                       \
   do {                                                                        \
      checks++;                                                                \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static void
device(struct agx_device *dev, enum agx_chip chip, uint64_t features,
       uint32_t hal)
{
   *dev = (struct agx_device){0};
   dev->chip = chip;
   dev->params.features = features;
   dev->params.gpu_hal_generation = hal;
}

struct pool_mock_state {
   uint32_t next_handle;
   uint64_t next_va;
   unsigned alloc_calls;
   unsigned free_calls;
   bool alloc_va;
   bool alloc_fail;
};

static struct pool_mock_state pool_mock;

static struct agx_bo *
pool_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                   enum agx_bo_flags flags, struct agx_va *va)
{
   (void)va;
   pool_mock.alloc_calls++;
   if (pool_mock.alloc_fail || size > (64u * 1024u * 1024u))
      return NULL;

   const uint32_t handle = ++pool_mock.next_handle;
   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   if (pool_mock.alloc_va) {
      const uint64_t effective_align =
         align > AIL_PAGESIZE ? align : (uint64_t)AIL_PAGESIZE;
      bo->va = agx_va_alloc(dev, size, effective_align, AGX_VA_LOW, 0);
      if (!bo->va)
         abort();
   }
   return bo;
}

static void
pool_mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                  size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
   if (!bo->_map)
      abort();
}

static void
pool_mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
pool_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
   pool_mock.free_calls++;
}

static int
pool_mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                     bool *retained)
{
   (void)dev;
   (void)handle;
   (void)dontneed;
   if (retained)
      *retained = true;
   return 0;
}

static int
pool_mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                  uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
pool_mock_device_init(struct agx_device *dev)
{
   memset(dev, 0, sizeof(*dev));
   memset(&pool_mock, 0, sizeof(pool_mock));
   pool_mock.alloc_va = true;
   /* Start on an odd 16 KiB page (0x10004000) so alignments > 16 KiB fail
    * unless agx_pool explicitly passes the requested alignment to bo_alloc. */
   pool_mock.next_va = UINT64_C(0x10004000);

   dev->fd = -1;
   dev->guard_size = AIL_PAGESIZE;
   dev->ops.bo_alloc = pool_mock_bo_alloc;
   dev->ops.bo_mmap = pool_mock_bo_mmap;
   dev->ops.bo_munmap = pool_mock_bo_munmap;
   dev->ops.bo_free = pool_mock_bo_free;
   dev->ops.bo_madvise = pool_mock_bo_madvise;
   dev->ops.bo_bind = pool_mock_bo_bind;

   simple_mtx_init(&dev->bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->vma_lock, mtx_plain);
   simple_mtx_init(&dev->usc_vma_lock, mtx_plain);
   util_sparse_array_init(&dev->bo_map, sizeof(struct agx_bo), 64);
   list_inithead(&dev->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->bo_cache.buckets); ++i)
      list_inithead(&dev->bo_cache.buckets[i]);
   util_vma_heap_init(&dev->main_heap, UINT64_C(0x10004000),
                      UINT64_C(0x40000000));
}

static void
pool_mock_device_finish(struct agx_device *dev)
{
   agx_bo_cache_evict_all(dev);
   util_vma_heap_finish(&dev->main_heap);
   util_sparse_array_finish(&dev->bo_map);
   simple_mtx_destroy(&dev->usc_vma_lock);
   simple_mtx_destroy(&dev->vma_lock);
   simple_mtx_destroy(&dev->bo_cache.lock);
   simple_mtx_destroy(&dev->bo_map_lock);
}

static void
check_pool_upload_shift_ub(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-shift-ub", 0, false);

   /* Positive controls: small upload aligns to next POT; >16 KiB upload aligns
    * to page size and copies bytes intact. */
   const uint8_t small_src[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
   const uint64_t gpu_small = agx_pool_upload(&pool, small_src, sizeof(small_src));
   CHECK(gpu_small != 0 && (gpu_small & 15u) == 0 && !pool.failed);
   CHECK(pool.transient_bo && pool.transient_bo->_map &&
         memcmp(pool.transient_bo->_map, small_src, sizeof(small_src)) == 0);

   uint8_t *med_src = malloc(20000);
   CHECK(med_src != NULL);
   if (med_src) {
      memset(med_src, 0x3c, 20000);
      const uint64_t gpu_med = agx_pool_upload(&pool, med_src, 20000);
      CHECK(gpu_med != 0 && (gpu_med & (AIL_PAGESIZE - 1)) == 0 && !pool.failed);
      free(med_src);
   }

   /* Negative control: sizes > 1 GiB / 2 GiB / 4 GiB must not trigger C11
    * shift UB or 32-bit truncation in util_next_power_of_two(sz). */
   pool_mock.alloc_fail = true;
   const uint8_t dummy = 0x77;
   CHECK(agx_pool_upload(&pool, &dummy, (size_t)0x40000001u) == 0 && pool.failed);
   pool.failed = false;
   CHECK(agx_pool_upload(&pool, &dummy, (size_t)0x80000001u) == 0 && pool.failed);
   pool.failed = false;
   if (sizeof(size_t) > sizeof(uint32_t)) {
      CHECK(agx_pool_upload(&pool, &dummy, (size_t)1u << 32) == 0 && pool.failed);
   }

   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_align_zero_and_large(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-align", 0, false);

   /* Positive control: first 64B allocation sits at odd 16 KiB VA 0x10004000. */
   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 64, &bo1);
   CHECK(bo1 != NULL && p1.cpu != NULL && p1.gpu != 0 && !pool.failed);
   CHECK((p1.gpu & 63u) == 0);
   memset(p1.cpu, 0x5a, 64);

   /* Negative control A: alignment > 16 KiB (32 KiB) must not return a
    * 16 KiB-only VA from either the existing odd-page slab or a fresh slab. */
   struct agx_bo *bo2 = NULL;
   struct agx_ptr p2 = agx_pool_alloc_aligned_with_bo(&pool, 64, 32768, &bo2);
   CHECK(bo2 != NULL && p2.cpu != NULL && p2.gpu != 0 && !pool.failed);
   CHECK((p2.gpu & 32767u) == 0);
   CHECK(bo2->align >= 32768u);

   /* Negative control B: alignment == 0, non-POT, and oversized (> 2^30)
    * non-POT alignments must fail cleanly without shifting UB or overwriting
    * offset 0 of the active BO. */
   const uint8_t payload[16] = {0xa5};
   const size_t off_before = pool.transient_offset;
   struct agx_bo *bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload), 0,
                                         &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload), 3,
                                         &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   bo_bad = bo2;
   CHECK(agx_pool_upload_aligned_with_bo(&pool, payload, sizeof(payload),
                                         0x80000001u, &bo_bad) == 0);
   CHECK(bo_bad == NULL && pool.failed && pool.transient_offset == off_before);

   pool.failed = false;
   struct agx_ptr sink = agx_pool_alloc_aligned_with_bo(&pool, 16, 0, &bo_bad);
   CHECK(sink.cpu != NULL && sink.gpu == 0 && bo_bad == NULL && pool.failed);
   CHECK(pool.transient_offset == off_before);

   /* Verify the original live allocation was never overwritten. */
   for (unsigned i = 0; i < 64; ++i)
      CHECK(((const uint8_t *)p1.cpu)[i] == 0x5a);

   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_size_overflow_and_slab_bounds(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-overflow", 0, false);

   /* Positive control 1: exact slab fill (offset + sz == POOL_SLAB_SIZE)
    * fits in the existing BO without forcing an extra slab. */
   struct agx_bo *bo1 = NULL;
   struct agx_ptr p1 = agx_pool_alloc_aligned_with_bo(&pool, 64, 16, &bo1);
   CHECK(bo1 != NULL && p1.gpu != 0 && !pool.failed);
   const unsigned allocs_after_first = pool_mock.alloc_calls;

   struct agx_bo *bo_exact = NULL;
   struct agx_ptr p_exact = agx_pool_alloc_aligned_with_bo(
      &pool, (256u * 1024u) - 64u, 16, &bo_exact);
   CHECK(bo_exact == bo1 && p_exact.gpu == p1.gpu + 64u && !pool.failed);
   CHECK(pool_mock.alloc_calls == allocs_after_first);

   /* Positive control 2: oversized slab (> 256 KiB) reuses its own trailing
    * page-aligned capacity up to bo->size instead of hardcoding 256 KiB. */
   struct agx_bo *bo_big = NULL;
   const size_t big_sz = 300u * 1024u;
   struct agx_ptr p_big = agx_pool_alloc_aligned_with_bo(&pool, big_sz, 16, &bo_big);
   CHECK(bo_big != NULL && bo_big != bo1 && p_big.gpu != 0 && !pool.failed);
   const unsigned allocs_after_big = pool_mock.alloc_calls;

   struct agx_bo *bo_tail = NULL;
   struct agx_ptr p_tail = agx_pool_alloc_aligned_with_bo(&pool, 64, 16, &bo_tail);
   CHECK(bo_tail == bo_big && p_tail.gpu == p_big.gpu + big_sz && !pool.failed);
   CHECK(pool_mock.alloc_calls == allocs_after_big);

   /* Negative control: size_t wraparound in offset + sz and ALIGN_POT(sz, 16K)
    * must be rejected before accessing the active BO or calling bo_alloc. */
   struct agx_pool ovf_pool;
   agx_pool_init(&ovf_pool, &dev, "pool-wrap", 0, false);
   struct agx_bo *bo_w = NULL;
   struct agx_ptr p_w = agx_pool_alloc_aligned_with_bo(&ovf_pool, 64, 16, &bo_w);
   CHECK(bo_w != NULL && p_w.gpu != 0 && !ovf_pool.failed);

   const uint8_t payload[16] = {0x11};
   const size_t off_before = ovf_pool.transient_offset;
   const unsigned allocs_before = pool_mock.alloc_calls;
   struct agx_bo *bo_ovf = bo_w;
   CHECK(agx_pool_upload_aligned_with_bo(&ovf_pool, payload,
                                         SIZE_MAX - off_before + 1, 16,
                                         &bo_ovf) == 0);
   CHECK(bo_ovf == NULL && ovf_pool.failed);
   CHECK(ovf_pool.transient_offset == off_before);
   CHECK(pool_mock.alloc_calls == allocs_before);

   ovf_pool.failed = false;
   bo_ovf = bo_w;
   CHECK(agx_pool_upload_aligned_with_bo(&ovf_pool, payload, SIZE_MAX - 8, 16,
                                         &bo_ovf) == 0);
   CHECK(bo_ovf == NULL && ovf_pool.failed);
   CHECK(ovf_pool.transient_offset == off_before);
   CHECK(pool_mock.alloc_calls == allocs_before);

   agx_pool_cleanup(&ovf_pool);
   agx_pool_cleanup(&pool);
   pool_mock_device_finish(&dev);
}

static void
check_pool_null_va_and_cleanup(void)
{
   struct agx_device dev;
   pool_mock_device_init(&dev);

   const uint8_t payload[16] = {0x42};

   /* Negative control A: NULL pool / NULL dev guards. */
   agx_pool_init(NULL, &dev, "null", 0, true);
   agx_pool_cleanup(NULL);
   CHECK(agx_pool_upload(NULL, payload, sizeof(payload)) == 0);
   struct agx_bo *bo_out = (struct agx_bo *)(uintptr_t)0x1;
   struct agx_ptr p_null = agx_pool_alloc_aligned_with_bo(NULL, 16, 16, &bo_out);
   CHECK(p_null.cpu == NULL && p_null.gpu == 0 && bo_out == NULL);

   struct agx_pool no_dev;
   agx_pool_init(&no_dev, NULL, "no-dev", 0, true);
   CHECK(agx_pool_upload_aligned(&no_dev, payload, sizeof(payload), 16) == 0);
   CHECK(no_dev.failed);
   agx_pool_cleanup(&no_dev);

   /* Negative control B: BO with va == NULL must be rejected cleanly without
    * crashing on bo->va->addr. */
   struct agx_pool pool;
   agx_pool_init(&pool, &dev, "pool-va-null", 0, false);
   pool_mock.alloc_va = false;
   CHECK(agx_pool_upload_aligned(&pool, payload, sizeof(payload), 16) == 0);
   CHECK(pool.failed && pool.transient_bo == NULL);

   /* Positive control: once VA allocation works again and the synthetic
    * VA-less BO is evicted from cache, the pool recovers cleanly. */
   agx_bo_cache_evict_all(&dev);
   pool_mock.alloc_va = true;
   pool.failed = false;
   const uint64_t ok_gpu =
      agx_pool_upload_aligned(&pool, payload, sizeof(payload), 16);
   CHECK(ok_gpu != 0 && !pool.failed && pool.transient_bo != NULL);

   /* Negative control C: NULL data with sz > 0 must not crash in memcpy or
    * advance transient_offset; sz == 0 with NULL data succeeds cleanly. */
   const size_t off_before = pool.transient_offset;
   CHECK(agx_pool_upload_aligned(&pool, NULL, 16, 16) == 0);
   CHECK(pool.failed && pool.transient_offset == off_before);
   pool.failed = false;
   const uint64_t zero_gpu = agx_pool_upload_aligned(&pool, NULL, 0, 16);
   CHECK(zero_gpu != 0 && !pool.failed);

   /* Negative control D: agx_pool_cleanup() must clear transient_bo and
    * transient_offset and be safe to call twice. */
   agx_pool_cleanup(&pool);
   CHECK(pool.transient_bo == NULL && pool.transient_offset == 0 && !pool.failed);
   agx_pool_cleanup(&pool);

   pool_mock_device_finish(&dev);
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-pool-upload-shift-ub")) {
         check_pool_upload_shift_ub();
      } else if (!strcmp(argv[1], "--check-pool-align-zero-and-large")) {
         check_pool_align_zero_and_large();
      } else if (!strcmp(argv[1], "--check-pool-size-overflow-and-slab-bounds")) {
         check_pool_size_overflow_and_slab_bounds();
      } else if (!strcmp(argv[1], "--check-pool-null-va-and-cleanup")) {
         check_pool_null_va_and_cleanup();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      if (failures) {
         fprintf(stderr, "%s: %u of %u checks failed\n", argv[1], failures,
                 checks);
         return 1;
      }
      printf("%s: %u checks passed\n", argv[1], checks);
      return 0;
   }

   const uint64_t bit = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   struct agx_device dev;

   /* G15G: legacy firmware has no preamble; the spill-carrying launch
    * turns both compute and graphics preambles on, whatever the HAL generation
    * reports. */
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_g15_spill_launch(&dev) && !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(!agx_dev_g15_spill_launch(&dev) && !agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_g15_spill_launch(&dev) && agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));

   /* The other G15 parts follow the same firmware fact. */
   device(&dev, AGX_CHIP_G15S, 0, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev));
   device(&dev, AGX_CHIP_G15S, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev));

   /* Qualified chips keep their preamble without the bit; the bit means
    * nothing off G15. */
   device(&dev, AGX_CHIP_G16G, 0, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));
   device(&dev, AGX_CHIP_G17P, bit, DRM_ASAHI_GPU_HAL_200);
   CHECK(agx_dev_native_compute_preamble(&dev) &&
         agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));
   device(&dev, AGX_CHIP_G14G, bit, DRM_ASAHI_GPU_HAL_LEGACY);
   CHECK(!agx_dev_native_compute_preamble(&dev) &&
         !agx_dev_native_graphics_preamble(&dev) && !agx_dev_g15_spill_launch(&dev));

   /* Packers accept a constant program on every native AGX3B chip. */
   CHECK(agx_chip_supports_cprog(AGX_CHIP_G15G) &&
         agx_chip_supports_cprog(AGX_CHIP_G15S) &&
         agx_chip_supports_cprog(AGX_CHIP_G16G) &&
         agx_chip_supports_cprog(AGX_CHIP_G17P) &&
         !agx_chip_supports_cprog(AGX_CHIP_G14G));

   check_pool_upload_shift_ub();
   check_pool_align_zero_and_large();
   check_pool_size_overflow_and_slab_bounds();
   check_pool_null_va_and_cleanup();

   if (failures) {
      fprintf(stderr, "agx_dev_native_compute_preamble: %u of %u checks failed\n",
              failures, checks);
      return 1;
   }
   printf("agx_dev_native_compute_preamble: %u checks passed\n", checks);
   return 0;
}
