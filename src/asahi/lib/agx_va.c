/*
 * Copyright 2024 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "agx_bo.h"
#include "agx_device.h"

static struct util_vma_heap *
agx_vma_heap(struct agx_device *dev, enum agx_va_flags flags,
             simple_mtx_t **lock_out)
{
   if (flags & AGX_VA_USC) {
      *lock_out = &dev->usc_vma_lock;
      return &dev->usc_heap;
   }
   *lock_out = &dev->vma_lock;
   if (flags & AGX_VA_EXTRA) {
      if (!dev->extra_heap_initialized)
         return NULL;
      return &dev->extra_heap;
   }
   if (flags & AGX_VA_CAPTURE_REPLAY) {
      if (!dev->replay_heap_initialized)
         return NULL;
      return &dev->replay_heap;
   }
   return &dev->main_heap;
}

struct agx_va *
agx_va_alloc(struct agx_device *dev, uint64_t size_B, uint64_t align_B,
             enum agx_va_flags flags, uint64_t fixed_va)
{
   if (!dev || size_B == 0 || !util_is_power_of_two_nonzero64(align_B))
      return NULL;

   if ((flags & AGX_VA_EXTRA) ||
       ((flags & AGX_VA_USC) && (flags & AGX_VA_CAPTURE_REPLAY)))
      return NULL;

   const bool is_fixed = (flags & AGX_VA_FIXED) != 0;
   if ((fixed_va != 0) != is_fixed)
      return NULL;
   if (is_fixed && (fixed_va & (align_B - 1)) != 0)
      return NULL;

   /* All allocations need a guard at the end to prevent overreads.
    *
    * TODO: Even with soft fault?
    */
   if (size_B > UINT64_MAX - dev->guard_size)
      return NULL;
   size_B += dev->guard_size;

   if (is_fixed && fixed_va > UINT64_MAX - size_B)
      return NULL;

   simple_mtx_t *lock = NULL;
   struct util_vma_heap *heap = agx_vma_heap(dev, flags, &lock);
   if (!heap)
      return NULL;

   /* Allocate bookkeeping before reserving an address so host-memory
    * failure cannot strand a reservation in either VA allocator. */
   struct agx_va *va = malloc(sizeof(*va));
   if (!va)
      return NULL;

   uint64_t addr = 0;
   const bool allow_extra =
      dev->extra_heap_initialized &&
      !(flags & (AGX_VA_USC | AGX_VA_CAPTURE_REPLAY | AGX_VA_FIXED |
                 AGX_VA_LOW | AGX_VA_SPARSE_ALIAS));

   {
      simple_mtx_lock(lock);
      if (is_fixed) {
         if (util_vma_heap_alloc_addr(heap, fixed_va, size_B))
            addr = fixed_va;
      } else {
         const bool high = heap->alloc_high;
         if (flags & AGX_VA_LOW)
            heap->alloc_high = false;
         addr = util_vma_heap_alloc(heap, size_B, align_B);
         heap->alloc_high = high;
         if (addr == 0 && allow_extra) {
            addr = util_vma_heap_alloc(&dev->extra_heap, size_B, align_B);
            if (addr != 0)
               flags |= AGX_VA_EXTRA;
         }
      }
      simple_mtx_unlock(lock);
   }

   if (addr == 0) {
      free(va);
      return NULL;
   }

   *va = (struct agx_va){
      .flags = flags,
      .size_B = size_B,
      .addr = addr,
   };
   return va;
}

void
agx_va_free(struct agx_device *dev, struct agx_va *va, bool unbind)
{
   if (!dev || !va)
      return;

   if (unbind) {
      /* Sparse/capture-replay VAs may contain a lower read-write mapping and
       * its upper read-only shadow. Clear both, including unbound holes, in
       * one VM_BIND transaction so neither half can survive VA reuse. If the
       * VA cannot safely be unbound or bo_bind fails, quarantine the address
       * in the VMA heap while still freeing the host bookkeeping object. */
      if ((va->flags & (AGX_VA_USC | AGX_VA_EXTRA)) ||
          va->size_B < dev->guard_size || !dev->ops.bo_bind) {
         free(va);
         return;
      }

      const uint64_t bound_size_B = va->size_B - dev->guard_size;
      if (bound_size_B == 0) {
         free(va);
         return;
      }

      struct drm_asahi_gem_bind_op ops[2] = {
         {
            .flags = DRM_ASAHI_BIND_UNBIND,
            .range = bound_size_B,
            .addr = va->addr,
         },
         {
            .flags = DRM_ASAHI_BIND_UNBIND,
            .range = bound_size_B,
            .addr = agx_rw_addr_to_ro(dev, va->addr),
         },
      };

      /* Do not recycle an address if either stale mapping could remain. */
      if (dev->ops.bo_bind(dev, ops, ARRAY_SIZE(ops))) {
         free(va);
         return;
      }
   }

   if (va->size_B > 0) {
      simple_mtx_t *lock = NULL;
      struct util_vma_heap *heap = agx_vma_heap(dev, va->flags, &lock);
      if (heap) {
         simple_mtx_lock(lock);
         util_vma_heap_free(heap, va->addr, va->size_B);
         simple_mtx_unlock(lock);
      }
   }
   free(va);
}
