/*
 * Copyright 2018 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 *
 */

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pool.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "util/u_math.h"

/* Transient command stream pooling: command stream uploads try to simply copy
 * into wherever we left off. If there isn't space, we allocate a new entry
 * into the pool and copy there */

#define POOL_SLAB_SIZE (256 * 1024)

static struct agx_bo *
agx_pool_alloc_backing(struct agx_pool *pool, size_t bo_sz, unsigned align)
{
   if (!pool || !pool->dev || bo_sz == 0)
      return NULL;

   struct agx_bo *bo =
      agx_bo_create(pool->dev, bo_sz, align, pool->create_flags, pool->label);

   if (unlikely(bo == NULL))
      return NULL;

   if (!bo->va || bo->size < bo_sz ||
       (align && (bo->va->addr & ((uint64_t)align - 1)) != 0) ||
       !agx_bo_map(bo)) {
      agx_bo_unreference(pool->dev, bo);
      return NULL;
   }

   util_dynarray_append(&pool->bos, bo);
   pool->transient_bo = bo;
   pool->transient_offset = 0;

   return bo;
}

void
agx_pool_init(struct agx_pool *pool, struct agx_device *dev, const char *label,
              unsigned create_flags, bool prealloc)
{
   if (!pool)
      return;

   memset(pool, 0, sizeof(*pool));
   pool->dev = dev;
   pool->create_flags = create_flags;
   pool->label = label;
   pool->bos = UTIL_DYNARRAY_INIT;
   pool->host = UTIL_DYNARRAY_INIT;

   if (prealloc && dev)
      agx_pool_alloc_backing(pool, POOL_SLAB_SIZE, 0);
}

void
agx_pool_cleanup(struct agx_pool *pool)
{
   if (!pool)
      return;

   if (pool->dev) {
      util_dynarray_foreach(&pool->bos, struct agx_bo *, bo) {
         agx_bo_unreference(pool->dev, *bo);
      }
   }

   util_dynarray_fini(&pool->bos);

   util_dynarray_foreach(&pool->host, void *, mem) {
      free(*mem);
   }

   util_dynarray_fini(&pool->host);
   pool->transient_bo = NULL;
   pool->transient_offset = 0;
   pool->failed = false;
}

/* Out of GPU memory: mark the pool failed and return zeroed host memory of sz
 * bytes, so the caller can finish what it is recording without a check at
 * every allocation. Its GPU address is 0 and it has no BO. The owner drops
 * whatever it recorded since the failure (an OpenGL batch) or treats a 0
 * address as the error (a long-lived cache), so the GPU never reads it.
 * Host allocation failure is fatal, as everywhere else in Mesa.
 */
void *
agx_pool_fail(struct agx_pool *pool, size_t sz)
{
   if (!pool)
      return NULL;

   void *mem = calloc(1, MAX2(sz, 1));
   if (!mem)
      abort();

   util_dynarray_append(&pool->host, mem);
   pool->failed = true;
   return mem;
}

static struct agx_ptr
agx_pool_try_alloc_aligned_with_bo(struct agx_pool *pool, size_t sz,
                                   unsigned alignment, struct agx_bo **out_bo)
{
   if (!pool || !pool->dev || !util_is_power_of_two_nonzero(alignment)) {
      if (out_bo)
         *out_bo = NULL;
      if (pool)
         pool->failed = true;
      return (struct agx_ptr){0};
   }

   /* Find or create a suitable BO */
   struct agx_bo *bo = pool->transient_bo;
   const size_t align_mask = (size_t)alignment - 1;
   const size_t rem = pool->transient_offset & align_mask;
   const size_t pad = rem ? ((size_t)alignment - rem) : 0;
   size_t offset = 0;

   const bool fits_current =
      bo != NULL && bo->va != NULL &&
      (bo->va->addr & (uint64_t)align_mask) == 0 &&
      pool->transient_offset <= bo->size &&
      pad <= bo->size - pool->transient_offset &&
      sz <= bo->size - (pool->transient_offset + pad);

   if (likely(fits_current)) {
      offset = pool->transient_offset + pad;
   } else {
      if (sz > SIZE_MAX - (AIL_PAGESIZE - 1)) {
         if (out_bo)
            *out_bo = NULL;
         pool->failed = true;
         return (struct agx_ptr){0};
      }

      const size_t bo_sz =
         ALIGN_POT(MAX2((size_t)POOL_SLAB_SIZE, sz), AIL_PAGESIZE);
      struct agx_bo *fresh = agx_pool_alloc_backing(pool, bo_sz, alignment);

      if (unlikely(fresh == NULL)) {
         if (out_bo)
            *out_bo = NULL;

         pool->failed = true;
         return (struct agx_ptr){0};
      }

      bo = fresh;
      offset = 0;
   }

   void *map = agx_bo_map(bo);
   if (unlikely(map == NULL)) {
      if (out_bo)
         *out_bo = NULL;
      pool->failed = true;
      return (struct agx_ptr){0};
   }

   pool->transient_offset = offset + sz;

   struct agx_ptr ret = {
      .cpu = (uint8_t *)map + offset,
      .gpu = bo->va->addr + offset,
   };

   if (out_bo)
      *out_bo = bo;

   return ret;
}

struct agx_ptr
agx_pool_alloc_aligned_with_bo(struct agx_pool *pool, size_t sz,
                               unsigned alignment, struct agx_bo **out_bo)
{
   if (!pool) {
      if (out_bo)
         *out_bo = NULL;
      return (struct agx_ptr){0};
   }

   struct agx_ptr ptr =
      agx_pool_try_alloc_aligned_with_bo(pool, sz, alignment, out_bo);
   if (!ptr.cpu)
      ptr.cpu = agx_pool_fail(pool, sz);
   return ptr;
}

static unsigned
agx_pool_upload_alignment(size_t sz)
{
   if (sz <= 1)
      return 1u;
   if (sz >= AIL_PAGESIZE)
      return AIL_PAGESIZE;

   unsigned align = 1u;
   while (align < sz)
      align <<= 1;
   return align;
}

uint64_t
agx_pool_upload(struct agx_pool *pool, const void *data, size_t sz)
{
   return agx_pool_upload_aligned(pool, data, sz,
                                  agx_pool_upload_alignment(sz));
}

uint64_t
agx_pool_upload_aligned_with_bo(struct agx_pool *pool, const void *data,
                                size_t sz, unsigned alignment,
                                struct agx_bo **bo)
{
   if (!pool || (sz > 0 && !data)) {
      if (bo)
         *bo = NULL;
      if (pool)
         pool->failed = true;
      return 0;
   }

   struct agx_bo *local_bo = NULL;
   struct agx_bo **out_bo = bo != NULL ? bo : &local_bo;
   struct agx_ptr transfer =
      agx_pool_try_alloc_aligned_with_bo(pool, sz, alignment, out_bo);
   if (!transfer.cpu)
      return 0;

   if (sz > 0)
      memcpy(transfer.cpu, data, sz);
   if (*out_bo)
      agx_bo_assert_range(*out_bo, transfer.gpu - (*out_bo)->va->addr, sz);
   return transfer.gpu;
}
