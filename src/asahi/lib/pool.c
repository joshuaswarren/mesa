/*
 * Copyright 2018 Alyssa Rosenzweig
 * Copyright 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include "pool.h"
#include "agx_bo.h"
#include "agx_device.h"

/* Transient command stream pooling: command stream uploads try to simply copy
 * into wherever we left off. If there isn't space, we allocate a new entry
 * into the pool and copy there */

#define POOL_SLAB_SIZE (256 * 1024)

static struct agx_bo *
agx_pool_alloc_backing(struct agx_pool *pool, size_t bo_sz)
{
   struct agx_bo *bo =
      agx_bo_create(pool->dev, bo_sz, 0, pool->create_flags, pool->label);

   if (unlikely(bo == NULL))
      return NULL;

   if (!agx_bo_map(bo)) {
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
   memset(pool, 0, sizeof(*pool));
   pool->dev = dev;
   pool->create_flags = create_flags;
   pool->label = label;
   pool->bos = UTIL_DYNARRAY_INIT;
   pool->host = UTIL_DYNARRAY_INIT;

   if (prealloc)
      agx_pool_alloc_backing(pool, POOL_SLAB_SIZE);
}

void
agx_pool_cleanup(struct agx_pool *pool)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, bo) {
      agx_bo_unreference(pool->dev, *bo);
   }

   util_dynarray_fini(&pool->bos);

   util_dynarray_foreach(&pool->host, void *, mem) {
      free(*mem);
   }

   util_dynarray_fini(&pool->host);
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
   assert(alignment == util_next_power_of_two(alignment));

   /* Find or create a suitable BO */
   struct agx_bo *bo = pool->transient_bo;
   unsigned offset = ALIGN_POT(pool->transient_offset, alignment);

   /* If we don't fit, allocate a new backing */
   if (unlikely(bo == NULL || (offset + sz) >= POOL_SLAB_SIZE)) {
      struct agx_bo *fresh = agx_pool_alloc_backing(
         pool, ALIGN_POT(MAX2(POOL_SLAB_SIZE, sz), 16384));

      if (unlikely(fresh == NULL)) {
         if (out_bo)
            *out_bo = NULL;

         pool->failed = true;
         return (struct agx_ptr){0};
      }

      bo = fresh;
      offset = 0;
   }

   pool->transient_offset = offset + sz;

   struct agx_ptr ret = {
      .cpu = (uint8_t *)agx_bo_map(bo) + offset,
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
   struct agx_ptr ptr =
      agx_pool_try_alloc_aligned_with_bo(pool, sz, alignment, out_bo);
   if (!ptr.cpu)
      ptr.cpu = agx_pool_fail(pool, sz);
   return ptr;
}

uint64_t
agx_pool_upload(struct agx_pool *pool, const void *data, size_t sz)
{
   return agx_pool_upload_aligned(pool, data, sz, util_next_power_of_two(sz));
}

uint64_t
agx_pool_upload_aligned_with_bo(struct agx_pool *pool, const void *data,
                                size_t sz, unsigned alignment,
                                struct agx_bo **bo)
{
   struct agx_bo *local_bo = NULL;
   struct agx_bo **out_bo = bo != NULL ? bo : &local_bo;
   struct agx_ptr transfer =
      agx_pool_try_alloc_aligned_with_bo(pool, sz, alignment, out_bo);
   if (!transfer.cpu)
      return 0;

   memcpy(transfer.cpu, data, sz);
   if (*out_bo)
      agx_bo_assert_range(*out_bo, transfer.gpu - (*out_bo)->va->addr, sz);
   return transfer.gpu;
}
