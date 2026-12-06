/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_table.h"

#include "hk_device.h"
#include "hk_physical_device.h"

#include "asahi/lib/agx_bo.h"
#include "asahi/lib/agx_device.h"
#include "util/u_math.h"

static VkResult
hk_descriptor_table_resize_free_table(struct hk_device *dev,
                                      struct hk_descriptor_table *table,
                                      uint32_t new_alloc)
{
   if (new_alloc == 0 || (size_t)new_alloc > SIZE_MAX / sizeof(uint32_t)) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Invalid image descriptor free table size");
   }

   const size_t new_free_table_size = (size_t)new_alloc * sizeof(uint32_t);
   uint32_t *new_free_table =
      vk_realloc(&dev->vk.alloc, table->free_table, new_free_table_size, 4,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (new_free_table == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Failed to allocate image descriptor free table");
   }

   table->free_table = new_free_table;

   uint32_t *new_replay_free_table =
      vk_realloc(&dev->vk.alloc, table->replay_free_table, new_free_table_size,
                 4, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (new_replay_free_table == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Failed to allocate image descriptor free table");
   }

   table->replay_free_table = new_replay_free_table;
   return VK_SUCCESS;
}

/* Every slot is read exactly as it came from the allocator until
 * hk_descriptor_table_add() writes it. A fresh kernel BO is zeroed -- entry
 * 0's reserved null texture semantics depend on that -- but a BO recycled from
 * the userspace cache is not, and a stale slot's 44-bit address field is
 * dereferenced verbatim by an out-of-range heap index. Hence ZERO_ON_REUSE.
 */
static VkResult
hk_descriptor_table_alloc_single(struct hk_device *dev,
                                 struct hk_descriptor_table *table)
{
   const uint32_t new_alloc = table->max_alloc;
   const uint64_t new_bo_size = (uint64_t)new_alloc * table->desc_size;

   struct agx_bo *new_bo = agx_bo_create(&dev->dev, new_bo_size, 0,
                                         AGX_BO_ZERO_ON_REUSE,
                                         "Descriptor table");
   if (new_bo == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to allocate the descriptor table");
   }

   void *map = agx_bo_map(new_bo);
   if (map == NULL || new_bo->va == NULL) {
      agx_bo_unreference(&dev->dev, new_bo);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to map the descriptor table");
   }

   VkResult result =
      hk_descriptor_table_resize_free_table(dev, table, new_alloc);
   if (result != VK_SUCCESS) {
      agx_bo_unreference(&dev->dev, new_bo);
      return result;
   }

   /* Publish only a fully initialized table. Init's failure cleanup must not
    * release the local BO a second time. */
   table->bo = new_bo;
   table->map = map;
   table->base_va = new_bo->va->addr;
   table->alloc = new_alloc;
   return VK_SUCCESS;
}

static VkResult
hk_descriptor_table_add_chunk_locked(struct hk_device *dev,
                                     struct hk_descriptor_table *table)
{
   if (table->chunk_shift >= 32 ||
       table->chunk_count >= HK_DESCRIPTOR_TABLE_MAX_CHUNKS) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Descriptor table chunk limit exceeded");
   }

   const uint32_t chunk_entries = 1u << table->chunk_shift;
   if (chunk_entries > table->max_alloc - table->alloc ||
       table->desc_size == 0 || chunk_entries > UINT32_MAX / table->desc_size) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Descriptor table chunk exceeds capacity");
   }

   const uint32_t chunk_B = chunk_entries * table->desc_size;

   assert(table->alloc == table->chunk_count * chunk_entries);

   VkResult result = hk_descriptor_table_resize_free_table(
      dev, table, table->alloc + chunk_entries);
   if (result != VK_SUCCESS)
      return result;

   struct agx_bo *bo = agx_bo_create(&dev->dev, chunk_B, 0,
                                     AGX_BO_ZERO_ON_REUSE, "Descriptor table");
   if (bo == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to allocate a descriptor table chunk");
   }

   void *map = agx_bo_map(bo);
   const uint64_t addr =
      table->base_va + (uint64_t)table->chunk_count * chunk_B;

   /* Replaces the zero-page mapping of this range. Entries in it have never
    * been handed out, so in-flight work cannot observe the switch: both the
    * zero page and the new chunk read as zero.
    */
   if (map == NULL ||
       agx_bo_bind(&dev->dev, bo, addr, chunk_B, 0,
                   DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE)) {
      agx_bo_unreference(&dev->dev, bo);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to bind a descriptor table chunk");
   }

   table->chunks[table->chunk_count] = bo;
   table->chunk_maps[table->chunk_count] = map;
   table->chunk_count++;
   table->alloc += chunk_entries;
   return VK_SUCCESS;
}

static VkResult
hk_descriptor_table_reserve(struct hk_device *dev,
                            struct hk_descriptor_table *table)
{
   if (!dev->dev.zero_bo) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Descriptor table reservation missing zero BO");
   }

   const uint64_t size_B = (uint64_t)table->max_alloc * table->desc_size;

   table->va = agx_va_alloc(&dev->dev, size_B, AIL_PAGESIZE, 0, 0);
   if (table->va == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to reserve the descriptor table");
   }

   if (agx_bo_bind(&dev->dev, dev->dev.zero_bo, table->va->addr, size_B, 0,
                   DRM_ASAHI_BIND_READ | agx_fill_bind_flags(&dev->dev))) {
      agx_va_free(&dev->dev, table->va, false);
      table->va = NULL;
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Failed to bind the descriptor table reservation");
   }

   table->base_va = table->va->addr;
   return VK_SUCCESS;
}

VkResult
hk_descriptor_table_init(struct hk_device *dev,
                         struct hk_descriptor_table *table,
                         uint32_t descriptor_size,
                         uint32_t min_descriptor_count,
                         uint32_t max_descriptor_count)
{
   if (!dev || !table)
      return VK_ERROR_INITIALIZATION_FAILED;

   memset(table, 0, sizeof(*table));
   VkResult result;

   if (descriptor_size == 0 ||
       !util_is_power_of_two_nonzero(min_descriptor_count) ||
       !util_is_power_of_two_nonzero(max_descriptor_count) ||
       min_descriptor_count > max_descriptor_count ||
       (size_t)max_descriptor_count > SIZE_MAX / sizeof(uint32_t)) {
      return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                       "Invalid descriptor table parameters");
   }

   const uint64_t max_B = (uint64_t)max_descriptor_count * descriptor_size;
   const bool chunked =
      max_B > HK_DESCRIPTOR_TABLE_CHUNK_B &&
      util_is_power_of_two_nonzero(descriptor_size);

   uint32_t chunk_shift = 0;
   if (chunked) {
      if (descriptor_size > HK_DESCRIPTOR_TABLE_CHUNK_B) {
         return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "Descriptor size exceeds descriptor table chunk");
      }

      const uint32_t entries_per_chunk =
         HK_DESCRIPTOR_TABLE_CHUNK_B / descriptor_size;
      chunk_shift = util_logbase2(entries_per_chunk);
      const uint32_t max_chunks = max_descriptor_count >> chunk_shift;
      if (max_chunks == 0 || max_chunks > HK_DESCRIPTOR_TABLE_MAX_CHUNKS) {
         return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                          "Descriptor table exceeds max chunk count");
      }
   }

   simple_mtx_init(&table->mutex, mtx_plain);
   table->mutex_initialized = true;

   table->desc_size = descriptor_size;
   table->alloc = 0;
   table->max_alloc = max_descriptor_count;
   table->next_desc = 0;
   table->free_count = 0;

   if (!chunked) {
      result = hk_descriptor_table_alloc_single(dev, table);
   } else {
      table->chunk_shift = chunk_shift;

      result = hk_descriptor_table_reserve(dev, table);
      while (result == VK_SUCCESS && table->alloc < min_descriptor_count)
         result = hk_descriptor_table_add_chunk_locked(dev, table);
   }

   if (result != VK_SUCCESS) {
      hk_descriptor_table_finish(dev, table);
      return result;
   }

   return VK_SUCCESS;
}

void
hk_descriptor_table_finish(struct hk_device *dev,
                           struct hk_descriptor_table *table)
{
   if (!dev || !table)
      return;

   if (table->va) {
      const uint64_t size_B = (uint64_t)table->max_alloc * table->desc_size;
      const bool unbound =
         !agx_bo_bind(&dev->dev, NULL, table->va->addr, size_B, 0,
                      DRM_ASAHI_BIND_UNBIND);

      /* Never recycle the address while a stale mapping could remain. */
      if (unbound)
         agx_va_free(&dev->dev, table->va, false);
   }

   const uint32_t chunk_count =
      MIN2(table->chunk_count, (uint32_t)HK_DESCRIPTOR_TABLE_MAX_CHUNKS);
   for (uint32_t i = 0; i < chunk_count; ++i)
      agx_bo_unreference(&dev->dev, table->chunks[i]);

   agx_bo_unreference(&dev->dev, table->bo);
   vk_free(&dev->vk.alloc, table->free_table);
   vk_free(&dev->vk.alloc, table->replay_free_table);
   if (table->mutex_initialized)
      simple_mtx_destroy(&table->mutex);
   memset(table, 0, sizeof(*table));
}

#define HK_IMAGE_DESC_INVALID

static bool
hk_descriptor_table_is_freed_locked(const struct hk_descriptor_table *table,
                                    uint32_t index)
{
   for (uint32_t i = 0; i < table->free_count; i++) {
      if (table->free_table[i] == index)
         return true;
   }
   for (uint32_t i = 0; i < table->replay_free_count; i++) {
      if (table->replay_free_table[i] == index)
         return true;
   }
   return false;
}

static VkResult
hk_descriptor_table_alloc_locked(struct hk_device *dev,
                                 struct hk_descriptor_table *table,
                                 uint32_t *index_out)
{
   VkResult result;

   if (table->free_count > 0) {
      if (!table->free_table)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      *index_out = table->free_table[--table->free_count];
      return VK_SUCCESS;
   }

   if (table->next_desc < table->alloc) {
      *index_out = table->next_desc++;
      return VK_SUCCESS;
   }

   if (table->next_desc >= table->max_alloc) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Descriptor table not large enough");
   }

   /* A single-chunk table is allocated at full capacity */
   if (table->va == NULL) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Descriptor table not large enough");
   }
   result = hk_descriptor_table_add_chunk_locked(dev, table);
   if (result != VK_SUCCESS)
      return result;

   if (table->next_desc >= table->alloc) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Descriptor table chunk allocation did not grow table");
   }
   *index_out = table->next_desc++;

   return VK_SUCCESS;
}

static VkResult
hk_descriptor_table_add_locked(struct hk_device *dev,
                               struct hk_descriptor_table *table,
                               const void *desc_data, size_t desc_size,
                               uint32_t *index_out)
{
   if (table->desc_size == 0 || desc_size != table->desc_size)
      return VK_ERROR_UNKNOWN;

   VkResult result = hk_descriptor_table_alloc_locked(dev, table, index_out);
   if (result != VK_SUCCESS)
      return result;

   void *map = hk_descriptor_table_entry(table, *index_out);
   if (!map)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   memcpy(map, desc_data, table->desc_size);

   return VK_SUCCESS;
}

VkResult
hk_descriptor_table_add(struct hk_device *dev,
                        struct hk_descriptor_table *table,
                        const void *desc_data, size_t desc_size,
                        uint32_t *index_out)
{
   if (!dev || !table || !desc_data || !index_out)
      return VK_ERROR_UNKNOWN;

   simple_mtx_lock(&table->mutex);
   VkResult result = hk_descriptor_table_add_locked(dev, table, desc_data,
                                                    desc_size, index_out);
   simple_mtx_unlock(&table->mutex);

   return result;
}

/* Back entries [0, count) with memory. */
static VkResult
hk_descriptor_table_ensure_locked(struct hk_device *dev,
                                  struct hk_descriptor_table *table,
                                  uint32_t count)
{
   if (count > table->max_alloc)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   while (table->alloc < count) {
      /* A single-chunk table is allocated at full capacity */
      if (table->va == NULL)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      VkResult result = hk_descriptor_table_add_chunk_locked(dev, table);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

/* VK_EXT_descriptor_buffer capture/replay: hand out exactly `index`, which a
 * captured descriptor names. Fails if anything else holds it. */
VkResult
hk_descriptor_table_add_at(struct hk_device *dev,
                           struct hk_descriptor_table *table,
                           const void *desc_data, size_t desc_size,
                           uint32_t index)
{
   if (!dev || !table || !desc_data)
      return VK_ERROR_UNKNOWN;

   VkResult result = VK_SUCCESS;
   simple_mtx_lock(&table->mutex);

   if (table->desc_size == 0 || desc_size != table->desc_size) {
      result = VK_ERROR_UNKNOWN;
   } else if (index >= table->max_alloc || index == UINT32_MAX) {
      result = VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
   } else if (index < table->next_desc) {
      /* Handed out before: only a freed entry can be taken again, normally
       * the one the captured object freed. */
      uint32_t i;
      for (i = 0; i < table->replay_free_count; i++) {
         if (table->replay_free_table[i] == index)
            break;
      }
      if (i < table->replay_free_count) {
         table->replay_free_table[i] =
            table->replay_free_table[--table->replay_free_count];
      } else {
         for (i = 0; i < table->free_count; i++) {
            if (table->free_table[i] == index)
               break;
         }
         if (i == table->free_count)
            result = VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
         else
            table->free_table[i] = table->free_table[--table->free_count];
      }
   } else {
      result = hk_descriptor_table_ensure_locked(dev, table, index + 1);
      if (result == VK_SUCCESS) {
         const uint32_t skip = index - table->next_desc;
         if (skip > 0 && (!table->free_table ||
                          skip > table->alloc - table->free_count)) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
         } else {
            /* The entries skipped over stay free for later allocations. */
            for (uint32_t i = table->next_desc; i < index; i++)
               table->free_table[table->free_count++] = i;
            table->next_desc = index + 1;
         }
      }
   }

   if (result == VK_SUCCESS) {
      void *map = hk_descriptor_table_entry(table, index);
      if (!map)
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      else
         memcpy(map, desc_data, table->desc_size);
   }

   simple_mtx_unlock(&table->mutex);
   return result;
}

/* Hand out `count` consecutive, zeroed entries starting at *first_out, which
 * the caller fills through hk_descriptor_table_entry() and never removes. */
VkResult
hk_descriptor_table_reserve_range(struct hk_device *dev,
                                  struct hk_descriptor_table *table,
                                  uint32_t count, uint32_t *first_out)
{
   if (!dev || !table || !first_out)
      return VK_ERROR_UNKNOWN;

   simple_mtx_lock(&table->mutex);
   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (count == 0) {
      *first_out = table->next_desc;
      result = VK_SUCCESS;
   } else if (count <= table->max_alloc &&
              table->next_desc <= table->max_alloc - count) {
      result = hk_descriptor_table_ensure_locked(dev, table,
                                                 table->next_desc + count);
      if (result == VK_SUCCESS) {
         *first_out = table->next_desc;
         table->next_desc += count;
      }
   }
   simple_mtx_unlock(&table->mutex);
   return result;
}

/* A capture/replay object being captured: reuse what such objects freed
 * first, so the replay pool stays bounded. */
VkResult
hk_descriptor_table_add_replay(struct hk_device *dev,
                               struct hk_descriptor_table *table,
                               const void *desc_data, size_t desc_size,
                               uint32_t *index_out)
{
   if (!dev || !table || !desc_data || !index_out)
      return VK_ERROR_UNKNOWN;

   simple_mtx_lock(&table->mutex);
   VkResult result;
   if (table->desc_size == 0 || desc_size != table->desc_size) {
      result = VK_ERROR_UNKNOWN;
   } else if (table->replay_free_count > 0) {
      if (!table->replay_free_table) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
      } else {
         const uint32_t index =
            table->replay_free_table[table->replay_free_count - 1];
         void *map = hk_descriptor_table_entry(table, index);
         if (!map) {
            result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         } else {
            table->replay_free_count--;
            *index_out = index;
            memcpy(map, desc_data, table->desc_size);
            result = VK_SUCCESS;
         }
      }
   } else {
      result = hk_descriptor_table_add_locked(dev, table, desc_data,
                                              desc_size, index_out);
   }
   simple_mtx_unlock(&table->mutex);
   return result;
}

void
hk_descriptor_table_remove_replay(struct hk_device *dev,
                                  struct hk_descriptor_table *table,
                                  uint32_t index)
{
   if (!dev || !table)
      return;

   simple_mtx_lock(&table->mutex);

   if (index >= table->next_desc || index >= table->alloc ||
       !table->replay_free_table || table->replay_free_count >= table->alloc ||
       hk_descriptor_table_is_freed_locked(table, index)) {
      simple_mtx_unlock(&table->mutex);
      return;
   }

   void *entry = hk_descriptor_table_entry(table, index);
   if (entry)
      memset(entry, 0, table->desc_size);
   table->replay_free_table[table->replay_free_count++] = index;

   simple_mtx_unlock(&table->mutex);
}

void
hk_descriptor_table_remove(struct hk_device *dev,
                           struct hk_descriptor_table *table, uint32_t index)
{
   if (!dev || !table)
      return;

   simple_mtx_lock(&table->mutex);

   if (index >= table->next_desc || index >= table->alloc ||
       !table->free_table || table->free_count >= table->alloc ||
       hk_descriptor_table_is_freed_locked(table, index)) {
      simple_mtx_unlock(&table->mutex);
      return;
   }

   void *entry = hk_descriptor_table_entry(table, index);
   if (entry)
      memset(entry, 0, table->desc_size);
   table->free_table[table->free_count++] = index;

   simple_mtx_unlock(&table->mutex);
}
