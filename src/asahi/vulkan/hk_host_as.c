/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_host_as.h"
#include "util/cache_ops.h"
#include "vk_acceleration_structure.h"
#include "vk_format.h"
#include "asahi/libagx/gen1_as.h"
#include <stdint.h>
#include <string.h>

#define HK_HOST_AS_VA_LIMIT (UINT64_C(1) << 48)

static bool
ptr_ranges_overlap(const void *a, size_t a_size, const void *b, size_t b_size)
{
   if (!a || !b || !a_size || !b_size)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   const uintptr_t a_end =
      a_start > UINTPTR_MAX - a_size ? UINTPTR_MAX : a_start + a_size;
   const uintptr_t b_end =
      b_start > UINTPTR_MAX - b_size ? UINTPTR_MAX : b_start + b_size;
   return a_start < b_end && b_start < a_end;
}

static bool
hk_host_as_va_span_valid(uint64_t va, uint64_t size)
{
   return va != 0 && va < HK_HOST_AS_VA_LIMIT &&
          size <= HK_HOST_AS_VA_LIMIT - va;
}

static bool
hk_host_as_subrange_fits(uint64_t offset, uint64_t len, uint64_t total)
{
   return offset <= total && len <= total - offset;
}

static bool
hk_host_as_geometry_type_valid(VkGeometryTypeKHR type)
{
   switch (type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
   case VK_GEOMETRY_TYPE_AABBS_KHR:
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      return true;
   default:
      return false;
   }
}

static uint64_t
hk_host_as_index_size(VkIndexType type)
{
   switch (type) {
   case VK_INDEX_TYPE_NONE_KHR:
      return 0;
   case VK_INDEX_TYPE_UINT8_EXT:
      return 1;
   case VK_INDEX_TYPE_UINT16:
      return 2;
   case VK_INDEX_TYPE_UINT32:
      return 4;
   default:
      return UINT64_MAX;
   }
}

static bool
stage_advance(uint64_t *cur, uint64_t bytes)
{
   uint64_t end = 0;
   if (__builtin_add_overflow(*cur, bytes, &end))
      return false;
   const uint64_t align_mask = UINT64_C(255);
   if (end > UINT64_MAX - align_mask)
      return false;
   *cur = (end + align_mask) & ~align_mask;
   return true;
}

static bool
stage_strided_span(uint64_t count, uint64_t stride, uint64_t elem_size,
                   uint64_t *bytes_out)
{
   if (!count) {
      *bytes_out = 0;
      return true;
   }
   uint64_t span = 0;
   if (__builtin_mul_overflow(count - 1, stride, &span) ||
       __builtin_add_overflow(span, elem_size, bytes_out))
      return false;
   return true;
}

bool
hk_host_as_stage_layout(const VkAccelerationStructureGeometryKHR *g,
                        const VkAccelerationStructureBuildRangeInfoKHR *r,
                        struct hk_host_as_staging *layout, uint64_t *offset)
{
   if (!g || !r || !layout || !offset)
      return false;

   if (ptr_ranges_overlap(layout, sizeof(*layout), offset, sizeof(*offset)) ||
       ptr_ranges_overlap(g, sizeof(*g), layout, sizeof(*layout)) ||
       ptr_ranges_overlap(g, sizeof(*g), offset, sizeof(*offset)) ||
       ptr_ranges_overlap(r, sizeof(*r), layout, sizeof(*layout)) ||
       ptr_ranges_overlap(r, sizeof(*r), offset, sizeof(*offset)))
      return false;

   if (!hk_host_as_geometry_type_valid(g->geometryType))
      return false;

   const uint64_t count = r->primitiveCount;
   if (!count) {
      *layout = (struct hk_host_as_staging){0};
      return true;
   }

   struct hk_host_as_staging next_layout = {0};
   uint64_t cur = *offset;

   switch (g->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
      const VkAccelerationStructureGeometryTrianglesDataKHR *t = &g->geometry.triangles;
      const uint32_t fmt = vk_format_get_blocksize(t->vertexFormat);
      const uint64_t index_elem_B = hk_host_as_index_size(t->indexType);
      if (!fmt || !t->vertexStride || !t->vertexData.hostAddress ||
          index_elem_B == UINT64_MAX)
         return false;
      const bool indexed = t->indexType != VK_INDEX_TYPE_NONE_KHR;
      if (indexed && !t->indexData.hostAddress)
         return false;
      uint64_t vertex_count;
      if (indexed) {
         if (r->firstVertex > t->maxVertex)
            return false;
         vertex_count = (uint64_t)t->maxVertex + 1 - r->firstVertex;
      } else {
         vertex_count = count * 3;
      }
      if (vertex_count > UINT32_MAX)
         return false;
      uint64_t vertex_bytes = 0;
      if (!stage_strided_span(vertex_count, t->vertexStride, fmt, &vertex_bytes))
         return false;
      uint64_t first_vertex_bytes = 0;
      uint64_t vertex_src_offset = 0;
      uint64_t vertex_src_end = 0;
      if (__builtin_mul_overflow((uint64_t)r->firstVertex, t->vertexStride,
                                 &first_vertex_bytes) ||
          __builtin_add_overflow(
             first_vertex_bytes,
             indexed ? UINT64_C(0) : (uint64_t)r->primitiveOffset,
             &vertex_src_offset) ||
          __builtin_add_overflow(vertex_src_offset, vertex_bytes,
                                 &vertex_src_end))
         return false;
      next_layout.vertex_count = (uint32_t)vertex_count;
      next_layout.vertices = cur;
      if (!stage_advance(&cur, vertex_bytes))
         return false;
      next_layout.indices = cur;
      if (indexed) {
         uint64_t src_index_bytes = 0;
         uint64_t src_index_end = 0;
         uint64_t index_bytes = 0;
         if (__builtin_mul_overflow(count * 3, index_elem_B, &src_index_bytes) ||
             __builtin_add_overflow((uint64_t)r->primitiveOffset,
                                    src_index_bytes, &src_index_end) ||
             __builtin_mul_overflow(count, UINT64_C(12), &index_bytes) ||
             !stage_advance(&cur, index_bytes))
            return false;
      }
      next_layout.transform = cur;
      if (t->transformData.hostAddress) {
         uint64_t transform_src_end = 0;
         if (__builtin_add_overflow((uint64_t)r->transformOffset, UINT64_C(48),
                                    &transform_src_end) ||
             !stage_advance(&cur, 48))
            return false;
      }
      *layout = next_layout;
      *offset = cur;
      return true;
   }
   case VK_GEOMETRY_TYPE_AABBS_KHR: {
      if (g->geometry.aabbs.stride < 24 || !g->geometry.aabbs.data.hostAddress)
         return false;
      uint64_t aabb_bytes = 0;
      uint64_t aabb_src_end = 0;
      if (!stage_strided_span(count, g->geometry.aabbs.stride, 24, &aabb_bytes) ||
          __builtin_add_overflow((uint64_t)r->primitiveOffset, aabb_bytes,
                                 &aabb_src_end))
         return false;
      next_layout.data = cur;
      if (!stage_advance(&cur, aabb_bytes))
         return false;
      *layout = next_layout;
      *offset = cur;
      return true;
   }
   case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
      if (!g->geometry.instances.data.hostAddress)
         return false;
      const uint64_t src_stride =
         g->geometry.instances.arrayOfPointers
            ? (uint64_t)sizeof(const void *)
            : (uint64_t)sizeof(VkAccelerationStructureInstanceKHR);
      uint64_t src_bytes = 0;
      uint64_t src_end = 0;
      uint64_t inst_bytes = 0;
      if (__builtin_mul_overflow(count, src_stride, &src_bytes) ||
          __builtin_add_overflow((uint64_t)r->primitiveOffset, src_bytes,
                                 &src_end) ||
          __builtin_mul_overflow(
             count, (uint64_t)sizeof(VkAccelerationStructureInstanceKHR),
             &inst_bytes))
         return false;
      next_layout.data = cur;
      if (!stage_advance(&cur, inst_bytes))
         return false;
      *layout = next_layout;
      *offset = cur;
      return true;
   }
   default:
      return false;
   }
}

static uint32_t
hk_host_as_read_index(const uint8_t *indices, VkIndexType type, uint64_t i)
{
   switch (type) {
   case VK_INDEX_TYPE_UINT8_EXT:
      return indices[i];
   case VK_INDEX_TYPE_UINT16: {
      uint16_t v;
      memcpy(&v, indices + 2 * i, 2);
      return v;
   }
   case VK_INDEX_TYPE_UINT32: {
      uint32_t v;
      memcpy(&v, indices + 4 * i, 4);
      return v;
   }
   default:
      UNREACHABLE("validated index type");
   }
}

static bool
hk_host_as_src_range_valid(const void *base, uint64_t offset, uint64_t len,
                           const uint8_t *map, uint64_t map_size)
{
   if (!base || offset > SIZE_MAX || len > SIZE_MAX)
      return false;

   uint64_t end = 0;
   if (__builtin_add_overflow(offset, len, &end) || end > UINTPTR_MAX)
      return false;

   const uintptr_t base_addr = (uintptr_t)base;
   if (base_addr > UINTPTR_MAX - (uintptr_t)end)
      return false;

   return !ptr_ranges_overlap((const uint8_t *)base + (size_t)offset,
                              (size_t)len, map, (size_t)map_size);
}

static bool
hk_host_as_validate_staged_geometry(
   const VkAccelerationStructureGeometryKHR *g,
   const VkAccelerationStructureBuildRangeInfoKHR *r,
   const struct hk_host_as_staging *layout,
   const uint8_t *map, uint64_t size)
{
   if (!hk_host_as_geometry_type_valid(g->geometryType))
      return false;

   const uint64_t count = r->primitiveCount;
   if (!count)
      return true;

   if (!map)
      return false;

   switch (g->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
      const VkAccelerationStructureGeometryTrianglesDataKHR *t =
         &g->geometry.triangles;
      const uint32_t fmt = vk_format_get_blocksize(t->vertexFormat);
      const uint64_t index_elem_B = hk_host_as_index_size(t->indexType);
      if (!fmt || !t->vertexStride || !t->vertexData.hostAddress ||
          index_elem_B == UINT64_MAX || !layout->vertex_count)
         return false;

      const bool indexed = t->indexType != VK_INDEX_TYPE_NONE_KHR;
      uint64_t vertex_bytes = 0;
      uint64_t first_vertex_bytes = 0;
      uint64_t vertex_src_offset = 0;
      if (!stage_strided_span(layout->vertex_count, t->vertexStride, fmt,
                              &vertex_bytes) ||
          __builtin_mul_overflow((uint64_t)r->firstVertex, t->vertexStride,
                                 &first_vertex_bytes) ||
          __builtin_add_overflow(
             first_vertex_bytes,
             indexed ? UINT64_C(0) : (uint64_t)r->primitiveOffset,
             &vertex_src_offset) ||
          !hk_host_as_src_range_valid(t->vertexData.hostAddress,
                                      vertex_src_offset, vertex_bytes, map,
                                      size) ||
          !hk_host_as_subrange_fits(layout->vertices, vertex_bytes, size))
         return false;

      if (indexed) {
         uint64_t src_index_bytes = 0;
         uint64_t index_bytes = 0;
         if (!t->indexData.hostAddress ||
             __builtin_mul_overflow(count * 3, index_elem_B, &src_index_bytes) ||
             !hk_host_as_src_range_valid(t->indexData.hostAddress,
                                         r->primitiveOffset, src_index_bytes,
                                         map, size) ||
             __builtin_mul_overflow(count, UINT64_C(12), &index_bytes) ||
             !hk_host_as_subrange_fits(layout->indices, index_bytes, size))
            return false;
      }

      if (t->transformData.hostAddress) {
         if (!hk_host_as_src_range_valid(t->transformData.hostAddress,
                                         r->transformOffset, 48, map, size) ||
             !hk_host_as_subrange_fits(layout->transform, 48, size))
            return false;
      }
      return true;
   }
   case VK_GEOMETRY_TYPE_AABBS_KHR: {
      if (g->geometry.aabbs.stride < 24 || !g->geometry.aabbs.data.hostAddress)
         return false;
      uint64_t aabb_bytes = 0;
      if (!stage_strided_span(count, g->geometry.aabbs.stride, 24,
                              &aabb_bytes) ||
          !hk_host_as_src_range_valid(g->geometry.aabbs.data.hostAddress,
                                      r->primitiveOffset, aabb_bytes, map,
                                      size) ||
          !hk_host_as_subrange_fits(layout->data, aabb_bytes, size))
         return false;
      return true;
   }
   case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
      if (!g->geometry.instances.data.hostAddress)
         return false;
      const uint64_t src_stride =
         g->geometry.instances.arrayOfPointers
            ? (uint64_t)sizeof(const void *)
            : (uint64_t)sizeof(VkAccelerationStructureInstanceKHR);
      uint64_t src_bytes = 0;
      uint64_t inst_bytes = 0;
      if (__builtin_mul_overflow(count, src_stride, &src_bytes) ||
          !hk_host_as_src_range_valid(g->geometry.instances.data.hostAddress,
                                      r->primitiveOffset, src_bytes, map,
                                      size) ||
          __builtin_mul_overflow(
             count, (uint64_t)sizeof(VkAccelerationStructureInstanceKHR),
             &inst_bytes) ||
          !hk_host_as_subrange_fits(layout->data, inst_bytes, size))
         return false;
      return true;
   }
   default:
      return false;
   }
}

static void
hk_host_as_stage_geometry(VkAccelerationStructureGeometryKHR *g,
                          VkAccelerationStructureBuildRangeInfoKHR *r,
                          const struct hk_host_as_staging *layout,
                          uint8_t *map, uint64_t va)
{
   const VkAccelerationStructureBuildRangeInfoKHR input_range = *r;
   const uint64_t count = input_range.primitiveCount;
   r->primitiveOffset = 0;
   r->firstVertex = 0;
   r->transformOffset = 0;
   if (!count) {
      switch (g->geometryType) {
      case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
         g->geometry.triangles.vertexData.deviceAddress = va;
         g->geometry.triangles.indexData.deviceAddress = va;
         g->geometry.triangles.transformData.deviceAddress = 0;
         break;
      case VK_GEOMETRY_TYPE_AABBS_KHR:
         g->geometry.aabbs.data.deviceAddress = va;
         break;
      case VK_GEOMETRY_TYPE_INSTANCES_KHR:
         g->geometry.instances.arrayOfPointers = VK_FALSE;
         g->geometry.instances.data.deviceAddress = va;
         break;
      default:
         break;
      }
      return;
   }
   switch (g->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR: {
      VkAccelerationStructureGeometryTrianglesDataKHR *t = &g->geometry.triangles;
      const uint32_t fmt = vk_format_get_blocksize(t->vertexFormat);
      const bool indexed = t->indexType != VK_INDEX_TYPE_NONE_KHR;
      const uint8_t *src = (const uint8_t *)t->vertexData.hostAddress +
                           (uint64_t)input_range.firstVertex * t->vertexStride +
                           (indexed ? 0 : input_range.primitiveOffset);
      if (layout->vertex_count)
         memcpy(map + layout->vertices, src,
                (uint64_t)(layout->vertex_count - 1) * t->vertexStride + fmt);
      if (indexed) {
         const uint8_t *index_src = (const uint8_t *)t->indexData.hostAddress +
                                    input_range.primitiveOffset;
         uint8_t *dst = map + layout->indices;
         const uint32_t last = layout->vertex_count ? layout->vertex_count - 1 : 0;
         for (uint64_t i = 0; i < count * 3; ++i) {
            const uint32_t idx =
               MIN2(hk_host_as_read_index(index_src, t->indexType, i), last);
            memcpy(dst + i * sizeof(idx), &idx, sizeof(idx));
         }
         t->indexType = VK_INDEX_TYPE_UINT32;
         t->indexData.deviceAddress = va + layout->indices;
      } else {
         t->indexData.deviceAddress = 0;
      }
      if (t->transformData.hostAddress) {
         memcpy(map + layout->transform,
                (const uint8_t *)t->transformData.hostAddress + input_range.transformOffset, 48);
         t->transformData.deviceAddress = va + layout->transform;
      }
      t->vertexData.deviceAddress = va + layout->vertices;
      t->maxVertex = layout->vertex_count ? layout->vertex_count - 1 : 0;
      break;
   }
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      if (count)
         memcpy(map + layout->data,
                (const uint8_t *)g->geometry.aabbs.data.hostAddress + input_range.primitiveOffset,
                (count - 1) * g->geometry.aabbs.stride + 24);
      g->geometry.aabbs.data.deviceAddress = va + layout->data;
      break;
   case VK_GEOMETRY_TYPE_INSTANCES_KHR: {
      const uint8_t *src = (const uint8_t *)g->geometry.instances.data.hostAddress +
                           input_range.primitiveOffset;
      uint8_t *dst = map + layout->data;
      for (uint64_t i = 0; i < count; ++i) {
         const void *instance = NULL;
         if (g->geometry.instances.arrayOfPointers) {
            memcpy(&instance, src + i * sizeof(instance), sizeof(instance));
         } else {
            instance = src + i * sizeof(VkAccelerationStructureInstanceKHR);
         }
         VkAccelerationStructureInstanceKHR staged = {0};
         if (instance) {
            memcpy(&staged, instance, sizeof(staged));
            VK_FROM_HANDLE(vk_acceleration_structure, blas,
                           (VkAccelerationStructureKHR)staged.accelerationStructureReference);
            staged.accelerationStructureReference =
               blas ? vk_acceleration_structure_get_va(blas) : 0;
         }
         memcpy(dst + i * sizeof(staged), &staged, sizeof(staged));
      }
      g->geometry.instances.arrayOfPointers = VK_FALSE;
      g->geometry.instances.data.deviceAddress = va + layout->data;
      break;
   }
   default:
      break;
   }
}

bool
hk_host_as_stage_geometries(uint32_t count,
                            VkAccelerationStructureGeometryKHR *geometries,
                            VkAccelerationStructureBuildRangeInfoKHR *ranges,
                            const struct hk_host_as_staging *layouts,
                            uint8_t *map, uint64_t va, uint64_t size)
{
   if (size > SIZE_MAX)
      return false;

   if (!count) {
      if (size && (!map || !hk_host_as_va_span_valid(va, size)))
         return false;
      if (size && util_has_cache_ops())
         util_flush_range(map, (size_t)size);
      return true;
   }

   if (!geometries || !ranges || !layouts ||
       !hk_host_as_va_span_valid(va, size) || (size && !map))
      return false;

   size_t geom_bytes = 0, range_bytes = 0, layout_bytes = 0;
   if (__builtin_mul_overflow((size_t)count, sizeof(*geometries), &geom_bytes) ||
       __builtin_mul_overflow((size_t)count, sizeof(*ranges), &range_bytes) ||
       __builtin_mul_overflow((size_t)count, sizeof(*layouts), &layout_bytes))
      return false;

   if (ptr_ranges_overlap(geometries, geom_bytes, ranges, range_bytes) ||
       ptr_ranges_overlap(geometries, geom_bytes, layouts, layout_bytes) ||
       ptr_ranges_overlap(ranges, range_bytes, layouts, layout_bytes) ||
       (size && (ptr_ranges_overlap(map, (size_t)size, geometries, geom_bytes) ||
                 ptr_ranges_overlap(map, (size_t)size, ranges, range_bytes) ||
                 ptr_ranges_overlap(map, (size_t)size, layouts, layout_bytes))))
      return false;

   for (uint32_t i = 0; i < count; ++i) {
      if (!hk_host_as_validate_staged_geometry(&geometries[i], &ranges[i],
                                               &layouts[i], map, size))
         return false;
   }

   for (uint32_t i = 0; i < count; ++i)
      hk_host_as_stage_geometry(&geometries[i], &ranges[i], &layouts[i], map, va);

   /* The CPU wrote a write-back BO, which is outside the command buffer's
    * upload pools. Publish all staged vertices, AABBs and instance records
    * before the internal queue can launch the device builder. */
   if (size && util_has_cache_ops())
      util_flush_range(map, (size_t)size);
   return true;
}
