/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_host_as.h"
#include "vk_acceleration_structure.h"
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A non-coherent fixture: device-visible bytes change only on publication. */
static uint8_t *device_map;
static uint64_t published_size;
void __wrap_util_flush_range(void *map, size_t size);
void __wrap_util_flush_range(void *map, size_t size)
{
   published_size = size;
   if (device_map)
      memcpy(device_map, map, size);
}

static const uint64_t va = UINT64_C(0x1800000000);

static void normalized(const VkAccelerationStructureBuildRangeInfoKHR *r)
{
   assert(r->primitiveOffset == 0 && r->firstVertex == 0 && r->transformOffset == 0);
}

static void instances(unsigned count, bool pointers)
{
   const unsigned prefix = 128;
   size_t stride = pointers ? sizeof(void *) : sizeof(VkAccelerationStructureInstanceKHR);
   uint8_t *input = calloc(1, prefix + (size_t)count * stride);
   VkAccelerationStructureInstanceKHR *items = calloc(count, sizeof(*items));
   struct vk_acceleration_structure *as = calloc(count, sizeof(*as));
   assert(input && items && as);
   for (unsigned i = 0; i < count; ++i) {
      vk_object_base_init(NULL, &as[i].base, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
      as[i].addr = va + (uint64_t)i * 32768 + 123;
      items[i].accelerationStructureReference = i % 17
         ? (uint64_t)(uintptr_t)vk_acceleration_structure_to_handle(&as[i]) : 0;
      items[i].instanceCustomIndex = i;
      items[i].instanceShaderBindingTableRecordOffset = i % 2;
      items[i].mask = 0xff;
      items[i].transform.matrix[0][0] = 1;
      items[i].transform.matrix[1][1] = 1;
      items[i].transform.matrix[2][2] = 1;
      items[i].transform.matrix[0][3] = (float)i;
      if (pointers)
         ((const void **)(input + prefix))[i] = &items[i];
      else
         memcpy(input + prefix + i * stride, &items[i], sizeof(items[i]));
   }
   VkAccelerationStructureGeometryKHR g = {
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {.arrayOfPointers = pointers, .data.hostAddress = input},
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = count, .primitiveOffset = prefix};
   struct hk_host_as_staging layout = {0};
   uint64_t bytes = 256;
   assert(hk_host_as_stage_layout(&g, &r, &layout, &bytes));
   assert(bytes == ((256 + (uint64_t)count * 64 + 255) & ~UINT64_C(255)));
   uint8_t *map = calloc(1, bytes + 16);
   assert(map);
   memset(map + bytes, 0xa5, 16);
   device_map = calloc(1, bytes);
   assert(device_map);
   published_size = 0;
   hk_host_as_stage_geometries(1, &g, &r, &layout, map, va, bytes);
   assert(published_size == bytes);
   assert(!memcmp(map, device_map, bytes));
   free(device_map);
   device_map = NULL;
   normalized(&r);
   assert(!g.geometry.instances.arrayOfPointers);
   assert(g.geometry.instances.data.deviceAddress == va + layout.data);
   for (unsigned i = 0; i < count; ++i) {
      VkAccelerationStructureInstanceKHR expected = items[i];
      expected.accelerationStructureReference = i % 17 ? as[i].addr : 0;
      assert(!memcmp(map + layout.data + (uint64_t)i * 64, &expected, sizeof(expected)));
      vk_object_base_finish(&as[i].base);
   }
   for (unsigned i = 0; i < 16; ++i) assert(map[bytes + i] == 0xa5);
   free(map); free(input); free(items); free(as);
}

static void geometry_offsets(void)
{
   uint32_t input[256], transforms[64];
   for (unsigned i = 0; i < 256; ++i) input[i] = 1000 + i;
   for (unsigned i = 0; i < 64; ++i) transforms[i] = 2000 + i;
   uint8_t map[4096];
   for (unsigned indexed = 0; indexed < 2; ++indexed) {
      uint16_t indices[] = {99, 99, 99, 0, 5, 2};
      VkAccelerationStructureGeometryKHR g = {
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT, .vertexStride = 16,
            .vertexData.hostAddress = input, .maxVertex = 7,
            .indexType = indexed ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_NONE_KHR,
            .indexData.hostAddress = indices, .transformData.hostAddress = transforms,
         },
      };
      VkAccelerationStructureBuildRangeInfoKHR r = {
         .primitiveCount = 1, .firstVertex = 2, .primitiveOffset = indexed ? 6 : 16,
         .transformOffset = 32,
      };
      struct hk_host_as_staging l = {0}; uint64_t bytes = 0;
      assert(hk_host_as_stage_layout(&g, &r, &l, &bytes));
      memset(map, 0, sizeof(map));
      hk_host_as_stage_geometries(1, &g, &r, &l, map, va, bytes);
      normalized(&r);
      assert(!memcmp(map + l.vertices, (uint8_t *)input + 32 + (indexed ? 0 : 16),
                     (l.vertex_count - 1) * 16 + 12));
      assert(!memcmp(map + l.transform, (uint8_t *)transforms + 32, 48));
      if (indexed) {
         uint32_t expected[] = {0, 5, 2};
         assert(!memcmp(map + l.indices, expected, sizeof(expected)));
      }
   }
   VkAccelerationStructureGeometryKHR g = {
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {.stride = 32, .data.hostAddress = input},
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = 4, .primitiveOffset = 64};
   struct hk_host_as_staging l = {0}; uint64_t bytes = 256;
   assert(hk_host_as_stage_layout(&g, &r, &l, &bytes));
   hk_host_as_stage_geometries(1, &g, &r, &l, map, va, bytes);
   normalized(&r);
   assert(!memcmp(map + l.data, (uint8_t *)input + 64, 3 * 32 + 24));
}

static void check_triangle_overflow(void)
{
   uint32_t verts[16] = {0};
   uint32_t xform[16] = {0};
   uint16_t indices[6] = {0, 1, 2, 0, 1, 2};

   /* (vertex_count - 1) * vertexStride wraps uint64_t to 0 -> + fmt = 12 B. */
   VkAccelerationStructureGeometryKHR g = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexStride = UINT64_C(1) << 63,
         .vertexData.hostAddress = verts,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = 1};
   struct hk_host_as_staging l = {0};
   uint64_t bytes = 256;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 256);

   /* ALIGN_POT(end, 256) wraparound near UINT64_MAX on vertices. */
   g.geometry.triangles.vertexStride = 16;
   bytes = UINT64_MAX - 128;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == UINT64_MAX - 128);

   /* Overflow in a later section (transform) must not mutate *offset. */
   g.geometry.triangles.indexType = VK_INDEX_TYPE_UINT16;
   g.geometry.triangles.indexData.hostAddress = indices;
   g.geometry.triangles.transformData.hostAddress = xform;
   g.geometry.triangles.maxVertex = 2;
   bytes = UINT64_MAX - 767; /* 256B vertices + 256B indices leaves <256B, overflowing at transform */
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == UINT64_MAX - 767);

   /* Indexed single-vertex range (firstVertex == maxVertex > 0) with overflowing
    * firstVertex * vertexStride must be rejected even though (vertex_count - 1) == 0. */
   g.geometry.triangles.maxVertex = 3;
   g.geometry.triangles.vertexStride = (UINT64_C(1) << 63) + 16;
   g.geometry.triangles.transformData.hostAddress = NULL;
   r.firstVertex = 3;
   bytes = 256;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 256);

   /* Wraparound to 0 on firstVertex * vertexStride (2 * (1 << 63)). */
   g.geometry.triangles.maxVertex = 2;
   g.geometry.triangles.vertexStride = UINT64_C(1) << 63;
   r.firstVertex = 2;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 256);

   /* Overflow when adding primitiveOffset + vertex_bytes on non-indexed triangles. */
   g.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
   g.geometry.triangles.indexData.hostAddress = NULL;
   g.geometry.triangles.vertexStride = UINT64_MAX - 32;
   r.firstVertex = 1;
   r.primitiveOffset = 64;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 256);
}

static void check_aabb_instance_overflow(void)
{
   uint32_t data[16] = {0};

   /* (count - 1) * stride wraps uint64_t to 0 -> + 24 B. */
   VkAccelerationStructureGeometryKHR g_aabb = {
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .stride = UINT64_C(1) << 63,
         .data.hostAddress = data,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = 3};
   struct hk_host_as_staging l = {0};
   uint64_t bytes = 256;
   assert(!hk_host_as_stage_layout(&g_aabb, &r, &l, &bytes));
   assert(bytes == 256);

   /* ALIGN_POT wraparound on instances near UINT64_MAX. */
   VkAccelerationStructureGeometryKHR g_inst = {
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .arrayOfPointers = VK_FALSE,
         .data.hostAddress = data,
      },
   };
   r.primitiveCount = 1;
   bytes = UINT64_MAX - 32;
   assert(!hk_host_as_stage_layout(&g_inst, &r, &l, &bytes));
   assert(bytes == UINT64_MAX - 32);
}

static void check_invalid_index_and_range(void)
{
   uint32_t verts[32] = {0};
   uint16_t indices[6] = {0, 1, 2, 0, 1, 2};
   struct hk_host_as_staging l = {0};

   /* Indexed triangles with firstVertex > maxVertex must not succeed with
    * vertex_count == 0 and alias vertices with indices. */
   VkAccelerationStructureGeometryKHR g = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexStride = 16,
         .vertexData.hostAddress = verts,
         .maxVertex = 7,
         .indexType = VK_INDEX_TYPE_UINT16,
         .indexData.hostAddress = indices,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {
      .primitiveCount = 1,
      .firstVertex = 8,
   };
   uint64_t bytes = 0;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 0);

   /* Unknown VkIndexType must be rejected instead of falling through to UINT32. */
   g.geometry.triangles.indexType = (VkIndexType)0x7fffffff;
   r.firstVertex = 0;
   assert(!hk_host_as_stage_layout(&g, &r, &l, &bytes));
   assert(bytes == 0);
}

static void check_null_host_ptrs(void)
{
   uint32_t buf[16] = {0};
   struct hk_host_as_staging l = {0};
   uint64_t bytes = 0;

   /* Null vertexData.hostAddress for non-empty triangles. */
   VkAccelerationStructureGeometryKHR g_tri = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexStride = 16,
         .vertexData.hostAddress = NULL,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = 1};
   assert(!hk_host_as_stage_layout(&g_tri, &r, &l, &bytes));

   /* Null indexData.hostAddress for indexed triangles. */
   g_tri.geometry.triangles.vertexData.hostAddress = buf;
   g_tri.geometry.triangles.indexType = VK_INDEX_TYPE_UINT16;
   g_tri.geometry.triangles.indexData.hostAddress = NULL;
   assert(!hk_host_as_stage_layout(&g_tri, &r, &l, &bytes));

   /* Null aabbs.data.hostAddress for non-empty AABBs. */
   VkAccelerationStructureGeometryKHR g_aabb = {
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {.stride = 24, .data.hostAddress = NULL},
   };
   assert(!hk_host_as_stage_layout(&g_aabb, &r, &l, &bytes));

   /* Null instances.data.hostAddress for non-empty instances. */
   VkAccelerationStructureGeometryKHR g_inst = {
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {.arrayOfPointers = VK_FALSE, .data.hostAddress = NULL},
   };
   assert(!hk_host_as_stage_layout(&g_inst, &r, &l, &bytes));
}

static void check_null_pointer_instance(void)
{
   /* Null entry in arrayOfPointers must stage a zeroed inactive instance
    * rather than dereferencing NULL in memcpy. */
   VkAccelerationStructureInstanceKHR valid_inst = {0};
   valid_inst.instanceCustomIndex = 42;
   valid_inst.mask = 0xff;
   const void *ptrs[2] = {NULL, &valid_inst};
   VkAccelerationStructureGeometryKHR g_inst = {
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .arrayOfPointers = VK_TRUE,
         .data.hostAddress = ptrs,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r = {.primitiveCount = 2};
   struct hk_host_as_staging l = {0};
   uint64_t bytes = 0;
   assert(hk_host_as_stage_layout(&g_inst, &r, &l, &bytes));
   uint8_t *map = malloc(bytes);
   assert(map);
   memset(map, 0xaa, bytes);
   hk_host_as_stage_geometries(1, &g_inst, &r, &l, map, va, bytes);
   VkAccelerationStructureInstanceKHR zero_inst = {0};
   assert(!memcmp(map + l.data, &zero_inst, sizeof(zero_inst)));
   assert(!memcmp(map + l.data + sizeof(zero_inst), &valid_inst, sizeof(valid_inst)));
   free(map);
}

int main(int argc, char **argv)
{
   if (argc == 2) {
      if (!strcmp(argv[1], "--check-triangle-overflow")) {
         check_triangle_overflow();
         return 0;
      }
      if (!strcmp(argv[1], "--check-aabb-instance-overflow")) {
         check_aabb_instance_overflow();
         return 0;
      }
      if (!strcmp(argv[1], "--check-invalid-index-and-range")) {
         check_invalid_index_and_range();
         return 0;
      }
      if (!strcmp(argv[1], "--check-null-host-ptrs")) {
         check_null_host_ptrs();
         return 0;
      }
      if (!strcmp(argv[1], "--check-null-pointer-instance")) {
         check_null_pointer_instance();
         return 0;
      }
      fprintf(stderr, "unknown option: %s\n", argv[1]);
      return 2;
   }

   geometry_offsets();
   check_triangle_overflow();
   check_aabb_instance_overflow();
   check_invalid_index_and_range();
   check_null_host_ptrs();
   check_null_pointer_instance();
   const unsigned counts[] = {65535, 65536, 65537};
   for (unsigned i = 0; i < 3; ++i)
      for (unsigned p = 0; p < 2; ++p) instances(counts[i], p);
   puts("PASS: published host geometry offsets, bounds/overflow checks, and 65,535/65,536/65,537 packed/pointer instances");
   return 0;
}
