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
      if (pointers) {
         const void *ptr = &items[i];
         memcpy(input + prefix + i * stride, &ptr, sizeof(ptr));
      } else {
         memcpy(input + prefix + i * stride, &items[i], sizeof(items[i]));
      }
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
   assert(hk_host_as_stage_geometries(1, &g, &r, &layout, map, va, bytes));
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
      assert(hk_host_as_stage_geometries(1, &g, &r, &l, map, va, bytes));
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
   assert(hk_host_as_stage_geometries(1, &g, &r, &l, map, va, bytes));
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
   assert(hk_host_as_stage_geometries(1, &g_inst, &r, &l, map, va, bytes));
   VkAccelerationStructureInstanceKHR zero_inst = {0};
   assert(!memcmp(map + l.data, &zero_inst, sizeof(zero_inst)));
   assert(!memcmp(map + l.data + sizeof(zero_inst), &valid_inst, sizeof(valid_inst)));
   free(map);
}

static bool staging_equal(const struct hk_host_as_staging *a,
                          const struct hk_host_as_staging *b)
{
   return a->vertices == b->vertices &&
          a->indices == b->indices &&
          a->transform == b->transform &&
          a->data == b->data &&
          a->vertex_count == b->vertex_count;
}

static void check_zero_primitive_validation(void)
{
   struct hk_host_as_staging l;
   memset(&l, 0x5a, sizeof(l));
   const struct hk_host_as_staging dirty_snapshot = l;
   uint64_t bytes = 512;

   /* Invalid geometryType with primitiveCount == 0 must fail closed without
    * mutating *layout or *offset. */
   VkAccelerationStructureGeometryKHR bad_g = {
      .geometryType = (VkGeometryTypeKHR)999,
   };
   VkAccelerationStructureBuildRangeInfoKHR empty_r = {.primitiveCount = 0};
   assert(!hk_host_as_stage_layout(&bad_g, &empty_r, &l, &bytes));
   assert(staging_equal(&l, &dirty_snapshot));
   assert(bytes == 512);

   /* Valid geometryType with primitiveCount == 0 must succeed, leave *offset
    * unchanged, and zero *layout so stale offsets are never leaked. */
   VkAccelerationStructureGeometryKHR ok_g = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
   };
   const struct hk_host_as_staging zero_layout = {0};
   assert(hk_host_as_stage_layout(&ok_g, &empty_r, &l, &bytes));
   assert(staging_equal(&l, &zero_layout));
   assert(bytes == 512);
}

static void check_layout_aliasing_and_src_overflow(void)
{
   uint32_t data[32] = {0};
   VkAccelerationStructureGeometryKHR g_aabb = {
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {.stride = 32, .data.hostAddress = data},
   };
   VkAccelerationStructureBuildRangeInfoKHR r_aabb = {.primitiveCount = 2};

   /* Typed-union exact overlap between layout and offset must fail closed
    * without mutating the union. */
   union {
      struct hk_host_as_staging layout;
      uint64_t offset;
   } alias_exact;
   memset(&alias_exact, 0, sizeof(alias_exact));
   alias_exact.layout.vertices = 256;
   alias_exact.layout.data = 0x1234;
   const uint64_t exact_before_data = alias_exact.layout.data;
   assert(!hk_host_as_stage_layout(&g_aabb, &r_aabb, &alias_exact.layout,
                                   &alias_exact.offset));
   assert(alias_exact.offset == 256);
   assert(alias_exact.layout.data == exact_before_data);

   /* Partial overlap: offset points to layout.indices inside layout. */
   struct hk_host_as_staging partial_layout = {.indices = 256, .data = 0x5678};
   assert(!hk_host_as_stage_layout(&g_aabb, &r_aabb, &partial_layout,
                                   &partial_layout.indices));
   assert(partial_layout.indices == 256);
   assert(partial_layout.data == 0x5678);

   /* Input/output aliasing via typed union: range overlaps offset. */
   union {
      VkAccelerationStructureBuildRangeInfoKHR range;
      uint64_t offset;
   } alias_io;
   memset(&alias_io, 0, sizeof(alias_io));
   alias_io.range.primitiveCount = 2;
   struct hk_host_as_staging out_l = {0};
   assert(!hk_host_as_stage_layout(&g_aabb, &alias_io.range, &out_l,
                                   &alias_io.offset));
   assert(alias_io.range.primitiveCount == 2);

   /* Positive control: adjacent non-overlapping layout and offset succeed. */
   struct {
      struct hk_host_as_staging layout;
      uint64_t offset;
   } adjacent;
   memset(&adjacent, 0, sizeof(adjacent));
   adjacent.offset = 256;
   assert(hk_host_as_stage_layout(&g_aabb, &r_aabb, &adjacent.layout,
                                  &adjacent.offset));
   assert(adjacent.layout.data == 256);
   assert(adjacent.offset == 512);

   /* AABB source offset + span uint64_t overflow: aabb_bytes fits stage_advance
    * from offset 0, but primitiveOffset + aabb_bytes wraps uint64_t. */
   VkAccelerationStructureGeometryKHR g_ovf = {
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .stride = UINT64_MAX - 512,
         .data.hostAddress = data,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r_ovf = {
      .primitiveCount = 2,
      .primitiveOffset = 1024,
   };
   struct hk_host_as_staging ovf_l = {.data = 0x9999};
   uint64_t ovf_bytes = 0;
   assert(!hk_host_as_stage_layout(&g_ovf, &r_ovf, &ovf_l, &ovf_bytes));
   assert(ovf_bytes == 0);
   assert(ovf_l.data == 0x9999);
}

static void check_unaligned_staging(void)
{
   /* 1. Instances arrayOfPointers with unaligned primitiveOffset = 3 and
    * unaligned staging destination map + 1. Unmodified code casts src directly
    * to (const void *const *) and map to (VkAccelerationStructureInstanceKHR *),
    * trapping under -fsanitize=alignment. */
   VkAccelerationStructureInstanceKHR inst = {0};
   inst.instanceCustomIndex = 0x12345;
   inst.mask = 0xff;
   inst.transform.matrix[0][0] = 1.0f;
   inst.transform.matrix[1][1] = 1.0f;
   inst.transform.matrix[2][2] = 1.0f;

   uint8_t ptr_buf[32];
   memset(ptr_buf, 0x55, sizeof(ptr_buf));
   const void *inst_ptr = &inst;
   memcpy(ptr_buf + 3, &inst_ptr, sizeof(inst_ptr));

   VkAccelerationStructureGeometryKHR g_inst = {
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .arrayOfPointers = VK_TRUE,
         .data.hostAddress = ptr_buf,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r_inst = {
      .primitiveCount = 1,
      .primitiveOffset = 3,
   };
   struct hk_host_as_staging l_inst = {0};
   uint64_t bytes = 0;
   assert(hk_host_as_stage_layout(&g_inst, &r_inst, &l_inst, &bytes));

   uint8_t raw_map[1024];
   memset(raw_map, 0xcc, sizeof(raw_map));
   uint8_t *unaligned_map = raw_map + 1;
   published_size = 0;
   assert(hk_host_as_stage_geometries(1, &g_inst, &r_inst, &l_inst,
                                      unaligned_map, va, bytes));
   normalized(&r_inst);
   assert(!g_inst.geometry.instances.arrayOfPointers);
   assert(g_inst.geometry.instances.data.deviceAddress == va + l_inst.data);
   assert(!memcmp(unaligned_map + l_inst.data, &inst, sizeof(inst)));

   /* 2. Indexed triangles staged into unaligned destination map + 1. Unmodified
    * code casts (map + layout->indices) directly to uint32_t *. */
   uint32_t verts[12];
   for (unsigned i = 0; i < 12; ++i)
      verts[i] = 3000 + i;
   uint16_t indices[3] = {0, 2, 1};
   VkAccelerationStructureGeometryKHR g_tri = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexStride = 16,
         .vertexData.hostAddress = verts,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_UINT16,
         .indexData.hostAddress = indices,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR r_tri = {.primitiveCount = 1};
   struct hk_host_as_staging l_tri = {0};
   bytes = 0;
   assert(hk_host_as_stage_layout(&g_tri, &r_tri, &l_tri, &bytes));
   memset(raw_map, 0xcc, sizeof(raw_map));
   assert(hk_host_as_stage_geometries(1, &g_tri, &r_tri, &l_tri, unaligned_map,
                                      va, bytes));
   normalized(&r_tri);
   const uint32_t expected_idx[3] = {0, 2, 1};
   assert(!memcmp(unaligned_map + l_tri.indices, expected_idx,
                  sizeof(expected_idx)));
}

static void check_stage_geometries_guards(void)
{
   uint32_t verts[32];
   for (unsigned i = 0; i < 32; ++i)
      verts[i] = 4000 + i;
   uint16_t indices[3] = {0, 1, 2};

   VkAccelerationStructureGeometryKHR base_g = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexStride = 16,
         .vertexData.hostAddress = verts,
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_UINT16,
         .indexData.hostAddress = indices,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR base_r = {
      .primitiveCount = 1,
      .primitiveOffset = 0,
      .firstVertex = 0,
      .transformOffset = 0,
   };
   struct hk_host_as_staging base_l = {0};
   uint64_t bytes = 0;
   assert(hk_host_as_stage_layout(&base_g, &base_r, &base_l, &bytes));
   assert(bytes >= 512);

   uint8_t map[1024];
   memset(map, 0x77, sizeof(map));

   /* 1. NULL pointer guards must fail closed without crashing or flushing. */
   published_size = 0;
   assert(!hk_host_as_stage_geometries(1, NULL, &base_r, &base_l, map, va, bytes));
   assert(!hk_host_as_stage_geometries(1, &base_g, NULL, &base_l, map, va, bytes));
   assert(!hk_host_as_stage_geometries(1, &base_g, &base_r, NULL, map, va, bytes));
   assert(!hk_host_as_stage_geometries(1, &base_g, &base_r, &base_l, NULL, va, bytes));
   assert(!hk_host_as_stage_geometries(0, NULL, NULL, NULL, NULL, va, bytes));
   assert(hk_host_as_stage_geometries(0, NULL, NULL, NULL, NULL, va, 0));
   assert(published_size == 0);

   /* 2. Invalid 48-bit GPU VA spans (va == 0, va >= 1<<48, va + size > 1<<48)
    * must fail closed without mutating geometry/range/map or flushing. */
   const uint64_t bad_vas[] = {
      0,
      UINT64_C(1) << 48,
      (UINT64_C(1) << 48) - (bytes / 2),
      UINT64_MAX - 16,
   };
   for (unsigned i = 0; i < sizeof(bad_vas) / sizeof(bad_vas[0]); ++i) {
      VkAccelerationStructureGeometryKHR g = base_g;
      VkAccelerationStructureBuildRangeInfoKHR r = base_r;
      r.primitiveOffset = 4;
      memset(map, 0x77, sizeof(map));
      published_size = 0;
      assert(!hk_host_as_stage_geometries(1, &g, &r, &base_l, map, bad_vas[i],
                                          bytes));
      assert(published_size == 0);
      assert(r.primitiveOffset == 4);
      assert(g.geometry.triangles.vertexData.hostAddress == verts);
      assert(map[0] == 0x77);
   }

   /* 3. Undersized staging buffer (`size` smaller than layout) must fail closed
    * without overflowing `map` or mutating geometry/range. */
   {
      VkAccelerationStructureGeometryKHR g = base_g;
      VkAccelerationStructureBuildRangeInfoKHR r = base_r;
      r.primitiveOffset = 0;
      r.firstVertex = 0;
      memset(map, 0x77, sizeof(map));
      published_size = 0;
      assert(!hk_host_as_stage_geometries(1, &g, &r, &base_l, map, va, 128));
      assert(published_size == 0);
      assert(g.geometry.triangles.vertexData.hostAddress == verts);
      for (unsigned i = 0; i < sizeof(map); ++i)
         assert(map[i] == 0x77);
   }

   /* 4. Multi-geometry atomic fail-closed: valid geometry 0 + invalid geometry
    * 1 (bad indexType) must NOT mutate geometry 0 or map. */
   {
      VkAccelerationStructureGeometryKHR gs[2] = {base_g, base_g};
      gs[1].geometry.triangles.indexType = (VkIndexType)0x7fffffff;
      VkAccelerationStructureBuildRangeInfoKHR rs[2] = {base_r, base_r};
      rs[0].transformOffset = 16;
      struct hk_host_as_staging ls[2] = {base_l, base_l};
      memset(map, 0x77, sizeof(map));
      published_size = 0;
      assert(!hk_host_as_stage_geometries(2, gs, rs, ls, map, va, bytes));
      assert(published_size == 0);
      assert(rs[0].transformOffset == 16);
      assert(gs[0].geometry.triangles.vertexData.hostAddress == verts);
      assert(map[0] == 0x77);
   }

   /* 5. Overlapping map and layout via typed union must fail closed. */
   {
      union {
         struct hk_host_as_staging layout;
         uint8_t map[1024];
      } overlap;
      memset(&overlap, 0x66, sizeof(overlap));
      overlap.layout = base_l;
      VkAccelerationStructureGeometryKHR g = base_g;
      VkAccelerationStructureBuildRangeInfoKHR r = base_r;
      published_size = 0;
      assert(!hk_host_as_stage_geometries(1, &g, &r, &overlap.layout,
                                          overlap.map, va, bytes));
      assert(published_size == 0);
      assert(staging_equal(&overlap.layout, &base_l));
      assert(g.geometry.triangles.vertexData.hostAddress == verts);
   }

   /* 6. Positive control: exact max 48-bit GPU VA boundary (`va + size == 1<<48`)
    * and empty-geometry (`primitiveCount == 0`, `size == 0`) still succeed. */
   {
      VkAccelerationStructureGeometryKHR g = base_g;
      VkAccelerationStructureBuildRangeInfoKHR r = base_r;
      const uint64_t max_va = (UINT64_C(1) << 48) - bytes;
      memset(map, 0, sizeof(map));
      published_size = 0;
      assert(hk_host_as_stage_geometries(1, &g, &r, &base_l, map, max_va,
                                         bytes));
      assert(published_size == bytes);
      normalized(&r);
      assert(g.geometry.triangles.vertexData.deviceAddress ==
             max_va + base_l.vertices);
      assert(g.geometry.triangles.indexData.deviceAddress ==
             max_va + base_l.indices);
   }
   {
      VkAccelerationStructureGeometryKHR g = {
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      VkAccelerationStructureBuildRangeInfoKHR r = {
         .primitiveCount = 0,
         .primitiveOffset = 12,
         .firstVertex = 3,
         .transformOffset = 4,
      };
      struct hk_host_as_staging l = {0};
      const uint64_t edge_va = (UINT64_C(1) << 48) - 16;
      published_size = 0;
      assert(hk_host_as_stage_geometries(1, &g, &r, &l, NULL, edge_va, 0));
      assert(published_size == 0);
      normalized(&r);
      assert(g.geometry.triangles.vertexData.deviceAddress == edge_va);
      assert(g.geometry.triangles.indexData.deviceAddress == edge_va);
      assert(g.geometry.triangles.transformData.deviceAddress == 0);
   }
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
      if (!strcmp(argv[1], "--check-zero-primitive-validation")) {
         check_zero_primitive_validation();
         return 0;
      }
      if (!strcmp(argv[1], "--check-layout-aliasing-and-src-overflow")) {
         check_layout_aliasing_and_src_overflow();
         return 0;
      }
      if (!strcmp(argv[1], "--check-unaligned-staging")) {
         check_unaligned_staging();
         return 0;
      }
      if (!strcmp(argv[1], "--check-stage-geometries-guards")) {
         check_stage_geometries_guards();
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
   check_zero_primitive_validation();
   check_layout_aliasing_and_src_overflow();
   check_unaligned_staging();
   check_stage_geometries_guards();
   const unsigned counts[] = {65535, 65536, 65537};
   for (unsigned i = 0; i < 3; ++i)
      for (unsigned p = 0; p < 2; ++p) instances(counts[i], p);
   puts("PASS: published host geometry offsets, bounds/overflow checks, and 65,535/65,536/65,537 packed/pointer instances");
   return 0;
}
