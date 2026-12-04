/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Every chip gets one native AS format end to end: the format the AS entry
 * points dispatch on (hk_agx3_as_format_for_chip()), the encoding scratch
 * and image layout its builds size and address, and the node encoder and
 * refit programs its pipelines are created from. GEN1 (G17P and the other
 * non-M5 chips) and M5 (G17G/G17S) must not share any of them.
 */
#undef NDEBUG
#include "hk_acceleration_structure.h"
#include "hk_agx3_as_layout.h"
#include "hk_device.h"
#include "hk_m5_acceleration_structure.h"
#include "bvh/hk_build_interface.h"
#include "bvh/vk_bvh_defines.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* x of the LocalSize execution mode of a SPIR-V compute module. */
static unsigned
spirv_local_size_x(const uint32_t *code, size_t size_B)
{
   assert(size_B >= 20 && size_B % 4 == 0 && code[0] == 0x07230203);
   unsigned x = 0, modes = 0;
   for (size_t i = 5; i < size_B / 4;) {
      const unsigned words = code[i] >> 16, op = code[i] & 0xffff;
      assert(words && i + words <= size_B / 4);
      if (op == 16 /* OpExecutionMode */ && words >= 6 &&
          code[i + 2] == 17 /* LocalSize */) {
         x = code[i + 3];
         assert(code[i + 4] == 1 && code[i + 5] == 1);
         modes++;
      }
      i += words;
   }
   assert(modes == 1);
   return x;
}

/* A triangle leaf of `count` children fills the same slots in both leaf
 * layouts, each slot once: records then quantized blocks (records first,
 * G15) or blocks then records. */
static void
check_leaf_slots(unsigned records_first)
{
   for (unsigned count = 1; count <= 8; ++count) {
      const unsigned capacity = count < 4 ? count : 4;
      const unsigned blocks = (count + capacity - 1) / capacity;
      unsigned used = 0;
      for (unsigned c = 0; c < count; ++c) {
         const unsigned slot =
            records_first ? HK_AGX3_LEAF_RECORD_SLOT_RECORDS_FIRST(blocks, c)
                          : HK_AGX3_LEAF_RECORD_SLOT_BLOCKS_FIRST(blocks, c);
         assert(slot < count + blocks && !(used & (1u << slot)));
         assert(slot == (records_first ? c : blocks + c));
         used |= 1u << slot;
      }
      for (unsigned b = 0; b < blocks; ++b) {
         const unsigned slot =
            records_first ? HK_AGX3_LEAF_QTB_SLOT_RECORDS_FIRST(count, b)
                          : HK_AGX3_LEAF_QTB_SLOT_BLOCKS_FIRST(count, b);
         assert(slot < count + blocks && !(used & (1u << slot)));
         assert(slot == (records_first ? count + b : b));
         used |= 1u << slot;
      }
      assert(used == (1u << (count + blocks)) - 1);
   }
}

static void
check_program(const struct hk_gen1_program *a, const struct hk_gen1_program *b)
{
   assert(a->code && b->code && a->code != b->code && strcmp(a->name, b->name));
   assert(a->size_B != b->size_B || memcmp(a->code, b->code, a->size_B));
   assert(spirv_local_size_x(a->code, a->size_B) ==
          spirv_local_size_x(b->code, b->size_B));
}

static void
check_layout(enum hk_agx3_as_format format, uint32_t leaves,
             const struct hk_agx3_as_layout *l)
{
   const uint32_t align = format == HK_AGX3_AS_FORMAT_M5 ? 1024 : 16384;
   assert(hk_agx3_as_image_align(format) == align);
   assert(hk_agx3_as_plan_tail(format) == 48);
   if (!leaves) {
      assert(l->slot_bound == 3 && l->encode_bytes == 0);
      assert(l->as_bytes == 192 + (align == 16384 ? 0 : 16 + align - 1));
      return;
   }
   const uint64_t nodes = (uint64_t)leaves + (leaves > 1 ? leaves : 2) - 1;
   const uint64_t slots = (uint64_t)leaves * 4 + 1;
   assert(l->node_bound == nodes && l->slot_bound == slots);
   assert(l->jobs == nodes * 16 && l->envelope == l->jobs + nodes * 64);
   assert(l->state == l->envelope + 48);
   /* The plan writes the indirect encode dispatch after its state. */
   assert(l->node_status == l->state + 48);
   assert(l->envelope_status == l->node_status + nodes * 4);
   const uint64_t refit_levels = (l->envelope_status + 4 + 7) & ~7u;
   assert(l->refit_levels == refit_levels);
   assert(l->encode_bytes == refit_levels +
          (format == HK_AGX3_AS_FORMAT_GEN1 ? 16 * 12 : 0));
   assert(l->as_bytes == slots * HK_AGX3_AS_SLOT_B + 184 +
          (format == HK_AGX3_AS_FORMAT_M5 ? 16 : 0) +
                            (align == 16384 ? 0 : align - 1));
}

static struct vk_build_config m5_build_config_probe;

static VkDeviceSize
probe_m5_as_size(VkDevice _device,
                 const struct vk_acceleration_structure_build_state *state)
{
   m5_build_config_probe = state->config;
   return hk_m5_get_as_size(_device, state);
}

static const struct vk_acceleration_structure_build_ops probe_m5_build_ops = {
   .get_build_config = hk_m5_native_build_config,
   .get_as_size = probe_m5_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .get_update_scratch_size = hk_m5_update_scratch_size,
};

static VkAccelerationStructureBuildSizesInfoKHR
run_m5_build_config_probe(struct hk_device *dev,
                          VkAccelerationStructureTypeKHR type,
                          VkBuildAccelerationStructureModeKHR mode,
                          VkBuildAccelerationStructureFlagsKHR flags,
                          uint32_t leaf_count)
{
   const VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                         ? VK_GEOMETRY_TYPE_INSTANCES_KHR
                         : VK_GEOMETRY_TYPE_TRIANGLES_KHR,
   };
   const VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = flags,
      .mode = mode,
      .geometryCount = 1,
      .pGeometries = &geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   memset(&m5_build_config_probe, 0, sizeof(m5_build_config_probe));
   vk_get_as_build_sizes(hk_device_to_handle(dev),
                         VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                         &info, &leaf_count, &sizes, &dev->accel_struct_args);
   return sizes;
}

static void
check_m5_updateable_hploc_config(void)
{
   struct hk_device dev = {
      .vk.base.type = VK_OBJECT_TYPE_DEVICE,
      .vk.as_build_ops = &probe_m5_build_ops,
      .dev.chip = AGX_CHIP_G17S,
      .m5_native_as = true,
      .accel_struct_args = {
         .subgroup_size = 32,
         .bvh_bounds_offset = 0x50,
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 2,
         .morton_phase_dispatch = true,
         .hploc_shuffle_max_leaves = 4096,
         .has_update = true,
      },
   };

   const VkBuildAccelerationStructureFlagsKHR upd =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR cmp =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_build =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_trace =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

   static const struct {
      VkAccelerationStructureTypeKHR type;
      VkBuildAccelerationStructureModeKHR mode;
      VkBuildAccelerationStructureFlagsKHR flags;
      uint32_t leaves;
      enum vk_internal_build_type expect_type;
      bool expect_updateable;
   } cases[] = {
      /* Updateable BLAS initial builds (>4 leaves) use H-PLOC unless
       * PREFER_FAST_BUILD is set. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 5, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },

      /* Small BLAS (<=4 leaves) stays on LBVH. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 1, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },

      /* PREFER_FAST_BUILD keeps LBVH even with ALLOW_UPDATE / COMPACTION. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp | fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_build | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },

      /* MODE_UPDATE always stays on UPDATE. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_UPDATE, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_UPDATE, true },

      /* Non-updateable BLAS behavior is preserved. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        cmp, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, false },

      /* TLAS behavior is preserved across <=4 leaves, updateable, and static. */
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      run_m5_build_config_probe(&dev, cases[i].type, cases[i].mode,
                                cases[i].flags, cases[i].leaves);
      assert(m5_build_config_probe.internal_type == cases[i].expect_type);
      assert(m5_build_config_probe.updateable == cases[i].expect_updateable);
      assert(((m5_build_config_probe.build_flags &
               VK_BUILD_FLAG_ALWAYS_ACTIVE) != 0) == cases[i].expect_updateable);
      /* Top-level builds use packed 64-bit Morton keys up to
       * VK_PACKED64_MAX_LEAVES (65534) and fall back to 12-byte u64 keys
       * above that; updates and bottom-level builds keep 32-bit keys. */
      const bool expect_tlas_build =
         cases[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
         cases[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      assert(m5_build_config_probe.packed_u64_keys ==
             (expect_tlas_build && cases[i].leaves <= VK_PACKED64_MAX_LEAVES));
      assert(m5_build_config_probe.u64_keys ==
             (expect_tlas_build && cases[i].leaves > VK_PACKED64_MAX_LEAVES));
   }

   /* Top-level builds select packed 64-bit keys for <= 65534 leaves (both
    * LBVH and H-PLOC) and fall back cleanly to 12-byte u64 keys for > 65534.
    * A size query ignores mode, so a top-level query that names UPDATE must
    * still cover the build, and one that names BUILD must cover a later
    * update. */
   static const uint32_t tlas_leaves[] = {
      0, 1, 2, 4, 5, 16, 64, 300, 512, 513, 1024, 1600, 6000, 8192,
      65534, 65535, 65536, 100000
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tlas_leaves); ++i) {
      const bool expect_packed = tlas_leaves[i] <= VK_PACKED64_MAX_LEAVES;
      for (unsigned u = 0; u < 2; ++u) {
         const VkBuildAccelerationStructureFlagsKHR f = u ? upd : 0;
         const VkAccelerationStructureBuildSizesInfoKHR build =
            run_m5_build_config_probe(&dev,
                                      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                      VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                      f, tlas_leaves[i]);
         assert(m5_build_config_probe.packed_u64_keys == expect_packed);
         assert(m5_build_config_probe.u64_keys == !expect_packed);
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_PACKED_64BIT_KEYS) != 0) == expect_packed);
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_64BIT_KEYS) != 0) == !expect_packed);
         assert(m5_build_config_probe.internal_type ==
                (tlas_leaves[i] <= 4 ? VK_INTERNAL_BUILD_TYPE_LBVH
                                     : VK_INTERNAL_BUILD_TYPE_HPLOC));
         const VkAccelerationStructureBuildSizesInfoKHR as_update =
            run_m5_build_config_probe(&dev,
                                      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                      VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                                      f, tlas_leaves[i]);
         assert(!m5_build_config_probe.packed_u64_keys);
         assert(!m5_build_config_probe.u64_keys);
         assert(build.accelerationStructureSize ==
                as_update.accelerationStructureSize);
         assert(as_update.buildScratchSize >= build.buildScratchSize);
         if (u)
            assert(build.updateScratchSize >= as_update.updateScratchSize);
      }
      run_m5_build_config_probe(&dev,
                                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                0, tlas_leaves[i]);
      assert(!m5_build_config_probe.packed_u64_keys);
      assert(!m5_build_config_probe.u64_keys);
   }

   /* Scratch-size compatibility: H-PLOC initial builds and subsequent LBVH
    * refits share the same AS and build scratch sizes (dominated by M5 encode
    * scratch), and the reported updateScratchSize covers the update path's
    * LBVH node space and arrival counters. */
   static const uint32_t scratch_leaves[] = { 5, 64, 2048, 8192 };
   for (unsigned i = 0; i < ARRAY_SIZE(scratch_leaves); ++i) {
      const VkAccelerationStructureBuildSizesInfoKHR hploc =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                   upd, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_HPLOC);
      const VkAccelerationStructureBuildSizesInfoKHR update =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                                   upd, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE);
      const VkAccelerationStructureBuildSizesInfoKHR lbvh =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                   upd | fast_build, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_LBVH);
      assert(hploc.accelerationStructureSize > 0);
      assert(hploc.accelerationStructureSize == lbvh.accelerationStructureSize);
      assert(hploc.accelerationStructureSize == update.accelerationStructureSize);
      assert(hploc.buildScratchSize == lbvh.buildScratchSize);
      assert(hploc.buildScratchSize == update.buildScratchSize);
      assert(hploc.updateScratchSize >= update.updateScratchSize);
      assert(hploc.updateScratchSize >=
             update.buildScratchSize +
             (uint64_t)(scratch_leaves[i] - 1) * sizeof(uint32_t));
   }
}


/* Reference CPU mirrors of morton_sort.comp / vk_bvh_helpers.h / lbvh_main.comp /
 * hploc_internal.comp packed64 helpers. */
static uint64_t
ref_expand_bits16(uint32_t x)
{
   x = (x | (x << 16)) & 0xff0000ffu;
   uint64_t v = (uint64_t)x;
   v = (v | (v << 8)) & 0x000000f00f00f00full;
   v = (v | (v << 4)) & 0x00000c30c30c30c3ull;
   v = (v | (v << 2)) & 0x0000249249249249ull;
   return v;
}

static uint64_t
ref_morton_code48(uint32_t x, uint32_t y, uint32_t z)
{
   return (ref_expand_bits16(x) << 2) | (ref_expand_bits16(y) << 1) |
          ref_expand_bits16(z);
}

static float
ref_clamp_norm(float v)
{
   if (isnan(v))
      return 0.0f;
   if (v < 0.0f)
      return 0.0f;
   if (v > 1.0f)
      return 1.0f;
   return v;
}

static uint64_t
ref_pack_key64(float nx, float ny, float nz, uint32_t ir_id, uint32_t leaf_index)
{
   if (ir_id == VK_BVH_INVALID_NODE)
      return UINT64_MAX;

   nx = ref_clamp_norm(nx);
   ny = ref_clamp_norm(ny);
   nz = ref_clamp_norm(nz);
   uint64_t morton = ref_morton_code48((uint32_t)(nx * 65535.0f),
                                       (uint32_t)(ny * 65535.0f),
                                       (uint32_t)(nz * 65535.0f));
   return (morton << 16) | (uint64_t)(leaf_index & 0xFFFFu);
}

static uint32_t
ref_unpack_packed64_id(uint64_t packed, uint32_t ir_stride, uint32_t ir_type)
{
   uint32_t leaf_index = (uint32_t)(packed & 0xFFFFu);
   if (leaf_index == VK_PACKED64_INVALID_LEAF)
      return VK_BVH_INVALID_NODE;
   return (leaf_index * ir_stride) | ir_type;
}

static int
cmp_u64(const void *a, const void *b)
{
   uint64_t x = *(const uint64_t *)a;
   uint64_t y = *(const uint64_t *)b;
   return (x > y) - (x < y);
}

static int32_t
ref_find_msb64(uint64_t x)
{
   if (x == 0)
      return -1;
   return 63 - __builtin_clzll(x);
}

static int32_t
ref_lbvh_lcp_packed64(const uint64_t *keys, int32_t i, int32_t j, uint32_t n)
{
   if (j < 0 || (uint32_t)j >= n)
      return -1;
   uint64_t diff = keys[i] ^ keys[j];
   int32_t ret = 0;
   if (keys[i] == keys[j]) {
      ret += 64;
      diff = (uint64_t)(i ^ j);
   }
   return ret + 63 - ref_find_msb64(diff);
}

static uint32_t
ref_hploc_delta_packed64(const uint64_t *keys, uint32_t index)
{
   uint64_t diff = keys[index] ^ keys[index + 1];
   if (diff != 0)
      return 32u + (uint32_t)ref_find_msb64(diff);
   return (uint32_t)(31 - __builtin_clz(index ^ (index + 1)));
}

static void
verify_lbvh_packed64_case(uint32_t leaf_count, uint32_t seed, bool force_dupes,
                          bool inject_inactive)
{
   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;
   uint64_t *keys = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint32_t *expected_active =
      leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t active_count = 0;
   uint32_t rng = seed;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      rng = rng * 1664525u + 1013904223u;
      bool inactive = inject_inactive && ((rng & 3u) == 0u);
      if (inactive) {
         keys[i] = ref_pack_key64(0.5f, 0.5f, 0.5f, VK_BVH_INVALID_NODE, i);
         assert(keys[i] == UINT64_MAX);
         assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type) ==
                VK_BVH_INVALID_NODE);
      } else {
         float x = force_dupes ? ((i & 7u) ? 0.5f : 1.0f)
                               : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float y = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float z = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         uint32_t ir_id = (i * ir_stride) | ir_type;
         keys[i] = ref_pack_key64(x, y, z, ir_id, i);
         assert(keys[i] < UINT64_MAX);
         assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type) == ir_id);
         expected_active[i] = 1;
         active_count++;
      }
   }

   if (leaf_count > 1)
      qsort(keys, leaf_count, sizeof(uint64_t), cmp_u64);

   /* All active leaves sort strictly ascending before all inactive leaves. */
   for (uint32_t i = 0; i < active_count; ++i) {
      assert(keys[i] < UINT64_MAX);
      assert((keys[i] & 0xFFFFu) < leaf_count);
      if (i > 0)
         assert(keys[i - 1] < keys[i]);
   }
   for (uint32_t i = active_count; i < leaf_count; ++i) {
      assert(keys[i] == UINT64_MAX);
      assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type) ==
             VK_BVH_INVALID_NODE);
   }

   if (active_count <= 1) {
      if (active_count == 1) {
         uint32_t id = ref_unpack_packed64_id(keys[0], ir_stride, ir_type);
         uint32_t idx = (id & ~3u) / ir_stride;
         assert((id & 3u) == ir_type && idx < leaf_count && expected_active[idx]);
      }
      free(keys);
      free(expected_active);
      return;
   }

   /* Run Karras LBVH (exact mirror of lbvh_main.comp). */
   const uint32_t internal_count = active_count - 1;
   uint32_t *parent = calloc(internal_count, sizeof(uint32_t));
   uint32_t *leaf_seen = calloc(leaf_count, sizeof(uint32_t));
   uint32_t *internal_seen = calloc(internal_count, sizeof(uint32_t));
   for (uint32_t i = 0; i < internal_count; ++i)
      parent[i] = VK_BVH_INVALID_NODE;

   for (int32_t id = 0; id < (int32_t)internal_count; ++id) {
      int32_t left_lcp = ref_lbvh_lcp_packed64(keys, id, id - 1, active_count);
      int32_t right_lcp = ref_lbvh_lcp_packed64(keys, id, id + 1, active_count);
      int32_t dir = right_lcp > left_lcp ? 1 : -1;
      int32_t lcp_min = left_lcp < right_lcp ? left_lcp : right_lcp;

      int32_t lmax = 128;
      while (ref_lbvh_lcp_packed64(keys, id, id + dir * lmax, active_count) > lcp_min)
         lmax *= 2;

      int32_t length = 0;
      for (int32_t t = lmax / 2; t >= 1; t /= 2) {
         if (ref_lbvh_lcp_packed64(keys, id, id + (length + t) * dir, active_count) > lcp_min)
            length += t;
      }
      int32_t other_end = id + length * dir;
      int32_t lcp_node = ref_lbvh_lcp_packed64(keys, id, other_end, active_count);
      int32_t child_range = 0;
      for (int32_t diff = 2; diff < 2 * length; diff *= 2) {
         int32_t t = (length + diff - 1) / diff;
         if (ref_lbvh_lcp_packed64(keys, id, id + (child_range + t) * dir, active_count) > lcp_node)
            child_range += t;
      }
      int32_t child_split = id + child_range * dir;
      int32_t left = child_split + (dir < 0 ? dir : 0);
      int32_t right = left + 1;
      int32_t lo = id < other_end ? id : other_end;
      int32_t hi = id > other_end ? id : other_end;
      assert(left >= lo && right <= hi);

      bool left_leaf = (lo == left);
      bool right_leaf = (hi == right);

      if (left_leaf) {
         uint32_t lid = ref_unpack_packed64_id(keys[left], ir_stride, ir_type);
         assert(lid != VK_BVH_INVALID_NODE && (lid & 3u) == ir_type);
         uint32_t orig = (lid & ~3u) / ir_stride;
         assert(orig < leaf_count && expected_active[orig]);
         leaf_seen[orig]++;
      } else {
         assert(left >= 0 && (uint32_t)left < internal_count);
         parent[left] = (uint32_t)id;
         internal_seen[left]++;
      }

      if (right_leaf) {
         uint32_t rid = ref_unpack_packed64_id(keys[right], ir_stride, ir_type);
         assert(rid != VK_BVH_INVALID_NODE && (rid & 3u) == ir_type);
         uint32_t orig = (rid & ~3u) / ir_stride;
         assert(orig < leaf_count && expected_active[orig]);
         leaf_seen[orig]++;
      } else {
         assert(right >= 0 && (uint32_t)right < internal_count);
         parent[right] = (uint32_t)id;
         internal_seen[right]++;
      }
   }

   for (uint32_t i = 0; i < leaf_count; ++i)
      assert(leaf_seen[i] == expected_active[i]);
   assert(internal_seen[0] == 0 && parent[0] == VK_BVH_INVALID_NODE);
   for (uint32_t i = 1; i < internal_count; ++i)
      assert(internal_seen[i] == 1 && parent[i] != VK_BVH_INVALID_NODE);

   free(parent);
   free(leaf_seen);
   free(internal_seen);
   free(keys);
   free(expected_active);
}

/* Verify H-PLOC radix-tree traversal + cluster_ids split invariant:
 * child ranges with index_range <= cluster_threshold read original leaves from
 * read-only args.ids, while larger child ranges read merged 32-bit IR node IDs
 * from args.cluster_ids (the other sort ping-pong buffer). */
struct ref_hploc_node {
   uint32_t child[2];
};

static uint32_t
ref_hploc_build_rec(const uint64_t *keys, uint32_t *cluster_ids,
                    uint32_t start, uint32_t end, uint32_t active_leaf_count,
                    uint32_t cluster_threshold, uint32_t ir_stride,
                    uint32_t ir_type, uint32_t internal_base,
                    struct ref_hploc_node *nodes, uint32_t *internal_alloc,
                    uint32_t *read_ids_hits, uint32_t *read_cluster_hits)
{
   assert(start <= end);
   if (start == end)
      return 0;

   /* Find split point with maximum delta in [start, end - 1]. */
   uint32_t split = start;
   uint32_t best_delta = ref_hploc_delta_packed64(keys, start);
   for (uint32_t i = start + 1; i < end; ++i) {
      uint32_t d = ref_hploc_delta_packed64(keys, i);
      assert(d != best_delta || i != split);
      if (d > best_delta) {
         best_delta = d;
         split = i;
      }
   }

   ref_hploc_build_rec(keys, cluster_ids, start, split, active_leaf_count,
                       cluster_threshold, ir_stride, ir_type, internal_base,
                       nodes, internal_alloc, read_ids_hits, read_cluster_hits);
   ref_hploc_build_rec(keys, cluster_ids, split + 1, end, active_leaf_count,
                       cluster_threshold, ir_stride, ir_type, internal_base,
                       nodes, internal_alloc, read_ids_hits, read_cluster_hits);

   uint32_t range_size = end - start + 1;
   bool is_root = (range_size == active_leaf_count);
   if (!is_root && range_size <= cluster_threshold)
      return 0;

   uint32_t left_range = split + 1 - start;
   uint32_t right_range = end - split;
   uint32_t local_ids[32];
   uint32_t count = 0;

   /* Exact mirror of hploc_internal.comp cluster load. */
   for (uint32_t lane = 0; lane < cluster_threshold; ++lane) {
      if (lane < left_range) {
         uint32_t id;
         if (left_range > cluster_threshold) {
            id = cluster_ids[start + lane];
            (*read_cluster_hits)++;
         } else {
            id = ref_unpack_packed64_id(keys[start + lane], ir_stride, ir_type);
            (*read_ids_hits)++;
         }
         if (id != VK_BVH_INVALID_NODE)
            local_ids[count++] = id;
      }
   }
   for (uint32_t lane = 0; lane < cluster_threshold; ++lane) {
      if (lane < right_range) {
         uint32_t id;
         if (right_range > cluster_threshold) {
            id = cluster_ids[split + 1 + lane];
            (*read_cluster_hits)++;
         } else {
            id = ref_unpack_packed64_id(keys[split + 1 + lane], ir_stride, ir_type);
            (*read_ids_hits)++;
         }
         if (id != VK_BVH_INVALID_NODE)
            local_ids[count++] = id;
      }
   }

   /* Merge pairs down to target (1 at root, <= cluster_threshold otherwise). */
   uint32_t target = is_root ? 1u : cluster_threshold;
   assert(count >= target);
   while (count > target) {
      uint32_t idx = (*internal_alloc)++;
      nodes[idx].child[0] = local_ids[count - 2];
      nodes[idx].child[1] = local_ids[count - 1];
      uint32_t dst_offset = internal_base + idx * sizeof(struct vk_ir_box_node);
      local_ids[count - 2] = dst_offset | vk_ir_node_internal;
      count--;
   }

   /* Exact mirror of hploc_internal.comp writeback into cluster_ids. */
   uint32_t write_n = range_size < cluster_threshold ? range_size : cluster_threshold;
   for (uint32_t lane = 0; lane < write_n; ++lane) {
      cluster_ids[start + lane] =
         lane < count ? local_ids[lane] : VK_BVH_INVALID_NODE;
   }
   return local_ids[0];
}

static void
ref_count_hploc_leaves(const struct ref_hploc_node *nodes, uint32_t node_id,
                       uint32_t internal_base, uint32_t ir_stride,
                       uint32_t ir_type, uint32_t leaf_count,
                       uint32_t *leaf_seen)
{
   assert(node_id != VK_BVH_INVALID_NODE);
   uint32_t type = node_id & 3u;
   uint32_t off = node_id & ~3u;
   if (type == ir_type) {
      assert(off % ir_stride == 0);
      uint32_t orig = off / ir_stride;
      assert(orig < leaf_count);
      leaf_seen[orig]++;
   } else {
      assert(type == vk_ir_node_internal);
      assert(off >= internal_base);
      uint32_t idx = (off - internal_base) / sizeof(struct vk_ir_box_node);
      ref_count_hploc_leaves(nodes, nodes[idx].child[0], internal_base,
                             ir_stride, ir_type, leaf_count, leaf_seen);
      ref_count_hploc_leaves(nodes, nodes[idx].child[1], internal_base,
                             ir_stride, ir_type, leaf_count, leaf_seen);
   }
}

static void
verify_hploc_packed64_case(uint32_t leaf_count, uint32_t seed, bool force_dupes,
                           bool inject_inactive)
{
   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;
   const uint32_t cluster_threshold = 16u; /* SUBGROUP_SIZE / 2 on G17S */
   const uint32_t internal_base = leaf_count * ir_stride;

   uint64_t *keys = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint64_t *keys_copy = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint32_t *cluster_ids = leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t *expected_active = leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t active_count = 0;
   uint32_t rng = seed;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      cluster_ids[i] = 0xDEADBEEFu; /* poison to catch any uninitialized read */
      rng = rng * 1664525u + 1013904223u;
      bool inactive = inject_inactive && ((rng & 3u) == 0u);
      if (inactive) {
         keys[i] = ref_pack_key64(0.25f, 0.25f, 0.25f, VK_BVH_INVALID_NODE, i);
      } else {
         float x = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float y = force_dupes ? ((i & 3u) ? 0.5f : 0.25f)
                               : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float z = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         uint32_t ir_id = (i * ir_stride) | ir_type;
         keys[i] = ref_pack_key64(x, y, z, ir_id, i);
         expected_active[i] = 1;
         active_count++;
      }
   }

   if (leaf_count > 1)
      qsort(keys, leaf_count, sizeof(uint64_t), cmp_u64);
   if (leaf_count)
      memcpy(keys_copy, keys, leaf_count * sizeof(uint64_t));

   if (active_count >= 2) {
      struct ref_hploc_node *nodes =
         calloc(active_count - 1, sizeof(struct ref_hploc_node));
      uint32_t internal_alloc = 0;
      uint32_t read_ids_hits = 0, read_cluster_hits = 0;
      uint32_t root = ref_hploc_build_rec(
         keys, cluster_ids, 0, active_count - 1, active_count,
         cluster_threshold, ir_stride, ir_type, internal_base,
         nodes, &internal_alloc, &read_ids_hits, &read_cluster_hits);

      assert(internal_alloc == active_count - 1);
      assert(read_ids_hits == active_count);
      if (active_count > cluster_threshold)
         assert(read_cluster_hits > 0 || active_count <= 2 * cluster_threshold);
      /* args.ids must remain completely immutable. */
      assert(memcmp(keys, keys_copy, leaf_count * sizeof(uint64_t)) == 0);

      uint32_t *leaf_seen = calloc(leaf_count, sizeof(uint32_t));
      ref_count_hploc_leaves(nodes, root, internal_base, ir_stride, ir_type,
                             leaf_count, leaf_seen);
      for (uint32_t i = 0; i < leaf_count; ++i)
         assert(leaf_seen[i] == expected_active[i]);
      free(leaf_seen);
      free(nodes);
   }

   free(keys);
   free(keys_copy);
   free(cluster_ids);
   free(expected_active);
}

static uint32_t
ref_morton_component8(uint32_t x)
{
   x = (x * 0x00000101u) & 0x0F00F00Fu;
   x = (x * 0x00000011u) & 0xC30C30C3u;
   x = (x * 0x00000005u) & 0x49249249u;
   return x;
}

static uint64_t
ref_pack_key64_u32(uint32_t qx, uint32_t qy, uint32_t qz, uint32_t leaf_index,
                   bool morton17)
{
   uint32_t extra = 0;
   if (morton17) {
      extra = ((qx & 1u) << 15) | ((qy & 1u) << 14) | ((qz & 1u) << 13);
      qx >>= 1;
      qy >>= 1;
      qz >>= 1;
   }
   uint32_t m_hi = (ref_morton_component8(qx >> 8) << 2) |
                   (ref_morton_component8(qy >> 8) << 1) |
                   ref_morton_component8(qz >> 8);
   uint32_t m_lo = (ref_morton_component8(qx & 0xFFu) << 2) |
                   (ref_morton_component8(qy & 0xFFu) << 1) |
                   ref_morton_component8(qz & 0xFFu);
   uint32_t lo = (m_lo << 16) | extra | leaf_index;
   uint32_t hi = (m_hi << 8) | (m_lo >> 16);
   return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static uint32_t
ref_hploc_delta_packed64_u32(const uint64_t *keys, uint32_t index)
{
   uint32_t l_lo = (uint32_t)keys[index];
   uint32_t l_hi = (uint32_t)(keys[index] >> 32);
   uint32_t r_lo = (uint32_t)keys[index + 1];
   uint32_t r_hi = (uint32_t)(keys[index + 1] >> 32);
   uint32_t diff_hi = l_hi ^ r_hi;
   uint32_t diff_lo = l_lo ^ r_lo;
   return diff_hi != 0u ? (64u + (uint32_t)(31 - __builtin_clz(diff_hi)))
                        : (32u + (uint32_t)(31 - __builtin_clz(diff_lo)));
}

static int32_t
ref_lbvh_lcp_packed64_u32(const uint64_t *keys, int32_t i, int32_t j, uint32_t n)
{
   if (j < 0 || (uint32_t)j >= n)
      return -1;
   uint32_t diff_hi = (uint32_t)(keys[i] >> 32) ^ (uint32_t)(keys[j] >> 32);
   uint32_t diff_lo = (uint32_t)keys[i] ^ (uint32_t)keys[j];
   return diff_hi != 0u ? (31 - (31 - __builtin_clz(diff_hi)))
                        : (63 - (31 - __builtin_clz(diff_lo)));
}

/* Exact CPU simulation of morton_sort.comp (WG=512, KVS_PER_THREAD=2,
 * subgroup=32) for packed64 keys and multi-pass per_wg_merge. */
enum {
   SIM_WG_SIZE = 512,
   SIM_KVS_PER_THREAD = 2,
   SIM_SUBGROUP_SIZE = 32,
   SIM_KEYVALS_PER_WG = SIM_WG_SIZE * SIM_KVS_PER_THREAD,
};

static inline bool
sim_compare_packed64(uint64_t a, uint64_t b)
{
   uint32_t a_hi = (uint32_t)(a >> 32), a_lo = (uint32_t)a;
   uint32_t b_hi = (uint32_t)(b >> 32), b_lo = (uint32_t)b;
   return a_hi != b_hi ? a_hi < b_hi : a_lo < b_lo;
}

static uint32_t
sim_find_first_src_elem(const uint64_t *buf, uint32_t buf_len,
                        uint32_t src_a_start, uint32_t src_a_len,
                        uint32_t src_b_start, uint32_t src_b_len,
                        uint32_t first_dst_elem)
{
   uint32_t first_a_max = src_a_len < first_dst_elem ? src_a_len : first_dst_elem;
   uint32_t first_a_min = first_dst_elem > src_b_len ? (first_dst_elem - src_b_len) : 0u;
   while (first_a_min < first_a_max) {
      uint32_t mid = (first_a_min + first_a_max) / 2u;
      uint32_t a_idx = src_a_start + mid;
      uint32_t b_idx = src_b_start + first_dst_elem - 1u - mid;
      assert(a_idx < buf_len && b_idx < buf_len);
      if (sim_compare_packed64(buf[a_idx], buf[b_idx]))
         first_a_min = mid + 1u;
      else
         first_a_max = mid;
   }
   return first_a_min;
}

static void
sim_merge_shared_kv_list(uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD],
                         const uint64_t shared_kvs[SIM_KEYVALS_PER_WG],
                         uint32_t lid, uint32_t dst_threads_per_list,
                         uint32_t src_a_start, uint32_t src_a_len,
                         uint32_t src_b_start, uint32_t src_b_len)
{
   uint32_t dst_thread_index = lid & (dst_threads_per_list - 1u);
   uint32_t first_dst_elem = dst_thread_index * SIM_KVS_PER_THREAD;
   uint32_t total_len = src_a_len + src_b_len;
   if (first_dst_elem >= total_len)
      return;

   uint32_t first_a = sim_find_first_src_elem(
      shared_kvs, SIM_KEYVALS_PER_WG, src_a_start, src_a_len,
      src_b_start, src_b_len, first_dst_elem);
   uint32_t first_b = first_dst_elem - first_a;

   uint32_t a_clamped = src_a_start + first_a;
   if (a_clamped >= SIM_KEYVALS_PER_WG)
      a_clamped = SIM_KEYVALS_PER_WG - 1u;
   uint32_t b_clamped = src_b_start + first_b;
   if (b_clamped >= SIM_KEYVALS_PER_WG)
      b_clamped = SIM_KEYVALS_PER_WG - 1u;
   uint64_t a_key = shared_kvs[a_clamped];
   uint64_t b_key = shared_kvs[b_clamped];

   for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
      if (first_dst_elem + i >= total_len)
         break;

      bool pick_a;
      if (first_b >= src_b_len)
         pick_a = true;
      else if (first_a >= src_a_len)
         pick_a = false;
      else
         pick_a = sim_compare_packed64(a_key, b_key);

      local_kvs[lid][i] = pick_a ? a_key : b_key;

      if (i + 1u < SIM_KVS_PER_THREAD) {
         if (pick_a)
            ++first_a;
         else
            ++first_b;
         uint32_t next_idx = pick_a ? (src_a_start + first_a) : (src_b_start + first_b);
         if (next_idx >= SIM_KEYVALS_PER_WG)
            next_idx = SIM_KEYVALS_PER_WG - 1u;
         uint64_t next_key = shared_kvs[next_idx];
         a_key = pick_a ? next_key : a_key;
         b_key = pick_a ? b_key : next_key;
      }
   }
}

static void
sim_morton_sort_packed64(const uint64_t *in_keys, uint64_t *out_keys, uint32_t kv_count)
{
   if (kv_count == 0u)
      return;

   uint32_t num_wgs = (kv_count + SIM_KEYVALS_PER_WG - 1u) / SIM_KEYVALS_PER_WG;
   uint64_t *buf_odd = calloc(kv_count, sizeof(uint64_t));
   uint64_t *buf_even = calloc(kv_count, sizeof(uint64_t));

   /* Pass 0: per-workgroup bitonic + intra_wg_merge. */
   for (uint32_t wg = 0; wg < num_wgs; ++wg) {
      uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD];
      uint64_t shared_kvs[SIM_KEYVALS_PER_WG];
      memset(shared_kvs, 0xCC, sizeof(shared_kvs));

      uint32_t wg_base = wg * SIM_KEYVALS_PER_WG;
      uint32_t wg_kv_count = kv_count > wg_base ? (kv_count - wg_base) : 0u;
      if (wg_kv_count > SIM_KEYVALS_PER_WG)
         wg_kv_count = SIM_KEYVALS_PER_WG;

      for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
         uint32_t base = wg_base + lid * SIM_KVS_PER_THREAD;
         for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
            uint32_t idx = base + i;
            local_kvs[lid][i] = idx < kv_count ? in_keys[idx] : UINT64_MAX;
         }
      }

      /* Subgroup bitonic merge with sentinel-subgroup skip. */
      for (uint32_t sg = 0; sg < SIM_WG_SIZE / SIM_SUBGROUP_SIZE; ++sg) {
         uint32_t sg_base_lid = sg * SIM_SUBGROUP_SIZE;
         if (sg_base_lid * SIM_KVS_PER_THREAD >= wg_kv_count)
            continue;
         for (uint32_t dst_w = 2u; dst_w <= SIM_SUBGROUP_SIZE * SIM_KVS_PER_THREAD; dst_w *= 2u) {
            for (uint32_t delta_div = 2u; delta_div <= dst_w; delta_div *= 2u) {
               uint32_t delta = dst_w / delta_div;
               uint64_t next_sg[SIM_SUBGROUP_SIZE][SIM_KVS_PER_THREAD];
               for (uint32_t lane = 0; lane < SIM_SUBGROUP_SIZE; ++lane) {
                  uint32_t lid = sg_base_lid + lane;
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
                     uint64_t test_kv;
                     uint32_t input_idx = lane * SIM_KVS_PER_THREAD + i;
                     if (delta >= SIM_KVS_PER_THREAD)
                        test_kv = local_kvs[sg_base_lid + (lane ^ (delta / SIM_KVS_PER_THREAD))][i];
                     else
                        test_kv = local_kvs[lid][i ^ delta];
                     bool flip = (input_idx & dst_w) != 0u;
                     if ((input_idx & delta) != 0u)
                        flip = !flip;
                     bool cmp = sim_compare_packed64(test_kv, local_kvs[lid][i]) != flip;
                     next_sg[lane][i] = cmp ? test_kv : local_kvs[lid][i];
                  }
               }
               for (uint32_t lane = 0; lane < SIM_SUBGROUP_SIZE; ++lane)
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     local_kvs[sg_base_lid + lane][i] = next_sg[lane][i];
            }
         }
      }

      /* Clamped intra_wg_merge. */
      for (uint32_t mult = SIM_SUBGROUP_SIZE * 2u; mult <= SIM_WG_SIZE; mult *= 2u) {
         if ((mult >> 1) * SIM_KVS_PER_THREAD >= wg_kv_count)
            break;
         uint32_t src_list_len = (mult >> 1) * SIM_KVS_PER_THREAD;
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t src_a_start = (lid & ~(mult - 1u)) * SIM_KVS_PER_THREAD;
            uint32_t src_b_start = src_a_start + src_list_len;
            uint32_t real_b_len = wg_kv_count > src_b_start ? (wg_kv_count - src_b_start) : 0u;
            if (real_b_len > src_list_len)
               real_b_len = src_list_len;
            if (real_b_len > 0u) {
               uint32_t base = lid * SIM_KVS_PER_THREAD;
               if (base < wg_kv_count) {
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     shared_kvs[base + i] = local_kvs[lid][i];
               }
            }
         }
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t src_a_start = (lid & ~(mult - 1u)) * SIM_KVS_PER_THREAD;
            uint32_t src_b_start = src_a_start + src_list_len;
            uint32_t real_a_len = wg_kv_count > src_a_start ? (wg_kv_count - src_a_start) : 0u;
            if (real_a_len > src_list_len)
               real_a_len = src_list_len;
            uint32_t real_b_len = wg_kv_count > src_b_start ? (wg_kv_count - src_b_start) : 0u;
            if (real_b_len > src_list_len)
               real_b_len = src_list_len;
            if (real_b_len > 0u) {
               sim_merge_shared_kv_list(local_kvs, shared_kvs, lid, mult,
                                        src_a_start, real_a_len,
                                        src_b_start, real_b_len);
            }
         }
      }

      for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
         for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
            uint32_t iter_idx = lid * SIM_KVS_PER_THREAD + i;
            if (iter_idx < kv_count - wg_base)
               buf_odd[wg_base + iter_idx] = local_kvs[lid][i];
         }
      }
   }

   /* Passes 1..: per_wg_merge. */
   uint32_t pass = 0;
   while ((1u << pass) < num_wgs) {
      ++pass;
      bool pass_even = (pass & 1u) == 0u;
      const uint64_t *cur_in = pass_even ? buf_even : buf_odd;
      uint64_t *cur_out = pass_even ? buf_odd : buf_even;
      uint32_t dst_wgs_per_list = 1u << pass;
      uint32_t src_list_len = (dst_wgs_per_list >> 1) * SIM_KEYVALS_PER_WG;

      for (uint32_t wg = 0; wg < num_wgs; ++wg) {
         uint32_t dst_list_start = (wg & ~(dst_wgs_per_list - 1u)) * SIM_KEYVALS_PER_WG;
         uint32_t dst_wg_in_list = wg & (dst_wgs_per_list - 1u);
         uint32_t first_dst_elem = dst_wg_in_list * SIM_KEYVALS_PER_WG;
         uint32_t elem_start = dst_list_start + first_dst_elem;
         if (elem_start > kv_count)
            elem_start = kv_count;
         uint32_t items_to_write = kv_count - elem_start;
         if (items_to_write > SIM_KEYVALS_PER_WG)
            items_to_write = SIM_KEYVALS_PER_WG;

         uint32_t src_a_start = dst_list_start;
         uint32_t src_a_len = kv_count - src_a_start;
         if (src_a_len > src_list_len)
            src_a_len = src_list_len;
         uint32_t src_b_start = src_a_start + src_a_len;
         uint32_t src_b_len = kv_count - src_b_start;
         if (src_b_len > src_list_len)
            src_b_len = src_list_len;

         uint32_t first_a = sim_find_first_src_elem(
            cur_in, kv_count, src_a_start, src_a_len, src_b_start, src_b_len,
            first_dst_elem);
         uint32_t first_b = first_dst_elem - first_a;
         uint32_t next_a = sim_find_first_src_elem(
            cur_in, kv_count, src_a_start, src_a_len, src_b_start, src_b_len,
            first_dst_elem + items_to_write);
         uint32_t next_b = (first_dst_elem + items_to_write) - next_a;

         uint32_t merge_a_len = next_a - first_a;
         uint32_t merge_b_len = next_b - first_b;
         assert(merge_a_len + merge_b_len == items_to_write);

         uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD];
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t first_idx = lid * SIM_KVS_PER_THREAD;
            for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
               uint32_t iter_idx = first_idx + i;
               if (iter_idx < merge_a_len)
                  local_kvs[lid][i] = cur_in[src_a_start + first_a + iter_idx];
               else if (iter_idx < merge_a_len + merge_b_len)
                  local_kvs[lid][i] = cur_in[src_b_start + first_b + (iter_idx - merge_a_len)];
               else
                  local_kvs[lid][i] = UINT64_MAX;
            }
         }

         if (merge_a_len > 0u && merge_b_len > 0u) {
            uint64_t shared_kvs[SIM_KEYVALS_PER_WG];
            memset(shared_kvs, 0xCC, sizeof(shared_kvs));
            for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
               uint32_t base = lid * SIM_KVS_PER_THREAD;
               if (base < merge_a_len + merge_b_len) {
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     shared_kvs[base + i] = local_kvs[lid][i];
               }
            }
            for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
               sim_merge_shared_kv_list(local_kvs, shared_kvs, lid, SIM_WG_SIZE,
                                        0u, merge_a_len, merge_a_len, merge_b_len);
            }
         }

         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
               uint32_t iter_idx = lid * SIM_KVS_PER_THREAD + i;
               if (iter_idx < items_to_write)
                  cur_out[dst_list_start + first_dst_elem + iter_idx] = local_kvs[lid][i];
            }
         }
      }
   }

   const uint64_t *final_buf = ((pass & 1u) == 0u) ? buf_odd : buf_even;
   memcpy(out_keys, final_buf, kv_count * sizeof(uint64_t));
   free(buf_odd);
   free(buf_even);
}

static void
verify_morton_sort_packed64_sim(uint32_t n, uint32_t mode, bool morton17)
{
   uint64_t *in_keys = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint64_t *got = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint64_t *expect = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint32_t rng = 0x9e3779b9u ^ (n * 2654435761u) ^ (mode * 1664525u);

   for (uint32_t i = 0; i < n; ++i) {
      if (mode == 0u) {
         /* Random active keys. */
         rng = rng * 1664525u + 1013904223u;
         uint32_t qx = rng >> (morton17 ? 15 : 16);
         rng = rng * 1664525u + 1013904223u;
         uint32_t qy = rng >> (morton17 ? 15 : 16);
         rng = rng * 1664525u + 1013904223u;
         uint32_t qz = rng >> (morton17 ? 15 : 16);
         in_keys[i] = ref_pack_key64_u32(qx, qy, qz, i, morton17);
      } else if (mode == 1u) {
         /* All-identical Morton codes + mixed inactive leaves. */
         rng = rng * 1664525u + 1013904223u;
         in_keys[i] = ((rng & 3u) == 0u) ? UINT64_MAX
                                         : ref_pack_key64_u32(0x8000u, 0x8000u, 0x8000u, i, morton17);
      } else {
         /* c1601_probe geometry: half tight cluster (spacing 3), half spread (spacing 2e4). */
         uint32_t half = n / 2u;
         float cx, cy, cz;
         if (i < half) {
            cx = (float)i * 3.0f;
            cy = (float)(i & 7u) * 3.0f;
            cz = (float)((i >> 3) & 7u) * 3.0f;
         } else {
            uint32_t k = i - half;
            cx = (float)k * 20000.0f;
            cy = (float)((k * 13u) & 31u) * 20000.0f;
            cz = (float)((k * 7u) & 31u) * 20000.0f;
         }
         float max_x = (n - half > 1u) ? (float)(n - half - 1u) * 20000.0f + 50.0f : 100.0f;
         float max_y = 31.0f * 20000.0f + 50.0f;
         float max_z = 31.0f * 20000.0f + 50.0f;
         float scale = morton17 ? 131071.0f : 65535.0f;
         uint32_t qx = (uint32_t)(ref_clamp_norm(cx / max_x) * scale);
         uint32_t qy = (uint32_t)(ref_clamp_norm(cy / max_y) * scale);
         uint32_t qz = (uint32_t)(ref_clamp_norm(cz / max_z) * scale);
         in_keys[i] = ref_pack_key64_u32(qx, qy, qz, i, morton17);
      }
   }

   if (n) {
      memcpy(expect, in_keys, n * sizeof(uint64_t));
      qsort(expect, n, sizeof(uint64_t), cmp_u64);
   }
   sim_morton_sort_packed64(in_keys, got, n);

   for (uint32_t i = 0; i < n; ++i)
      assert(got[i] == expect[i]);

   /* Verify pure 32-bit delta() and longest_common_prefix() match 64-bit refs
    * on all adjacent active pairs. */
   uint32_t active = 0;
   while (active < n && got[active] != UINT64_MAX)
      ++active;
   for (uint32_t i = 0; i + 1u < active; ++i) {
      assert(ref_hploc_delta_packed64_u32(got, i) ==
             ref_hploc_delta_packed64(got, i));
      assert(ref_lbvh_lcp_packed64_u32(got, (int32_t)i, (int32_t)(i + 1u), active) ==
             ref_lbvh_lcp_packed64(got, (int32_t)i, (int32_t)(i + 1u), active));
   }

   free(in_keys);
   free(got);
   free(expect);
}

static void
check_m5_packed64_tlas(void)
{
   /* Structure size & workgroup shared-memory budget:
    * 1024 elements * 8 bytes = 8192 bytes (8 KiB), vs 12288 bytes (12 KiB) for key64_id_pair. */
   static_assert(sizeof(struct key_packed64_pair) == 8, "packed64 key must be 8 bytes");
   static_assert(sizeof(struct key64_id_pair) == 12, "key64_id_pair must be 12 bytes");
   assert(1024u * sizeof(struct key_packed64_pair) == 8192u);

   /* 1. Exhaustive expand_bits16 verification across all 65536 16-bit inputs. */
   for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
      uint64_t got = ref_expand_bits16(v);
      uint64_t expect = 0;
      for (unsigned b = 0; b < 16; ++b) {
         if (v & (1u << b))
            expect |= 1ull << (3u * b);
      }
      assert(got == expect);
   }

   /* 2. Boundary coordinates, NaN, Inf, degenerate bounds, and max active leaf. */
   assert(ref_morton_code48(0, 0, 0) == 0ull);
   assert(ref_morton_code48(0xFFFFu, 0xFFFFu, 0xFFFFu) == 0xFFFFFFFFFFFFull);
   assert(ref_morton_code48(0xFFFFu, 0, 0) == (ref_expand_bits16(0xFFFFu) << 2));
   assert(ref_morton_code48(0, 0xFFFFu, 0) == (ref_expand_bits16(0xFFFFu) << 1));
   assert(ref_morton_code48(0, 0, 0xFFFFu) == ref_expand_bits16(0xFFFFu));

   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;

   /* Max active leaf index (65533 = VK_PACKED64_MAX_LEAVES - 1) at (1, 1, 1)
    * stays strictly below UINT64_MAX (the inactive/padding sentinel). */
   uint64_t max_active = ref_pack_key64(1.0f, 1.0f, 1.0f, 0u | ir_type, 65533u);
   assert(max_active == 0xFFFFFFFFFFFFFFFDull);
   assert(max_active < UINT64_MAX);
   assert(ref_unpack_packed64_id(max_active, ir_stride, ir_type) ==
          ((65533u * ir_stride) | ir_type));

   /* Boundary index 65534 (0xFFFE) also stays strictly below UINT64_MAX. */
   uint64_t bound_active = ref_pack_key64(1.0f, 1.0f, 1.0f, 0u | ir_type, 65534u);
   assert(bound_active == 0xFFFFFFFFFFFFFFFEull);
   assert(bound_active < UINT64_MAX);

   /* Degenerate (0/0 -> NaN), negative, >1, +/-Inf coordinates clamp cleanly. */
   float zero = 0.0f;
   float deg_nan = zero / zero;
   assert(ref_pack_key64(deg_nan, deg_nan, deg_nan, ir_type, 7u) == 7ull);
   assert(ref_pack_key64(-1.0f, -INFINITY, NAN, ir_type, 9u) == 9ull);
   assert(ref_pack_key64(2.0f, INFINITY, 1.0001f, ir_type, 11u) ==
          (0xFFFFFFFFFFFF0000ull | 11ull));

   /* Inactive leaf encodes as UINT64_MAX and unpacks to VK_BVH_INVALID_NODE. */
   uint64_t inactive_key = ref_pack_key64(0.5f, 0.5f, 0.5f, VK_BVH_INVALID_NODE, 42u);
   assert(inactive_key == UINT64_MAX);
   assert(ref_unpack_packed64_id(inactive_key, ir_stride, ir_type) ==
          VK_BVH_INVALID_NODE);

   /* 3. LBVH & H-PLOC end-to-end CPU verification across TLAS sizes,
    *    duplicate Morton keys, and mixed active/inactive leaves. */
   static const uint32_t sizes[] = {
      0, 1, 2, 4, 16, 17, 18, 32, 33, 300, 513, 1024, 1600, 6000
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      verify_lbvh_packed64_case(sizes[i], 0x12345678u + i, false, false);
      verify_lbvh_packed64_case(sizes[i], 0x23456789u + i, true, false);
      verify_lbvh_packed64_case(sizes[i], 0x3456789au + i, false, true);
      verify_lbvh_packed64_case(sizes[i], 0x456789abu + i, true, true);

      verify_hploc_packed64_case(sizes[i], 0x56789abcu + i, false, false);
      verify_hploc_packed64_case(sizes[i], 0x6789abcdu + i, true, false);
      verify_hploc_packed64_case(sizes[i], 0x789abcdeu + i, false, true);
      verify_hploc_packed64_case(sizes[i], 0x89abcdefu + i, true, true);
   }

   /* 4. Exhaustive pure-32-bit morton_component8 packing equivalence against
    *    64-bit expand_bits16 across all 65536 values on each axis. */
   for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
      uint32_t leaf = v == 0xFFFFu ? 0xFFFDu : v;
      assert(ref_pack_key64_u32(v, 0u, 0u, leaf, false) ==
             ((ref_morton_code48(v, 0u, 0u) << 16) | leaf));
      assert(ref_pack_key64_u32(0u, v, 0u, leaf, false) ==
             ((ref_morton_code48(0u, v, 0u) << 16) | leaf));
      assert(ref_pack_key64_u32(0u, 0u, v, leaf, false) ==
             ((ref_morton_code48(0u, 0u, v) << 16) | leaf));
      assert(ref_pack_key64_u32(v, v ^ 0x5A5Au, 0xFFFFu - v, leaf, false) ==
             ((ref_morton_code48(v, v ^ 0x5A5Au, 0xFFFFu - v) << 16) | leaf));
   }

   /* 5. Exact CPU simulation of morton_sort.comp (subgroup bitonic merge,
    *    sentinel-subgroup skip, clamped intra_wg_merge, branchless
    *    merge_shared_kv_list, and per_wg_merge) across boundary counts and
    *    c1601_probe geometry. */
   static const uint32_t sort_sizes[] = {
      0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 193, 255, 256, 257,
      300, 301, 511, 512, 513, 514, 1023, 1024, 1025, 1600, 2047, 2048, 2049,
      6000
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sort_sizes); ++i) {
      for (uint32_t mode = 0; mode < 3u; ++mode)
         verify_morton_sort_packed64_sim(sort_sizes[i], mode, false);
   }

   /* A 17-bit coordinate uses one more bit on each axis while the highest
    * legal 13-bit leaf index stays below the all-ones sentinel. */
   uint32_t max_leaf17 = VK_PACKED64_MORTON17_LEAF_MASK - 1u;
   assert(ref_pack_key64_u32(0x1FFFFu, 0x1FFFFu, 0x1FFFFu, max_leaf17, true) ==
          UINT64_MAX - 1u);
   for (uint32_t v = 0; v <= 0x1FFFFu; ++v) {
      uint64_t spread = (ref_expand_bits16(v >> 1) << 3) | (v & 1u);
      assert(ref_pack_key64_u32(v, 0, 0, max_leaf17, true) ==
             ((spread << 15) | max_leaf17));
      assert(ref_pack_key64_u32(0, v, 0, max_leaf17, true) ==
             ((spread << 14) | max_leaf17));
      assert(ref_pack_key64_u32(0, 0, v, max_leaf17, true) ==
             ((spread << 13) | max_leaf17));
   }
   for (uint32_t mode = 0; mode < 3u; ++mode) {
      verify_morton_sort_packed64_sim(513, mode, true);
      verify_morton_sort_packed64_sim(VK_PACKED64_MORTON17_LEAF_MASK, mode, true);
   }
}

int
main(void)
{
   unsigned m5 = 0, gen1 = 0;
   for (enum agx_chip chip = 0; chip < AGX_CHIP_UNKNOWN; ++chip) {
      const enum hk_agx3_as_format format = hk_agx3_as_format_for_chip(chip);
      const bool is_m5 = chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S ||
                         chip == AGX_CHIP_G17C || chip == AGX_CHIP_G17D;
      assert(format == (is_m5 ? HK_AGX3_AS_FORMAT_M5 : HK_AGX3_AS_FORMAT_GEN1));
      m5 += is_m5;
      gen1 += !is_m5;

      /* The scratch and image layout the chip's builds use. */
      static const uint32_t leaves[] = {0, 1, 2, 3, 7, 64, 1000, 1u << 20};
      for (unsigned i = 0; i < sizeof(leaves) / sizeof(leaves[0]); ++i) {
         struct hk_agx3_as_layout l, other;
         assert(hk_agx3_as_layout_init_format(format, leaves[i], &l));
         assert(is_m5 ? hk_agx3_as_layout_init(leaves[i], &other)
                      : hk_gen1_as_layout_init(leaves[i], &other));
         assert(!memcmp(&l, &other, sizeof(l)));
         check_layout(format, leaves[i], &l);
      }

      /* The node encoder: four 8-lane jobs per workgroup. */
      size_t size_B;
      const uint32_t *encoder = hk_agx3_node_encoder_spirv(chip, &size_B);
      assert(encoder && spirv_local_size_x(encoder, size_B) ==
                           (is_m5 ? HK_AGX3_M5_NODE_GROUP_LANES
                                  : HK_AGX3_GEN1_NODE_GROUP_LANES));
      size_t own_B;
      const uint32_t *own = is_m5 ? hk_m5_agx3_node_encoder_spirv(&own_B)
                                  : hk_gen1_agx3_node_encoder_spirv(false, &own_B);
      assert(own == encoder && own_B == size_B);

      /* The refit of the same records. */
      const uint32_t *refit = hk_agx3_refit_spirv(chip, &size_B);
      own = is_m5 ? hk_m5_agx3_refit_spirv(&own_B) : hk_gen1_agx3_refit_spirv(&own_B);
      assert(refit && own == refit && own_B == size_B);
   }
   assert(m5 == 4 && gen1 == AGX_CHIP_UNKNOWN - 4);

   /* The two formats share no program, and the GEN1 triangle pair variant
    * keeps its workgroup shape. */
   size_t gen1_B, m5_B, pairs_B, gen1_refit_B, m5_refit_B;
   const uint32_t *gen1_enc = hk_gen1_agx3_node_encoder_spirv(false, &gen1_B);
   const uint32_t *m5_enc = hk_m5_agx3_node_encoder_spirv(&m5_B);
   const uint32_t *pairs = hk_gen1_agx3_node_encoder_spirv(true, &pairs_B);
   assert(gen1_enc != m5_enc && pairs != gen1_enc);
   assert(gen1_B != m5_B || memcmp(gen1_enc, m5_enc, gen1_B));
   assert(spirv_local_size_x(pairs, pairs_B) == HK_AGX3_GEN1_NODE_GROUP_LANES);
   const uint32_t *gen1_refit = hk_gen1_agx3_refit_spirv(&gen1_refit_B);
   const uint32_t *m5_refit = hk_m5_agx3_refit_spirv(&m5_refit_B);
   assert(gen1_refit != m5_refit &&
          (gen1_refit_B != m5_refit_B ||
           memcmp(gen1_refit, m5_refit, gen1_refit_B)));

   size_t refit_top_B;
   const uint32_t *refit_top = hk_gen1_agx3_refit_top_spirv(&refit_top_B);
   assert(refit_top && refit_top != gen1_refit && refit_top != m5_refit);
   assert(spirv_local_size_x(refit_top, refit_top_B) == HK_AGX3_REFIT_TOP_LANES);

   size_t refit_direct_B;
   const uint32_t *refit_direct =
      hk_gen1_agx3_refit_encode_direct_spirv(&refit_direct_B);
   assert(refit_direct && refit_direct != gen1_enc && refit_direct != m5_enc);
   assert(spirv_local_size_x(refit_direct, refit_direct_B) ==
          HK_AGX3_GEN1_NODE_GROUP_LANES);

   /* GEN1 refit scheduling policy: small/medium updates fuse every inner level
    * and envelope into one direct workgroup; larger updates fuse the top three
    * levels plus envelope and keep aligned prepare grids. */
   assert(hk_agx3_refit_fused_all(0));
   assert(hk_agx3_refit_fused_all(1));
   assert(hk_agx3_refit_fused_all(256));
   assert(hk_agx3_refit_fused_all(2048));
   assert(hk_agx3_refit_fused_all(HK_AGX3_REFIT_FUSED_MAX_LEAVES));
   assert(!hk_agx3_refit_fused_all(HK_AGX3_REFIT_FUSED_MAX_LEAVES + 1));
   assert(!hk_agx3_refit_fused_all(1u << 20));
   assert(hk_agx3_refit_top_levels(2048) == 16u);
   assert(hk_agx3_refit_top_levels(HK_AGX3_REFIT_FUSED_MAX_LEAVES) == 16u);
   assert(hk_agx3_refit_top_levels(HK_AGX3_REFIT_FUSED_MAX_LEAVES + 1) ==
          HK_AGX3_REFIT_TOP_LEVELS);
   assert(hk_agx3_refit_prepare_threads(2048, 4095, 0, false, false) ==
          HK_AGX3_REFIT_PREPARE_GROUP_SIZE);
   assert(hk_agx3_refit_prepare_threads(272, 543, 0, false, true) == 320u);
   assert(hk_agx3_refit_prepare_threads(65536, 131071, 0, false, false) ==
          HK_AGX3_REFIT_PREPARE_MAX_THREADS);
   assert(hk_agx3_refit_prepare_threads(1u << 20, (2u << 20) - 1, 1ull << 26,
                                        true, false) ==
          HK_AGX3_REFIT_COPY_MAX_THREADS);
   static const uint32_t sample_leaves[] = {0, 1, 17, 256, 2048, 8192, 65536};
   for (unsigned i = 0; i < sizeof(sample_leaves) / sizeof(sample_leaves[0]); ++i) {
      const uint32_t n = sample_leaves[i];
      for (unsigned copy = 0; copy < 2; ++copy) {
         for (unsigned inst = 0; inst < 2; ++inst) {
            const uint32_t t = hk_agx3_refit_prepare_threads(
               n, n ? 2 * n - 1 : 0, (uint64_t)n * 64, copy, inst);
            assert(t >= HK_AGX3_REFIT_PREPARE_GROUP_SIZE);
            assert(t % HK_AGX3_REFIT_PREPARE_GROUP_SIZE == 0);
         }
      }
   }

   /* Direct leaf-job refit dispatch sizing and single-geometry triangle fast
    * path predicates. */
   assert(hk_agx3_refit_direct_leaf_invocations(0) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(1) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(4) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(5) == 64u);
   assert(hk_agx3_refit_direct_leaf_invocations(256) == 2048u);
   assert(hk_agx3_refit_direct_leaf_invocations(272) == 2176u);
   assert(hk_agx3_refit_direct_leaf_invocations(2048) == 16384u);
   assert(hk_agx3_refit_direct_leaf_invocations(8192) == 65536u);
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 2048, 2048));
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 8192, 8192));
   assert(!hk_agx3_refit_uses_direct_triangles(false, true, 1, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, false, 1, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, 1024, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, 0, 0));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, 8193, 8193));

   /* The layouts differ exactly where the formats do. */
   struct hk_agx3_as_layout g, m;
   assert(hk_gen1_as_layout_init(64, &g) && hk_agx3_as_layout_init(64, &m));
   assert(g.state == m.state && g.node_status == m.node_status);
   assert(m.as_bytes == g.as_bytes + 16 + 1023);

   printf("hk_agx3_as_format: %u M5 and %u GEN1 chips, each with its own "
          "layout, encoder and refit\n", m5, gen1);
   /* G15 leaves: records at the child slot, chosen by the GPU generation;
    * every encoder that places leaf records has a records-first build. */
   check_leaf_slots(0);
   check_leaf_slots(1);
   for (uint32_t generation = 10; generation < 20; ++generation)
      assert(hk_agx3_gen1_records_first(generation) == (generation == 15));
   const struct hk_gen1_leaf_programs *blocks_first = hk_gen1_leaf_programs(false);
   const struct hk_gen1_leaf_programs *records_first = hk_gen1_leaf_programs(true);
   size_t own_B;
   assert(blocks_first->node.code == hk_gen1_agx3_node_encoder_spirv(false, &own_B) &&
          blocks_first->node.size_B == own_B);
   assert(blocks_first->node_pairs.code == hk_gen1_agx3_node_encoder_spirv(true, &own_B) &&
          blocks_first->node_pairs.size_B == own_B);
   assert(blocks_first->refit_encode_direct.code ==
             hk_gen1_agx3_refit_encode_direct_spirv(&own_B) &&
          blocks_first->refit_encode_direct.size_B == own_B);
   check_program(&blocks_first->node, &records_first->node);
   check_program(&blocks_first->node_pairs, &records_first->node_pairs);
   check_program(&blocks_first->refit_encode, &records_first->refit_encode);
   check_program(&blocks_first->refit_encode_triangles,
                 &records_first->refit_encode_triangles);
   check_program(&blocks_first->refit_encode_direct,
                 &records_first->refit_encode_direct);
   check_m5_updateable_hploc_config();
   check_m5_packed64_tlas();

   return 0;
}
