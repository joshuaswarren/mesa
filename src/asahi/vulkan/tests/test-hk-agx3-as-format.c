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
#include "hk_m5_acceleration_structure.h"
#include "hk_device.h"
#include "hk_m5_acceleration_structure.h"
#include "bvh/hk_build_interface.h"
#include "bvh/vk_bvh_defines.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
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
check_m5_qtb_layout(void)
{
   for (unsigned count = 1; count <= 8; ++count) {
      const unsigned capacity = MIN2(count, 4);
      const unsigned blocks = HK_AGX3_M5_QTB_BLOCK_COUNT(count);
      assert(blocks == DIV_ROUND_UP(count, capacity));
      for (unsigned lane = 0; lane < count; ++lane) {
         assert(HK_AGX3_M5_QTB_BLOCK(lane) == lane / capacity);
         assert(HK_AGX3_M5_QTB_LANE(lane) == lane % capacity);
      }
      for (unsigned block = 0; block < blocks; ++block) {
         unsigned present = MIN2(4, count - 4 * block);
         assert(present == MIN2(capacity, count - capacity * block));
         assert(16 + present * 12 <= 64);
      }
   }

   const uint32_t v[4][3] = {
      {0xff, 0x00, 0x97}, {0x05, 0x83, 0x49},
      {0x14, 0xff, 0x01}, {0x82, 0x00, 0x2b},
   };
   for (unsigned paired = 0; paired <= 1; ++paired) {
      const uint32_t *v3 = v[paired ? 3 : 2];
      const uint32_t words[] = {
         HK_AGX3_M5_QTB_WORD0(v3, v[2]),
         HK_AGX3_M5_QTB_WORD1(v[2], v[1]),
         HK_AGX3_M5_QTB_WORD2(v[1], v[0]),
      };
      for (unsigned i = 0; i < 12; ++i) {
         unsigned vertex = 3 - i / 3;
         unsigned axis = 2 - i % 3;
         const uint32_t *coords = vertex == 3 ? v3 : v[vertex];
         assert(((words[i / 4] >> (8 * (i % 4))) & 0xff) == coords[axis]);
      }
   }
}

static void
check_m5_root_bounds_words(void)
{
   /* Vary each coordinate through its full range, including the Y maximum
    * that crosses the word boundary. Dense values exercise overlapping bits. */
   for (unsigned axis = 0; axis < 6; ++axis) {
      for (unsigned value = 0; value < 128; ++value) {
         uint32_t lo[] = {0x7f, 0x11, 0x19}, hi[] = {0x6b, 0x7d, 0x4d};
         if (axis < 3)
            lo[axis] = value;
         else
            hi[axis - 3] = value;

         const uint64_t old = ((uint64_t)lo[0] << 57) |
                              ((uint64_t)lo[1] << 50) |
                              ((uint64_t)lo[2] << 43) |
                              ((uint64_t)hi[0] << 36) |
                              ((uint64_t)hi[1] << 29) |
                              ((uint64_t)hi[2] << 22);
         const uint64_t words =
            ((uint64_t)HK_AGX3_M5_ROOT_BOUNDS_HI(lo, hi) << 32) |
            HK_AGX3_M5_ROOT_BOUNDS_LO(hi);
         assert(words == old);
      }
   }
}

static void
check_m5_quantization_scale(void)
{
   for (unsigned e = 0; e <= 254; ++e) {
      const unsigned qtb_exp = HK_AGX3_M5_QTB_EXPONENT(e);
      const float inv_step = uif(HK_AGX3_M5_QTB_INV_STEP_BITS(qtb_exp));
      assert(isnormal(inv_step));

      /* Include subnormal deltas, exact grid lines and the adjacent
       * representable floats. Exercise underflow and overflow as well. */
      const float step = uif(qtb_exp << 23);
      const float deltas[] = {
         0.0f, FLT_TRUE_MIN, FLT_MIN, FLT_MAX,
         nextafterf(step, 0.0f), step, nextafterf(step, INFINITY),
         127.0f * step, 255.0f * step,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(deltas); ++i) {
         const float delta = deltas[i];
         assert(fui(delta * inv_step) == fui(ldexpf(delta, 127 - (int)qtb_exp)));
      }

      if (e == 0)
         continue;
      const float root_step = uif(e << 23);
      const float limit = 127.0f * root_step;
      const float extents[] = {
         0.0f, FLT_TRUE_MIN, nextafterf(limit, 0.0f), limit,
         nextafterf(limit, INFINITY), FLT_MAX,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(extents); ++i) {
         const float extent = extents[i];
         if (isfinite(extent))
            assert((extent > limit) == (ceilf(extent / root_step) > 127.0f));
      }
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
   if (state->leaf_node_count == 65536 &&
       state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE) {
      /* A legacy 64-workgroup sort writes its seventh pass to the odd
       * buffer. Neither key format may truncate the leaf count or shrink
       * either scratch buffer at the 16-bit boundary. */
      assert(!state->config.packed_u64_keys);
      assert(state->morton_sort_dispatch_size == 64);
      assert(state->morton_sort_passes == 7);
      const unsigned key_size = state->config.u64_keys
         ? sizeof(struct key64_id_pair) : sizeof(struct key32_id_pair);
      assert(state->scratch.sort_buffer_offset[1] -
             state->scratch.sort_buffer_offset[0] == 65536 * key_size);
      assert(state->scratch.sort_internal_offset -
             state->scratch.sort_buffer_offset[1] == 65536 * key_size);
   }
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
      0, 1, 2, 4, 5, 16, 64, 300, 512, 513, 1024, 1600, 6000, 8191, 8192, 8193,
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
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_PACKED_64BIT_MORTON17) != 0) ==
                (tlas_leaves[i] <= 8192));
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
         assert(!(m5_build_config_probe.build_flags &
                  (VK_BUILD_FLAG_64BIT_KEYS | VK_PACKED_64BIT_BUILD_FLAGS)));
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

static void
check_m5_retained_arrivals(void)
{
   const uint32_t leaves[] = {1, 2, 3, 1024, 1025, 65536};
   for (unsigned i = 0; i < ARRAY_SIZE(leaves); ++i) {
      struct hk_agx3_as_layout layout;
      assert(hk_agx3_as_layout_init(leaves[i], &layout));
      const uint32_t nodes = layout.node_bound;
      const uint32_t counters = nodes - leaves[i];
      const uint32_t arrivals = HK_M5_PLAN_ARRIVALS(nodes);
      const uint32_t bytes = HK_M5_PLAN_BYTES(nodes, leaves[i]);

      assert(arrivals == HK_M5_PLAN_JOBS(nodes) +
                         nodes * sizeof(struct hk_agx3_leaf_job));
      assert(bytes == ALIGN_POT(arrivals + counters * sizeof(uint32_t), 8));
      /* SAVE_PLAN uses one invocation per node, including the padding word. */
      assert((bytes - arrivals) / sizeof(uint32_t) <= nodes);
   }
}

static void
check_m5_direct_refit_batches(void)
{
   static const struct {
      VkFormat format;
      uint32_t stride;
      uint32_t vertex_offset;
      uint32_t primitive_offset;
      bool transform;
   } cases[] = {
      {VK_FORMAT_R32G32B32_SFLOAT,       12, 0, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    20, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,    10, 2, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    17, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,     9, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,     8, 0, 1, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    16, 0, 0, true},
      {VK_FORMAT_R16G16B16A16_SNORM,      8, 0, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    16, 0, 0, false},
      {VK_FORMAT_UNDEFINED,              0, 0, 0, false},
   };
   enum { N = ARRAY_SIZE(cases) };
   VkAccelerationStructureGeometryKHR geoms[N];
   VkAccelerationStructureBuildGeometryInfoKHR infos[N];
   VkAccelerationStructureBuildRangeInfoKHR ranges[N];
   struct vk_acceleration_structure_build_state states[N];
   uint32_t order[N];
   uint32_t grouped[HK_M5_DIRECT_REFIT_MODE_COUNT][N];
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   struct vk_acceleration_structure handles[N + 1] = {0};

   for (unsigned i = 0; i < N; ++i) {
      handles[i].base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
      VkAccelerationStructureKHR handle = vk_acceleration_structure_to_handle(&handles[i]);
      geoms[i] = (VkAccelerationStructureGeometryKHR){
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .vertexFormat = cases[i].format,
            .vertexStride = cases[i].stride,
            .vertexData.deviceAddress = 0x1000 + cases[i].vertex_offset,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
            .transformData.deviceAddress = cases[i].transform ? 0x2000 : 0,
         },
      };
      ranges[i] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = 1,
         .primitiveOffset = cases[i].primitive_offset,
         .firstVertex = 3,
      };
      infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
         .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
         .srcAccelerationStructure = handle,
         .dstAccelerationStructure = handle,
         .geometryCount = 1,
         .pGeometries = &geoms[i],
      };
      states[i] = (struct vk_acceleration_structure_build_state){
         .build_info = &infos[i],
         .build_range_infos = &ranges[i],
         .leaf_node_count = 1,
         .config.internal_type = VK_INTERNAL_BUILD_TYPE_UPDATE,
         .config.updateable = true,
      };
      order[i] = i;
   }
   handles[N].base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
   infos[8].dstAccelerationStructure = vk_acceleration_structure_to_handle(&handles[N]);
   infos[9].type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
   geoms[9].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;

   /* Empty geometries must not downgrade a pointer-array build. */
   const VkAccelerationStructureGeometryKHR *f16_geoms[] = {&geoms[7], &geoms[2]};
   const VkAccelerationStructureBuildRangeInfoKHR f16_ranges[] = {{0}, ranges[2]};
   infos[2].geometryCount = ARRAY_SIZE(f16_geoms);
   infos[2].pGeometries = NULL;
   infos[2].ppGeometries = f16_geoms;
   states[2].build_range_infos = f16_ranges;

   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode)
      direct[mode].order = grouped[mode];

   uint32_t bottom = N - 1;
   assert(hk_m5_partition_updates(states, order, N, &bottom, direct) == 2);
   assert(bottom == 1 && order[0] == 8 && order[1] == 9);
   assert(direct[HK_M5_DIRECT_REFIT_F32].count == 2);
   assert(grouped[HK_M5_DIRECT_REFIT_F32][0] == 0);
   assert(grouped[HK_M5_DIRECT_REFIT_F32][1] == 1);
   assert(direct[HK_M5_DIRECT_REFIT_F16].count == 1);
   assert(grouped[HK_M5_DIRECT_REFIT_F16][0] == 2);
   assert(direct[HK_M5_DIRECT_REFIT_GENERIC].count == 5);
   for (unsigned i = 0; i < 5; ++i)
      assert(grouped[HK_M5_DIRECT_REFIT_GENERIC][i] == i + 3);
}

int
main(void)
{
   check_m5_retained_arrivals();
   check_m5_direct_refit_batches();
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

   /* GEN1 planner variants: fused single-workgroup builds run 256-lane
    * workgroups and omit DRAW_INDIRECT barriers when no unfused build is
    * present in the batch. */
   size_t plan_B, plan_pairs_B, plan_fused_B, plan_fused_pairs_B;
   const uint32_t *plan = hk_gen1_agx3_plan_spirv(false, false, &plan_B);
   const uint32_t *plan_pairs =
      hk_gen1_agx3_plan_spirv(false, true, &plan_pairs_B);
   const uint32_t *plan_fused =
      hk_gen1_agx3_plan_spirv(true, false, &plan_fused_B);
   const uint32_t *plan_fused_pairs =
      hk_gen1_agx3_plan_spirv(true, true, &plan_fused_pairs_B);
   assert(plan && plan_pairs && plan_fused && plan_fused_pairs);
   assert(plan != plan_pairs && plan_fused != plan_fused_pairs &&
          plan != plan_fused);
   assert(spirv_local_size_x(plan, plan_B) == 64u);
   assert(spirv_local_size_x(plan_pairs, plan_pairs_B) == 64u);
   assert(spirv_local_size_x(plan_fused, plan_fused_B) ==
          HK_AGX3_PLAN_FUSED_GROUP_SIZE);
   assert(spirv_local_size_x(plan_fused_pairs, plan_fused_pairs_B) ==
          HK_AGX3_PLAN_FUSED_GROUP_SIZE);
   assert(!hk_agx3_plan_barrier_needs_indirect(false, false));
   assert(!hk_agx3_plan_barrier_needs_indirect(true, false));
   assert(!hk_agx3_plan_barrier_needs_indirect(false, true));
   assert(hk_agx3_plan_barrier_needs_indirect(true, true));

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
   static_assert(sizeof(struct hk_agx3_envelope_args) == 64,
                 "batched envelope task ABI");
   static_assert(sizeof(struct hk_agx3_envelope_batch_args) == 16,
                 "batched envelope push-constant ABI");
   static_assert(sizeof(struct hk_agx3_refit_args) == 152,
                 "batched refit-save task ABI");
   static_assert(sizeof(struct hk_agx3_refit_save_batch_args) == 24,
                 "batched refit-save push-constant ABI");
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 1, 2048, 2048));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 4, 6000, 6000));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 8, 8192, 8192));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 0, 0, 0));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(false, true, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, false, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 2, 1024, 2048));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 2, 8193, 8193));
   /* Single update with two raw geometries [0, 128] (one non-empty):
    * direct_single is false (raw geometryCount == 2) while direct_multi is
    * true, so batch_direct must run to avoid falling through to the ordinary
    * leaf encoder with skipped prepare/place scratch state. */
   {
      const bool single_0_128 =
         hk_agx3_refit_uses_direct_triangles(true, true, 2, 0, 128);
      const bool multi_0_128 =
         hk_agx3_refit_uses_direct_multi_triangles(true, true, 1, 128, 128);
      assert(!single_0_128 && multi_0_128);
      assert(hk_agx3_refit_uses_batch_direct(1, !single_0_128));
      const bool single_128 =
         hk_agx3_refit_uses_direct_triangles(true, true, 1, 128, 128);
      const bool multi_128 =
         hk_agx3_refit_uses_direct_multi_triangles(true, true, 1, 128, 128);
      assert(single_128 && multi_128);
      assert(!hk_agx3_refit_uses_batch_direct(1, !single_128));
      assert(hk_agx3_refit_uses_batch_direct(2, false));
      assert(!hk_agx3_refit_uses_batch_direct(0, false));
   }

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
   check_m5_qtb_layout();
   check_m5_root_bounds_words();
   check_m5_quantization_scale();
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
   check_program(&blocks_first->refit_encode_triangles_batched,
                 &records_first->refit_encode_triangles_batched);
   check_program(&blocks_first->refit_encode_direct,
                 &records_first->refit_encode_direct);
   check_program(&blocks_first->refit_encode_direct_batched,
                 &records_first->refit_encode_direct_batched);
   check_m5_updateable_hploc_config();

   return 0;
}
