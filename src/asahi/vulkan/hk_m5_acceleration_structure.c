/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_acceleration_structure for Honeykrisp.
 *
 * The heavy lifting -- Morton codes, the radix sort, PLOC/HPLOC or LBVH
 * construction -- is Mesa's common builder, which produces a driver-neutral
 * binary tree in scratch memory.  All this file adds is the conversion of
 * that tree into the node format the software traversal reads (hk_bvh.h),
 * which happens in one compute dispatch per structure, plus the entry points
 * and the handful of vk_device hooks the common builder calls back into.
 */

#include "hk_acceleration_structure.h"
#include "hk_m5_acceleration_structure.h"
#include "hk_agx3_as_layout.h"
#include "util/u_debug.h"
#include "compiler/nir/nir_builder.h"
#include "util/cache_ops.h"
#include "util/u_atomic.h"

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "libagx_shaders.h"

#include "vk_acceleration_structure.h"
#include "vk_common_entrypoints.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_format.h"

#include "util/u_math.h"

static const uint32_t agx3_batch_build_leaf_spv[] = {
#include "bvh/hk_agx3_batch_build_leaf.spv.h"
};

static const uint32_t encode_spv[] = {
#include "bvh/hk_encode.spv.h"
};

static const uint32_t write_spv[] = {
#include "bvh/hk_bvh_write.spv.h"
};

static const uint32_t agx3_node_spv[] = {
#include "bvh/hk_agx3_m5_legacy_leaf.spv.h"
};

static const uint32_t agx3_node_pairs_spv[] = {
#include "bvh/hk_agx3_m5_legacy_leaf_pairs.spv.h"
};

static const uint32_t agx3_envelope_spv[] = {
#include "bvh/hk_agx3_m5_legacy_envelope.spv.h"
};

static const uint32_t agx3_plan_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan.spv.h"
};

static const uint32_t agx3_plan_pairs_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_pairs.spv.h"
};

static const uint32_t agx3_plan_fused_spv[] = {
#include "bvh/hk_agx3_m5_legacy_plan_fused.spv.h"
};

static const uint32_t agx3_refit_spv[] = {
#include "bvh/hk_agx3_m5_legacy_refit.spv.h"
};

static const uint32_t agx3_refit_batched_spv[] = {
#include "bvh/hk_agx3_m5_legacy_refit_batched.spv.h"
};

static const uint32_t agx3_direct_refit_grid_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_grid.spv.h"
};

static const uint32_t agx3_direct_refit_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit.spv.h"
};

static const uint32_t agx3_direct_refit_f32_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_f32.spv.h"
};

static const uint32_t agx3_direct_refit_f16_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_f16.spv.h"
};

static const uint32_t agx3_node_batched_spv[] = {
#include "bvh/hk_agx3_m5_legacy_leaf_batched.spv.h"
};

const uint32_t *
hk_m5_agx3_node_encoder_spirv(size_t *size_B)
{
   *size_B = sizeof(agx3_node_spv);
   return agx3_node_spv;
}

const uint32_t *
hk_m5_agx3_refit_spirv(size_t *size_B)
{
   *size_B = sizeof(agx3_refit_spv);
   return agx3_refit_spv;
}

static void hk_flush_buffer_write_cp(VkCommandBuffer);
static void hk_m5_refit(VkCommandBuffer,
   const struct vk_acceleration_structure_build_state *, unsigned);
static VkResult hk_build_leaves_batched(VkCommandBuffer, struct vk_device *,
   struct vk_meta_device *, const struct vk_acceleration_structure_build_args *,
   struct vk_acceleration_structure_build_state *, uint32_t, uint32_t);


/* Native tables have 16-byte entries and reserve ID zero. Keep the same
 * representable ID range as the old command-pool snapshots, without allocating
 * four GiB of physical memory. Each page is independently mapped once and lives
 * until device destruction; neither command recording nor submission copies or
 * patches the table. Updates of unrelated IDs can proceed while work is pending.
 */
#define HK_M5_AS_TABLE_PAGE_SIZE 0x4000u
#define HK_M5_AS_TABLE_SIZE (UINT64_C(1) << 32)
#define HK_M5_AS_TABLE_MAX_ID (UINT32_MAX / 16u - 1u)

/* Called under m5_as_lock. BO mappings are uncached CPU mappings, like the
 * default descriptor-pool path. Fence the published address before returning
 * from creation, including updates to a descriptor in pending work.
 */
static uint64_t *
hk_m5_as_table_entry(struct hk_device *dev, unsigned id)
{
   unsigned page = id / (HK_M5_AS_TABLE_PAGE_SIZE / 16);
   while (util_dynarray_num_elements(&dev->m5_as_table_pages,
                                     struct agx_bo *) <= page) {
      unsigned next = util_dynarray_num_elements(&dev->m5_as_table_pages,
                                                 struct agx_bo *);
      struct agx_bo *bo = agx_bo_create(&dev->dev, HK_M5_AS_TABLE_PAGE_SIZE,
                                      HK_M5_AS_TABLE_PAGE_SIZE, 0,
                                      "Native AS address table");
      if (!bo)
         return NULL;
      void *map = agx_bo_map(bo);
      if (!map) {
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      memset(map, 0, HK_M5_AS_TABLE_PAGE_SIZE);
      struct agx_bo **slot = util_dynarray_grow(&dev->m5_as_table_pages,
                                               struct agx_bo *, 1);
      if (!slot) {
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      const uint64_t address = dev->m5_as_table_va->addr +
                               (uint64_t)next * HK_M5_AS_TABLE_PAGE_SIZE;
      if (agx_bo_bind(&dev->dev, bo, address, HK_M5_AS_TABLE_PAGE_SIZE, 0,
                      DRM_ASAHI_BIND_READ)) {
         /* The reserved slot is uninitialized; roll it back without reading it. */
         dev->m5_as_table_pages.size -= sizeof(*slot);
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      *slot = bo;
   }
   struct agx_bo *bo = util_dynarray_element(&dev->m5_as_table_pages,
                                             struct agx_bo *, page)[0];
   uint64_t *map = agx_bo_map(bo);
   return map ? map + 2 * (id % (HK_M5_AS_TABLE_PAGE_SIZE / 16)) : NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructureKHR(VkDevice device,
   const VkAccelerationStructureCreateInfoKHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out)
{
   VkResult result = vk_common_CreateAccelerationStructureKHR(device, info, alloc, out);
   if (result != VK_SUCCESS)
      return result;
   return hk_m5_backend_register_as(device, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CreateAccelerationStructure2KHR(
   VkDevice device, const VkAccelerationStructureCreateInfo2KHR *info,
   const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out)
{
   VkResult result =
      vk_common_CreateAccelerationStructure2KHR(device, info, alloc, out);
   if (result != VK_SUCCESS)
      return result;
   return hk_m5_backend_register_as(device, alloc, out);
}

/* Gives a new structure its ID in the native table; destroys it on failure. */
VkResult
hk_m5_backend_register_as(VkDevice device, const VkAllocationCallbacks *alloc,
                          VkAccelerationStructureKHR *out)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev->m5_native_as)
      return VK_SUCCESS;
   VK_FROM_HANDLE(vk_acceleration_structure, as, *out);
   bool inserted = false;
   simple_mtx_lock(&dev->m5_as_lock);
   unsigned index = 0;
   util_dynarray_foreach(&dev->m5_ases, struct vk_acceleration_structure *, p) {
      if (!*p)
         break;
      ++index;
   }
   if (index < HK_M5_AS_TABLE_MAX_ID) {
      uint64_t *entry = hk_m5_as_table_entry(dev, index + 1);
      if (entry) {
         /* Vulkan permits AS creation before the buffer's memory binding.
          * Ordinary Honeykrisp buffers acquire their address at that binding,
          * so publish it again then rather than freezing an offset-only VA. */
         /* A structure placed at an address (CreateAccelerationStructure2)
          * has it already. */
         const bool pending = as->buffer && as->buffer->device_address == 0;
         uint32_t *pending_id = pending
            ? util_dynarray_grow(&dev->m5_pending_as_ids, uint32_t, 1) : NULL;
         if (!pending || pending_id) {
            struct vk_acceleration_structure **slot;
            if (index == util_dynarray_num_elements(&dev->m5_ases,
                                                    struct vk_acceleration_structure *))
               slot = util_dynarray_grow(&dev->m5_ases,
                                         struct vk_acceleration_structure *, 1);
            else
               slot = util_dynarray_element(&dev->m5_ases,
                                             struct vk_acceleration_structure *, index);
            if (slot) {
               *slot = as;
               as->driver_resource_id = index + 1;
               if (pending) {
                  *pending_id = index + 1;
                  p_atomic_set(&dev->m5_pending_as_count,
                     util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
               }
               /* A pending structure has no address until its buffer is
                * bound; hk_m5_as_buffer_bound() publishes it then. */
               *entry = pending ? 0 : ALIGN_POT(vk_acceleration_structure_get_va(as),
                                                UINT64_C(1024));
               util_post_flush_fence();
               inserted = true;
            } else if (pending) {
               /* No ID was stored in the reserved slot. */
               dev->m5_pending_as_ids.size -= sizeof(*pending_id);
            }
         }
      }
   }
   simple_mtx_unlock(&dev->m5_as_lock);
   if (!inserted) {
      vk_common_DestroyAccelerationStructureKHR(device, *out, alloc);
      *out = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_DestroyAccelerationStructureKHR(VkDevice device, VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(vk_acceleration_structure, as, handle);
   if (as && dev->m5_native_as) {
      simple_mtx_lock(&dev->m5_as_lock);
      uint32_t id = as->driver_resource_id;
      if (id > 0 && id <= util_dynarray_num_elements(&dev->m5_ases,
                                                     struct vk_acceleration_structure *)) {
         struct vk_acceleration_structure **slot =
            util_dynarray_element(&dev->m5_ases,
                                  struct vk_acceleration_structure *, id - 1);
         assert(*slot == as);
         *slot = NULL;
         as->driver_resource_id = 0;
         util_dynarray_delete_unordered(&dev->m5_pending_as_ids, uint32_t, id);
         p_atomic_set(&dev->m5_pending_as_count,
            util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
      }
      simple_mtx_unlock(&dev->m5_as_lock);
   }
   vk_common_DestroyAccelerationStructureKHR(device, handle, alloc);
}

/* Called after a successful buffer binding. A normally pre-bound AS never
 * enters this list; its creation and every subsequent queue submission keep
 * the existing path. Only addresses which were unresolved at AS creation are
 * visited, with no shader or command-buffer mutation. */
void
hk_m5_as_buffer_bound(struct hk_device *dev, struct vk_buffer *buffer)
{
   if (!dev->m5_native_as || !p_atomic_read(&dev->m5_pending_as_count))
      return;

   bool published = false;
   simple_mtx_lock(&dev->m5_as_lock);
   for (unsigned i = 0;
        i < util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t);) {
      uint32_t *pending = util_dynarray_element(&dev->m5_pending_as_ids,
                                               uint32_t, i);
      const uint32_t id = *pending;
      struct vk_acceleration_structure *as =
         *util_dynarray_element(&dev->m5_ases,
                                 struct vk_acceleration_structure *, id - 1);
      assert(as);
      if (as->buffer != buffer) {
         ++i;
         continue;
      }
      uint64_t *entry = hk_m5_as_table_entry(dev, id);
      assert(entry); /* The AS was published only after its page was mapped. */
      *entry = ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024));
      *pending = util_dynarray_pop(&dev->m5_pending_as_ids, uint32_t);
      published = true;
   }
   if (published)
      util_post_flush_fence();
   p_atomic_set(&dev->m5_pending_as_count,
      util_dynarray_num_elements(&dev->m5_pending_as_ids, uint32_t));
   simple_mtx_unlock(&dev->m5_as_lock);
}

static uint64_t
hk_m5_upload_as_table_count(struct hk_cmd_buffer *cmd, unsigned *table_count)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   simple_mtx_lock(&dev->m5_as_lock);
   unsigned count = util_dynarray_num_elements(&dev->m5_ases,
                                              struct vk_acceleration_structure *);
   if (table_count)
      *table_count = count;
   struct agx_ptr table = hk_pool_alloc(cmd, (count + 1) * 16, 16);
   if (table.cpu) {
      memset(table.cpu, 0, (count + 1) * 16);
      uint64_t *words = table.cpu;
      unsigned i = 1;
      util_dynarray_foreach(&dev->m5_ases, struct vk_acceleration_structure *, p) {
         if (*p)
            words[2*i] = ALIGN_POT(vk_acceleration_structure_get_va(*p), UINT64_C(1024));
         ++i;
      }
   }
   simple_mtx_unlock(&dev->m5_as_lock);
   return table.cpu ? table.gpu : 0;
}

static_assert(sizeof(struct hk_bvh_triangle_node) == 48, "node format");
static_assert(sizeof(struct hk_bvh_aabb_node) == 32, "node format");
static_assert(sizeof(struct hk_bvh_instance_node) == 120, "node format");
static_assert(sizeof(struct hk_bvh_box_node) == 56, "node format");
static_assert(sizeof(struct hk_agx3_leaf_job) == 64, "native node job ABI");
/* The M5 node encoder uses counts to bound its last workgroup. */
static_assert(sizeof(struct hk_agx3_leaf_args) == 40, "native node push ABI");
static_assert(sizeof(struct hk_agx3_envelope_job) == 48, "native envelope job ABI");
static_assert(sizeof(struct hk_agx3_envelope_args) == 64, "native envelope push ABI");
static_assert(sizeof(struct hk_agx3_plan_node) == 16, "native planner node ABI");
static_assert(sizeof(struct hk_agx3_plan_state) == 32, "native planner state ABI");
static_assert(sizeof(struct hk_agx3_plan_args) == 120, "native planner push ABI");
/* The M5 layout: the plan state, then the node encoding dispatch arguments
 * the plan writes for the indirect encode (bvh/agx3_m5_legacy_plan.comp),
 * 48-byte bounding-box records within the 64-byte child slots, 1 KiB images,
 * and four 8-lane node jobs per encoding workgroup
 * (bvh/agx3_m5_legacy_leaf.comp). */
static_assert(HK_AGX3_PLAN_ENCODE_DISPATCH == sizeof(struct hk_agx3_plan_state) &&
              HK_AGX3_M5_PLAN_TAIL_B >= HK_AGX3_PLAN_ENCODE_DISPATCH +
                                           sizeof(VkDispatchIndirectCommand),
              "M5 scratch: plan state, then the encode dispatch arguments");
struct hk_agx3_m5_aabb_record {
   uint32_t marker; /* leaf type 24 */
   float min[3];
   float max[3];
   uint32_t geometry_id; /* bit 31: opaque */
   uint32_t primitive_id;
   uint32_t primitive_flags; /* bit 30: optional primitive data present */
   uint64_t primitive_data; /* relative pointer */
};
static_assert(offsetof(struct hk_agx3_m5_aabb_record, min) == 4 &&
              offsetof(struct hk_agx3_m5_aabb_record, max) == 16 &&
              offsetof(struct hk_agx3_m5_aabb_record, geometry_id) == 28 &&
              offsetof(struct hk_agx3_m5_aabb_record, primitive_id) == 32 &&
              offsetof(struct hk_agx3_m5_aabb_record, primitive_data) == 40,
              "M5 bounding-box record layout (bvh/agx3_m5_legacy_leaf.comp)");
static_assert(sizeof(struct hk_agx3_m5_aabb_record) == HK_AGX3_M5_AABB_RECORD_B &&
              HK_AGX3_M5_AABB_RECORD_B < HK_AGX3_AS_SLOT_B,
              "M5 bounding-box records pack below the slot size");
static_assert(HK_AGX3_M5_IMAGE_ALIGN == 1024, "M5 image alignment");
static_assert(HK_AGX3_M5_NODE_GROUP_LANES == 8 * HK_AGX3_NODE_JOBS_PER_GROUP,
              "M5 encoder workgroup");
static_assert(sizeof(struct hk_bvh_box_node) == HK_BVH_NODE_PREFETCH_SIZE,
              "the traversal prefetches a whole box node before it knows the "
              "node type, so no node may be larger than one");

static bool
version_refit_read(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_call)
      return false;

   const char *name = nir_instr_as_call(instr)->callee->name;
   const char decode[] = "decode_refit_triangle(";
   const char bounds[] = "read_refit_child_bounds(";
   if (!name || (strncmp(name, decode, sizeof(decode) - 1) &&
                 strncmp(name, bounds, sizeof(bounds) - 1)))
      return false;

   /* These two helpers only read memory and write their return values.
    * Inlining and SSA conversion merge those values after the branch.
    */
   b->cursor = nir_before_instr(instr);
   nir_if *branch = nir_push_if(b, nir_load_physical_sparse_nonempty_agx(b));
   branch->control = nir_selection_control_dont_flatten;
   nir_builder_instr_insert(b, nir_instr_clone(b->shader, instr));
   nir_push_else(b, branch);
   nir_instr_move(b->cursor, instr);
   nir_pop_if(b, branch);
   return true;
}

static bool
version_refit_reads(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, version_refit_read,
                                       nir_metadata_none, NULL);
}

VkResult
hk_m5_direct_refit_stage_to_nir(struct vk_device *device,
                                const VkPipelineShaderStageCreateInfo *stage,
                                nir_shader **nir)
{
   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&device->robustness_state, &rs, NULL, NULL);
   struct spirv_to_nir_options spirv =
      hk_get_spirv_options(device->physical, MESA_SHADER_COMPUTE, &rs);
   spirv.nir_pre_inline = version_refit_reads;
   const struct nir_shader_compiler_options *options =
      device->shader_ops->get_nir_options(device->physical, MESA_SHADER_COMPUTE,
                                          &rs);
   VkResult result = vk_pipeline_shader_stage_to_nir(device, 0, stage, &spirv,
                                                      options, NULL, nir);
   /* Refit selects its sparse path at execution time. Avoid the
    * application shader's deferred sparse twin for this meta pipeline. */
   if (result == VK_SUCCESS)
      (*nir)->info.internal = true;
   return result;
}

static VkResult
get_pipeline_spv(struct hk_device *dev, const char *name, const uint32_t *spv,
                 uint32_t spv_size, unsigned push_constant_size,
                 VkPipeline *pipeline, VkPipelineLayout *layout)
{
   size_t key_size = strlen(name);

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = push_constant_size,
   };

   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, NULL, &pc_range, name, key_size, layout);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&dev->meta, name, key_size);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   };
   VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &module_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
      .layout = *layout,
   };

   VkPipelineShaderStageNirCreateInfoMESA builtin = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
   };
   const bool direct_refit = spv == agx3_direct_refit_spv ||
      spv == agx3_direct_refit_f32_spv || spv == agx3_direct_refit_f16_spv;
   if (direct_refit && dev->vk.enabled_features.sparseResidencyBuffer &&
       agx_chip_g17_m5(dev->dev.chip)) {
      result = hk_m5_direct_refit_stage_to_nir(&dev->vk, &pipeline_info.stage,
                                               &builtin.nir);
      if (result != VK_SUCCESS)
         return result;
      pipeline_info.stage.pNext = &builtin;
   }

   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &pipeline_info,
                                            name, key_size, pipeline);
   ralloc_free(builtin.nir);
   return result;
}

struct hk_m5_build_item {
   struct hk_agx3_plan_args plan;
   VkDeviceAddress node_status;
   VkDeviceAddress envelope_status;
   const struct vk_acceleration_structure_build_state *save;
   uint64_t retained_offset;
   uint64_t retained_bytes;
   bool pairs;
};

static_assert(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR == 1u,
              "agx3_m5_legacy_plan.comp tests build_flags bit 0 for allow_update");

/* Plans and encodes a batch of non-update M5 structures phase by phase so
 * independent builds share each CDM barrier. Small builds (node_bound <=
 * HK_AGX3_PLAN_FUSED_MAX_NODES) finish planning in a single workgroup during
 * phase 0. Because instance encoding derives table offsets from the plan state
 * and leaf_bound, node encoding, envelopes, and retained plan saves write
 * disjoint regions and execute together without a trailing barrier between
 * them. */
static VkResult
hk_cmd_build_agx3_batch_from_ir(VkCommandBuffer command_buffer,
                                const struct hk_m5_build_item *items,
                                uint32_t count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, command_buffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!count)
      return VK_SUCCESS;

   enum {
      STAGE_PLAN,
      STAGE_PLAN_FUSED,
      STAGE_PLAN_PAIRS,
      STAGE_NODE,
      STAGE_NODE_PAIRS,
      STAGE_ENVELOPE,
      STAGE_COUNT,
   };
   static const struct {
      const char *name;
      const uint32_t *code;
      size_t size;
      unsigned push_size;
   } stages[STAGE_COUNT] = {
      [STAGE_PLAN] = {"hk-agx3-plan", agx3_plan_spv, sizeof(agx3_plan_spv),
                      sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_FUSED] = {"hk-agx3-plan-fused", agx3_plan_fused_spv,
                            sizeof(agx3_plan_fused_spv),
                            sizeof(struct hk_agx3_plan_args)},
      [STAGE_PLAN_PAIRS] = {"hk-agx3-plan-pairs", agx3_plan_pairs_spv,
                            sizeof(agx3_plan_pairs_spv),
                            sizeof(struct hk_agx3_plan_args)},
      [STAGE_NODE_PAIRS] = {"hk-agx3-node-encode-pairs", agx3_node_pairs_spv,
                            sizeof(agx3_node_pairs_spv),
                            sizeof(struct hk_agx3_leaf_args)},
      [STAGE_NODE] = {"hk-agx3-node-encode", agx3_node_spv,
                      sizeof(agx3_node_spv), sizeof(struct hk_agx3_leaf_args)},
      [STAGE_ENVELOPE] = {"hk-agx3-as-envelope", agx3_envelope_spv,
                          sizeof(agx3_envelope_spv),
                          sizeof(struct hk_m5_envelope_args)},
   };

   uint32_t needed_mask = 1u << STAGE_ENVELOPE;
   bool any_unfused = false;
   for (uint32_t i = 0; i < count; ++i) {
      const bool fused = items[i].plan.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES;
      const unsigned plan_stage = items[i].pairs ? STAGE_PLAN_PAIRS :
                                  (fused ? STAGE_PLAN_FUSED : STAGE_PLAN);
      const unsigned node_stage = items[i].pairs ? STAGE_NODE_PAIRS : STAGE_NODE;
      assert(!items[i].pairs || (!fused && !items[i].save));
      any_unfused |= plan_stage != STAGE_PLAN_FUSED;
      needed_mask |= (1u << plan_stage) | (1u << node_stage);
   }

   VkPipeline pipeline[STAGE_COUNT] = {0};
   VkPipelineLayout layout[STAGE_COUNT] = {0};
   u_foreach_bit(st, needed_mask) {
      VkResult result = get_pipeline_spv(
         dev, stages[st].name, stages[st].code, stages[st].size,
         stages[st].push_size, &pipeline[st], &layout[st]);
      if (result != VK_SUCCESS)
         return result;
   }

   /* Phase 0 runs fused small plans alongside phase 0 of larger multi-phase
    * plans, and also saves retained IR for updatable builds (which only reads
    * the completed common IR and writes dst retained storage). */
   unsigned bound_stage = STAGE_COUNT;
   const unsigned plan_phases = any_unfused ? 5 : 1;
   for (unsigned phase = 0; phase < plan_phases; ++phase) {
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_agx3_plan_args *args = &items[i].plan;
         const bool fused = args->node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES;
         if (phase > 0 && fused)
            continue;
         const unsigned stage = items[i].pairs ? STAGE_PLAN_PAIRS :
                                (fused ? STAGE_PLAN_FUSED : STAGE_PLAN);
         if (bound_stage != stage) {
            vk_common_CmdBindPipeline(command_buffer,
                                      VK_PIPELINE_BIND_POINT_COMPUTE,
                                      pipeline[stage]);
            bound_stage = stage;
         }
         struct hk_agx3_plan_args push = *args;
         push.phase = phase;
         vk_common_CmdPushConstants(command_buffer, layout[stage],
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(push), &push);
         hk_cmd_dispatch_unaligned(
            command_buffer,
            fused ? HK_AGX3_PLAN_FUSED_GROUP_SIZE
                  : (phase == 4 ? 1 : args->node_bound),
            1, 1);
      }
      if (phase == 0) {
         for (uint32_t i = 0; i < count; ++i) {
            if (items[i].save) {
               hk_m5_refit(command_buffer, items[i].save, HK_M5_REFIT_SAVE_IR);
               bound_stage = STAGE_COUNT;
            }
         }
      }
      vk_bvh_build_barrier_compute_to_compute(command_buffer,
                                              phase + 1 == plan_phases);
   }

   /* Save retained plans for updatable builds; reads finished plan scratch and
    * writes dst plan storage, disjoint from node encoding and envelopes. */
   for (uint32_t i = 0; i < count; ++i) {
      if (items[i].save) {
         hk_m5_refit(command_buffer, items[i].save, HK_M5_REFIT_SAVE_PLAN);
         bound_stage = STAGE_COUNT;
      }
   }

   /* Encode nodes and envelopes for every build in the batch with no barrier
    * between them: TLAS instance encoding computes transform/pointer table
    * offsets from counts->next_slot and leaf_bound directly. */
   for (uint32_t i = 0; i < count; ++i) {
      const unsigned stage = items[i].pairs ? STAGE_NODE_PAIRS : STAGE_NODE;
      if (bound_stage != stage) {
         vk_common_CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   pipeline[stage]);
         bound_stage = stage;
      }
      const struct hk_agx3_plan_args *args = &items[i].plan;
      const struct hk_agx3_leaf_args encode = {
         .jobs = args->jobs,
         .status = items[i].node_status,
         .job_count = args->node_bound,
         .counts = args->state,
         .leaf_bound = args->leaf_bound,
      };
      vk_common_CmdPushConstants(command_buffer, layout[stage],
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(encode), &encode);
      hk_cmd_dispatch_indirect_addr(
         command_buffer, args->state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   }

   vk_common_CmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline[STAGE_ENVELOPE]);
   for (uint32_t i = 0; i < count; ++i) {
      const struct hk_agx3_plan_args *args = &items[i].plan;
      const struct hk_m5_envelope_args finish = {
         .jobs = args->envelope,
         .status = items[i].envelope_status,
         .job_count = 1,
         .retained_offset = items[i].retained_offset,
         .retained_bytes = items[i].retained_bytes,
      };
      vk_common_CmdPushConstants(command_buffer, layout[STAGE_ENVELOPE],
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(finish), &finish);
      hk_cmd_dispatch_unaligned(command_buffer, 1, 1, 1);
   }
   return VK_SUCCESS;
}

/* External prebuilt-IR import callers keep the full topology planner. */
VkResult
hk_m5_backend_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                        const struct hk_agx3_plan_args *args,
                        VkDeviceAddress node_status,
                        VkDeviceAddress envelope_status)
{
   const struct hk_m5_build_item item = {
      .plan = *args,
      .node_status = node_status,
      .envelope_status = envelope_status,
      .save = NULL,
   };
   return hk_cmd_build_agx3_batch_from_ir(command_buffer, &item, 1);
}

/* ---------------------------------------------------------------- */
/* Layout                                                            */

static void
hk_leaf_node_sizes(VkGeometryTypeKHR geometry_type, uint32_t *ir_size,
                   uint32_t *out_size)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      *ir_size = sizeof(struct vk_ir_triangle_node);
      *out_size = sizeof(struct hk_bvh_triangle_node);
      return;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      *ir_size = sizeof(struct vk_ir_aabb_node);
      *out_size = sizeof(struct hk_bvh_aabb_node);
      return;
   default:
      *ir_size = sizeof(struct vk_ir_instance_node);
      *out_size = sizeof(struct hk_bvh_instance_node);
      return;
   }
}

/* Common-builder leaf record consumed by the native planner/encoder. */
static uint32_t
hk_agx3_ir_leaf_size(VkGeometryTypeKHR geometry_type)
{
   switch (geometry_type) {
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      return sizeof(struct vk_ir_instance_node);
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      return sizeof(struct vk_ir_aabb_node);
   default:
      return sizeof(struct vk_ir_triangle_node);
   }
}

static VkDeviceSize
hk_as_size(VkGeometryTypeKHR geometry_type, uint32_t leaf_node_count)
{
   /* The common builder always produces MAX2(leaves, 2) - 1 internal nodes,
    * so a one-primitive structure still has a root to point at. */
   uint32_t internal_node_count = MAX2(leaf_node_count, 2) - 1;

   uint32_t ir_size, out_size;
   hk_leaf_node_sizes(geometry_type, &ir_size, &out_size);

   uint32_t nodes_size = internal_node_count * sizeof(struct hk_bvh_box_node) +
                         leaf_node_count * out_size;

   /* Pad so the traversal's unconditional whole-node prefetch of the last
    * node cannot read past the allocation. */
   nodes_size = util_align_npot(nodes_size, HK_BVH_NODE_PREFETCH_SIZE);

   return sizeof(struct hk_bvh_header) + nodes_size;
}

static VkDeviceSize
hk_agx3_retained_offset(const struct vk_acceleration_structure_build_state *state)
{
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
      return 0;
   return ALIGN_POT(layout.as_bytes +
      (vk_get_as_geometry_type(state->build_info) == VK_GEOMETRY_TYPE_INSTANCES_KHR
          ? (uint64_t)state->leaf_node_count * 80 : 0), 8);
}

/* Where an updatable structure keeps its build's plan: after its IR
 * topology (hk_m5_refit_args). */
static VkDeviceSize
hk_m5_plan_offset(const struct vk_acceleration_structure_build_state *state)
{
   return ALIGN_POT(hk_agx3_retained_offset(state) + sizeof(struct vk_ir_header) +
                    (uint64_t)state->internal_node_count *
                       sizeof(struct vk_ir_box_node), 8);
}

VkDeviceSize
hk_m5_get_as_size(VkDevice _device,
                  const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (dev->m5_native_as) {
      struct hk_agx3_as_layout layout;
      if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
         return 0;
      /* A valid layout bounds node_bound well below 2^26, so the plan's
       * 32-bit size cannot wrap. */
      if (state->build_info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
         return hk_m5_plan_offset(state) +
                HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count);
      return layout.as_bytes +
         (vk_get_as_geometry_type(state->build_info) == VK_GEOMETRY_TYPE_INSTANCES_KHR
             ? (uint64_t)state->leaf_node_count * 80 : 0);
   }
   return hk_as_size(vk_get_as_geometry_type(state->build_info),
                     state->leaf_node_count);
}

VkDeviceSize
hk_m5_encode_scratch_size(VkDevice _device,
                          const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_agx3_as_layout layout;
   return dev->m5_native_as &&
          hk_agx3_as_layout_init(state->leaf_node_count, &layout)
             ? layout.encode_bytes : 0;
}

static uint64_t
hk_as_native_va(struct vk_acceleration_structure *as)
{
   return ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024));
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
hk_m5_backend_GetAccelerationStructureDeviceAddressKHR(
   VkDevice _device, const VkAccelerationStructureDeviceAddressInfoKHR *info)
{
   VK_FROM_HANDLE(vk_acceleration_structure, as, info->accelerationStructure);
   /* The address of the structure's storage, as for every other driver:
    * applications (vkd3d-proton for D3D12) place structures at 256-byte
    * aligned buffer addresses and use those addresses directly. Everything
    * that reads the native image from an address rounds it up to the image
    * alignment (hk_as_native_va()). */
   return vk_acceleration_structure_get_va(as);
}

/* ---------------------------------------------------------------- */
/* Encode                                                            */

static VkResult
hk_encode_prepare(VkCommandBuffer commandBuffer,
                  const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (dev->m5_native_as)
      return VK_SUCCESS;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      get_pipeline_spv(dev, "hk-bvh-encode", encode_spv, sizeof(encode_spv),
                       sizeof(struct hk_encode_args), &pipeline, &layout);
   if (result != VK_SUCCESS)
      return result;

   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   return VK_SUCCESS;
}

static void
hk_encode_as(VkCommandBuffer commandBuffer,
             const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst,
                  state->build_info->dstAccelerationStructure);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   VkGeometryTypeKHR geometry_type =
      vk_get_as_geometry_type(state->build_info);

   uint32_t ir_size, out_size;
   hk_leaf_node_sizes(geometry_type, &ir_size, &out_size);

   VkDeviceAddress scratch = state->build_info->scratchData.deviceAddress;
   uint32_t internal_bound = MAX2(state->leaf_node_count, 2) - 1;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   if (get_pipeline_spv(dev, "hk-bvh-encode", encode_spv, sizeof(encode_spv),
                        sizeof(struct hk_encode_args), &pipeline,
                        &layout) != VK_SUCCESS)
      return;

   const struct hk_encode_args args = {
      .intermediate_bvh = scratch + state->scratch.ir_offset,
      .output_bvh = vk_acceleration_structure_get_va(dst),
      .header = scratch + state->scratch.header_offset,
      .root_offset = state->leaf_node_count * ir_size,
      .internal_node_bound = internal_bound,
      .leaf_node_bound = state->leaf_node_count,
      .geometry_type = geometry_type,
      .as_size = hk_as_size(geometry_type, state->leaf_node_count),
   };
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);

   /* One invocation per output node.  The shader clamps against the counts
    * the builder wrote into the header, which can be smaller than this bound
    * when leaves turn out inactive. */
   hk_cmd_dispatch_unaligned(commandBuffer,
                             internal_bound + state->leaf_node_count, 1, 1);
}

/* The native planner emits paired triangles only for non-updateable builds.
 * Eligible for direct-to-native in-place triangle BLAS refit:
 * reads vertices straight from Vulkan geometry buffers, writes native M5 leaf
 * and inner nodes in place, and writes the BLAS envelope without IR scratch
 * round-trips or intermediate CDM barriers. Out-of-place, AABB, TLAS, quad,
 * and indirect updates stay on the retained-plan batched fallback. */
static bool
hk_m5_direct_triangle_update(const struct vk_acceleration_structure_build_state *state)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   return info->srcAccelerationStructure == info->dstAccelerationStructure &&
          info->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
          vk_get_as_geometry_type(info) == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
          state->leaf_node_count > 0 && state->config.updateable &&
          !(state->config.build_flags & VK_BUILD_FLAG_HAS_QUADS) &&
          !state->indirect_addr;
}

static enum hk_m5_direct_refit_mode
hk_m5_direct_refit_mode(const struct vk_acceleration_structure_build_state *state)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   enum hk_m5_direct_refit_mode mode = HK_M5_DIRECT_REFIT_GENERIC;
   for (uint32_t i = 0; i < info->geometryCount; ++i) {
      const VkAccelerationStructureBuildRangeInfoKHR *range = &state->build_range_infos[i];
      if (!range->primitiveCount)
         continue;
      const VkAccelerationStructureGeometryKHR *geom =
         info->pGeometries ? &info->pGeometries[i] : info->ppGeometries[i];
      const VkAccelerationStructureGeometryTrianglesDataKHR *tri =
         &geom->geometry.triangles;
      if (tri->transformData.deviceAddress)
         return HK_M5_DIRECT_REFIT_GENERIC;

      enum hk_m5_direct_refit_mode vertex_mode;
      uint32_t alignment;
      switch (tri->vertexFormat) {
      case VK_FORMAT_R32G32B32_SFLOAT:
      case VK_FORMAT_R32G32B32A32_SFLOAT:
         vertex_mode = HK_M5_DIRECT_REFIT_F32;
         alignment = 4;
         break;
      case VK_FORMAT_R16G16B16A16_SFLOAT:
         vertex_mode = HK_M5_DIRECT_REFIT_F16;
         alignment = 2;
         break;
      default:
         return HK_M5_DIRECT_REFIT_GENERIC;
      }

      uint64_t addr = tri->vertexData.deviceAddress;
      switch (tri->indexType) {
      case VK_INDEX_TYPE_NONE_KHR:
         addr += range->primitiveOffset;
         break;
      case VK_INDEX_TYPE_UINT16:
      case VK_INDEX_TYPE_UINT32:
         break;
      default:
         return HK_M5_DIRECT_REFIT_GENERIC;
      }
      /* Once the stride is aligned, firstVertex cannot change alignment. */
      if ((addr | tri->vertexStride) & (alignment - 1))
         return HK_M5_DIRECT_REFIT_GENERIC;
      if (mode != HK_M5_DIRECT_REFIT_GENERIC && mode != vertex_mode)
         return HK_M5_DIRECT_REFIT_GENERIC;
      mode = vertex_mode;
   }
   return mode;
}

uint32_t
hk_m5_partition_updates(
   const struct vk_acceleration_structure_build_state *states,
   uint32_t *order, uint32_t count, uint32_t *bottom,
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT])
{
   uint32_t fallback_count = 0, fallback_bottom = 0;
   for (uint32_t u = 0; u < count; ++u) {
      const uint32_t idx = order[u];
      if (hk_m5_direct_triangle_update(&states[idx])) {
         const enum hk_m5_direct_refit_mode mode = hk_m5_direct_refit_mode(&states[idx]);
         direct[mode].order[direct[mode].count++] = idx;
      } else {
         fallback_bottom += u < *bottom;
         order[fallback_count++] = idx;
      }
   }
   *bottom = fallback_bottom;
   return fallback_count;
}

/* The arguments of one refit phase of one structure (hk_m5_refit_args) and
 * its thread count. The save phases write the destination; the others read
 * the source, which an update may share with its destination. */
static bool
hk_m5_refit_args_init(struct hk_cmd_buffer *cmd,
                      const struct vk_acceleration_structure_build_state *state,
                      unsigned phase, struct hk_m5_refit_args *out,
                      uint32_t *threads)
{
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->srcAccelerationStructure);
   const bool save = phase == HK_M5_REFIT_SAVE_IR ||
                     phase == HK_M5_REFIT_SAVE_PLAN;
   const uint64_t base = vk_acceleration_structure_get_va(save ? dst : src);
   const uint64_t retained_offset = hk_agx3_retained_offset(state);
   const uint64_t scratch = info->scratchData.deviceAddress;
   const uint64_t encode = scratch + state->scratch.header_offset +
                           sizeof(struct vk_ir_header);
   *out = (struct hk_m5_refit_args){
      .retained = base + retained_offset,
      .retained_offset = retained_offset,
      .intermediate_bvh = scratch + state->scratch.ir_offset,
      .header = scratch + state->scratch.header_offset,
      .parents = scratch + state->scratch.size,
      .root_offset = state->leaf_node_count *
         hk_agx3_ir_leaf_size(vk_get_as_geometry_type(info)),
      .leaf_bound = state->leaf_node_count,
      .node_bound = layout.node_bound, .phase = phase,
      .plan_nodes = encode + layout.nodes,
      .plan_jobs = encode + layout.jobs,
      .plan_state = encode + layout.state,
      .plan_envelope = encode + layout.envelope,
      .plan = base + hk_m5_plan_offset(state),
      .plan_copy = vk_acceleration_structure_get_va(dst) + hk_m5_plan_offset(state),
      .output_bvh = hk_as_native_va(dst),
      .resource_id = phase == HK_M5_REFIT_REFIT ? dst->driver_resource_id : 0,
      .plan_flags = info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
         ? HK_M5_REFIT_INIT_PLAN |
              (vk_get_as_geometry_type(info) == VK_GEOMETRY_TYPE_TRIANGLES_KHR
                 ? HK_M5_REFIT_INDEX_LEAVES : 0)
         : 0,
   };
   switch (phase) {
   case HK_M5_REFIT_PREPARE:
      if (src == dst) {
         out->plan_copy = 0;
         *threads = MAX2(layout.node_bound - state->leaf_node_count,
                         sizeof(struct vk_ir_header) / 4);
         break;
      }
      FALLTHROUGH;
   case HK_M5_REFIT_SAVE_IR:
      *threads = MAX2(layout.node_bound, (sizeof(struct vk_ir_header) +
               state->internal_node_count * sizeof(struct vk_ir_box_node)) / 4);
      break;
   case HK_M5_REFIT_COPY_PLAN:
      *threads = HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count) / 4;
      break;
   default:
      /* Saving and refitting: a thread per IR node, which covers every
       * leaf and every job. */
      *threads = layout.node_bound;
      break;
   }
   return true;
}

/* One refit phase of one structure. */
static void
hk_m5_refit(VkCommandBuffer commandBuffer,
            const struct vk_acceleration_structure_build_state *state,
            unsigned phase)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_refit_args args;
   uint32_t count;
   if (!hk_m5_refit_args_init(cmd, state, phase, &args, &count))
      return;
   VkPipeline pipeline;
   VkPipelineLayout pipeline_layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-refit", agx3_refit_spv,
      sizeof(agx3_refit_spv), sizeof(struct hk_m5_refit_args), &pipeline, &pipeline_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vk_common_CmdPushConstants(commandBuffer, pipeline_layout,
      VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
   hk_cmd_dispatch_unaligned(commandBuffer, count, 1, 1);
}

void
hk_m5_native_build_config(VkDevice device,
                          struct vk_acceleration_structure_build_state *state)
{
   /* PLOC merges clusters in rounds that wait on device-wide counters every
    * round even for single-workgroup builds. H-PLOC constructs the same
    * quality tree in a single pass, matching the GEN1 backend. */
   if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_PLOC)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;
   /* Updateable bottom-level structures keep their initial binary topology
    * across every subsequent refit frame. Unless PREFER_FAST_BUILD is set,
    * build that initial binary IR with H-PLOC instead of LBVH so refitted
    * trees retain SAH quality during ray traversal. */
   const VkBuildAccelerationStructureFlagsKHR flags = state->build_info->flags;
   if (state->build_info->type ==
          VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
       state->leaf_node_count > 4 &&
       (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) &&
       !(flags & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR))
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_HPLOC;
   if (state->build_info->mode ==
       VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
      state->config.internal_type = VK_INTERNAL_BUILD_TYPE_UPDATE;
   /* Top-level builds sort instances by 64-bit Morton keys instead of 8 bits
    * per axis: instances placed across a world-sized box share cells at 8 bits
    * per axis, and the sort leaves those in arbitrary order. Updates do not
    * sort. Every M5 build generates its leaves in hk_build_leaves_batched(),
    * so no build here takes the fused leaf+Morton path that 64-bit keys rule
    * out. When the leaf count fits in 16-bit indices (<= 65534, reserving
    * 0xFFFF for VK_BVH_INVALID_NODE), pack the Morton code and leaf index
    * into 8 bytes. This keeps workgroup sort storage at 8 KiB. The runtime
    * can use an extra Morton bit per axis when the leaf index fits in 13 bits.
    * Larger TLAS builds use the 12-byte 21-bit/axis key64_id_pair path. */
   if (state->build_info->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
       state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE) {
      if (state->leaf_node_count <= VK_PACKED64_MAX_LEAVES)
         state->config.packed_u64_keys = true;
      else
         state->config.u64_keys = true;
   }
   state->config.updateable =
      (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0;
   /* The upstream runtime always builds the internal topology; the former
    * single-leaf shortcut needed a runtime hook this base does not have. */
}

VkDeviceSize
hk_m5_update_scratch_size(VkDevice device,
                          const struct vk_acceleration_structure_build_state *state)
{
   /* Leaf generation writes sort IDs, which alias native encode scratch.
    * Keep live refit parent/counter state beyond both workspaces. */
   struct hk_agx3_as_layout layout;
   if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout))
      return 0;
   /* The refit's records start at the end of the update's own scratch
    * layout, which reserves LBVH node space. A size query may describe a
    * H-PLOC build instead (a top-level or updateable bottom-level structure),
    * whose layout can reserve less, so cover the LBVH node space as well. */
   const bool lbvh_layout =
      state->config.internal_type == VK_INTERNAL_BUILD_TYPE_LBVH ||
      state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE;
   const uint64_t lbvh_nodes = lbvh_layout ? 0 :
      (uint64_t)sizeof(struct lbvh_node_info) * state->internal_node_count;
   return (VkDeviceSize)state->scratch.size + lbvh_nodes +
          (uint64_t)(layout.node_bound - state->leaf_node_count) * sizeof(uint32_t);
}

static_assert(sizeof(struct hk_m5_refit_args) == 120, "M5 refit task ABI");
static_assert(sizeof(struct hk_m5_envelope_args) == 48, "M5 envelope push ABI");
static_assert(sizeof(struct libagx_m5_as_metadata) == LIBAGX_M5_AS_METADATA_BYTES,
              "M5 trailer ABI");
static_assert(sizeof(struct hk_m5_leaf_task) == 16, "M5 node task ABI");
static_assert(sizeof(struct hk_agx3_envelope_job) == 48, "M5 envelope job ABI");
static_assert(sizeof(struct hk_m5_retained_job) == sizeof(struct hk_agx3_leaf_job),
              "M5 retained job ABI");
static_assert(offsetof(struct hk_m5_retained_job, leaf_job) == 4 &&
              offsetof(struct hk_m5_retained_job, parent_word) ==
                 offsetof(struct hk_agx3_leaf_job, output_bvh) &&
              offsetof(struct hk_m5_retained_job, triangle_offsets) ==
                 offsetof(struct hk_agx3_leaf_job, triangle_offsets),
              "M5 retained job fields");
static_assert(sizeof(struct hk_m5_direct_refit_task) == 96, "M5 direct refit task ABI");
static_assert(sizeof(struct hk_m5_direct_refit_range) == 8, "M5 direct refit range ABI");
static_assert(sizeof(struct hk_m5_direct_refit_args) == 24, "M5 direct refit push ABI");
static_assert(sizeof(struct hk_m5_direct_refit_grid_args) == 40, "M5 direct refit grid ABI");

/* The updates of a build call, bottom-level structures first. Returns
 * their number and, in *bottom, how many are bottom-level. */
static uint32_t
hk_m5_updates(const struct vk_acceleration_structure_build_state *states,
              uint32_t build_count, uint32_t *order, uint32_t *bottom)
{
   uint32_t n = 0;
   for (unsigned top = 0; top < 2; ++top) {
      for (uint32_t i = 0; i < build_count; ++i)
         if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE &&
             (vk_get_as_geometry_type(states[i].build_info) ==
              VK_GEOMETRY_TYPE_INSTANCES_KHR) == top)
            order[n++] = i;
      if (!top)
         *bottom = n;
   }
   return n;
}

static VkResult
hk_m5_refit_batched_pipeline(struct hk_device *dev, VkPipeline *pipeline,
                             VkPipelineLayout *layout)
{
   return get_pipeline_spv(dev, "hk-agx3-refit-batched", agx3_refit_batched_spv,
                           sizeof(agx3_refit_batched_spv),
                           sizeof(struct hk_m5_refit_batch_args), pipeline,
                           layout);
}

/* Runs one refit phase of several updates in one dispatch
 * (hk_m5_refit_batch_args). With envelopes, REFIT restores the envelope job
 * of the u-th update at envelopes[u]. Returns the uploaded arguments. */
static uint64_t
hk_m5_refit_batched(VkCommandBuffer commandBuffer,
                    const struct vk_acceleration_structure_build_state *states,
                    const uint32_t *order, uint32_t count, unsigned phase,
                    uint64_t envelopes)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_refit_args *tasks = malloc(count * sizeof(*tasks));
   uint32_t *groups = malloc((count + 1) * sizeof(*groups));
   if (!tasks || !groups) {
      free(tasks);
      free(groups);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return 0;
   }
   uint64_t total = 0;
   groups[0] = 0;
   for (uint32_t u = 0; u < count; ++u) {
      uint32_t threads;
      if (!hk_m5_refit_args_init(cmd, &states[order[u]], phase, &tasks[u],
                                 &threads)) {
         free(tasks);
         free(groups);
         return 0;
      }
      if (envelopes)
         tasks[u].plan_envelope =
            envelopes + (uint64_t)u * sizeof(struct hk_agx3_envelope_job);
      total += DIV_ROUND_UP(threads, 64);
      groups[u + 1] = MIN2(total, UINT32_MAX);
   }
   uint64_t task_addr = 0, group_addr = 0;
   if (total <= UINT32_MAX / 64) {
      task_addr = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8);
      group_addr = hk_pool_upload(cmd, groups, (count + 1) * sizeof(*groups), 4);
   }
   free(tasks);
   free(groups);
   if (!task_addr || !group_addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }
   const struct hk_m5_refit_batch_args args = {
      .tasks = task_addr, .groups = group_addr, .count = count, .phase = phase,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = hk_m5_refit_batched_pipeline(dev, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return 0;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, total * 64, 1, 1);
   return task_addr;
}

static bool
hk_init_update_scratch(VkCommandBuffer commandBuffer,
                       const struct vk_acceleration_structure_build_state *states,
                       uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   uint32_t stack_order[32], *order = stack_order;
   uint32_t count = 0;
   for (uint32_t i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE ||
          hk_m5_direct_triangle_update(&states[i]))
         continue;
      if (count == ARRAY_SIZE(stack_order) && order == stack_order) {
         order = malloc(build_count * sizeof(*order));
         if (!order) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return false;
         }
         memcpy(order, stack_order, sizeof(stack_order));
      }
      order[count++] = i;
   }

   const bool initialized = count &&
      hk_m5_refit_batched(commandBuffer, states, order, count,
                          HK_M5_REFIT_PREPARE, 0);
   if (order != stack_order)
      free(order);
   return initialized;
}

static void
hk_m5_envelopes(VkCommandBuffer commandBuffer, uint64_t jobs, uint64_t status,
                uint64_t refits, uint32_t count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!count)
      return;
   const struct hk_m5_envelope_args args = {
      .jobs = jobs, .status = status, .job_count = count, .refits = refits,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-as-envelope",
      agx3_envelope_spv, sizeof(agx3_envelope_spv), sizeof(args), &pipeline,
      &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, count, 1, 1);
}

static void
hk_m5_barrier(VkCommandBuffer commandBuffer)
{
   hk_CmdPipelineBarrier2(commandBuffer, hk_m5_update_barrier_info());
}

/* The updates of one build call. An update keeps its build's IR topology
 * and plan: it regenerates the IR leaves, refits the IR internal nodes and
 * re-encodes the build's node jobs into the same slots, without planning.
 * Each step is one dispatch for all updates (PREPARE ran in
 * hk_init_update_scratch), so a call waits at a few barriers however many
 * structures it updates. */
/* Direct-to-native refit for all eligible in-place triangle BLAS updates
 * in the build call. The GPU sizes the dispatch from each retained plan.
 * Within each BLAS, groups of four leaf jobs stride over its worklist,
 * writing native nodes and the envelope with no intermediate barriers. */
struct hk_m5_direct_refit_prepared {
   struct hk_m5_direct_refit_grid_args grid;
   VkPipeline pipeline;
   VkPipelineLayout layout;
};

static bool
hk_m5_prepare_direct_triangles(VkCommandBuffer commandBuffer,
                               struct vk_device *device,
                               const struct vk_acceleration_structure_build_state *states,
                               const uint32_t *order, uint32_t count,
                               enum hk_m5_direct_refit_mode mode,
                               struct hk_m5_direct_refit_prepared *out)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_m5_direct_refit_task *tasks = malloc(count * sizeof(*tasks));
   if (!tasks) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   uint64_t total_groups = 0;
   for (uint32_t u = 0; u < count; ++u) {
      const struct vk_acceleration_structure_build_state *state = &states[order[u]];
      const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
      VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
      struct hk_agx3_as_layout layout;
      if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      uint32_t nonempty_geoms = 0;
      for (uint32_t j = 0; j < info->geometryCount; ++j)
         nonempty_geoms += state->build_range_infos[j].primitiveCount != 0;
      const uint64_t geom_bytes =
         (uint64_t)nonempty_geoms * sizeof(struct vk_bvh_geometry_data);
      if (!nonempty_geoms || geom_bytes > UINT32_MAX) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      struct agx_ptr geom_table = hk_pool_alloc(cmd, geom_bytes, 8);
      if (!geom_table.cpu) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      struct vk_bvh_geometry_data *geoms = geom_table.cpu;
      uint32_t first = 0, g_out = 0;
      for (uint32_t j = 0; j < info->geometryCount; ++j) {
         const VkAccelerationStructureBuildRangeInfoKHR *range = &state->build_range_infos[j];
         if (!range->primitiveCount)
            continue;
         const VkAccelerationStructureGeometryKHR *geom = info->pGeometries
            ? &info->pGeometries[j] : info->ppGeometries[j];
         geoms[g_out++] = vk_fill_geometry_data(info->type, first, j, geom, range);
         first += range->primitiveCount;
      }
      const uint64_t scratch = info->scratchData.deviceAddress;
      const uint64_t encode = scratch + state->scratch.header_offset +
                              sizeof(struct vk_ir_header);
      const uint32_t groups = MAX2(1u, DIV_ROUND_UP(state->leaf_node_count,
                                                    4u * HK_AGX3_NODE_JOBS_PER_GROUP));
      if (total_groups > UINT32_MAX - groups) {
         free(tasks);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return false;
      }
      const uint64_t retained_offset = hk_agx3_retained_offset(state);
      const uint64_t plan_offset = hk_m5_plan_offset(state);
      const uint64_t plan = vk_acceleration_structure_get_va(dst) + plan_offset;
      tasks[u] = (struct hk_m5_direct_refit_task){
         .plan = plan,
         .intermediate_bvh = scratch + state->scratch.ir_offset,
         .output_bvh = hk_as_native_va(dst),
         .arrivals = plan + HK_M5_PLAN_ARRIVALS(layout.node_bound),
         .node_status = encode + layout.node_status,
         .envelope_status = encode + layout.envelope_status,
         .geometries = geom_table.gpu,
         .retained_offset = retained_offset,
         .retained_bytes = plan_offset - retained_offset +
                           HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count),
         .root_offset = state->leaf_node_count * sizeof(struct vk_ir_triangle_node),
         .leaf_bound = state->leaf_node_count,
         .node_bound = layout.node_bound,
         .resource_id = dst->driver_resource_id,
         .geometry_count = g_out,
         .max_groups = groups,
      };
      total_groups += groups;
   }

   uint64_t task_addr = 0;
   if (count <= UINT32_MAX / sizeof(*tasks))
      task_addr = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8);
   free(tasks);
   if (!task_addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const uint32_t threads_per_group = 8u * HK_AGX3_NODE_JOBS_PER_GROUP;
   const uint32_t limit = MIN2(device->physical->properties.maxComputeWorkGroupCount[0],
                               UINT32_MAX / threads_per_group);
   const uint32_t grid_stride = HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(uint32_t);
   const uint32_t grid_count = DIV_ROUND_UP(total_groups, (uint64_t)limit);
   const uint64_t grid_bytes = (uint64_t)grid_count * grid_stride;
   const uint64_t range_bytes = ((uint64_t)count + 1) * sizeof(struct hk_m5_direct_refit_range);
   if (grid_bytes > UINT32_MAX || range_bytes > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   struct agx_ptr ranges = hk_pool_alloc(cmd, range_bytes, 8);
   struct agx_ptr grids = hk_pool_alloc(cmd, grid_bytes, 16);
   if (!ranges.gpu || !grids.gpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   VkPipeline pipeline;
   VkPipelineLayout layout;
   static const struct {
      const char *name;
      const uint32_t *code;
      size_t size;
   } programs[HK_M5_DIRECT_REFIT_MODE_COUNT] = {
      [HK_M5_DIRECT_REFIT_GENERIC] = {"hk-agx3-direct-refit",
         agx3_direct_refit_spv, sizeof(agx3_direct_refit_spv)},
      [HK_M5_DIRECT_REFIT_F32] = {"hk-agx3-direct-refit-f32",
         agx3_direct_refit_f32_spv, sizeof(agx3_direct_refit_f32_spv)},
      [HK_M5_DIRECT_REFIT_F16] = {"hk-agx3-direct-refit-f16",
         agx3_direct_refit_f16_spv, sizeof(agx3_direct_refit_f16_spv)},
   };
   VkResult result = get_pipeline_spv(dev, programs[mode].name,
      programs[mode].code, programs[mode].size,
      sizeof(struct hk_m5_direct_refit_args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   *out = (struct hk_m5_direct_refit_prepared){
      .grid = {
         .tasks = task_addr,
         .ranges = ranges.gpu,
         .grids = grids.gpu,
         .count = count,
         .max_groups = limit,
         .grid_count = grid_count,
      },
      .pipeline = pipeline,
      .layout = layout,
   };
   return true;
}

static void
hk_m5_dispatch_direct_triangles(VkCommandBuffer commandBuffer,
                                struct hk_device *dev,
                                struct hk_cmd_buffer *cmd,
                                const struct hk_m5_direct_refit_prepared *prepared,
                                unsigned active_mask)
{
   if (!active_mask)
      return;

   VkPipeline grid_pipeline;
   VkPipelineLayout grid_layout;
   VkResult result = get_pipeline_spv(dev, "hk-agx3-direct-refit-grid",
      agx3_direct_refit_grid_spv, sizeof(agx3_direct_refit_grid_spv),
      sizeof(struct hk_m5_direct_refit_grid_args),
      &grid_pipeline, &grid_layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   /* Run all active format modes' grid-sizing passes before a single shared
    * barrier so mixed-mode refit batches (e.g. generic + F32) avoid
    * serializing one mode's grid setup behind another mode's full refit. */
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             grid_pipeline);
   u_foreach_bit(mode, active_mask) {
      vk_common_CmdPushConstants(commandBuffer, grid_layout,
                                 VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                 sizeof(prepared[mode].grid),
                                 &prepared[mode].grid);
      hk_cmd_dispatch_unaligned(commandBuffer, 64, 1, 1);
   }
   hk_m5_barrier(commandBuffer);

   u_foreach_bit(mode, active_mask) {
      const struct hk_m5_direct_refit_prepared *p = &prepared[mode];
      vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                p->pipeline);
      for (uint32_t i = 0; i < p->grid.grid_count; ++i) {
         const struct hk_m5_direct_refit_args push = {
            .tasks = p->grid.tasks,
            .ranges = p->grid.ranges,
            .count = p->grid.count,
            .first_group = i * p->grid.max_groups,
         };
         vk_common_CmdPushConstants(commandBuffer, p->layout,
                                    VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(push), &push);
         hk_cmd_dispatch_indirect_addr(
            commandBuffer, p->grid.grids +
               (uint64_t)i * HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(uint32_t));
      }
   }
}

static void
hk_update_batched(VkCommandBuffer commandBuffer, struct vk_device *device,
                  struct vk_meta_device *meta,
                  const struct vk_acceleration_structure_build_args *build_args,
                  const struct vk_acceleration_structure_build_state *states,
                  uint32_t build_count)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t *order = malloc(build_count * sizeof(*order)), bottom;
   if (!order) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   uint32_t count = hk_m5_updates(states, build_count, order, &bottom);
   if (!count) {
      free(order);
      return;
   }

   /* Each format class can refit its independent triangle BLASes with
    * one dispatch. The fallback order stays bottom-level first. */
   uint32_t *direct_order = malloc(count * sizeof(*direct_order) *
                                  HK_M5_DIRECT_REFIT_MODE_COUNT);
   if (!direct_order) {
      free(order);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode)
      direct[mode].order = direct_order + (size_t)count * mode;

   count = hk_m5_partition_updates(states, order, count, &bottom, direct);
   struct hk_m5_direct_refit_prepared prepared[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   unsigned active_modes = 0;
   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode) {
      if (direct[mode].count &&
          hk_m5_prepare_direct_triangles(commandBuffer, device, states,
                                         direct[mode].order, direct[mode].count,
                                         mode, &prepared[mode]))
         active_modes |= 1u << mode;
   }
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_m5_dispatch_direct_triangles(commandBuffer, dev, cmd, prepared,
                                      active_modes);
   free(direct_order);
   if (!count || vk_command_buffer_has_error(&cmd->vk)) {
      free(order);
      return;
   }

   /* The leaves: the ordinary leaf pass, on copies not typed as updates,
    * as vk_cmd_build_as_leaves() runs it for one. */
   struct vk_acceleration_structure_build_state *leaves =
      malloc(count * sizeof(*leaves));
   struct hk_m5_leaf_task *tasks = malloc(count * sizeof(*tasks));
   if (!leaves || !tasks) {
      free(order);
      free(leaves);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   for (uint32_t u = 0; u < count; ++u) {
      leaves[u] = states[order[u]];
      leaves[u].config.internal_type = VK_INTERNAL_BUILD_TYPE_LBVH;
      leaves[u].config.build_flags |= VK_BUILD_FLAG_NO_HEADER_BOUNDS;
      leaves[u].leaf_node_count = 0;
      leaves[u].processed = false;
   }
   VkResult result = VK_SUCCESS;
   for (uint32_t u = 0; u < count && result == VK_SUCCESS; ++u) {
      const uint32_t flags = leaves[u].config.build_flags & VK_LEAF_BUILD_FLAGS;
      bool done = false;
      for (uint32_t v = 0; v < u; ++v)
         done |= (leaves[v].config.build_flags & VK_LEAF_BUILD_FLAGS) == flags;
      if (!done)
         result = hk_build_leaves_batched(commandBuffer, device, meta,
                                          build_args, leaves, count, flags);
   }
   free(leaves);
   if (result != VK_SUCCESS) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   hk_m5_barrier(commandBuffer);

   /* Refit the IR and restore each plan; the envelope jobs go to one array,
    * bottom-level structures first, so one dispatch finishes each kind. */
   struct agx_ptr envelopes = hk_pool_alloc(cmd,
      count * (sizeof(struct hk_agx3_envelope_job) + 4), 8);
   struct agx_ptr bases = hk_pool_alloc(cmd, (count + 1) * 4, 4);
   struct agx_ptr dispatch = hk_pool_alloc(cmd, 3 * 4, 16);
   uint64_t refit = envelopes.gpu && bases.gpu && dispatch.gpu
      ? hk_m5_refit_batched(commandBuffer, states, order, count,
                            HK_M5_REFIT_REFIT, envelopes.gpu)
      : 0;
   if (!refit) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }
   const uint64_t envelope_status =
      envelopes.gpu + count * sizeof(struct hk_agx3_envelope_job);
   hk_m5_barrier(commandBuffer);

   /* Place every update's jobs, and finish the top-level structures, whose
    * envelopes place the tables their instance records name. */
   const struct hk_m5_refit_batch_args prefix = {
      .tasks = refit, .bases = bases.gpu, .dispatch = dispatch.gpu,
      .count = count, .phase = HK_M5_REFIT_PREFIX,
   };
   VkPipeline pipeline;
   VkPipelineLayout layout;
   result = hk_m5_refit_batched_pipeline(dev, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      free(order);
      free(tasks);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prefix),
                              &prefix);
   hk_cmd_dispatch_unaligned(commandBuffer, 64, 1, 1);
   hk_m5_envelopes(commandBuffer,
      envelopes.gpu + bottom * sizeof(struct hk_agx3_envelope_job),
      envelope_status + bottom * 4,
      refit + (uint64_t)bottom * sizeof(struct hk_m5_refit_args), count - bottom);
   hk_m5_barrier(commandBuffer);

   /* Every update's node jobs, in one dispatch. An update into another
    * structure also gives that one the topology and the plan. */
   for (uint32_t u = 0; u < count; ++u) {
      const struct vk_acceleration_structure_build_state *state = &states[order[u]];
      struct hk_agx3_as_layout as_layout = {0};
      hk_agx3_as_layout_init(state->leaf_node_count, &as_layout);
      const uint64_t encode = state->build_info->scratchData.deviceAddress +
                              state->scratch.header_offset +
                              sizeof(struct vk_ir_header);
      tasks[u] = (struct hk_m5_leaf_task){
         .jobs = encode + as_layout.jobs, .status = encode + as_layout.node_status,
      };
      if (state->build_info->srcAccelerationStructure !=
          state->build_info->dstAccelerationStructure) {
         hk_m5_refit(commandBuffer, state, HK_M5_REFIT_SAVE_IR);
         hk_m5_refit(commandBuffer, state, HK_M5_REFIT_COPY_PLAN);
      }
   }
   free(order);
   const struct hk_m5_leaf_batch_args nodes = {
      .tasks = hk_pool_upload(cmd, tasks, count * sizeof(*tasks), 8),
      .bases = bases.gpu, .count = count,
   };
   free(tasks);
   result = nodes.tasks ? get_pipeline_spv(dev, "hk-agx3-node-encode-batched",
      agx3_node_batched_spv, sizeof(agx3_node_batched_spv), sizeof(nodes),
      &pipeline, &layout) : VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(nodes),
                              &nodes);
   hk_cmd_dispatch_indirect_addr(commandBuffer, dispatch.gpu);
   hk_m5_barrier(commandBuffer);

   /* Then finish the bottom-level structures. */
   hk_m5_envelopes(commandBuffer, envelopes.gpu, envelope_status, refit, bottom);
}

/* The upstream runtime hands encoding every state of a batch at once, after
 * the common builder finished the intermediate trees of the non-update
 * states. */
static void
hk_encode_dispatch(VkCommandBuffer commandBuffer, struct vk_device *device,
                   struct vk_meta_device *meta,
                   const struct vk_acceleration_structure_build_args *build_args,
                   struct vk_acceleration_structure_build_state *states,
                   uint32_t build_count, bool flushed_compute_after_init_update_scratch)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   /* Build dispatches after scratch initialization leave intermediate trees
    * to publish. Update-only batches are already ordered by the scratch
    * flush when they needed preparation. */
   if (flushed_compute_after_init_update_scratch)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
   hk_update_batched(commandBuffer, device, meta, build_args, states,
                     build_count);

   if (dev->m5_native_as) {
      struct hk_m5_build_item stack_items[32];
      struct hk_m5_build_item *items =
         build_count <= ARRAY_SIZE(stack_items)
            ? stack_items
            : malloc(build_count * sizeof(*items));
      if (!items) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      uint32_t item_count = 0;
      for (uint32_t i = 0; i < build_count; ++i) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         if (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
            continue;
         VK_FROM_HANDLE(vk_acceleration_structure, dst,
                        state->build_info->dstAccelerationStructure);
         struct hk_agx3_as_layout layout;
         if (!hk_agx3_as_layout_init(state->leaf_node_count, &layout)) {
            if (items != stack_items)
               free(items);
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return;
         }
         const VkBuildAccelerationStructureFlagsKHR flags = state->build_info->flags;
         const VkGeometryTypeKHR geometry_type =
            vk_get_as_geometry_type(state->build_info);
         const bool updatable = flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
         /* Small builds keep the existing single-workgroup planner. The
          * paired-triangle planner uses the multi-phase scratch layout. */
         const bool pairs = layout.node_bound > HK_AGX3_PLAN_FUSED_MAX_NODES &&
            geometry_type == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
            !(flags & (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR));
         const uint64_t scratch = state->build_info->scratchData.deviceAddress;
         const uint64_t encode = scratch + state->scratch.header_offset +
                                 sizeof(struct vk_ir_header);
         items[item_count++] = (struct hk_m5_build_item){
            .plan = {
               .intermediate_bvh = scratch + state->scratch.ir_offset,
               .header = scratch + state->scratch.header_offset,
               .nodes = encode + layout.nodes,
               .jobs = encode + layout.jobs,
               .envelope = encode + layout.envelope,
               .state = encode + layout.state,
               .output_bvh = hk_as_native_va(dst),
               .root_offset = state->leaf_node_count *
                  hk_agx3_ir_leaf_size(geometry_type),
               .leaf_bound = state->leaf_node_count,
               .node_bound = layout.node_bound,
               .slot_bound = layout.slot_bound,
               .resource_id = dst->driver_resource_id,
               .geometry_type = geometry_type,
               .build_flags = flags,
            },
            .node_status = encode + layout.node_status,
            .envelope_status = encode + layout.envelope_status,
            .save = updatable ? state : NULL,
            .pairs = pairs,
         };
         if (updatable) {
            struct hk_m5_build_item *item = &items[item_count - 1];
            item->retained_offset = hk_agx3_retained_offset(state);
            item->retained_bytes = hk_m5_plan_offset(state) -
               item->retained_offset +
               HK_M5_PLAN_BYTES(layout.node_bound, state->leaf_node_count);
         }
      }
      if (item_count) {
         VkResult result =
            hk_cmd_build_agx3_batch_from_ir(commandBuffer, items, item_count);
         if (result != VK_SUCCESS)
            vk_command_buffer_set_error(&cmd->vk, result);
      }
      if (items != stack_items)
         free(items);
      return;
   }

   bool prepared = false;
   for (uint32_t i = 0; i < build_count; i++) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE)
         continue;
      if (!prepared) {
         VkResult result = hk_encode_prepare(commandBuffer, &states[i]);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         prepared = true;
      }
      hk_encode_as(commandBuffer, &states[i]);
   }
}

struct hk_leaf_task {
   struct leaf_args leaf;
   uint32_t first;
   uint32_t count;
};

static VkResult
hk_build_leaves_batched(VkCommandBuffer commandBuffer, struct vk_device *device,
                        struct vk_meta_device *meta,
                        const struct vk_acceleration_structure_build_args *args,
                        struct vk_acceleration_structure_build_state *states,
                        uint32_t build_count, uint32_t build_flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   static_assert(sizeof(struct hk_leaf_task) == 88, "leaf task shader ABI");
   static_assert(offsetof(struct hk_leaf_task, first) == 80, "leaf task first ABI");
   assert(args->subgroup_size == 32);
   uint64_t task_count = 0;
   for (unsigned i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE ||
          (states[i].config.build_flags & VK_LEAF_BUILD_FLAGS) != build_flags)
         continue;
      for (unsigned j = 0; j < states[i].build_info->geometryCount; ++j) {
         uint32_t count = states[i].build_range_infos[j].primitiveCount;
         task_count += DIV_ROUND_UP((uint64_t)count, 32);
      }
   }
   if (!task_count)
      return VK_SUCCESS;
   if (task_count > SIZE_MAX / sizeof(struct hk_leaf_task))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (task_count > UINT32_MAX / sizeof(struct hk_leaf_task))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   /* This callback replaces every leaf launch on this device, so the common
    * leaf key remains unique, including all original build-flag variants. */
   VkResult result = vk_get_bvh_build_pipeline_spv(device, meta,
      VK_META_OBJECT_KEY_LEAF, agx3_batch_build_leaf_spv,
      sizeof(agx3_batch_build_leaf_spv), sizeof(uint64_t), args, build_flags,
      &pipeline, false);
   if (result != VK_SUCCESS)
      return result;
   result = vk_get_bvh_build_pipeline_layout(device, meta, sizeof(uint64_t), &layout);
   if (result != VK_SUCCESS)
      return result;

   /* Fill the mapped command-pool allocation directly. An AS build can
    * generate thousands of these tasks before a single dispatch. */
   struct agx_ptr upload =
      hk_pool_alloc(cmd, task_count * sizeof(struct hk_leaf_task), 8);
   if (!upload.cpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct hk_leaf_task *tasks = upload.cpu;
   uint64_t next = 0;
   for (unsigned i = 0; i < build_count; ++i) {
      if (states[i].config.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE ||
          (states[i].config.build_flags & VK_LEAF_BUILD_FLAGS) != build_flags)
         continue;
      const VkAccelerationStructureBuildGeometryInfoKHR *info = states[i].build_info;
      uint64_t scratch = info->scratchData.deviceAddress;
      struct leaf_args leaf = {
         .bvh = scratch + states[i].scratch.ir_offset,
         .header = scratch + states[i].scratch.header_offset,
         .ids = scratch + states[i].scratch.sort_buffer_offset[0],
      };
      for (unsigned j = 0; j < info->geometryCount; ++j) {
         const VkAccelerationStructureBuildRangeInfoKHR *range = &states[i].build_range_infos[j];
         if (!range->primitiveCount)
            continue;
         const VkAccelerationStructureGeometryKHR *geom = info->pGeometries
            ? &info->pGeometries[j] : info->ppGeometries[j];
         leaf.geom_data = vk_fill_geometry_data(info->type, states[i].leaf_node_count,
                                                j, geom, range);
         for (uint64_t first = 0; first < range->primitiveCount; first += 32)
            tasks[next++] = (struct hk_leaf_task) {
               .leaf = leaf, .first = first,
               .count = MIN2(32, range->primitiveCount - first),
            };
         states[i].leaf_node_count += range->primitiveCount;
      }
   }
   assert(next == task_count);
   device->dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   uint32_t limit = MIN2(device->physical->properties.maxComputeWorkGroupCount[0],
                         UINT32_MAX / 32);
   for (uint64_t first = 0; first < task_count;) {
      uint32_t count = MIN2(task_count - first, limit);
      uint64_t address = upload.gpu + first * sizeof(struct hk_leaf_task);
      device->dispatch_table.CmdPushConstants(commandBuffer, layout,
         VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(address), &address);
      device->cmd_dispatch_unaligned(commandBuffer, count * 32, 1, 1);
      first += count;
   }
   return VK_SUCCESS;
}

static const struct vk_acceleration_structure_build_ops hk_native_batched_leaf_build_ops = {
   .get_build_config = hk_m5_native_build_config,
   .get_as_size = hk_m5_get_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .get_update_scratch_size = hk_m5_update_scratch_size,
   .init_update_scratch = hk_init_update_scratch,
   .encode = hk_encode_dispatch,
   .build_leaves = hk_build_leaves_batched,
};

static const struct vk_acceleration_structure_build_ops hk_as_build_ops = {
   .get_as_size = hk_m5_get_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .encode = hk_encode_dispatch,
};


/* ---------------------------------------------------------------- */
/* vk_device hooks the common builder calls                          */

static void
hk_write_buffer_cp(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   struct {
      uint64_t dst;
      uint32_t count;
      uint32_t data[28];
   } args = {
      .dst = addr,
      .count = DIV_ROUND_UP(size, 4),
   };

   /* IR headers and the 112-byte driver empty-AS header fit this payload.
    * Refuse larger writes rather than truncating initialized metadata. */
   assert(size <= sizeof(args.data));
   if (size > sizeof(args.data))
      return;
   memcpy(args.data, data, size);

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result = get_pipeline_spv(dev, "hk-bvh-write", write_spv,
      sizeof(write_spv), sizeof(args), &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   vk_common_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             pipeline);
   vk_common_CmdPushConstants(commandBuffer, layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args),
                              &args);
   hk_cmd_dispatch_unaligned(commandBuffer, args.count, 1, 1);
}

static void
hk_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
   /* The common builder's initialization barrier has TOP_OF_PIPE as its
    * source: that orders a CP write but cannot order our compute replacement.
    * Publish the initialized header before build_leaves reads and atomically
    * updates its bounds/counters. Keep the dispatches in the same CDM stream. */
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };
   vk_common_CmdPipelineBarrier(commandBuffer,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1, &barrier, 0, NULL, 0, NULL);
}

static void
hk_cmd_fill_buffer_addr(VkCommandBuffer commandBuffer, VkDeviceAddress addr,
                        VkDeviceSize size, uint32_t data)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   vk_meta_fill_buffer_addr(&cmd->vk, &dev->meta, addr, size, data);
}

/* ---------------------------------------------------------------- */
/* Device state                                                      */

VkResult
hk_m5_backend_device_init_accel_struct_state(struct hk_device *dev)
{
   dev->m5_native_as = agx_chip_g17_m5(dev->dev.chip);
   dev->accel_struct_args = (struct vk_acceleration_structure_build_args){
      .subgroup_size = 32,
      .bvh_bounds_offset = dev->m5_native_as ? 0x50 :
         offsetof(struct hk_bvh_header, bounds),
      /* Borealis's BVH node formats do not store propagated cull flags. */
      .root_flags_offset = 0,
      .morton_sort_workgroup_size = 512,
      .morton_sort_kvs_per_thread = 2,
      .propagate_cull_flags = false,
      /* The native builder refits updates (hk_update_batched). Without
       * this, the common code reports the build scratch size for updates,
       * and the refit's arrival counters land past the application's
       * update scratch. */
      .has_update = dev->m5_native_as,
      .hploc_shuffle_max_leaves = dev->m5_native_as ? 4096 : 0,
      /* Sort Morton keys one dispatch per pass, matching GEN1, so later
       * workgroups never spin on earlier ones without forward-progress
       * guarantees. */
      .morton_phase_dispatch = true,
   };

   dev->vk.as_build_ops = dev->m5_native_as ? &hk_native_batched_leaf_build_ops
                                            : &hk_as_build_ops;
   dev->vk.write_buffer_cp = hk_write_buffer_cp;
   dev->vk.flush_buffer_write_cp = hk_flush_buffer_write_cp;
   dev->vk.cmd_dispatch_unaligned = hk_cmd_dispatch_unaligned;
   dev->vk.cmd_fill_buffer_addr = hk_cmd_fill_buffer_addr;

   simple_mtx_init(&dev->m5_as_lock, mtx_plain);
   util_dynarray_init(&dev->m5_ases, NULL);
   util_dynarray_init(&dev->m5_as_table_pages, NULL);
   util_dynarray_init(&dev->m5_pending_as_ids, NULL);
   if (dev->m5_native_as) {
      dev->m5_as_table_va = agx_va_alloc(&dev->dev, HK_M5_AS_TABLE_SIZE,
                                       HK_M5_AS_TABLE_PAGE_SIZE, 0, 0);
      if (!dev->m5_as_table_va || !hk_m5_as_table_entry(dev, 0)) {
         hk_device_finish_accel_struct_state(dev);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      if (hk_rt_features_enabled(&dev->vk.enabled_features)) {
         VkResult result = hk_m5_rt_init(dev);
         if (result != VK_SUCCESS) {
            hk_device_finish_accel_struct_state(dev);
            return result;
         }
      }
   }
   return VK_SUCCESS;
}

void
hk_device_finish_accel_struct_state(struct hk_device *dev)
{
   if (!agx_chip_g17_m5(dev->dev.chip))
      return;
   hk_m5_rt_finish(dev);
   bool table_unmapped = true;
   unsigned page = 0;
   util_dynarray_foreach(&dev->m5_as_table_pages, struct agx_bo *, bo) {
      if (agx_bo_bind(&dev->dev, NULL, dev->m5_as_table_va->addr +
                      (uint64_t)page * HK_M5_AS_TABLE_PAGE_SIZE,
                      HK_M5_AS_TABLE_PAGE_SIZE, 0, DRM_ASAHI_BIND_UNBIND))
         table_unmapped = false;
      agx_bo_unreference(&dev->dev, *bo);
      ++page;
   }
   /* Never recycle the reservation if an alias failed to unbind. */
   if (table_unmapped)
      agx_va_free(&dev->dev, dev->m5_as_table_va, false);
   util_dynarray_fini(&dev->m5_pending_as_ids);
   util_dynarray_fini(&dev->m5_as_table_pages);
   util_dynarray_fini(&dev->m5_ases);
   simple_mtx_destroy(&dev->m5_as_lock);
}

/* ---------------------------------------------------------------- */
/* Entry points                                                      */

/* minAccelerationStructureScratchOffsetAlignment */
#define HK_M5_EMPTY_SCRATCH_B 128

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetAccelerationStructureBuildSizesKHR(
   VkDevice _device, VkAccelerationStructureBuildTypeKHR buildType,
   const VkAccelerationStructureBuildGeometryInfoKHR *pBuildInfo,
   const uint32_t *pMaxPrimitiveCounts,
   VkAccelerationStructureBuildSizesInfoKHR *pSizeInfo)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (dev->m5_native_as) {
      uint64_t leaves = 0;
      for (uint32_t i = 0; i < pBuildInfo->geometryCount; ++i)
         leaves += pMaxPrimitiveCounts[i];
      if (!leaves) {
         struct hk_agx3_as_layout layout;
         hk_agx3_as_layout_init(0, &layout);
         pSizeInfo->accelerationStructureSize = layout.as_bytes;
         /* An empty build writes only the header and uses no scratch, but
          * applications size buffers from these, and a buffer cannot be
          * empty: report one scratch alignment unit. */
         pSizeInfo->buildScratchSize = HK_M5_EMPTY_SCRATCH_B;
         pSizeInfo->updateScratchSize = HK_M5_EMPTY_SCRATCH_B;
         return;
      }
   }

   vk_get_as_build_sizes(_device, buildType, pBuildInfo, pMaxPrimitiveCounts,
                         pSizeInfo, &dev->accel_struct_args);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdBuildAccelerationStructuresKHR(
   VkCommandBuffer commandBuffer, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   uint32_t empty_count = 0;
   if (dev->m5_native_as) {
      for (uint32_t i = 0; i < infoCount; ++i) {
         const VkAccelerationStructureGeometryKHR *geometry =
            pInfos[i].geometryCount
               ? (pInfos[i].pGeometries ? pInfos[i].pGeometries :
                                        pInfos[i].ppGeometries[0]) : NULL;
         uint64_t primitives = 0;
         bool compatible = geometry != NULL ||
            (pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
             pInfos[i].geometryCount == 0);
         for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g) {
            const VkAccelerationStructureGeometryKHR *next =
               pInfos[i].pGeometries ? &pInfos[i].pGeometries[g] :
                                      pInfos[i].ppGeometries[g];
            compatible &= next->geometryType == geometry->geometryType;
            primitives += ppBuildRangeInfos[i][g].primitiveCount;
         }
         struct hk_agx3_as_layout layout;
         /* Bottom-level structures hold triangles or procedural AABBs; the
          * native encoder emits the hardware record for either. */
         bool triangles =
            pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
            (!geometry || geometry->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
             geometry->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR);
         bool instances = geometry && pInfos[i].geometryCount == 1 &&
            pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
            geometry->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR;
         if ((pInfos[i].mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
              pInfos[i].mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ||
             !compatible || (!triangles && !instances) || primitives > UINT32_MAX ||
             !hk_agx3_as_layout_init(primitives, &layout)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         empty_count += primitives == 0;
      }
   }

   const uint32_t nonempty_count = infoCount - empty_count;
   VkAccelerationStructureBuildGeometryInfoKHR *nonempty_infos = NULL;
   const VkAccelerationStructureBuildRangeInfoKHR **nonempty_ranges = NULL;
   if (empty_count && nonempty_count) {
      nonempty_infos = malloc(nonempty_count * sizeof(*nonempty_infos));
      nonempty_ranges = malloc(nonempty_count * sizeof(*nonempty_ranges));
      if (!nonempty_infos || !nonempty_ranges) {
         free(nonempty_infos);
         free(nonempty_ranges);
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }
   /* Flush pending deferred image clears before the split and before
    * cmd->sync.as_build masks graphics barriers, so later graphics passes
    * still wait on the clear while overlapping the acceleration-structure
    * build. */
   hk_flush_deferred_clears(cmd);
   hk_sync_end_cs_if_gfx_waits(cmd);
   const bool was_sync_as_build = cmd->sync.as_build;
   cmd->sync.as_build = true;

   /* A build binds its own compute pipelines and push constants, so the
    * application's compute state has to survive it. */
   struct hk_meta_save save;
   hk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   if (empty_count) {
      uint32_t n = 0;
      for (uint32_t i = 0; i < infoCount; ++i) {
         uint64_t primitives = 0;
         for (uint32_t g = 0; g < pInfos[i].geometryCount; ++g)
            primitives += ppBuildRangeInfos[i][g].primitiveCount;
         if (!primitives) {
            VK_FROM_HANDLE(vk_acceleration_structure, dst,
                           pInfos[i].dstAccelerationStructure);
            uint32_t header[HK_M5_AS_EMPTY_HEADER_WORDS];
            hk_agx3_as_empty_header(header);
            const uint64_t address = hk_as_native_va(dst) + HK_AGX3_AS_SLOT_B;
            /* Split the header and trailer at the write.comp payload limit. */
            const uint32_t header_words = 28;
            hk_write_buffer_cp(commandBuffer, address, header,
                               header_words * sizeof(header[0]));
            hk_write_buffer_cp(commandBuffer,
                               address + header_words * sizeof(header[0]),
                               header + header_words,
                               sizeof(header) - header_words * sizeof(header[0]));
         } else if (nonempty_infos) {
            nonempty_infos[n] = pInfos[i];
            nonempty_ranges[n++] = ppBuildRangeInfos[i];
         }
      }
   }
   /* Keep all remaining structures in one common build batch. */
   if (nonempty_count)
      vk_cmd_build_acceleration_structures(commandBuffer, &dev->vk, &dev->meta,
         nonempty_count, nonempty_infos ? nonempty_infos : pInfos,
         nonempty_ranges ? nonempty_ranges : ppBuildRangeInfos,
         &dev->accel_struct_args);

   hk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   cmd->sync.as_build = was_sync_as_build;
   hk_sync_note_as_build_end(cmd);
   free(nonempty_infos);
   free(nonempty_ranges);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_GetDeviceAccelerationStructureCompatibilityKHR(
   VkDevice _device, const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
   VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   bool compat = memcmp(pVersionInfo->pVersionData,
                        pdev->vk.properties.driverUUID, VK_UUID_SIZE) == 0;
   *pCompatibility = compat
                        ? VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR
                        : VK_ACCELERATION_STRUCTURE_COMPATIBILITY_INCOMPATIBLE_KHR;
}

/* The native image is smaller than its Vulkan allocation: the latter also
 * reserves the prefix needed to align the root to 1KiB. Launch for the
 * allocation's upper bound and let the GPU bound each span from the
 * native header and the driver metadata that follows it.
 * This keeps build -> copy -> trace entirely on the GPU, including builds
 * recorded earlier in this same command buffer. */
/* Small allocations (<= 64 KiB, <= 4096 threads) launch directly without the
 * indirect setup kernel; larger allocations (such as suballocated heap tails)
 * size the copy grid on the GPU from the native header and metadata. */
#define HK_M5_AS_COPY_DIRECT_MAX_B 65536u

static bool
hk_as_copy_max_bytes(struct hk_cmd_buffer *cmd,
                     struct vk_acceleration_structure *as,
                     uint64_t *max_bytes_out)
{
   const uint64_t padding = hk_as_native_va(as) -
                            vk_acceleration_structure_get_va(as);
   if (padding > as->size ||
       as->size - padding <
          LIBAGX_M5_AS_EMPTY_IMAGE_BYTES + LIBAGX_M5_AS_METADATA_BYTES ||
       DIV_ROUND_UP(as->size - padding, 16) > UINT32_MAX) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return false;
   }
   *max_bytes_out = as->size - padding;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureKHR(
   VkCommandBuffer commandBuffer, const VkCopyAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       (info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR &&
        info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, src, &max_bytes))
      return;
   const uint64_t src_native = hk_as_native_va(src);
   struct agx_grid grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      grid = agx_1d((uint32_t)DIV_ROUND_UP(max_bytes, 16));
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      libagx_agx3_as_copy_indirect_setup(cmd, agx_1d(1), AGX_BARRIER_ALL,
                                         groups.gpu, src_native, max_bytes);
      grid = agx_grid_indirect(groups.gpu);
   }
   libagx_agx3_as_copy(cmd, grid, AGX_BARRIER_NONE,
                       hk_as_native_va(dst), src_native,
                       vk_acceleration_structure_get_va(dst),
                       vk_acceleration_structure_get_va(src),
                       dst->driver_resource_id);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, src, info->src);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, src, &max_bytes))
      return;
   const uint64_t src_native = hk_as_native_va(src);
   struct agx_grid grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      grid = agx_1d((uint32_t)DIV_ROUND_UP(max_bytes, 16));
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      libagx_agx3_as_serialize_indirect_setup(cmd, agx_1d(1), AGX_BARRIER_ALL,
                                              groups.gpu, src_native, max_bytes);
      grid = agx_grid_indirect(groups.gpu);
   }
   uint32_t uuid[4];
   memcpy(uuid, hk_device_physical(dev)->vk.properties.driverUUID, sizeof(uuid));
   libagx_agx3_as_serialize(cmd, grid, AGX_BARRIER_NONE,
                            info->dst.deviceAddress, src_native,
                            vk_acceleration_structure_get_va(src),
                            uuid[0], uuid[1], uuid[2], uuid[3]);
}

VKAPI_ATTR void VKAPI_CALL
hk_m5_backend_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *info)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dst);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!dev->m5_native_as ||
       info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   uint64_t max_bytes = 0;
   if (!hk_as_copy_max_bytes(cmd, dst, &max_bytes))
      return;
   unsigned count;
   uint64_t table = hk_m5_upload_as_table_count(cmd, &count);
   if (!table)
      return;
   struct agx_grid copy_grid, relink_grid;
   if (max_bytes <= HK_M5_AS_COPY_DIRECT_MAX_B) {
      const uint32_t threads = (uint32_t)DIV_ROUND_UP(max_bytes, 16);
      copy_grid = agx_1d(threads);
      relink_grid = agx_1d(threads);
   } else {
      struct agx_ptr groups =
         hk_pool_alloc(cmd, 2 * sizeof(VkDispatchIndirectCommand), 8);
      if (!groups.cpu) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      const uint64_t relink_gpu = groups.gpu + sizeof(VkDispatchIndirectCommand);
      libagx_agx3_as_deserialize_indirect_setup(
         cmd, agx_1d(1), AGX_BARRIER_ALL, groups.gpu, relink_gpu,
         info->src.deviceAddress, max_bytes);
      copy_grid = agx_grid_indirect(groups.gpu);
      relink_grid = agx_grid_indirect(relink_gpu);
   }
   libagx_agx3_as_deserialize(cmd, copy_grid, AGX_BARRIER_ALL,
                              hk_as_native_va(dst), info->src.deviceAddress,
                              vk_acceleration_structure_get_va(dst),
                              dst->driver_resource_id);
   /* IDs are assigned at creation. Vulkan permits the replacement BLAS to be
    * unbuilt here, so resolve its address through the uploaded object table,
    * rather than reading a header which a later build will initialize. */
   libagx_agx3_as_relink(cmd, relink_grid, AGX_BARRIER_NONE,
                         hk_as_native_va(dst), info->src.deviceAddress,
                         table, count);
}

/*
 * Host-side builds and copies are unimplemented and unadvertised:
 * accelerationStructureHostCommands
 * stays false, so a conformant application never reaches them.  They fail
 * loudly rather than silently returning success on an untouched structure.
 */
VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_BuildAccelerationStructuresKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyAccelerationStructureKHR(VkDevice _device,
                                VkDeferredOperationKHR deferredOperation,
                                const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyMemoryToAccelerationStructureKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_CopyAccelerationStructureToMemoryKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_m5_backend_WriteAccelerationStructuresPropertiesKHR(
   VkDevice _device, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, size_t dataSize, void *pData, size_t stride)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}
