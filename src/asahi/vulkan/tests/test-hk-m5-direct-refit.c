/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Run the production refit SPIR-V on a Vulkan CPU device. The indexed
 * plan and a version-zero copy use the same job IDs and input geometry.
 */

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "libagx/m5_as_metadata.h"
#include "util/half_float.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t save_spv[] = {
#include "bvh/hk_agx3_m5_legacy_refit.spv.h"
};
static const uint32_t grid_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_grid.spv.h"
};
static const uint32_t generic_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit.spv.h"
};
static const uint32_t f16_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_f16.spv.h"
};
static const uint32_t f32_spv[] = {
#include "bvh/hk_agx3_m5_legacy_direct_refit_f32.spv.h"
};

enum refit_mode { GENERIC, F16, F32 };
enum { ARENA_BYTES = 32 * 1024 * 1024, REFIT_GROUP_LIMIT = 17 };

struct context {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   VkCommandPool pool;
   VkCommandBuffer cmd;
   VkBuffer buffer;
   VkDeviceMemory memory;
   VkPipelineLayout layout;
   VkPipeline save, grid, refit[3];
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static VkPipeline
pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes, .pCode = spv,
   };
   VkShaderModule module;
   VK_OK(vkCreateShaderModule(ctx->device, &module_info, NULL, &module));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main",
      },
      .layout = ctx->layout,
   };
   VkPipeline result;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info,
                                 NULL, &result));
   vkDestroyShaderModule(ctx->device, module, NULL);
   return result;
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          subgroup.subgroupSize < 8 || subgroup.subgroupSize > 32 ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderFloat16 || !f12.shaderInt8 || !f12.bufferDeviceAddress ||
          !f12.scalarBlockLayout || !f12.vulkanMemoryModel ||
          !f12.vulkanMemoryModelAvailabilityVisibilityChains)
         continue;

      uint32_t queue_count;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, NULL);
      VkQueueFamilyProperties *queues = calloc(queue_count, sizeof(*queues));
      assert(queues || !queue_count);
      if (queue_count)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_count, queues);
      for (uint32_t q = 0; q < queue_count; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            printf("Executing M5 refit SPIR-V on %s\n", props.properties.deviceName);
            break;
         }
      }
      free(queues);
   }

   free(devices);
   return ctx->physical != VK_NULL_HANDLE;
}

static bool
init(struct context *ctx)
{
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo instance = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&instance, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float priority = 1.0f;
   const VkDeviceQueueCreateInfo queue = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE, .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE, .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE, .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12, .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE, .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo device = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &device, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pool, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo cmd = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &cmd, &ctx->cmd));

   const VkBufferCreateInfo buffer = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &buffer, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties memory;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &memory);
   const VkMemoryPropertyFlags coherent =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = 0;
   while (type < memory.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << type)) ||
           (memory.memoryTypes[type].propertyFlags & coherent) != coherent))
      ++type;
   assert(type < memory.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags,
      .allocationSize = req.size, .memoryTypeIndex = type,
   };
   VK_OK(vkAllocateMemory(ctx->device, &alloc, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   void *map;
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, VK_WHOLE_SIZE, 0, &map));
   ctx->map = map;
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &address);
   assert(ctx->address && !(ctx->address & 63));
   if (ctx->address >= (1ull << 48) - ARENA_BYTES) {
      vkUnmapMemory(ctx->device, ctx->memory);
      vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
      vkFreeMemory(ctx->device, ctx->memory, NULL);
      vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
      vkDestroyDevice(ctx->device, NULL);
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(struct hk_m5_refit_args),
   };
   const VkPipelineLayoutCreateInfo layout = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &layout, NULL, &ctx->layout));
   ctx->save = pipeline(ctx, save_spv, sizeof(save_spv));
   ctx->grid = pipeline(ctx, grid_spv, sizeof(grid_spv));
   ctx->refit[GENERIC] = pipeline(ctx, generic_spv, sizeof(generic_spv));
   ctx->refit[F16] = pipeline(ctx, f16_spv, sizeof(f16_spv));
   ctx->refit[F32] = pipeline(ctx, f32_spv, sizeof(f32_spv));
   return true;
}

static void
finish(struct context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->refit); ++i)
      vkDestroyPipeline(ctx->device, ctx->refit[i], NULL);
   vkDestroyPipeline(ctx->device, ctx->grid, NULL);
   vkDestroyPipeline(ctx->device, ctx->save, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static void *
reserve(struct context *ctx, size_t bytes)
{
   ctx->used = ALIGN_POT(ctx->used, 64);
   assert(ctx->used + bytes <= ARENA_BYTES);
   void *ptr = ctx->map + ctx->used;
   ctx->used += bytes;
   memset(ptr, 0, bytes);
   return ptr;
}

static uint64_t
va(struct context *ctx, const void *ptr)
{
   return ctx->address + ((const uint8_t *)ptr - ctx->map);
}

static void
begin(struct context *ctx)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkResetCommandPool(ctx->device, ctx->pool, 0));
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &info));
}

static void
barrier(struct context *ctx, VkPipelineStageFlags dst, VkAccessFlags access)
{
   const VkMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access,
   };
   vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0,
                        1, &barrier, 0, NULL, 0, NULL);
}

static void
submit(struct context *ctx)
{
   barrier(ctx, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &submit, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static void
bind(struct context *ctx, VkPipeline pipeline, const void *push, size_t size)
{
   vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                     0, size, push);
}

struct as {
   uint64_t *image;
   uint8_t *plan;
   uint8_t *bounds;
   uint32_t *status;
   uint32_t *envelope_status;
};

static void
write_vertices(void *data, bool half, uint32_t triangles, uint32_t phase)
{
   for (uint32_t v = 0; v < triangles * 3u; ++v) {
      float xyz[4] = {
         (float)(v % 509) * 0.0625f + phase,
         (float)(v % 31) * -0.125f + v % 3,
         v % 211 == 210 ? NAN : (float)(v % 101) * 0.25f - phase,
         1.0f,
      };
      if (v % 17 == 0)
         xyz[0] = -0.0f;
      if (v % 19 == 0)
         xyz[1] = +0.0f;
      if (half) {
         uint16_t *vertex = (uint16_t *)data + v * 4;
         for (unsigned a = 0; a < 4; ++a)
            vertex[a] = _mesa_float_to_half(xyz[a]);
      } else {
         memcpy((float *)data + v * 4, xyz, sizeof(xyz));
      }
   }
}

static void
run_case(struct context *ctx, enum refit_mode mode, uint32_t active,
         uint32_t capacity, bool multiple, bool skewed)
{
   enum { DENSE, SCAN, COPY_PLAN, NUM_AS };
   ctx->used = 0;

   struct hk_agx3_as_layout layout;
   assert(hk_agx3_as_layout_init(capacity, &layout));
   const uint32_t nodes = layout.node_bound;
   const uint32_t clusters = DIV_ROUND_UP(active, 8);
   const uint32_t jobs = clusters ? clusters * 2 - 1 : 0;
   const uint32_t root_offset = capacity * sizeof(struct vk_ir_triangle_node);
   const uint32_t box_bytes = (nodes - capacity) * sizeof(struct vk_ir_box_node);
   const size_t retained_offset = ALIGN_POT(layout.as_bytes, 8);
   const size_t plan_offset = ALIGN_POT(retained_offset + sizeof(struct vk_ir_header) + box_bytes, 8);
   const size_t plan_bytes = HK_M5_PLAN_BYTES(nodes, capacity);
   const size_t as_bytes = plan_offset + plan_bytes;
   struct vk_ir_header *src_header = reserve(ctx, sizeof(*src_header));
   struct hk_agx3_plan_node *plan_nodes = reserve(ctx, nodes * sizeof(*plan_nodes));
   struct hk_agx3_leaf_job *plan_jobs = reserve(ctx, nodes * sizeof(*plan_jobs));
   struct hk_agx3_envelope_job *env = reserve(ctx, sizeof(*env));
   struct hk_agx3_plan_state *state = reserve(ctx, sizeof(*state));
   struct hk_m5_direct_refit_task *tasks = reserve(ctx, NUM_AS * sizeof(*tasks));
   struct hk_m5_direct_refit_range *ranges = reserve(ctx, (NUM_AS + 1) * sizeof(*ranges));
   uint32_t *grids = reserve(ctx, (NUM_AS * capacity + 1) *
                                HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(*grids));
   struct vk_bvh_geometry_data *geoms = reserve(ctx, 2 * sizeof(*geoms));
   float *transform = reserve(ctx, 12 * sizeof(*transform));
   transform[0] = transform[5] = transform[10] = 1.0f;
   transform[3] = 0.125f;
   const uint32_t n0 = multiple ? capacity / 2 : capacity;
   const uint32_t n1 = capacity - n0;
   const bool half0 = mode == F16;
   const bool half1 = mode != F32;
   void *vertices0 = reserve(ctx, n0 * (half0 ? 24 : 48));
   void *vertices1 = reserve(ctx, n1 * (half1 ? 24 : 48));
   uint16_t *indices0 = reserve(ctx, (size_t)n0 * 3 * sizeof(*indices0));
   uint32_t *indices1 = reserve(ctx, (size_t)n1 * 3 * sizeof(*indices1));
   assert(n0 * 3 <= UINT16_MAX);
   for (uint32_t v = 0; v < n0 * 3; ++v)
      indices0[v] = n0 * 3 - 1 - v;
   for (uint32_t v = 0; v < n1 * 3; ++v)
      indices1[v] = n1 * 3 - 1 - v;
   geoms[0] = (struct vk_bvh_geometry_data){
      .data = va(ctx, vertices0), .geometry_id = VK_GEOMETRY_OPAQUE,
      .transform = mode == GENERIC ? va(ctx, transform) : 0,
      .stride = half0 ? 8 : 16,
      .indices = multiple ? va(ctx, indices0) : 0,
      .index_format = multiple ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_NONE_KHR,
      .vertex_format = half0 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   geoms[1] = (struct vk_bvh_geometry_data){
      .data = va(ctx, vertices1), .geometry_id = 3, .first_id = n0,
      .stride = half1 ? 8 : 16,
      .indices = va(ctx, indices1), .index_format = VK_INDEX_TYPE_UINT32,
      .vertex_format = half1 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R32G32B32A32_SFLOAT,
   };

   struct as as[NUM_AS];
   for (unsigned i = 0; i < NUM_AS; ++i) {
      as[i].image = reserve(ctx, as_bytes);
      as[i].plan = (uint8_t *)as[i].image + plan_offset;
      as[i].bounds = reserve(ctx, root_offset + box_bytes);
      as[i].status = reserve(ctx, nodes * sizeof(uint32_t));
      as[i].envelope_status = reserve(ctx, sizeof(uint32_t));
      tasks[i] = (struct hk_m5_direct_refit_task){
         .plan = va(ctx, as[i].plan),
         .intermediate_bvh = va(ctx, as[i].bounds), .output_bvh = va(ctx, as[i].image),
         .arrivals = va(ctx, as[i].plan + HK_M5_PLAN_ARRIVALS(nodes)),
         .node_status = va(ctx, as[i].status), .envelope_status = va(ctx, as[i].envelope_status),
         .geometries = va(ctx, geoms), .geometry_count = multiple ? 2 : 1,
         .retained_offset = retained_offset, .retained_bytes = as_bytes - retained_offset,
         .root_offset = root_offset, .leaf_bound = capacity, .node_bound = nodes,
         .resource_id = 1, .max_groups = DIV_ROUND_UP(capacity, 16),
      };
   }
   assert(jobs <= nodes - capacity);
   memset(plan_nodes, 0xff, nodes * sizeof(*plan_nodes));

   /* Leaf IR nodes are kept disjoint from the selected native job roots.
    * Assign job IDs in reverse order to exercise the original job addresses.
    * The balanced topology pairs lower jobs, and the skewed topology chains
    * the same leaf clusters, with one new leaf attached per parent. */
   uint32_t next_slot = MAX2(3, jobs + 2);
   for (uint32_t id = 0; id < jobs; ++id) {
      uint32_t job_id = jobs - 1 - id;
      uint32_t root = capacity + id;
      plan_nodes[root].job = job_id;
      struct hk_agx3_leaf_job *job = &plan_jobs[job_id];
      job->root_slot = job_id == 0 ? 0 : job_id + 2;
      if (id < clusters) {
         job->node_kind = HK_AGX3_NODE_LEAF;
         job->child_count = MIN2(8, active - id * 8);
         job->child_slot = next_slot;
         next_slot += job->child_count + DIV_ROUND_UP(job->child_count, 4);
         for (uint32_t c = 0; c < job->child_count; ++c)
            job->triangle_offsets[c] = (id * 8 + c) * sizeof(struct vk_ir_triangle_node);
      } else {
         uint32_t n = id - clusters;
         uint32_t left = skewed && n ? id - 1 : n * 2;
         uint32_t right = skewed && n ? n + 1 : left + 1;
         plan_nodes[capacity + left].parent = root;
         plan_nodes[capacity + right].parent = root;
         job->node_kind = HK_AGX3_NODE_INNER;
         job->child_count = 2;
         job->triangle_offsets[0] = root_offset + left * sizeof(struct vk_ir_box_node);
         job->triangle_offsets[1] = root_offset + right * sizeof(struct vk_ir_box_node);
      }
   }
   *state = (struct hk_agx3_plan_state){
      .job_count = jobs, .groups_y = 1, .groups_z = 1,
      .next_slot = next_slot, .depth = MAX2(jobs, 1),
   };
   *env = (struct hk_agx3_envelope_job){
      .bounds = va(ctx, as[DENSE].bounds) + root_offset +
                (jobs ? jobs - 1 : 0) * sizeof(struct vk_ir_box_node),
      .end_slot = next_slot, .primitive_count = active, .node_count = jobs,
      .depth = state->depth, .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .leaf_bound = capacity,
   };
   src_header->active_leaf_count = active;

   struct hk_m5_refit_args save = {
      .retained = va(ctx, (uint8_t *)as[DENSE].image + retained_offset),
      .intermediate_bvh = va(ctx, as[DENSE].bounds), .header = va(ctx, src_header),
      .root_offset = root_offset, .leaf_bound = capacity, .node_bound = nodes,
      .plan_nodes = va(ctx, plan_nodes), .plan_jobs = va(ctx, plan_jobs),
      .plan_state = va(ctx, state), .plan_envelope = va(ctx, env),
      .plan = tasks[DENSE].plan,
      .plan_flags = HK_M5_REFIT_INIT_PLAN | HK_M5_REFIT_INDEX_LEAVES,
   };
   begin(ctx);
   save.phase = HK_M5_REFIT_SAVE_IR;
   bind(ctx, ctx->save, &save, sizeof(save));
   vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(sizeof(*src_header) + box_bytes, 256), 1, 1);
   barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT |
           VK_ACCESS_SHADER_WRITE_BIT);
   save.phase = HK_M5_REFIT_SAVE_PLAN;
   bind(ctx, ctx->save, &save, sizeof(save));
   vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(nodes, 64), 1, 1);
   submit(ctx);

   const struct hk_agx3_plan_state *saved = (void *)as[DENSE].plan;
   const struct hk_m5_retained_job *retained =
      (void *)(as[DENSE].plan + HK_M5_PLAN_JOBS(nodes));
   assert(saved->saved_positions == HK_M5_PLAN_LEAF_INDEX_VERSION);
   assert(saved->saved_offsets == clusters);
   bool *seen = calloc(MAX2(jobs, 1), sizeof(*seen));
   assert(seen);
   for (uint32_t j = 0; j < clusters; ++j) {
      uint32_t indexed = retained[j].leaf_job;
      assert(indexed < jobs && !seen[indexed] &&
             retained[indexed].node_kind == HK_AGX3_NODE_LEAF);
      seen[indexed] = true;
   }
   free(seen);
   memcpy(as[SCAN].plan, as[DENSE].plan, plan_bytes);
   struct hk_agx3_plan_state *legacy = (void *)as[SCAN].plan;
   legacy->saved_positions = legacy->saved_offsets = 0;
   struct hk_m5_retained_job *legacy_jobs =
      (void *)(as[SCAN].plan + HK_M5_PLAN_JOBS(nodes));
   for (uint32_t j = 0; j < jobs; ++j)
      legacy_jobs[j].leaf_job = 0;

   for (uint32_t phase = 0; phase < 3; ++phase) {
      write_vertices(vertices0, half0, n0, phase);
      write_vertices(vertices1, half1, n1, phase);
      const uint32_t count = phase == 0 ? 2 : NUM_AS;
      const uint32_t grid_count =
         DIV_ROUND_UP(count * tasks[0].max_groups, REFIT_GROUP_LIMIT);
      for (uint32_t i = 0; i < count; ++i) {
         memset(as[i].status, 0xff, nodes * sizeof(uint32_t));
         *as[i].envelope_status = UINT32_MAX;
      }
      begin(ctx);
      const struct hk_m5_direct_refit_grid_args grid = {
         .tasks = va(ctx, tasks), .ranges = va(ctx, ranges), .grids = va(ctx, grids),
         .count = count, .max_groups = REFIT_GROUP_LIMIT, .grid_count = grid_count,
      };
      bind(ctx, ctx->grid, &grid, sizeof(grid));
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
      barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
      for (uint32_t i = 0; i < grid_count; ++i) {
         const struct hk_m5_direct_refit_args push = {
            .tasks = va(ctx, tasks), .ranges = va(ctx, ranges), .count = count,
            .first_group = i * REFIT_GROUP_LIMIT,
         };
         bind(ctx, ctx->refit[mode], &push, sizeof(push));
         vkCmdDispatchIndirect(ctx->cmd, ctx->buffer, (uint8_t *)grids - ctx->map +
                               i * HK_M5_DIRECT_REFIT_GRID_STRIDE * sizeof(*grids));
      }
      submit(ctx);

      uint32_t groups = 0;
      for (uint32_t i = 0; i < count; ++i) {
         const uint32_t work = i == SCAN ? jobs : clusters;
         assert(ranges[i].first_group == groups);
         assert(ranges[i].work_count ==
                (work | (i == SCAN ? 0 : HK_M5_DIRECT_REFIT_LEAF_INDEX_BIT)));
         groups += CLAMP(DIV_ROUND_UP(work, 4), 1, tasks[i].max_groups);
         if (*as[i].envelope_status != HK_AGX3_LEAF_SUCCESS) {
            fprintf(stderr, "mode=%u active=%u capacity=%u phase=%u task=%u envelope=0x%x\n",
                    mode, active, capacity, phase, i, *as[i].envelope_status);
            const uint32_t *arrival = (void *)(as[i].plan + HK_M5_PLAN_ARRIVALS(nodes));
            for (uint32_t j = 0; j < jobs; j++) {
               if (as[i].status[j] != HK_AGX3_LEAF_SUCCESS || arrival[j])
                  fprintf(stderr, "job %u status=0x%x arrival[%u]=%u\n",
                          j, as[i].status[j], j, arrival[j]);
            }
         }
         assert(*as[i].envelope_status == HK_AGX3_LEAF_SUCCESS);
         assert((as[i].image[9] == 0) == (jobs == 0));
         for (uint32_t j = 0; j < jobs; ++j)
            assert(as[i].status[j] == HK_AGX3_LEAF_SUCCESS);
         const uint32_t *arrivals = (void *)(as[i].plan + HK_M5_PLAN_ARRIVALS(nodes));
         for (uint32_t j = 0; j < HK_M5_PLAN_ARRIVAL_WORDS(nodes, capacity); ++j)
            assert(arrivals[j] == 0);
         const uint64_t image_bytes = jobs ? as[DENSE].image[9]
                                           : LIBAGX_M5_AS_EMPTY_IMAGE_BYTES;
         assert(image_bytes + LIBAGX_M5_AS_METADATA_BYTES <= retained_offset);
         const struct libagx_m5_as_metadata *metadata =
            (const void *)((const uint8_t *)as[i].image + image_bytes);
         assert(metadata->retained_offset == retained_offset);
         assert(metadata->retained_bytes == as_bytes - retained_offset);
         const uint64_t bytes = image_bytes + LIBAGX_M5_AS_METADATA_BYTES;
         /* Word 18 is the one absolute address in a triangle envelope. */
         assert(memcmp(as[i].image, as[DENSE].image, 18 * sizeof(uint64_t)) == 0);
         assert(memcmp(as[i].image + 19, as[DENSE].image + 19,
                       bytes - 19 * sizeof(uint64_t)) == 0);
         assert(memcmp(as[i].bounds, as[DENSE].bounds, root_offset + box_bytes) == 0);
      }
      assert(ranges[count].first_group == groups);
      for (uint32_t i = 0; i < grid_count; ++i) {
         uint32_t remaining = groups - MIN2(groups, i * REFIT_GROUP_LIMIT);
         assert(grids[i * HK_M5_DIRECT_REFIT_GRID_STRIDE] == MIN2(remaining, REFIT_GROUP_LIMIT));
      }
      if (phase == 0) {
         /* An out-of-place update must keep SAVE_IR off the plan's
          * header so that a separate COPY_PLAN can write it. */
         struct hk_m5_refit_args update = save;
         update.retained = va(ctx, (uint8_t *)as[COPY_PLAN].image + retained_offset);
         update.plan = tasks[COPY_PLAN].plan;
         update.plan_flags = 0;
         update.phase = HK_M5_REFIT_SAVE_IR;
         memset(as[COPY_PLAN].plan, 0xa5, sizeof(struct hk_agx3_plan_state));
         begin(ctx);
         bind(ctx, ctx->save, &update, sizeof(update));
         vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(sizeof(*src_header) + box_bytes, 256), 1, 1);
         submit(ctx);
         const struct hk_agx3_plan_state *dst_state = (void *)as[COPY_PLAN].plan;
         assert(dst_state->saved_positions == 0xa5a5a5a5u &&
                dst_state->saved_offsets == 0xa5a5a5a5u);

         begin(ctx);
         save.phase = HK_M5_REFIT_COPY_PLAN;
         save.plan_copy = tasks[COPY_PLAN].plan;
         bind(ctx, ctx->save, &save, sizeof(save));
         vkCmdDispatch(ctx->cmd, DIV_ROUND_UP(plan_bytes, 256), 1, 1);
         submit(ctx);
         assert(memcmp(as[COPY_PLAN].plan, as[DENSE].plan, plan_bytes) == 0);

      }
   }
   printf("mode=%u active=%u capacity=%u geometries=%u skewed=%u jobs=%u leaves=%u\n",
          mode, active, capacity, multiple ? 2 : 1, skewed, jobs, clusters);
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      puts("A Vulkan CPU device with clustered subgroups of 8 to 32 lanes is required");
      return 77;
   }

   for (enum refit_mode mode = GENERIC; mode <= F32; ++mode) {
      run_case(&ctx, mode, 0, 32, false, false);
      run_case(&ctx, mode, 1, 1, false, false);
      run_case(&ctx, mode, 4, 13, true, false);
      run_case(&ctx, mode, 257, 511, true, true);
      run_case(&ctx, mode, 8191, 8191, true, false);
   }

   finish(&ctx);
   return 0;
}
