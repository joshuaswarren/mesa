/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Execute the production GEN1 fused and unfused planner SPIR-V shaders on a
 * Vulkan CPU device (Lavapipe) and verify graph-isomorphic output across
 * single- and multi-chunk small builds, triangle pairing, mixed opacity,
 * updatable plans, TLAS pointer-table clearing, and error paths.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bvh/hk_build_interface.h"
#include "hk_agx3_as_layout.h"
#include "vulkan/runtime/bvh/vk_bvh_defines.h"

#define VK_OK(expr) do { \
   VkResult status = (expr); \
   if (status != VK_SUCCESS) { \
      fprintf(stderr, "%s failed (%d)\n", #expr, status); \
      abort(); \
   } \
} while (0)

static const uint32_t plan_spv[] = {
#include "bvh/hk_agx3_gen1_plan.spv.h"
};
static const uint32_t plan_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_plan_pairs.spv.h"
};
static const uint32_t plan_fused_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused.spv.h"
};
static const uint32_t plan_fused_pairs_spv[] = {
#include "bvh/hk_agx3_gen1_plan_fused_pairs.spv.h"
};

enum { ARENA_BYTES = 16 * 1024 * 1024 };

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
   VkPipeline plan, plan_pairs, plan_fused, plan_fused_pairs;
   uint8_t *map;
   uint64_t address;
   size_t used;
};

static uint64_t
align_up(uint64_t v, uint64_t a)
{
   return (v + a - 1) & ~(a - 1);
}

static void *
alloc_arena(struct context *ctx, size_t bytes, size_t align, uint64_t *gpu)
{
   size_t off = (size_t)align_up(ctx->used, align);
   assert(off + bytes <= ARENA_BYTES);
   ctx->used = off + bytes;
   if (gpu)
      *gpu = ctx->address + off;
   return ctx->map + off;
}

static VkPipeline
make_pipeline(struct context *ctx, const uint32_t *spv, size_t bytes)
{
   const VkShaderModuleCreateInfo mod_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = bytes,
      .pCode = spv,
   };
   VkShaderModule mod;
   VK_OK(vkCreateShaderModule(ctx->device, &mod_info, NULL, &mod));
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
      },
      .layout = ctx->layout,
   };
   VkPipeline pipe;
   VK_OK(vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &info, NULL,
                                  &pipe));
   vkDestroyShaderModule(ctx->device, mod, NULL);
   return pipe;
}

static bool
select_device(struct context *ctx, uint32_t *family)
{
   uint32_t count = 0;
   VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, NULL));
   VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
   assert(devices || !count);
   if (count)
      VK_OK(vkEnumeratePhysicalDevices(ctx->instance, &count, devices));

   const VkSubgroupFeatureFlags required =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
      VK_SUBGROUP_FEATURE_BALLOT_BIT;

   for (uint32_t i = 0; i < count && !ctx->physical; ++i) {
      VkPhysicalDeviceSubgroupProperties subgroup = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 props = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &subgroup,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceVulkan11Features f11 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 features = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f11,
      };
      vkGetPhysicalDeviceProperties2(devices[i], &props);
      vkGetPhysicalDeviceFeatures2(devices[i], &features);
      if (props.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU ||
          props.properties.apiVersion < VK_API_VERSION_1_2 ||
          !(subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
          (subgroup.supportedOperations & required) != required ||
          !features.features.shaderInt16 || !features.features.shaderInt64 ||
          !f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess ||
          !f12.shaderInt8 || !f12.bufferDeviceAddress || !f12.scalarBlockLayout)
         continue;

      uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, NULL);
      VkQueueFamilyProperties *queues = calloc(qcount, sizeof(*queues));
      assert(queues || !qcount);
      if (qcount)
         vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, queues);
      for (uint32_t q = 0; q < qcount; ++q) {
         if (queues[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            *family = q;
            ctx->physical = devices[i];
            printf("Executing GEN1 planner SPIR-V on %s (subgroupSize=%u)\n",
                   props.properties.deviceName, subgroup.subgroupSize);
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
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   const VkInstanceCreateInfo inst = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&inst, NULL, &ctx->instance) != VK_SUCCESS)
      return false;

   uint32_t family = 0;
   if (!select_device(ctx, &family)) {
      vkDestroyInstance(ctx->instance, NULL);
      return false;
   }

   const float prio = 1.0f;
   const VkDeviceQueueCreateInfo qinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   const VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .storageBuffer8BitAccess = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
   };
   const VkPhysicalDeviceVulkan11Features f11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = (void *)&f12,
      .storageBuffer16BitAccess = VK_TRUE,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderInt16 = VK_TRUE,
      .shaderInt64 = VK_TRUE,
   };
   const VkDeviceCreateInfo dinfo = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f11,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qinfo,
      .pEnabledFeatures = &features,
   };
   VK_OK(vkCreateDevice(ctx->physical, &dinfo, NULL, &ctx->device));
   vkGetDeviceQueue(ctx->device, family, 0, &ctx->queue);

   const VkCommandPoolCreateInfo pinfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = family,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VK_OK(vkCreateCommandPool(ctx->device, &pinfo, NULL, &ctx->pool));
   const VkCommandBufferAllocateInfo ainfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VK_OK(vkAllocateCommandBuffers(ctx->device, &ainfo, &ctx->cmd));

   const VkBufferCreateInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = ARENA_BYTES,
      .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   };
   VK_OK(vkCreateBuffer(ctx->device, &binfo, NULL, &ctx->buffer));
   VkMemoryRequirements req;
   VkPhysicalDeviceMemoryProperties mem;
   vkGetBufferMemoryRequirements(ctx->device, ctx->buffer, &req);
   vkGetPhysicalDeviceMemoryProperties(ctx->physical, &mem);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mtype = 0;
   while (mtype < mem.memoryTypeCount &&
          (!(req.memoryTypeBits & (1u << mtype)) ||
           (mem.memoryTypes[mtype].propertyFlags & want) != want))
      ++mtype;
   assert(mtype < mem.memoryTypeCount);
   const VkMemoryAllocateFlagsInfo mflags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo minfo = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mflags,
      .allocationSize = req.size,
      .memoryTypeIndex = mtype,
   };
   VK_OK(vkAllocateMemory(ctx->device, &minfo, NULL, &ctx->memory));
   VK_OK(vkBindBufferMemory(ctx->device, ctx->buffer, ctx->memory, 0));
   VK_OK(vkMapMemory(ctx->device, ctx->memory, 0, ARENA_BYTES, 0,
                     (void **)&ctx->map));
   const VkBufferDeviceAddressInfo addr_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = ctx->buffer,
   };
   ctx->address = vkGetBufferDeviceAddress(ctx->device, &addr_info);
   assert(ctx->address != 0);

   const VkPushConstantRange pc = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(struct hk_agx3_plan_args),
   };
   const VkPipelineLayoutCreateInfo linfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pc,
   };
   VK_OK(vkCreatePipelineLayout(ctx->device, &linfo, NULL, &ctx->layout));
   ctx->plan = make_pipeline(ctx, plan_spv, sizeof(plan_spv));
   ctx->plan_pairs = make_pipeline(ctx, plan_pairs_spv, sizeof(plan_pairs_spv));
   ctx->plan_fused = make_pipeline(ctx, plan_fused_spv, sizeof(plan_fused_spv));
   ctx->plan_fused_pairs =
      make_pipeline(ctx, plan_fused_pairs_spv, sizeof(plan_fused_pairs_spv));
   return true;
}

static void
fini(struct context *ctx)
{
   vkDestroyPipeline(ctx->device, ctx->plan, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_pairs, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused, NULL);
   vkDestroyPipeline(ctx->device, ctx->plan_fused_pairs, NULL);
   vkDestroyPipelineLayout(ctx->device, ctx->layout, NULL);
   vkUnmapMemory(ctx->device, ctx->memory);
   vkDestroyBuffer(ctx->device, ctx->buffer, NULL);
   vkFreeMemory(ctx->device, ctx->memory, NULL);
   vkDestroyCommandPool(ctx->device, ctx->pool, NULL);
   vkDestroyDevice(ctx->device, NULL);
   vkDestroyInstance(ctx->instance, NULL);
}

static uint32_t
pack_ir_id(uint32_t offset, uint32_t type)
{
   return offset | type;
}

/* Build a complete binary IR tree over `leaf_count` leaves in bottom-up order
 * so the root is always at internal index `internal_count - 1`. */
static uint32_t
build_binary_ir(uint8_t *ir_base, uint32_t leaf_count, uint32_t geom_type,
                bool mixed_opacity, bool shared_edge_pairs,
                uint32_t *out_root_offset)
{
   const uint32_t leaf_stride =
      geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR
         ? sizeof(struct vk_ir_instance_node)
         : sizeof(struct vk_ir_triangle_node);
   const uint32_t leaf_type =
      geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? vk_ir_node_instance
                                                  : vk_ir_node_triangle;
   const uint32_t root_off = leaf_count * leaf_stride;
   *out_root_offset = root_off;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      if (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
         struct vk_ir_instance_node *inst =
            (struct vk_ir_instance_node *)(ir_base + i * leaf_stride);
         memset(inst, 0, sizeof(*inst));
         inst->base.aabb.min.x = (float)i;
         inst->base.aabb.max.x = (float)(i + 1);
         inst->instance_id = i;
      } else {
         struct vk_ir_triangle_node *tri =
            (struct vk_ir_triangle_node *)(ir_base + i * leaf_stride);
         memset(tri, 0, sizeof(*tri));
         const uint32_t quad = i / 2;
         const bool odd = (i & 1u) != 0;
         if (shared_edge_pairs) {
            /* Even/odd pairs share edge (v1, v2) = ((q+1,0,0), (q,1,0)). */
            tri->coords[0][0] = odd ? (float)(quad + 1) : (float)quad;
            tri->coords[0][1] = odd ? 1.0f : 0.0f;
            tri->coords[0][2] = 0.0f;
            tri->coords[1][0] = (float)(quad + 1);
            tri->coords[1][1] = 0.0f;
            tri->coords[1][2] = 0.0f;
            tri->coords[2][0] = (float)quad;
            tri->coords[2][1] = 1.0f;
            tri->coords[2][2] = 0.0f;
         } else {
            tri->coords[0][0] = (float)(i * 3);
            tri->coords[1][0] = (float)(i * 3 + 1);
            tri->coords[2][1] = 1.0f;
         }
         tri->triangle_id = i;
         const bool opaque = !mixed_opacity || ((i % 3u) != 0);
         tri->geometry_id_and_flags = opaque ? VK_GEOMETRY_OPAQUE : 0u;
      }
   }

   if (leaf_count == 0)
      return 0;

   uint32_t cur[512], next[512];
   assert(leaf_count <= 512);
   for (uint32_t i = 0; i < leaf_count; ++i)
      cur[i] = pack_ir_id(i * leaf_stride, leaf_type);

   uint32_t cur_n = leaf_count;
   uint32_t box_n = 0;
   if (cur_n == 1) {
      struct vk_ir_box_node *box =
         (struct vk_ir_box_node *)(ir_base + root_off);
      memset(box, 0, sizeof(*box));
      box->children[0] = cur[0];
      box->children[1] = VK_BVH_INVALID_NODE;
      return 1;
   }

   while (cur_n > 1) {
      uint32_t next_n = 0;
      for (uint32_t i = 0; i < cur_n; i += 2) {
         if (i + 1 < cur_n) {
            const uint32_t off =
               root_off + box_n * sizeof(struct vk_ir_box_node);
            struct vk_ir_box_node *box =
               (struct vk_ir_box_node *)(ir_base + off);
            memset(box, 0, sizeof(*box));
            box->children[0] = cur[i];
            box->children[1] = cur[i + 1];
            next[next_n++] = pack_ir_id(off, vk_ir_node_internal);
            box_n++;
         } else {
            next[next_n++] = cur[i];
         }
      }
      memcpy(cur, next, next_n * sizeof(uint32_t));
      cur_n = next_n;
   }
   return box_n;
}

struct plan_output {
   struct hk_agx3_plan_state *state;
   uint32_t *dispatch;
   struct hk_agx3_envelope_job *envelope;
   struct hk_agx3_plan_node *nodes;
   struct hk_agx3_leaf_job *jobs;
   uint8_t *output_bvh;
   uint64_t output_bvh_gpu;
   size_t output_bvh_bytes;
};

static void
run_plan(struct context *ctx, bool fused, bool pairs,
         const struct hk_agx3_plan_args *base_args)
{
   VK_OK(vkResetCommandBuffer(ctx->cmd, 0));
   const VkCommandBufferBeginInfo binfo = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_OK(vkBeginCommandBuffer(ctx->cmd, &binfo));
   const VkMemoryBarrier bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
   };

   if (fused) {
      VkPipeline pipe = pairs ? ctx->plan_fused_pairs : ctx->plan_fused;
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      struct hk_agx3_plan_args push = *base_args;
      push.phase = 0;
      vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(push), &push);
      vkCmdDispatch(ctx->cmd, 1, 1, 1);
   } else {
      VkPipeline pipe = pairs ? ctx->plan_pairs : ctx->plan;
      vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      for (uint32_t phase = 0; phase < 5; ++phase) {
         struct hk_agx3_plan_args push = *base_args;
         push.phase = phase;
         vkCmdPushConstants(ctx->cmd, ctx->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(push), &push);
         uint32_t threads = base_args->node_bound;
         if (phase == 4)
            threads = 1;
         else if (phase == 1)
            threads = base_args->node_bound > base_args->leaf_bound
                         ? base_args->node_bound - base_args->leaf_bound
                         : 1;
         vkCmdDispatch(ctx->cmd, (threads + 63u) / 64u, 1, 1);
         if (phase < 4) {
            vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &bar, 0, NULL, 0, NULL);
         }
      }
   }

   VK_OK(vkEndCommandBuffer(ctx->cmd));
   const VkSubmitInfo sinfo = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &ctx->cmd,
   };
   VK_OK(vkQueueSubmit(ctx->queue, 1, &sinfo, VK_NULL_HANDLE));
   VK_OK(vkQueueWaitIdle(ctx->queue));
}

static uint32_t
find_root_job(const struct hk_agx3_leaf_job *jobs, uint32_t count)
{
   uint32_t root = UINT32_MAX;
   for (uint32_t i = 0; i < count; ++i) {
      if (jobs[i].root_slot == 0) {
         assert(root == UINT32_MAX);
         root = i;
      }
   }
   assert(root != UINT32_MAX);
   return root;
}

static uint32_t
find_job_by_root_slot(const struct hk_agx3_leaf_job *jobs, uint32_t count,
                      uint32_t root_slot)
{
   for (uint32_t i = 0; i < count; ++i) {
      if (jobs[i].root_slot == root_slot)
         return i;
   }
   assert(!"missing child job for root_slot");
   return UINT32_MAX;
}

static uint32_t
job_slots(const struct hk_agx3_leaf_job *j)
{
   const uint32_t c = j->child_count;
   if (j->node_kind == HK_AGX3_NODE_INNER)
      return c;
   if (j->node_kind == HK_AGX3_NODE_INSTANCES)
      return 2u * c;
   if (j->node_kind == HK_AGX3_NODE_AABBS)
      return c;
   return c + (c + 3u) / 4u;
}

static void
verify_isomorphic(const struct hk_agx3_leaf_job *ref_jobs,
                  const struct hk_agx3_leaf_job *got_jobs, uint32_t job_count,
                  uint32_t ref_idx, uint32_t got_idx, bool *ref_seen,
                  bool *got_seen, uint32_t *ref_to_got, bool *slot_used,
                  uint32_t slot_bound)
{
   assert(!ref_seen[ref_idx] && !got_seen[got_idx]);
   ref_seen[ref_idx] = true;
   got_seen[got_idx] = true;
   ref_to_got[ref_idx] = got_idx;

   const struct hk_agx3_leaf_job *r = &ref_jobs[ref_idx];
   const struct hk_agx3_leaf_job *g = &got_jobs[got_idx];
   assert(r->node_kind == g->node_kind);
   assert(r->child_count == g->child_count);
   assert(g->child_count >= 1 && g->child_count <= 8);

   const uint32_t slots = job_slots(g);
   assert(g->child_slot >= 3u && g->child_slot + slots <= slot_bound);
   for (uint32_t s = 0; s < slots; ++s) {
      assert(!slot_used[g->child_slot + s]);
      slot_used[g->child_slot + s] = true;
   }

   for (uint32_t c = 0; c < r->child_count; ++c) {
      assert(r->triangle_offsets[c] == g->triangle_offsets[c]);
      if (r->node_kind == HK_AGX3_NODE_INNER) {
         const uint32_t rc =
            find_job_by_root_slot(ref_jobs, job_count, r->child_slot + c);
         const uint32_t gc =
            find_job_by_root_slot(got_jobs, job_count, g->child_slot + c);
         verify_isomorphic(ref_jobs, got_jobs, job_count, rc, gc, ref_seen,
                           got_seen, ref_to_got, slot_used, slot_bound);
      }
   }
}

static void
alloc_plan_output(struct context *ctx, const struct hk_agx3_as_layout *layout,
                  uint32_t leaf_bound, uint32_t geom_type,
                  struct plan_output *out, struct hk_agx3_plan_args *args)
{
   uint64_t state_gpu, env_gpu, nodes_gpu, jobs_gpu;
   out->state = alloc_arena(ctx, 64, 64, &state_gpu);
   out->dispatch = (uint32_t *)((uint8_t *)out->state + HK_AGX3_PLAN_ENCODE_DISPATCH);
   out->envelope = alloc_arena(ctx, sizeof(*out->envelope), 64, &env_gpu);
   out->nodes = alloc_arena(ctx, layout->node_bound * sizeof(*out->nodes), 64,
                            &nodes_gpu);
   out->jobs = alloc_arena(ctx, layout->node_bound * sizeof(*out->jobs), 64,
                           &jobs_gpu);
   memset(out->state, 0xaa, 64);
   memset(out->envelope, 0xbb, sizeof(*out->envelope));
   memset(out->nodes, 0xcc, layout->node_bound * sizeof(*out->nodes));
   memset(out->jobs, 0xdd, layout->node_bound * sizeof(*out->jobs));

   out->output_bvh_bytes =
      (size_t)layout->slot_bound * 64u +
      (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR ? (size_t)leaf_bound * 80u
                                                   : 0u) +
      256u;
   out->output_bvh =
      alloc_arena(ctx, out->output_bvh_bytes, 64, &out->output_bvh_gpu);
   memset(out->output_bvh, 0xee, out->output_bvh_bytes);

   args->nodes = nodes_gpu;
   args->jobs = jobs_gpu;
   args->envelope = env_gpu;
   args->state = state_gpu;
   args->output_bvh = out->output_bvh_gpu;
}

static void
test_case(struct context *ctx, uint32_t leaf_count, uint32_t geom_type,
          bool pairs, bool allow_update, bool mixed_opacity,
          bool shared_edge_pairs)
{
   ctx->used = 0;

   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(leaf_count, &layout));
   assert(layout.node_bound <= HK_AGX3_PLAN_FUSED_MAX_NODES);

   const size_t ir_bytes =
      (size_t)leaf_count * sizeof(struct vk_ir_instance_node) +
      (size_t)(leaf_count + 1) * sizeof(struct vk_ir_box_node) + 256u;
   uint64_t ir_gpu, hdr_gpu;
   uint8_t *ir = alloc_arena(ctx, ir_bytes, 64, &ir_gpu);
   struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
   memset(ir, 0, ir_bytes);
   memset(hdr, 0, sizeof(*hdr));

   uint32_t root_off = 0;
   const uint32_t internal_count = build_binary_ir(
      ir, leaf_count, geom_type, mixed_opacity, shared_edge_pairs, &root_off);
   hdr->active_leaf_count = leaf_count;
   hdr->ir_internal_node_count = internal_count;

   struct hk_agx3_plan_args base = {
      .intermediate_bvh = ir_gpu,
      .header = hdr_gpu,
      .root_offset = root_off,
      .leaf_bound = leaf_count,
      .node_bound = layout.node_bound,
      .slot_bound = layout.slot_bound,
      .resource_id = 7,
      .geometry_type = geom_type,
      .build_flags = allow_update ? 1u : 0u,
      .pairs = pairs ? 1u : 0u,
      .homogeneous_opacity = mixed_opacity ? 0u : 1u,
   };

   struct plan_output ref_out, fused_out;
   struct hk_agx3_plan_args ref_args = base;
   struct hk_agx3_plan_args fused_args = base;
   alloc_plan_output(ctx, &layout, leaf_count, geom_type, &ref_out, &ref_args);
   alloc_plan_output(ctx, &layout, leaf_count, geom_type, &fused_out,
                     &fused_args);

   run_plan(ctx, false, pairs, &ref_args);
   run_plan(ctx, true, pairs, &fused_args);

   assert(ref_out.state->error == 0);
   assert(fused_out.state->error == 0);
   assert(ref_out.state->job_count == fused_out.state->job_count);
   assert(ref_out.state->job_count > 0);
   assert(ref_out.state->next_slot == fused_out.state->next_slot);
   assert(ref_out.state->depth == fused_out.state->depth);
   assert(ref_out.dispatch[0] == fused_out.dispatch[0]);
   assert(ref_out.dispatch[1] == 1 && fused_out.dispatch[1] == 1);
   assert(ref_out.dispatch[2] == 1 && fused_out.dispatch[2] == 1);

   assert(ref_out.envelope->end_slot == fused_out.envelope->end_slot);
   assert(ref_out.envelope->primitive_count == leaf_count &&
          fused_out.envelope->primitive_count == leaf_count);
   assert(ref_out.envelope->node_count == fused_out.envelope->node_count);
   assert(ref_out.envelope->depth == fused_out.envelope->depth);
   assert(ref_out.envelope->opaque_build_word == 0 &&
          fused_out.envelope->opaque_build_word == 0);

   const uint32_t jn = ref_out.state->job_count;
   bool *ref_seen = calloc(jn, sizeof(bool));
   bool *got_seen = calloc(jn, sizeof(bool));
   uint32_t *ref_to_got = calloc(jn, sizeof(uint32_t));
   bool *slot_used = calloc(layout.slot_bound, sizeof(bool));
   assert(ref_seen && got_seen && ref_to_got && slot_used);

   const uint32_t ref_root = find_root_job(ref_out.jobs, jn);
   const uint32_t fused_root = find_root_job(fused_out.jobs, jn);
   verify_isomorphic(ref_out.jobs, fused_out.jobs, jn, ref_root, fused_root,
                     ref_seen, got_seen, ref_to_got, slot_used,
                     layout.slot_bound);
   for (uint32_t j = 0; j < jn; ++j)
      assert(ref_seen[j] && got_seen[j]);

   if (allow_update) {
      for (uint32_t n = 0; n < layout.node_bound; ++n) {
         const uint32_t rj = ref_out.nodes[n].job;
         const uint32_t fj = fused_out.nodes[n].job;
         if (rj == UINT32_MAX) {
            assert(fj == UINT32_MAX);
         } else {
            assert(rj < jn && fj == ref_to_got[rj]);
            assert(ref_out.nodes[n].depth == fused_out.nodes[n].depth);
         }
      }
   }

   /* Fused TLAS planning cooperatively zeroes the instance pointer table. */
   if (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
      const uint64_t ptrs =
         (uint64_t)fused_out.state->next_slot * 64u + (uint64_t)leaf_count * 64u;
      for (uint32_t i = 0; i < leaf_count * 16u; ++i)
         assert(fused_out.output_bvh[ptrs + i] == 0);
   }

   free(ref_seen);
   free(got_seen);
   free(ref_to_got);
   free(slot_used);
}

static void
test_negative_controls(struct context *ctx)
{
   /* 1. Empty tree reports HK_AGX3_PLAN_EMPTY and zero jobs. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(4, &layout));
      uint64_t ir_gpu, hdr_gpu;
      alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(hdr, 0, sizeof(*hdr));
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = 4u * sizeof(struct vk_ir_triangle_node),
         .leaf_bound = 4,
         .node_bound = layout.node_bound,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 4, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert(out.state->error == HK_AGX3_PLAN_EMPTY);
      assert(out.state->job_count == 0);
      assert(out.envelope->opaque_build_word == HK_AGX3_PLAN_EMPTY);
   }

   /* 2. node_bound > HK_AGX3_PLAN_FUSED_MAX_NODES reports HK_AGX3_PLAN_INDEX. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(4, &layout));
      uint64_t ir_gpu, hdr_gpu;
      alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(hdr, 0, sizeof(*hdr));
      hdr->active_leaf_count = 4;
      hdr->ir_internal_node_count = 3;
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = 4u * sizeof(struct vk_ir_triangle_node),
         .leaf_bound = 4,
         .node_bound = HK_AGX3_PLAN_FUSED_MAX_NODES + 1u,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 4, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert((out.state->error & HK_AGX3_PLAN_INDEX) != 0);
      assert(out.state->job_count == 0);
   }

   /* 3. Cycle in internal nodes reports HK_AGX3_PLAN_CYCLE and zero jobs. */
   {
      ctx->used = 0;
      struct hk_agx3_as_layout layout;
      assert(hk_gen1_as_layout_init(2, &layout));
      uint64_t ir_gpu, hdr_gpu;
      uint8_t *ir = alloc_arena(ctx, 4096, 64, &ir_gpu);
      struct vk_ir_header *hdr = alloc_arena(ctx, sizeof(*hdr), 64, &hdr_gpu);
      memset(ir, 0, 4096);
      memset(hdr, 0, sizeof(*hdr));
      const uint32_t root_off = 2u * sizeof(struct vk_ir_triangle_node);
      hdr->active_leaf_count = 2;
      hdr->ir_internal_node_count = 1;
      struct vk_ir_box_node *box = (struct vk_ir_box_node *)(ir + root_off);
      box->children[0] = pack_ir_id(root_off, vk_ir_node_internal);
      box->children[1] = VK_BVH_INVALID_NODE;
      struct hk_agx3_plan_args args = {
         .intermediate_bvh = ir_gpu,
         .header = hdr_gpu,
         .root_offset = root_off,
         .leaf_bound = 2,
         .node_bound = layout.node_bound,
         .slot_bound = layout.slot_bound,
         .geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      struct plan_output out;
      alloc_plan_output(ctx, &layout, 2, VK_GEOMETRY_TYPE_TRIANGLES_KHR, &out,
                        &args);
      run_plan(ctx, true, false, &args);
      assert((out.state->error & HK_AGX3_PLAN_CYCLE) != 0);
      assert(out.state->job_count == 0);
   }
}

int
main(void)
{
   struct context ctx = {0};
   if (!init(&ctx)) {
      printf("Skipping GEN1 fused planner test: no Vulkan CPU device with "
             "required subgroup/BDA features\n");
      return 77;
   }

   const uint32_t sizes[] = {1, 8, 33, 256, 384};
   for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, false, false,
                false, false);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, false, true,
                true, false);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, true, false,
                false, true);
      test_case(&ctx, sizes[i], VK_GEOMETRY_TYPE_TRIANGLES_KHR, true, false,
                true, true);
   }
   test_case(&ctx, 256, VK_GEOMETRY_TYPE_INSTANCES_KHR, false, false, false,
             false);
   test_case(&ctx, 384, VK_GEOMETRY_TYPE_INSTANCES_KHR, false, true, false,
             false);
   test_negative_controls(&ctx);

   printf("hk_gen1_plan_fused: all fused-vs-unfused parity and error checks passed\n");
   fini(&ctx);
   return 0;
}
