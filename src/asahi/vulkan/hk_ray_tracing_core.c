/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_ray_tracing_core.h"

#include <string.h>

bool
hk_rt_group_from_create_info(struct hk_ray_tracing_group *out,
                             VkRayTracingShaderGroupTypeKHR type,
                             uint32_t general_shader,
                             uint32_t closest_hit_shader,
                             uint32_t any_hit_shader,
                             uint32_t intersection_shader)
{
   if (!out)
      return false;

   struct hk_ray_tracing_group group = {
      .recursive_index = VK_SHADER_UNUSED_KHR,
      .ahit_index = VK_SHADER_UNUSED_KHR,
      .isec_index = VK_SHADER_UNUSED_KHR,
   };

   switch (type) {
   case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
      group.recursive_index = general_shader;
      break;

   case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
      group.recursive_index = closest_hit_shader;
      group.ahit_index = any_hit_shader;
      break;

   case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
      group.recursive_index = closest_hit_shader;
      /* An any-hit shader in a procedural group is only reachable from the
       * intersection shader's reportIntersectionEXT, so it is meaningless
       * without one.  The specification requires an intersection shader in a
       * procedural group; drop the any-hit rather than emit an unreachable
       * call if a layer ever hands us a group without one. */
      if (intersection_shader != VK_SHADER_UNUSED_KHR) {
         group.isec_index = intersection_shader;
         group.ahit_index = any_hit_shader;
      }
      break;

   default:
      return false;
   }

   *out = group;
   return true;
}

static bool
hk_rt_index_valid(uint32_t index, uint32_t stage_count)
{
   return index == VK_SHADER_UNUSED_KHR || index < stage_count;
}

bool
hk_rt_group_indices_valid(const struct hk_ray_tracing_group *group,
                          uint32_t stage_count)
{
   if (!group)
      return false;

   return hk_rt_index_valid(group->recursive_index, stage_count) &&
          hk_rt_index_valid(group->ahit_index, stage_count) &&
          hk_rt_index_valid(group->isec_index, stage_count);
}

static bool
hk_rt_slot_takes(uint32_t index, const VkShaderStageFlagBits *stages,
                 VkShaderStageFlags allowed)
{
   if (index == VK_SHADER_UNUSED_KHR)
      return true;
   if (!stages)
      return false;

   const uint32_t stage = (uint32_t)stages[index];
   return stage != 0 && (stage & (stage - 1u)) == 0 && (stage & allowed) != 0;
}

bool
hk_rt_group_stages_valid(const struct hk_ray_tracing_group *group,
                         uint32_t stage_count,
                         const VkShaderStageFlagBits *stages)
{
   return hk_rt_group_indices_valid(group, stage_count) &&
          hk_rt_slot_takes(group->recursive_index, stages,
                           VK_SHADER_STAGE_RAYGEN_BIT_KHR |
                              VK_SHADER_STAGE_MISS_BIT_KHR |
                              VK_SHADER_STAGE_CALLABLE_BIT_KHR |
                              VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) &&
          hk_rt_slot_takes(group->ahit_index, stages,
                           VK_SHADER_STAGE_ANY_HIT_BIT_KHR) &&
          hk_rt_slot_takes(group->isec_index, stages,
                           VK_SHADER_STAGE_INTERSECTION_BIT_KHR);
}

static uint32_t
hk_rt_rebase_index(uint32_t index, uint32_t stage_base)
{
   if (index == VK_SHADER_UNUSED_KHR)
      return VK_SHADER_UNUSED_KHR;

   /* Saturate overflow (and sums that would alias VK_SHADER_UNUSED_KHR) to the
    * largest out-of-range non-unused sentinel so hk_rt_group_indices_valid()
    * rejects the rebased group rather than binding a wrapped stage index. */
   if (stage_base >= VK_SHADER_UNUSED_KHR - index)
      return VK_SHADER_UNUSED_KHR - 1u;

   return stage_base + index;
}

struct hk_ray_tracing_group
hk_rt_group_rebase(struct hk_ray_tracing_group src, uint32_t stage_base)
{
   struct hk_ray_tracing_group dst = src;

   dst.recursive_index = hk_rt_rebase_index(src.recursive_index, stage_base);
   dst.ahit_index = hk_rt_rebase_index(src.ahit_index, stage_base);
   dst.isec_index = hk_rt_rebase_index(src.isec_index, stage_base);

   return dst;
}

void
hk_rt_write_group_handle(void *dst, struct hk_ray_tracing_group_handle handle)
{
   if (!dst)
      return;

   uint8_t *bytes = dst;

   memset(bytes, 0, HK_RAY_TRACING_GROUP_HANDLE_SIZE);

   bytes[0] = (uint8_t)(handle.index >> 0);
   bytes[1] = (uint8_t)(handle.index >> 8);
   bytes[2] = (uint8_t)(handle.index >> 16);
   bytes[3] = (uint8_t)(handle.index >> 24);
}

static uint64_t
max2_u64(uint64_t a, uint64_t b)
{
   return a > b ? a : b;
}

static uint64_t
max3_u64(uint64_t a, uint64_t b, uint64_t c)
{
   return max2_u64(max2_u64(a, b), c);
}

static uint64_t
add_sat_u64(uint64_t a, uint64_t b)
{
   return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

static uint64_t
mul_sat_u64(uint64_t a, uint64_t b)
{
   return a && b > UINT64_MAX / a ? UINT64_MAX : a * b;
}

static uint32_t
clamp_u32(uint64_t x)
{
   return x > UINT32_MAX ? UINT32_MAX : (uint32_t)x;
}

uint32_t
hk_rt_pipeline_stack_size(const struct hk_rt_stack_sizes *sizes,
                          uint32_t recursion_depth)
{
   if (!sizes)
      return 0;

   const uint64_t first_level =
      max3_u64(sizes->closest_hit, sizes->miss,
               (uint64_t)sizes->intersection + (uint64_t)sizes->any_hit);
   const uint64_t deeper_level = max2_u64(sizes->closest_hit, sizes->miss);

   uint64_t total = sizes->raygen;

   if (recursion_depth >= 1) {
      total = add_sat_u64(total, first_level);
      total = add_sat_u64(total, mul_sat_u64(recursion_depth - 1u, deeper_level));
   }

   /* A callable may be invoked from any stage and may itself call another; the
    * specification bounds the chain only through maxRayRecursionDepth's
    * required minimum of 31, so reserve that many frames. */
   total = add_sat_u64(total, mul_sat_u64(31u, sizes->callable));

   return clamp_u32(total);
}

static uint64_t
align16_u64(uint64_t x)
{
   return add_sat_u64(x, 15u) & ~UINT64_C(15);
}

uint32_t
hk_rt_continuation_stack_size(const struct hk_rt_stack_sizes *sizes,
                              uint32_t recursion_depth, bool has_callables,
                              uint32_t traversing_frame, uint32_t *max_frame)
{
   if (!sizes) {
      if (max_frame)
         *max_frame = 0;
      return 0;
   }

   const uint64_t chit_miss =
      align16_u64(max2_u64(sizes->closest_hit, sizes->miss));
   const uint64_t callable = align16_u64(sizes->callable);
   const uint64_t traversal =
      add_sat_u64(align16_u64(sizes->intersection), align16_u64(sizes->any_hit));

   uint64_t leaf = max3_u64(chit_miss, callable, traversal);
   leaf = max2_u64(leaf, align16_u64(sizes->raygen));
   if (traversing_frame)
      leaf = max2_u64(leaf, add_sat_u64(align16_u64(traversing_frame), traversal));

   uint64_t total = HK_RT_RETURN_RECORD_SIZE;
   total = add_sat_u64(
      total, add_sat_u64(align16_u64(sizes->raygen), HK_RT_RETURN_RECORD_SIZE));
   total = add_sat_u64(
      total, mul_sat_u64(recursion_depth,
                         add_sat_u64(chit_miss, HK_RT_RETURN_RECORD_SIZE)));
   if (has_callables) {
      total = add_sat_u64(
         total, mul_sat_u64(31u, add_sat_u64(callable, HK_RT_RETURN_RECORD_SIZE)));
   }
   total = add_sat_u64(total, leaf);

   if (max_frame)
      *max_frame = clamp_u32(leaf);
   return clamp_u32(total);
}

bool
hk_rt_total_scratch_size(uint32_t base_scratch, uint32_t stack_size,
                         bool align_base_16, uint32_t *out_base,
                         uint32_t *out_total)
{
   uint64_t base = base_scratch;
   if (align_base_16) {
      if (base > UINT32_MAX - 15u)
         return false;
      base = (base + 15u) & ~UINT64_C(15);
   }

   if (stack_size == UINT32_MAX || base + (uint64_t)stack_size > UINT32_MAX)
      return false;

   if (out_base)
      *out_base = (uint32_t)base;
   if (out_total)
      *out_total = (uint32_t)(base + (uint64_t)stack_size);
   return true;
}

uint32_t
hk_rt_group_stack_size(const struct hk_rt_stack_sizes *sizes,
                       const struct hk_ray_tracing_group *group,
                       VkShaderGroupShaderKHR which,
                       uint32_t recursive_stage_size)
{
   if (!sizes || !group)
      return 0;

   switch (which) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      /* Both name the group's recursive shader; the caller resolves its stage
       * so we do not have to know whether it is raygen, miss, callable or
       * closest hit. */
      return group->recursive_index == VK_SHADER_UNUSED_KHR
                ? 0
                : recursive_stage_size;

   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      return group->ahit_index == VK_SHADER_UNUSED_KHR ? 0 : sizes->any_hit;

   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      return group->isec_index == VK_SHADER_UNUSED_KHR ? 0
                                                       : sizes->intersection;

   default:
      return 0;
   }
}

void
hk_rt_launch_group_count(uint32_t width, uint32_t height, uint32_t depth,
                         uint32_t out[3])
{
   if (!out)
      return;
   /* Round up without overflowing: a launch of 0xffffffff rays is refused
    * by maxRayDispatchInvocationCount long before it gets here, but the
    * arithmetic must not wrap even so.  2D/3D launches (height > 1) use 8x4
    * tiles per 32-lane workgroup; 1D launches (height <= 1) keep 32x1 strips. */
   if (height > 1) {
      out[0] = (width >> HK_RT_TILE_2D_X_LOG2) +
               ((width & (HK_RT_TILE_2D_X - 1)) ? 1u : 0u);
      out[1] = (height >> HK_RT_TILE_2D_Y_LOG2) +
               ((height & (HK_RT_TILE_2D_Y - 1)) ? 1u : 0u);
      out[2] = depth;
   } else {
      out[0] = (width >> HK_RT_WORKGROUP_SIZE_X_LOG2) +
               ((width & (HK_RT_WORKGROUP_SIZE_X - 1)) ? 1u : 0u);
      out[1] = height;
      out[2] = depth;
   }
}
