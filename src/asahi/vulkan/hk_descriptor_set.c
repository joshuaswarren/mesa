/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set.h"
#include "asahi/lib/agx_abi.h"

#include "vk_acceleration_structure.h"
#include "asahi/lib/agx_bo.h"
#include "util/half_float.h"
#include "vulkan/vulkan_core.h"

#include "agx_helpers.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_buffer_view.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_image_view.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_sync.h"
#include "asahi/compiler/agx_nir.h"

#include "util/cache_ops.h"
#include "util/log.h"
#include "util/u_debug.h"

#include <inttypes.h>

static inline uint32_t
align_u32(uint32_t v, uint32_t a)
{
   assert(a != 0 && a == (a & -a));
   return (v + a - 1) & ~(a - 1);
}

static inline void *
desc_ubo_data(struct hk_descriptor_set *set, uint32_t binding, uint32_t elem,
              uint32_t *size_out)
{
   if (!set || !set->layout || !set->mapped_ptr ||
       binding >= set->layout->binding_count) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   if (binding_layout->stride == 0) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   /* An element at or past the end of the set has no bytes: the callers
    * that write refuse it, in every build. Compute the byte offset in 64
    * bits so large element indices cannot wrap below set->size. */
   const uint64_t offset =
      (uint64_t)binding_layout->offset + (uint64_t)elem * binding_layout->stride;

   if (offset >= set->size) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   if (size_out != NULL)
      *size_out = set->size - (uint32_t)offset;

   return (char *)set->mapped_ptr + offset;
}

static inline void
hk_invalidate_storage_backings(struct hk_descriptor_set *set)
{
   if (set->storage_backings && set->layout) {
      memset(set->storage_backings, 0,
             set->layout->binding_count * sizeof(*set->storage_backings));
   }
}

struct hk_desc_publish_batch {
   const struct hk_descriptor_set *set;
   uint8_t *start;
   size_t size;
   bool cleaned;
};

/* Clean a CPU write to descriptor-set memory (see
 * hk_descriptor_pool::cpu_cached). Returns true if a cache clean was issued
 * and the caller must complete it with util_post_flush_fence() on this PE. */
static inline bool
hk_descriptor_set_publish(const struct hk_descriptor_set *set, void *data,
                          size_t size)
{
   if (set->cpu_cached && size > 0) {
      util_flush_range_no_fence(data, size);
      return true;
   }
   return false;
}

static inline void
hk_desc_publish_batch_flush(struct hk_desc_publish_batch *batch)
{
   if (batch->size > 0) {
      util_flush_range_no_fence(batch->start, batch->size);
      batch->size = 0;
      batch->cleaned = true;
   }
}

/* Complete any pending cache cleans on the writing PE before the descriptors
 * become visible to the GPU or to another thread via update_seq. On AArch64 a
 * DSB only guarantees completion of DC CVAC executed by the same PE, so the
 * fence belongs at descriptor publication rather than at queue submission. */
static inline void
hk_desc_publish_batch_finish(struct hk_desc_publish_batch *batch)
{
   hk_desc_publish_batch_flush(batch);
   if (batch->cleaned) {
      util_post_flush_fence();
      batch->cleaned = false;
   }
}

/* Bump set's update_seq once its writes are cleaned and fenced, so a reader
 * that sees the new value finds the descriptors visible to the GPU. The batch
 * holds at most one set's span; another set's span stays batched. */
static inline void
hk_desc_publish_batch_bump(struct hk_desc_publish_batch *batch,
                           struct hk_descriptor_set *set)
{
   if (batch->set == set)
      hk_desc_publish_batch_flush(batch);
   if (batch->cleaned) {
      util_post_flush_fence();
      batch->cleaned = false;
   }
   p_atomic_inc(&set->update_seq);
}

/* Coalesce CPU-cached writes within the same descriptor set when the next
 * write falls on the same or immediately adjacent 64-byte cache line
 * (ptr <= ALIGN_POT(batch_end, 64)), which cleans the exact union of cache
 * lines without redundant per-write flushes. Larger gaps flush the prior span
 * immediately to avoid cleaning untouched cache lines. */
static inline void
hk_desc_publish_batch_add(struct hk_desc_publish_batch *batch,
                          const struct hk_descriptor_set *set, void *data,
                          size_t size)
{
   if (!set->cpu_cached || size == 0)
      return;

   uint8_t *ptr = data;
   if (batch->size == 0) {
      batch->set = set;
      batch->start = ptr;
      batch->size = size;
   } else if (batch->set == set &&
              (uintptr_t)ptr >= (uintptr_t)batch->start &&
              (uintptr_t)ptr <= ALIGN_POT((uintptr_t)(batch->start + batch->size), 64)) {
      const uintptr_t new_end = (uintptr_t)ptr + size;
      const uintptr_t cur_end = (uintptr_t)(batch->start + batch->size);
      if (new_end > cur_end)
         batch->size = new_end - (uintptr_t)batch->start;
   } else {
      util_flush_range_no_fence(batch->start, batch->size);
      batch->cleaned = true;
      batch->set = set;
      batch->start = ptr;
      batch->size = size;
   }
}

static void
write_desc(struct hk_descriptor_set *set, uint32_t binding, uint32_t elem,
           const void *desc_data, size_t desc_size,
           struct hk_desc_publish_batch *batch)
{
   uint32_t dst_size;
   void *dst = desc_ubo_data(set, binding, elem, &dst_size);
   if (desc_size == 0 || desc_size > dst_size)
      return;

   memcpy(dst, desc_data, desc_size);
   if (batch)
      hk_desc_publish_batch_add(batch, set, dst, desc_size);
}

/*
 * An acceleration structure descriptor is just its BVH address; the software
 * traversal walks it with global loads.  A null handle writes zero, which the
 * traversal treats as an empty structure.
 */
static VkFilter
hk_scaled_view_filter(VkDescriptorType descriptor_type,
                      const struct hk_descriptor_set_binding_layout *binding_layout,
                      uint32_t elem, const VkDescriptorImageInfo *info)
{
   if (descriptor_type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return VK_FILTER_NEAREST;

   const struct hk_sampler *sampler =
      binding_layout->immutable_samplers
         ? (elem < binding_layout->array_size
               ? binding_layout->immutable_samplers[elem]
               : NULL)
         : (info && info->sampler ? hk_sampler_from_handle(info->sampler)
                                  : NULL);
   if (sampler == NULL)
      return VK_FILTER_NEAREST;

   return (sampler->mag_filter == VK_FILTER_LINEAR ||
           sampler->min_filter == VK_FILTER_LINEAR)
             ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

static inline uint64_t
get_accel_struct_addr(VkAccelerationStructureKHR _accel_struct)
{
   VK_FROM_HANDLE(vk_acceleration_structure, accel_struct, _accel_struct);
   uint64_t addr =
      accel_struct ? vk_acceleration_structure_get_va(accel_struct) : 0;
   if (accel_struct && addr) {
      struct hk_device *dev = container_of(accel_struct->base.device,
                                             struct hk_device, vk);
      if (dev->m5_native_as)
         addr = addr <= UINT64_MAX - 1023 ? ALIGN_POT(addr, UINT64_C(1024)) : 0;
   }
   return addr;
}

static void
write_accel_struct_desc(struct hk_descriptor_set *set,
                        VkAccelerationStructureKHR _accel_struct,
                        uint32_t binding, uint32_t elem,
                        struct hk_desc_publish_batch *batch)
{
   const uint64_t addr = get_accel_struct_addr(_accel_struct);
   write_desc(set, binding, elem, &addr, sizeof(addr), batch);
}

static void
write_accel_struct_desc_array(struct hk_descriptor_set *set, const void *data,
                              size_t data_stride, uint32_t binding,
                              uint32_t first_elem, uint32_t count,
                              struct hk_desc_publish_batch *batch)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const uint32_t stride = set->layout->binding[binding].stride;
   if (stride == 0)
      return;
   if (stride != sizeof(uint64_t)) {
      for (uint32_t i = 0; i < count; ++i) {
         if (i > UINT32_MAX - first_elem)
            break;
         const VkAccelerationStructureKHR *accel_struct =
            (const void *)((const uint8_t *)data + i * data_stride);
         write_accel_struct_desc(set, *accel_struct, binding, first_elem + i,
                                 batch);
      }
      return;
   }

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);
   const uint32_t write_count = MIN2(count, available / sizeof(uint64_t));
   if (write_count == 0)
      return;

   for (uint32_t i = 0; i < write_count; ++i) {
      const VkAccelerationStructureKHR *accel_struct =
         (const void *)((const uint8_t *)data + i * data_stride);
      const uint64_t addr = get_accel_struct_addr(*accel_struct);
      memcpy(dst + (size_t)i * sizeof(addr), &addr, sizeof(addr));
   }
   if (batch)
      hk_desc_publish_batch_add(batch, set, dst,
                                (size_t)write_count * sizeof(uint64_t));
}

/* Select the existing heap entry for zero bias, avoiding an extra allocation. */
static uint16_t
unbiased_sampler_index(const struct hk_sampler *sampler, unsigned plane)
{
   const struct hk_rc_sampler *hw = sampler->planes[plane].unbiased;
   return hw ? hw->index : sampler->planes[plane].hw->index;
}

static void
write_g17p_sampler_bias(struct hk_sampled_image_descriptor_sw *sw,
                       const struct hk_sampler *sampler, unsigned plane)
{
   sw->g17p.lod_bias = sampler->mip_lod_bias;
   sw->g17p.unbiased_sampler_index = unbiased_sampler_index(sampler, plane);
   sw->g17p.unbiased_clamp_0_sampler_index =
      sampler->has_border ? unbiased_sampler_index(sampler, 1) : 0;
}

/* The G17P descriptor of a single-plane view, optionally with a single-plane
 * sampler without a custom border: exactly the bytes the general path below
 * writes for that case, built directly instead of through its three-plane
 * staging.  Returns false for every other case. */
/* A custom border follows the view's component mapping. An image without its
 * sampler has no use for its border words, so its first one carries the mapping
 * for the shader: three bits per channel, 0-3 for a source channel, 4 for zero,
 * 5 for one, and the top bit to say it is there. */
static inline uint32_t
hk_border_swizzle_word(const struct hk_image_view *view)
{
   return hk_image_view_border_swizzle_word(view);
}

static inline bool
hk_descriptor_type_is_image(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
          type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
}

static inline void
hk_descriptor_set_note_vs_image(struct hk_descriptor_set *set, uint32_t binding,
                                const struct vk_image *vk_img)
{
   if (!vk_img || !set->layout || binding >= set->layout->binding_count)
      return;
   if (!(set->layout->binding[binding].stage_flags & VK_SHADER_STAGE_VERTEX_BIT))
      return;
   const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if ((vk_img->create_flags & unsafe_flags) || vk_img->external_handle_types ||
       vk_img->tiling == VK_IMAGE_TILING_LINEAR || image->swapchain_memory ||
       image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes)) {
      __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_RELAXED);
      return;
   }
   uint64_t bloom = 0;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      if (!image->planes[p].addr) {
         __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_RELAXED);
         return;
      }
      bloom |= hk_sync_image_bloom(image->planes[p].addr);
   }
   if (bloom)
      __atomic_fetch_or(&set->vs_img_bloom, bloom, __ATOMIC_RELAXED);
}

/* hk_descriptor_set_note_vs_image() for each image an array write names. */
static void
hk_descriptor_set_note_vs_image_infos(struct hk_descriptor_set *set,
                                      uint32_t binding, const void *data,
                                      size_t data_stride, uint32_t count,
                                      VkDescriptorType descriptor_type)
{
   if (!data || !set->layout || binding >= set->layout->binding_count ||
       descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       !(set->layout->binding[binding].stage_flags & VK_SHADER_STAGE_VERTEX_BIT))
      return;

   for (uint32_t i = 0; i < count; ++i) {
      const VkDescriptorImageInfo *info =
         (const void *)((const uint8_t *)data + i * data_stride);
      if (info->imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_image_view, view, info->imageView);
         hk_descriptor_set_note_vs_image(set, binding, view->vk.image);
      }
   }
}

static inline uint16_t
hk_sampler_index_encode(bool native_sampler_indices, uint16_t heap_index)
{
   return heap_index + (native_sampler_indices ? 0 : 28);
}

static inline bool
write_sampled_image_view_desc_agx3_single(
   unsigned generation, bool native_sampler_indices,
   bool border_swizzle_from_image,
   struct hk_sampler *const *immutable_samplers, uint32_t immutable_count,
   const VkDescriptorImageInfo *info, uint32_t elem,
   VkDescriptorType descriptor_type,
   const struct hk_native_texture_descriptor *null_tex,
   void *dst, uint32_t dst_size, size_t *written_out)
{
   static_assert(sizeof(struct hk_sampled_image_descriptor) ==
                    HK_TEXTURE_DESCRIPTOR_AGX3_SIZE +
                       sizeof(struct hk_sampled_image_descriptor_sw),
                 "AGX3 sampled descriptor is texture then software words");

   const bool gen9 = (generation == 9);
   const bool agx3 = hk_descriptor_generation_is_agx3(generation);

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       (!info && descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
      if (!null_tex || (!info && !immutable_samplers))
         return false;

      const struct hk_sampler *sampler =
         immutable_samplers
            ? (elem < immutable_count ? immutable_samplers[elem] : NULL)
            : hk_sampler_from_handle(info->sampler);
      if (!sampler || sampler->has_border || sampler->plane_count != 1 ||
          !sampler->planes[0].hw || sampler->planes[0].hw->index >= (1 << 12))
         return false;

      if (sizeof(struct hk_sampled_image_descriptor) > dst_size) {
         *written_out = 0;
         return true;
      }

      struct hk_sampled_image_descriptor desc = {
         .tex = *null_tex,
         .sw =
            {
               .sampler_index = hk_sampler_index_encode(
                  native_sampler_indices, sampler->planes[0].hw->index),
               .clamp_0_sampler_index_or_negative = -1,
               .lod_bias_fp16 = sampler->lod_bias_fp16,
            },
      };
      write_g17p_sampler_bias(&desc.sw, sampler, 0);
      memcpy(dst, &desc, sizeof(desc));
      *written_out = sizeof(desc);
      return true;
   }

   if (!info || info->imageView == VK_NULL_HANDLE)
      return false;

   VK_FROM_HANDLE(hk_image_view, view, info->imageView);
   if (view->plane_count != 1 || (gen9 && view->g17p_uscaled_normalized))
      return false;

   const struct hk_sampler *sampler = NULL;
   if (descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      sampler = immutable_samplers
                   ? (elem < immutable_count ? immutable_samplers[elem] : NULL)
                   : hk_sampler_from_handle(info->sampler);
      if (!sampler || sampler->has_border || sampler->plane_count != 1 ||
          !sampler->planes[0].hw || sampler->planes[0].hw->index >= (1 << 12))
         return false;
   }

   if (sizeof(struct hk_sampled_image_descriptor) > dst_size) {
      *written_out = 0;
      return true;
   }

   const bool ia = descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
   struct hk_sampled_image_descriptor desc = {
      .tex = ia ? view->planes[0].ia : view->planes[0].sampled,
      .sw =
         {
            .sampler_index =
               sampler
                  ? hk_sampler_index_encode(native_sampler_indices,
                                            sampler->planes[0].hw->index)
                  : (agx3 ? hk_sampler_index_encode(native_sampler_indices, 0)
                          : 0),
            .clamp_0_sampler_index_or_negative = (sampler || agx3) ? -1 : 0,
            .lod_bias_fp16 = sampler ? sampler->lod_bias_fp16 : 0,
            .min_lod_fp16 = view->sampled_min_lod_fp16,
            .min_lod_uint16 = view->sampled_min_lod_uint16,
            .scaled_conversion = gen9 ? view->g17p_scaled_conversion : 0,
            .sampled_heap_index = ia ? view->planes[0].input_heap_index
                                     : view->planes[0].sampled_heap_index,
         },
   };
   if (sampler)
      write_g17p_sampler_bias(&desc.sw, sampler, 0);
   else if (gen9 || border_swizzle_from_image)
      desc.sw.border[0] = hk_border_swizzle_word(view);

   memcpy(dst, &desc, sizeof(desc));
   *written_out = sizeof(desc);
   return true;
}

static size_t
write_sampled_image_view_desc_general(
   const struct hk_descriptor_set_layout *layout,
   const struct hk_descriptor_set_binding_layout *binding_layout,
   unsigned generation, struct hk_sampled_image_descriptor_layout native,
   unsigned tex_size, bool direct_copy, const VkDescriptorImageInfo *const info,
   uint32_t elem, VkDescriptorType descriptor_type, void *dst,
   uint32_t dst_size)
{
   struct hk_sampled_image_descriptor desc[3] = {};

   /* "Zero" initialize.  The null texture word is filled below, only for
    * the planes that are written out without an image view's word. */
   for (unsigned i = 0; i < 3; ++i) {
      /* AGX3 native entry zero is the reserved robust sampler. Chips without
       * native sampler indices retain their biased software index. A zero clamp
       * companion means custom border present; -1 is the no-border sentinel. */
      if (hk_descriptor_generation_is_agx3(generation)) {
         desc[i].sw.sampler_index = hk_sampler_descriptor_index(layout, 0);
         desc[i].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   uint8_t plane_count = 1;
   /* Planes [0, view_planes) carry the image view's texture word. */
   uint8_t view_planes = 0;
   bool ia = (descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);

   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
       info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);

      if (view->plane_count > 0 &&
          view->plane_count <= MIN2(ARRAY_SIZE(desc), ARRAY_SIZE(view->planes))) {
         plane_count = view->plane_count;
         view_planes = view->plane_count;
         for (uint8_t plane = 0; plane < plane_count; plane++) {
            desc[plane].tex =
               ia ? view->planes[plane].ia : view->planes[plane].sampled;
            desc[plane].sw.sampled_heap_index = ia ?
               view->planes[plane].input_heap_index :
               view->planes[plane].sampled_heap_index;

            desc[plane].sw.min_lod_fp16 = view->sampled_min_lod_fp16;
            desc[plane].sw.min_lod_uint16 = view->sampled_min_lod_uint16;
            if ((generation == 9 || layout->border_swizzle_from_image) &&
                descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
               desc[plane].sw.border[0] = hk_border_swizzle_word(view);
            const enum pipe_format logical = hk_format_to_pipe_format(view->vk.format);
            const enum pipe_format integer = hk_scaled_texture_format(logical);
            if (generation == 9 && integer != PIPE_FORMAT_NONE)
               desc[plane].sw.scaled_conversion =
                  util_format_is_pure_sint(integer) ? 1 : 2;
            /* Pure tests, cheapest first: almost no format is USCALED. */
            if (generation == 9 &&
                hk_uscaled_normalized_format(logical) != PIPE_FORMAT_NONE &&
                view->planes[plane].filterable_valid &&
                hk_scaled_view_filter(descriptor_type, binding_layout, elem,
                                      info) == VK_FILTER_LINEAR) {
               desc[plane].tex = view->planes[plane].sampled_filterable;
               desc[plane].sw.sampled_heap_index =
                  view->planes[plane].filterable_heap_index;
               const struct util_format_description *fmt =
                  util_format_description(logical);
               const VkComponentSwizzle sw[4] = {
                  view->vk.swizzle.r, view->vk.swizzle.g,
                  view->vk.swizzle.b, view->vk.swizzle.a};
               uint16_t kind = 3 | ((fmt->channel[0].size == 16) << 2) |
                                   ((fmt->channel[0].size == 10) << 7);
               for (unsigned c = 0; c < 4; ++c) {
                  unsigned comp = sw[c] == VK_COMPONENT_SWIZZLE_IDENTITY ? c :
                     sw[c] >= VK_COMPONENT_SWIZZLE_R ? sw[c] - VK_COMPONENT_SWIZZLE_R : 4;
                  if (comp < 4 && fmt->swizzle[comp] < PIPE_SWIZZLE_0) {
                     kind |= BITFIELD_BIT(3 + c);
                     if (fmt->channel[fmt->swizzle[comp]].size == 2)
                        kind |= BITFIELD_BIT(8 + c);
                  }
               }
               desc[plane].sw.scaled_conversion = kind;
            }
            /* The normalized descriptor path -- sample a UNORM view and rescale
             * per channel in the shader -- returned the wrong texel for every
             * scaled format it was measured against, so scaled sampling uses the
             * integer descriptor set above. */
         }
      }
   }

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      struct hk_sampler *sampler = NULL;
      if (binding_layout->immutable_samplers) {
         if (elem < binding_layout->array_size)
            sampler = binding_layout->immutable_samplers[elem];
      } else if (info) {
         sampler = hk_sampler_from_handle(info->sampler);
      }

      const bool sampler_planes_valid =
         sampler && sampler->plane_count > 0 &&
         sampler->plane_count <= ARRAY_SIZE(sampler->planes) &&
         (!sampler->has_border ||
          (plane_count == 1 && sampler->plane_count == 2 &&
           sampler->planes[1].hw != NULL &&
           sampler->planes[1].hw->index < (1 << 12)));

      if (sampler_planes_valid) {
         if (!sampler->has_border)
            plane_count = MAX2(plane_count, sampler->plane_count);

         /* A null converted image and a standalone sampler each have a single
          * output record in vkGetDescriptorEXT, even with two filter modes.
          * Any converted sample of the null image stops at its first plane.
          */
         if (view_planes == 0 && sampler->vk.ycbcr_conversion &&
             native.stride > 0)
            plane_count =
               MIN2(plane_count, binding_layout->stride / native.stride);

         bool hw_valid = true;
         for (uint8_t plane = 0; plane < plane_count; plane++) {
            /* We need to replicate the last sampler plane out to all image
             * planes due to sampler table entry limitations. See
             * hk_CreateSampler in hk_sampler.c for more details.
             */
            uint8_t sampler_plane = MIN2(plane, sampler->plane_count - 1);
            if (!sampler->planes[sampler_plane].hw ||
                sampler->planes[sampler_plane].hw->index >= (1 << 12)) {
               hw_valid = false;
               continue;
            }

            /* Publish the device's sampler-index ABI, including every replicated
             * image plane. G17P consumes the native heap index directly. */
            desc[plane].sw.sampler_index = hk_sampler_descriptor_index(
               layout, sampler->planes[sampler_plane].hw->index);
            if (generation == 9 || generation == 10)
               write_g17p_sampler_bias(&desc[plane].sw, sampler, sampler_plane);
            else
               desc[plane].sw.sampler = sampler->planes[sampler_plane].hw->key;
            desc[plane].sw.lod_bias_fp16 = sampler->lod_bias_fp16;
            desc[plane].sw.clamp_0_sampler_index_or_negative = -1;
         }

         if (hw_valid && sampler->has_border) {
            desc[0].sw.clamp_0_sampler_index_or_negative =
               hk_sampler_descriptor_index(layout,
                                           sampler->planes[1].hw->index) |
               (sampler->border_is_int ? HK_BORDER_IS_INT_BIT : 0);

            assert(desc[0].sw.clamp_0_sampler_index_or_negative >= 0 &&
                   "we have a border colour");

            static_assert(sizeof(desc[0].sw.border) ==
                             sizeof(sampler->custom_border),
                          "fixed format");

            memcpy(desc[0].sw.border, sampler->custom_border.uint32,
                   sizeof(sampler->custom_border));

            if ((generation == 9 || layout->border_swizzle_from_image) &&
                descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                info && info->imageView != VK_NULL_HANDLE) {
               VK_FROM_HANDLE(hk_image_view, view, info->imageView);
               const uint32_t word = hk_border_swizzle_word(view);

               for (unsigned c = 0; c < 4; ++c) {
                  const unsigned code = (word >> (3 * c)) & 7;
                  desc[0].sw.border[c] =
                     code < 4
                        ? sampler->custom_border.uint32[code]
                        : code == 4 ? 0
                        : sampler->border_is_int ? 1 : fui(1.0f);
               }
            }
         }
      }
   }

   if (plane_count == 0 || plane_count > ARRAY_SIZE(desc))
      return 0;

   const size_t desc_size = (size_t)native.stride * plane_count;
   if (desc_size == 0 || desc_size > dst_size)
      return 0;

   for (unsigned plane = view_planes; plane < plane_count; ++plane)
      hk_set_null_native_texture(generation, &desc[plane].tex);

   /* When the semantic struct already matches the native layout, publish it
    * with one bulk copy. This avoids the intermediate packed array while
    * preserving the existing whole-descriptor destination copy. In particular,
    * do not split mapped descriptor BO writes into separate texture/tail copies.
    */
   if (direct_copy) {
      memcpy(dst, desc, desc_size);
      return desc_size;
   }

   /* Only the written planes are read, so only they need zeroing. */
   uint8_t packed[3 * HK_MAX_DESCRIPTOR_SIZE];
   if (desc_size > sizeof(packed))
      return 0;
   memset(packed, 0, desc_size);
   for (unsigned plane = 0; plane < plane_count; ++plane) {
      uint8_t *plane_dst = packed + plane * native.stride;
      memcpy(plane_dst + native.texture, &desc[plane].tex, tex_size);
      memcpy(plane_dst + native.sampler, &desc[plane].sw, sizeof(desc[plane].sw));
   }
   memcpy(dst, packed, desc_size);
   return desc_size;
}

static void
write_sampled_image_view_desc_array(struct hk_descriptor_set *set,
                                    const void *data, size_t data_stride,
                                    uint32_t binding, uint32_t first_elem,
                                    uint32_t count,
                                    VkDescriptorType descriptor_type,
                                    struct hk_desc_publish_batch *batch)
{
   if (count == 0 || !set->layout || binding >= set->layout->binding_count)
      return;

   hk_descriptor_set_note_vs_image_infos(set, binding, data, data_stride, count,
                                         descriptor_type);

   const struct hk_descriptor_set_layout *layout = set->layout;
   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];
   const unsigned generation = layout->descriptor_generation;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const uint32_t stride = binding_layout->stride;
   if (stride == 0)
      return;

   static_assert(sizeof(struct hk_sampled_image_descriptor) ==
                    sizeof(struct hk_native_texture_descriptor) +
                       sizeof(struct hk_sampled_image_descriptor_sw),
                 "sampled descriptor has no holes");
   const bool direct_copy =
      native.texture == offsetof(struct hk_sampled_image_descriptor, tex) &&
      native.sampler == offsetof(struct hk_sampled_image_descriptor, sw) &&
      native.stride == sizeof(struct hk_sampled_image_descriptor);

   const bool agx3_fast = (generation == 9 || generation == 10);
   struct hk_native_texture_descriptor null_tex;
   bool has_null_tex = false;
   if (agx3_fast && (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER || !data))
      has_null_tex = hk_set_null_native_texture(generation, &null_tex);

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);
   uint8_t *span_start = NULL;
   size_t span_size = 0;

   for (uint32_t i = 0; i < count; ++i) {
      if (available == 0 || i > UINT32_MAX - first_elem)
         break;

      const VkDescriptorImageInfo *info =
         data ? (const void *)((const uint8_t *)data + i * data_stride) : NULL;
      const uint32_t elem = first_elem + i;
      size_t written = 0;

      if (!agx3_fast ||
          !write_sampled_image_view_desc_agx3_single(
             generation, layout->native_sampler_indices,
             layout->border_swizzle_from_image,
             binding_layout->immutable_samplers, binding_layout->array_size,
             info, elem, descriptor_type,
             has_null_tex ? &null_tex : NULL, dst, available, &written)) {
         written = write_sampled_image_view_desc_general(
            layout, binding_layout, generation, native, tex_size, direct_copy,
            info, elem, descriptor_type, dst, available);
      }

      if (batch && written > 0) {
         if (span_size == 0) {
            span_start = dst;
            span_size = written;
         } else if (span_start + span_size == dst) {
            span_size += written;
         } else {
            hk_desc_publish_batch_add(batch, set, span_start, span_size);
            span_start = dst;
            span_size = written;
         }
      }

      dst += stride;
      available = available >= stride ? available - stride : 0;
   }

   if (batch && span_size > 0)
      hk_desc_publish_batch_add(batch, set, span_start, span_size);
}

struct hk_storage_desc_layout_info {
   unsigned generation;
   struct hk_storage_image_descriptor_layout native;
   unsigned tex_size;
   unsigned pbe_size;
   uint32_t stride;
   uint32_t write_size;
   bool native_pbe_hw;
   bool native_pbe;
   bool is_agx3;
   bool full_agx3_record;
};

static inline size_t
write_storage_image_view_desc_one(
   const struct hk_storage_desc_layout_info *ctx,
   const VkDescriptorImageInfo *const info, void *dst, uint32_t dst_size)
{
   const uint32_t write_size = ctx->write_size;
   if (write_size > dst_size)
      return 0;

   const struct hk_image_view *view =
      (info && info->imageView != VK_NULL_HANDLE)
         ? hk_image_view_from_handle(info->imageView)
         : NULL;

   bool supported = false;
   bool texture_supported = false;
   if (view && view->plane_count == 1) {
      /* Gate on what the PBE packer accepts (storage_pbe_valid carries every
       * real constraint) plus the shape limits of this fallback; any
       * uncompressed channel layout packs. */
      /* Layered views carry the native array PBE that PACK_IMGWIR-staged
       * writes address (1D and 2D arrays, and cubes, which storage packs as
       * 2D arrays), and 3D views the native 3D PBE. */
      const bool native_basic =
         ctx->native_pbe_hw &&
         view->vk.image != NULL &&
         view->planes[0].storage_pbe_valid;
      supported = ctx->native_pbe || native_basic;
      /* A readable native texture does not require a writable PBE. In
       * particular, linear and multisampled storage views have a valid
       * texture descriptor even when the native PBE packer cannot represent
       * their layout.
       * Keep imageLoad/imageSize bound to that view instead of replacing
       * both halves with a null descriptor because stores are unsupported.
       */
      texture_supported = supported || ctx->is_agx3;
   }

   /* The M5 store window record; zero (the native store) unless the view's
    * PBE is a store window. */
   static_assert(sizeof(((struct hk_image_view *)0)->planes[0].storage_window) ==
                    HK_M5_STORE_WINDOW_SIZE,
                 "store window record");

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE];
   if (ctx->full_agx3_record) {
      /* Every byte of the 96-byte AGX3 storage record is written below, so
       * avoid zero-initializing the stack buffer or staging through an
       * intermediate hk_storage_image_descriptor copy. */
      static_assert(AGX_G17P_STORAGE_HEAP_INDEX_OFFSET == 64 &&
                       AGX_G17P_IMAGE_ATOMIC_SW_OFFSET == 72 &&
                       HK_M5_STORE_WINDOW_OFFSET == 80 &&
                       HK_M5_STORE_WINDOW_SIZE == 16 &&
                       HK_MAX_DESCRIPTOR_SIZE == 96,
                    "full AGX3 storage image record layout");

      if (texture_supported) {
         memcpy(packed, &view->planes[0].ro_storage, 32);
         const uint64_t heap_idx = view->planes[0].storage_heap_index;
         memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_idx,
                sizeof(heap_idx));
      } else {
         struct hk_native_texture_descriptor null_tex = {};
         hk_set_null_native_texture(ctx->generation, &null_tex);
         memcpy(packed, &null_tex, 32);
         memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0,
                sizeof(uint64_t));
      }

      if (supported) {
         memcpy(packed + 32, &view->planes[0].storage, 32);
         memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET,
                &view->planes[0].storage_atomic_sw,
                sizeof(view->planes[0].storage_atomic_sw));
         memcpy(packed + HK_M5_STORE_WINDOW_OFFSET,
                view->planes[0].storage_window, HK_M5_STORE_WINDOW_SIZE);
      } else {
         struct hk_native_pbe_descriptor null_pbe = {};
         hk_set_null_native_pbe(ctx->generation, &null_pbe);
         memcpy(packed + 32, &null_pbe, 32);
         memset(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, 0,
                sizeof(uint64_t) + HK_M5_STORE_WINDOW_SIZE);
      }

      memcpy(dst, packed, HK_MAX_DESCRIPTOR_SIZE);
      return HK_MAX_DESCRIPTOR_SIZE;
   }

   memset(packed, 0, write_size);
   if (texture_supported) {
      memcpy(packed + ctx->native.texture, &view->planes[0].ro_storage,
             ctx->tex_size);
      if (ctx->stride >= AGX_G17P_STORAGE_HEAP_INDEX_OFFSET + sizeof(uint64_t))
         memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET,
                &view->planes[0].storage_heap_index,
                sizeof(view->planes[0].storage_heap_index));
   } else {
      struct hk_native_texture_descriptor null_tex = {};
      hk_set_null_native_texture(ctx->generation, &null_tex);
      memcpy(packed + ctx->native.texture, &null_tex, ctx->tex_size);
   }

   if (supported) {
      memcpy(packed + ctx->native.pbe, &view->planes[0].storage, ctx->pbe_size);
      if (ctx->stride >=
          AGX_G17P_IMAGE_ATOMIC_SW_OFFSET +
             sizeof(view->planes[0].storage_atomic_sw))
         memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET,
                &view->planes[0].storage_atomic_sw,
                sizeof(view->planes[0].storage_atomic_sw));
      if (ctx->stride >= HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
         memcpy(packed + HK_M5_STORE_WINDOW_OFFSET,
                view->planes[0].storage_window, HK_M5_STORE_WINDOW_SIZE);
   } else {
      struct hk_native_pbe_descriptor null_pbe = {};
      hk_set_null_native_pbe(ctx->generation, &null_pbe);
      memcpy(packed + ctx->native.pbe, &null_pbe, ctx->pbe_size);
   }

   /* A descriptor buffer stride (128) exceeds the record; the caller zeroed
    * the rest (hk_GetDescriptorEXT()). */
   memcpy(dst, packed, write_size);
   return write_size;
}

static void
write_storage_image_view_desc_array(struct hk_descriptor_set *set,
                                    const void *data, size_t data_stride,
                                    uint32_t binding, uint32_t first_elem,
                                    uint32_t count,
                                    struct hk_desc_publish_batch *batch)
{
   if (count == 0 || !set->layout || binding >= set->layout->binding_count)
      return;

   hk_descriptor_set_note_vs_image_infos(set, binding, data, data_stride, count,
                                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

   const uint32_t stride = set->layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   if (write_size == 0)
      return;

   const unsigned generation = set->layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const unsigned pbe_size = hk_pbe_descriptor_size(generation);
   const struct hk_storage_desc_layout_info ctx = {
      .generation = generation,
      .native = native,
      .tex_size = tex_size,
      .pbe_size = pbe_size,
      .stride = stride,
      .write_size = write_size,
      .native_pbe_hw = hk_native_pbe_hardware_supported(generation),
      .native_pbe = hk_native_pbe_supported(generation),
      .is_agx3 = hk_descriptor_generation_is_agx3(generation),
      .full_agx3_record =
         write_size == HK_MAX_DESCRIPTOR_SIZE &&
         stride >= HK_MAX_DESCRIPTOR_SIZE &&
         native.texture == 0 && tex_size == 32 &&
         native.pbe == 32 && pbe_size == 32,
   };

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);

   if (write_size == stride) {
      const uint32_t write_count = MIN2(count, available / stride);
      if (write_count == 0)
         return;

      for (uint32_t i = 0; i < write_count; ++i) {
         const VkDescriptorImageInfo *info =
            data ? (const void *)((const uint8_t *)data + i * data_stride)
                 : NULL;
         write_storage_image_view_desc_one(
            &ctx, info, dst + (size_t)i * stride, write_size);
      }
      if (batch)
         hk_desc_publish_batch_add(batch, set, dst,
                                   (size_t)write_count * stride);
      return;
   }

   for (uint32_t i = 0; i < count; ++i) {
      if (available < write_size)
         break;

      const VkDescriptorImageInfo *info =
         data ? (const void *)((const uint8_t *)data + i * data_stride) : NULL;
      const size_t written =
         write_storage_image_view_desc_one(&ctx, info, dst, available);
      if (batch && written > 0)
         hk_desc_publish_batch_add(batch, set, dst, written);

      dst += stride;
      available = available >= stride ? available - stride : 0;
   }
}

static struct hk_buffer_address
get_buffer_address(const VkDescriptorBufferInfo *const info, bool read_only)
{
   if (!info)
      return (struct hk_buffer_address){.base_addr = AGX_ZERO_PAGE_ADDRESS};

   VK_FROM_HANDLE(hk_buffer, buffer, info->buffer);
   if (!buffer || info->range == 0 || info->offset >= buffer->vk.size)
      return (struct hk_buffer_address){.base_addr = AGX_ZERO_PAGE_ADDRESS};

   const uint64_t avail = buffer->vk.size - info->offset;
   const uint64_t range =
      info->range == VK_WHOLE_SIZE ? avail : MIN2(info->range, avail);
   const struct hk_addr_range addr_range =
      hk_buffer_addr_range(buffer, info->offset, range, read_only);
   const uint32_t clamped_size =
      (uint32_t)MIN2(addr_range.range, (uint64_t)UINT32_MAX);

   /* G17P and M5 lower storage buffers through this word. Elsewhere the word
    * is the address format's byte offset and must stay zero. */
   uint32_t sparse_map_page = 0;
   if (!read_only && buffer->sparse_map &&
       agx_chip_g17p_or_m5(
          ((const struct hk_device *)buffer->vk.base.device)->dev.chip)) {
      const uint64_t map_addr = hk_buffer_sparse_map_addr(buffer);
      assert((map_addr % AIL_PAGESIZE) == 0);
      if ((map_addr / AIL_PAGESIZE) <= UINT32_MAX)
         sparse_map_page = (uint32_t)(map_addr / AIL_PAGESIZE);
   }

   return (struct hk_buffer_address){
      .base_addr = addr_range.addr,
      .size = clamped_size,
      .sparse_map_page = sparse_map_page,
   };
}

static bool
ordinary_storage_binding(const struct hk_descriptor_set *set, uint32_t binding)
{
   if (!set || !set->layout || !set->storage_backings ||
       binding >= set->layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   return b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && !b->flags &&
          b->array_size == 1 && b->stride == sizeof(struct hk_buffer_address);
}

bool
hk_descriptor_set_storage_backing(const struct hk_descriptor_set *set,
                                  uint32_t binding, struct hk_storage_backing *backing)
{
   if (!backing || !ordinary_storage_binding(set, binding))
      return false;
   if (!set->storage_backings[binding].handle)
      return false;

   *backing = set->storage_backings[binding];
   return true;
}

static void
write_buffer_desc(struct hk_descriptor_set *set,
                  const VkDescriptorBufferInfo *const info, uint32_t binding,
                  uint32_t elem, bool read_only,
                  struct hk_desc_publish_batch *batch)
{
   if (!info || !set->layout || binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   const struct hk_buffer_address desc = get_buffer_address(info, read_only);
   if (elem >= binding_layout->array_size) {
      hk_invalidate_storage_backings(set);
   } else if (ordinary_storage_binding(set, binding) && elem == 0) {
      VK_FROM_HANDLE(hk_buffer, buffer, info->buffer);
      struct hk_storage_backing *backing = &set->storage_backings[binding];
      *backing = (struct hk_storage_backing){0};
      if (!read_only && buffer && desc.size > 0 &&
          buffer->storage_backing_handle &&
          info->offset <= UINT64_MAX - buffer->storage_backing_offset) {
         *backing = (struct hk_storage_backing){
            .address = desc.base_addr,
            .offset = buffer->storage_backing_offset + info->offset,
            .size = desc.size,
            .handle = buffer->storage_backing_handle,
         };
      }
   }

   /* A null descriptor in a mutable slot reads as null through any type, so it
    * must not keep the previous descriptor's heap index past the buffer
    * record. All zero is the null of every type on AGX3. */
   const uint32_t stride = binding_layout->stride;
   if (info->buffer == VK_NULL_HANDLE && stride > sizeof(desc) &&
       hk_descriptor_generation_is_agx3(set->layout->descriptor_generation)) {
      uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
      memcpy(packed, &desc, sizeof(desc));
      write_desc(set, binding, elem, packed, MIN2(stride, sizeof(packed)),
                 batch);
      return;
   }

   write_desc(set, binding, elem, &desc, sizeof(desc), batch);
}

/* Publish consecutive buffer records with one cache-clean operation. Mutable
 * bindings with larger strides keep per-record publication so cleans stay
 * scoped to the written bytes. All batching state stays local to this call.
 */
static void
write_buffer_desc_array(struct hk_descriptor_set *set, const void *data,
                        size_t data_stride, uint32_t binding,
                        uint32_t first_elem, uint32_t count, bool read_only,
                        struct hk_desc_publish_batch *batch)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   if (count == 1) {
      write_buffer_desc(set, data, binding, first_elem, read_only, batch);
      return;
   }

   hk_invalidate_storage_backings(set);
   const uint32_t stride = set->layout->binding[binding].stride;
   if (stride == 0)
      return;
   if (stride != sizeof(struct hk_buffer_address)) {
      for (uint32_t i = 0; i < count; ++i) {
         if (i > UINT32_MAX - first_elem)
            break;
         const VkDescriptorBufferInfo *info =
            (const void *)((const uint8_t *)data + i * data_stride);
         write_buffer_desc(set, info, binding, first_elem + i, read_only,
                           batch);
      }
      return;
   }

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);
   const uint32_t write_count =
      MIN2(count, available / sizeof(struct hk_buffer_address));
   if (write_count == 0)
      return;

   for (uint32_t i = 0; i < write_count; ++i) {
      const VkDescriptorBufferInfo *info =
         (const void *)((const uint8_t *)data + i * data_stride);
      const struct hk_buffer_address desc = get_buffer_address(info, read_only);
      memcpy(dst + (size_t)i * sizeof(desc), &desc, sizeof(desc));
   }
   if (batch)
      hk_desc_publish_batch_add(
         batch, set, dst,
         (size_t)write_count * sizeof(struct hk_buffer_address));
}

static void
write_dynamic_buffer_desc_array(struct hk_descriptor_set *set, const void *data,
                                size_t data_stride, uint32_t binding,
                                uint32_t first_elem, uint32_t count,
                                bool read_only)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   if (!vk_descriptor_type_is_dynamic(binding_layout->type))
      return;

   const uint64_t dyn_start =
      (uint64_t)binding_layout->dynamic_buffer_index + first_elem;
   const uint32_t dyn_count = set->layout->vk.dynamic_descriptor_count;
   if (dyn_start >= dyn_count)
      return;

   const uint32_t write_count =
      (uint32_t)MIN2((uint64_t)count, (uint64_t)dyn_count - dyn_start);
   struct hk_buffer_address *dst = &set->dynamic_buffers[dyn_start];

   for (uint32_t i = 0; i < write_count; ++i) {
      const VkDescriptorBufferInfo *info =
         (const void *)((const uint8_t *)data + i * data_stride);
      dst[i] = get_buffer_address(info, read_only);
   }
}

static size_t
write_buffer_view_desc_one(
   unsigned generation,
   const struct hk_storage_image_descriptor_layout native, unsigned tex_size,
   unsigned pbe_size, bool can_use_view, uint32_t stride, uint32_t write_size,
   const VkBufferView bufferView, bool storage, void *dst, uint32_t dst_size)
{
   if (write_size > dst_size)
      return 0;

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE];
   if (write_size == HK_MAX_DESCRIPTOR_SIZE &&
       stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE &&
       native.texture == 0 && tex_size == 32 &&
       native.pbe == 32 && pbe_size == 32) {
      /* Every byte of the 96-byte AGX3 texel-buffer record is written below,
       * avoiding intermediate hk_storage_image_descriptor and packed zeroing. */
      static_assert(AGX_G17P_STORAGE_HEAP_INDEX_OFFSET == 64 &&
                       AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET == 68 &&
                       AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET == 72 &&
                       AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE == 96 &&
                       HK_MAX_DESCRIPTOR_SIZE == 96,
                    "full AGX3 texel buffer record layout");

      if (can_use_view && bufferView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_buffer_view, view, bufferView);
         const uint32_t heap_index = view->sampled_heap_index;
         memcpy(packed, &view->tex, 32);
         if (storage)
            memcpy(packed + 32, &view->pbe, 32);
         else
            memset(packed + 32, 0, 32);
         if (heap_index) {
            memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
                   sizeof(heap_index));
            memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
                   sizeof(heap_index));
            static_assert(sizeof(view->buffer_metadata) == 24,
                          "texel-buffer software descriptor ABI");
            memcpy(packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
                   &view->buffer_metadata, sizeof(view->buffer_metadata));
         } else {
            memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0, 32);
         }
      } else {
         if (!hk_descriptor_generation_is_agx3(generation)) {
            struct hk_native_texture_descriptor null_tex = {};
            hk_set_null_native_texture(generation, &null_tex);
            memcpy(packed, &null_tex, 32);
         } else {
            memset(packed, 0, 32);
         }
         struct hk_native_pbe_descriptor null_pbe = {};
         hk_set_null_native_pbe(generation, &null_pbe);
         memcpy(packed + 32, &null_pbe, 32);
         memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0, 32);
      }

      memcpy(dst, packed, HK_MAX_DESCRIPTOR_SIZE);
      return HK_MAX_DESCRIPTOR_SIZE;
   }

   struct hk_storage_image_descriptor desc = {};
   uint32_t heap_index = 0;

   /* Native buffer-image reads use the same texture heap and software
    * metadata as uniform texel buffers. A missing writable PBE must not
    * replace their readable texture with the null descriptor. */
   if (can_use_view && bufferView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bufferView);

      desc.tex = view->tex;
      if (storage)
         desc.pbe = view->pbe;
      heap_index = view->sampled_heap_index;
   } else {
      /* A mutable slot can be read as any type, and vkd3d-proton nulls it with
       * a null texel buffer. AGX3 finds a texture by heap index and index 0 is
       * the null texture, so keep the bytes zero: read as a storage or uniform
       * buffer they are then the null buffer, not a size taken from a packed
       * texture word. */
      if (!hk_descriptor_generation_is_agx3(generation))
         hk_set_null_native_texture(generation, &desc.tex);
      hk_set_null_native_pbe(generation, &desc.pbe);
   }

   memset(packed, 0, write_size);
   memcpy(packed + native.texture, &desc.tex, tex_size);
   memcpy(packed + native.pbe, &desc.pbe, pbe_size);
   if (heap_index &&
       stride >= AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET + sizeof(heap_index)) {
      memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
   }
   if (heap_index &&
       stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bufferView);
      static_assert(sizeof(view->buffer_metadata) == 24,
                    "texel-buffer software descriptor ABI");
      memcpy(packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             &view->buffer_metadata, sizeof(view->buffer_metadata));
   }
   memcpy(dst, packed, write_size);
   return write_size;
}

static void
write_buffer_view_desc_array(struct hk_descriptor_set *set, const void *data,
                             size_t data_stride, uint32_t binding,
                             uint32_t first_elem, uint32_t count, bool storage,
                             struct hk_desc_publish_batch *batch)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   /* A texel buffer read by the vertex stage has no image to narrow by. */
   if (data &&
       (set->layout->binding[binding].stage_flags & VK_SHADER_STAGE_VERTEX_BIT)) {
      for (uint32_t i = 0; i < count; ++i) {
         if (*(const VkBufferView *)((const uint8_t *)data + i * data_stride)) {
            __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_RELAXED);
            break;
         }
      }
   }

   const uint32_t stride = set->layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   if (write_size == 0)
      return;

   const unsigned generation = set->layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const unsigned pbe_size = hk_pbe_descriptor_size(generation);
   const bool can_use_view = !storage ||
                             hk_descriptor_generation_is_agx3(generation) ||
                             hk_native_pbe_supported(generation);

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);

   if (write_size == stride) {
      const uint32_t write_count = MIN2(count, available / stride);
      if (write_count == 0)
         return;

      for (uint32_t i = 0; i < write_count; ++i) {
         const VkBufferView *bview =
            (const void *)((const uint8_t *)data + i * data_stride);
         write_buffer_view_desc_one(
            generation, native, tex_size, pbe_size, can_use_view, stride,
            write_size, *bview, storage, dst + (size_t)i * stride, write_size);
      }
      if (batch)
         hk_desc_publish_batch_add(batch, set, dst,
                                   (size_t)write_count * stride);
      return;
   }

   for (uint32_t i = 0; i < count; ++i) {
      if (available < write_size)
         break;

      const VkBufferView *bview =
         (const void *)((const uint8_t *)data + i * data_stride);
      const size_t written = write_buffer_view_desc_one(
         generation, native, tex_size, pbe_size, can_use_view, stride,
         write_size, *bview, storage, dst, available);
      if (batch && written > 0)
         hk_desc_publish_batch_add(batch, set, dst, written);

      dst += stride;
      available = available >= stride ? available - stride : 0;
   }
}

static void
write_inline_uniform_data(struct hk_descriptor_set *set,
                          const VkWriteDescriptorSetInlineUniformBlock *info,
                          uint32_t binding, uint32_t offset, uint32_t max_size,
                          struct hk_desc_publish_batch *batch)
{
   if (!info || !info->pData || !set->layout ||
       binding >= set->layout->binding_count ||
       set->layout->binding[binding].stride != 1)
      return;

   const uint32_t copy_size = MIN2(info->dataSize, max_size);
   write_desc(set, binding, offset, info->pData, copy_size, batch);
}

static ATTRIBUTE_NOINLINE void
hk_copy_descriptor_sets(uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
   if (descriptorCopyCount == 0 || !pDescriptorCopies)
      return;

   struct hk_desc_publish_batch batch = {0};

   struct hk_descriptor_set *last_dst = NULL;
   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(hk_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(hk_descriptor_set, dst, copy->dstSet);
      if (!src || !dst || !src->layout || !dst->layout ||
          copy->srcBinding >= src->layout->binding_count ||
          copy->dstBinding >= dst->layout->binding_count)
         continue;

      const struct hk_descriptor_set_binding_layout *src_binding_layout =
         &src->layout->binding[copy->srcBinding];
      const struct hk_descriptor_set_binding_layout *dst_binding_layout =
         &dst->layout->binding[copy->dstBinding];

      bool updated = false;

      /* Equal strides make the existing per-record copies contiguous. Use
       * memmove when copying within the same set so overlapping ranges do
       * not trigger undefined behaviour.
       */
      if (dst_binding_layout->stride > 0 &&
          dst_binding_layout->stride == src_binding_layout->stride) {
         uint32_t dst_max_size, src_max_size;
         void *dst_map = desc_ubo_data(dst, copy->dstBinding,
                                      copy->dstArrayElement, &dst_max_size);
         const void *src_map = desc_ubo_data(src, copy->srcBinding,
                                            copy->srcArrayElement, &src_max_size);
         const size_t size =
            (size_t)copy->descriptorCount * dst_binding_layout->stride;
         /* A range past the end of either set is not copied. */
         if (copy->descriptorCount > 0 && dst_map && src_map &&
             size <= dst_max_size && size <= src_max_size) {
            if (src == dst)
               memmove(dst_map, src_map, size);
            else if (size == sizeof(struct hk_buffer_address))
               memcpy(dst_map, src_map, sizeof(struct hk_buffer_address));
            else
               memcpy(dst_map, src_map, size);
            hk_desc_publish_batch_add(&batch, dst, dst_map, size);
            updated = true;
         }
      } else if (dst_binding_layout->stride > 0 && src_binding_layout->stride > 0) {
         const uint32_t dst_stride = dst_binding_layout->stride;
         const uint32_t src_stride = src_binding_layout->stride;
         const uint32_t copy_size = MIN2(dst_stride, src_stride);
         uint32_t dst_max_size, src_max_size;
         uint8_t *dst_map = desc_ubo_data(dst, copy->dstBinding,
                                          copy->dstArrayElement, &dst_max_size);
         const uint8_t *src_map = desc_ubo_data(
            src, copy->srcBinding, copy->srcArrayElement, &src_max_size);

         if (copy->descriptorCount > 0 && dst_map && src_map &&
             copy_size <= dst_max_size && copy_size <= src_max_size) {
            /* The last record only needs copy_size bytes, even when the
             * source or destination stride includes padding. */
            uint32_t count = copy->descriptorCount;
            if ((uint64_t)(count - 1) * dst_stride > dst_max_size - copy_size)
               count = 1 + (dst_max_size - copy_size) / dst_stride;
            if ((uint64_t)(count - 1) * src_stride > src_max_size - copy_size)
               count = 1 + (src_max_size - copy_size) / src_stride;

            const bool packed_dst = dst_stride == copy_size;
            const bool publish_each = dst->cpu_cached && !packed_dst;

            for (uint32_t j = 0; j < count; j++) {
               uint8_t *record = dst_map + (size_t)j * dst_stride;
               memmove(record, src_map + (size_t)j * src_stride, copy_size);
               if (publish_each)
                  hk_desc_publish_batch_add(&batch, dst, record, copy_size);
            }
            if (packed_dst)
               hk_desc_publish_batch_add(&batch, dst, dst_map,
                                         (size_t)count * copy_size);
            updated = true;
         }
      }

      if (vk_descriptor_type_is_dynamic(src_binding_layout->type) &&
          vk_descriptor_type_is_dynamic(dst_binding_layout->type)) {
         const uint64_t dst_dyn_start =
            (uint64_t)dst_binding_layout->dynamic_buffer_index +
            copy->dstArrayElement;
         const uint64_t src_dyn_start =
            (uint64_t)src_binding_layout->dynamic_buffer_index +
            copy->srcArrayElement;
         const uint32_t dst_dyn_count = dst->layout->vk.dynamic_descriptor_count;
         const uint32_t src_dyn_count = src->layout->vk.dynamic_descriptor_count;
         if (copy->descriptorCount > 0 && dst_dyn_start < dst_dyn_count &&
             src_dyn_start < src_dyn_count) {
            const uint64_t dst_avail = (uint64_t)dst_dyn_count - dst_dyn_start;
            const uint64_t src_avail = (uint64_t)src_dyn_count - src_dyn_start;
            const uint32_t copy_count =
               (uint32_t)MIN2((uint64_t)copy->descriptorCount,
                              MIN2(dst_avail, src_avail));
            if (copy_count > 0) {
               memmove(&dst->dynamic_buffers[dst_dyn_start],
                       &src->dynamic_buffers[src_dyn_start],
                       (size_t)copy_count * sizeof(dst->dynamic_buffers[0]));
               updated = true;
            }
         }
      }

      if (updated) {
         /* Only update or invalidate storage backings when the copy actually
          * wrote descriptors so refused out-of-range copies never clobber live
          * backing provenance. */
         if (dst->storage_backings && copy->descriptorCount > 0 &&
             (uint64_t)copy->dstArrayElement + copy->descriptorCount >
                dst_binding_layout->array_size) {
            hk_invalidate_storage_backings(dst);
         } else if (copy->descriptorCount == 1 &&
                    ordinary_storage_binding(dst, copy->dstBinding) &&
                    !copy->dstArrayElement) {
            struct hk_storage_backing backing = {0};
            if (!copy->srcArrayElement)
               hk_descriptor_set_storage_backing(src, copy->srcBinding,
                                                 &backing);
            dst->storage_backings[copy->dstBinding] = backing;
         }

         if ((dst_binding_layout->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) &&
             hk_descriptor_type_is_image(dst_binding_layout->type)) {
            if (src->layout->has_uab_vs_images ||
                !(src_binding_layout->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) ||
                __atomic_load_n(&src->vs_img_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->vs_img_unsafe, true, __ATOMIC_RELAXED);
            } else {
               uint64_t b = __atomic_load_n(&src->vs_img_bloom, __ATOMIC_RELAXED);
               if (b)
                  __atomic_fetch_or(&dst->vs_img_bloom, b, __ATOMIC_RELAXED);
            }
         }

         if (last_dst != NULL && last_dst != dst)
            hk_desc_publish_batch_bump(&batch, last_dst);
         last_dst = dst;
      }
   }

   hk_desc_publish_batch_finish(&batch);
   if (last_dst != NULL)
      p_atomic_inc(&last_dst->update_seq);
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites,
                        uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
   if (!pDescriptorWrites)
      descriptorWriteCount = 0;
   if (!pDescriptorCopies)
      descriptorCopyCount = 0;

   struct hk_desc_publish_batch batch = {0};

   struct hk_descriptor_set *last_set = NULL;
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[w];
      VK_FROM_HANDLE(hk_descriptor_set, set, write->dstSet);

      if (write->descriptorCount == 0 || !set || !set->layout ||
          write->dstBinding >= set->layout->binding_count)
         continue;

      if (last_set != NULL && last_set != set) {
         hk_desc_publish_batch_bump(&batch, last_set);
         last_set = NULL;
      }

      if (set->storage_backings &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          ((uint64_t)write->dstArrayElement + write->descriptorCount >
              set->layout->binding[write->dstBinding].array_size ||
           ordinary_storage_binding(set, write->dstBinding))) {
         hk_invalidate_storage_backings(set);
      }

      struct hk_desc_publish_batch *publish_batch =
         set->cpu_cached ? &batch : NULL;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         write_sampled_image_view_desc_array(
            set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType, publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            set, write->pTexelBufferView, sizeof(*write->pTexelBufferView),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (!write->pBufferInfo)
            continue;
         if (likely(write->descriptorCount == 1)) {
            write_buffer_desc(set, write->pBufferInfo, write->dstBinding,
                              write->dstArrayElement,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                              publish_batch);
         } else {
            write_buffer_desc_array(
               set, write->pBufferInfo, sizeof(*write->pBufferInfo),
               write->dstBinding, write->dstArrayElement, write->descriptorCount,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               publish_batch);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         if (!write->pBufferInfo)
            continue;
         write_dynamic_buffer_desc_array(
            set, write->pBufferInfo, sizeof(*write->pBufferInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         const VkWriteDescriptorSetAccelerationStructureKHR *write_accel =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
         if (!write_accel || !write_accel->pAccelerationStructures)
            continue;
         write_accel_struct_desc_array(
            set, write_accel->pAccelerationStructures,
            sizeof(*write_accel->pAccelerationStructures), write->dstBinding,
            write->dstArrayElement,
            MIN2(write->descriptorCount,
                 write_accel->accelerationStructureCount),
            publish_batch);
         break;
      }

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
         const VkWriteDescriptorSetInlineUniformBlock *write_inline =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         if (!write_inline || !write_inline->pData)
            continue;
         write_inline_uniform_data(set, write_inline, write->dstBinding,
                                   write->dstArrayElement,
                                   write->descriptorCount, publish_batch);
         break;
      }

      default:
         continue;
      }

      last_set = set;
   }
   hk_desc_publish_batch_finish(&batch);
   if (last_set != NULL)
      p_atomic_inc(&last_set->update_seq);

   if (descriptorCopyCount)
      hk_copy_descriptor_sets(descriptorCopyCount, pDescriptorCopies);
}

/* Points a push descriptor set at layout for an update, and returns false,
 * leaving it empty, if the layout does not fit the storage. Every push layout
 * within the limits does (HK_PUSH_DESCRIPTOR_SET_SIZE): this keeps one that
 * does not from being written, saved or uploaded past it, and says so.
 */
static bool
hk_push_descriptor_set_begin(struct hk_push_descriptor_set *push_set,
                             struct hk_descriptor_set_layout *layout,
                             struct hk_descriptor_set *set)
{
   if (!push_set || !layout || !set)
      return false;

   const bool hash_changed =
      memcmp(push_set->layout_hash, layout->vk.blake3,
             sizeof(push_set->layout_hash)) != 0;
   if (hash_changed) {
      push_set->vs_img_bloom = 0;
      push_set->vs_img_unsafe = false;
      memcpy(push_set->layout_hash, layout->vk.blake3,
             sizeof(push_set->layout_hash));
      push_set->data_dirty = true;
   }
   if (push_set->layout_flags != layout->vk.flags) {
      push_set->layout_flags = layout->vk.flags;
      push_set->data_dirty = true;
   }
   if (layout->non_variable_descriptor_buffer_size > sizeof(push_set->data)) {
      mesa_loge("push descriptor layout of %u bytes refused: the push set "
                "holds %zu",
                layout->non_variable_descriptor_buffer_size,
                sizeof(push_set->data));
      push_set->size = 0;
      hk_push_descriptor_set_reset_upload(push_set);
      return false;
   }

   if (push_set->size != layout->non_variable_descriptor_buffer_size) {
      push_set->size = layout->non_variable_descriptor_buffer_size;
      push_set->data_dirty = true;
   }
   if (push_set->size > push_set->dirty_size)
      push_set->dirty_size = push_set->size;
   *set = (struct hk_descriptor_set){
      .layout = layout,
      .size = sizeof(push_set->data),
      .mapped_ptr = push_set->data,
      .vs_img_bloom = push_set->vs_img_bloom,
      .vs_img_unsafe = push_set->vs_img_unsafe,
   };
   return true;
}

static inline bool
hk_push_write_span(const struct hk_descriptor_set_layout *layout,
                   uint32_t binding_idx, uint32_t elem, uint32_t count,
                   VkDescriptorType type, uint32_t *off_out, uint32_t *len_out)
{
   if (binding_idx >= layout->binding_count)
      return false;
   const struct hk_descriptor_set_binding_layout *bl =
      &layout->binding[binding_idx];
   uint64_t off, len;
   if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      off = (uint64_t)bl->offset + elem;
      len = count;
   } else {
      off = (uint64_t)bl->offset + (uint64_t)elem * bl->stride;
      len = (uint64_t)count * bl->stride;
   }
   if (off > HK_PUSH_DESCRIPTOR_SET_SIZE ||
       len > HK_PUSH_DESCRIPTOR_SET_SIZE - off)
      return false;
   *off_out = (uint32_t)off;
   *len_out = (uint32_t)len;
   return true;
}

bool
hk_push_descriptor_set_update(struct hk_push_descriptor_set *push_set,
                              struct hk_descriptor_set_layout *layout,
                              uint32_t write_count,
                              const VkWriteDescriptorSet *writes)
{
   struct hk_descriptor_set set;
   if (!hk_push_descriptor_set_begin(push_set, layout, &set))
      return false;

   if (!writes)
      write_count = 0;

   for (uint32_t w = 0; w < write_count; w++) {
      const VkWriteDescriptorSet *write = &writes[w];
      if (write->descriptorCount == 0 ||
          write->dstBinding >= layout->binding_count)
         continue;

      uint32_t span_off = 0, span_len = 0;
      uint8_t prev[256];
      const bool track_span =
         !push_set->data_dirty &&
         hk_push_write_span(layout, write->dstBinding, write->dstArrayElement,
                            write->descriptorCount, write->descriptorType,
                            &span_off, &span_len) &&
         span_len <= sizeof(prev);
      if (track_span)
         memcpy(prev, push_set->data + span_off, span_len);
      else
         push_set->data_dirty = true;

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         write_sampled_image_view_desc_array(
            &set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType, NULL);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            &set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            NULL);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            &set, write->pTexelBufferView, sizeof(*write->pTexelBufferView),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            NULL);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (!write->pBufferInfo)
            break;
         if (likely(write->descriptorCount == 1)) {
            write_buffer_desc(
               &set, write->pBufferInfo, write->dstBinding,
               write->dstArrayElement,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               NULL);
         } else {
            write_buffer_desc_array(
               &set, write->pBufferInfo, sizeof(*write->pBufferInfo),
               write->dstBinding, write->dstArrayElement, write->descriptorCount,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
               NULL);
         }
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         const VkWriteDescriptorSetAccelerationStructureKHR *write_accel =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
         if (!write_accel || !write_accel->pAccelerationStructures)
            break;
         write_accel_struct_desc_array(
            &set, write_accel->pAccelerationStructures,
            sizeof(*write_accel->pAccelerationStructures), write->dstBinding,
            write->dstArrayElement,
            MIN2(write->descriptorCount,
                 write_accel->accelerationStructureCount),
            NULL);
         break;
      }

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
         const VkWriteDescriptorSetInlineUniformBlock *write_inline =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         if (!write_inline || !write_inline->pData)
            break;
         write_inline_uniform_data(&set, write_inline, write->dstBinding,
                                   write->dstArrayElement,
                                   write->descriptorCount, NULL);
         break;
      }

      default:
         break;
      }

      if (track_span &&
          memcmp(prev, push_set->data + span_off, span_len) != 0)
         push_set->data_dirty = true;
   }

   push_set->vs_img_bloom |= set.vs_img_bloom;
   push_set->vs_img_unsafe |= set.vs_img_unsafe;
   return true;
}

static void hk_descriptor_pool_free(struct hk_descriptor_pool *pool,
                                    uint64_t addr, uint64_t size);

static void
hk_descriptor_set_destroy(struct hk_device *dev,
                          struct hk_descriptor_pool *pool,
                          struct hk_descriptor_set *set, bool recycle)
{
   list_del(&set->link);
   if (set->size > 0 && !pool->linear)
      hk_descriptor_pool_free(pool, set->addr, set->size);
   const bool can_recycle =
      recycle && pool->recycle_sets && set->layout &&
      set->layout->vk.dynamic_descriptor_count == 0;
   if (set->layout)
      vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   free(set->storage_backings);

   if (can_recycle) {
      vk_object_base_finish(&set->base);
      list_add(&set->link, &pool->free_sets);
   } else {
      vk_object_free(&dev->vk, NULL, set);
   }
}

static void
hk_destroy_descriptor_pool(struct hk_device *dev,
                           const VkAllocationCallbacks *pAllocator,
                           struct hk_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->sets, link)
      hk_descriptor_set_destroy(dev, pool, set, false);

   if (pool->recycle_sets) {
      list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->free_sets,
                               link) {
         list_del(&set->link);
         vk_free(&dev->vk.alloc, set);
      }
   }

   util_vma_heap_finish(&pool->heap);
   agx_bo_unreference(&dev->dev, pool->bo);

   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDescriptorPool(VkDevice _device,
                        const VkDescriptorPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (!dev || !pCreateInfo || !pDescriptorPool)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (pCreateInfo->poolSizeCount > 0 && !pCreateInfo->pPoolSizes) {
      *pDescriptorPool = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_descriptor_pool *pool;

   pool = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                           VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   list_inithead(&pool->free_sets);
   pool->recycle_sets = true;
   pool->linear =
      !(pCreateInfo->flags & VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

   /* The heap must be a valid empty heap before anything can fail: the error
    * paths below run hk_destroy_descriptor_pool(), which calls
    * util_vma_heap_finish() and walks heap->holes.  On a vk_object_zalloc'd
    * pool that list head is all zeroes, so walking it dereferences NULL and
    * the application takes a SIGSEGV instead of the VkResult it asked for.
    * Firefox hit exactly this on G17P: one failed "Descriptor pool" BO -- the
    * VM was already carrying a sticky error from an earlier submission --
    * turned an orderly VK_ERROR_OUT_OF_DEVICE_MEMORY into a browser crash
    * inside hk_destroy_descriptor_pool().
    */
   util_vma_heap_init(&pool->heap, 0, 0);

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   uint32_t max_align = 0;
   const uint32_t pool_size_count =
      pCreateInfo->pPoolSizes ? pCreateInfo->poolSizeCount : 0;
   for (unsigned i = 0; i < pool_size_count; ++i) {
      const VkMutableDescriptorTypeListEXT *type_list = NULL;
      if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          mutable_info && mutable_info->pMutableDescriptorTypeLists &&
          i < mutable_info->mutableDescriptorTypeListCount)
         type_list = &mutable_info->pMutableDescriptorTypeLists[i];

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_type(
             pdev, pCreateInfo->pPoolSizes[i].type, type_list, &stride,
             &alignment)) {
         *pDescriptorPool = VK_NULL_HANDLE;
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }
      max_align = MAX2(max_align, alignment);
   }

   uint64_t bo_size = 0;
   for (unsigned i = 0; i < pool_size_count; ++i) {
      const VkMutableDescriptorTypeListEXT *type_list = NULL;
      if (pCreateInfo->pPoolSizes[i].type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          mutable_info && mutable_info->pMutableDescriptorTypeLists &&
          i < mutable_info->mutableDescriptorTypeListCount)
         type_list = &mutable_info->pMutableDescriptorTypeLists[i];

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_type(
             pdev, pCreateInfo->pPoolSizes[i].type, type_list, &stride,
             &alignment)) {
         *pDescriptorPool = VK_NULL_HANDLE;
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }
      const uint64_t entry_size =
         (uint64_t)MAX2(stride, max_align) *
         pCreateInfo->pPoolSizes[i].descriptorCount;
      if (entry_size > UINT64_MAX - bo_size) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      bo_size += entry_size;
   }

   /* Individual descriptor sets are aligned to the min UBO alignment to
    * ensure that we don't end up with unaligned data access in any shaders.
    * This means that each descriptor buffer allocated may burn up to 16B of
    * extra space to get the right alignment.  (Technically, it's at most 28B
    * because we're always going to start at least 4B aligned but we're being
    * conservative here.)  Allocate enough extra space that we can chop it
    * into maxSets pieces and align each one of them to 32B.
    */
   const uint64_t set_align_pad =
      (uint64_t)HK_MIN_UBO_ALIGNMENT * pCreateInfo->maxSets;
   if (set_align_pad > UINT64_MAX - bo_size) {
      hk_destroy_descriptor_pool(dev, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   bo_size += set_align_pad;

   if (bo_size) {
      if (bo_size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      /* Descriptor-set memory is never fully written: a binding the
       * application declares and never updates -- PARTIALLY_BOUND, an
       * unwritten array element, the deliberately over-allocated
       * variable-count tail -- is still dereferenced by the shader.  On every
       * other chip an unmapped or nonsense address read out of those bytes is
       * absorbed by hardware soft fault; G17P halts with a GMMU reason-3
       * fault and takes the device with it, so the bytes have to be
       * predictable.  A recycled cache BO carries whatever the previous
       * owner (a command slab, an upload pool, a geometry heap) left behind,
       * which is exactly the shape of a wild descriptor address.
       */
      /* G17P: write descriptors through the CPU cache and clean what is
       * written (hk_descriptor_set_publish()); write-combined stores of
       * every descriptor and of the per-allocation zeroing above stalled
       * the recording core. */
      pool->cpu_cached = hk_g17p_cached_cmd_memory(&dev->dev);
      const enum agx_bo_flags pool_flags =
         (agx_chip_native_agx3(dev->dev.chip) ? AGX_BO_ZERO_ON_REUSE : 0) |
         (pool->cpu_cached ? AGX_BO_WRITEBACK : 0);
      pool->bo =
         agx_bo_create(&dev->dev, bo_size, 0, pool_flags, "Descriptor pool");
      if (!pool->bo) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      pool->mapped_ptr = agx_bo_map(pool->bo);
      if (!pool->mapped_ptr || !pool->bo->va || pool->bo->size < bo_size) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      /* The BO may be larger thanks to GPU page alignment.  We may as well
       * make that extra space available to the client.
       */
      if (!pool->linear) {
         /* Re-initialising is safe: the heap above was created empty, so there
          * are no holes to leak here. */
         util_vma_heap_init(&pool->heap, pool->bo->va->addr, pool->bo->size);
      }
   }

   *pDescriptorPool = hk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static VkResult
hk_descriptor_pool_alloc(struct hk_descriptor_pool *pool, uint64_t size,
                         uint64_t alignment, uint64_t *addr_out, void **map_out)
{
   if (!pool || !pool->bo || !pool->bo->va || !pool->mapped_ptr || size == 0)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   if (pool->linear) {
      const uint64_t offset = align64(pool->linear_offset, alignment);
      if (offset < pool->linear_offset || offset > pool->bo->size ||
          size > pool->bo->size - offset)
         return VK_ERROR_OUT_OF_POOL_MEMORY;
      pool->linear_offset = offset + size;
      *addr_out = pool->bo->va->addr + offset;
      *map_out = pool->mapped_ptr + offset;
      return VK_SUCCESS;
   }

   uint64_t addr = util_vma_heap_alloc(&pool->heap, size, alignment);
   if (addr == 0)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   assert(addr >= pool->bo->va->addr);
   assert(addr + size <= pool->bo->va->addr + pool->bo->size);
   uint64_t offset = addr - pool->bo->va->addr;

   *addr_out = addr;
   *map_out = pool->mapped_ptr + offset;

   return VK_SUCCESS;
}

static void
hk_descriptor_pool_free(struct hk_descriptor_pool *pool, uint64_t addr,
                        uint64_t size)
{
   if (!pool || !pool->bo || !pool->bo->va || size == 0)
      return;
   assert(addr >= pool->bo->va->addr);
   assert(addr + size <= pool->bo->va->addr + pool->bo->size);
   util_vma_heap_free(&pool->heap, addr, size);
}

static VkResult
hk_descriptor_set_create(struct hk_device *dev, struct hk_descriptor_pool *pool,
                         struct hk_descriptor_set_layout *layout,
                         uint32_t variable_count,
                         struct hk_descriptor_set **out_set, bool *cleaned_out)
{
   struct hk_descriptor_set *set;
   VkResult result;

   if (!dev || !pool || !layout || !out_set || !cleaned_out)
      return VK_ERROR_INITIALIZATION_FAILED;

   if (layout->vk.dynamic_descriptor_count == 0 && pool->recycle_sets &&
       !list_is_empty(&pool->free_sets)) {
      set = list_first_entry(&pool->free_sets, struct hk_descriptor_set, link);
      list_del(&set->link);
      memset(set, 0, sizeof(*set));
      vk_object_base_init(&dev->vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   } else {
      size_t dyn_bytes = 0;
      size_t mem_size = 0;
      if (__builtin_mul_overflow((size_t)layout->vk.dynamic_descriptor_count,
                                 sizeof(struct hk_buffer_address),
                                 &dyn_bytes) ||
          __builtin_add_overflow(sizeof(struct hk_descriptor_set), dyn_bytes,
                                 &mem_size))
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      set = vk_object_zalloc(&dev->vk, NULL, mem_size,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint64_t set_size = layout->non_variable_descriptor_buffer_size;

   if (layout->binding_count > 0 &&
       (layout->binding[layout->binding_count - 1].flags &
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
      uint32_t stride = layout->binding[layout->binding_count - 1].stride;

      /* Off by one so we don't underallocate the end. Otherwise vkd3d-proton
       * descriptor-performance underallocates.
       */
      set_size += (uint64_t)stride * ((uint64_t)variable_count + 1);
   }

   if (set_size > UINT32_MAX - (HK_MIN_UBO_ALIGNMENT - 1)) {
      vk_object_free(&dev->vk, NULL, set);
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   }
   set_size = align64(set_size, HK_MIN_UBO_ALIGNMENT);
   if (set_size > UINT32_MAX) {
      vk_object_free(&dev->vk, NULL, set);
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   }
   set->size = set_size;

   if (set->size > 0) {
      result = hk_descriptor_pool_alloc(pool, set->size, HK_MIN_UBO_ALIGNMENT,
                                        &set->addr, &set->mapped_ptr);
      if (result != VK_SUCCESS) {
         vk_object_free(&dev->vk, NULL, set);
         return result;
      }

      /* Zeroing the pool BO on reuse is not enough on its own: a pool
       * outlives its sets, and vkFreeDescriptorSets/vkResetDescriptorPool
       * return the range to the VMA heap with the destroyed set's bytes
       * intact.  The next set allocated over that range would otherwise
       * inherit a live-looking texture, PBE or buffer address belonging to an
       * object that has since been destroyed.  All-zero reads as the reserved
       * null texture / heap index 0, which is bound and safe.
       */
      set->cpu_cached = pool->cpu_cached;
   }

   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;

   /* Record what backs each ordinary compute-visible storage buffer binding on
    * every chip: the compute alternates and pair fusion check it before they
    * take a dispatch (hk_check_storage_backing()), and gate themselves per
    * chip. */
   if (layout->has_compute_storage_backing) {
      set->storage_backings =
         calloc(layout->binding_count, sizeof(*set->storage_backings));
   }

   const bool zero_whole_set =
      set->size > 0 && agx_chip_native_agx3(dev->dev.chip);
   if (zero_whole_set)
      memset(set->mapped_ptr, 0, set->size);

   struct hk_desc_publish_batch batch = {0};

   if (layout->has_immutable_samplers) {
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct hk_descriptor_set_binding_layout *binding =
            &layout->binding[b];
         if (binding->type != VK_DESCRIPTOR_TYPE_SAMPLER &&
             binding->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            continue;

         if (binding->immutable_samplers == NULL)
            continue;

         uint32_t array_size = binding->array_size;
         if (binding->flags &
             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
            array_size = MIN2(variable_count, binding->array_size);

         write_sampled_image_view_desc_array(
            set, NULL, 0, b, 0, array_size, binding->type,
            zero_whole_set ? NULL : &batch);
      }
   }

   if (zero_whole_set) {
      if (hk_descriptor_set_publish(set, set->mapped_ptr, set->size))
         *cleaned_out = true;
   } else {
      hk_desc_publish_batch_flush(&batch);
      if (batch.cleaned)
         *cleaned_out = true;
   }

   list_addtail(&set->link, &pool->sets);
   *out_set = set;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_AllocateDescriptorSets(VkDevice device,
                          const VkDescriptorSetAllocateInfo *pAllocateInfo,
                          VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev || !pAllocateInfo ||
       (pAllocateInfo->descriptorSetCount > 0 && !pDescriptorSets))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(hk_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   if (!pool || (pAllocateInfo->descriptorSetCount > 0 &&
                 !pAllocateInfo->pSetLayouts)) {
      for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
         pDescriptorSets[j] = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   VkResult result = VK_SUCCESS;
   bool cleaned = false;
   uint32_t i;
   const uint64_t saved_linear_offset = pool->linear_offset;

   struct hk_descriptor_set *set = NULL;

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_desc_count =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   /* allocate a set of buffers for each shader to contain descriptors */
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(hk_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);
      if (!layout) {
         result = vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         break;
      }
      /* If descriptorSetCount is zero or this structure is not included in
       * the pNext chain, then the variable lengths are considered to be zero.
       */
      const uint32_t variable_count =
         var_desc_count && i < var_desc_count->descriptorSetCount &&
         var_desc_count->pDescriptorCounts
            ? var_desc_count->pDescriptorCounts[i]
            : 0;

      result = hk_descriptor_set_create(dev, pool, layout, variable_count, &set,
                                        &cleaned);
      if (result != VK_SUCCESS)
         break;

      pDescriptorSets[i] = hk_descriptor_set_to_handle(set);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t j = 0; j < i; j++) {
         VK_FROM_HANDLE(hk_descriptor_set, rolled, pDescriptorSets[j]);
         if (rolled)
            hk_descriptor_set_destroy(dev, pool, rolled, false);
      }
      if (pool->linear)
         pool->linear_offset = saved_linear_offset;
      for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
         pDescriptorSets[i] = VK_NULL_HANDLE;
      }
   } else if (cleaned) {
      util_post_flush_fence();
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_FreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                      uint32_t descriptorSetCount,
                      const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, descriptorPool);
   if (!dev || !pool || !pDescriptorSets)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(hk_descriptor_set, set, pDescriptorSets[i]);

      if (set)
         hk_descriptor_set_destroy(dev, pool, set, true);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyDescriptorPool(VkDevice device, VkDescriptorPool _pool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, _pool);

   if (!dev || !pool)
      return;

   hk_destroy_descriptor_pool(dev, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_ResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                       VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, descriptorPool);
   if (!dev || !pool)
      return VK_SUCCESS;

   list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->sets, link)
      hk_descriptor_set_destroy(dev, pool, set, true);
   pool->linear_offset = 0;

   return VK_SUCCESS;
}

static bool
hk_descriptor_set_write_template(
   struct hk_descriptor_set *set,
   const struct vk_descriptor_update_template *template, const void *data,
   bool is_push)
{
   if (!set || !set->layout || !template || !data)
      return false;

   struct hk_desc_publish_batch batch = {0};
   struct hk_desc_publish_batch *publish_batch =
      set->cpu_cached ? &batch : NULL;

   bool updated = false;
   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      if (entry->array_count == 0 ||
          entry->binding >= set->layout->binding_count)
         continue;

      if (set->storage_backings &&
          entry->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
          entry->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          ((uint64_t)entry->array_element + entry->array_count >
              set->layout->binding[entry->binding].array_size ||
           ordinary_storage_binding(set, entry->binding))) {
         hk_invalidate_storage_backings(set);
      }

      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         write_sampled_image_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type, publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
            publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (likely(entry->array_count == 1)) {
            write_buffer_desc(
               set, (const void *)((const uint8_t *)data + entry->offset),
               entry->binding, entry->array_element,
               entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, publish_batch);
         } else {
            write_buffer_desc_array(
               set, (const uint8_t *)data + entry->offset, entry->stride,
               entry->binding, entry->array_element, entry->array_count,
               entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, publish_batch);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         if (is_push)
            continue;
         write_dynamic_buffer_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         write_accel_struct_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            publish_batch);
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         if (set->layout->binding[entry->binding].stride != 1)
            continue;
         write_desc(set, entry->binding, entry->array_element,
                    (const uint8_t *)data + entry->offset, entry->array_count,
                    publish_batch);
         break;

      default:
         continue;
      }

      updated = true;
   }

   hk_desc_publish_batch_finish(&batch);
   return updated;
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateDescriptorSetWithTemplate(
   VkDevice device, VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void *pData)
{
   VK_FROM_HANDLE(hk_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  descriptorUpdateTemplate);

   if (hk_descriptor_set_write_template(set, template, pData, false))
      p_atomic_inc(&set->update_seq);
}

bool
hk_push_descriptor_set_update_template(
   struct hk_push_descriptor_set *push_set,
   struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data)
{
   struct hk_descriptor_set tmp_set;
   if (!hk_push_descriptor_set_begin(push_set, layout, &tmp_set))
      return false;

   uint8_t prev[512];
   const bool track_whole =
      !push_set->data_dirty && push_set->size <= sizeof(prev);
   if (track_whole)
      memcpy(prev, push_set->data, push_set->size);
   else
      push_set->data_dirty = true;

   hk_descriptor_set_write_template(&tmp_set, template, data, true);
   if (track_whole && memcmp(prev, push_set->data, push_set->size) != 0)
      push_set->data_dirty = true;
   push_set->vs_img_bloom |= tmp_set.vs_img_bloom;
   push_set->vs_img_unsafe |= tmp_set.vs_img_unsafe;
   return true;
}

/*
 * VK_EXT_descriptor_buffer. A descriptor written here is byte for byte what
 * vkUpdateDescriptorSets() writes for the same resource, so the shaders read
 * descriptor buffers exactly like pool sets: the writers above run on a
 * one-binding layout whose stride is the descriptor size of the type
 * (hk_descriptor_buffer_size()), over the caller's memory.
 */
static inline void
hk_get_descriptor_zero_tail(void *dst, size_t written, size_t dataSize)
{
   if (written < dataSize)
      memset((uint8_t *)dst + written, 0, dataSize - written);
}

static size_t
hk_get_sampled_descriptor_fallback(struct hk_device *dev,
                                   VkDescriptorType type,
                                   const VkDescriptorImageInfo *info,
                                   size_t dataSize, void *pDescriptor)
{
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const bool direct_copy =
      native.texture == offsetof(struct hk_sampled_image_descriptor, tex) &&
      native.sampler == offsetof(struct hk_sampled_image_descriptor, sw) &&
      native.stride == sizeof(struct hk_sampled_image_descriptor);

   struct hk_descriptor_set_layout layout = {
      .descriptor_generation = generation,
      .native_sampler_indices = agx_chip_agx3_path(dev->dev.chip),
      .border_swizzle_from_image =
         agx_chip_has_border_color_swizzle_from_image(dev->dev.chip),
   };
   struct hk_descriptor_set_binding_layout binding = {
      .type = type,
      .array_size = 1,
      .stride = hk_descriptor_buffer_size(&dev->dev, type),
   };
   return write_sampled_image_view_desc_general(
      &layout, &binding, generation, native, tex_size, direct_copy, info, 0,
      type, pDescriptor, MIN2(dataSize, UINT32_MAX));
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDescriptorEXT(VkDevice _device,
                    const VkDescriptorGetInfoEXT *pDescriptorInfo,
                    size_t dataSize, void *pDescriptor)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (!dev || !pDescriptorInfo || !pDescriptor || dataSize == 0)
      return;

   const VkDescriptorType type = pDescriptorInfo->type;

   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      const VkDescriptorAddressInfoEXT *info =
         type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            ? pDescriptorInfo->data.pUniformBuffer
            : pDescriptorInfo->data.pStorageBuffer;
      /* A null buffer is based at the zero page (hk_buffer_addr_range()). */
      struct hk_buffer_address desc = {
         .base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
      if (info != NULL && info->address != 0 && info->range != 0) {
         desc = (struct hk_buffer_address){
            .base_addr = info->address,
            .size = (uint32_t)MIN2(info->range, (uint64_t)UINT32_MAX),
            .sparse_map_page = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                  ? hk_sparse_map_page_at(dev, info->address)
                                  : 0,
         };
      }
      if (likely(sizeof(desc) <= dataSize)) {
         memcpy(pDescriptor, &desc, sizeof(desc));
         hk_get_descriptor_zero_tail(pDescriptor, sizeof(desc), dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
      uint64_t addr = pDescriptorInfo->data.accelerationStructure;
      if (addr && dev->m5_native_as)
         addr = addr <= UINT64_MAX - 1023 ? ALIGN_POT(addr, UINT64_C(1024)) : 0;
      if (likely(sizeof(addr) <= dataSize)) {
         memcpy(pDescriptor, &addr, sizeof(addr));
         hk_get_descriptor_zero_tail(pDescriptor, sizeof(addr), dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      VkDescriptorImageInfo sampler_info;
      const VkDescriptorImageInfo *info;
      if (type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         sampler_info = (VkDescriptorImageInfo){
            .sampler = pDescriptorInfo->data.pSampler
                          ? *pDescriptorInfo->data.pSampler
                          : VK_NULL_HANDLE,
         };
         info = &sampler_info;
      } else if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
         info = pDescriptorInfo->data.pCombinedImageSampler;
      } else if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
         info = pDescriptorInfo->data.pSampledImage;
      } else {
         info = pDescriptorInfo->data.pInputAttachmentImage;
      }

      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      size_t written = 0;
      if (likely(generation == 9 || generation == 10)) {
         struct hk_native_texture_descriptor null_tex;
         const struct hk_native_texture_descriptor *null_tex_ptr = NULL;
         if (type == VK_DESCRIPTOR_TYPE_SAMPLER &&
             hk_set_null_native_texture(generation, &null_tex))
            null_tex_ptr = &null_tex;

         if (likely(write_sampled_image_view_desc_agx3_single(
                generation, agx_chip_agx3_path(dev->dev.chip),
                agx_chip_has_border_color_swizzle_from_image(dev->dev.chip),
                NULL, 0, info, 0,
                type, null_tex_ptr, pDescriptor, MIN2(dataSize, UINT32_MAX),
                &written))) {
            hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
            return;
         }
      }

      written = hk_get_sampled_descriptor_fallback(dev, type, info, dataSize,
                                                   pDescriptor);
      hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
      return;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      const struct hk_storage_image_descriptor_layout native =
         hk_storage_image_descriptor_layout(generation);
      const unsigned tex_size = hk_texture_descriptor_size(generation);
      const unsigned pbe_size = hk_pbe_descriptor_size(generation);
      const bool is_agx3 = hk_descriptor_generation_is_agx3(generation);
      const uint32_t stride =
         is_agx3 ? 128 : hk_descriptor_buffer_size(&dev->dev, type);
      const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
      const struct hk_storage_desc_layout_info ctx = {
         .generation = generation,
         .native = native,
         .tex_size = tex_size,
         .pbe_size = pbe_size,
         .stride = stride,
         .write_size = write_size,
         .native_pbe_hw = hk_native_pbe_hardware_supported(generation),
         .native_pbe = hk_native_pbe_supported(generation),
         .is_agx3 = is_agx3,
         .full_agx3_record =
            write_size == HK_MAX_DESCRIPTOR_SIZE &&
            stride >= HK_MAX_DESCRIPTOR_SIZE &&
            native.texture == 0 && tex_size == 32 &&
            native.pbe == 32 && pbe_size == 32,
      };
      const size_t written = write_storage_image_view_desc_one(
         &ctx, pDescriptorInfo->data.pStorageImage, pDescriptor,
         MIN2(dataSize, UINT32_MAX));
      hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
      return;
   }

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const bool storage = (type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
      const VkDescriptorAddressInfoEXT *info =
         storage ? pDescriptorInfo->data.pStorageTexelBuffer
                 : pDescriptorInfo->data.pUniformTexelBuffer;
      const size_t record_size =
         agx_chip_agx3_path(dev->dev.chip)
            ? AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE
            : hk_storage_image_descriptor_layout(
                 agx_chip_descriptor_generation(dev->dev.chip))
                 .stride;
      if (likely(record_size <= dataSize)) {
         hk_texel_buffer_descriptor(dev, info, storage, pDescriptor);
         hk_get_descriptor_zero_tail(pDescriptor, record_size, dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   default:
      memset(pDescriptor, 0, dataSize);
      return;
   }
}
