/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Push descriptor layouts at maxPushDescriptors whose immutable samplers
 * convert a multi-planar format, which multiplies the stride by the plane
 * count, fit the push storage, and an update writes only within it; an
 * update whose layout does not fit is refused.
 */
#undef NDEBUG
#include "hk_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "vk_ycbcr_conversion.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CANARY 0xa5

struct canaried_push_set {
   struct hk_push_descriptor_set set;
   uint8_t after[1024];
};

static struct hk_descriptor_set_layout *
create_layout(struct hk_device *dev,
              const VkDescriptorSetLayoutBinding *bindings,
              uint32_t binding_count)
{
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info, NULL,
                                       &handle) == VK_SUCCESS);
   return hk_descriptor_set_layout_from_handle(handle);
}

/* Pushes every element of the combined image sampler bindings of layout,
 * without an image, and checks that the bytes past the layout's, and past the
 * storage, keep their canary. Returns whether the update wrote the last
 * element of the last binding. */
static bool
push_all(struct hk_descriptor_set_layout *layout,
         const VkDescriptorSetLayoutBinding *bindings, uint32_t binding_count)
{
   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   VkDescriptorImageInfo images[128] = {0};
   VkWriteDescriptorSet writes[8];
   uint32_t write_count = 0;
   assert(binding_count <= ARRAY_SIZE(writes));
   for (uint32_t b = 0; b < binding_count; ++b) {
      if (bindings[b].descriptorType !=
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         continue;
      assert(bindings[b].descriptorCount <= ARRAY_SIZE(images));
      writes[write_count++] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = bindings[b].binding,
         .descriptorCount = bindings[b].descriptorCount,
         .descriptorType = bindings[b].descriptorType,
         .pImageInfo = images,
      };
   }
   const bool accepted =
      hk_push_descriptor_set_update(&push->set, layout, write_count, writes);
   assert(accepted == (layout->non_variable_descriptor_buffer_size <=
                       sizeof(push->set.data)));

   const uint32_t size = push->set.size;
   assert(size <= sizeof(push->set.data));
   for (uint32_t i = size; i < sizeof(push->set.data); ++i)
      assert(push->set.data[i] == CANARY);
   for (uint32_t i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   const struct hk_descriptor_set_binding_layout *last =
      &layout->binding[bindings[binding_count - 1].binding];
   const uint32_t last_offset =
      last->offset + (last->array_size - 1) * last->stride;
   bool written = false;
   for (uint32_t i = 0; size && i < last->stride; ++i)
      written |= push->set.data[last_offset + i] != CANARY;

   free(push);
   return written;
}

static void
check_chip(enum agx_chip chip, struct hk_sampler *samplers)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   VkSampler handles[HK_MAX_PUSH_DESCRIPTORS * 4];
   for (unsigned i = 0; i < ARRAY_SIZE(handles); ++i)
      handles[i] = hk_sampler_to_handle(&samplers[i % 2]);

   /* maxPushDescriptors combined image samplers whose immutable samplers
    * convert a three-plane format, and the same after a storage buffer and a
    * storage image, whose alignment pads the samplers' binding. */
   const VkDescriptorSetLayoutBinding full[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, HK_MAX_PUSH_DESCRIPTORS,
       VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   const VkDescriptorSetLayoutBinding mixed[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       HK_MAX_PUSH_DESCRIPTORS - 2, VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   struct {
      const VkDescriptorSetLayoutBinding *bindings;
      uint32_t count;
   } cases[] = {{full, ARRAY_SIZE(full)}, {mixed, ARRAY_SIZE(mixed)}};

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct hk_descriptor_set_layout *layout =
         create_layout(dev, cases[c].bindings, cases[c].count);
      const struct hk_descriptor_set_binding_layout *samplers_binding =
         &layout->binding[cases[c].count - 1];
      const uint32_t native =
         hk_sampled_image_descriptor_layout(layout->descriptor_generation)
            .stride;
      assert(samplers_binding->stride == HK_MAX_PLANES * native);
      assert(layout->non_variable_descriptor_buffer_size <=
             HK_PUSH_DESCRIPTOR_SET_SIZE);
      assert(push_all(layout, cases[c].bindings, cases[c].count));
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   /* A push layout beyond maxPushDescriptors that does not fit is left empty
    * rather than written past the storage. */
   const VkDescriptorSetLayoutBinding over[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ARRAY_SIZE(handles),
       VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, over, ARRAY_SIZE(over));
   assert(layout->non_variable_descriptor_buffer_size >
          HK_PUSH_DESCRIPTOR_SET_SIZE);
   assert(!push_all(layout, over, ARRAY_SIZE(over)));
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static unsigned mock_bo_alloc_calls;
static size_t mock_bo_alloc_last_size;

static struct agx_bo *
mock_bo_alloc_fail(struct agx_device *dev, size_t size, size_t align,
                   enum agx_bo_flags flags, struct agx_va *va)
{
   mock_bo_alloc_calls++;
   mock_bo_alloc_last_size = size;
   if (va)
      agx_va_free(dev, va, false);
   return NULL;
}

static void
check_push_inline_uniform_and_empty_writes(enum agx_chip chip)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL,
       NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));
   const uint32_t inline_off = layout->binding[0].offset;

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   uint8_t payload[32];
   for (unsigned i = 0; i < sizeof(payload); ++i)
      payload[i] = (uint8_t)(0x10 + i);

   const VkWriteDescriptorSetInlineUniformBlock inline_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
      .dataSize = sizeof(payload),
      .pData = payload,
   };
   const VkWriteDescriptorSet write_full = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &inline_write,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = sizeof(payload),
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_full));
   assert(memcmp(push->set.data + inline_off, payload, sizeof(payload)) == 0);
   assert(push->set.data_dirty);

   /* Re-pushing identical inline uniform bytes keeps data_dirty clear. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_full));
   assert(!push->set.data_dirty);

   /* Partial inline uniform write at a non-zero byte offset updates only the
    * addressed slice and marks data_dirty. */
   const uint8_t patch[8] = {0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe};
   const VkWriteDescriptorSetInlineUniformBlock inline_patch = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
      .dataSize = sizeof(patch),
      .pData = patch,
   };
   const VkWriteDescriptorSet write_patch = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &inline_patch,
      .dstBinding = 0,
      .dstArrayElement = 8,
      .descriptorCount = sizeof(patch),
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_patch));
   assert(push->set.data_dirty);
   assert(memcmp(push->set.data + inline_off, payload, 8) == 0);
   assert(memcmp(push->set.data + inline_off + 8, patch, sizeof(patch)) == 0);
   assert(memcmp(push->set.data + inline_off + 16, payload + 16, 16) == 0);

   /* Zero-count writes with NULL pNext must be ignored without dereferencing
    * pNext or dirtying the push set. */
   push->set.data_dirty = false;
   const VkWriteDescriptorSet empty_writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      },
   };
   assert(hk_push_descriptor_set_update(&push->set, layout,
                                        ARRAY_SIZE(empty_writes),
                                        empty_writes));
   assert(!push->set.data_dirty);

   for (uint32_t i = push->set.size; i < sizeof(push->set.data); ++i)
      assert(push->set.data[i] == CANARY);
   for (uint32_t i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static void
check_desc_offset_wraparound(enum agx_chip chip)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));
   const uint32_t stride = layout->binding[0].stride;
   assert(stride == sizeof(struct hk_buffer_address));
   assert((UINT64_C(1) << 32) % stride == 0);

   struct hk_buffer buf0 = {0}, buf_oob = {0};
   vk_object_base_init(&dev->vk, &buf0.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf0.vk.device_address = UINT64_C(0x10000000);
   buf0.vk.size = 256;
   vk_object_base_init(&dev->vk, &buf_oob.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf_oob.vk.device_address = UINT64_C(0x20000000);
   buf_oob.vk.size = 512;

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   const VkDescriptorBufferInfo info0 = {
      .buffer = hk_buffer_to_handle(&buf0),
      .offset = 0,
      .range = 256,
   };
   const VkWriteDescriptorSet w0 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info0,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &w0));
   uint8_t saved[sizeof(struct hk_buffer_address)];
   memcpy(saved, push->set.data + layout->binding[0].offset, sizeof(saved));

   /* An element index whose 32-bit product with stride wraps to 0 must be
    * rejected instead of overwriting element 0. */
   const uint32_t wrap_elem = (uint32_t)((UINT64_C(1) << 32) / stride);
   const VkDescriptorBufferInfo info_oob = {
      .buffer = hk_buffer_to_handle(&buf_oob),
      .offset = 0,
      .range = 512,
   };
   const VkWriteDescriptorSet w_oob = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = wrap_elem,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info_oob,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &w_oob));
   assert(memcmp(push->set.data + layout->binding[0].offset, saved,
                 sizeof(saved)) == 0);

   free(push);
   vk_object_base_finish(&buf_oob.vk.base);
   vk_object_base_finish(&buf0.vk.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static void
check_pool_and_variable_set_size_overflow(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(instance && pdev && dev);
   vk_object_base_init(NULL, &instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance->vk.base.client_visible = true;
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_utils.callbacks);
   mtx_init(&instance->vk.debug_report.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   list_inithead(&dev->dev.bo_cache.lru);
   dev->dev.ops.bo_alloc = mock_bo_alloc_fail;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   /* 1. descriptorCount * stride wraps 32 bits to 0: must attempt a 4 GiB BO
    * allocation and return VK_ERROR_OUT_OF_DEVICE_MEMORY rather than
    * succeeding with bo_size == 0. */
   const uint32_t ssbo_wrap_count =
      (uint32_t)((UINT64_C(1) << 32) / sizeof(struct hk_buffer_address));
   const VkDescriptorPoolSize pool_size_wrap = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = ssbo_wrap_count,
   };
   const VkDescriptorPoolCreateInfo pool_ci_desc_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size_wrap,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   mock_bo_alloc_calls = 0;
   mock_bo_alloc_last_size = 0;
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_desc_wrap,
                                  NULL, &pool) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pool == VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls >= 1);
   assert(mock_bo_alloc_last_size == (UINT64_C(1) << 32));

   /* 2. maxSets * HK_MIN_UBO_ALIGNMENT wraps 32 bits to 0: must attempt a
    * 4 GiB BO allocation and fail instead of succeeding with bo_size == 0. */
   const uint32_t max_sets_wrap =
      (uint32_t)((UINT64_C(1) << 32) / HK_MIN_UBO_ALIGNMENT);
   const VkDescriptorPoolCreateInfo pool_ci_sets_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = max_sets_wrap,
      .poolSizeCount = 0,
      .pPoolSizes = NULL,
   };
   mock_bo_alloc_calls = 0;
   mock_bo_alloc_last_size = 0;
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_sets_wrap,
                                  NULL, &pool) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pool == VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls >= 1);
   assert(mock_bo_alloc_last_size == (UINT64_C(1) << 32));

   /* 3. Variable-count descriptor set allocation where stride * (count + 1)
    * wraps 32 bits to 0 (both count == UINT32_MAX and count == 2^28 - 1) must
    * return VK_ERROR_OUT_OF_POOL_MEMORY rather than succeeding with size 0. */
   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &empty_pool_ci,
                                  NULL, &pool) == VK_SUCCESS);

   const VkDescriptorBindingFlags var_flags =
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_ci = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &var_flags,
   };
   const VkDescriptorSetLayoutBinding var_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo var_layout_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_ci,
      .bindingCount = 1,
      .pBindings = &var_binding,
   };
   VkDescriptorSetLayout var_layout = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &var_layout_ci,
                                       NULL, &var_layout) == VK_SUCCESS);

   const uint32_t bad_var_counts[] = {UINT32_MAX, ssbo_wrap_count - 1};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_var_counts); ++i) {
      const VkDescriptorSetVariableDescriptorCountAllocateInfo var_alloc = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
         .descriptorSetCount = 1,
         .pDescriptorCounts = &bad_var_counts[i],
      };
      const VkDescriptorSetAllocateInfo alloc_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = &var_alloc,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &var_layout,
      };
      VkDescriptorSet set = VK_NULL_HANDLE;
      assert(hk_AllocateDescriptorSets(hk_device_to_handle(dev), &alloc_ci,
                                       &set) == VK_ERROR_OUT_OF_POOL_MEMORY);
      assert(set == VK_NULL_HANDLE);
   }

   vk_descriptor_set_layout_unref(
      &dev->vk, &hk_descriptor_set_layout_from_handle(var_layout)->vk);
   hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   mtx_destroy(&instance->vk.debug_report.callbacks_mutex);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&instance->vk.base);
   free(dev);
   free(pdev);
   free(instance);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   struct vk_ycbcr_conversion conversion = {
      .state.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
   };
   vk_object_base_init(NULL, &conversion.base,
                       VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION);
   struct hk_rc_sampler hw[2] = {{.index = 1}, {.index = 2}};

   /* A converting sampler takes up to two hardware samplers (hk_sampler.c);
    * both counts reach every plane of the binding. */
   struct hk_sampler samplers[2];
   for (unsigned i = 0; i < 2; ++i) {
      samplers[i] = (struct hk_sampler){
         .plane_count = i + 1,
         .planes = {{.hw = &hw[0]}, {.hw = &hw[1]}},
      };
      vk_object_base_init(NULL, &samplers[i].vk.base, VK_OBJECT_TYPE_SAMPLER);
      samplers[i].vk.ycbcr_conversion = &conversion;
      samplers[i].ycbcr = conversion.state;
   }

   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G,
                                  AGX_CHIP_G17P, AGX_CHIP_G17C};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (!only || strcmp(only, "push-size") == 0)
         check_chip(chips[i], samplers);
      if (!only || strcmp(only, "push-inline") == 0)
         check_push_inline_uniform_and_empty_writes(chips[i]);
      if (!only || strcmp(only, "offset-wrap") == 0)
         check_desc_offset_wraparound(chips[i]);
      if (!only || strcmp(only, "pool-overflow") == 0)
         check_pool_and_variable_set_size_overflow(chips[i]);
   }

   printf("PASS: push descriptor size/inline/offset-wrap and descriptor pool/set "
          "overflow checks on %zu chips\n",
          ARRAY_SIZE(chips));
   return 0;
}
