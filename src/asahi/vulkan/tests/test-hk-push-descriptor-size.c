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
#if SIZE_MAX > UINT32_MAX
   assert(mock_bo_alloc_calls >= 1);
   assert(mock_bo_alloc_last_size == (UINT64_C(1) << 32));
#else
   assert(mock_bo_alloc_calls == 0);
#endif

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
#if SIZE_MAX > UINT32_MAX
   assert(mock_bo_alloc_calls >= 1);
   assert(mock_bo_alloc_last_size == (UINT64_C(1) << 32));
#else
   assert(mock_bo_alloc_calls == 0);
#endif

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

static size_t cap_alloc_last_size;

static void *VKAPI_PTR
cap_alloc_cb(void *pUserData, size_t size, size_t alignment,
             VkSystemAllocationScope allocationScope)
{
   (void)pUserData;
   (void)allocationScope;
   cap_alloc_last_size = size;
   if (size > 64u * 1024u)
      return NULL;
   const size_t align = MAX2(alignment, sizeof(void *));
   void *ptr = NULL;
   if (posix_memalign(&ptr, align, MAX2(size, (size_t)1)) != 0)
      return NULL;
   return ptr;
}

static void *VKAPI_PTR
cap_realloc_cb(void *pUserData, void *pOriginal, size_t size, size_t alignment,
               VkSystemAllocationScope allocationScope)
{
   (void)pUserData;
   (void)alignment;
   (void)allocationScope;
   if (size > 64u * 1024u)
      return NULL;
   return realloc(pOriginal, size);
}

static void VKAPI_PTR
cap_free_cb(void *pUserData, void *pMemory)
{
   (void)pUserData;
   free(pMemory);
}

static void
init_minimal_device(enum agx_chip chip, struct hk_instance **instance_out,
                    struct hk_physical_device **pdev_out,
                    struct hk_device **dev_out)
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
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   *instance_out = instance;
   *pdev_out = pdev;
   *dev_out = dev;
}

static void
finish_minimal_device(struct hk_instance *instance,
                      struct hk_physical_device *pdev, struct hk_device *dev)
{
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   mtx_destroy(&instance->vk.debug_report.callbacks_mutex);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&instance->vk.base);
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_dynamic_buffer_bounds(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutBinding ssbo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   const VkDescriptorSetLayoutCreateInfo ssbo_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &ssbo_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   VkDescriptorSetLayout ssbo_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);
   assert(hk_CreateDescriptorSetLayout(vk_dev, &ssbo_ci, NULL, &ssbo_layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);
   struct hk_descriptor_set_layout *ssbo_layout =
      hk_descriptor_set_layout_from_handle(ssbo_layout_h);

   const size_t dyn_set_size =
      sizeof(struct hk_descriptor_set) + sizeof(struct hk_buffer_address);
   const size_t non_dyn_set_size = sizeof(struct hk_descriptor_set);
   const size_t canary_len = 128;

   uint8_t *dyn_src_mem = malloc(dyn_set_size + canary_len);
   uint8_t *dyn_dst_mem = malloc(dyn_set_size + canary_len);
   uint8_t *non_dyn_dst_mem = malloc(non_dyn_set_size + canary_len);
   assert(dyn_src_mem && dyn_dst_mem && non_dyn_dst_mem);

   struct hk_descriptor_set *dyn_src = (struct hk_descriptor_set *)dyn_src_mem;
   struct hk_descriptor_set *dyn_dst = (struct hk_descriptor_set *)dyn_dst_mem;
   struct hk_descriptor_set *non_dyn_dst =
      (struct hk_descriptor_set *)non_dyn_dst_mem;
   uint8_t *dyn_src_canary = dyn_src_mem + dyn_set_size;
   uint8_t *dyn_dst_canary = dyn_dst_mem + dyn_set_size;
   uint8_t *non_dyn_dst_canary = non_dyn_dst_mem + non_dyn_set_size;

   memset(dyn_src_mem, 0, dyn_set_size);
   memset(dyn_src_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &dyn_src->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   dyn_src->layout = dyn_layout;

   memset(dyn_dst_mem, 0, dyn_set_size);
   memset(dyn_dst_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &dyn_dst->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   dyn_dst->layout = dyn_layout;

   uint8_t ssbo_mem[64];
   memset(ssbo_mem, CANARY, sizeof(ssbo_mem));
   memset(non_dyn_dst_mem, 0, non_dyn_set_size);
   memset(non_dyn_dst_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &non_dyn_dst->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   non_dyn_dst->layout = ssbo_layout;
   non_dyn_dst->mapped_ptr = ssbo_mem;
   non_dyn_dst->size = sizeof(ssbo_mem);

   struct hk_buffer bufs[2] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&dev->vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].vk.device_address = UINT64_C(0x40000000) + i * 0x10000;
      bufs[i].vk.size = 512;
   }
   const VkDescriptorBufferInfo infos[2] = {
      {.buffer = hk_buffer_to_handle(&bufs[0]), .offset = 0, .range = 256},
      {.buffer = hk_buffer_to_handle(&bufs[1]), .offset = 0, .range = 512},
   };

   /* 1. Oversized dynamic buffer write must clamp to dynamic_descriptor_count
    * and never overwrite trailing heap memory past dynamic_buffers[]. */
   const VkWriteDescriptorSet w_over = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(dyn_src),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = infos,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_over, 0, NULL);
   assert(dyn_src->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   assert(dyn_src->dynamic_buffers[0].size == 256);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_src_canary[i] == CANARY);

   /* 2. Wrapping/OOB dstArrayElement must not write past dynamic_buffers[]. */
   const VkWriteDescriptorSet w_wrap = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(dyn_src),
      .dstBinding = 0,
      .dstArrayElement = UINT32_MAX,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &infos[1],
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_wrap, 0, NULL);
   assert(dyn_src->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_src_canary[i] == CANARY);

   /* 3. Dynamic copy past dynamic_descriptor_count and dynamic->non-dynamic
    * copy must not overflow destination dynamic_buffers[]. */
   const VkCopyDescriptorSet copies[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(dyn_src),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(dyn_dst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(dyn_src),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(non_dyn_dst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, ARRAY_SIZE(copies), copies);
   assert(dyn_dst->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_dst_canary[i] == CANARY);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(non_dyn_dst_canary[i] == CANARY);

   for (unsigned i = 0; i < 2; ++i)
      vk_object_base_finish(&bufs[i].vk.base);
   vk_object_base_finish(&non_dyn_dst->base);
   vk_object_base_finish(&dyn_dst->base);
   vk_object_base_finish(&dyn_src->base);
   free(non_dyn_dst_mem);
   free(dyn_dst_mem);
   free(dyn_src_mem);
   vk_descriptor_set_layout_unref(&dev->vk, &ssbo_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_binding_and_var_count_oob(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(vk_dev, &empty_pool_ci, NULL, &pool) ==
          VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);

   /* 1. Variable-count allocate info with NULL pDescriptorCounts (or fewer
    * counts than descriptorSetCount) must not crash or read OOB. */
   const VkDescriptorSetVariableDescriptorCountAllocateInfo null_counts = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = NULL,
   };
   const VkDescriptorSetLayout layouts2[2] = {dyn_layout_h, dyn_layout_h};
   const VkDescriptorSetAllocateInfo alloc_null = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &null_counts,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dyn_layout_h,
   };
   VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(vk_dev, &alloc_null, &sets[0]) ==
          VK_SUCCESS);
   assert(sets[0] != VK_NULL_HANDLE);

   const uint32_t single_count = 0;
   const VkDescriptorSetVariableDescriptorCountAllocateInfo short_counts = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = &single_count,
   };
   const VkDescriptorSetAllocateInfo alloc_short = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &short_counts,
      .descriptorPool = pool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts2,
   };
   VkDescriptorSet sets2[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(vk_dev, &alloc_short, sets2) == VK_SUCCESS);
   assert(sets2[0] != VK_NULL_HANDLE && sets2[1] != VK_NULL_HANDLE);

   /* 2. Out-of-range dstBinding/srcBinding must be ignored without OOB layout
    * indexing or bumping update_seq. */
   struct hk_descriptor_set *set0 = hk_descriptor_set_from_handle(sets[0]);
   const uint32_t seq_before = set0->update_seq;
   const VkDescriptorBufferInfo buf_info = {.buffer = VK_NULL_HANDLE};
   const VkWriteDescriptorSet w_oob_binding = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0],
      .dstBinding = 0x100000u,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buf_info,
   };
   const VkCopyDescriptorSet c_oob_binding = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0],
      .srcBinding = 0x100000u,
      .dstSet = sets[0],
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_oob_binding, 1, &c_oob_binding);
   assert(set0->update_seq == seq_before);

   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);
   struct canaried_push_set *push = calloc(1, sizeof(*push));
   assert(push);
   memset(push->after, CANARY, sizeof(push->after));
   assert(hk_push_descriptor_set_update(&push->set, dyn_layout, 1,
                                        &w_oob_binding));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);

   hk_DestroyDescriptorPool(vk_dev, pool, NULL);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_null_write_and_get_descriptor_bounds(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL,
       NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));

   uint8_t set_mem[256];
   memset(set_mem, CANARY, sizeof(set_mem));
   struct hk_descriptor_set set = {0};
   vk_object_base_init(&dev->vk, &set.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set.layout = layout;
   set.mapped_ptr = set_mem;
   set.size = sizeof(set_mem);

   /* 1. Missing pNext or NULL payload pointers must not dereference NULL. */
   const VkWriteDescriptorSet null_writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .descriptorCount = 16,
         .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
         .pNext = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
         .pNext = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 2,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = NULL,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(null_writes), null_writes, 0,
                           NULL);
   for (unsigned i = 0; i < sizeof(set_mem); ++i)
      assert(set_mem[i] == CANARY);

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));
   assert(hk_push_descriptor_set_update(&push->set, layout,
                                        ARRAY_SIZE(null_writes), null_writes));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);

   /* 2. Undersized dataSize on texel buffer descriptors or unsupported types
    * in vkGetDescriptorEXT must zero [0..dataSize) without overflowing past
    * pDescriptor + dataSize or aborting. */
   struct {
      uint8_t out[16];
      uint8_t canary[128];
   } small;
   const VkDescriptorType texel_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_MAX_ENUM,
   };
   for (unsigned t = 0; t < ARRAY_SIZE(texel_types); ++t) {
      memset(small.out, 0x5a, sizeof(small.out));
      memset(small.canary, CANARY, sizeof(small.canary));
      const VkDescriptorGetInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = texel_types[t],
      };
      hk_GetDescriptorEXT(vk_dev, &info, sizeof(small.out), small.out);
      for (unsigned i = 0; i < sizeof(small.out); ++i)
         assert(small.out[i] == 0);
      for (unsigned i = 0; i < sizeof(small.canary); ++i)
         assert(small.canary[i] == CANARY);
   }

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_storage_backing_cross_binding_invalidation(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &ci, NULL, &layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *layout =
      hk_descriptor_set_layout_from_handle(layout_h);
   assert(layout->binding[0].offset == 0);
   assert(layout->binding[0].stride == sizeof(struct hk_buffer_address));
   assert(layout->binding[1].offset == sizeof(struct hk_buffer_address));

   uint8_t set_mem[64] = {0};
   struct hk_descriptor_set set = {0};
   vk_object_base_init(&dev->vk, &set.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set.layout = layout;
   set.mapped_ptr = set_mem;
   set.size = sizeof(set_mem);
   set.storage_backings = calloc(layout->binding_count,
                                 sizeof(*set.storage_backings));
   assert(set.storage_backings);

   struct hk_buffer bufs[3] = {0};
   for (unsigned i = 0; i < 3; ++i) {
      vk_object_base_init(&dev->vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].vk.device_address = UINT64_C(0x50000000) + i * 0x10000;
      bufs[i].vk.size = 1024;
      bufs[i].storage_backing_handle = 0x10 + i;
      bufs[i].storage_backing_offset = i * 64;
   }

   const VkDescriptorBufferInfo info0 = {
      .buffer = hk_buffer_to_handle(&bufs[0]), .offset = 0, .range = 1024};
   const VkDescriptorBufferInfo info1 = {
      .buffer = hk_buffer_to_handle(&bufs[1]), .offset = 0, .range = 1024};
   const VkDescriptorBufferInfo info2 = {
      .buffer = hk_buffer_to_handle(&bufs[2]), .offset = 0, .range = 1024};

   const VkWriteDescriptorSet init_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &info0,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &info1,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(init_writes), init_writes, 0,
                           NULL);

   struct hk_storage_backing backing = {0};
   assert(hk_descriptor_set_storage_backing(&set, 1, &backing));
   assert(backing.handle == bufs[1].storage_backing_handle);

   /* 1. Single-element cross-binding write (dstBinding=0, dstArrayElement=1)
    * overwrites binding 1's descriptor bytes and must invalidate binding 1's
    * cached storage backing rather than leaving bufs[1] stale. */
   const VkWriteDescriptorSet cross_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .dstArrayElement = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info2,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &cross_write, 0, NULL);
   assert(!hk_descriptor_set_storage_backing(&set, 1, &backing));

   /* Re-seed binding 1, then overwrite it via single-element cross-binding
    * copy (dstBinding=0, dstArrayElement=1, descriptorCount=1). */
   hk_UpdateDescriptorSets(vk_dev, 1, &init_writes[1], 0, NULL);
   assert(hk_descriptor_set_storage_backing(&set, 1, &backing));
   assert(backing.handle == bufs[1].storage_backing_handle);

   const VkCopyDescriptorSet cross_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&set),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .dstArrayElement = 1,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &cross_copy);
   assert(!hk_descriptor_set_storage_backing(&set, 1, &backing));

   for (unsigned i = 0; i < 3; ++i)
      vk_object_base_finish(&bufs[i].vk.base);
   free(set.storage_backings);
   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_memsize_overflow_and_push_template_dyn(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   dev->vk.alloc = (VkAllocationCallbacks){
      .pfnAllocation = cap_alloc_cb,
      .pfnReallocation = cap_realloc_cb,
      .pfnFree = cap_free_cb,
   };
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(vk_dev, &empty_pool_ci, NULL, &pool) ==
          VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);

   /* 1. dynamic_descriptor_count * sizeof(hk_buffer_address) == 2^32 must NOT
    * wrap 32-bit mem_size down to sizeof(hk_descriptor_set) and succeed. */
   const uint32_t saved_dyn = dyn_layout->vk.dynamic_descriptor_count;
   dyn_layout->vk.dynamic_descriptor_count =
      (uint32_t)((UINT64_C(1) << 32) / sizeof(struct hk_buffer_address));
   const VkDescriptorSetAllocateInfo alloc_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dyn_layout_h,
   };
   VkDescriptorSet set_h = VK_NULL_HANDLE;
   cap_alloc_last_size = 0;
   const VkResult res = hk_AllocateDescriptorSets(vk_dev, &alloc_ci, &set_h);
   dyn_layout->vk.dynamic_descriptor_count = saved_dyn;
   assert(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(set_h == VK_NULL_HANDLE);
   assert(cap_alloc_last_size > UINT32_MAX || cap_alloc_last_size == 0);

   /* 2. Push descriptor template update must ignore dynamic buffer entries
    * rather than writing past the stack-allocated temporary hk_descriptor_set. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } tmpl_box = {0};
   tmpl_box.tmpl.entry_count = 1;
   tmpl_box.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.device_address = UINT64_C(0x60000000);
   buf.vk.size = 256;
   const VkDescriptorBufferInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .offset = 0,
      .range = 256,
   };
   struct canaried_push_set *push = calloc(1, sizeof(*push));
   assert(push);
   memset(push->after, CANARY, sizeof(push->after));
   assert(hk_push_descriptor_set_update_template(&push->set, dyn_layout,
                                                 &tmpl_box.tmpl, &info));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);
   vk_object_base_finish(&buf.vk.base);

   hk_DestroyDescriptorPool(vk_dev, pool, NULL);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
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
                                  AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                                  AGX_CHIP_G18G};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (!only || strcmp(only, "push-size") == 0)
         check_chip(chips[i], samplers);
      if (!only || strcmp(only, "push-inline") == 0)
         check_push_inline_uniform_and_empty_writes(chips[i]);
      if (!only || strcmp(only, "offset-wrap") == 0)
         check_desc_offset_wraparound(chips[i]);
      if (!only || strcmp(only, "pool-overflow") == 0)
         check_pool_and_variable_set_size_overflow(chips[i]);
      if (!only || strcmp(only, "dynamic-oob") == 0)
         check_dynamic_buffer_bounds(chips[i]);
      if (!only || strcmp(only, "binding-and-var-oob") == 0)
         check_binding_and_var_count_oob(chips[i]);
      if (!only || strcmp(only, "null-and-getdesc") == 0)
         check_null_write_and_get_descriptor_bounds(chips[i]);
      if (!only || strcmp(only, "storage-backing-stale") == 0)
         check_storage_backing_cross_binding_invalidation(chips[i]);
      if (!only || strcmp(only, "memsize-and-push-template") == 0)
         check_memsize_overflow_and_push_template_dyn(chips[i]);
   }

   printf("PASS: push descriptor size/inline/offset-wrap and descriptor set "
          "bounds/backing/overflow checks on %zu chips\n",
          ARRAY_SIZE(chips));
   return 0;
}
