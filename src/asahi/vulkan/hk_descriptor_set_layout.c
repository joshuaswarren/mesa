/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "asahi/lib/agx_abi.h"

#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_native_descriptor.h"

#include "util/blob.h"
#include "vk_pipeline_layout.h"

static bool
binding_has_immutable_samplers(const VkDescriptorSetLayoutBinding *binding)
{
   switch (binding->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return binding->pImmutableSamplers != NULL;

   default:
      return false;
   }
}

static bool
hk_descriptor_type_valid(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return true;
   default:
      return false;
   }
}

static bool
hk_binding_is_vs_image(VkShaderStageFlags stage_flags, VkDescriptorType type)
{
   return (stage_flags & VK_SHADER_STAGE_VERTEX_BIT) &&
          (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
           type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
           type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
           type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT);
}

/* Converted immutable samplers reserve one native record per image plane. */
static unsigned
binding_plane_count(const VkDescriptorSetLayoutBinding *binding)
{
   unsigned planes = 1;
   if (binding_has_immutable_samplers(binding)) {
      for (uint32_t i = 0; i < binding->descriptorCount; i++) {
         VK_FROM_HANDLE(hk_sampler, sampler, binding->pImmutableSamplers[i]);
         if (sampler && sampler->vk.ycbcr_conversion)
            planes = MAX2(planes, vk_format_get_plane_count(
                                     sampler->vk.ycbcr_conversion->state.format));
      }
   }
   return planes;
}

bool
hk_descriptor_stride_align_for_type(
   const struct hk_physical_device *pdev, VkDescriptorType type,
   const VkMutableDescriptorTypeListEXT *type_list, uint32_t *stride,
   uint32_t *alignment)
{
   if (!pdev || !stride || !alignment)
      return false;

   *stride = 0;
   *alignment = 0;

   const unsigned generation = agx_chip_descriptor_generation(pdev->dev.chip);
   const bool agx2 = hk_descriptor_generation_is_agx2(generation);

   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      /* TODO: How do samplers work? */
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      *stride = hk_sampled_image_descriptor_layout(generation).stride;
      /* Preserve the upstream AGX2 descriptor-set ABI. The native AGX3
       * layout uses a smaller alignment, which must not change G13/G14
       * binding offsets or the alignment inferred by descriptor lowering.
       */
      *alignment = agx2 ? *stride : 8;
      break;

   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      *stride = hk_storage_image_descriptor_layout(
                   agx_chip_descriptor_generation(pdev->dev.chip)).stride;
      /* G18G uses the same 96-byte record: without it the image-atomic
       * sideband (+72) did not fit the bare 64-byte texture/PBE pair, the
       * shader read zero tile geometry there, and atomics addressed the
       * twiddled image row-major. */
      if (agx_chip_agx3_path(pdev->dev.chip)) {
         *stride += HK_G17P_STORAGE_SW_SIZE;
         /* imgwci addresses PBE records in a heap, and stores treat the
          * descriptor set as that heap. The PBE descriptor starts 32 bytes
          * into the combined texture/PBE record, so both the binding offset
          * and every array stride must keep it on a record boundary. Without
          * this, an SSBO followed by a storage image places the PBE at +48
          * and stores silently target the wrong block. */
         *alignment = HK_G17P_STORAGE_ALIGNMENT;
         *stride = HK_G17P_STORAGE_STRIDE;
      } else {
         *alignment = 8;
      }
      break;

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      *stride = hk_storage_image_descriptor_layout(
                   agx_chip_descriptor_generation(pdev->dev.chip)).stride;
      /* Native texture/PBE records occupy 64 bytes, followed by the two
       * heap indices and 24 bytes of buffer size/offset/address metadata.
       * The shader must never decode AGX2 software fields from Gen9 bytes.
       */
      if (agx_chip_agx3_path(pdev->dev.chip)) {
         *stride = AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE;
         /* Texel-buffer stores address the PBE through the set's PBE heap,
          * like storage images. */
         *alignment = HK_G17P_STORAGE_ALIGNMENT;
      } else {
         *alignment = 8;
      }
      break;

   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      *stride = *alignment = sizeof(struct hk_buffer_address);
      break;

   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      *stride = *alignment = 0; /* These don't take up buffer space */
      break;

   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      /* An acceleration structure descriptor is nothing but the address of
       * its BVH: the traversal walks it with plain global loads, so there is
       * no hardware descriptor and no bounds information to carry. */
      *stride = *alignment = sizeof(uint64_t);
      break;

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      *stride = 1; /* Array size is bytes */
      *alignment = HK_MIN_UBO_ALIGNMENT;
      break;

   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      if (type_list == NULL || type_list->descriptorTypeCount == 0) {
         if (agx2) {
            *stride = *alignment =
               hk_sampled_image_descriptor_layout(generation).stride;
         } else {
            *stride = HK_MAX_DESCRIPTOR_SIZE;
            *alignment = agx_chip_agx3_path(pdev->dev.chip)
                            ? HK_G17P_STORAGE_ALIGNMENT
                            : 8;
         }
         break;
      }

      if (type_list->pDescriptorTypes == NULL)
         return false;

      for (unsigned i = 0; i < type_list->descriptorTypeCount; i++) {
         const VkDescriptorType elem_type = type_list->pDescriptorTypes[i];
         /* Nested MUTABLE_EXT would recurse indefinitely and dynamic buffers
          * have zero stride/alignment (invalid in a mutable type list). */
         if (elem_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
             vk_descriptor_type_is_dynamic(elem_type)) {
            *stride = 0;
            *alignment = 0;
            return false;
         }
         uint32_t desc_stride = 0, desc_align = 0;
         if (!hk_descriptor_stride_align_for_type(pdev, elem_type, NULL,
                                                  &desc_stride, &desc_align)) {
            *stride = 0;
            *alignment = 0;
            return false;
         }
         *stride = MAX2(*stride, desc_stride);
         *alignment = MAX2(*alignment, desc_align);
      }

      if (*stride == 0 || !util_is_power_of_two_nonzero(*alignment)) {
         *stride = 0;
         *alignment = 0;
         return false;
      }
      *stride = align(*stride, *alignment);
      break;

   default:
      return false;
   }

   if (*stride > HK_MAX_DESCRIPTOR_SIZE ||
       (*stride > 0 && !util_is_power_of_two_nonzero(*alignment))) {
      *stride = 0;
      *alignment = 0;
      return false;
   }

   return true;
}

/* Applications place descriptor buffer arrays at the reported descriptor
 * sizes and copy descriptors of those sizes themselves. vkd3d-proton copies
 * only 4, 8, 16, 32, 48, 64 and 128 bytes: for the G17P 72- and 96-byte
 * records it has no copy, never maps its sampler and resource heaps, and
 * writes the first descriptor through NULL. So descriptor buffers take every
 * record at the next power of two, which the reported sizes and the strides
 * of descriptor buffer layouts both use. A push layout's memory is the
 * driver's own, so it keeps the packed stride.
 */
static uint32_t
hk_descriptor_buffer_stride(uint32_t stride)
{
   return stride > 1 ? util_next_power_of_two(stride) : stride;
}

bool
hk_descriptor_stride_align_for_layout(
   const struct hk_physical_device *pdev, VkDescriptorSetLayoutCreateFlags flags,
   VkDescriptorType type, const VkMutableDescriptorTypeListEXT *type_list,
   uint32_t *stride, uint32_t *alignment)
{
   if (!hk_descriptor_stride_align_for_type(pdev, type, type_list, stride,
                                            alignment))
      return false;

   /* In a descriptor buffer, element i of a mutable binding sits at i times
    * the largest descriptor size of its types (VK_EXT_descriptor_buffer),
    * with no padding to their largest alignment. The alignment the hardware
    * needs, the 32-byte PBE record of storage images and texel buffers,
    * belongs to types of the largest size, so every element keeps it.
    */
   if ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) &&
       type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT && type_list != NULL &&
       type_list->descriptorTypeCount > 0) {
      uint32_t max_stride = 0;
      for (unsigned i = 0; i < type_list->descriptorTypeCount; i++) {
         uint32_t desc_stride = 0, desc_align = 0;
         if (!hk_descriptor_stride_align_for_type(
                pdev, type_list->pDescriptorTypes[i], NULL, &desc_stride,
                &desc_align)) {
            *stride = 0;
            *alignment = 0;
            return false;
         }
         max_stride = MAX2(max_stride, desc_stride);
      }
      *stride = max_stride;
   }

   if ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) &&
       !(flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR))
      *stride = hk_descriptor_buffer_stride(*stride);

   return true;
}

uint32_t
hk_descriptor_buffer_size(const struct agx_device *dev, VkDescriptorType type)
{
   if (!dev)
      return 0;

   const struct hk_physical_device *pdev =
      container_of(dev, struct hk_physical_device, dev);
   uint32_t stride = 0, alignment = 0;
   if (!hk_descriptor_stride_align_for_type(pdev, type, NULL, &stride,
                                            &alignment))
      return 0;
   return hk_descriptor_buffer_stride(stride);
}

static void
hk_descriptor_set_layout_destroy(struct vk_device *vk_dev,
                                 struct vk_descriptor_set_layout *vk_layout)
{
   struct hk_descriptor_set_layout *layout =
      vk_to_hk_descriptor_set_layout(vk_layout);

   vk_free(&vk_dev->alloc, layout->embedded_samplers);
   vk_descriptor_set_layout_destroy(vk_dev, vk_layout);
}

/* Embedded immutable samplers have no descriptor buffer: keep their
 * descriptors with the layout for the command buffer to upload at bind. */
static VkResult
hk_descriptor_set_layout_embed_samplers(struct hk_device *dev,
                                        struct hk_descriptor_set_layout *layout)
{
   const uint32_t size =
      MAX2(layout->non_variable_descriptor_buffer_size, HK_MIN_UBO_ALIGNMENT);
   layout->embedded_samplers = vk_zalloc(&dev->vk.alloc, size, 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!layout->embedded_samplers)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct hk_descriptor_set_binding_layout *binding =
         &layout->binding[b];
      if (binding->type != VK_DESCRIPTOR_TYPE_SAMPLER ||
          binding->immutable_samplers == NULL)
         continue;

      if (binding->offset > size ||
          (uint64_t)binding->array_size * binding->stride >
             size - binding->offset)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      for (uint32_t i = 0; i < binding->array_size; i++) {
         if (!binding->immutable_samplers[i])
            continue;
         const VkSampler sampler =
            hk_sampler_to_handle(binding->immutable_samplers[i]);
         const VkDescriptorGetInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_SAMPLER,
            .data.pSampler = &sampler,
         };
         hk_GetDescriptorEXT(
            hk_device_to_handle(dev), &info, binding->stride,
            (uint8_t *)layout->embedded_samplers + binding->offset +
               (size_t)i * binding->stride);
      }
   }
   return VK_SUCCESS;
}

static const VkMutableDescriptorTypeListEXT *
hk_descriptor_get_type_list(VkDescriptorType type,
                            const VkMutableDescriptorTypeCreateInfoEXT *info,
                            const uint32_t info_idx)
{
   const VkMutableDescriptorTypeListEXT *type_list = NULL;
   if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT && info != NULL &&
       info_idx < info->mutableDescriptorTypeListCount &&
       info->pMutableDescriptorTypeLists != NULL) {
      type_list = &info->pMutableDescriptorTypeLists[info_idx];
   }
   return type_list;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDescriptorSetLayout(VkDevice device,
                             const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (pSetLayout)
      *pSetLayout = VK_NULL_HANDLE;
   if (!dev || !pCreateInfo || !pSetLayout)
      return dev ? vk_error(dev, VK_ERROR_INITIALIZATION_FAILED)
                 : VK_ERROR_INITIALIZATION_FAILED;
   if (pCreateInfo->bindingCount > 0 && !pCreateInfo->pBindings)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   struct hk_physical_device *pdev = hk_device_physical(dev);

   uint32_t num_bindings = 0;
   uint32_t immutable_sampler_count = 0;
   for (uint32_t j = 0; j < pCreateInfo->bindingCount; j++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[j];
      if (!hk_descriptor_type_valid(binding->descriptorType))
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      if (binding->binding == UINT32_MAX)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      num_bindings = MAX2(num_bindings, binding->binding + 1);

      /* From the Vulkan 1.1.97 spec for VkDescriptorSetLayoutBinding:
       *
       *    "If descriptorType specifies a VK_DESCRIPTOR_TYPE_SAMPLER or
       *    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER type descriptor, then
       *    pImmutableSamplers can be used to initialize a set of immutable
       *    samplers. [...]  If descriptorType is not one of these descriptor
       *    types, then pImmutableSamplers is ignored.
       *
       * We need to be careful here and only parse pImmutableSamplers if we
       * have one of the right descriptor types.
       */
      if (binding_has_immutable_samplers(binding)) {
         if (binding->descriptorCount > UINT32_MAX - immutable_sampler_count)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         immutable_sampler_count += binding->descriptorCount;
      }
   }

   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct hk_descriptor_set_layout, layout, 1);
   VK_MULTIALLOC_DECL(&ma, struct hk_descriptor_set_binding_layout, bindings,
                      num_bindings);
   VK_MULTIALLOC_DECL(&ma, struct hk_sampler *, samplers,
                      immutable_sampler_count);

   if (!vk_descriptor_set_layout_multizalloc(&dev->vk, &ma, pCreateInfo))
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->vk.destroy = hk_descriptor_set_layout_destroy;

   layout->binding_count = num_bindings;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(pdev->dev.chip);
   layout->native_sampler_indices = agx_chip_agx3_path(pdev->dev.chip);
   layout->border_swizzle_from_image =
      agx_chip_has_border_color_swizzle_from_image(pdev->dev.chip);
   const VkDescriptorBindingFlags late_binding_flags =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   layout->has_update_after_bind =
      (pCreateInfo->flags &
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;

   for (uint32_t j = 0; j < pCreateInfo->bindingCount; j++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[j];
      uint32_t b = binding->binding;
      /* Reject duplicate binding numbers rather than silently overwriting the
       * earlier entry in the sort table. */
      if (layout->binding[b].immutable_samplers != NULL) {
         for (uint32_t k = 0; k < num_bindings; k++)
            layout->binding[k].immutable_samplers = NULL;
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }
      /* We temporarily store pCreateInfo->pBindings[] index (plus one) in the
       * immutable_samplers pointer.  This provides us with a quick-and-dirty
       * way to sort the bindings by binding number.
       */
      layout->binding[b].immutable_samplers = (void *)(uintptr_t)(j + 1);
   }

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);

   uint64_t buffer_size = 0;
   uint64_t max_variable_size = 0;
   uint32_t dynamic_buffer_count = 0;
   for (uint32_t b = 0; b < num_bindings; b++) {
      /* We stashed the pCreateInfo->pBindings[] index (plus one) in the
       * immutable_samplers pointer.  Check for NULL (empty binding) and then
       * reset it and compute the index.
       */
      if (layout->binding[b].immutable_samplers == NULL)
         continue;
      const uint32_t info_idx =
         (uintptr_t)(void *)layout->binding[b].immutable_samplers - 1;
      layout->binding[b].immutable_samplers = NULL;

      const VkDescriptorSetLayoutBinding *binding =
         &pCreateInfo->pBindings[info_idx];

      VkDescriptorBindingFlags binding_flags = 0;
      if (binding_flags_info && binding_flags_info->pBindingFlags &&
          info_idx < binding_flags_info->bindingCount)
         binding_flags = binding_flags_info->pBindingFlags[info_idx];

      if ((binding_flags &
           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) &&
          (b != num_bindings - 1 ||
           vk_descriptor_type_is_dynamic(binding->descriptorType))) {
         for (uint32_t k = b + 1; k < num_bindings; k++)
            layout->binding[k].immutable_samplers = NULL;
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }

      if (binding->descriptorCount == 0)
         continue;

      layout->binding[b].type = binding->descriptorType;
      layout->binding[b].stage_flags = binding->stageFlags;

      const bool is_vs_image_binding =
         hk_binding_is_vs_image(binding->stageFlags, binding->descriptorType);

      layout->binding[b].flags = binding_flags;
      if (layout->binding[b].flags & late_binding_flags) {
         layout->has_update_after_bind = true;
         if (is_vs_image_binding)
            layout->has_uab_vs_images = true;
      }
      if (is_vs_image_binding &&
          (pCreateInfo->flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
         layout->has_uab_vs_images = true;

      layout->binding[b].array_size = binding->descriptorCount;

      if (!pCreateInfo->flags &&
          binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          !layout->binding[b].flags && binding->descriptorCount == 1)
         layout->has_compute_storage_backing = true;

      if (vk_descriptor_type_is_dynamic(binding->descriptorType)) {
         if (binding->descriptorCount > UINT8_MAX - dynamic_buffer_count) {
            for (uint32_t k = b + 1; k < num_bindings; k++)
               layout->binding[k].immutable_samplers = NULL;
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         layout->binding[b].dynamic_buffer_index = dynamic_buffer_count;
         dynamic_buffer_count += binding->descriptorCount;
      }

      const VkMutableDescriptorTypeListEXT *type_list =
         hk_descriptor_get_type_list(binding->descriptorType, mutable_info,
                                     info_idx);

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_layout(
             pdev, pCreateInfo->flags, binding->descriptorType, type_list,
             &stride, &alignment)) {
         for (uint32_t k = b + 1; k < num_bindings; k++)
            layout->binding[k].immutable_samplers = NULL;
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }

      if (binding_has_immutable_samplers(binding)) {
         layout->has_immutable_samplers = true;
         layout->binding[b].immutable_samplers = samplers;
         for (uint32_t i = 0; i < binding->descriptorCount; i++)
            *samplers++ = hk_sampler_from_handle(binding->pImmutableSamplers[i]);
      }
      const unsigned planes = binding_plane_count(binding);
      if (stride > 0 && planes > UINT16_MAX / stride) {
         for (uint32_t k = b + 1; k < num_bindings; k++)
            layout->binding[k].immutable_samplers = NULL;
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      stride *= planes;

      if (stride > 0) {
         if (stride > UINT16_MAX || !util_is_power_of_two_nonzero(alignment)) {
            for (uint32_t k = b + 1; k < num_bindings; k++)
               layout->binding[k].immutable_samplers = NULL;
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         }

         const uint64_t aligned_size = align64(buffer_size, alignment);
         if (aligned_size < buffer_size || aligned_size > UINT32_MAX) {
            for (uint32_t k = b + 1; k < num_bindings; k++)
               layout->binding[k].immutable_samplers = NULL;
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
         buffer_size = aligned_size;
         layout->binding[b].offset = buffer_size;
         layout->binding[b].stride = stride;

         const uint64_t binding_size =
            (uint64_t)stride * binding->descriptorCount;
         if (layout->binding[b].flags &
             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
            /* From the Vulkan 1.3.256 spec:
             *
             *    VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-pBindingFlags-03004
             *    "If an element of pBindingFlags includes
             *    VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT, then
             *    all other elements of
             *    VkDescriptorSetLayoutCreateInfo::pBindings must have a
             *    smaller value of binding"
             *
             * In other words, it has to be the last binding (checked above).
             */
            max_variable_size = binding_size;
         } else {
            /* the allocation size will be computed at descriptor allocation,
             * but the buffer size will be already aligned as this binding will
             * be the last
             */
            if (binding_size > UINT32_MAX - buffer_size) {
               for (uint32_t k = b + 1; k < num_bindings; k++)
                  layout->binding[k].immutable_samplers = NULL;
               vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
               return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            }
            buffer_size += binding_size;
         }
         if (buffer_size > UINT32_MAX ||
             max_variable_size > UINT32_MAX - buffer_size) {
            for (uint32_t k = b + 1; k < num_bindings; k++)
               layout->binding[k].immutable_samplers = NULL;
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
      }
   }

   layout->non_variable_descriptor_buffer_size = buffer_size;
   layout->max_buffer_size = buffer_size + max_variable_size;
   layout->vk.dynamic_descriptor_count = dynamic_buffer_count;

   hk_descriptor_set_layout_hash(layout);

   if (pCreateInfo->flags &
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT) {
      VkResult result = hk_descriptor_set_layout_embed_samplers(dev, layout);
      if (result != VK_SUCCESS) {
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return result;
      }
   }

   *pSetLayout = hk_descriptor_set_layout_to_handle(layout);

   return VK_SUCCESS;
}

static void
hk_set_variable_count_layout_support(VkDescriptorSetLayoutSupport *pSupport,
                                     uint32_t max_var_count)
{
   vk_foreach_struct(sType, ext, pSupport->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT: {
         VkDescriptorSetVariableDescriptorCountLayoutSupport *vs = ext;
         vs->maxVariableDescriptorCount = max_var_count;
         break;
      }

      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDescriptorSetLayoutSupport(
   VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!pSupport)
      return;
   if (!dev || !pCreateInfo ||
       (pCreateInfo->bindingCount > 0 && !pCreateInfo->pBindings)) {
      pSupport->supported = VK_FALSE;
      hk_set_variable_count_layout_support(pSupport, 0);
      return;
   }

   struct hk_physical_device *pdev = hk_device_physical(dev);

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);

   /* Figure out the maximum alignment up-front.  Otherwise, we need to sort
    * the list of descriptors by binding number in order to get the size
    * accumulation right.
    */
   uint32_t max_align = 0;
   uint32_t max_binding = 0;
   uint32_t variable_binding = 0;
   bool has_variable_binding = false;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];
      const VkMutableDescriptorTypeListEXT *type_list =
         hk_descriptor_get_type_list(binding->descriptorType, mutable_info, i);

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_layout(
             pdev, pCreateInfo->flags, binding->descriptorType, type_list,
             &stride, &alignment)) {
         pSupport->supported = VK_FALSE;
         hk_set_variable_count_layout_support(pSupport, 0);
         return;
      }
      max_align = MAX2(max_align, alignment);
      max_binding = MAX2(max_binding, binding->binding);

      VkDescriptorBindingFlags flags = 0;
      if (binding_flags != NULL && binding_flags->pBindingFlags != NULL &&
          i < binding_flags->bindingCount)
         flags = binding_flags->pBindingFlags[i];

      if (flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
         if (has_variable_binding ||
             vk_descriptor_type_is_dynamic(binding->descriptorType)) {
            pSupport->supported = VK_FALSE;
            hk_set_variable_count_layout_support(pSupport, 0);
            return;
         }
         has_variable_binding = true;
         variable_binding = binding->binding;
      }
   }

   if (has_variable_binding && variable_binding != max_binding) {
      pSupport->supported = VK_FALSE;
      hk_set_variable_count_layout_support(pSupport, 0);
      return;
   }

   uint64_t non_variable_size = 0;
   uint32_t variable_stride = 0;
   uint32_t variable_count = 0;
   bool variable_is_inline_uniform_block = false;
   bool size_overflow = false;
   uint64_t dynamic_buffer_count = 0;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];

      VkDescriptorBindingFlags flags = 0;
      if (binding_flags != NULL && binding_flags->pBindingFlags != NULL &&
          i < binding_flags->bindingCount)
         flags = binding_flags->pBindingFlags[i];

      if (vk_descriptor_type_is_dynamic(binding->descriptorType)) {
         if (binding->descriptorCount > UINT64_MAX - dynamic_buffer_count)
            dynamic_buffer_count = UINT64_MAX;
         else
            dynamic_buffer_count += binding->descriptorCount;
      }

      const VkMutableDescriptorTypeListEXT *type_list =
         hk_descriptor_get_type_list(binding->descriptorType, mutable_info, i);

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_layout(
             pdev, pCreateInfo->flags, binding->descriptorType, type_list,
             &stride, &alignment)) {
         pSupport->supported = VK_FALSE;
         hk_set_variable_count_layout_support(pSupport, 0);
         return;
      }

      const unsigned planes = binding_plane_count(binding);
      if (stride > 0 && planes > UINT16_MAX / stride) {
         pSupport->supported = VK_FALSE;
         hk_set_variable_count_layout_support(pSupport, 0);
         return;
      }
      stride *= planes;

      if (stride > 0) {
         if (stride > UINT16_MAX || !util_is_power_of_two_nonzero(alignment)) {
            pSupport->supported = VK_FALSE;
            hk_set_variable_count_layout_support(pSupport, 0);
            return;
         }

         if (flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
            /* From the Vulkan 1.3.256 spec:
             *
             *    "For the purposes of this command, a variable-sized
             *    descriptor binding with a descriptorCount of zero is treated
             *    as if the descriptorCount is one"
             */
            variable_count = MAX2(1, binding->descriptorCount);
            variable_stride = stride;

            variable_is_inline_uniform_block =
               binding->descriptorType ==
               VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
         } else if (!size_overflow) {
            /* Since we're aligning to the maximum and since this is just a
             * check for whether or not the max buffer size is big enough, we
             * keep non_variable_size aligned to max_align.
             */
            const uint64_t binding_size =
               (uint64_t)stride * binding->descriptorCount;
            if (binding_size > UINT64_MAX - non_variable_size) {
               size_overflow = true;
            } else {
               non_variable_size += binding_size;
               if (max_align > 0) {
                  const uint64_t aligned = align64(non_variable_size, max_align);
                  if (aligned < non_variable_size)
                     size_overflow = true;
                  else
                     non_variable_size = aligned;
               }
            }
         }
      }
   }

   uint64_t buffer_size = non_variable_size;
   if (!size_overflow && variable_stride > 0) {
      const uint64_t var_size = (uint64_t)variable_stride * variable_count;
      if (var_size > UINT64_MAX - buffer_size) {
         size_overflow = true;
      } else {
         buffer_size += var_size;
         if (max_align > 0) {
            const uint64_t aligned = align64(buffer_size, max_align);
            if (aligned < buffer_size)
               size_overflow = true;
            else
               buffer_size = aligned;
         }
      }
   }

   uint32_t max_buffer_size;
   if (pCreateInfo->flags &
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)
      max_buffer_size = HK_PUSH_DESCRIPTOR_SET_SIZE;
   else
      max_buffer_size = HK_MAX_DESCRIPTOR_SET_SIZE;

   pSupport->supported = !size_overflow &&
                         dynamic_buffer_count <= HK_MAX_DYNAMIC_BUFFERS &&
                         buffer_size <= max_buffer_size;

   uint32_t max_var_count = 0;
   if (!size_overflow && variable_stride > 0 &&
       non_variable_size < max_buffer_size) {
      max_var_count = (max_buffer_size - non_variable_size) / variable_stride;
   }
   if (variable_is_inline_uniform_block)
      max_var_count = MIN2(max_var_count, HK_MAX_INLINE_UNIFORM_BLOCK_SIZE);

   hk_set_variable_count_layout_support(pSupport, max_var_count);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDescriptorSetLayoutSizeEXT(VkDevice device,
                                 VkDescriptorSetLayout _layout,
                                 VkDeviceSize *pLayoutSizeInBytes)
{
   if (!pLayoutSizeInBytes)
      return;

   VK_FROM_HANDLE(hk_descriptor_set_layout, layout, _layout);

   *pLayoutSizeInBytes = layout ? layout->max_buffer_size : 0;
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDescriptorSetLayoutBindingOffsetEXT(VkDevice device,
                                          VkDescriptorSetLayout _layout,
                                          uint32_t binding,
                                          VkDeviceSize *pOffset)
{
   if (!pOffset)
      return;

   VK_FROM_HANDLE(hk_descriptor_set_layout, layout, _layout);

   if (!layout || binding >= layout->binding_count) {
      *pOffset = 0;
      return;
   }

   *pOffset = layout->binding[binding].offset;
}

bool
hk_descriptor_set_layout_serialize(struct blob *blob,
                                   const struct hk_descriptor_set_layout *layout)
{
   if (!blob || !layout || layout->embedded_samplers)
      return false;
   for (uint32_t b = 0; b < layout->binding_count; ++b) {
      if (layout->binding[b].immutable_samplers)
         return false;
   }

   blob_write_uint32(blob, layout->vk.flags);
   blob_write_uint32(blob, layout->vk.dynamic_descriptor_count);
   blob_write_uint8(blob, layout->descriptor_generation);
   blob_write_uint8(blob, layout->native_sampler_indices);
   blob_write_uint32(blob, layout->non_variable_descriptor_buffer_size);
   blob_write_uint32(blob, layout->max_buffer_size);
   blob_write_uint32(blob, layout->binding_count);
   for (uint32_t b = 0; b < layout->binding_count; ++b) {
      const struct hk_descriptor_set_binding_layout *binding =
         &layout->binding[b];
      blob_write_uint32(blob, binding->type);
      blob_write_uint32(blob, binding->stage_flags);
      blob_write_uint32(blob, binding->flags);
      blob_write_uint32(blob, binding->array_size);
      blob_write_uint32(blob, binding->offset);
      blob_write_uint16(blob, binding->stride);
      blob_write_uint8(blob, binding->dynamic_buffer_index);
   }
   return !blob->out_of_memory;
}

/* The fewest bytes hk_descriptor_set_layout_serialize() writes per binding. */
#define HK_SERIALIZED_BINDING_MIN_SIZE (5 * sizeof(uint32_t) + sizeof(uint16_t) + 1)

struct hk_descriptor_set_layout *
hk_descriptor_set_layout_deserialize(struct hk_device *dev,
                                     struct blob_reader *blob)
{
   if (!dev || !blob)
      return NULL;

   const enum agx_chip chip = hk_device_physical(dev)->dev.chip;
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = blob_read_uint32(blob),
   };
   const uint32_t dynamic_descriptor_count = blob_read_uint32(blob);
   const uint8_t descriptor_generation = blob_read_uint8(blob);
   const uint8_t native_sampler_indices = blob_read_uint8(blob);
   const uint32_t non_variable_size = blob_read_uint32(blob);
   const uint32_t max_buffer_size = blob_read_uint32(blob);
   const uint32_t binding_count = blob_read_uint32(blob);

   /* Every layout of this device has the generation and sampler indices
    * hk_CreateDescriptorSetLayout() gives it. Reject header values that
    * hk_descriptor_set_layout_serialize() can never emit or that violate
    * layout invariants. */
   if (blob->overrun ||
       (info.flags &
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT) ||
       dynamic_descriptor_count > UINT8_MAX ||
       non_variable_size > max_buffer_size ||
       descriptor_generation != agx_chip_descriptor_generation(chip) ||
       native_sampler_indices != agx_chip_agx3_path(chip) ||
       (size_t)binding_count > (size_t)(blob->end - blob->current) /
                                  HK_SERIALIZED_BINDING_MIN_SIZE ||
       (size_t)binding_count > (SIZE_MAX - sizeof(struct hk_descriptor_set_layout)) /
                                  sizeof(struct hk_descriptor_set_binding_layout))
      return NULL;

   struct hk_descriptor_set_layout *layout = vk_descriptor_set_layout_zalloc(
      &dev->vk,
      sizeof(*layout) + binding_count * sizeof(layout->binding[0]), &info);
   if (!layout)
      return NULL;

   layout->vk.dynamic_descriptor_count = dynamic_descriptor_count;
   layout->vk.destroy = hk_descriptor_set_layout_destroy;
   layout->descriptor_generation = descriptor_generation;
   layout->native_sampler_indices = native_sampler_indices;
   layout->border_swizzle_from_image =
      agx_chip_has_border_color_swizzle_from_image(chip);
   const VkDescriptorBindingFlags late_binding_flags =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
   layout->has_update_after_bind =
      (info.flags &
       VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;
   layout->non_variable_descriptor_buffer_size = non_variable_size;
   layout->max_buffer_size = max_buffer_size;
   layout->binding_count = binding_count;
   for (uint32_t b = 0; b < binding_count; ++b) {
      struct hk_descriptor_set_binding_layout *binding = &layout->binding[b];
      binding->type = blob_read_uint32(blob);
      binding->stage_flags = blob_read_uint32(blob);
      binding->flags = blob_read_uint32(blob);
      binding->array_size = blob_read_uint32(blob);
      binding->offset = blob_read_uint32(blob);
      binding->stride = blob_read_uint16(blob);
      binding->dynamic_buffer_index = blob_read_uint8(blob);
      if (blob->overrun) {
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return NULL;
      }

      if (binding->array_size == 0) {
         if (binding->type || binding->stage_flags || binding->flags ||
             binding->offset || binding->stride || binding->dynamic_buffer_index) {
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return NULL;
         }
         continue;
      }

      if (!hk_descriptor_type_valid(binding->type)) {
         vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
         return NULL;
      }

      if (vk_descriptor_type_is_dynamic(binding->type)) {
         if (binding->stride != 0 || binding->offset != 0 ||
             (binding->flags &
              VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) ||
             (uint64_t)binding->dynamic_buffer_index + binding->array_size >
                dynamic_descriptor_count) {
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return NULL;
         }
      } else {
         const bool is_variable =
            (binding->flags &
             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
         if (binding->stride == 0 || (is_variable && b != binding_count - 1)) {
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return NULL;
         }
         const uint64_t binding_size =
            (uint64_t)binding->stride * binding->array_size;
         const uint32_t limit =
            is_variable ? max_buffer_size : non_variable_size;
         if (binding->offset > limit || binding_size > limit - binding->offset) {
            vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
            return NULL;
         }
      }

      const bool is_vs_image =
         hk_binding_is_vs_image(binding->stage_flags, binding->type);
      if (binding->flags & late_binding_flags) {
         layout->has_update_after_bind = true;
         if (is_vs_image)
            layout->has_uab_vs_images = true;
      }
      if (is_vs_image &&
          (info.flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
         layout->has_uab_vs_images = true;

      if (!info.flags &&
          binding->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          !binding->flags && binding->array_size == 1)
         layout->has_compute_storage_backing = true;
   }

   hk_descriptor_set_layout_hash(layout);
   return layout;
}
