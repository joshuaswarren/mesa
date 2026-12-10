/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify batched cache-clean publication and byte-for-byte descriptor parity
 * for descriptor array updates, templates, push descriptors, immutable sampler
 * allocation, mutable bindings, and vkGetDescriptorEXT across AGX2, Gen9, and
 * Gen10.
 */
#undef NDEBUG
#include "agx_nir.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_descriptor_table.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "util/blob.h"
#include "vk_acceleration_structure.h"
#include "vk_instance.h"
#include "vk_ycbcr_conversion.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_FLUSH_RECORDS 128

struct flush_record {
   void *start;
   size_t size;
   /* update_seq of the seq_sets[] entry the clean starts in, else UINT32_MAX */
   uint32_t seq;
};

struct fence_record {
   unsigned flushes_seen;
   uint32_t seq[2];
};

static struct flush_record flushes[MAX_FLUSH_RECORDS];
static unsigned flush_count;
static struct fence_record fences[MAX_FLUSH_RECORDS];
static unsigned fence_count;
static struct hk_descriptor_set *seq_sets[2];

static uint32_t
seq_at(const void *start)
{
   for (unsigned i = 0; i < ARRAY_SIZE(seq_sets); ++i) {
      const struct hk_descriptor_set *set = seq_sets[i];
      if (set && (const uint8_t *)start >= (const uint8_t *)set->mapped_ptr &&
          (const uint8_t *)start < (const uint8_t *)set->mapped_ptr + set->size)
         return set->update_seq;
   }
   return UINT32_MAX;
}

void __wrap_util_flush_range_no_fence(void *start, size_t size);
void
__wrap_util_flush_range_no_fence(void *start, size_t size)
{
   if (flush_count < MAX_FLUSH_RECORDS) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
      flushes[flush_count].seq = seq_at(start);
   }
   flush_count++;
}

void __wrap_util_post_flush_fence(void);
void
__wrap_util_post_flush_fence(void)
{
   if (fence_count < MAX_FLUSH_RECORDS) {
      fences[fence_count].flushes_seen = flush_count;
      for (unsigned i = 0; i < ARRAY_SIZE(seq_sets); ++i)
         fences[fence_count].seq[i] = seq_sets[i] ? seq_sets[i]->update_seq : UINT32_MAX;
   }
   fence_count++;
}

static void
reset_flushes(void)
{
   flush_count = 0;
   fence_count = 0;
   memset(flushes, 0, sizeof(flushes));
   memset(fences, 0, sizeof(fences));
}

struct test_env {
   struct vk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_image img;
   struct hk_image_view views_1p[4];
   struct hk_image_view views_3p[4];
   struct hk_rc_sampler rc_samplers[4];
   struct hk_sampler samplers_1p[4];
   struct hk_sampler samplers_ycbcr[4];
   struct vk_ycbcr_conversion ycbcr;
   struct hk_buffer buffers[4];
   struct hk_buffer_view bviews[4];
   struct vk_acceleration_structure accels[4];
};

static void
fill_pattern(void *ptr, size_t size, uint8_t seed)
{
   uint8_t *p = ptr;
   for (size_t i = 0; i < size; ++i)
      p[i] = (uint8_t)(seed + i * 13);
}

static struct test_env *
create_env(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = calloc(1, sizeof(*e));
   assert(e);

   vk_object_base_init(NULL, &e->instance.base, VK_OBJECT_TYPE_INSTANCE);
   e->instance.base.client_visible = true;
   list_inithead(&e->instance.debug_utils.callbacks);
   list_inithead(&e->instance.debug_report.callbacks);
   e->pdev.vk.instance = &e->instance;
   e->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &e->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   e->dev.vk.physical = &e->pdev.vk;
   e->dev.dev.chip = chip;
   e->dev.m5_native_as = m5_native_as;
   e->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&e->dev.vk, &e->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   e->img.vk.samples = VK_SAMPLE_COUNT_1_BIT;

   e->ycbcr.state.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
   vk_object_base_init(NULL, &e->ycbcr.base,
                       VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION);

   for (unsigned i = 0; i < 4; ++i) {
      e->rc_samplers[i].index = 10 + i;
      fill_pattern(&e->rc_samplers[i].key, sizeof(e->rc_samplers[i].key),
                   0x10 + i);

      vk_object_base_init(&e->dev.vk, &e->samplers_1p[i].vk.base,
                          VK_OBJECT_TYPE_SAMPLER);
      e->samplers_1p[i].plane_count = 1;
      e->samplers_1p[i].planes[0].hw = &e->rc_samplers[i];
      e->samplers_1p[i].lod_bias_fp16 = 0x3c00 + i;
      e->samplers_1p[i].mip_lod_bias = 0.25f * (float)i;

      vk_object_base_init(&e->dev.vk, &e->samplers_ycbcr[i].vk.base,
                          VK_OBJECT_TYPE_SAMPLER);
      e->samplers_ycbcr[i].plane_count = 1;
      e->samplers_ycbcr[i].planes[0].hw = &e->rc_samplers[i];
      e->samplers_ycbcr[i].vk.ycbcr_conversion = &e->ycbcr;
      e->samplers_ycbcr[i].ycbcr = e->ycbcr.state;

      vk_object_base_init(&e->dev.vk, &e->views_1p[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      e->views_1p[i].vk.image = &e->img.vk;
      e->views_1p[i].vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      e->views_1p[i].vk.swizzle = (VkComponentMapping){
         .r = VK_COMPONENT_SWIZZLE_R,
         .g = VK_COMPONENT_SWIZZLE_G,
         .b = VK_COMPONENT_SWIZZLE_B,
         .a = VK_COMPONENT_SWIZZLE_A,
      };
      e->views_1p[i].plane_count = 1;
      e->views_1p[i].sampled_min_lod_fp16 = 0x1000 + i;
      e->views_1p[i].sampled_min_lod_uint16 = 1 + i;
      e->views_1p[i].planes[0].sampled_heap_index = 100 + i;
      e->views_1p[i].planes[0].input_heap_index = 200 + i;
      e->views_1p[i].planes[0].storage_heap_index = 300 + i;
      e->views_1p[i].planes[0].storage_pbe_valid = true;
      e->views_1p[i].planes[0].storage_atomic_sw = UINT64_C(0x1122334455660000) + i;
      for (unsigned w = 0; w < 4; ++w)
         e->views_1p[i].planes[0].storage_window[w] = 0x400 + i * 4 + w;
      fill_pattern(&e->views_1p[i].planes[0].sampled,
                   sizeof(e->views_1p[i].planes[0].sampled), 0x20 + i);
      fill_pattern(&e->views_1p[i].planes[0].ia,
                   sizeof(e->views_1p[i].planes[0].ia), 0x30 + i);
      fill_pattern(&e->views_1p[i].planes[0].ro_storage,
                   sizeof(e->views_1p[i].planes[0].ro_storage), 0x40 + i);
      fill_pattern(&e->views_1p[i].planes[0].storage,
                   sizeof(e->views_1p[i].planes[0].storage), 0x50 + i);

      vk_object_base_init(&e->dev.vk, &e->views_3p[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      e->views_3p[i].vk.image = &e->img.vk;
      e->views_3p[i].vk.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
      e->views_3p[i].plane_count = 3;
      for (unsigned p = 0; p < 3; ++p) {
         e->views_3p[i].planes[p].sampled_heap_index = 500 + i * 3 + p;
         fill_pattern(&e->views_3p[i].planes[p].sampled,
                      sizeof(e->views_3p[i].planes[p].sampled),
                      0x60 + i * 3 + p);
      }

      vk_object_base_init(&e->dev.vk, &e->buffers[i].vk.base,
                          VK_OBJECT_TYPE_BUFFER);
      e->buffers[i].vk.device_address = UINT64_C(0x10000000) + i * 0x10000;
      e->buffers[i].vk.size = 4096 + i * 256;

      vk_object_base_init(&e->dev.vk, &e->bviews[i].vk.base,
                          VK_OBJECT_TYPE_BUFFER_VIEW);
      fill_pattern(&e->bviews[i].tex, sizeof(e->bviews[i].tex), 0x80 + i);
      fill_pattern(&e->bviews[i].pbe, sizeof(e->bviews[i].pbe), 0x90 + i);
      e->bviews[i].sampled_heap_index = 700 + i;
      e->bviews[i].buffer_metadata = (struct hk_g17p_buffer_texture_metadata){
         .elements = 256 + i,
         .offset_el = i * 4,
         .address = UINT64_C(0x20000000) + i * 0x1000,
      };

      vk_object_base_init(&e->dev.vk, &e->accels[i].base,
                          VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
      e->accels[i].addr = UINT64_C(0x30000000) + i * 0x2000 + 0x100;
   }

   return e;
}

static void
destroy_env(struct test_env *e)
{
   for (unsigned i = 0; i < 4; ++i) {
      vk_object_base_finish(&e->samplers_1p[i].vk.base);
      vk_object_base_finish(&e->samplers_ycbcr[i].vk.base);
      vk_object_base_finish(&e->views_1p[i].vk.base);
      vk_object_base_finish(&e->views_3p[i].vk.base);
      vk_object_base_finish(&e->buffers[i].vk.base);
      vk_object_base_finish(&e->bviews[i].vk.base);
      vk_object_base_finish(&e->accels[i].base);
   }
   vk_object_base_finish(&e->ycbcr.base);
   vk_object_base_finish(&e->dev.vk.base);
   vk_object_base_finish(&e->pdev.vk.base);
   vk_object_base_finish(&e->instance.base);
   free(e);
}

static struct hk_descriptor_set_layout *
create_layout(struct test_env *e, VkDescriptorSetLayoutCreateFlags flags,
              const VkDescriptorSetLayoutBinding *bindings,
              uint32_t binding_count, const void *pNext)
{
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = pNext,
      .flags = flags,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(&e->dev), &info,
                                       NULL, &handle) == VK_SUCCESS);
   return hk_descriptor_set_layout_from_handle(handle);
}

static void
init_set(struct hk_descriptor_set *set, struct hk_descriptor_set_layout *layout,
         uint8_t *buf, uint32_t size, bool cpu_cached)
{
   memset(set, 0, sizeof(*set));
   vk_object_base_init(NULL, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   set->mapped_ptr = buf;
   set->size = size;
   set->cpu_cached = cpu_cached;
}

static void
test_copy_strided_buffer_array(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);
   const VkDescriptorSetLayoutBinding buffer_bindings[] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 3, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   const VkDescriptorSetLayoutBinding mutable_binding = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 3, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkMutableDescriptorTypeListEXT list = {
      .descriptorTypeCount = ARRAY_SIZE(types), .pDescriptorTypes = types,
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1, .pMutableDescriptorTypeLists = &list,
   };
   struct hk_descriptor_set_layout *packed_layout =
      create_layout(e, 0, buffer_bindings, ARRAY_SIZE(buffer_bindings), NULL);
   struct hk_descriptor_set_layout *strided_layout =
      create_layout(e, 0, &mutable_binding, 1, &mutable_info);
   const uint32_t packed_stride = packed_layout->binding[0].stride;
   const uint32_t strided_stride = strided_layout->binding[0].stride;
   assert(packed_stride == sizeof(struct hk_buffer_address));
   assert(strided_stride > packed_stride);

   uint8_t packed[4 * sizeof(struct hk_buffer_address)];
   uint8_t strided[3 * HK_MAX_DESCRIPTOR_SIZE];
   assert(packed_layout->binding[1].offset == 3 * packed_stride);
   assert(strided_layout->binding[0].offset == 0);

   struct hk_descriptor_set dense, strided_set;
   init_set(&dense, packed_layout, packed, sizeof(packed), true);
   init_set(&strided_set, strided_layout, strided,
            (2 * strided_stride) + packed_stride, true);

   e->buffers[0].storage_backing_handle = 42;
   e->buffers[0].storage_backing_offset = 4096;
   const VkDescriptorBufferInfo buffers[] = {
      {.buffer = hk_buffer_to_handle(&e->buffers[0]), .offset = 64, .range = 256},
      {.buffer = hk_buffer_to_handle(&e->buffers[1]), .offset = 128, .range = 512},
      {.buffer = hk_buffer_to_handle(&e->buffers[2]), .offset = 192, .range = 768},
   };

   struct hk_storage_backing backings[ARRAY_SIZE(buffer_bindings)] = {0};
   dense.storage_backings = backings;
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&dense),
      .dstBinding = 1, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = buffers,
   };
   hk_UpdateDescriptorSets(dev, 1, &write, 0, NULL);
   struct hk_storage_backing backing;
   assert(hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(backing.handle == 42 && backing.offset == 4096 + 64);

   /* The last source slot is only as long as the buffer descriptor. */
   write.dstSet = hk_descriptor_set_to_handle(&strided_set);
   write.dstBinding = 0;
   write.descriptorCount = ARRAY_SIZE(buffers);
   hk_UpdateDescriptorSets(dev, 1, &write, 0, NULL);

   memset(packed, 0x6a, 3 * packed_stride);
   VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = write.dstSet, .srcArrayElement = 1,
      .dstSet = hk_descriptor_set_to_handle(&dense), .dstArrayElement = 1,
      .descriptorCount = 2,
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(flush_count == 1 && flushes[0].start == packed + packed_stride &&
          flushes[0].size == 2 * packed_stride);
   assert(packed[0] == 0x6a);
   for (unsigned i = 1; i < 3; i++)
      assert(!memcmp(packed + i * packed_stride, strided + i * strided_stride,
                     packed_stride));
   assert(hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(backing.handle == 42);

   /* The same count starting one slot later overwrites the singleton. */
   copy.dstArrayElement++;
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(!hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(!memcmp(packed + 3 * packed_stride, strided + 2 * strided_stride,
                  packed_stride));

   /* The reverse copy touches the descriptor bytes and preserves the gaps. */
   memset(strided, 0xc5, sizeof(strided));
   copy.srcSet = hk_descriptor_set_to_handle(&dense);
   copy.dstSet = hk_descriptor_set_to_handle(&strided_set);
   copy.dstArrayElement = 1;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(flush_count > 0 && flush_count <= 2);
   for (unsigned i = 1; i < 3; i++) {
      uint8_t *record = strided + i * strided_stride;
      bool published = false;
      for (unsigned j = 0; j < flush_count; j++) {
         uint8_t *start = flushes[j].start;
         published |= start <= record &&
                      start + flushes[j].size >= record + packed_stride;
      }
      assert(published);
      assert(!memcmp(packed + i * packed_stride, record, packed_stride));
      for (unsigned j = packed_stride; j < strided_stride; j++)
         assert(strided[i * strided_stride + j] == 0xc5);
   }

   vk_object_base_finish(&strided_set.base);
   vk_object_base_finish(&dense.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &strided_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &packed_layout->vk);
   destroy_env(e);
}

static void
test_contiguous_array_types(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   VkSampler imm_1p[4];
   for (unsigned i = 0; i < 4; ++i)
      imm_1p[i] = hk_sampler_to_handle(&e->samplers_1p[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, imm_1p},
      {3, VK_DESCRIPTOR_TYPE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {4, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4, VK_SHADER_STAGE_ALL, NULL},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {8, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {10, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf_batch = calloc(1, set_size + 64);
   uint8_t *buf_single = calloc(1, set_size + 64);
   uint8_t *buf_tmpl = calloc(1, set_size + 64);
   assert(buf_batch && buf_single && buf_tmpl);
   memset(buf_batch + set_size, 0xa5, 64);
   memset(buf_single + set_size, 0xa5, 64);
   memset(buf_tmpl + set_size, 0xa5, 64);

   struct hk_descriptor_set set_batch, set_single, set_tmpl;
   init_set(&set_batch, layout, buf_batch, set_size, true);
   init_set(&set_single, layout, buf_single, set_size, true);
   init_set(&set_tmpl, layout, buf_tmpl, set_size, true);

   VkDescriptorImageInfo img_infos[4];
   VkDescriptorBufferInfo buf_infos[4];
   VkBufferView bview_handles[4];
   VkAccelerationStructureKHR accel_handles[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_infos[i] = (VkDescriptorImageInfo){
         .sampler = hk_sampler_to_handle(&e->samplers_1p[i]),
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = i * 64,
         .range = 1024 + i * 64,
      };
      bview_handles[i] = hk_buffer_view_to_handle(&e->bviews[i]);
      accel_handles[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accel_handles,
   };

   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_batch),
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
         w.pTexelBufferView = bview_handles;
      } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                 type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         w.pBufferInfo = buf_infos;
      } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
         w.pNext = &accel_ext;
      } else {
         w.pImageInfo = img_infos;
      }

      reset_flushes();
      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
      assert(flush_count == 1);
      assert(flushes[0].start == buf_batch + layout->binding[b].offset);
      assert(flushes[0].size == (size_t)4 * layout->binding[b].stride);

      /* Compare byte-for-byte with four individual single-element updates. */
      for (unsigned j = 0; j < 4; ++j) {
         VkWriteDescriptorSet single = w;
         VkWriteDescriptorSetAccelerationStructureKHR single_accel = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &accel_handles[j],
         };
         single.dstSet = hk_descriptor_set_to_handle(&set_single);
         single.dstArrayElement = j;
         single.descriptorCount = 1;
         if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
             type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            single.pTexelBufferView = &bview_handles[j];
         else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                  type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            single.pBufferInfo = &buf_infos[j];
         else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            single.pNext = &single_accel;
         else
            single.pImageInfo = &img_infos[j];
         hk_UpdateDescriptorSets(dev, 1, &single, 0, NULL);
      }

      /* Also verify template update produces 1 flush and identical bytes. */
      struct vk_descriptor_update_template *tmpl =
         calloc(1, sizeof(*tmpl) + sizeof(tmpl->entries[0]));
      assert(tmpl);
      vk_object_base_init(&e->dev.vk, &tmpl->base,
                          VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
      tmpl->entry_count = 1;
      tmpl->entries[0] = (struct vk_descriptor_template_entry){
         .type = type,
         .binding = b,
         .array_element = 0,
         .array_count = 4,
         .offset = 0,
         .stride = (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
                      ? sizeof(VkBufferView)
                   : (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                      type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                      ? sizeof(VkDescriptorBufferInfo)
                   : (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
                      ? sizeof(VkAccelerationStructureKHR)
                      : sizeof(VkDescriptorImageInfo),
      };
      const void *tmpl_data =
         (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            ? (const void *)bview_handles
         : (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            ? (const void *)buf_infos
         : (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            ? (const void *)accel_handles
            : (const void *)img_infos;

      reset_flushes();
      hk_UpdateDescriptorSetWithTemplate(
         dev, hk_descriptor_set_to_handle(&set_tmpl),
         vk_descriptor_update_template_to_handle(tmpl), tmpl_data);
      assert(flush_count == 1);
      assert(flushes[0].start == buf_tmpl + layout->binding[b].offset);
      assert(flushes[0].size == (size_t)4 * layout->binding[b].stride);
      vk_object_base_finish(&tmpl->base);
      free(tmpl);
   }

   assert(memcmp(buf_batch, buf_single, set_size) == 0);
   assert(memcmp(buf_tmpl, buf_single, set_size) == 0);
   for (unsigned i = 0; i < 64; ++i) {
      assert(buf_batch[set_size + i] == 0xa5);
      assert(buf_single[set_size + i] == 0xa5);
      assert(buf_tmpl[set_size + i] == 0xa5);
   }

   /* Push descriptor updates must produce zero cache cleans and identical bytes. */
   struct hk_descriptor_set_layout *push_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, bindings,
      ARRAY_SIZE(bindings), NULL);
   struct hk_push_descriptor_set push_set;
   memset(&push_set, 0, sizeof(push_set));
   VkWriteDescriptorSet push_writes[ARRAY_SIZE(bindings)];
   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      push_writes[b] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
         push_writes[b].pTexelBufferView = bview_handles;
      else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
               type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
         push_writes[b].pBufferInfo = buf_infos;
      else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
         push_writes[b].pNext = &accel_ext;
      else
         push_writes[b].pImageInfo = img_infos;
   }
   reset_flushes();
   assert(hk_push_descriptor_set_update(&push_set, push_layout,
                                        ARRAY_SIZE(push_writes), push_writes));
   assert(flush_count == 0);
   assert(memcmp(push_set.data, buf_single,
                 push_layout->non_variable_descriptor_buffer_size) == 0);

   /* vkGetDescriptorEXT must produce zero cache cleans and matching bytes. */
   uint8_t ext_buf[128];
   reset_flushes();
   VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .data.pSampledImage = &img_infos[0],
   };
   hk_GetDescriptorEXT(dev, &get_info, sizeof(ext_buf), ext_buf);
   assert(flush_count == 0);
   assert(memcmp(ext_buf, buf_single + layout->binding[0].offset,
                 layout->binding[0].stride) == 0);

   vk_descriptor_set_layout_unref(&e->dev.vk, &push_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf_batch);
   free(buf_single);
   free(buf_tmpl);
   destroy_env(e);
}

static void
test_mutable_and_ycbcr_gap_safety(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorType mutable_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   const VkMutableDescriptorTypeListEXT mutable_lists[] = {
      {ARRAY_SIZE(mutable_types), mutable_types},
      {0, NULL},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mutable_lists),
      .pMutableDescriptorTypeLists = mutable_lists,
   };
   VkSampler ycbcr_samplers[4];
   for (unsigned i = 0; i < 4; ++i)
      ycbcr_samplers[i] = hk_sampler_to_handle(&e->samplers_ycbcr[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL,
       ycbcr_samplers},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), &mutable_info);

   assert(layout->binding[0].stride == HK_MAX_DESCRIPTOR_SIZE);
   const uint32_t sampled_native =
      hk_sampled_image_descriptor_layout(layout->descriptor_generation).stride;
   assert(layout->binding[1].stride == 3 * sampled_native);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf = aligned_alloc(64, align64(set_size, 64));
   assert(buf);
   memset(buf, 0, align64(set_size, 64));
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size, true);

   VkDescriptorImageInfo img_1p[4], img_3p[4];
   VkDescriptorBufferInfo buf_infos[4], null_buf_infos[4];
   VkBufferView bviews[4];
   VkAccelerationStructureKHR accels[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_1p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
      };
      img_3p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_3p[i]),
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = 0,
         .range = 256,
      };
      null_buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      };
      bviews[i] = hk_buffer_view_to_handle(&e->bviews[i]);
      accels[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }

   /* Mutable SAMPLED_IMAGE (72B in 96B stride): adjacent 96B elements share a
    * 64B cache line (ALIGN_POT(72, 64) == 128 >= 96), so all 4 coalesce into
    * one flush covering [0, 3 * 96 + 72). */
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = img_1p,
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 3 * 96 + 72);

   /* Mutable non-null UNIFORM_BUFFER (16B in 96B stride): 4 separate 16B flushes. */
   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   w.pImageInfo = NULL;
   w.pBufferInfo = buf_infos;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 4);
   for (unsigned i = 0; i < 4; ++i) {
      assert(flushes[i].start == buf + layout->binding[0].offset + i * 96);
      assert(flushes[i].size == sizeof(struct hk_buffer_address));
   }

   /* Mutable null UNIFORM_BUFFER on G17P zeroes full 96B slot: 1 contiguous flush. */
   memset(buf, 0xdd, set_size);
   w.pBufferInfo = null_buf_infos;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 4 * 96);

   /* Mutable ACCELERATION_STRUCTURE_KHR (8B in 96B stride): 4 separate 8B flushes. */
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accels,
   };
   w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
   w.pBufferInfo = NULL;
   w.pNext = &accel_ext;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 4);
   for (unsigned i = 0; i < 4; ++i) {
      assert(flushes[i].start == buf + layout->binding[0].offset + i * 96);
      assert(flushes[i].size == sizeof(uint64_t));
   }

   /* Mutable STORAGE_IMAGE writes full 96B stride: 1 contiguous flush. */
   w.pNext = NULL;
   w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   w.pImageInfo = img_1p;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 4 * 96);

   /* Mutable UNIFORM_TEXEL_BUFFER writes full 96B stride: 1 contiguous flush. */
   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   w.pImageInfo = NULL;
   w.pTexelBufferView = bviews;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 4 * 96);

   /* 3-plane YCbCr binding with 1-plane views (72B in 216B stride): 4 flushes. */
   w.dstBinding = 1;
   w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   w.pTexelBufferView = NULL;
   w.pImageInfo = img_1p;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 4);
   for (unsigned i = 0; i < 4; ++i) {
      assert(flushes[i].start ==
             buf + layout->binding[1].offset + i * 3 * sampled_native);
      assert(flushes[i].size == sampled_native);
   }

   /* 3-plane YCbCr binding with 3-plane views (216B in 216B stride): 1 flush. */
   w.pImageInfo = img_3p;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[1].offset);
   assert(flushes[0].size == (size_t)4 * 3 * sampled_native);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_allocate_immutable_samplers_single_flush(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   VkSampler imm[8];
   for (unsigned i = 0; i < 8; ++i)
      imm[i] = hk_sampler_to_handle(&e->samplers_1p[i % 4]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 8, VK_SHADER_STAGE_ALL, imm},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8, VK_SHADER_STAGE_ALL, imm},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   uint8_t *pool_mem = malloc(4096);
   assert(pool_mem);
   memset(pool_mem, 0xee, 4096);

   struct agx_va va = {.addr = UINT64_C(0x40000000), .size_B = 4096};
   struct agx_bo bo = {.va = &va, .size = 4096};
   struct hk_descriptor_pool pool;
   memset(&pool, 0, sizeof(pool));
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   pool.cpu_cached = true;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout layout_handle = hk_descriptor_set_layout_to_handle(layout);
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 1,
      .pSetLayouts = &layout_handle,
   };
   VkDescriptorSet set_handle = VK_NULL_HANDLE;

   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, &set_handle) == VK_SUCCESS);
   struct hk_descriptor_set *set = hk_descriptor_set_from_handle(set_handle);

   /* Zeroing + 16 immutable samplers must publish in one whole-set clean
    * followed by a single post-flush fence. */
   assert(flush_count == 1);
   assert(fence_count == 1);
   assert(fences[0].flushes_seen == 1);
   assert(flushes[0].start == set->mapped_ptr);
   assert(flushes[0].size == set->size);

   /* Allocating multiple sets in one call cleans each set and fences once. */
   VkDescriptorSetLayout two_layouts[2] = {layout_handle, layout_handle};
   const VkDescriptorSetAllocateInfo two_alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 2,
      .pSetLayouts = two_layouts,
   };
   VkDescriptorSet two_handles[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &two_alloc_info, two_handles) ==
          VK_SUCCESS);
   assert(flush_count == 2);
   assert(fence_count == 1);
   assert(fences[0].flushes_seen == 2);
   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 2,
                         two_handles);

   /* An uncached pool issues neither cleans nor fences on allocation. */
   pool.cpu_cached = false;
   VkDescriptorSet uncached_handle = VK_NULL_HANDLE;
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, &uncached_handle) ==
          VK_SUCCESS);
   assert(flush_count == 0);
   assert(fence_count == 0);
   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 1,
                         &uncached_handle);
   pool.cpu_cached = true;

   /* Verify the initialized sampler bytes match a direct SAMPLER write. */
   const uint32_t stride = layout->binding[0].stride;
   for (unsigned i = 0; i < 8; ++i) {
      const struct hk_sampled_image_descriptor *s0 =
         (const void *)((const uint8_t *)set->mapped_ptr +
                        layout->binding[0].offset + i * stride);
      const struct hk_sampled_image_descriptor *s1 =
         (const void *)((const uint8_t *)set->mapped_ptr +
                        layout->binding[1].offset + i * stride);
      assert(memcmp(s0, s1, sizeof(*s0)) == 0);
      assert(s0->sw.sampler_index ==
             hk_sampler_descriptor_index(layout, e->rc_samplers[i % 4].index));
      assert(s0->sw.clamp_0_sampler_index_or_negative == -1);
      assert(s0->sw.lod_bias_fp16 == e->samplers_1p[i % 4].lod_bias_fp16);
   }

   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 1,
                         &set_handle);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(pool_mem);
   destroy_env(e);
}

/* Reference single-element encoders matching aurora-wip base 8e288e5db so we
 * verify the rewritten encoders produce identical descriptor bytes across
 * AGX2, Gen9, and Gen10 (not merely self-consistency of the new code). */
static uint32_t
ref_8e288e5db_border_swizzle_word(const struct hk_image_view *view)
{
   const VkComponentSwizzle swizzle[4] = {view->vk.swizzle.r, view->vk.swizzle.g,
                                          view->vk.swizzle.b, view->vk.swizzle.a};
   uint32_t word = BITFIELD_BIT(31);
   for (unsigned c = 0; c < 4; ++c) {
      const unsigned code = swizzle[c] == VK_COMPONENT_SWIZZLE_ZERO ? 4
                            : swizzle[c] == VK_COMPONENT_SWIZZLE_ONE ? 5
                            : swizzle[c] - VK_COMPONENT_SWIZZLE_R;
      word |= code << (3 * c);
   }
   return word;
}

static void
ref_8e288e5db_write_sampled_one(const struct hk_descriptor_set_layout *layout,
                                uint32_t binding, uint32_t elem,
                                const VkDescriptorImageInfo *info,
                                VkDescriptorType descriptor_type,
                                uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];

   struct hk_sampled_image_descriptor desc[3] = {};
   for (unsigned i = 0; i < 3; ++i) {
      /* Gen10 shares AGX3's reserved sampler 0 and -1 no-border sentinel. */
      if (hk_descriptor_generation_is_agx3(generation)) {
         desc[i].sw.sampler_index = hk_sampler_descriptor_index(layout, 0);
         desc[i].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   uint8_t plane_count = 1;
   uint8_t view_planes = 0;

   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
       info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);
      plane_count = view->plane_count;
      view_planes = plane_count;
      for (uint8_t plane = 0; plane < plane_count; ++plane) {
         if (descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            desc[plane].tex = view->planes[plane].ia;
            desc[plane].sw.sampled_heap_index =
               view->planes[plane].input_heap_index;
         } else {
            desc[plane].tex = view->planes[plane].sampled;
            desc[plane].sw.sampled_heap_index =
               view->planes[plane].sampled_heap_index;
         }
         desc[plane].sw.min_lod_fp16 = view->sampled_min_lod_fp16;
         desc[plane].sw.min_lod_uint16 = view->sampled_min_lod_uint16;
         if ((generation == 9 || layout->border_swizzle_from_image) &&
             (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              (descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
               view->plane_count == 1 && !view->g17p_uscaled_normalized)))
            desc[plane].sw.border[0] = ref_8e288e5db_border_swizzle_word(view);
      }
   }

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      const struct hk_sampler *sampler =
         binding_layout->immutable_samplers
            ? binding_layout->immutable_samplers[elem]
            : hk_sampler_from_handle(info->sampler);
      plane_count = MAX2(plane_count, sampler->plane_count);
      for (uint8_t plane = 0; plane < plane_count; ++plane) {
         uint8_t sp = MIN2(plane, sampler->plane_count - 1);
         desc[plane].sw.sampler_index = hk_sampler_descriptor_index(
            layout, sampler->planes[sp].hw->index);
         /* Gen10 takes the G17P bias words too since aurora-wip 9b926517d. */
         if (generation == 9 || generation == 10) {
            desc[plane].sw.g17p.unbiased_sampler_index =
               sampler->planes[sp].hw->index;
            desc[plane].sw.g17p.unbiased_clamp_0_sampler_index = 0;
            desc[plane].sw.g17p.lod_bias = sampler->mip_lod_bias;
         } else {
            desc[plane].sw.sampler = sampler->planes[sp].hw->key;
         }
         desc[plane].sw.lod_bias_fp16 = sampler->lod_bias_fp16;
         desc[plane].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   for (unsigned plane = view_planes; plane < plane_count; ++plane)
      hk_set_null_native_texture(generation, &desc[plane].tex);

   const size_t desc_size = (size_t)native.stride * plane_count;
   assert(desc_size <= dst_size);
   uint8_t packed[3 * HK_MAX_DESCRIPTOR_SIZE];
   memset(packed, 0, desc_size);
   for (unsigned plane = 0; plane < plane_count; ++plane) {
      uint8_t *p = packed + plane * native.stride;
      memcpy(p + native.texture, &desc[plane].tex,
             hk_texture_descriptor_size(generation));
      memcpy(p + native.sampler, &desc[plane].sw, sizeof(desc[plane].sw));
   }
   memcpy(dst, packed, desc_size);
}

static void
ref_8e288e5db_write_storage_one(const struct hk_descriptor_set_layout *layout,
                                uint32_t binding,
                                const VkDescriptorImageInfo *info,
                                uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const uint32_t stride = layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   assert(write_size <= dst_size);

   struct hk_storage_image_descriptor desc = {};
   uint32_t store_window[4] = {0};
   bool supported = false;
   bool texture_supported = false;

   if (info && info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);
      const bool native_basic =
         hk_native_pbe_hardware_supported(generation) &&
         view->plane_count == 1 &&
         view->vk.image->samples == VK_SAMPLE_COUNT_1_BIT &&
         view->planes[0].storage_pbe_valid;
      supported = hk_native_pbe_supported(generation) || native_basic;
      texture_supported =
         supported || (hk_descriptor_generation_is_agx3(generation) &&
                       view->plane_count == 1);
      if (texture_supported) {
         desc.tex = view->planes[0].ro_storage;
         desc.texture_heap_index = view->planes[0].storage_heap_index;
      }
      if (supported) {
         desc.pbe = view->planes[0].storage;
         desc.atomic_sw = view->planes[0].storage_atomic_sw;
         memcpy(store_window, view->planes[0].storage_window,
                sizeof(store_window));
      }
   }

   if (!texture_supported)
      hk_set_null_native_texture(generation, &desc.tex);
   if (!supported)
      hk_set_null_native_pbe(generation, &desc.pbe);

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
   memcpy(packed + native.texture, &desc.tex,
          hk_texture_descriptor_size(generation));
   memcpy(packed + native.pbe, &desc.pbe, hk_pbe_descriptor_size(generation));
   if (stride >= AGX_G17P_STORAGE_HEAP_INDEX_OFFSET + sizeof(uint64_t))
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET,
             &desc.texture_heap_index, sizeof(desc.texture_heap_index));
   if (stride >= AGX_G17P_IMAGE_ATOMIC_SW_OFFSET + sizeof(desc.atomic_sw))
      memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, &desc.atomic_sw,
             sizeof(desc.atomic_sw));
   if (stride >= HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
      memcpy(packed + HK_M5_STORE_WINDOW_OFFSET, store_window,
             sizeof(store_window));
   memcpy(dst, packed, write_size);
}

static void
ref_8e288e5db_write_bview_one(const struct hk_descriptor_set_layout *layout,
                              uint32_t binding, VkBufferView bview,
                              bool storage, uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const uint32_t stride = layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   assert(write_size <= dst_size);

   struct hk_storage_image_descriptor desc = {};
   uint32_t heap_index = 0;
   if ((!storage || hk_descriptor_generation_is_agx3(generation) ||
        hk_native_pbe_supported(generation)) &&
       bview != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bview);
      desc.tex = view->tex;
      if (storage)
         desc.pbe = view->pbe;
      heap_index = view->sampled_heap_index;
   } else {
      /* Gen10 uses AGX3 heap index 0 for null texel buffers and keeps bytes
       * [0..32) zero like Gen9 and hk_texel_buffer_descriptor(). */
      if (!hk_descriptor_generation_is_agx3(generation))
         hk_set_null_native_texture(generation, &desc.tex);
      hk_set_null_native_pbe(generation, &desc.pbe);
   }

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
   memcpy(packed + native.texture, &desc.tex,
          hk_texture_descriptor_size(generation));
   memcpy(packed + native.pbe, &desc.pbe, hk_pbe_descriptor_size(generation));
   if (heap_index &&
       stride >= AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET + sizeof(heap_index)) {
      memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
   }
   if (heap_index && stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bview);
      memcpy(packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             &view->buffer_metadata, sizeof(view->buffer_metadata));
   }
   memcpy(dst, packed, write_size);
}

static void
test_base_encoder_parity_vs_8e288e5db(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Exercise storage_pbe_valid = false on index 2 and VK_NULL_HANDLE on 3. */
   e->views_1p[2].planes[0].storage_pbe_valid = false;

   VkSampler imm_1p[4];
   for (unsigned i = 0; i < 4; ++i)
      imm_1p[i] = hk_sampler_to_handle(&e->samplers_1p[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, imm_1p},
      {3, VK_DESCRIPTOR_TYPE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {4, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4, VK_SHADER_STAGE_ALL, NULL},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {8, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {10, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf_new = calloc(1, set_size);
   uint8_t *buf_ref = calloc(1, set_size);
   assert(buf_new && buf_ref);

   struct hk_descriptor_set set_new;
   init_set(&set_new, layout, buf_new, set_size, true);

   VkDescriptorImageInfo img_infos[4], stor_infos[4];
   VkDescriptorBufferInfo buf_infos[4];
   VkBufferView bview_handles[4];
   VkAccelerationStructureKHR accel_handles[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_infos[i] = (VkDescriptorImageInfo){
         .sampler = hk_sampler_to_handle(&e->samplers_1p[i]),
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      stor_infos[i] = (VkDescriptorImageInfo){
         .imageView = (i == 3) ? VK_NULL_HANDLE
                               : hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = i * 64,
         .range = 1024 + i * 64,
      };
      bview_handles[i] =
         (i == 3) ? VK_NULL_HANDLE : hk_buffer_view_to_handle(&e->bviews[i]);
      accel_handles[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accel_handles,
   };

   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      const uint32_t stride = layout->binding[b].stride;
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_new),
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
         w.pTexelBufferView = bview_handles;
      else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
               type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
         w.pBufferInfo = buf_infos;
      else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
         w.pNext = &accel_ext;
      else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
         w.pImageInfo = stor_infos;
      else
         w.pImageInfo = img_infos;

      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

      for (unsigned j = 0; j < 4; ++j) {
         uint8_t *ref_dst = buf_ref + layout->binding[b].offset + j * stride;
         const uint32_t rem = set_size - (uint32_t)(ref_dst - buf_ref);
         if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            ref_8e288e5db_write_storage_one(layout, b, &stor_infos[j], ref_dst,
                                            rem);
         } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
            ref_8e288e5db_write_bview_one(
               layout, b, bview_handles[j],
               type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, ref_dst, rem);
         } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                    type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            const struct hk_buffer_address ba = {
               .base_addr = e->buffers[j].vk.device_address + buf_infos[j].offset,
               .size = buf_infos[j].range,
               .sparse_map_page = 0,
            };
            memcpy(ref_dst, &ba, sizeof(ba));
         } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            uint64_t addr = e->accels[j].addr;
            if (m5_native_as)
               addr = ALIGN_POT(addr, UINT64_C(1024));
            memcpy(ref_dst, &addr, sizeof(addr));
         } else {
            ref_8e288e5db_write_sampled_one(layout, b, j, &img_infos[j], type,
                                            ref_dst, rem);
         }
      }
   }

   assert(memcmp(buf_new, buf_ref, set_size) == 0);

   /* Also verify immutable combined-image-sampler allocation (info == NULL). */
   uint8_t *pool_mem = malloc(set_size + 4096);
   assert(pool_mem);
   memset(pool_mem, 0x00, set_size + 4096);
   struct agx_va va = {.addr = UINT64_C(0x50000000), .size_B = set_size + 4096};
   struct agx_bo bo = {.va = &va, .size = set_size + 4096};
   struct hk_descriptor_pool pool = {0};
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   pool.cpu_cached = true;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout lh = hk_descriptor_set_layout_to_handle(layout);
   VkDescriptorSet alloc_handle = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 1,
      .pSetLayouts = &lh,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, &alloc_handle) == VK_SUCCESS);
   struct hk_descriptor_set *alloc_set =
      hk_descriptor_set_from_handle(alloc_handle);

   const uint32_t imm_stride = layout->binding[2].stride;
   uint8_t *imm_ref = calloc(1, 4 * imm_stride);
   assert(imm_ref);
   for (unsigned j = 0; j < 4; ++j) {
      ref_8e288e5db_write_sampled_one(
         layout, 2, j, NULL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         imm_ref + j * imm_stride, imm_stride);
   }
   assert(memcmp((const uint8_t *)alloc_set->mapped_ptr +
                    layout->binding[2].offset,
                 imm_ref, 4 * imm_stride) == 0);

   free(imm_ref);
   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 1,
                         &alloc_handle);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf_new);
   free(buf_ref);
   destroy_env(e);
}

/* A set's update_seq moves only after its writes are cleaned: on a switch to
 * another set mid-call, at the end of the call, and when the copy that
 * switches sets cleans nothing itself (a dynamic buffer). */
static void
test_update_seq_after_publish(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);
   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);

   struct hk_descriptor_set *sets[3];
   uint8_t *bufs[3];
   for (unsigned i = 0; i < 3; ++i) {
      sets[i] = calloc(1, sizeof(*sets[i]) + sizeof(struct hk_buffer_address));
      bufs[i] = calloc(1, set_size);
      assert(sets[i] && bufs[i]);
      init_set(sets[i], layout, bufs[i], set_size, true);
   }
   seq_sets[0] = sets[0];
   seq_sets[1] = sets[1];

   const VkDescriptorBufferInfo info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0,
      .range = 256,
   };
   VkWriteDescriptorSet w[2];
   for (unsigned i = 0; i < 2; ++i) {
      w[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(sets[i]),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &info,
      };
   }

   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, w, 0, NULL);
   assert(flush_count == 2);
   assert(fence_count == 2);
   for (unsigned i = 0; i < flush_count; ++i)
      assert(flushes[i].seq == 0);
   assert(fences[0].flushes_seen == 1 && fences[0].seq[0] == 0);
   assert(fences[1].flushes_seen == 2 && fences[1].seq[0] == 1 &&
          fences[1].seq[1] == 0);
   assert(sets[0]->update_seq == 1 && sets[1]->update_seq == 1);

   /* sets[2] is the copy source. */
   const VkCopyDescriptorSet c[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(sets[2]),
         .srcBinding = 0,
         .dstSet = hk_descriptor_set_to_handle(sets[0]),
         .dstBinding = 0,
         .descriptorCount = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(sets[2]),
         .srcBinding = 1,
         .dstSet = hk_descriptor_set_to_handle(sets[1]),
         .dstBinding = 1,
         .descriptorCount = 1,
      },
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 2, c);
   assert(flush_count == 1 &&
          flushes[0].start == bufs[0] + layout->binding[0].offset);
   assert(flushes[0].seq == 1);
   assert(fence_count == 1);
   assert(fences[0].flushes_seen == 1 && fences[0].seq[0] == 1);
   assert(sets[0]->update_seq == 2 && sets[1]->update_seq == 2);

   /* Dynamic-buffer-only and uncached updates issue zero cleans and zero fences. */
   VkWriteDescriptorSet w_dyn = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(sets[0]),
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &info,
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w_dyn, 0, NULL);
   assert(flush_count == 0 && fence_count == 0);
   assert(sets[0]->update_seq == 3);

   sets[0]->cpu_cached = false;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w[0], 0, NULL);
   assert(flush_count == 0 && fence_count == 0);
   assert(sets[0]->update_seq == 4);
   sets[0]->cpu_cached = true;

   /* Template update cleans and fences before bumping update_seq. */
   struct vk_descriptor_update_template *tmpl =
      calloc(1, sizeof(*tmpl) + sizeof(tmpl->entries[0]));
   assert(tmpl);
   vk_object_base_init(&e->dev.vk, &tmpl->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
   tmpl->entry_count = 1;
   tmpl->entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(info),
   };
   reset_flushes();
   hk_UpdateDescriptorSetWithTemplate(dev, hk_descriptor_set_to_handle(sets[0]),
                                      vk_descriptor_update_template_to_handle(tmpl),
                                      &info);
   assert(flush_count == 1 && flushes[0].seq == 4);
   assert(fence_count == 1 && fences[0].flushes_seen == 1 &&
          fences[0].seq[0] == 4);
   assert(sets[0]->update_seq == 5);
   vk_object_base_finish(&tmpl->base);
   free(tmpl);

   seq_sets[0] = seq_sets[1] = NULL;
   for (unsigned i = 0; i < 3; ++i) {
      vk_object_base_finish(&sets[i]->base);
      free(sets[i]);
      free(bufs[i]);
   }
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_get_descriptor_ext_parity_and_tail_zeroing(enum agx_chip chip,
                                                bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Precompute border_swizzle_word on views[0] and leave views[1] unset to
    * exercise both the precomputed and lazy-fallback paths. */
   e->views_1p[0].border_swizzle_word =
      hk_compute_border_swizzle_word(&e->views_1p[0].vk.swizzle);
   e->views_1p[1].border_swizzle_word = 0;

   /* Reference one-binding layouts for each type so we verify hk_GetDescriptorEXT
    * is byte-identical to ref_8e288e5db_* with every padding byte zeroed even
    * when pDescriptor starts filled with 0xAA poison. */
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };

   for (unsigned ti = 0; ti < ARRAY_SIZE(types); ++ti) {
      const VkDescriptorType type = types[ti];
      const uint32_t data_size = hk_descriptor_buffer_size(&e->dev.dev, type);
      assert(data_size > 0 && data_size <= 256);

      uint8_t got[256];
      uint8_t ref[256];
      memset(got, 0xaa, sizeof(got));
      memset(ref, 0, sizeof(ref));

      VkDescriptorSetLayoutBinding b = {
         .binding = 0,
         .descriptorType = type,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
      };
      struct hk_descriptor_set_layout *layout = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, &b, 1,
         NULL);

      VkSampler samp_h = hk_sampler_to_handle(&e->samplers_1p[0]);
      VkDescriptorImageInfo img0 = {
         .sampler = samp_h,
         .imageView = hk_image_view_to_handle(&e->views_1p[0]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkDescriptorImageInfo img_null = {
         .sampler = samp_h,
         .imageView = VK_NULL_HANDLE,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkDescriptorAddressInfoEXT addr_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = 0x40000000ull + ti * 0x1000ull,
         .range = 4096,
         .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      };
      VkDescriptorAddressInfoEXT null_addr = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = 0,
         .range = 0,
         .format = VK_FORMAT_UNDEFINED,
      };

      VkDescriptorGetInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = type,
      };

      if (type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         info.data.pSampler = &samp_h;
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         VkDescriptorImageInfo si = {.sampler = samp_h};
         ref_8e288e5db_write_sampled_one(layout, 0, 0, &si, type, ref,
                                         data_size);
         assert(memcmp(got, ref, data_size) == 0);
      } else if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                 type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                 type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
         for (unsigned v = 0; v < 3; ++v) {
            const VkDescriptorImageInfo *cur =
               v == 0 ? &img0
               : v == 1
                  ? &(VkDescriptorImageInfo){
                       .sampler = samp_h,
                       .imageView = hk_image_view_to_handle(&e->views_1p[1]),
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                    }
                  : &img_null;
            if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               info.data.pCombinedImageSampler = cur;
            else if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
               info.data.pSampledImage = cur;
            else
               info.data.pInputAttachmentImage = cur;

            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            ref_8e288e5db_write_sampled_one(layout, 0, 0, cur, type, ref,
                                            data_size);
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
         for (unsigned v = 0; v < 2; ++v) {
            info.data.pStorageImage = v == 0 ? &img0 : &img_null;
            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            ref_8e288e5db_write_storage_one(layout, 0, info.data.pStorageImage,
                                            ref, data_size);
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                 type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         for (unsigned v = 0; v < 2; ++v) {
            const VkDescriptorAddressInfoEXT *cur = v == 0 ? &addr_info : &null_addr;
            if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
               info.data.pUniformBuffer = cur;
            else
               info.data.pStorageBuffer = cur;
            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            struct hk_buffer_address ba = {
               .base_addr = v == 0 ? cur->address : AGX_ZERO_PAGE_ADDRESS,
               .size = v == 0 ? cur->range : 0,
               .sparse_map_page = 0,
            };
            memcpy(ref, &ba, sizeof(ba));
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
         const uint64_t raw = 0x123456780ull + 0x180ull;
         info.data.accelerationStructure = raw;
         memset(got, 0xaa, sizeof(got));
         memset(ref, 0, sizeof(ref));
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         uint64_t expected = m5_native_as ? ALIGN_POT(raw, UINT64_C(1024)) : raw;
         memcpy(ref, &expected, sizeof(expected));
         assert(memcmp(got, ref, data_size) == 0);
      } else {
         /* Null texel buffer must zero both metadata bytes and trailing padding
          * even when pDescriptor starts filled with 0xAA poison. */
         if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
            info.data.pUniformTexelBuffer = &null_addr;
         else
            info.data.pStorageTexelBuffer = &null_addr;
         memset(got, 0xaa, sizeof(got));
         memset(ref, 0, sizeof(ref));
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         hk_texel_buffer_descriptor(&e->dev, &null_addr,
                                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                                    ref);
         assert(memcmp(got, ref, data_size) == 0);
      }

      /* Guard bytes past data_size must stay untouched. */
      for (unsigned k = data_size; k < sizeof(got); ++k)
         assert(got[k] == 0xaa);

      vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   }

   destroy_env(e);
}

static void
test_gen10_mutable_and_null_descriptors(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorType mutable_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   const VkMutableDescriptorTypeListEXT mutable_lists[] = {
      {ARRAY_SIZE(mutable_types), mutable_types},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mutable_lists),
      .pMutableDescriptorTypeLists = mutable_lists,
   };

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, 2, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_ALL, NULL},
      {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), &mutable_info);
   assert(layout->descriptor_generation == 10);
   assert(layout->binding[0].stride == HK_MAX_DESCRIPTOR_SIZE);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf = aligned_alloc(64, align64(set_size, 64));
   assert(buf);
   memset(buf, 0, align64(set_size, 64));
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size, true);

   /* 1. Null UBO / SSBO written into a reused Gen10 mutable slot must zero
    *    bytes [16..96) so prior storage heap index / metadata / store window
    *    do not survive. */
   VkDescriptorImageInfo img_1p[4];
   VkDescriptorBufferInfo null_bufs[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_1p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
      };
      null_bufs[i] = (VkDescriptorBufferInfo){
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      };
   }

   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = img_1p,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   w.pImageInfo = NULL;
   w.pBufferInfo = null_bufs;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 4 * HK_MAX_DESCRIPTOR_SIZE);

   const struct hk_buffer_address expected_null_buf = {
      .base_addr = AGX_ZERO_PAGE_ADDRESS,
   };
   for (unsigned i = 0; i < 4; ++i) {
      const uint8_t *slot =
         buf + layout->binding[0].offset + i * HK_MAX_DESCRIPTOR_SIZE;
      assert(memcmp(slot, &expected_null_buf, sizeof(expected_null_buf)) == 0);
      for (unsigned b = sizeof(expected_null_buf); b < HK_MAX_DESCRIPTOR_SIZE; ++b)
         assert(slot[b] == 0);
   }

   /* Single-element null SSBO into a dirty mutable slot also zeroes [16..96). */
   memset(buf + layout->binding[0].offset, 0xcc, HK_MAX_DESCRIPTOR_SIZE);
   w.descriptorCount = 1;
   w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   {
      const uint8_t *slot = buf + layout->binding[0].offset;
      assert(memcmp(slot, &expected_null_buf, sizeof(expected_null_buf)) == 0);
      for (unsigned b = sizeof(expected_null_buf); b < HK_MAX_DESCRIPTOR_SIZE; ++b)
         assert(slot[b] == 0);
   }

   /* 2. Null uniform/storage texel buffers on Gen10 must zero bytes [0..32)
    *    just like Gen9 and hk_GetDescriptorEXT(), so a mutable slot nulled
    *    via a texel buffer reads as a zero-sized null buffer. */
   const VkBufferView null_bviews[4] = {
      VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
   };
   for (unsigned s = 0; s < 2; ++s) {
      const VkDescriptorType t =
         s ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
           : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
      memset(buf + layout->binding[0].offset, 0xdd, 4 * HK_MAX_DESCRIPTOR_SIZE);
      w.descriptorCount = 4;
      w.descriptorType = t;
      w.pBufferInfo = NULL;
      w.pTexelBufferView = null_bviews;
      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

      const uint32_t db_size = hk_descriptor_buffer_size(&e->dev.dev, t);
      uint8_t db_desc[256];
      memset(db_desc, 0xaa, sizeof(db_desc));
      const VkDescriptorAddressInfoEXT null_addr = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      };
      VkDescriptorGetInfoEXT gi = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = t,
      };
      if (s)
         gi.data.pStorageTexelBuffer = &null_addr;
      else
         gi.data.pUniformTexelBuffer = &null_addr;
      hk_GetDescriptorEXT(dev, &gi, db_size, db_desc);

      for (unsigned i = 0; i < 4; ++i) {
         const uint8_t *slot =
            buf + layout->binding[0].offset + i * HK_MAX_DESCRIPTOR_SIZE;
         for (unsigned b = 0; b < 32; ++b)
            assert(slot[b] == 0);
         assert(memcmp(slot, db_desc, HK_MAX_DESCRIPTOR_SIZE) == 0);
      }
   }

   /* 3. Null samplers and sampler-less descriptors on Gen10 must publish the
    *    no-border sentinel (-1) in clamp_0_sampler_index_or_negative so
    *    has_custom_border_color_agx (clamp_0 >= 0) evaluates to false. */
   const VkDescriptorImageInfo null_samp_infos[2] = {
      {.sampler = VK_NULL_HANDLE, .imageView = VK_NULL_HANDLE},
      {.sampler = VK_NULL_HANDLE, .imageView = hk_image_view_to_handle(&e->views_1p[0])},
   };
   const VkWriteDescriptorSet sw[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = null_samp_infos,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 2,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = null_samp_infos,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 3,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_1p[0],
      },
   };
   hk_UpdateDescriptorSets(dev, ARRAY_SIZE(sw), sw, 0, NULL);

   for (unsigned b = 1; b <= 3; ++b) {
      const uint32_t stride = layout->binding[b].stride;
      for (unsigned i = 0; i < layout->binding[b].array_size; ++i) {
         const struct hk_sampled_image_descriptor *d =
            (const void *)(buf + layout->binding[b].offset + i * stride);
         assert(d->sw.sampler_index == 0);
         assert(d->sw.clamp_0_sampler_index_or_negative == -1);
      }
   }

   const VkSampler null_sampler = VK_NULL_HANDLE;
   const VkDescriptorGetInfoEXT null_get_cases[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .data.pSampler = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .data.pSampler = &null_sampler,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &null_samp_infos[0],
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &null_samp_infos[1],
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .data.pSampledImage = &img_1p[0],
      },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(null_get_cases); ++c) {
      const uint32_t db_size =
         hk_descriptor_buffer_size(&e->dev.dev, null_get_cases[c].type);
      uint8_t db_desc[256];
      memset(db_desc, 0xaa, sizeof(db_desc));
      hk_GetDescriptorEXT(dev, &null_get_cases[c], db_size, db_desc);
      const struct hk_sampled_image_descriptor *d = (const void *)db_desc;
      assert(d->sw.sampler_index == 0);
      assert(d->sw.clamp_0_sampler_index_or_negative == -1);
   }

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_mutable_missing_type_lists(enum agx_chip chip)
{
   struct test_env *e = create_env(chip, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);
   const unsigned gen = agx_chip_descriptor_generation(chip);
   const uint32_t expected_stride =
      hk_descriptor_generation_is_agx2(gen)
         ? hk_sampled_image_descriptor_layout(gen).stride
         : HK_MAX_DESCRIPTOR_SIZE;

   /* Omitted VkMutableDescriptorTypeCreateInfoEXT is valid per
    * VK_EXT_mutable_descriptor_type and must use the worst-case mutable size. */
   const VkDescriptorSetLayoutBinding single_mutable = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 2,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo omitted_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &single_mutable,
   };
   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   hk_GetDescriptorSetLayoutSupport(dev, &omitted_ci, &support);
   assert(support.supported);

   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &omitted_ci, NULL, &handle) ==
          VK_SUCCESS);
   VK_FROM_HANDLE(hk_descriptor_set_layout, layout, handle);
   assert(layout->binding[0].stride == expected_stride);
   assert(layout->non_variable_descriptor_buffer_size == 2 * expected_stride);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);

   /* Short VkMutableDescriptorTypeCreateInfoEXT (count < bindingCount):
    * binding 1 has no list entry and must fall back to the empty-list sizing
    * rather than asserting or reading out of bounds. */
   const VkDescriptorType b0_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
   const VkMutableDescriptorTypeListEXT short_list = {
      .descriptorTypeCount = ARRAY_SIZE(b0_types),
      .pDescriptorTypes = b0_types,
   };
   const VkMutableDescriptorTypeCreateInfoEXT short_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1,
      .pMutableDescriptorTypeLists = &short_list,
   };
   const VkDescriptorSetLayoutBinding two_mutable[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo short_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &short_info,
      .bindingCount = ARRAY_SIZE(two_mutable),
      .pBindings = two_mutable,
   };
   support.supported = VK_FALSE;
   hk_GetDescriptorSetLayoutSupport(dev, &short_ci, &support);
   assert(support.supported);

   handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &short_ci, NULL, &handle) ==
          VK_SUCCESS);
   layout = hk_descriptor_set_layout_from_handle(handle);
   assert(layout->binding[0].stride == sizeof(struct hk_buffer_address));
   assert(layout->binding[1].stride == expected_stride);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);

   destroy_env(e);
}

static void
test_layout_binding_and_sampler_wrap(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);

   /* binding == UINT32_MAX: binding + 1 must not wrap to 0 and write OOB. */
   const VkDescriptorSetLayoutBinding max_binding = {
      .binding = UINT32_MAX,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo max_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &max_binding,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &max_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Sum of immutable sampler counts overflowing uint32_t must fail cleanly
    * rather than wrapping to a tiny allocation and overflowing samplers[]. */
   const VkSampler dummy_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding wrap_samplers[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 0x80000001u,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = &dummy_sampler,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 0x80000001u,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = &dummy_sampler,
      },
   };
   const VkDescriptorSetLayoutCreateInfo wrap_samplers_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(wrap_samplers),
      .pBindings = wrap_samplers,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &wrap_samplers_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   destroy_env(e);
}

static void
test_layout_size_and_dynamic_overflow(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);

   /* 16-byte UBO * 0x10000000 wraps uint32_t to 0, colliding binding 1 at
    * offset 0 and returning a bogus 16-byte layout size if unchecked. */
   const VkDescriptorSetLayoutBinding ubo_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 0x10000000u,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo ubo_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(ubo_wrap),
      .pBindings = ubo_wrap,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &ubo_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Variable-count binding whose stride * descriptorCount wraps uint32_t must
    * not wrap max_buffer_size to a tiny value. */
   const VkDescriptorBindingFlags var_flags[2] = {
      0,
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo var_flags_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(var_flags),
      .pBindingFlags = var_flags,
   };
   const VkDescriptorSetLayoutBinding var_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 0x10000000u,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo var_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &var_flags_ci,
      .bindingCount = ARRAY_SIZE(var_wrap),
      .pBindings = var_wrap,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &var_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Dynamic buffer count exceeding uint8_t capacity must not wrap
    * dynamic_buffer_index onto earlier bindings. */
   const VkDescriptorSetLayoutBinding dyn_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 256,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo dyn_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(dyn_wrap),
      .pBindings = dyn_wrap,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &dyn_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   destroy_env(e);
}

static void
test_descriptor_table_reserve_underflow(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   struct hk_descriptor_table table = {0};
   simple_mtx_init(&table.mutex, mtx_plain);
   table.desc_size = 32;
   table.alloc = 64;
   table.max_alloc = 64;
   table.next_desc = 16;

   uint32_t first = 0xdeadbeefu;
   /* count > max_alloc must not underflow (max_alloc - count) and wrap
    * next_desc backwards onto already-allocated slots. */
   assert(hk_descriptor_table_reserve_range(&e->dev, &table, UINT32_MAX,
                                            &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);
   assert(first == 0xdeadbeefu);

   assert(hk_descriptor_table_reserve_range(&e->dev, &table, UINT32_MAX - 15u,
                                            &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);

   assert(hk_descriptor_table_reserve_range(&e->dev, &table, 49, &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);

   /* Exact remaining capacity still succeeds. */
   assert(hk_descriptor_table_reserve_range(&e->dev, &table, 48, &first) ==
          VK_SUCCESS);
   assert(first == 16);
   assert(table.next_desc == 64);

   simple_mtx_destroy(&table.mutex);
   destroy_env(e);
}

static void
test_desc_set_plane_and_storage_bounds(void)
{
   /* Negative controls on sampled/storage plane bounds, sampler plane_count=0
    * underflow, custom-border multi-plane mismatch, and storage view NULL
    * image / AGX2 multi-plane assert abort. */
   struct test_env *e_agx3 = create_env(AGX_CHIP_G17P, false);
   struct test_env *e_agx2 = create_env(AGX_CHIP_G13G, false);
   VkDevice dev3 = hk_device_to_handle(&e_agx3->dev);
   VkDevice dev2 = hk_device_to_handle(&e_agx2->dev);

   /* 1. Sampler with plane_count == 0 must not underflow to planes[255]. */
   struct hk_sampler bad_zero_samp = e_agx3->samplers_1p[0];
   bad_zero_samp.plane_count = 0;
   VkDescriptorImageInfo bad_samp_info = {
      .sampler = hk_sampler_to_handle(&bad_zero_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_zero_samp = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &bad_samp_info,
   };
   uint8_t out[256];
   const size_t comb_sz = hk_descriptor_buffer_size(
      &e_agx3->dev.dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_zero_samp, comb_sz, out);
   const struct hk_sampled_image_descriptor *d_zero = (const void *)out;
   assert(d_zero->sw.sampler_index == 0);
   assert(d_zero->sw.clamp_0_sampler_index_or_negative == -1);

   /* 1b. Sampler with plane_count == 3 (> ARRAY_SIZE(sampler->planes) == 2)
    * must not read past sampler->planes[2]. */
   struct hk_sampler bad_3p_samp = e_agx3->samplers_1p[0];
   bad_3p_samp.plane_count = 3;
   VkDescriptorImageInfo bad_3p_samp_info = {
      .sampler = hk_sampler_to_handle(&bad_3p_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_3p_samp = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &bad_3p_samp_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_3p_samp, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_3p = (const void *)out;
   assert(d_3p->sw.sampler_index == 0);
   assert(d_3p->sw.clamp_0_sampler_index_or_negative == -1);

   /* 2. Custom-border sampler paired with 3-plane YCbCr view must not abort. */
   struct hk_sampler border_samp = e_agx3->samplers_1p[0];
   border_samp.has_border = true;
   border_samp.plane_count = 2;
   border_samp.planes[1].hw = &e_agx3->rc_samplers[1];
   VkDescriptorImageInfo border_3p_info = {
      .sampler = hk_sampler_to_handle(&border_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_border_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &border_3p_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_border_3p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_b3p = (const void *)out;
   assert(d_b3p->sw.sampler_index == 0);
   assert(d_b3p->sw.clamp_0_sampler_index_or_negative == -1);

   /* 3. View with plane_count > 3 must not overflow stack desc[3]. */
   struct hk_image_view bad_4p_view = e_agx3->views_3p[0];
   bad_4p_view.plane_count = 4;
   VkDescriptorImageInfo bad_4p_info = {
      .imageView = hk_image_view_to_handle(&bad_4p_view),
   };
   const VkDescriptorGetInfoEXT get_4p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .data.pSampledImage = &bad_4p_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_4p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_4p = (const void *)out;
   assert(d_4p->sw.sampled_heap_index == 0);
   assert(d_4p->sw.sampler_index == 0);

   /* 4. AGX2 storage image with multi-plane view must not hit assert(plane_count == 1). */
   VkDescriptorImageInfo stor_3p_info = {
      .imageView = hk_image_view_to_handle(&e_agx2->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_stor_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &stor_3p_info,
   };
   const size_t stor2_sz = hk_descriptor_buffer_size(
      &e_agx2->dev.dev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   uint8_t null_stor2[256];
   const VkDescriptorImageInfo null_img_info = {.imageView = VK_NULL_HANDLE};
   const VkDescriptorGetInfoEXT get_null_stor = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &null_img_info,
   };
   memset(null_stor2, 0x55, sizeof(null_stor2));
   hk_GetDescriptorEXT(dev2, &get_null_stor, stor2_sz, null_stor2);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev2, &get_stor_3p, stor2_sz, out);
   assert(memcmp(out, null_stor2, stor2_sz) == 0);

   /* 5. AGX3 storage image with NULL view->vk.image must not SIGSEGV; PBE half
    * falls back to null while texture half remains readable. */
   struct hk_image_view null_img_view = e_agx3->views_1p[0];
   null_img_view.vk.image = NULL;
   VkDescriptorImageInfo stor_null_img = {
      .imageView = hk_image_view_to_handle(&null_img_view),
   };
   const VkDescriptorGetInfoEXT get_stor_null_img = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &stor_null_img,
   };
   const size_t stor3_sz = hk_descriptor_buffer_size(
      &e_agx3->dev.dev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   uint8_t null_stor3[256];
   memset(null_stor3, 0x55, sizeof(null_stor3));
   hk_GetDescriptorEXT(dev3, &get_null_stor, stor3_sz, null_stor3);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_stor_null_img, stor3_sz, out);
   assert(memcmp(out, &e_agx3->views_1p[0].planes[0].ro_storage, 32) == 0);
   assert(memcmp(out + 32, null_stor3 + 32, 32) == 0);

   /* Positive control: valid 2-plane sampler paired with 3-plane YCbCr view
    * replicates sampler->planes[1] to plane 2 cleanly. */
   struct hk_sampler valid_2p_samp = e_agx3->samplers_1p[0];
   valid_2p_samp.plane_count = 2;
   valid_2p_samp.planes[1].hw = &e_agx3->rc_samplers[1];
   VkDescriptorImageInfo ycbcr_3p_info = {
      .sampler = hk_sampler_to_handle(&valid_2p_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_ycbcr_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &ycbcr_3p_info,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_ycbcr_3p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_ycbcr = (const void *)out;
   assert(d_ycbcr[0].sw.sampler_index == e_agx3->rc_samplers[0].index);
   assert(d_ycbcr[1].sw.sampler_index == e_agx3->rc_samplers[1].index);
   assert(d_ycbcr[2].sw.sampler_index == e_agx3->rc_samplers[1].index);

   /* Positive boundary controls: valid 1-plane custom-border sampler and
    * valid 1-plane storage views on both AGX2 and AGX3 pack non-null data. */
   border_samp.custom_border.uint32[0] = 0x3f800000;
   border_samp.custom_border.uint32[3] = 0x3f000000;
   VkDescriptorImageInfo valid_border_info = {
      .sampler = hk_sampler_to_handle(&border_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_valid_border = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &valid_border_info,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_valid_border,
                       hk_descriptor_buffer_size(&e_agx3->dev.dev,
                                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                       out);
   const struct hk_sampled_image_descriptor *bd = (const void *)out;
   assert(bd->sw.clamp_0_sampler_index_or_negative >= 0);
   assert(bd->sw.border[0] == 0x3f800000);
   assert(bd->sw.border[3] == 0x3f000000);

   VkDescriptorImageInfo valid_stor_2 = {
      .imageView = hk_image_view_to_handle(&e_agx2->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_valid_stor_2 = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &valid_stor_2,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev2, &get_valid_stor_2,
                       hk_descriptor_buffer_size(&e_agx2->dev.dev,
                                                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                       out);
   assert(memcmp(out, &e_agx2->views_1p[0].planes[0].ro_storage,
                 hk_texture_descriptor_size(agx_chip_descriptor_generation(AGX_CHIP_G13G))) == 0);

   destroy_env(e_agx2);
   destroy_env(e_agx3);
}

static void
test_desc_set_buffer_range_and_accel_guards(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17S, true);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Negative control: hk_GetDescriptorEXT with range > UINT32_MAX (e.g.,
    * VK_WHOLE_SIZE or 8 GiB) must clamp to UINT32_MAX without SIGABRT. */
   const VkDescriptorAddressInfoEXT huge_buf = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = UINT64_C(0x40000000),
      .range = VK_WHOLE_SIZE,
   };
   const VkDescriptorGetInfoEXT get_huge = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .data.pStorageBuffer = &huge_buf,
   };
   struct hk_buffer_address got = {0};
   hk_GetDescriptorEXT(dev, &get_huge, sizeof(got), &got);
   assert(got.base_addr == UINT64_C(0x40000000));
   assert(got.size == UINT32_MAX);

   /* Negative control: hk_UpdateDescriptorSets with offset > buffer->size,
    * >4 GiB buffer + VK_WHOLE_SIZE, 64-bit offset+range wraparound, and
    * offset+range > buffer->size must not SIGABRT. */
   const VkDescriptorSetLayoutBinding b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 4,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout = create_layout(e, 0, &b, 1, NULL);
   uint8_t buf[128] = {0};
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, sizeof(buf), false);

   struct hk_buffer large_buf = e->buffers[0];
   large_buf.vk.size = UINT64_C(1) << 33;
   struct hk_buffer small_buf = e->buffers[0];
   small_buf.vk.size = 4096;
   const VkDescriptorBufferInfo binfos[4] = {
      {.buffer = hk_buffer_to_handle(&e->buffers[0]),
       .offset = e->buffers[0].vk.size + 64,
       .range = 128},
      {.buffer = hk_buffer_to_handle(&large_buf),
       .offset = 0,
       .range = VK_WHOLE_SIZE},
      {.buffer = hk_buffer_to_handle(&small_buf),
       .offset = 64,
       .range = UINT64_MAX - 1},
      {.buffer = hk_buffer_to_handle(&small_buf),
       .offset = 2048,
       .range = 4096},
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = binfos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   const struct hk_buffer_address *slots =
      (const struct hk_buffer_address *)(buf + layout->binding[0].offset);
   assert(slots[0].base_addr == AGX_ZERO_PAGE_ADDRESS && slots[0].size == 0);
   assert(slots[1].base_addr == large_buf.vk.device_address &&
          slots[1].size == UINT32_MAX);
   assert(slots[2].base_addr == small_buf.vk.device_address + 64 &&
          slots[2].size == 4096 - 64);
   assert(slots[3].base_addr == small_buf.vk.device_address + 2048 &&
          slots[3].size == 2048);

   /* Zero-page / OOB storage buffer write must not record non-zero backing. */
   const VkDescriptorSetLayoutBinding b1 = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout1 = create_layout(e, 0, &b1, 1, NULL);
   uint8_t buf1[64] = {0};
   struct hk_descriptor_set set1;
   init_set(&set1, layout1, buf1, sizeof(buf1), false);
   set1.storage_backings = calloc(1, sizeof(*set1.storage_backings));
   assert(set1.storage_backings);
   struct hk_buffer backed_buf = e->buffers[0];
   backed_buf.storage_backing_handle = 42;
   backed_buf.storage_backing_offset = 128;
   const VkDescriptorBufferInfo oob_backed = {
      .buffer = hk_buffer_to_handle(&backed_buf),
      .offset = backed_buf.vk.size + 64,
      .range = 64,
   };
   const VkWriteDescriptorSet w_oob = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set1),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &oob_backed,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_oob, 0, NULL);
   struct hk_storage_backing got_backing = {.handle = 99};
   assert(!hk_descriptor_set_storage_backing(&set1, 0, &got_backing));
   free(set1.storage_backings);
   vk_object_base_finish(&set1.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout1->vk);

   /* Negative + positive boundary controls for M5 1024-byte AS VA alignment. */
   uint64_t as_out = 0xdeadbeef;
   const VkDescriptorGetInfoEXT get_as_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .data.accelerationStructure = UINT64_MAX - 511,
   };
   hk_GetDescriptorEXT(dev, &get_as_wrap, sizeof(as_out), &as_out);
   assert(as_out == 0);

   const VkDescriptorGetInfoEXT get_as_max = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .data.accelerationStructure = UINT64_MAX - 1023,
   };
   hk_GetDescriptorEXT(dev, &get_as_max, sizeof(as_out), &as_out);
   assert(as_out == UINT64_MAX - 1023);

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_desc_set_copy_transactional_backing(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   uint8_t dst_buf[128] = {0};
   uint8_t src_buf[4] = {0}; /* Intentionally too small for a 16B buffer descriptor */
   struct hk_descriptor_set dst, src;
   init_set(&dst, layout, dst_buf, sizeof(dst_buf), false);
   init_set(&src, layout, src_buf, sizeof(src_buf), false);
   dst.storage_backings = calloc(layout->binding_count, sizeof(*dst.storage_backings));
   assert(dst.storage_backings);

   /* Populate dst binding 0 with a live storage backing. */
   e->buffers[0].storage_backing_handle = 42;
   e->buffers[0].storage_backing_offset = 0x200;
   const VkDescriptorBufferInfo live_info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0x100,
      .range = 1024,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &live_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

   struct hk_storage_backing before = {0};
   assert(hk_descriptor_set_storage_backing(&dst, 0, &before));
   assert(before.handle == 42 && before.offset == 0x300 && before.size == 1024);

   /* Negative control: refused copy (src too small -> no bytes copied) must
    * NOT clobber dst's existing storage_backings[0]. */
   const VkCopyDescriptorSet refused_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&src),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &refused_copy);

   struct hk_storage_backing after = {0};
   if (!hk_descriptor_set_storage_backing(&dst, 0, &after) ||
       after.handle != before.handle || after.offset != before.offset ||
       after.size != before.size) {
      fprintf(stderr, "FAIL: refused copy clobbered dst storage_backings\n");
      free(dst.storage_backings);
      vk_object_base_finish(&dst.base);
      vk_object_base_finish(&src.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
      destroy_env(e);
      exit(EXIT_FAILURE);
   }

   /* Positive control: valid copy from binding 0 -> binding 1 propagates the
    * descriptor and storage backing cleanly. */
   const VkCopyDescriptorSet valid_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&dst),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &valid_copy);
   struct hk_storage_backing copied = {0};
   assert(hk_descriptor_set_storage_backing(&dst, 1, &copied));
   assert(copied.handle == 42 && copied.offset == 0x300 && copied.size == 1024);

   free(dst.storage_backings);
   vk_object_base_finish(&dst.base);
   vk_object_base_finish(&src.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_desc_set_null_and_pool_guards(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout = create_layout(e, 0, &b, 1, NULL);

   /* Negative controls: NULL arguments across public descriptor entry points
    * must return clean errors / no-ops instead of crashing with SIGSEGV. */
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, NULL, NULL, &pool) != VK_SUCCESS);
   const VkDescriptorPoolCreateInfo bad_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 1,
      .pPoolSizes = NULL,
   };
   assert(hk_CreateDescriptorPool(dev, &bad_pool_info, NULL, &pool) != VK_SUCCESS);
   assert(pool == VK_NULL_HANDLE);
   assert(hk_CreateDescriptorPool(dev, &bad_pool_info, NULL, NULL) != VK_SUCCESS);

   /* Empty pool (0 bytes) with valid allocation info using NULL pSetLayouts[0]
    * or NULL descriptorPool must fail cleanly and zero pDescriptorSets. */
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
      .pPoolSizes = NULL,
   };
   assert(hk_CreateDescriptorPool(dev, &pool_info, NULL, &pool) == VK_SUCCESS);
   assert(pool != VK_NULL_HANDLE);

   /* Empty layout (0-byte BO requirement) lets set 0 allocate from the mock
    * pool before index 1's VK_NULL_HANDLE triggers multi-set rollback. */
   struct hk_descriptor_set_layout *empty_layout =
      create_layout(e, 0, NULL, 0, NULL);

   VkDescriptorSet out_sets[2] = {
      (VkDescriptorSet)(uintptr_t)0xdead,
      (VkDescriptorSet)(uintptr_t)0xbeef,
   };
   assert(hk_AllocateDescriptorSets(dev, NULL, out_sets) != VK_SUCCESS);

   /* Place VK_NULL_HANDLE at index 1 so index 0 is allocated and rolled back. */
   const VkDescriptorSetLayout layouts_with_null[2] = {
      hk_descriptor_set_layout_to_handle(empty_layout),
      VK_NULL_HANDLE,
   };
   const VkDescriptorSetAllocateInfo alloc_null_layout = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts_with_null,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_null_layout, out_sets) != VK_SUCCESS);
   assert(out_sets[0] == VK_NULL_HANDLE && out_sets[1] == VK_NULL_HANDLE);
   struct hk_descriptor_pool *hk_pool = hk_descriptor_pool_from_handle(pool);
   assert(list_is_empty(&hk_pool->sets));

   const VkDescriptorSetAllocateInfo alloc_null_pool = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = VK_NULL_HANDLE,
      .descriptorSetCount = 1,
      .pSetLayouts = &layouts_with_null[0],
   };
   out_sets[0] = (VkDescriptorSet)(uintptr_t)0xdead;
   assert(hk_AllocateDescriptorSets(dev, &alloc_null_pool, out_sets) != VK_SUCCESS);
   assert(out_sets[0] == VK_NULL_HANDLE);
   vk_descriptor_set_layout_unref(&e->dev.vk, &empty_layout->vk);

   /* Free/Reset/Update/Push/StorageBacking/GetDescriptorEXT NULL guards. */
   assert(hk_FreeDescriptorSets(dev, VK_NULL_HANDLE, 1, out_sets) == VK_SUCCESS);
   assert(hk_FreeDescriptorSets(dev, pool, 1, NULL) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, VK_NULL_HANDLE, 0) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, pool, 0) == VK_SUCCESS);

   hk_UpdateDescriptorSets(dev, 1, NULL, 0, NULL);
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, NULL);

   struct hk_push_descriptor_set push = {0};
   assert(!hk_push_descriptor_set_update(NULL, layout, 0, NULL));
   assert(!hk_push_descriptor_set_update(&push, NULL, 0, NULL));
   assert(hk_push_descriptor_set_update(&push, layout, 1, NULL));
   assert(!hk_push_descriptor_set_update_template(NULL, layout, NULL, NULL));
   assert(!hk_push_descriptor_set_update_template(&push, NULL, NULL, NULL));

   struct hk_descriptor_set set = {0};
   struct hk_storage_backing sb = {0};
   set.storage_backings = &sb;
   assert(!hk_descriptor_set_storage_backing(&set, 0, &sb));
   set.layout = layout;
   assert(!hk_descriptor_set_storage_backing(&set, 0, NULL));

   uint8_t desc_out[32] = {0};
   const VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   hk_GetDescriptorEXT(VK_NULL_HANDLE, &get_info, sizeof(desc_out), desc_out);

   hk_DestroyDescriptorPool(dev, pool, NULL);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_cacheline_coalescing(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Array of 16 UBO descriptors (16B stride each -> 4 per 64B cache line). */
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 16,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, &binding, 1, NULL);
   assert(layout->binding[0].stride == 16);

   const uint32_t set_size =
      align64(layout->non_variable_descriptor_buffer_size, 64);
   uint8_t *buf = aligned_alloc(64, set_size);
   assert(buf);
   memset(buf, 0, set_size);

   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size, true);

   VkDescriptorBufferInfo buf_info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0,
      .range = 256,
   };

   /* 1. Same 64B cache line (elem 0 at +0, elem 2 at +32) + immediately
    *    adjacent cache line start (elem 4 at +64 == ALIGN_POT(48, 64))
    *    all coalesce into 1 flush [0, 80). */
   VkWriteDescriptorSet same_and_adj[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &buf_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 2,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &buf_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 4,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &buf_info,
      },
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 3, same_and_adj, 0, NULL);
   assert(flush_count == 1);
   assert(fence_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 80);

   /* 2. Disjoint gap past ALIGN_POT(end, 64): elem 0 [0, 16) -> ALIGN_POT=64,
    *    elem 5 [80, 96) -> 80 > 64 -> 2 separate flushes. */
   VkWriteDescriptorSet wide_gap[2] = { same_and_adj[0], same_and_adj[0] };
   wide_gap[1].dstArrayElement = 5;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, wide_gap, 0, NULL);
   assert(flush_count == 2);
   assert(fence_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset);
   assert(flushes[0].size == 16);
   assert(flushes[1].start == buf + layout->binding[0].offset + 80);
   assert(flushes[1].size == 16);

   /* 3. Reverse-order writes on same cache line (elem 2 [32, 48) then elem 0
    *    [0, 16)) must flush separately and never underflow size. */
   VkWriteDescriptorSet reverse[2] = { same_and_adj[1], same_and_adj[0] };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, reverse, 0, NULL);
   assert(flush_count == 2);
   assert(fence_count == 1);
   assert(flushes[0].start == buf + layout->binding[0].offset + 32);
   assert(flushes[0].size == 16);
   assert(flushes[1].start == buf + layout->binding[0].offset);
   assert(flushes[1].size == 16);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_linear_descriptor_pool_and_freelist(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17C, true);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding cs_ssbo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutBinding fs_ubo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutBinding dyn_ubo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkSampler imm_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding imm_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = &imm_sampler,
   };

   struct hk_descriptor_set_layout *cs_layout =
      create_layout(e, 0, &cs_ssbo_binding, 1, NULL);
   struct hk_descriptor_set_layout *fs_layout =
      create_layout(e, 0, &fs_ubo_binding, 1, NULL);
   struct hk_descriptor_set_layout *dyn_layout =
      create_layout(e, 0, &dyn_ubo_binding, 1, NULL);
   struct hk_descriptor_set_layout *imm_layout =
      create_layout(e, 0, &imm_binding, 1, NULL);

   /* Precomputed layout flags match binding properties and survive layout
    * serialization/deserialization. */
   assert(cs_layout->has_compute_storage_backing);
   assert(!cs_layout->has_immutable_samplers);
   assert(!fs_layout->has_compute_storage_backing);
   assert(!fs_layout->has_immutable_samplers);
   assert(!dyn_layout->has_compute_storage_backing);
   assert(imm_layout->has_immutable_samplers);

   struct blob blob;
   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, cs_layout));
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *cs_deser =
      hk_descriptor_set_layout_deserialize(&e->dev, &reader);
   assert(cs_deser != NULL);
   assert(cs_deser->has_compute_storage_backing);
   assert(!cs_deser->has_immutable_samplers);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_deser->vk);
   blob_finish(&blob);

   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, fs_layout));
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *fs_deser =
      hk_descriptor_set_layout_deserialize(&e->dev, &reader);
   assert(fs_deser != NULL);
   assert(!fs_deser->has_compute_storage_backing);
   vk_descriptor_set_layout_unref(&e->dev.vk, &fs_deser->vk);
   blob_finish(&blob);

   /* Linear pool (no FREE_DESCRIPTOR_SET_BIT): bump allocation, multi-set
    * rollback on OOM, reset to 0, and zero-dynamic set recycling. */
   const uint32_t set_stride =
      align64(cs_layout->non_variable_descriptor_buffer_size, HK_MIN_UBO_ALIGNMENT);
   assert(set_stride > 0);
   const size_t pool_bytes = (size_t)set_stride * 2;
   uint8_t *pool_mem = calloc(1, pool_bytes);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x60000000), .size_B = pool_bytes};
   struct agx_bo bo = {.va = &va, .size = pool_bytes};

   const VkDescriptorPoolCreateInfo linear_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool linear_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &linear_ci, NULL, &linear_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *linear_pool =
      hk_descriptor_pool_from_handle(linear_pool_h);
   assert(linear_pool->linear);
   assert(linear_pool->recycle_sets);
   assert(linear_pool->linear_offset == 0);
   linear_pool->bo = &bo;
   linear_pool->mapped_ptr = pool_mem;

   VkDescriptorSetLayout two_cs[2] = {
      hk_descriptor_set_layout_to_handle(cs_layout),
      hk_descriptor_set_layout_to_handle(fs_layout),
   };
   VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo alloc_two = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 2,
      .pSetLayouts = two_cs,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_two, sets) == VK_SUCCESS);
   struct hk_descriptor_set *s0 = hk_descriptor_set_from_handle(sets[0]);
   struct hk_descriptor_set *s1 = hk_descriptor_set_from_handle(sets[1]);
   assert(s0->addr == va.addr);
   assert(s1->addr == va.addr + set_stride);
   assert(linear_pool->linear_offset == pool_bytes);
   assert(s0->storage_backings != NULL);
   assert(s1->storage_backings == NULL);
   s0->update_seq = 7;
   s0->vs_img_bloom = 0x1234;
   s1->update_seq = 9;
   s1->vs_img_bloom = 0x5678;

   /* Resetting returns linear_offset to 0 and moves both sets to free_sets. */
   assert(hk_ResetDescriptorPool(dev, linear_pool_h, 0) == VK_SUCCESS);
   assert(linear_pool->linear_offset == 0);
   assert(list_is_empty(&linear_pool->sets));
   assert(!list_is_empty(&linear_pool->free_sets));

   /* Re-allocating reuses recycled set objects and zeroes stale metadata. */
   VkDescriptorSetLayout one_cs = hk_descriptor_set_layout_to_handle(cs_layout);
   VkDescriptorSet reused_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_one = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_cs,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_one, &reused_h) == VK_SUCCESS);
   struct hk_descriptor_set *reused = hk_descriptor_set_from_handle(reused_h);
   assert(reused == s0 || reused == s1);
   assert(reused->addr == va.addr);
   assert(reused->update_seq == 0);
   assert(reused->vs_img_bloom == 0);
   assert(linear_pool->linear_offset == set_stride);

   /* Multi-set alloc that fails on the second set rolls back linear_offset so a
    * subsequent 1-set alloc still lands at va.addr + set_stride. */
   VkDescriptorSet fail_sets[2] = {
      (VkDescriptorSet)(uintptr_t)0x1,
      (VkDescriptorSet)(uintptr_t)0x2,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_two, fail_sets) ==
          VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(fail_sets[0] == VK_NULL_HANDLE && fail_sets[1] == VK_NULL_HANDLE);
   assert(linear_pool->linear_offset == set_stride);

   VkDescriptorSet second_h = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev, &alloc_one, &second_h) == VK_SUCCESS);
   assert(hk_descriptor_set_from_handle(second_h)->addr == va.addr + set_stride);

   /* Dynamic-descriptor sets bypass free_sets recycling on reset. */
   VkDescriptorSetLayout one_dyn = hk_descriptor_set_layout_to_handle(dyn_layout);
   VkDescriptorSet dyn_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_dyn = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_dyn,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_dyn, &dyn_h) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, linear_pool_h, 0) == VK_SUCCESS);
   assert(linear_pool->linear_offset == 0);
   unsigned free_count = 0;
   list_for_each_entry(struct hk_descriptor_set, iter, &linear_pool->free_sets,
                       link)
      free_count++;
   assert(free_count == 2);

   linear_pool->bo = NULL;
   linear_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, linear_pool_h, NULL);

   /* Non-linear pool (FREE_DESCRIPTOR_SET_BIT): uses VMA heap for BO space and
    * recycles zero-dynamic set structs across vkFreeDescriptorSets. */
   const VkDescriptorPoolCreateInfo free_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 0,
   };
   VkDescriptorPool free_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &free_ci, NULL, &free_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *free_pool =
      hk_descriptor_pool_from_handle(free_pool_h);
   assert(!free_pool->linear);
   assert(free_pool->recycle_sets);
   free_pool->bo = &bo;
   free_pool->mapped_ptr = pool_mem;
   util_vma_heap_init(&free_pool->heap, va.addr, bo.size);

   const VkDescriptorSetAllocateInfo alloc_free_one = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = free_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_cs,
   };
   VkDescriptorSet fh0 = VK_NULL_HANDLE, fh1 = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev, &alloc_free_one, &fh0) == VK_SUCCESS);
   struct hk_descriptor_set *fs0 = hk_descriptor_set_from_handle(fh0);
   assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &fh0) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_free_one, &fh1) == VK_SUCCESS);
   assert(hk_descriptor_set_from_handle(fh1) == fs0);

   assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &fh1) == VK_SUCCESS);
   free_pool->bo = NULL;
   free_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, free_pool_h, NULL);

   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &imm_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &dyn_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &fs_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_layout->vk);
   destroy_env(e);
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : NULL;
   if (mode) {
      if (strcmp(mode, "mutable-missing") == 0) {
         test_mutable_missing_type_lists(AGX_CHIP_G13G);
         test_mutable_missing_type_lists(AGX_CHIP_G17P);
         return 0;
      }
      if (strcmp(mode, "layout-binding-wrap") == 0) {
         test_layout_binding_and_sampler_wrap();
         return 0;
      }
      if (strcmp(mode, "layout-size-overflow") == 0) {
         test_layout_size_and_dynamic_overflow();
         return 0;
      }
      if (strcmp(mode, "table-reserve") == 0) {
         test_descriptor_table_reserve_underflow();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-plane-and-storage-bounds") == 0) {
         test_desc_set_plane_and_storage_bounds();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-buffer-range-and-accel-guards") == 0) {
         test_desc_set_buffer_range_and_accel_guards();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-copy-transactional-backing") == 0) {
         test_desc_set_copy_transactional_backing();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-null-and-pool-guards") == 0) {
         test_desc_set_null_and_pool_guards();
         return 0;
      }
      fprintf(stderr, "unknown mode: %s\n", mode);
      return 2;
   }

   test_copy_strided_buffer_array(AGX_CHIP_G15G, false);
   test_copy_strided_buffer_array(AGX_CHIP_G16G, false);
   test_copy_strided_buffer_array(AGX_CHIP_G17P, false);
   test_copy_strided_buffer_array(AGX_CHIP_G17S, true);
   test_contiguous_array_types(AGX_CHIP_G13G, false);
   test_contiguous_array_types(AGX_CHIP_G15G, false);
   test_contiguous_array_types(AGX_CHIP_G16G, false);
   test_contiguous_array_types(AGX_CHIP_G17P, false);
   test_contiguous_array_types(AGX_CHIP_G17S, true);
   test_contiguous_array_types(AGX_CHIP_G17C, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G13G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G15G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G16G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17P, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17S, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17C, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G18G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G13G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G15G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G16G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G17P, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G17S, true);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G18G, false);
   test_mutable_and_ycbcr_gap_safety();
   test_cacheline_coalescing();
   test_gen10_mutable_and_null_descriptors(AGX_CHIP_G17S, true);
   test_gen10_mutable_and_null_descriptors(AGX_CHIP_G18G, false);
   test_allocate_immutable_samplers_single_flush();
   test_update_seq_after_publish();
   test_mutable_missing_type_lists(AGX_CHIP_G13G);
   test_mutable_missing_type_lists(AGX_CHIP_G17P);
   test_layout_binding_and_sampler_wrap();
   test_layout_size_and_dynamic_overflow();
   test_descriptor_table_reserve_underflow();
   test_desc_set_plane_and_storage_bounds();
   test_desc_set_buffer_range_and_accel_guards();
   test_desc_set_copy_transactional_backing();
   test_desc_set_null_and_pool_guards();
   test_linear_descriptor_pool_and_freelist();
   printf("PASS: batched descriptor array publication, vkGetDescriptorEXT, and 8e288e5db parity across AGX2, Gen9, and Gen10\n");
   return 0;
}
