/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * A depthwise or GEMM compute shader fuses with the clamp after it at
 * submission by compiling a variant from its producer state: its NIR before
 * hk_lower_nir(), its compile options and its set layouts. A shader that
 * comes from a pipeline cache or a shader binary must bring that state with
 * it, or it is never fused. Round-trips descriptor set layouts and producers
 * through their serializers and checks that the result compiles exactly what
 * the original does: the same NIR, options, and layouts by the hash the
 * shader cache keys them with.
 */
#undef NDEBUG
#include "hk_cmd_buffer.h"
#include "hk_compute_pair.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_shader.h"

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx_bo.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "vk_instance.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct hk_descriptor_set_layout *
create_layout(struct hk_device *dev, VkDescriptorSetLayoutCreateFlags flags,
              const VkDescriptorSetLayoutBinding *bindings,
              uint32_t binding_count)
{
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = flags,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info, NULL,
                                       &handle) == VK_SUCCESS);
   return hk_descriptor_set_layout_from_handle(handle);
}

static void
check_layout_equal(const struct hk_descriptor_set_layout *a,
                   const struct hk_descriptor_set_layout *b)
{
   assert(a->vk.flags == b->vk.flags);
   assert(a->vk.dynamic_descriptor_count == b->vk.dynamic_descriptor_count);
   assert(!memcmp(a->vk.blake3, b->vk.blake3, sizeof(a->vk.blake3)));
   assert(a->descriptor_generation == b->descriptor_generation);
   assert(a->native_sampler_indices == b->native_sampler_indices);
   assert(a->non_variable_descriptor_buffer_size ==
          b->non_variable_descriptor_buffer_size);
   assert(a->max_buffer_size == b->max_buffer_size);
   assert(a->has_update_after_bind == b->has_update_after_bind);
   assert(a->has_uab_vs_images == b->has_uab_vs_images);
   assert(a->binding_count == b->binding_count);
   for (uint32_t i = 0; i < a->binding_count; ++i) {
      assert(a->binding[i].type == b->binding[i].type);
      assert(a->binding[i].stage_flags == b->binding[i].stage_flags);
      assert(a->binding[i].flags == b->binding[i].flags);
      assert(a->binding[i].array_size == b->binding[i].array_size);
      assert(a->binding[i].offset == b->binding[i].offset);
      assert(a->binding[i].stride == b->binding[i].stride);
      assert(a->binding[i].dynamic_buffer_index ==
             b->binding[i].dynamic_buffer_index);
      assert(b->binding[i].immutable_samplers == NULL);
   }
}

static struct hk_descriptor_set_layout *
round_trip_layout(struct hk_device *dev,
                  const struct hk_descriptor_set_layout *layout)
{
   struct blob blob;
   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, layout));
   assert(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *copy =
      hk_descriptor_set_layout_deserialize(dev, &reader);
   assert(copy && reader.current == reader.end && !reader.overrun);
   check_layout_equal(layout, copy);

   /* A blob cut short holds no layout. */
   blob_reader_init(&reader, blob.data, blob.size - 1);
   assert(hk_descriptor_set_layout_deserialize(dev, &reader) == NULL);

   blob_finish(&blob);
   return copy;
}

/* A compute shader writing three storage buffers' worth of loads to a
 * fourth, in the form hk_compute_pair_producer_create() takes. */
static nir_shader *
build_producer_nir(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "compute_pair_producer");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.num_ssbos = 4;

   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *offset = nir_imul_imm(&b, id, 4);
   nir_def *sum = nir_imm_float(&b, 0.0);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *v = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, i), offset,
                                 .align_mul = 4);
      sum = nir_fadd(&b, sum, v);
   }
   nir_store_ssbo(&b, sum, nir_imm_int(&b, 3), offset, .align_mul = 4);
   return b.shader;
}

static void
nir_bytes(const nir_shader *nir, struct blob *out)
{
   blob_init(out);
   nir_serialize(out, nir, false);
   assert(!out->out_of_memory);
}

static void
check_producer_equal(const struct hk_compute_pair_producer *a,
                     const struct hk_compute_pair_producer *b)
{
   assert(!memcmp(&a->info, &b->info, sizeof(a->info)));
   assert(a->flags == b->flags);
   assert(!memcmp(&a->robustness, &b->robustness, sizeof(a->robustness)));
   assert(a->next_stage_mask == b->next_stage_mask);
   assert(a->features == b->features);
   assert(a->set_layout_count == b->set_layout_count);
   for (uint32_t s = 0; s < a->set_layout_count; ++s) {
      assert(!a->set_layouts[s] == !b->set_layouts[s]);
      if (a->set_layouts[s])
         check_layout_equal(vk_to_hk_descriptor_set_layout(a->set_layouts[s]),
                            vk_to_hk_descriptor_set_layout(b->set_layouts[s]));
   }
   assert(b->variant_count == 0);

   struct blob na, nb;
   nir_bytes(a->nir, &na);
   nir_bytes(b->nir, &nb);
   assert(na.size == nb.size && !memcmp(na.data, nb.data, na.size));
   blob_finish(&na);
   blob_finish(&nb);
}

static void
check_producer(struct hk_device *dev, struct hk_descriptor_set_layout *set0,
               struct hk_descriptor_set_layout *set2,
               struct hk_descriptor_set_layout *sampled)
{
   const struct vk_pipeline_robustness_state robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2_EXT,
      .null_uniform_buffer_descriptor = true,
      .null_storage_buffer_descriptor = true,
   };
   /* Set 1 is unused: a hole in the pipeline layout. */
   struct vk_descriptor_set_layout *layouts[3] = {&set0->vk, NULL, &set2->vk};
   nir_shader *nir = build_producer_nir();
   const struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .flags = VK_SHADER_CREATE_DISPATCH_BASE_BIT_EXT,
      .next_stage_mask = 0,
      .nir = nir,
      .robustness = &robustness,
      .set_layout_count = ARRAY_SIZE(layouts),
      .set_layouts = layouts,
   };
   const struct hk_compute_pair_info pair = {
      .version = HK_COMPUTE_PAIR_INFO_VERSION,
      .role = HK_COMPUTE_PAIR_DEPTHWISE,
   };

   struct hk_compute_pair_producer *p =
      hk_compute_pair_producer_create(dev, &info, 0x15, &pair, nir);
   assert(p);

   struct blob blob;
   blob_init(&blob);
   assert(hk_compute_pair_producer_serialize(&blob, p));
   assert(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_compute_pair_producer *q =
      hk_compute_pair_producer_deserialize(dev, &reader, &pair);
   assert(q && reader.current == reader.end && !reader.overrun);
   check_producer_equal(p, q);

   /* The restored producer writes the same bytes again. */
   struct blob again;
   blob_init(&again);
   assert(hk_compute_pair_producer_serialize(&again, q));
   assert(again.size == blob.size && !memcmp(again.data, blob.data, blob.size));
   blob_finish(&again);

   /* Only depthwise and GEMM shaders have producers. */
   const struct hk_compute_pair_info clamp = {
      .version = HK_COMPUTE_PAIR_INFO_VERSION,
      .role = HK_COMPUTE_PAIR_CLAMP,
   };
   blob_reader_init(&reader, blob.data, blob.size);
   assert(hk_compute_pair_producer_deserialize(dev, &reader, &clamp) == NULL);
   struct hk_compute_pair_producer *c =
      hk_compute_pair_producer_create(dev, &info, 0x15, &clamp, nir);
   assert(c);
   struct blob none;
   blob_init(&none);
   assert(!hk_compute_pair_producer_serialize(&none, c));
   blob_finish(&none);
   hk_compute_pair_producer_unref(c);

   /* A blob cut short anywhere before its NIR holds no producer, whether
    * the cut falls in its options, in a set layout or between them.
    * (nir_deserialize() takes only what nir_serialize() wrote: no cut goes
    * into the NIR.) */
   struct blob nir_only;
   nir_bytes(p->nir, &nir_only);
   assert(nir_only.size + 16 < blob.size);
   for (size_t size = 0; size + nir_only.size + 16 < blob.size; ++size) {
      blob_reader_init(&reader, blob.data, size);
      assert(hk_compute_pair_producer_deserialize(dev, &reader, &pair) == NULL);
   }
   blob_finish(&nir_only);

   hk_compute_pair_producer_unref(q);
   blob_finish(&blob);

   /* A producer over a layout with immutable samplers is not written. */
   layouts[1] = &sampled->vk;
   struct hk_compute_pair_producer *s =
      hk_compute_pair_producer_create(dev, &info, 0x15, &pair, nir);
   assert(s);
   blob_init(&blob);
   assert(!hk_compute_pair_producer_serialize(&blob, s));
   blob_finish(&blob);
   hk_compute_pair_producer_unref(s);

   hk_compute_pair_producer_unref(p);
   ralloc_free(nir);
}

static void
check_chip(enum agx_chip chip)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   /* The set of a depthwise convolution: input, weights, bias, output. */
   const VkDescriptorSetLayoutBinding storage[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   /* Holes, arrays, dynamic buffers and images. */
   const VkDescriptorSetLayoutBinding mixed[] = {
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 2, VK_SHADER_STAGE_ALL, NULL},
      {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 3, VK_SHADER_STAGE_ALL, NULL},
      {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL, NULL},
      {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2, VK_SHADER_STAGE_ALL, NULL},
      {7, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL},
   };

   struct hk_descriptor_set_layout *set0 = create_layout(dev, 0, storage, 4);
   struct hk_descriptor_set_layout *set2 =
      create_layout(dev, 0, mixed, ARRAY_SIZE(mixed));
   struct hk_descriptor_set_layout *push = create_layout(
      dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, storage, 4);

   struct hk_descriptor_set_layout *layouts[] = {set0, set2, push};
   for (unsigned i = 0; i < ARRAY_SIZE(layouts); ++i) {
      struct hk_descriptor_set_layout *copy = round_trip_layout(dev, layouts[i]);
      vk_descriptor_set_layout_unref(&dev->vk, &copy->vk);
   }

   /* A layout with an immutable sampler. */
   struct hk_rc_sampler hw = {.index = 1};
   struct hk_sampler sampler = {
      .plane_count = 1,
      .planes = {{.hw = &hw}},
   };
   vk_object_base_init(NULL, &sampler.vk.base, VK_OBJECT_TYPE_SAMPLER);
   const VkSampler sampler_handle = hk_sampler_to_handle(&sampler);
   const VkDescriptorSetLayoutBinding immutable[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &sampler_handle},
   };
   struct hk_descriptor_set_layout *sampled =
      create_layout(dev, 0, immutable, 1);
   struct blob blob;
   blob_init(&blob);
   assert(!hk_descriptor_set_layout_serialize(&blob, sampled));
   assert(blob.size == 0);
   blob_finish(&blob);

   /* Non-YCbCr immutable sampler properties that affect shader codegen (bias
    * folding and hk_d3d_nearest_mip no-op dropping) must move the layout hash,
    * as must replacing an immutable sampler with a mutable one. */
   const VkDescriptorSetLayoutBinding mutable_sampler[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *mut =
      create_layout(dev, 0, mutable_sampler, 1);
   assert(memcmp(sampled->vk.blake3, mut->vk.blake3,
                 sizeof(sampled->vk.blake3)));
   vk_descriptor_set_layout_unref(&dev->vk, &mut->vk);

   struct hk_sampler biased_sampler = sampler;
   biased_sampler.mip_lod_bias = 1.0f / 64.0f;
   const VkSampler biased_handle = hk_sampler_to_handle(&biased_sampler);
   const VkDescriptorSetLayoutBinding biased_imm[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &biased_handle},
   };
   struct hk_descriptor_set_layout *biased =
      create_layout(dev, 0, biased_imm, 1);
   assert(memcmp(sampled->vk.blake3, biased->vk.blake3,
                 sizeof(sampled->vk.blake3)));

   struct hk_sampler noop_sampler = biased_sampler;
   noop_sampler.d3d_nearest_mip_noop_at_zero = true;
   const VkSampler noop_handle = hk_sampler_to_handle(&noop_sampler);
   const VkDescriptorSetLayoutBinding noop_imm[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &noop_handle},
   };
   struct hk_descriptor_set_layout *noop = create_layout(dev, 0, noop_imm, 1);
   assert(memcmp(biased->vk.blake3, noop->vk.blake3, sizeof(biased->vk.blake3)));
   assert(memcmp(sampled->vk.blake3, noop->vk.blake3,
                 sizeof(sampled->vk.blake3)));

   vk_descriptor_set_layout_unref(&dev->vk, &noop->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &biased->vk);

   check_producer(dev, set0, set2, sampled);

   vk_descriptor_set_layout_unref(&dev->vk, &sampled->vk);
   for (unsigned i = 0; i < ARRAY_SIZE(layouts); ++i)
      vk_descriptor_set_layout_unref(&dev->vk, &layouts[i]->vk);
   free(dev);
   free(pdev);
}

static void
check_fused_m5_dispatch(enum agx_chip chip, uint32_t clusters, uint32_t dies,
                        bool expect_ok, uint32_t expected_tail)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_shader *s = calloc(1, sizeof(*s));
   struct hk_linked_shader *linked = calloc(1, sizeof(*linked));
   assert(pdev && dev && s && linked);

   pdev->dev.chip = chip;
   pdev->vk.properties.maxComputeWorkGroupInvocations = 1024;
   dev->vk.physical = &pdev->vk;
   dev->dev.chip = chip;
   dev->dev.shader_base = UINT64_C(0x10000000000);
   dev->dev.params.num_clusters_total = clusters;
   dev->dev.params.num_dies = dies;

   struct agx_va shader_va = {
      .addr = dev->dev.shader_base + 0x400,
      .size_B = 0x100,
   };
   struct agx_bo shader_bo = {
      .va = &shader_va,
   };
   linked->b.bo = &shader_bo;
   linked->b.size = 64;
   linked->b.nr_gprs = 8;

   s->only_linked = linked;
   s->info.stage = MESA_SHADER_COMPUTE;
   s->b.info.stage = MESA_SHADER_COMPUTE;
   s->b.info.workgroup_size[0] = 64;
   s->b.info.workgroup_size[1] = 1;
   s->b.info.workgroup_size[2] = 1;
   s->b.info.agx3_staging_known = true;
   s->b.info.agx3_staging_halfs = 2;

   struct hk_compute_pair_dispatch p = {
      .exec_local = {64, 1, 1},
      .exec_threads = {64, 1, 1},
      .root_va = UINT64_C(0x200000000),
      .root_size = sizeof(struct hk_root_descriptor_table),
   };

   uint8_t cs_bytes[HK_CS_SPACE_PADDING + 256];
   memset(cs_bytes, 0, sizeof(cs_bytes));
   struct hk_cs cs = {
      .type = HK_CS_CDM,
      .start = cs_bytes,
      .current = cs_bytes,
      .end = cs_bytes + sizeof(cs_bytes),
   };

   uint8_t ioto_buf[512];
   size_t ioto_used = 0;
   const bool ok = hk_emit_fused_compute_dispatch(
      dev, &cs, s, &p, ioto_buf, dev->dev.shader_base + 0x8000,
      sizeof(ioto_buf), &ioto_used);
   assert(ok == expect_ok);
   if (expect_ok) {
      assert(ioto_used > 0);
      assert((const uint8_t *)cs.current >=
             (const uint8_t *)cs.start + sizeof(uint32_t));
      uint32_t tail = 0;
      memcpy(&tail, (const uint8_t *)cs.current - sizeof(tail), sizeof(tail));
      assert(tail == expected_tail);
   }

   free(linked);
   free(s);
   free(dev);
   free(pdev);
}

static struct hk_device *
make_test_device(enum agx_chip chip, struct hk_physical_device **pdev_out)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   *pdev_out = pdev;
   return dev;
}

static bool
layout_blob_has_stage_flags(struct hk_device *dev)
{
   const VkDescriptorSetLayoutBinding b = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
   };
   struct hk_descriptor_set_layout *layout = create_layout(dev, 0, &b, 1);
   struct blob blob;
   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, layout));
   const size_t size = blob.size;
   blob_finish(&blob);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   /* Header is 24 bytes (including 2 bytes uint32 alignment padding);
    * bindings are 23 bytes with stage_flags, 19 without. */
   return size == 24u + 23u;
}

static void
write_layout_header(struct blob *blob, enum agx_chip chip,
                    VkDescriptorSetLayoutCreateFlags flags,
                    uint32_t dynamic_count, uint32_t non_var_size,
                    uint32_t max_size, uint32_t binding_count)
{
   blob_write_uint32(blob, flags);
   blob_write_uint32(blob, dynamic_count);
   blob_write_uint8(blob, agx_chip_descriptor_generation(chip));
   blob_write_uint8(blob, agx_chip_agx3_path(chip));
   blob_write_uint32(blob, non_var_size);
   blob_write_uint32(blob, max_size);
   blob_write_uint32(blob, binding_count);
}

static void
write_layout_binding(struct blob *blob, bool with_stage_flags, uint32_t type,
                     uint32_t stage_flags, uint32_t flags, uint32_t array_size,
                     uint32_t offset, uint16_t stride, uint8_t dyn_idx)
{
   blob_write_uint32(blob, type);
   if (with_stage_flags)
      blob_write_uint32(blob, stage_flags);
   blob_write_uint32(blob, flags);
   blob_write_uint32(blob, array_size);
   blob_write_uint32(blob, offset);
   blob_write_uint16(blob, stride);
   blob_write_uint8(blob, dyn_idx);
}

static bool
check_stage_flags_roundtrip(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 2,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorBindingFlags bflags[] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      0,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bflags),
      .pBindingFlags = bflags,
   };
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };

   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info, NULL,
                                       &handle) == VK_SUCCESS);
   struct hk_descriptor_set_layout *layout =
      hk_descriptor_set_layout_from_handle(handle);

   bool ok = layout->has_update_after_bind && layout->has_uab_vs_images &&
             layout->binding[0].stage_flags ==
                (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT) &&
             layout->binding[1].stage_flags == VK_SHADER_STAGE_COMPUTE_BIT;

   struct blob blob;
   blob_init(&blob);
   ok &= hk_descriptor_set_layout_serialize(&blob, layout);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *copy =
      hk_descriptor_set_layout_deserialize(dev, &reader);
   ok &= copy != NULL && reader.current == reader.end && !reader.overrun;
   if (copy) {
      ok &= copy->has_update_after_bind == layout->has_update_after_bind;
      ok &= copy->has_uab_vs_images == layout->has_uab_vs_images;
      ok &= copy->binding[0].stage_flags == layout->binding[0].stage_flags;
      ok &= copy->binding[1].stage_flags == layout->binding[1].stage_flags;
      vk_descriptor_set_layout_unref(&dev->vk, &copy->vk);
   }

   blob_finish(&blob);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   free(dev);
   free(pdev);
   if (!ok)
      fprintf(stderr, "FAIL: stage_flags / has_uab_vs_images lost in layout round-trip\n");
   return ok;
}

static bool
check_deserialize_header_validation(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);
   bool ok = true;

   /* (a) non_variable_size > max_buffer_size must be rejected. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 256, 64, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted non_variable_size > max_buffer_size\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (b) dynamic_descriptor_count > UINT8_MAX must be rejected. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 300, 0, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted dynamic_descriptor_count > UINT8_MAX\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (c) EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT without embedded_samplers must be rejected. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(
         &blob, AGX_CHIP_G17P,
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT, 0,
         0, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted EMBEDDED_IMMUTABLE_SAMPLERS flag\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   free(dev);
   free(pdev);
   return ok;
}

static bool
check_deserialize_binding_validation(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);
   const bool has_sf = layout_blob_has_stage_flags(dev);
   bool ok = true;

   /* Positive control: valid binding built with the same helper must deserialize. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 2, 0, 32, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (!l || reader.current != reader.end || reader.overrun ||
          l->binding_count != 1 ||
          l->binding[0].type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          (has_sf && l->binding[0].stage_flags != VK_SHADER_STAGE_COMPUTE_BIT)) {
         fprintf(stderr, "FAIL: positive control binding failed to deserialize\n");
         ok = false;
      }
      if (l)
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
      blob_finish(&blob);
   }

   /* (a) Invalid VkDescriptorType on a non-empty binding. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, 0x7fffu, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, 1, 0, 16, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted invalid VkDescriptorType\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (b) Binding span exceeding max_buffer_size. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, 64, 32, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted OOB binding span\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (c) Non-variable binding exceeding non_variable_size. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 32, 128, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 2, 32, 32, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted non-variable binding beyond non_variable_size\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (d) Dynamic buffer binding exceeding dynamic_descriptor_count. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 4, 0, 0, 1);
      write_layout_binding(&blob, has_sf,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, 0, 0, 2);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted dynamic binding beyond dynamic_descriptor_count\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (e) Dynamic buffer binding with non-zero stride. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 4, 64, 64, 1);
      write_layout_binding(&blob, has_sf,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 1, 0, 16, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted dynamic binding with non-zero stride\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (f) Non-dynamic binding with stride == 0 and offset > non_variable_size. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_SAMPLER,
                           VK_SHADER_STAGE_FRAGMENT_BIT, 0, 1, 128, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted zero-stride binding with OOB offset\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (g) Empty binding (array_size == 0) with non-zero garbage fields. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 0, 0, 32, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: accepted empty binding with non-zero fields\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   free(dev);
   free(pdev);
   return ok;
}

static bool
check_binding_flags_null_safe(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = NULL,
   };
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_info,
      .bindingCount = 1,
      .pBindings = &binding,
   };

   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   hk_GetDescriptorSetLayoutSupport(hk_device_to_handle(dev), &info, &support);

   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   VkResult res = hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info,
                                               NULL, &handle);
   bool ok = support.supported && res == VK_SUCCESS && handle != VK_NULL_HANDLE;
   if (handle != VK_NULL_HANDLE) {
      struct hk_descriptor_set_layout *layout =
         hk_descriptor_set_layout_from_handle(handle);
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   free(dev);
   free(pdev);
   return ok;
}

static bool
check_null_immutable_sampler_safe(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);

   const VkSampler null_sampler = VK_NULL_HANDLE;
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = &null_sampler,
   };
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &binding,
   };

   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   hk_GetDescriptorSetLayoutSupport(hk_device_to_handle(dev), &info, &support);

   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   VkResult res = hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info,
                                               NULL, &handle);
   bool ok = support.supported && res == VK_SUCCESS && handle != VK_NULL_HANDLE;
   if (handle != VK_NULL_HANDLE) {
      struct hk_descriptor_set_layout *layout =
         hk_descriptor_set_layout_from_handle(handle);
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   /* Also exercise hk_descriptor_set_layout_embed_samplers() with a NULL handle. */
   const VkDescriptorSetLayoutCreateInfo embed_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   VkDescriptorSetLayout embed_handle = VK_NULL_HANDLE;
   VkResult embed_res = hk_CreateDescriptorSetLayout(
      hk_device_to_handle(dev), &embed_info, NULL, &embed_handle);
   ok &= embed_res == VK_SUCCESS && embed_handle != VK_NULL_HANDLE;
   if (embed_handle != VK_NULL_HANDLE) {
      struct hk_descriptor_set_layout *layout =
         hk_descriptor_set_layout_from_handle(embed_handle);
      ok &= layout->embedded_samplers != NULL;
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   free(dev);
   free(pdev);
   return ok;
}

static void
init_test_instance(struct vk_instance *inst, struct hk_physical_device *pdev)
{
   memset(inst, 0, sizeof(*inst));
   vk_object_base_init(NULL, &inst->base, VK_OBJECT_TYPE_INSTANCE);
   inst->base.client_visible = true;
   list_inithead(&inst->debug_utils.callbacks);
   list_inithead(&inst->debug_report.callbacks);
   pdev->vk.instance = inst;
}

static bool
check_mutable_stride_align_guards(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);
   struct vk_instance inst;
   init_test_instance(&inst, pdev);
   VkDevice vk_dev = hk_device_to_handle(dev);
   bool ok = true;

   /* (a) MUTABLE_EXT with non-zero count and NULL pDescriptorTypes must fail
    * cleanly instead of dereferencing NULL. */
   {
      const VkMutableDescriptorTypeListEXT null_list = {
         .descriptorTypeCount = 1,
         .pDescriptorTypes = NULL,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &null_list,
      };
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mut_info,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted MUTABLE_EXT with NULL pDescriptorTypes in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with NULL MUTABLE_EXT pDescriptorTypes\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (b) Nested MUTABLE_EXT inside pDescriptorTypes must be rejected rather
    * than recursing infinitely or asserting. */
   {
      const VkDescriptorType nested_types[] = {VK_DESCRIPTOR_TYPE_MUTABLE_EXT};
      const VkMutableDescriptorTypeListEXT nested_list = {
         .descriptorTypeCount = ARRAY_SIZE(nested_types),
         .pDescriptorTypes = nested_types,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &nested_list,
      };
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mut_info,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted nested MUTABLE_EXT in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with nested MUTABLE_EXT\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (c) MUTABLE_EXT containing only dynamic buffer types must fail cleanly
    * rather than calling align(0, 0). */
   {
      const VkDescriptorType dyn_types[] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      };
      const VkMutableDescriptorTypeListEXT dyn_list = {
         .descriptorTypeCount = ARRAY_SIZE(dyn_types),
         .pDescriptorTypes = dyn_types,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &dyn_list,
      };
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mut_info,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted dynamic-only MUTABLE_EXT in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with dynamic-only MUTABLE_EXT\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (d) Invalid VkDescriptorType in layout creation, support query, and
    * descriptor pool creation must fail cleanly rather than hitting UNREACHABLE. */
   {
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = (VkDescriptorType)0x7fffu,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted invalid VkDescriptorType in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with invalid VkDescriptorType\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
      const VkDescriptorPoolSize pool_size = {
         .type = (VkDescriptorType)0x7fffu,
         .descriptorCount = 1,
      };
      const VkDescriptorPoolCreateInfo pool_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_size,
      };
      VkDescriptorPool pool = VK_NULL_HANDLE;
      VkResult pool_res =
         hk_CreateDescriptorPool(vk_dev, &pool_info, NULL, &pool);
      if (pool_res == VK_SUCCESS || pool != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created descriptor pool with invalid type\n");
         if (pool != VK_NULL_HANDLE)
            hk_DestroyDescriptorPool(vk_dev, pool, NULL);
         ok = false;
      }
   }

   /* Positive control: valid MUTABLE_EXT with UBO + SAMPLED_IMAGE succeeds. */
   {
      const VkDescriptorType valid_types[] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      };
      const VkMutableDescriptorTypeListEXT valid_list = {
         .descriptorTypeCount = ARRAY_SIZE(valid_types),
         .pDescriptorTypes = valid_types,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &valid_list,
      };
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 2,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &mut_info,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (!support.supported || res != VK_SUCCESS || handle == VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: valid MUTABLE_EXT layout rejected\n");
         ok = false;
      }
      if (handle != VK_NULL_HANDLE)
         vk_descriptor_set_layout_unref(
            &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
   }

   free(dev);
   free(pdev);
   return ok;
}

static bool
check_variable_binding_and_duplicate_guards(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);
   struct vk_instance inst;
   init_test_instance(&inst, pdev);
   VkDevice vk_dev = hk_device_to_handle(dev);
   bool ok = true;

   /* (a) NULL pBindings with non-zero bindingCount must fail cleanly. */
   {
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = NULL,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted NULL pBindings in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with NULL pBindings\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (b) Non-final VARIABLE_DESCRIPTOR_COUNT_BIT must be rejected instead of
    * asserting or overlapping the subsequent binding's offset. */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 4,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 2,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      const VkDescriptorBindingFlags bflags[2] = {
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
         0,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = bflags,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags_info,
         .bindingCount = 2,
         .pBindings = bindings,
      };
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: accepted non-final variable descriptor binding\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (c) Dynamic buffer binding with VARIABLE_DESCRIPTOR_COUNT_BIT must be
    * rejected by both layout creation and support query. */
   {
      const VkDescriptorSetLayoutBinding binding = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
         .descriptorCount = 2,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      };
      const VkDescriptorBindingFlags bflag =
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
      const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1,
         .pBindingFlags = &bflag,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags_info,
         .bindingCount = 1,
         .pBindings = &binding,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted variable dynamic binding in support query\n");
         ok = false;
      }
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: created layout with variable dynamic binding\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (d) Duplicate binding numbers in pBindings must be rejected instead of
    * silently dropping the earlier binding. */
   {
      const VkDescriptorSetLayoutBinding dup_bindings[2] = {
         {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 2,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = dup_bindings,
      };
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (res == VK_SUCCESS || handle != VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: accepted duplicate binding number in pBindings\n");
         if (handle != VK_NULL_HANDLE)
            vk_descriptor_set_layout_unref(
               &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
         ok = false;
      }
   }

   /* (e) Two bindings with VARIABLE_DESCRIPTOR_COUNT_BIT must be rejected by
    * hk_GetDescriptorSetLayoutSupport(). */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      const VkDescriptorBindingFlags bflags[2] = {
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = bflags,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags_info,
         .bindingCount = 2,
         .pBindings = bindings,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
         .supported = VK_TRUE,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      if (support.supported != VK_FALSE) {
         fprintf(stderr, "FAIL: accepted multiple variable bindings in support query\n");
         ok = false;
      }
   }

   /* Positive control: final VARIABLE_DESCRIPTOR_COUNT_BIT succeeds. */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 4,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      const VkDescriptorBindingFlags bflags[2] = {
         0,
         VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = bflags,
      };
      const VkDescriptorSetLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags_info,
         .bindingCount = 2,
         .pBindings = bindings,
      };
      VkDescriptorSetLayoutSupport support = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
      };
      hk_GetDescriptorSetLayoutSupport(vk_dev, &info, &support);
      VkDescriptorSetLayout handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateDescriptorSetLayout(vk_dev, &info, NULL, &handle);
      if (!support.supported || res != VK_SUCCESS || handle == VK_NULL_HANDLE) {
         fprintf(stderr, "FAIL: valid final variable binding rejected\n");
         ok = false;
      }
      if (handle != VK_NULL_HANDLE)
         vk_descriptor_set_layout_unref(
            &dev->vk, &hk_descriptor_set_layout_from_handle(handle)->vk);
   }

   free(dev);
   free(pdev);
   return ok;
}

static bool
check_binding_offset_oob_and_deserialize_invariants(void)
{
   struct hk_physical_device *pdev = NULL;
   struct hk_device *dev = make_test_device(AGX_CHIP_G17P, &pdev);
   struct vk_instance inst;
   init_test_instance(&inst, pdev);
   VkDevice vk_dev = hk_device_to_handle(dev);
   const bool has_sf = layout_blob_has_stage_flags(dev);
   bool ok = true;

   /* (a) Out-of-bounds binding query in hk_GetDescriptorSetLayoutBindingOffsetEXT
    * and NULL layout guards must not read past layout->binding[]. */
   {
      const VkDescriptorSetLayoutBinding bindings[2] = {
         {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
         {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         },
      };
      struct hk_descriptor_set_layout *layout =
         create_layout(dev, 0, bindings, ARRAY_SIZE(bindings));
      VkDescriptorSetLayout handle = hk_descriptor_set_layout_to_handle(layout);

      VkDeviceSize off = 0xdeadbeefULL;
      hk_GetDescriptorSetLayoutBindingOffsetEXT(vk_dev, handle, 1, &off);
      if (off != layout->binding[1].offset) {
         fprintf(stderr, "FAIL: valid binding offset mismatch\n");
         ok = false;
      }

      off = 0xdeadbeefULL;
      hk_GetDescriptorSetLayoutBindingOffsetEXT(vk_dev, handle, 2, &off);
      if (off != 0) {
         fprintf(stderr, "FAIL: OOB binding index returned %llu instead of 0\n",
                 (unsigned long long)off);
         ok = false;
      }

      off = 0xdeadbeefULL;
      hk_GetDescriptorSetLayoutBindingOffsetEXT(vk_dev, VK_NULL_HANDLE, 0, &off);
      if (off != 0) {
         fprintf(stderr, "FAIL: NULL layout binding offset returned %llu\n",
                 (unsigned long long)off);
         ok = false;
      }

      VkDeviceSize sz = 0xdeadbeefULL;
      hk_GetDescriptorSetLayoutSizeEXT(vk_dev, VK_NULL_HANDLE, &sz);
      if (sz != 0) {
         fprintf(stderr, "FAIL: NULL layout size returned %llu\n",
                 (unsigned long long)sz);
         ok = false;
      }

      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   /* (b) Deserializing a non-final VARIABLE_DESCRIPTOR_COUNT_BIT binding must fail. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 32, 128, 2);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT,
                           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
                           2, 32, 16, 0);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 1, 0, 16, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: deserialized non-final variable binding\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (c) Deserializing a non-dynamic non-empty binding with stride == 0 and
    * in-bounds offset == 0 must fail. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 0, 64, 64, 1);
      write_layout_binding(&blob, has_sf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, 0, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: deserialized non-dynamic binding with stride == 0\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (d) Deserializing a dynamic binding with non-zero offset must fail. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 2, 64, 64, 1);
      write_layout_binding(&blob, has_sf,
                           VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, 1, 16, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: deserialized dynamic binding with non-zero offset\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   /* (e) Deserializing a dynamic binding with VARIABLE_DESCRIPTOR_COUNT_BIT must fail. */
   {
      struct blob blob;
      blob_init(&blob);
      write_layout_header(&blob, AGX_CHIP_G17P, 0, 2, 0, 0, 1);
      write_layout_binding(&blob, has_sf,
                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                           VK_SHADER_STAGE_COMPUTE_BIT,
                           VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
                           1, 0, 0, 0);
      struct blob_reader reader;
      blob_reader_init(&reader, blob.data, blob.size);
      struct hk_descriptor_set_layout *l =
         hk_descriptor_set_layout_deserialize(dev, &reader);
      if (l) {
         fprintf(stderr, "FAIL: deserialized variable dynamic binding\n");
         vk_descriptor_set_layout_unref(&dev->vk, &l->vk);
         ok = false;
      }
      blob_finish(&blob);
   }

   free(dev);
   free(pdev);
   return ok;
}

int
main(int argc, char **argv)
{
   if (argc == 2) {
      if (strcmp(argv[1], "--check-stage-flags-roundtrip") == 0)
         return check_stage_flags_roundtrip() ? 0 : 1;
      if (strcmp(argv[1], "--check-deserialize-header-validation") == 0)
         return check_deserialize_header_validation() ? 0 : 1;
      if (strcmp(argv[1], "--check-deserialize-binding-validation") == 0)
         return check_deserialize_binding_validation() ? 0 : 1;
      if (strcmp(argv[1], "--check-binding-flags-null-safe") == 0)
         return check_binding_flags_null_safe() ? 0 : 1;
      if (strcmp(argv[1], "--check-null-immutable-sampler-safe") == 0)
         return check_null_immutable_sampler_safe() ? 0 : 1;
      if (strcmp(argv[1], "--check-mutable-stride-align-guards") == 0)
         return check_mutable_stride_align_guards() ? 0 : 1;
      if (strcmp(argv[1], "--check-variable-binding-and-duplicate-guards") == 0)
         return check_variable_binding_and_duplicate_guards() ? 0 : 1;
      if (strcmp(argv[1], "--check-binding-offset-oob-and-deserialize-invariants") == 0)
         return check_binding_offset_oob_and_deserialize_invariants() ? 0 : 1;
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }

   glsl_type_singleton_init_or_ref();
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P, AGX_CHIP_G17G, AGX_CHIP_G17S, AGX_CHIP_G17D,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i)
      check_chip(chips[i]);
   glsl_type_singleton_decref();

   assert(check_stage_flags_roundtrip());
   assert(check_deserialize_header_validation());
   assert(check_deserialize_binding_validation());
   assert(check_binding_flags_null_safe());
   assert(check_null_immutable_sampler_safe());
   assert(check_mutable_stride_align_guards());
   assert(check_variable_binding_and_duplicate_guards());
   assert(check_binding_offset_oob_and_deserialize_invariants());

   check_fused_m5_dispatch(AGX_CHIP_G17G, 2, 1, true, 0x60000160);
   check_fused_m5_dispatch(AGX_CHIP_G17G, 2, 2, true, 0x60000160);
   check_fused_m5_dispatch(AGX_CHIP_G17D, 8, 2, true, 0x6000017c);
   check_fused_m5_dispatch(AGX_CHIP_G17G, 0, 1, false, 0);
   check_fused_m5_dispatch(AGX_CHIP_G17D, 0, 2, false, 0);

   printf("PASS: compute-pair producers and their set layouts round-trip on "
          "%zu chips; layout validation and fused M5 dispatch verified\n",
          ARRAY_SIZE(chips));
   return 0;
}
