/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for AGX2 and AGX3 texel buffer descriptors in
 * hk_CreateBufferView() and hk_texel_buffer_descriptor():
 *   - AGX2 texture.height and pbe.height include + tail_offset_el and reject
 *     views exceeding AGX_TEXTURE_BUFFER_MAX_HEIGHT cleanly.
 *   - AGX2 4-byte-aligned VK_FORMAT_R32G32B32_{SFLOAT,UINT,SINT} views keep a
 *     16-byte-aligned descriptor address and encode (offset & 0xf) / 4 in
 *     buffer_offset_sw, while rejecting non-4-byte-aligned offsets.
 *   - AGX3 (G17P) metadata, height, and RGB32 paths remain unchanged.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agx_nir_texture.h"
#include "agx_pack.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_pbe_agx3_core.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_native_descriptor.h"
#include "hk_native_descriptor_pack.h"
#include "hk_physical_device.h"
#include "vk_alloc.h"

struct test_fixture {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_native_texture_descriptor *heap;
};

static void
fixture_init(struct test_fixture *f, enum agx_chip chip, uint32_t heap_entries)
{
   memset(f, 0, sizeof(*f));

   f->instance.vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   f->instance.vk.base.client_visible = true;
   list_inithead(&f->instance.vk.debug_utils.callbacks);
   list_inithead(&f->instance.vk.debug_report.callbacks);

   f->pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   f->pdev.vk.base.client_visible = true;
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.dev.chip = chip;

   f->dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.base.client_visible = true;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = chip;
   f->dev.dev.main_heap_base = UINT64_C(0x10000000);
   f->dev.dev.main_heap_size = UINT64_C(0x10000000);
   f->dev.dev.sparse_ro_offset = UINT64_C(1) << 39;

   u_rwlock_init(&f->dev.sparse_buffers.lock);
   list_inithead(&f->dev.sparse_buffers.list);

   if (heap_entries) {
      f->heap = calloc(heap_entries, sizeof(*f->heap));
      assert(f->heap);
      simple_mtx_init(&f->dev.sampled_images.mutex, mtx_plain);
      f->dev.sampled_images.desc_size = sizeof(*f->heap);
      f->dev.sampled_images.alloc = heap_entries;
      f->dev.sampled_images.max_alloc = heap_entries;
      f->dev.sampled_images.next_desc = 1;
      f->dev.sampled_images.map = f->heap;
      f->dev.sampled_images.free_table =
         calloc(heap_entries, sizeof(uint32_t));
      f->dev.sampled_images.replay_free_table =
         calloc(heap_entries, sizeof(uint32_t));
      assert(f->dev.sampled_images.free_table &&
             f->dev.sampled_images.replay_free_table);
   }
}

static void
fixture_finish(struct test_fixture *f)
{
   hk_texel_windows_finish(&f->dev);
   if (f->heap) {
      free(f->dev.sampled_images.free_table);
      free(f->dev.sampled_images.replay_free_table);
      simple_mtx_destroy(&f->dev.sampled_images.mutex);
      free(f->heap);
   }
   u_rwlock_destroy(&f->dev.sparse_buffers.lock);
}

static void
init_buffer(struct hk_buffer *buf, struct hk_device *dev, uint64_t addr,
            uint64_t size)
{
   memset(buf, 0, sizeof(*buf));
   buf->vk.base.type = VK_OBJECT_TYPE_BUFFER;
   buf->vk.base.device = &dev->vk;
   buf->vk.base.client_visible = true;
   buf->vk.device_address = addr;
   buf->vk.size = size;
}

static void
check_agx2_chip(enum agx_chip chip)
{
   const unsigned gen = agx_chip_descriptor_generation(chip);
   assert(hk_descriptor_generation_is_agx2(gen));

   struct test_fixture f;
   fixture_init(&f, chip, 0);

   struct hk_native_texture_descriptor null_tex;
   struct hk_native_pbe_descriptor null_pbe;
   assert(hk_set_null_native_texture(gen, &null_tex));
   assert(hk_set_null_native_pbe(gen, &null_pbe));

   const struct hk_storage_image_descriptor_layout layout =
      hk_storage_image_descriptor_layout(gen);
   const unsigned tex_size = hk_texture_descriptor_size(gen);
   const unsigned pbe_size = hk_pbe_descriptor_size(gen);
   const uint64_t base_addr = UINT64_C(0x1000000000);

   struct hk_buffer buf;
   init_buffer(&buf, &f.dev, base_addr, UINT64_C(0x400000000));

   /* 1. AGX2 texel buffer height must include + tail_offset_el. */
   const struct {
      VkFormat format;
      uint32_t blocksize_B;
      uint64_t offset;
      uint64_t elements;
      uint32_t expected_height;
      uint32_t expected_tail_el;
   } height_cases[] = {
      {VK_FORMAT_R32_UINT, 4, 0, 16384, 1, 0},
      {VK_FORMAT_R32_UINT, 4, 4, 16384, 2, 1},
      {VK_FORMAT_R32_UINT, 4, 4, 16383, 1, 1},
      {VK_FORMAT_R32_UINT, 4, 12, 16384, 2, 3},
      {VK_FORMAT_R8_UINT, 1, 15, 16384, 2, 15},
      {VK_FORMAT_R8_UINT, 1, 15, AGX_TEXTURE_BUFFER_MAX_SIZE - 15,
       AGX_TEXTURE_BUFFER_MAX_HEIGHT, 15},
      {VK_FORMAT_R32_UINT, 4, 4, AGX_TEXTURE_BUFFER_MAX_SIZE - 1,
       AGX_TEXTURE_BUFFER_MAX_HEIGHT, 1},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(height_cases); ++i) {
      const VkBufferViewCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&buf),
         .format = height_cases[i].format,
         .offset = height_cases[i].offset,
         .range = height_cases[i].elements * height_cases[i].blocksize_B,
      };
      VkBufferView bv_handle = VK_NULL_HANDLE;
      VkResult res = hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                         &bv_handle);
      assert(res == VK_SUCCESS);

      VK_FROM_HANDLE(hk_buffer_view, view, bv_handle);
      struct AGX_TEXTURE tex_u;
      struct AGX_PBE pbe_u;
      AGX_TEXTURE_unpack(NULL, (const uint8_t *)view->tex.opaque, &tex_u);
      AGX_PBE_unpack(NULL, (const uint8_t *)view->pbe.opaque, &pbe_u);

      assert(tex_u.width == AGX_TEXTURE_BUFFER_WIDTH);
      assert(tex_u.height == height_cases[i].expected_height);
      assert(tex_u.address == base_addr);
      assert(tex_u.buffer_size_sw == height_cases[i].elements);
      assert(tex_u.buffer_offset_sw == height_cases[i].expected_tail_el);

      assert(pbe_u.width == AGX_TEXTURE_BUFFER_WIDTH);
      assert(pbe_u.height == height_cases[i].expected_height);
      assert(pbe_u.buffer == base_addr);
      assert(pbe_u.buffer_offset_sw == height_cases[i].expected_tail_el);

      /* Descriptor-buffer path must match byte for byte. */
      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + height_cases[i].offset,
         .range = height_cases[i].elements * height_cases[i].blocksize_B,
         .format = height_cases[i].format,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
      assert(memcmp(packed + layout.texture, &view->tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &view->pbe, pbe_size) == 0);

      memset(packed, 0, sizeof(packed));
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      assert(memcmp(packed + layout.texture, &view->tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);

      hk_DestroyBufferView(hk_device_to_handle(&f.dev), bv_handle, NULL);
   }

   /* 2. Max-height boundary rejection when elements + tail_offset_el crosses
    * AGX_TEXTURE_BUFFER_MAX_SIZE (would require height == 16385).
    */
   const struct {
      VkFormat format;
      uint32_t blocksize_B;
      uint64_t offset;
      uint64_t elements;
   } overflow_cases[] = {
      {VK_FORMAT_R32_UINT, 4, 4, AGX_TEXTURE_BUFFER_MAX_SIZE},
      {VK_FORMAT_R8_UINT, 1, 15, AGX_TEXTURE_BUFFER_MAX_SIZE - 14},
      {VK_FORMAT_R32_UINT, 4, 0, AGX_TEXTURE_BUFFER_MAX_SIZE + 1},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(overflow_cases); ++i) {
      const VkBufferViewCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&buf),
         .format = overflow_cases[i].format,
         .offset = overflow_cases[i].offset,
         .range = overflow_cases[i].elements * overflow_cases[i].blocksize_B,
      };
      VkBufferView bv_handle = VK_NULL_HANDLE;
      assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                 &bv_handle) == VK_ERROR_FORMAT_NOT_SUPPORTED);
      assert(bv_handle == VK_NULL_HANDLE);

      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + overflow_cases[i].offset,
         .range = overflow_cases[i].elements * overflow_cases[i].blocksize_B,
         .format = overflow_cases[i].format,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
      assert(memcmp(packed + layout.texture, &null_tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);
   }

   /* Huge ranges must not overflow uint32_t/uint64_t height arithmetic. */
   {
      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 4,
         .range = UINT64_MAX & ~UINT64_C(0xf),
         .format = VK_FORMAT_R32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
      assert(memcmp(packed + layout.texture, &null_tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);
   }

   /* 3. AGX2 4-byte-aligned RGB32 uniform texel buffers (tail in {0,4,8,12}). */
   const VkFormat rgb32_formats[] = {
      VK_FORMAT_R32G32B32_SFLOAT,
      VK_FORMAT_R32G32B32_UINT,
      VK_FORMAT_R32G32B32_SINT,
   };
   const uint32_t rgb32_offsets[] = {0, 4, 8, 12};

   for (unsigned fi = 0; fi < ARRAY_SIZE(rgb32_formats); ++fi) {
      for (unsigned oi = 0; oi < ARRAY_SIZE(rgb32_offsets); ++oi) {
         const uint32_t tail = rgb32_offsets[oi];
         const uint64_t elements = 16384;
         const VkBufferViewCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = hk_buffer_to_handle(&buf),
            .format = rgb32_formats[fi],
            .offset = tail,
            .range = elements * 12,
         };
         VkBufferView bv_handle = VK_NULL_HANDLE;
         assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                    &bv_handle) == VK_SUCCESS);

         VK_FROM_HANDLE(hk_buffer_view, view, bv_handle);
         struct AGX_TEXTURE tex_u;
         AGX_TEXTURE_unpack(NULL, (const uint8_t *)view->tex.opaque, &tex_u);

         assert(tex_u.channels == AGX_CHANNELS_R32G32B32_EMULATED);
         assert(tex_u.address == base_addr);
         assert((tex_u.address & 0xf) == 0);
         assert(tex_u.buffer_size_sw == elements);
         assert(tex_u.buffer_offset_sw == tail / 4);
         assert(tex_u.width == AGX_TEXTURE_BUFFER_WIDTH);
         assert(tex_u.height == 1);
         assert(memcmp(&view->pbe, &null_pbe, pbe_size) == 0);

         /* Descriptor-buffer uniform path produces the same non-null texture
          * descriptor and null PBE.
          */
         uint8_t packed[64] = {0};
         const VkDescriptorAddressInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            .address = base_addr + tail,
            .range = elements * 12,
            .format = rgb32_formats[fi],
         };
         hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
         assert(memcmp(packed + layout.texture, &null_tex, tex_size) != 0);
         assert(memcmp(packed + layout.texture, &view->tex, tex_size) == 0);
         assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);

         /* RGB32 has no storage support: PBE stays null even if requested. */
         memset(packed, 0, sizeof(packed));
         hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
         assert(memcmp(packed + layout.texture, &view->tex, tex_size) == 0);
         assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);

         hk_DestroyBufferView(hk_device_to_handle(&f.dev), bv_handle, NULL);
      }
   }

   /* Zero-element RGB32 view (range < 12) stays valid with height 1 and size 0. */
   {
      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 4,
         .range = 4,
         .format = VK_FORMAT_R32G32B32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      struct AGX_TEXTURE tex_u;
      AGX_TEXTURE_unpack(NULL, packed + layout.texture, &tex_u);
      assert(tex_u.channels == AGX_CHANNELS_R32G32B32_EMULATED);
      assert(tex_u.address == base_addr);
      assert(tex_u.buffer_size_sw == 0);
      assert(tex_u.buffer_offset_sw == 1);
      assert(tex_u.height == 1);
   }

   /* 4. Unaligned offsets must be rejected by hk_texel_buffer_descriptor(). */
   for (uint32_t tail = 1; tail < 16; ++tail) {
      if (tail % 4 == 0)
         continue;
      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + tail,
         .range = 12 * 16,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      assert(memcmp(packed + layout.texture, &null_tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);
   }

   /* Non-RGB32 still requires full texel alignment (e.g. 8B for R32G32). */
   {
      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 4,
         .range = 8 * 16,
         .format = VK_FORMAT_R32G32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      assert(memcmp(packed + layout.texture, &null_tex, tex_size) == 0);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);
   }

   /* 5. Sparse buffer address applies sparse_ro_offset to sampled address
    * while preserving the 4-byte RGB32 word tail and 16-byte address alignment.
    */
   {
      struct agx_va sparse_va = {.addr = base_addr};
      struct hk_buffer sparse_buf;
      init_buffer(&sparse_buf, &f.dev, base_addr, UINT64_C(0x100000));
      sparse_buf.va = &sparse_va;
      list_addtail(&sparse_buf.sparse_link, &f.dev.sparse_buffers.list);
      p_atomic_set(&f.dev.sparse_buffers.count, 1);

      uint8_t packed[64] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 8,
         .range = 12 * 32,
         .format = VK_FORMAT_R32G32B32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      struct AGX_TEXTURE tex_u;
      AGX_TEXTURE_unpack(NULL, packed + layout.texture, &tex_u);
      assert(tex_u.channels == AGX_CHANNELS_R32G32B32_EMULATED);
      assert(tex_u.address == base_addr + f.dev.dev.sparse_ro_offset);
      assert(tex_u.buffer_size_sw == 32);
      assert(tex_u.buffer_offset_sw == 2);

      list_del(&sparse_buf.sparse_link);
      p_atomic_set(&f.dev.sparse_buffers.count, 0);
   }

   fixture_finish(&f);
}

static void
check_agx3_g17p_unchanged(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 1024);
   assert(hk_texel_windows_init(&f.dev) == VK_SUCCESS);

   const unsigned gen = agx_chip_descriptor_generation(AGX_CHIP_G17P);
   assert(gen == 9);

   struct hk_native_pbe_descriptor null_pbe;
   assert(hk_set_null_native_pbe(gen, &null_pbe));

   const uint64_t base_addr = f.dev.dev.main_heap_base + 0x1000;
   struct hk_buffer buf;
   init_buffer(&buf, &f.dev, base_addr, UINT64_C(0x100000));

   /* G17P hk_CreateBufferView: R32_UINT with tail_offset_el = 1, elements = 16384 */
   {
      const VkBufferViewCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&buf),
         .format = VK_FORMAT_R32_UINT,
         .offset = 4,
         .range = 16384 * 4,
      };
      VkBufferView bv_handle = VK_NULL_HANDLE;
      assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                 &bv_handle) == VK_SUCCESS);
      VK_FROM_HANDLE(hk_buffer_view, view, bv_handle);

      assert(view->buffer_metadata.elements == 16384);
      assert(view->buffer_metadata.offset_el == 1);
      assert(view->buffer_metadata.address == base_addr + 4);
      assert(view->buffer_metadata.rgb32 == 0);
      assert(view->sampled_heap_index > 0);

      struct AGX_TEXTURE_GEN9 tex9;
      assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)view->tex.opaque,
                                     &tex9));
      assert(tex9.address == base_addr);
      assert(tex9.width == AGX_TEXTURE_BUFFER_WIDTH);
      assert(tex9.height == 2);

      struct agx_pbe_agx3_2d_fields pbe9;
      assert(agx_pbe_agx3_2d_unpack(gen, view->pbe.opaque,
                                    sizeof(view->pbe.opaque), &pbe9));
      assert(pbe9.buffer == base_addr);
      assert(pbe9.width == AGX_TEXTURE_BUFFER_WIDTH);
      assert(pbe9.height == 2);

      hk_DestroyBufferView(hk_device_to_handle(&f.dev), bv_handle, NULL);
   }

   /* G17P hk_CreateBufferView: 4-byte-aligned RGB32 keeps metadata address */
   {
      const VkBufferViewCreateInfo ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&buf),
         .format = VK_FORMAT_R32G32B32_SFLOAT,
         .offset = 4,
         .range = 16384 * 12,
      };
      VkBufferView bv_handle = VK_NULL_HANDLE;
      assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                 &bv_handle) == VK_SUCCESS);
      VK_FROM_HANDLE(hk_buffer_view, view, bv_handle);

      assert(view->buffer_metadata.elements == 16384);
      assert(view->buffer_metadata.offset_el == 0);
      assert(view->buffer_metadata.address == base_addr + 4);
      assert(view->buffer_metadata.rgb32 == 1);

      struct AGX_TEXTURE_GEN9 tex9;
      assert(AGX_TEXTURE_GEN9_unpack(NULL, (const uint8_t *)view->tex.opaque,
                                     &tex9));
      assert(tex9.channels == AGX_CHANNELS_R32);
      assert(tex9.address == base_addr);
      assert(tex9.height == 1);
      assert(memcmp(&view->pbe, &null_pbe, sizeof(null_pbe)) == 0);

      hk_DestroyBufferView(hk_device_to_handle(&f.dev), bv_handle, NULL);
   }

   /* G17P hk_texel_buffer_descriptor: RGB32 at +8 keeps exact metadata address */
   {
      uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 8,
         .range = 64 * 12,
         .format = VK_FORMAT_R32G32B32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);

      struct hk_g17p_buffer_texture_metadata meta;
      memcpy(&meta, packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             sizeof(meta));
      assert(meta.elements == 64);
      assert(meta.offset_el == 0);
      assert(meta.address == base_addr + 8);
      assert(meta.rgb32 == 1);
   }

   fixture_finish(&f);
}

static void
check_agx3_descriptor_buffer_edge_cases(enum agx_chip chip)
{
   struct test_fixture f;
   fixture_init(&f, chip, 1024);
   assert(hk_texel_windows_init(&f.dev) == VK_SUCCESS);

   const unsigned gen = agx_chip_descriptor_generation(chip);
   assert(hk_descriptor_generation_is_agx3(gen));

   const struct hk_storage_image_descriptor_layout layout =
      hk_storage_image_descriptor_layout(gen);
   const unsigned pbe_size = hk_pbe_descriptor_size(gen);

   struct hk_native_pbe_descriptor null_pbe;
   assert(hk_set_null_native_pbe(gen, &null_pbe));

   uint8_t expected_null[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
   memcpy(expected_null + layout.pbe, &null_pbe, pbe_size);

   const uint64_t base_addr = f.dev.dev.main_heap_base + 0x1000;
   const uint64_t extra_addr =
      f.dev.dev.main_heap_base + f.dev.dev.main_heap_size + 0x1000;

   /* 1. Uniform texel buffers (and storage RGB32) must write the architectural
    * null PBE instead of leaving bytes [32..64) all zeroes. */
   {
      uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
      const VkDescriptorAddressInfoEXT u_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 4,
         .range = 64 * 4,
         .format = VK_FORMAT_R32_UINT,
      };
      memset(packed, 0, sizeof(packed));
      hk_texel_buffer_descriptor(&f.dev, &u_info, false, packed);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);

      const VkDescriptorAddressInfoEXT rgb32_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + 8,
         .range = 64 * 12,
         .format = VK_FORMAT_R32G32B32_UINT,
      };
      memset(packed, 0, sizeof(packed));
      hk_texel_buffer_descriptor(&f.dev, &rgb32_info, false, packed);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);

      memset(packed, 0, sizeof(packed));
      hk_texel_buffer_descriptor(&f.dev, &rgb32_info, true, packed);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) == 0);
   }

   /* 2. Zero-element storage texel buffer (0 < range < blocksize_B) at a
    * window-aligned address must clamp PBE height to 1 instead of packing
    * height == 0 (which fails and falls back to null_pbe). */
   {
      uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = f.dev.dev.main_heap_base,
         .range = 4,
         .format = VK_FORMAT_R32G32B32A32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
      assert(memcmp(packed + layout.pbe, &null_pbe, pbe_size) != 0);

      struct agx_pbe_agx3_2d_fields pbe_u;
      assert(agx_pbe_agx3_2d_unpack(gen, packed + layout.pbe, pbe_size, &pbe_u));
      assert(pbe_u.buffer == f.dev.dev.main_heap_base);
      assert(pbe_u.width == AGX_TEXTURE_BUFFER_WIDTH);
      assert(pbe_u.height == 1);

      struct hk_g17p_buffer_texture_metadata meta;
      memcpy(&meta, packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             sizeof(meta));
      assert(meta.elements == 0);
      assert(meta.offset_el == 0);
      assert(meta.address == f.dev.dev.main_heap_base);
   }

   /* 3. RGB32 must reject non-4-byte-aligned addresses and out-of-range
    * element counts with the null descriptor. */
   for (uint32_t tail = 1; tail < 16; ++tail) {
      if (tail % 4 == 0)
         continue;
      uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
      const VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = base_addr + tail,
         .range = 12 * 16,
         .format = VK_FORMAT_R32G32B32_SFLOAT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
      assert(memcmp(packed, expected_null, sizeof(expected_null)) == 0);
   }
   {
      const uint64_t bad_ranges[] = {
         ((uint64_t)AGX_TEXTURE_BUFFER_MAX_SIZE + 1) * 12,
         UINT64_MAX & ~UINT64_C(0xf),
      };
      for (unsigned i = 0; i < ARRAY_SIZE(bad_ranges); ++i) {
         uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
         const VkDescriptorAddressInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            .address = base_addr + 4,
            .range = bad_ranges[i],
            .format = VK_FORMAT_R32G32B32_SFLOAT,
         };
         hk_texel_buffer_descriptor(&f.dev, &info, false, packed);
         assert(memcmp(packed, expected_null, sizeof(expected_null)) == 0);
      }
   }

   /* 4. Dedicated path must reject huge ranges without overflowing uint64_t
    * DIV_ROUND_UP(elements + offset_el, AGX_TEXTURE_BUFFER_WIDTH) and must not
    * allocate a dedicated heap slot. */
   {
      const uint32_t next_before = f.dev.sampled_images.next_desc;
      const struct {
         VkFormat format;
         uint64_t address;
         uint64_t range;
      } overflow_cases[] = {
         {VK_FORMAT_R8_UINT, extra_addr + 4, UINT64_MAX & ~UINT64_C(0xf)},
         {VK_FORMAT_R8_UINT, extra_addr + 15,
          (uint64_t)AGX_TEXTURE_BUFFER_MAX_SIZE - 14},
         {VK_FORMAT_R32_UINT, extra_addr + 4,
          (uint64_t)AGX_TEXTURE_BUFFER_MAX_SIZE * 4},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(overflow_cases); ++i) {
         uint8_t packed[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE] = {0};
         const VkDescriptorAddressInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            .address = overflow_cases[i].address,
            .range = overflow_cases[i].range,
            .format = overflow_cases[i].format,
         };
         hk_texel_buffer_descriptor(&f.dev, &info, true, packed);
         assert(memcmp(packed, expected_null, sizeof(expected_null)) == 0);
      }
      assert(f.dev.sampled_images.next_desc == next_before);
   }

   fixture_finish(&f);
}

static void
check_sparse_buffers_bounds_and_rwlock(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17S, 64);

   /* Binding-only sparse buffer (no sparse_map): map_count == 0 must let
    * hk_sparse_map_page_at() and hk_sparse_texel_word_at() bypass locking. */
   struct agx_va binding_va = {.addr = 0x200000000ull, .size_B = 0x100000};
   struct hk_buffer binding_buf = {
      .vk.size = 0x100000,
      .vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
      .va = &binding_va,
      .sparse_map = NULL,
   };
   u_rwlock_wrlock(&f.dev.sparse_buffers.lock);
   list_addtail(&binding_buf.sparse_link, &f.dev.sparse_buffers.list);
   f.dev.sparse_buffers.map_bounds_valid = true;
   f.dev.sparse_buffers.map_count = 0;
   f.dev.sparse_buffers.map_min_va = UINT64_MAX;
   f.dev.sparse_buffers.map_max_end = 0;
   f.dev.sparse_buffers.count = 1;
   u_rwlock_wrunlock(&f.dev.sparse_buffers.lock);

   assert(hk_sparse_address_is_sparse(&f.dev, binding_va.addr + 64));
   assert(hk_sparse_map_page_at(&f.dev, binding_va.addr + 64) == 0);
   assert(hk_sparse_texel_word_at(&f.dev, binding_va.addr + 64, 16) == 0);

   /* Residency sparse buffer with a sparse_map: out-of-range addresses stay
    * lock-free; in-range addresses resolve the exact page and texel word. */
   struct agx_va map_va = {.addr = 0x400000000ull, .size_B = 0x4000};
   struct agx_bo map_bo = {.va = &map_va};
   struct agx_va res_va = {.addr = 0x300000000ull, .size_B = 0x200000};
   struct hk_buffer res_buf = {
      .vk.size = 0x200000,
      .vk.create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
      .va = &res_va,
      .sparse_map = &map_bo,
   };
   u_rwlock_wrlock(&f.dev.sparse_buffers.lock);
   list_addtail(&res_buf.sparse_link, &f.dev.sparse_buffers.list);
   f.dev.sparse_buffers.map_min_va = res_va.addr;
   f.dev.sparse_buffers.map_max_end = res_va.addr + res_buf.vk.size;
   f.dev.sparse_buffers.map_count = 1;
   f.dev.sparse_buffers.count = 2;
   u_rwlock_wrunlock(&f.dev.sparse_buffers.lock);

   assert(hk_sparse_map_page_at(&f.dev, res_va.addr - 16) == 0);
   assert(hk_sparse_map_page_at(&f.dev, res_va.addr + res_buf.vk.size) == 0);
   assert(hk_sparse_map_page_at(&f.dev, res_va.addr + 0x1000) ==
          map_va.addr / AIL_PAGESIZE);
   assert(hk_sparse_texel_word_at(&f.dev, res_va.addr - 16, 16) == 0);
   assert(hk_sparse_texel_word_at(&f.dev, res_va.addr + 0x1000, 16) ==
          hk_buffer_sparse_texel_word(&res_buf, 16));

   u_rwlock_wrlock(&f.dev.sparse_buffers.lock);
   list_del(&res_buf.sparse_link);
   list_del(&binding_buf.sparse_link);
   f.dev.sparse_buffers.map_count = 0;
   f.dev.sparse_buffers.count = 0;
   u_rwlock_wrunlock(&f.dev.sparse_buffers.lock);

   fixture_finish(&f);
}

struct dt_mock_state {
   uint32_t next_handle;
   unsigned alloc_calls;
   unsigned fail_on_alloc;
   bool alloc_va;
};

static struct dt_mock_state dt_mock;

static struct agx_bo *
dt_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                 enum agx_bo_flags flags, struct agx_va *va)
{
   (void)va;
   dt_mock.alloc_calls++;
   if (dt_mock.fail_on_alloc && dt_mock.alloc_calls >= dt_mock.fail_on_alloc)
      return NULL;

   const uint32_t handle = ++dt_mock.next_handle;
   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   if (dt_mock.alloc_va) {
      bo->va = agx_va_alloc(dev, size, align > AIL_PAGESIZE ? align : AIL_PAGESIZE,
                            0, 0);
      assert(bo->va != NULL);
   }
   return bo;
}

static void
dt_mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr,
                size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
dt_mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
dt_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
}

static int
dt_mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                   bool *retained)
{
   (void)dev;
   (void)handle;
   (void)dontneed;
   if (retained)
      *retained = true;
   return 0;
}

static int
dt_mock_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                uint32_t count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void
dt_fixture_init(struct test_fixture *f)
{
   fixture_init(f, AGX_CHIP_G17P, 0);
   memset(&dt_mock, 0, sizeof(dt_mock));
   dt_mock.alloc_va = true;

   struct agx_device *d = &f->dev.dev;
   d->fd = -1;
   d->guard_size = AIL_PAGESIZE;
   d->ops.bo_alloc = dt_mock_bo_alloc;
   d->ops.bo_mmap = dt_mock_bo_mmap;
   d->ops.bo_munmap = dt_mock_bo_munmap;
   d->ops.bo_free = dt_mock_bo_free;
   d->ops.bo_madvise = dt_mock_bo_madvise;
   d->ops.bo_bind = dt_mock_bo_bind;

   simple_mtx_init(&d->bo_map_lock, mtx_plain);
   simple_mtx_init(&d->bo_cache.lock, mtx_plain);
   simple_mtx_init(&d->vma_lock, mtx_plain);
   simple_mtx_init(&d->usc_vma_lock, mtx_plain);
   util_sparse_array_init(&d->bo_map, sizeof(struct agx_bo), 64);
   list_inithead(&d->bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(d->bo_cache.buckets); ++i)
      list_inithead(&d->bo_cache.buckets[i]);
   util_vma_heap_init(&d->main_heap, UINT64_C(0x10000000),
                      UINT64_C(0x40000000));

   d->zero_bo = agx_bo_create(d, AIL_PAGESIZE, 0, AGX_BO_SHARED, "zero");
   assert(d->zero_bo != NULL);
   dt_mock.alloc_calls = 0;
}

static void
dt_fixture_finish(struct test_fixture *f)
{
   struct agx_device *d = &f->dev.dev;
   agx_bo_unreference(d, d->zero_bo);
   d->zero_bo = NULL;
   agx_bo_cache_evict_all(d);
   util_vma_heap_finish(&d->main_heap);
   util_sparse_array_finish(&d->bo_map);
   simple_mtx_destroy(&d->usc_vma_lock);
   simple_mtx_destroy(&d->vma_lock);
   simple_mtx_destroy(&d->bo_cache.lock);
   simple_mtx_destroy(&d->bo_map_lock);
   fixture_finish(f);
}

static void
check_desc_table_init_chunk_bounds(void)
{
   struct test_fixture f;
   dt_fixture_init(&f);

   /* Positive control 1: single-chunk table init/add/finish works cleanly. */
   struct hk_descriptor_table single;
   assert(hk_descriptor_table_init(&f.dev, &single, 32, 64, 64) == VK_SUCCESS);
   assert(single.bo != NULL && single.va == NULL && single.alloc == 64);
   assert(single.base_va == single.bo->va->addr);
   uint8_t desc[32];
   memset(desc, 0x5a, sizeof(desc));
   uint32_t idx = UINT32_MAX;
   assert(hk_descriptor_table_add(&f.dev, &single, desc, sizeof(desc), &idx) ==
          VK_SUCCESS);
   assert(idx == 0);
   assert(memcmp(hk_descriptor_table_entry(&single, idx), desc, sizeof(desc)) == 0);
   hk_descriptor_table_finish(&f.dev, &single);

   /* Positive control 2: chunked table grows across chunks cleanly. */
   struct hk_descriptor_table chunked;
   assert(hk_descriptor_table_init(&f.dev, &chunked, 32, 8192, 16384) ==
          VK_SUCCESS);
   assert(chunked.va != NULL && chunked.chunk_count == 1 && chunked.alloc == 8192);
   assert(hk_descriptor_table_add_at(&f.dev, &chunked, desc, sizeof(desc),
                                     8192) == VK_SUCCESS);
   assert(chunked.chunk_count == 2 && chunked.alloc == 16384);
   assert(memcmp(hk_descriptor_table_entry(&chunked, 8192), desc, sizeof(desc)) ==
          0);
   hk_descriptor_table_finish(&f.dev, &chunked);

   /* Negative control: invalid descriptor_size > HK_DESCRIPTOR_TABLE_CHUNK_B,
    * chunk count > HK_DESCRIPTOR_TABLE_MAX_CHUNKS, zero/non-POT/inverted counts
    * must be rejected cleanly instead of dividing to 0 or overflowing chunks[]. */
   struct hk_descriptor_table bad;
   if (hk_descriptor_table_init(&f.dev, &bad, HK_DESCRIPTOR_TABLE_CHUNK_B * 2,
                                1, 2) == VK_SUCCESS) {
      fprintf(stderr, "FAIL: accepted descriptor_size > HK_DESCRIPTOR_TABLE_CHUNK_B\n");
      hk_descriptor_table_finish(&f.dev, &bad);
      exit(1);
   }
   if (hk_descriptor_table_init(&f.dev, &bad, 32, 8192,
                                (HK_DESCRIPTOR_TABLE_CHUNK_B / 32) *
                                   (HK_DESCRIPTOR_TABLE_MAX_CHUNKS * 2)) ==
       VK_SUCCESS) {
      fprintf(stderr, "FAIL: accepted max_alloc exceeding HK_DESCRIPTOR_TABLE_MAX_CHUNKS\n");
      hk_descriptor_table_finish(&f.dev, &bad);
      exit(1);
   }
   assert(hk_descriptor_table_init(&f.dev, &bad, 0, 16, 16) != VK_SUCCESS);
   assert(hk_descriptor_table_init(&f.dev, &bad, 32, 0, 16) != VK_SUCCESS);
   assert(hk_descriptor_table_init(&f.dev, &bad, 32, 3, 16) != VK_SUCCESS);
   assert(hk_descriptor_table_init(&f.dev, &bad, 32, 32, 16) != VK_SUCCESS);

   dt_fixture_finish(&f);
}

static void
check_desc_table_remove_double_free_oob(void)
{
   struct test_fixture f;
   dt_fixture_init(&f);

   struct hk_descriptor_table table;
   assert(hk_descriptor_table_init(&f.dev, &table, 32, 16, 16) == VK_SUCCESS);

   uint8_t d1[32], d2[32], zero[32] = {0};
   memset(d1, 0x11, sizeof(d1));
   memset(d2, 0x22, sizeof(d2));

   /* Positive control: normal add/remove and add_replay/remove_replay reuse. */
   uint32_t a = UINT32_MAX, b = UINT32_MAX;
   assert(hk_descriptor_table_add(&f.dev, &table, d1, sizeof(d1), &a) ==
          VK_SUCCESS);
   assert(hk_descriptor_table_add_replay(&f.dev, &table, d2, sizeof(d2), &b) ==
          VK_SUCCESS);
   assert(a != b);
   hk_descriptor_table_remove(&f.dev, &table, a);
   assert(memcmp(hk_descriptor_table_entry(&table, a), zero, sizeof(zero)) == 0);
   uint32_t a2 = UINT32_MAX;
   assert(hk_descriptor_table_add(&f.dev, &table, d1, sizeof(d1), &a2) ==
          VK_SUCCESS);
   assert(a2 == a);

   /* Negative control A: double remove_replay and cross-list remove must not
    * push duplicate entries or hand out the same slot twice. */
   hk_descriptor_table_remove_replay(&f.dev, &table, b);
   hk_descriptor_table_remove_replay(&f.dev, &table, b);
   hk_descriptor_table_remove(&f.dev, &table, b);
   if (table.replay_free_count != 1 || table.free_count != 0) {
      fprintf(stderr, "FAIL: double remove_replay corrupted free counts "
                      "(replay=%u free=%u)\n",
              table.replay_free_count, table.free_count);
      exit(1);
   }

   uint32_t r1 = UINT32_MAX, r2 = UINT32_MAX;
   assert(hk_descriptor_table_add_replay(&f.dev, &table, d2, sizeof(d2), &r1) ==
          VK_SUCCESS);
   assert(hk_descriptor_table_add_replay(&f.dev, &table, d1, sizeof(d1), &r2) ==
          VK_SUCCESS);
   if (r1 != b || r2 == r1) {
      fprintf(stderr, "FAIL: add_replay handed out duplicate slot r1=%u r2=%u\n",
              r1, r2);
      exit(1);
   }

   /* Negative control B: double remove on normal slot and OOB / unallocated
    * indices must be ignored instead of corrupting free lists or crashing. */
   hk_descriptor_table_remove(&f.dev, &table, a2);
   hk_descriptor_table_remove(&f.dev, &table, a2);
   hk_descriptor_table_remove_replay(&f.dev, &table, a2);
   assert(table.free_count == 1 && table.replay_free_count == 0);

   const uint32_t unalloc = table.next_desc;
   hk_descriptor_table_remove_replay(&f.dev, &table, unalloc);
   hk_descriptor_table_remove(&f.dev, &table, unalloc);
   hk_descriptor_table_remove_replay(&f.dev, &table, table.alloc + 100);
   hk_descriptor_table_remove(&f.dev, &table, table.alloc + 100);
   if (table.free_count != 1 || table.replay_free_count != 0) {
      fprintf(stderr, "FAIL: OOB/unallocated remove modified free lists "
                      "(free=%u replay=%u)\n",
              table.free_count, table.replay_free_count);
      exit(1);
   }

   hk_descriptor_table_finish(&f.dev, &table);
   dt_fixture_finish(&f);
}

static void
check_desc_table_finish_uaf_and_va_null(void)
{
   struct test_fixture f;
   dt_fixture_init(&f);

   /* Negative control A: chunked init fails on chunk 1 after chunk 0 succeeds;
    * init calls finish internally, so table must be fully reset and a second
    * finish must be a safe no-op (no double-free / UAF). */
   struct hk_descriptor_table table;
   dt_mock.alloc_calls = 0;
   dt_mock.fail_on_alloc = 2;
   assert(hk_descriptor_table_init(&f.dev, &table, 32, 16384, 16384) !=
          VK_SUCCESS);
   if (table.va != NULL || table.bo != NULL || table.free_table != NULL ||
       table.replay_free_table != NULL || table.chunk_count != 0 ||
       table.alloc != 0) {
      fprintf(stderr, "FAIL: failed init left dangling pointers in table\n");
      exit(1);
   }
   hk_descriptor_table_finish(&f.dev, &table);

   /* Negative control B: BO with va == NULL in single-chunk init must fail
    * cleanly instead of crashing on new_bo->va->addr. */
   dt_mock.fail_on_alloc = 0;
   dt_mock.alloc_va = false;
   assert(hk_descriptor_table_init(&f.dev, &table, 32, 64, 64) != VK_SUCCESS);
   assert(table.bo == NULL && table.free_table == NULL);

   /* Positive control: once VA allocation succeeds again, init and double
    * finish both work cleanly. */
   agx_bo_cache_evict_all(&f.dev.dev);
   dt_mock.alloc_va = true;
   assert(hk_descriptor_table_init(&f.dev, &table, 32, 64, 64) == VK_SUCCESS);
   hk_descriptor_table_finish(&f.dev, &table);
   assert(table.bo == NULL && table.free_table == NULL && table.alloc == 0);
   hk_descriptor_table_finish(&f.dev, &table);

   dt_fixture_finish(&f);
}

static void
check_desc_table_size_mismatch_and_nulls(void)
{
   struct test_fixture f;
   dt_fixture_init(&f);

   struct hk_descriptor_table table;
   assert(hk_descriptor_table_init(&f.dev, &table, 32, 32, 32) == VK_SUCCESS);

   /* Positive control: valid add / add_at / reserve_range work. */
   uint8_t desc[32];
   memset(desc, 0x33, sizeof(desc));
   uint32_t idx = UINT32_MAX, first = UINT32_MAX;
   assert(hk_descriptor_table_add(&f.dev, &table, desc, sizeof(desc), &idx) ==
          VK_SUCCESS);
   assert(idx == 0);
   assert(hk_descriptor_table_reserve_range(&f.dev, &table, 4, &first) ==
          VK_SUCCESS);
   assert(first == 1 && table.next_desc == 5);

   /* Negative control A: mismatched desc_size must fail before allocating a
    * slot or reading past caller buffer. */
   uint8_t tiny[4] = {1, 2, 3, 4};
   const uint32_t next_before = table.next_desc;
   assert(hk_descriptor_table_add(&f.dev, &table, tiny, sizeof(tiny), &idx) !=
          VK_SUCCESS);
   assert(hk_descriptor_table_add_at(&f.dev, &table, tiny, sizeof(tiny), 8) !=
          VK_SUCCESS);
   assert(hk_descriptor_table_add_replay(&f.dev, &table, tiny, sizeof(tiny),
                                         &idx) != VK_SUCCESS);
   assert(table.next_desc == next_before && table.free_count == 0 &&
          table.replay_free_count == 0);

   /* Negative control B: NULL pointers across API must not crash. */
   assert(hk_descriptor_table_init(NULL, &table, 32, 16, 16) != VK_SUCCESS);
   assert(hk_descriptor_table_init(&f.dev, NULL, 32, 16, 16) != VK_SUCCESS);
   assert(hk_descriptor_table_add(&f.dev, &table, NULL, 32, &idx) != VK_SUCCESS);
   assert(hk_descriptor_table_add(&f.dev, &table, desc, 32, NULL) != VK_SUCCESS);
   assert(hk_descriptor_table_add_at(&f.dev, &table, NULL, 32, 6) != VK_SUCCESS);
   assert(hk_descriptor_table_add_replay(&f.dev, &table, NULL, 32, &idx) !=
          VK_SUCCESS);
   assert(hk_descriptor_table_add_replay(&f.dev, &table, desc, 32, NULL) !=
          VK_SUCCESS);
   assert(hk_descriptor_table_reserve_range(&f.dev, &table, 2, NULL) !=
          VK_SUCCESS);
   hk_descriptor_table_remove(&f.dev, NULL, 0);
   hk_descriptor_table_remove_replay(&f.dev, NULL, 0);
   hk_descriptor_table_finish(&f.dev, NULL);
   hk_descriptor_table_finish(NULL, &table);
   assert(table.next_desc == next_before);

   hk_descriptor_table_finish(&f.dev, &table);
   dt_fixture_finish(&f);
}

static void
check_buffer_view_unsupported_formats(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G17P};

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool agx3 = agx_chip_agx3_path(chip);
      struct test_fixture f;
      fixture_init(&f, chip, agx3 ? 4096 : 0);
      if (agx3)
         assert(hk_texel_windows_init(&f.dev) == VK_SUCCESS);

      const unsigned gen = agx_chip_descriptor_generation(chip);
      struct hk_native_texture_descriptor null_tex;
      struct hk_native_pbe_descriptor null_pbe;
      if (agx3)
         memset(&null_tex, 0, sizeof(null_tex));
      else
         assert(hk_set_null_native_texture(gen, &null_tex));
      assert(hk_set_null_native_pbe(gen, &null_pbe));

      /* Positive controls: valid texel buffer formats advertise expected
       * features, create buffer views, and pack non-null descriptors. */
      const VkFormatFeatureFlags2 r8_feat =
         hk_get_buffer_format_features(&f.pdev, VK_FORMAT_R8_UNORM);
      assert(r8_feat & VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT);
      assert(r8_feat & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT);

      const VkFormatFeatureFlags2 rgb32_feat =
         hk_get_buffer_format_features(&f.pdev, VK_FORMAT_R32G32B32_SFLOAT);
      assert(rgb32_feat & VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT);
      assert(!(rgb32_feat & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT));

      const VkFormatFeatureFlags2 r32u_feat =
         hk_get_buffer_format_features(&f.pdev, VK_FORMAT_R32_UINT);
      assert(r32u_feat & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT);

      struct hk_buffer buf;
      init_buffer(&buf, &f.dev, UINT64_C(0x10010000), 4096);

      VkBufferViewCreateInfo valid_ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&buf),
         .format = VK_FORMAT_R32G32B32A32_SFLOAT,
         .offset = 0,
         .range = 64,
      };
      VkBufferView valid_view = VK_NULL_HANDLE;
      assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &valid_ci, NULL,
                                 &valid_view) == VK_SUCCESS);
      assert(valid_view != VK_NULL_HANDLE);
      hk_DestroyBufferView(hk_device_to_handle(&f.dev), valid_view, NULL);

      /* Negative control A: compressed formats must not advertise texel buffer
       * features. */
      const VkFormat compressed_formats[] = {
         VK_FORMAT_BC1_RGB_UNORM_BLOCK,
         VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
         VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(compressed_formats); ++i) {
         const VkFormatFeatureFlags2 feat =
            hk_get_buffer_format_features(&f.pdev, compressed_formats[i]);
         if (feat & (VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT |
                     VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT)) {
            fprintf(stderr,
                    "FAIL: compressed format %d advertised texel buffer bits 0x%llx\n",
                    (int)compressed_formats[i], (unsigned long long)feat);
            exit(1);
         }
      }

      /* Negative control B: VK_FORMAT_UNDEFINED, non-texturable, depth/stencil,
       * and compressed formats must be rejected by hk_CreateBufferView()
       * instead of dividing by zero (SIGFPE), aborting on depth-stencil
       * assertions (SIGABRT), or silently encoding R8_UNORM. */
      const VkFormat bad_formats[] = {
         VK_FORMAT_UNDEFINED,
         VK_FORMAT_R4G4_UNORM_PACK8,
         VK_FORMAT_R64_UINT,
         VK_FORMAT_D24_UNORM_S8_UINT,
         VK_FORMAT_D32_SFLOAT,
         VK_FORMAT_S8_UINT,
         VK_FORMAT_BC1_RGB_UNORM_BLOCK,
      };
      const uint32_t heap_next_before = f.dev.sampled_images.next_desc;
      for (unsigned i = 0; i < ARRAY_SIZE(bad_formats); ++i) {
         VkBufferViewCreateInfo bad_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = hk_buffer_to_handle(&buf),
            .format = bad_formats[i],
            .offset = 0,
            .range = 64,
         };
         VkBufferView bad_view = (VkBufferView)(uintptr_t)0xdeadbeef;
         VkResult res = hk_CreateBufferView(hk_device_to_handle(&f.dev),
                                            &bad_ci, NULL, &bad_view);
         if (res != VK_ERROR_FORMAT_NOT_SUPPORTED) {
            fprintf(stderr,
                    "FAIL: chip=%d format=%d CreateBufferView returned %d expected FORMAT_NOT_SUPPORTED\n",
                    (int)chip, (int)bad_formats[i], (int)res);
            exit(1);
         }
      }

      /* Negative control C: hk_texel_buffer_descriptor() must emit a null
       * descriptor and must not allocate dedicated heap slots for unsupported
       * formats. */
      const struct hk_storage_image_descriptor_layout layout =
         hk_storage_image_descriptor_layout(gen);
      for (unsigned i = 0; i < ARRAY_SIZE(bad_formats); ++i) {
         uint8_t desc[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
         memset(desc, 0xaa, sizeof(desc));
         VkDescriptorAddressInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
            .address = UINT64_C(0x10010000),
            .range = 64,
            .format = bad_formats[i],
         };
         hk_texel_buffer_descriptor(&f.dev, &info, true, desc);
         if (memcmp(desc + layout.texture, &null_tex,
                    hk_texture_descriptor_size(gen)) != 0 ||
             memcmp(desc + layout.pbe, &null_pbe,
                    hk_pbe_descriptor_size(gen)) != 0) {
            fprintf(stderr,
                    "FAIL: chip=%d format=%d texel_buffer_descriptor packed non-null descriptor\n",
                    (int)chip, (int)bad_formats[i]);
            exit(1);
         }
         if (agx3) {
            uint32_t sampled_idx = 0xdeadbeef;
            memcpy(&sampled_idx, desc + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET,
                   sizeof(sampled_idx));
            if (sampled_idx != 0) {
               fprintf(stderr,
                       "FAIL: chip=%d format=%d allocated heap index %u\n",
                       (int)chip, (int)bad_formats[i], sampled_idx);
               exit(1);
            }
         }
      }
      if (agx3 && f.dev.sampled_images.next_desc != heap_next_before) {
         fprintf(stderr,
                 "FAIL: unsupported texel descriptors leaked heap slots (%u -> %u)\n",
                 heap_next_before, f.dev.sampled_images.next_desc);
         exit(1);
      }

      fixture_finish(&f);
   }
}

static void
check_buffer_view_offset_range_alignment(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G17P};

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool agx3 = agx_chip_agx3_path(chip);
      struct test_fixture f;
      fixture_init(&f, chip, agx3 ? 4096 : 0);

      struct hk_buffer buf;
      init_buffer(&buf, &f.dev, UINT64_C(0x10010000), 256);

      /* Positive controls: exact boundary offset/range/alignment inputs. */
      const struct {
         VkFormat format;
         VkDeviceSize offset;
         VkDeviceSize range;
         uint64_t expected_elements;
      } valid_cases[] = {
         {VK_FORMAT_R32_UINT, 12, 4, 1},
         {VK_FORMAT_R32_UINT, 252, VK_WHOLE_SIZE, 1},
         {VK_FORMAT_R32G32B32_SFLOAT, 4, 12, 1},
         {VK_FORMAT_R8_UNORM, 0, 256, 256},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(valid_cases); ++i) {
         VkBufferViewCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = hk_buffer_to_handle(&buf),
            .format = valid_cases[i].format,
            .offset = valid_cases[i].offset,
            .range = valid_cases[i].range,
         };
         VkBufferView handle = VK_NULL_HANDLE;
         assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL,
                                    &handle) == VK_SUCCESS);
         struct hk_buffer_view *v = hk_buffer_view_from_handle(handle);
         assert(v->vk.elements == valid_cases[i].expected_elements);
         hk_DestroyBufferView(hk_device_to_handle(&f.dev), handle, NULL);
      }

      /* Negative controls: unaligned offset, zero range, out-of-bounds offset
       * or range, and 64-bit offset + range wraparound must fail cleanly
       * instead of aborting or wrapping. */
      const struct {
         VkFormat format;
         VkDeviceSize offset;
         VkDeviceSize range;
      } bad_cases[] = {
         {VK_FORMAT_R32_UINT, 2, 16},
         {VK_FORMAT_R32G32B32_SFLOAT, 2, 12},
         {VK_FORMAT_R32_UINT, 0, 0},
         {VK_FORMAT_R32_UINT, 256, 4},
         {VK_FORMAT_R32_UINT, 260, VK_WHOLE_SIZE},
         {VK_FORMAT_R32_UINT, 128, 256},
         {VK_FORMAT_R32_UINT, UINT64_MAX - 15, 32},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(bad_cases); ++i) {
         VkBufferViewCreateInfo ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .buffer = hk_buffer_to_handle(&buf),
            .format = bad_cases[i].format,
            .offset = bad_cases[i].offset,
            .range = bad_cases[i].range,
         };
         VkBufferView handle = VK_NULL_HANDLE;
         VkResult res = hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci,
                                            NULL, &handle);
         if (res == VK_SUCCESS) {
            fprintf(stderr,
                    "FAIL: chip=%d bad case %u (offset=%llu range=%llu) succeeded\n",
                    (int)chip, i, (unsigned long long)bad_cases[i].offset,
                    (unsigned long long)bad_cases[i].range);
            hk_DestroyBufferView(hk_device_to_handle(&f.dev), handle, NULL);
            exit(1);
         }
      }

      /* Negative control: buffer VA + head_offset_B 64-bit wraparound. */
      struct hk_buffer wrap_buf;
      init_buffer(&wrap_buf, &f.dev, UINT64_MAX - 31, 64);
      VkBufferViewCreateInfo wrap_ci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .buffer = hk_buffer_to_handle(&wrap_buf),
         .format = VK_FORMAT_R32_UINT,
         .offset = 32,
         .range = 16,
      };
      VkBufferView wrap_handle = VK_NULL_HANDLE;
      if (hk_CreateBufferView(hk_device_to_handle(&f.dev), &wrap_ci, NULL,
                              &wrap_handle) == VK_SUCCESS) {
         fprintf(stderr,
                 "FAIL: chip=%d buffer VA + offset wraparound succeeded\n",
                 (int)chip);
         hk_DestroyBufferView(hk_device_to_handle(&f.dev), wrap_handle, NULL);
         exit(1);
      }

      fixture_finish(&f);
   }
}

static void
check_buffer_view_windows_overflow_and_oom(void)
{
   /* Negative control A: main_heap_size near UINT64_MAX overflows DIV_ROUND_UP
    * (wrapping window count to 0) and main_heap_size = 1<<60 truncates 64-bit
    * window counts to uint32_t / overflows w->count. */
   const uint64_t overflow_sizes[] = {
      UINT64_MAX - 1024,
      UINT64_C(1) << 60,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(overflow_sizes); ++i) {
      struct test_fixture f;
      fixture_init(&f, AGX_CHIP_G17P, 4096);
      f.dev.dev.main_heap_size = overflow_sizes[i];
      VkResult res = hk_texel_windows_init(&f.dev);
      if (res == VK_SUCCESS || f.dev.texel_windows != NULL) {
         fprintf(stderr,
                 "FAIL: texel_windows_init accepted overflowing heap_size=0x%llx (res=%d)\n",
                 (unsigned long long)overflow_sizes[i], (int)res);
         exit(1);
      }
      fixture_finish(&f);
   }

   /* Positive control A: zero main_heap_size initializes cleanly (RGB32 still
    * reserves 1 window; non-RGB32 views use dedicated slots). */
   {
      struct test_fixture f;
      fixture_init(&f, AGX_CHIP_G17P, 64);
      f.dev.dev.main_heap_size = 0;
      assert(hk_texel_windows_init(&f.dev) == VK_SUCCESS);
      assert(f.dev.texel_windows != NULL);

      uint8_t desc[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
      memset(desc, 0, sizeof(desc));
      VkDescriptorAddressInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = UINT64_C(0x20000000),
         .range = 64,
         .format = VK_FORMAT_R32_UINT,
      };
      hk_texel_buffer_descriptor(&f.dev, &info, true, desc);
      uint32_t idx = 0;
      memcpy(&idx, desc + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, sizeof(idx));
      assert(idx != 0);

      /* Repeated dedicated lookup reuses the same cached slot. */
      uint8_t desc2[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
      memset(desc2, 0, sizeof(desc2));
      hk_texel_buffer_descriptor(&f.dev, &info, true, desc2);
      uint32_t idx2 = 0;
      memcpy(&idx2, desc2 + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, sizeof(idx2));
      assert(idx2 == idx);

      /* Exhaust remaining heap slots and verify dedicated fallback emits null
       * cleanly without corrupting descriptor state. */
      f.dev.sampled_images.next_desc = f.dev.sampled_images.alloc;
      VkDescriptorAddressInfoEXT oom_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = UINT64_C(0x30000000),
         .range = 64,
         .format = VK_FORMAT_R32_UINT,
      };
      uint8_t oom_desc[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
      memset(oom_desc, 0x55, sizeof(oom_desc));
      hk_texel_buffer_descriptor(&f.dev, &oom_info, true, oom_desc);
      uint32_t oom_idx = 0xdeadbeef;
      memcpy(&oom_idx, oom_desc + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET,
             sizeof(oom_idx));
      assert(oom_idx == 0);

      fixture_finish(&f);
   }
}

static void
check_buffer_view_null_guards(void)
{
   struct test_fixture f;
   fixture_init(&f, AGX_CHIP_G17P, 4096);
   assert(hk_texel_windows_init(&f.dev) == VK_SUCCESS);

   struct hk_buffer buf;
   init_buffer(&buf, &f.dev, UINT64_C(0x10010000), 256);

   VkBufferView view = VK_NULL_HANDLE;
   VkBufferViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = hk_buffer_to_handle(&buf),
      .format = VK_FORMAT_R32_UINT,
      .offset = 0,
      .range = 64,
   };
   VkBufferViewCreateInfo null_buf_ci = ci;
   null_buf_ci.buffer = VK_NULL_HANDLE;

   assert(hk_get_buffer_format_features(NULL, VK_FORMAT_R8_UNORM) == 0);
   assert(hk_CreateBufferView(VK_NULL_HANDLE, &ci, NULL, &view) != VK_SUCCESS);
   assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), NULL, NULL, &view) !=
          VK_SUCCESS);
   assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &null_buf_ci, NULL,
                              &view) != VK_SUCCESS);
   assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL, NULL) !=
          VK_SUCCESS);
   assert(hk_texel_windows_init(NULL) != VK_SUCCESS);
   hk_texel_windows_finish(NULL);
   hk_DestroyBufferView(VK_NULL_HANDLE, VK_NULL_HANDLE, NULL);

   VkDescriptorAddressInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = UINT64_C(0x10010000),
      .range = 64,
      .format = VK_FORMAT_R32_UINT,
   };
   uint8_t desc[AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE];
   hk_texel_buffer_descriptor(NULL, &info, false, desc);
   hk_texel_buffer_descriptor(&f.dev, &info, false, NULL);

   /* Positive control: valid creation still succeeds after NULL rejections. */
   assert(hk_CreateBufferView(hk_device_to_handle(&f.dev), &ci, NULL, &view) ==
          VK_SUCCESS);
   assert(view != VK_NULL_HANDLE);
   hk_DestroyBufferView(hk_device_to_handle(&f.dev), view, NULL);

   fixture_finish(&f);
}

int
main(int argc, char **argv)
{
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-desc-table-init-chunk-bounds")) {
         check_desc_table_init_chunk_bounds();
      } else if (!strcmp(argv[1], "--check-desc-table-remove-double-free-oob")) {
         check_desc_table_remove_double_free_oob();
      } else if (!strcmp(argv[1], "--check-desc-table-finish-uaf-and-va-null")) {
         check_desc_table_finish_uaf_and_va_null();
      } else if (!strcmp(argv[1], "--check-desc-table-size-mismatch-and-nulls")) {
         check_desc_table_size_mismatch_and_nulls();
      } else if (!strcmp(argv[1], "--check-buffer-view-unsupported-formats")) {
         check_buffer_view_unsupported_formats();
      } else if (!strcmp(argv[1], "--check-buffer-view-offset-range-alignment")) {
         check_buffer_view_offset_range_alignment();
      } else if (!strcmp(argv[1], "--check-buffer-view-windows-overflow-and-oom")) {
         check_buffer_view_windows_overflow_and_oom();
      } else if (!strcmp(argv[1], "--check-buffer-view-null-guards")) {
         check_buffer_view_null_guards();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      printf("%s: passed\n", argv[1]);
      return 0;
   }

   check_agx2_chip(AGX_CHIP_G13G);
   check_agx2_chip(AGX_CHIP_G14G);
   check_agx3_g17p_unchanged();
   check_agx3_descriptor_buffer_edge_cases(AGX_CHIP_G17P);
   check_agx3_descriptor_buffer_edge_cases(AGX_CHIP_G17S);
   check_agx3_descriptor_buffer_edge_cases(AGX_CHIP_G18G);
   check_sparse_buffers_bounds_and_rwlock();
   check_desc_table_init_chunk_bounds();
   check_desc_table_remove_double_free_oob();
   check_desc_table_finish_uaf_and_va_null();
   check_desc_table_size_mismatch_and_nulls();
   check_buffer_view_unsupported_formats();
   check_buffer_view_offset_range_alignment();
   check_buffer_view_windows_overflow_and_oom();
   check_buffer_view_null_guards();
   puts("borealis buffer view and descriptor table checks: passed");
   return 0;
}
