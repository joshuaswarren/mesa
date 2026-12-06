/*
 * Copyright 2023 Rose Hudson
 * Copyright 2022 Amazon.com, Inc. or its affiliates.
 * Copyright 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdio.h>

#include "asahi/compiler/agx_debug.h"
#include "compiler/shader_enums.h"
#include "util/blob.h"
#include "util/build_id.h"
#include "util/disk_cache.h"
#include "util/mesa-blake3.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_disk_cache.h"
#include "agx_state.h"

/* Flags that are allowed and do not disable the disk cache */
#define ALLOWED_FLAGS (AGX_DBG_NO16)

/**
 * Compute a disk cache key for the given uncompiled shader and shader key.
 */
static void
agx_disk_cache_compute_key(struct disk_cache *cache,
                           const struct agx_uncompiled_shader *uncompiled,
                           const union asahi_shader_key *shader_key,
                           cache_key cache_key)
{
   uint8_t data[sizeof(uncompiled->nir_blake3) + sizeof(*shader_key)];
   int hash_size = sizeof(uncompiled->nir_blake3);
   int key_size;
   if (uncompiled->type == MESA_SHADER_VERTEX ||
       uncompiled->type == MESA_SHADER_TESS_EVAL)
      key_size = sizeof(shader_key->vs);
   else if (uncompiled->type == MESA_SHADER_FRAGMENT)
      key_size = sizeof(shader_key->fs);
   else if (uncompiled->type == MESA_SHADER_COMPUTE)
      key_size = sizeof(shader_key->cs);
   else if (uncompiled->type == MESA_SHADER_GEOMETRY)
      key_size = sizeof(shader_key->gs);
   else
      key_size = 0;

   memcpy(data, uncompiled->nir_blake3, hash_size);

   if (key_size)
      memcpy(data + hash_size, shader_key, key_size);

   disk_cache_compute_key(cache, data, hash_size + key_size, cache_key);
}

static size_t
sysval_table_size(uint8_t table)
{
   switch (table) {
   case AGX_SYSVAL_TABLE_ROOT:
      return sizeof(struct agx_draw_uniforms);
   case AGX_SYSVAL_TABLE_PARAMS:
      return 2 * sizeof(uint32_t);
   case AGX_SYSVAL_TABLE_GRID:
      return 3 * sizeof(uint32_t);
   case AGX_SYSVAL_TABLE_VS:
   case AGX_SYSVAL_TABLE_TCS:
   case AGX_SYSVAL_TABLE_TES:
   case AGX_SYSVAL_TABLE_GS:
   case AGX_SYSVAL_TABLE_FS:
   case AGX_SYSVAL_TABLE_CS:
      return sizeof(struct agx_stage_uniforms);
   default:
      return 0;
   }
}

static bool
push_ranges_valid(const struct agx_compiled_shader *binary)
{
   if (binary->push_range_count > ARRAY_SIZE(binary->push))
      return false;

   for (unsigned i = 0; i < binary->push_range_count; ++i) {
      const struct agx_push_range *push = &binary->push[i];
      const size_t table_size = sysval_table_size(push->table);
      if (!table_size || push->length == 0 || push->length > 64 ||
          (push->offset & 1u))
         return false;
      if ((size_t)push->offset + (size_t)push->length * 2 > table_size)
         return false;
      if ((uint32_t)push->uniform + (uint32_t)push->length >
          AGX_MAX_PUSH_RANGES)
         return false;
   }

   return true;
}

static bool
shader_info_valid(const struct agx_compiled_shader *binary)
{
   if (binary->b.info.agx3_uniform_dma_count > AGX3_UNIFORM_DMA_MAX_SPANS)
      return false;

   if (binary->stage == MESA_SHADER_FRAGMENT &&
       binary->b.info.varyings.fs.nr_bindings >
          ARRAY_SIZE(binary->b.info.varyings.fs.bindings))
      return false;

   return true;
}

static bool
can_serialize_shader(const struct agx_compiled_shader *binary, bool is_root_gs)
{
   if (!binary || binary->failed ||
       (unsigned)binary->stage >= MESA_SHADER_STAGES)
      return false;

   if (!shader_info_valid(binary))
      return false;

   if (binary->b.info.binary_size && !binary->b.binary)
      return false;

   if (!push_ranges_valid(binary))
      return false;

   if (binary->inline_blend_nir_size && !binary->inline_blend_nir)
      return false;

   if (is_root_gs) {
      if (!binary->pre_gs || !can_serialize_shader(binary->pre_gs, false))
         return false;
      if (binary->gs_copy && !can_serialize_shader(binary->gs_copy, false))
         return false;
      if (binary->gs_count && !can_serialize_shader(binary->gs_count, false))
         return false;
   }

   return true;
}

static void
write_shader(struct blob *blob, const struct agx_compiled_shader *binary,
             bool is_root_gs)
{
   /* Geometry variants contain a pre-GS compute helper with no API shader
    * owner. Preserve each component's identity instead of inheriting the
    * parent geometry stage and its resource bindings on a cache hit. */
   blob_write_uint8(blob, binary->stage);
   blob_write_uint8(blob, binary->so != NULL);
   blob_write_bytes(blob, &binary->b.info, sizeof(binary->b.info));

   if (binary->b.info.binary_size) {
      blob_write_bytes(blob, binary->b.binary, binary->b.info.binary_size);
   }

   blob_write_bytes(blob, &binary->uvs, sizeof(binary->uvs));
   blob_write_bytes(blob, &binary->attrib_components_read,
                    sizeof(binary->attrib_components_read));
   blob_write_bytes(blob, &binary->epilog_key, sizeof(binary->epilog_key));
   blob_write_uint8(blob, binary->g17p_texture_resources);
   blob_write_uint8(blob, binary->g17p_storage_write);
   blob_write_uint8(blob, binary->g17p_custom_border_emulation);
   blob_write_uint8(blob, binary->g17g_samples_unrolled);
   blob_write_uint32(blob, binary->push_range_count);
   blob_write_bytes(blob, binary->push,
                    sizeof(binary->push[0]) * binary->push_range_count);

   /* A fragment main kept for inline blending (agx_keep_inline_blend_nir())
    * blends inline from the cache as well. */
   blob_write_uint32(blob, binary->inline_blend_nir_size);
   if (binary->inline_blend_nir_size) {
      blob_write_bytes(blob, binary->inline_blend_nir,
                       binary->inline_blend_nir_size);
      blob_write_bytes(blob, &binary->inline_blend_key,
                       sizeof(binary->inline_blend_key));
   }

   if (is_root_gs) {
      blob_write_bytes(blob, &binary->gs, sizeof(binary->gs));
      write_shader(blob, binary->pre_gs, false);

      blob_write_uint8(blob, binary->gs_copy != NULL);
      if (binary->gs_copy)
         write_shader(blob, binary->gs_copy, false);

      blob_write_uint8(blob, binary->gs_count != NULL);
      if (binary->gs_count)
         write_shader(blob, binary->gs_count, false);
   }
}

static void
destroy_cached_shader(struct agx_device *dev, struct agx_compiled_shader *so)
{
   if (!so)
      return;

   destroy_cached_shader(dev, so->gs_count);
   destroy_cached_shader(dev, so->pre_gs);
   destroy_cached_shader(dev, so->gs_copy);

   free(so->b.binary);
   free(so->inline_blend_nir);
   agx_bo_unreference(dev, so->agx3_compute_bo);
   agx_bo_unreference(dev, so->bo);
   FREE(so);
}

static struct agx_compiled_shader *
read_shader(struct agx_screen *screen, struct blob_reader *blob,
            const struct agx_uncompiled_shader *uncompiled, bool is_root)
{
   struct agx_compiled_shader *binary = CALLOC_STRUCT(agx_compiled_shader);
   if (!binary)
      return NULL;

   binary->stage = blob_read_uint8(blob);
   const uint8_t has_so = blob_read_uint8(blob);
   if (blob->overrun || (unsigned)binary->stage >= MESA_SHADER_STAGES ||
       has_so > 1)
      goto fail;
   if (is_root && binary->stage != uncompiled->type)
      goto fail;
   binary->so = has_so ? uncompiled : NULL;

   blob_copy_bytes(blob, &binary->b.info, sizeof(binary->b.info));
   if (blob->overrun || !shader_info_valid(binary))
      goto fail;

   size_t size = binary->b.info.binary_size;
   if (size > (size_t)(blob->end - blob->current))
      goto fail;

   /* Graphics mains are fast-linked from their CPU copy, and G17P's native
    * compute Ioto program is built from the shader bytes at dispatch time.
    * Every variant keeps the copy while its upload may still be retried. */
   const bool keep_binary = uncompiled->type == MESA_SHADER_VERTEX ||
                            uncompiled->type == MESA_SHADER_TESS_EVAL ||
                            uncompiled->type == MESA_SHADER_FRAGMENT ||
                            agx_chip_native_or_m5(screen->dev.chip);

   if (size) {
      binary->b.binary = malloc(size);
      if (!binary->b.binary)
         goto fail;
      blob_copy_bytes(blob, binary->b.binary, size);
      if (blob->overrun)
         goto fail;
   }

   blob_copy_bytes(blob, &binary->uvs, sizeof(binary->uvs));
   blob_copy_bytes(blob, &binary->attrib_components_read,
                   sizeof(binary->attrib_components_read));
   blob_copy_bytes(blob, &binary->epilog_key, sizeof(binary->epilog_key));
   binary->g17p_texture_resources = blob_read_uint8(blob);
   binary->g17p_storage_write = blob_read_uint8(blob);
   binary->g17p_custom_border_emulation = blob_read_uint8(blob);
   binary->g17g_samples_unrolled = blob_read_uint8(blob);
   binary->push_range_count = blob_read_uint32(blob);
   if (blob->overrun || binary->push_range_count > ARRAY_SIZE(binary->push))
      goto fail;

   blob_copy_bytes(blob, binary->push,
                   sizeof(binary->push[0]) * binary->push_range_count);
   if (blob->overrun || !push_ranges_valid(binary))
      goto fail;
   agx_compute_shader_upload_sizes(binary);

   const uint32_t inline_blend_nir_size = blob_read_uint32(blob);
   if (blob->overrun)
      goto fail;
   if (inline_blend_nir_size) {
      if (inline_blend_nir_size > (size_t)(blob->end - blob->current))
         goto fail;
      const void *nir = blob_read_bytes(blob, inline_blend_nir_size);
      blob_copy_bytes(blob, &binary->inline_blend_key,
                      sizeof(binary->inline_blend_key));
      if (blob->overrun || !nir)
         goto fail;
      /* The key is written without its only pointer, which Gallium never
       * sets; never trust one read back either. */
      binary->inline_blend_key.g17p_rodata_hint = NULL;
      binary->inline_blend_nir = malloc(inline_blend_nir_size);
      if (!binary->inline_blend_nir)
         goto fail;
      memcpy(binary->inline_blend_nir, nir, inline_blend_nir_size);
      binary->inline_blend_nir_size = inline_blend_nir_size;
   }

   if (is_root && uncompiled->type == MESA_SHADER_GEOMETRY) {
      blob_copy_bytes(blob, &binary->gs, sizeof(binary->gs));
      if (blob->overrun)
         goto fail;
      binary->pre_gs = read_shader(screen, blob, uncompiled, false);
      if (!binary->pre_gs)
         goto fail;

      const uint8_t has_gs_copy = blob_read_uint8(blob);
      if (blob->overrun || has_gs_copy > 1)
         goto fail;
      if (has_gs_copy) {
         binary->gs_copy = read_shader(screen, blob, uncompiled, false);
         if (!binary->gs_copy)
            goto fail;
      }

      const uint8_t has_gs_count = blob_read_uint8(blob);
      if (blob->overrun || has_gs_count > 1)
         goto fail;
      if (has_gs_count) {
         binary->gs_count = read_shader(screen, blob, uncompiled, false);
         if (!binary->gs_count)
            goto fail;
      }

      /* As agx_compile_variant(): the variant is only as usable as its parts */
      binary->failed |= binary->pre_gs->failed ||
                        (binary->gs_copy && binary->gs_copy->failed) ||
                        (binary->gs_count && binary->gs_count->failed);
   }

   if (is_root && blob->current != blob->end)
      goto fail;

   binary->upload_failed =
      size && !agx_upload_compiled_shader(&screen->dev, binary);
   if (size && !binary->upload_failed && !keep_binary) {
      free(binary->b.binary);
      binary->b.binary = NULL;
   }

   return binary;

fail:
   destroy_cached_shader(&screen->dev, binary);
   return NULL;
}

/**
 * Store the given compiled shader in the disk cache.
 *
 * This should only be called on newly compiled shaders.  No checking is
 * done to prevent repeated stores of the same shader.
 */
void
agx_disk_cache_store(struct disk_cache *cache,
                     const struct agx_uncompiled_shader *uncompiled,
                     const union asahi_shader_key *key,
                     const struct agx_compiled_shader *binary)
{
#ifdef ENABLE_SHADER_CACHE
   if (!cache || !uncompiled || !key || !binary ||
       (unsigned)uncompiled->type >= MESA_SHADER_STAGES)
      return;

   const bool is_root_gs = uncompiled->type == MESA_SHADER_GEOMETRY;
   if (binary->stage != uncompiled->type ||
       !can_serialize_shader(binary, is_root_gs))
      return;

   cache_key cache_key;
   agx_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   struct blob blob;
   blob_init(&blob);

   write_shader(&blob, binary, is_root_gs);

   if (!blob.out_of_memory)
      disk_cache_put(cache, cache_key, blob.data, blob.size, NULL);
   blob_finish(&blob);
#endif
}

/**
 * Search for a compiled shader in the disk cache.
 */
struct agx_compiled_shader *
agx_disk_cache_retrieve(struct agx_screen *screen,
                        const struct agx_uncompiled_shader *uncompiled,
                        const union asahi_shader_key *key)
{
#ifdef ENABLE_SHADER_CACHE
   if (!screen || !uncompiled || !key ||
       (unsigned)uncompiled->type >= MESA_SHADER_STAGES)
      return NULL;

   struct disk_cache *cache = screen->disk_cache;
   if (!cache)
      return NULL;

   cache_key cache_key;
   agx_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   size_t size;
   void *buffer = disk_cache_get(cache, cache_key, &size);
   if (!buffer)
      return NULL;

   struct blob_reader blob;
   blob_reader_init(&blob, buffer, size);

   struct agx_compiled_shader *binary =
      read_shader(screen, &blob, uncompiled, true);

   free(buffer);
   return binary;
#else
   return NULL;
#endif
}

/**
 * Initialise the on-disk shader cache.
 */
void
agx_disk_cache_init(struct agx_screen *screen)
{
#ifdef ENABLE_SHADER_CACHE
   if (!screen)
      return;

   /* G18G keeps j873's persistent cache off: its compiler A/B gate
    * (agx_get_fs_structure_flags()) selects code paths that must never share
    * persistent shader entries. */
   if (agx_get_compiler_debug() || (screen->dev.debug & ~ALLOWED_FLAGS) ||
       screen->dev.chip == AGX_CHIP_G18G)
      return;

   const char *renderer = screen->pscreen.get_name(&screen->pscreen);

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(agx_disk_cache_init);
   if (!note || build_id_length(note) != BUILD_ID_EXPECTED_HASH_LENGTH)
      return;

   const uint8_t *id_sha1 = build_id_data(note);
   if (!id_sha1)
      return;

   /* The cache identity is the build plus the kernel's feature bits, as for
    * Borealis's pipelineCacheUUID: a shader compiled under one kernel's
    * features (G15 compute preambles need
    * DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH) is never served on a kernel
    * without them, e.g. after booting back to an older kernel.
    */
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, id_sha1, build_id_length(note));
   const uint64_t features = screen->dev.params.features;
   _mesa_blake3_update(&ctx, &features, sizeof(features));
   blake3_hash id;
   _mesa_blake3_final(&ctx, id);

   char timestamp[BLAKE3_HEX_LEN];
   _mesa_blake3_format(timestamp, id);

   uint64_t driver_flags = screen->dev.debug;
   screen->disk_cache = disk_cache_create(renderer, timestamp, driver_flags);
#endif
}
