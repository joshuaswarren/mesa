/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for Gallium Asahi VBO offset clamping (agx_upload_vbos())
 * and shader disk-cache deserialization validation (agx_disk_cache_retrieve()).
 */
#undef NDEBUG
#include <assert.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "agx_device.h"
#include "agx_disk_cache.h"
#include "agx_public.h"
#include "agx_state.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/disk_cache.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
         return false;                                                         \
      }                                                                        \
   } while (0)

static struct pipe_screen *
create_shim_screen(int *fd_out)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return NULL;

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info = {0}, cache = {0};
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   const driConfigFileParseParams params = {
      .driverName = "asahi",
   };
   driParseConfigFiles(&cache, &info, &params);
   struct pipe_screen_config cfg = {
      .options = &cache,
      .options_info = &info,
   };
   struct pipe_screen *pscreen = agx_screen_create(fd, NULL, &cfg);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
   if (!pscreen) {
      close(fd);
      return NULL;
   }
   *fd_out = fd;
   return pscreen;
}

static void
destroy_cached_shader_test(struct agx_device *dev,
                           struct agx_compiled_shader *so)
{
   if (!so)
      return;
   destroy_cached_shader_test(dev, so->gs_count);
   destroy_cached_shader_test(dev, so->pre_gs);
   destroy_cached_shader_test(dev, so->gs_copy);
   free(so->b.binary);
   free(so->inline_blend_nir);
   agx_bo_unreference(dev, so->agx3_compute_bo);
   agx_bo_unreference(dev, so->bo);
   FREE(so);
}

static bool
test_vbo_offset_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .instance_divisor = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *ve_state = pctx->create_vertex_elements_state(pctx, 1, &ve);
   CHECK(ve_state != NULL);
   pctx->bind_vertex_elements_state(pctx, ve_state);

   struct pipe_resource *vbo =
      pipe_buffer_create(pscreen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT,
                         64);
   CHECK(vbo != NULL);
   struct agx_resource *rsrc = agx_resource(vbo);
   const uint64_t bo_va = agx_map_gpu(rsrc);
   const uint64_t total_B =
      rsrc->layout.size_B - rsrc->layout.level_offsets_B[0];
   CHECK(total_B >= 64);

   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* 1. Positive control: valid offset 0 populates base VA and exact clamp. */
   struct pipe_vertex_buffer vb = {
      .buffer_offset = 0,
      .is_user_buffer = false,
      .buffer.resource = vbo,
   };
   pctx->set_vertex_buffers(pctx, 1, &vb);
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == bo_va);
   CHECK(batch->uniforms.attrib_clamp[0] == (total_B - 16) / 16);

   /* 2. Exact end-of-buffer offset clamps to the zero page. */
   vb.buffer_offset = (unsigned)total_B;
   pctx->set_vertex_buffers(pctx, 1, &vb);
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);

   /* 3. Out-of-bounds offset past buffer end must NOT underflow buf_sizes[] to
    * ~4 GiB and emit an OOB GPU base VA / huge vertex clamp. */
   vb.buffer_offset = (unsigned)total_B + 128;
   pctx->set_vertex_buffers(pctx, 1, &vb);
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);

   /* 4. Remaining size of exactly 4 GiB must clamp to UINT32_MAX rather than
    * truncating to 0 in uint32_t size_B. */
   const uint64_t saved_size_B = rsrc->layout.size_B;
   const size_t saved_bo_size = rsrc->bo->size;
   struct agx_va *const saved_va = rsrc->bo->va;
   struct agx_va big_va = *saved_va;
   const uint64_t big_size_B =
      (UINT64_C(1) << 32) + rsrc->layout.level_offsets_B[0];
   big_va.size_B = big_size_B;
   rsrc->bo->va = &big_va;
   rsrc->bo->size = (size_t)big_size_B;
   rsrc->layout.size_B = big_size_B;
   vb.buffer_offset = 0;
   pctx->set_vertex_buffers(pctx, 1, &vb);
   agx_upload_vbos(batch);
   rsrc->layout.size_B = saved_size_B;
   rsrc->bo->size = saved_bo_size;
   rsrc->bo->va = saved_va;
   CHECK(batch->uniforms.attrib_base[0] == bo_va);
   CHECK(batch->uniforms.attrib_clamp[0] == (UINT32_MAX - 16u) / 16u);

   pctx->set_vertex_buffers(pctx, 0, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve_state);
   pipe_resource_reference(&vbo, NULL);
   pctx->destroy(pctx);
   return true;
}

/* Single-slot in-memory backing store for disk_cache callbacks. */
static struct {
   bool valid;
   cache_key key;
   uint8_t *data;
   size_t size;
} mem_cache;

static void
mem_cache_put(const void *key, signed long keySize, const void *value,
              signed long valueSize)
{
   assert(keySize == CACHE_KEY_SIZE);
   free(mem_cache.data);
   mem_cache.data = malloc((size_t)valueSize);
   assert(mem_cache.data != NULL);
   memcpy(mem_cache.key, key, CACHE_KEY_SIZE);
   memcpy(mem_cache.data, value, (size_t)valueSize);
   mem_cache.size = (size_t)valueSize;
   mem_cache.valid = true;
}

static signed long
mem_cache_get(const void *key, signed long keySize, void *value,
              signed long valueSize)
{
   if (!mem_cache.valid || keySize != CACHE_KEY_SIZE ||
       memcmp(mem_cache.key, key, CACHE_KEY_SIZE) != 0)
      return 0;
   if (valueSize < (signed long)mem_cache.size)
      return 0;
   memcpy(value, mem_cache.data, mem_cache.size);
   return (signed long)mem_cache.size;
}

static void
mem_cache_clear(void)
{
   free(mem_cache.data);
   mem_cache.data = NULL;
   mem_cache.size = 0;
   mem_cache.valid = false;
}

static bool
test_disk_cache_validation(struct pipe_screen *pscreen, const char *submode)
{
   struct agx_screen *screen = agx_screen(pscreen);
   struct disk_cache *orig_cache = screen->disk_cache;
   struct disk_cache *cache = disk_cache_create("asahi-test", "0", 0);
   CHECK(cache != NULL);
   disk_cache_set_callbacks(cache, mem_cache_put, mem_cache_get);
   screen->disk_cache = cache;

   struct agx_uncompiled_shader so = {
      .type = MESA_SHADER_COMPUTE,
   };
   memset(so.nir_blake3, 0x5a, sizeof(so.nir_blake3));
   union asahi_shader_key key = {0};

   uint8_t code[16];
   for (unsigned i = 0; i < sizeof(code); ++i)
      code[i] = (uint8_t)(0xc0 + i);

   struct agx_compiled_shader orig = {
      .stage = MESA_SHADER_COMPUTE,
      .so = &so,
      .g17p_texture_resources = true,
      .g17p_storage_write = true,
      .push_range_count = 2,
   };
   orig.b.info.binary_size = sizeof(code);
   orig.b.binary = code;
   orig.push[0] = (struct agx_push_range){
      .uniform = 0,
      .table = AGX_SYSVAL_TABLE_ROOT,
      .offset = 0,
      .length = 4,
   };
   orig.push[1] = (struct agx_push_range){
      .uniform = 4,
      .table = AGX_SYSVAL_TABLE_ROOT,
      .offset = 8,
      .length = 2,
   };

   /* 1. Positive control: valid round-trip preserves shader state. */
   mem_cache_clear();
   agx_disk_cache_store(cache, &so, &key, &orig);
   disk_cache_wait_for_idle(cache);
   CHECK(mem_cache.valid);
   cache_key captured_key;
   memcpy(captured_key, mem_cache.key, CACHE_KEY_SIZE);

   struct agx_compiled_shader *hit = agx_disk_cache_retrieve(screen, &so, &key);
   CHECK(hit != NULL);
   CHECK(hit->stage == MESA_SHADER_COMPUTE);
   CHECK(hit->so == &so);
   CHECK(hit->b.info.binary_size == sizeof(code));
   CHECK(hit->push_range_count == 2);
   CHECK(hit->push[1].offset == 8 && hit->push[1].length == 2);
   CHECK(hit->g17p_texture_resources);
   if (!submode || strcmp(submode, "cache-storage-flag") == 0)
      CHECK(hit->g17p_storage_write);
   destroy_cached_shader_test(&screen->dev, hit);

   /* Extract the raw uncompressed serialized bytes via disk_cache_get(). */
   size_t raw_size = 0;
   uint8_t *raw = disk_cache_get(cache, captured_key, &raw_size);
   CHECK(raw != NULL && raw_size > 64);

   /* 2. Truncated blob must be rejected with NULL instead of returning a
    * half-initialized shader. */
   if (!submode || strcmp(submode, "cache-trunc") == 0) {
      disk_cache_put(cache, captured_key, raw, raw_size / 2, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      CHECK(bad == NULL);
   }

   /* 3. Inflated binary_size exceeding remaining blob bytes must be rejected
    * with NULL instead of allocating/uploading uninitialized memory. */
   if (!submode || strcmp(submode, "cache-binary-oob") == 0) {
      uint8_t *corrupt = malloc(raw_size);
      CHECK(corrupt != NULL);
      memcpy(corrupt, raw, raw_size);
      /* Layout: stage (1B), has_so (1B), b.info (struct agx_shader_info). */
      struct agx_shader_info info;
      memcpy(&info, corrupt + 2, sizeof(info));
      CHECK(info.binary_size == sizeof(code));
      info.binary_size = 0x100000;
      memcpy(corrupt + 2, &info, sizeof(info));

      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      free(corrupt);
      CHECK(bad == NULL);
   }

   /* 4. Out-of-bounds push_range_count (> AGX_MAX_PUSH_RANGES) must be
    * rejected with NULL instead of overflowing binary->push[]. */
   if (!submode || strcmp(submode, "cache-push-overflow") == 0) {
      /* Locate push_range_count right before the two serialized push entries
       * and the trailing uint32_t inline_blend_nir_size (0). */
      const size_t push_tail =
         2 * sizeof(struct agx_push_range) + sizeof(uint32_t);
      CHECK(raw_size > push_tail + sizeof(uint32_t));
      const size_t prc_off = raw_size - push_tail - sizeof(uint32_t);
      uint32_t stored_prc = 0;
      memcpy(&stored_prc, raw + prc_off, sizeof(stored_prc));
      CHECK(stored_prc == 2);

      const uint32_t bad_prc = AGX_MAX_PUSH_RANGES + 4;
      const size_t big_size =
         prc_off + sizeof(uint32_t) + bad_prc * sizeof(struct agx_push_range) +
         sizeof(uint32_t);
      uint8_t *corrupt = calloc(1, big_size);
      CHECK(corrupt != NULL);
      memcpy(corrupt, raw, prc_off);
      memcpy(corrupt + prc_off, &bad_prc, sizeof(bad_prc));

      disk_cache_put(cache, captured_key, corrupt, big_size, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      free(corrupt);
      CHECK(bad == NULL);
   }

   /* 5. Geometry shader with truncated pre_gs sub-shader must fail cleanly
    * with NULL instead of returning a corrupt shader or dereferencing NULL. */
   if (!submode || strcmp(submode, "cache-gs-trunc") == 0) {
      struct agx_uncompiled_shader gs_so = {
         .type = MESA_SHADER_GEOMETRY,
      };
      memset(gs_so.nir_blake3, 0x7c, sizeof(gs_so.nir_blake3));
      struct agx_compiled_shader pre_gs = {
         .stage = MESA_SHADER_COMPUTE,
         .so = NULL,
      };
      pre_gs.b.info.binary_size = sizeof(code);
      pre_gs.b.binary = code;

      struct agx_compiled_shader gs_orig = {
         .stage = MESA_SHADER_GEOMETRY,
         .so = &gs_so,
         .pre_gs = &pre_gs,
      };
      gs_orig.b.info.binary_size = sizeof(code);
      gs_orig.b.binary = code;

      mem_cache_clear();
      agx_disk_cache_store(cache, &gs_so, &key, &gs_orig);
      disk_cache_wait_for_idle(cache);
      CHECK(mem_cache.valid);
      cache_key gs_key;
      memcpy(gs_key, mem_cache.key, CACHE_KEY_SIZE);

      size_t gs_raw_size = 0;
      uint8_t *gs_raw = disk_cache_get(cache, gs_key, &gs_raw_size);
      CHECK(gs_raw != NULL && gs_raw_size > raw_size);

      /* Truncate right inside pre_gs. */
      disk_cache_put(cache, gs_key, gs_raw, raw_size + 4, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &gs_so, &key);
      free(gs_raw);
      CHECK(bad == NULL);
   }

   /* 6. Storing a geometry shader with NULL pre_gs must not crash. */
   if (!submode || strcmp(submode, "cache-store-null-pre-gs") == 0) {
      struct agx_uncompiled_shader gs_so = {
         .type = MESA_SHADER_GEOMETRY,
      };
      memset(gs_so.nir_blake3, 0x31, sizeof(gs_so.nir_blake3));
      struct agx_compiled_shader gs_bad = {
         .stage = MESA_SHADER_GEOMETRY,
         .so = &gs_so,
         .pre_gs = NULL,
      };
      gs_bad.b.info.binary_size = sizeof(code);
      gs_bad.b.binary = code;

      mem_cache_clear();
      agx_disk_cache_store(cache, &gs_so, &key, &gs_bad);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
   }

   /* 7. Storing a shader whose binary pointer is NULL despite non-zero
    * binary_size must fail cleanly instead of memcpy(dst, NULL, size). */
   if (!submode || strcmp(submode, "cache-store-null-binary") == 0) {
      struct agx_compiled_shader bad = orig;
      bad.b.binary = NULL;

      mem_cache_clear();
      agx_disk_cache_store(cache, &so, &key, &bad);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
   }

   /* 8. Storing a shader with non-zero inline_blend_nir_size and NULL
    * inline_blend_nir must fail cleanly instead of crashing. */
   if (!submode || strcmp(submode, "cache-store-null-inline-nir") == 0) {
      struct agx_compiled_shader bad = orig;
      bad.inline_blend_nir_size = 16;
      bad.inline_blend_nir = NULL;

      mem_cache_clear();
      agx_disk_cache_store(cache, &so, &key, &bad);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
   }

   /* 9. Storing a failed shader (or failed GS sub-shader) must not poison the
    * persistent disk cache (since `failed` is not serialized). */
   if (!submode || strcmp(submode, "cache-store-failed") == 0) {
      struct agx_compiled_shader bad = orig;
      bad.failed = true;

      mem_cache_clear();
      agx_disk_cache_store(cache, &so, &key, &bad);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *hit_failed =
         agx_disk_cache_retrieve(screen, &so, &key);
      if (hit_failed)
         destroy_cached_shader_test(&screen->dev, hit_failed);
      CHECK(!mem_cache.valid && hit_failed == NULL);
   }

   /* 10. NULL arguments to store/retrieve must be rejected cleanly. */
   if (!submode || strcmp(submode, "cache-store-null-args") == 0) {
      mem_cache_clear();
      agx_disk_cache_store(cache, NULL, &key, &orig);
      agx_disk_cache_store(cache, &so, NULL, &orig);
      agx_disk_cache_store(cache, &so, &key, NULL);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
      CHECK(agx_disk_cache_retrieve(NULL, &so, &key) == NULL);
      CHECK(agx_disk_cache_retrieve(screen, NULL, &key) == NULL);
      CHECK(agx_disk_cache_retrieve(screen, &so, NULL) == NULL);
   }

   /* 11. Corrupted stage byte (>= MESA_SHADER_STAGES or mismatched root stage)
    * must be rejected before AGX_SYSVAL_STAGE(binary->stage) indexes OOB. */
   if (!submode || strcmp(submode, "cache-bad-stage") == 0) {
      uint8_t *corrupt = malloc(raw_size);
      CHECK(corrupt != NULL);
      memcpy(corrupt, raw, raw_size);
      corrupt[0] = 0xff;
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);

      corrupt[0] = MESA_SHADER_VERTEX;
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      bad = agx_disk_cache_retrieve(screen, &so, &key);
      free(corrupt);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);

      /* Signed negative MESA_SHADER_NONE (-1) must be rejected on both
       * store (root and GS sub-shader) and retrieve. */
      struct agx_uncompiled_shader neg_so = so;
      neg_so.type = MESA_SHADER_NONE;
      struct agx_compiled_shader neg_bin = orig;
      neg_bin.stage = MESA_SHADER_NONE;
      mem_cache_clear();
      agx_disk_cache_store(cache, &neg_so, &key, &neg_bin);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
      CHECK(agx_disk_cache_retrieve(screen, &neg_so, &key) == NULL);

      struct agx_uncompiled_shader gs_neg_so = so;
      gs_neg_so.type = MESA_SHADER_GEOMETRY;
      struct agx_compiled_shader gs_neg_pre = orig;
      gs_neg_pre.stage = MESA_SHADER_NONE;
      struct agx_compiled_shader gs_neg_bin = orig;
      gs_neg_bin.stage = MESA_SHADER_GEOMETRY;
      gs_neg_bin.pre_gs = &gs_neg_pre;
      mem_cache_clear();
      agx_disk_cache_store(cache, &gs_neg_so, &key, &gs_neg_bin);
      disk_cache_wait_for_idle(cache);
      CHECK(!mem_cache.valid);
   }

   /* 12. Corrupted push range (OOB table or offset+length past table size)
    * must be rejected on retrieve instead of crashing later in uniform upload. */
   if (!submode || strcmp(submode, "cache-bad-push-range") == 0) {
      const size_t push_tail =
         2 * sizeof(struct agx_push_range) + sizeof(uint32_t);
      const size_t push_off = raw_size - push_tail;
      uint8_t *corrupt = malloc(raw_size);
      CHECK(corrupt != NULL);

      /* Case A: table >= AGX_NUM_SYSVAL_TABLES */
      memcpy(corrupt, raw, raw_size);
      struct agx_push_range bad_pr = orig.push[0];
      bad_pr.table = AGX_NUM_SYSVAL_TABLES + 7;
      memcpy(corrupt + push_off, &bad_pr, sizeof(bad_pr));
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);

      /* Case B: ROOT push range extending past sizeof(struct agx_draw_uniforms) */
      memcpy(corrupt, raw, raw_size);
      bad_pr = orig.push[0];
      bad_pr.table = AGX_SYSVAL_TABLE_ROOT;
      bad_pr.offset = (uint16_t)sizeof(struct agx_draw_uniforms);
      bad_pr.length = 8;
      memcpy(corrupt + push_off, &bad_pr, sizeof(bad_pr));
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      bad = agx_disk_cache_retrieve(screen, &so, &key);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);

      /* Case C: push->uniform + push->length exceeding 512-half uniform file */
      memcpy(corrupt, raw, raw_size);
      bad_pr = orig.push[0];
      bad_pr.uniform = AGX_MAX_PUSH_RANGES - 12;
      bad_pr.length = 20;
      memcpy(corrupt + push_off, &bad_pr, sizeof(bad_pr));
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      bad = agx_disk_cache_retrieve(screen, &so, &key);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);

      /* Case D: push->uniform == AGX_MAX_PUSH_RANGES (512) */
      memcpy(corrupt, raw, raw_size);
      bad_pr = orig.push[0];
      bad_pr.uniform = AGX_MAX_PUSH_RANGES;
      bad_pr.length = 2;
      memcpy(corrupt + push_off, &bad_pr, sizeof(bad_pr));
      disk_cache_put(cache, captured_key, corrupt, raw_size, NULL);
      disk_cache_wait_for_idle(cache);
      bad = agx_disk_cache_retrieve(screen, &so, &key);
      free(corrupt);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);
   }

   /* 13. Trailing unexpected bytes after root shader must be rejected. */
   if (!submode || strcmp(submode, "cache-trailing-garbage") == 0) {
      uint8_t *corrupt = malloc(raw_size + 8);
      CHECK(corrupt != NULL);
      memcpy(corrupt, raw, raw_size);
      memset(corrupt + raw_size, 0xaa, 8);
      disk_cache_put(cache, captured_key, corrupt, raw_size + 8, NULL);
      disk_cache_wait_for_idle(cache);
      struct agx_compiled_shader *bad =
         agx_disk_cache_retrieve(screen, &so, &key);
      free(corrupt);
      if (bad)
         destroy_cached_shader_test(&screen->dev, bad);
      CHECK(bad == NULL);
   }

   free(raw);
   mem_cache_clear();
   screen->disk_cache = orig_cache;
   disk_cache_destroy(cache);
   return true;
}

static bool
test_uniform_null_args(struct pipe_screen *pscreen)
{
   /* Public entry points must tolerate NULL batch without dereferencing. */
   agx_upload_vbos(NULL);
   agx_upload_uniforms(NULL, NULL);
   agx_set_sampler_uniforms(NULL, MESA_SHADER_FRAGMENT);
   agx_set_cbuf_uniforms(NULL, MESA_SHADER_FRAGMENT);
   agx_set_ssbo_uniforms(NULL, MESA_SHADER_FRAGMENT);

   /* agx_upload_vbos() with no bound vertex elements state (ctx->attributes ==
    * NULL) must zero previously uploaded slots rather than crashing. */
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   batch->uniforms.attrib_base[0] = 0xdeadbeefULL;
   batch->uniforms.attrib_clamp[0] = 123u;
   batch->uploaded_attribs = 1;
   ctx->attributes = NULL;
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == 0);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);
   CHECK(batch->uploaded_attribs == 0);

   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_stage_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* Signed mesa_shader_stage (MESA_SHADER_NONE = -1) and out-of-range stage
    * indices must be rejected without out-of-bounds indexing into ctx->stage[]
    * or batch->stage_uniforms[]. */
   const mesa_shader_stage bad_stages[] = {
      MESA_SHADER_NONE,
      (mesa_shader_stage)-0x100000,
      MESA_SHADER_STAGES,
      (mesa_shader_stage)0x100000,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_stages); ++i) {
      agx_set_sampler_uniforms(batch, bad_stages[i]);
      agx_set_cbuf_uniforms(batch, bad_stages[i]);
      agx_set_ssbo_uniforms(batch, bad_stages[i]);
   }

   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_cbuf_unbind_and_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   struct pipe_resource *ubo =
      pipe_buffer_create(pscreen, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT,
                         64);
   CHECK(ubo != NULL);
   struct agx_resource *rsrc = agx_resource(ubo);
   const uint64_t bo_va = agx_map_gpu(rsrc);
   const uint64_t total_B =
      rsrc->layout.size_B - rsrc->layout.level_offsets_B[0];
   CHECK(total_B >= 64);

   /* 1. Bind UBO slot 1 and upload uniforms. */
   struct pipe_constant_buffer cb = {
      .buffer = ubo,
      .buffer_offset = 0,
      .buffer_size = 64,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 1, &cb);
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] == bo_va);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[1] == 64);

   /* 2. Unbinding slot 1 in the same batch must clear its stale VA and size to
    * the zero sink / 0 rather than leaving the old BO pointer live. */
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 1, NULL);
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[1] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] != bo_va);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] ==
         batch->zero_sink);

   /* 2b. OpenGL st_bind_ubos() unbinds a UBO by passing a non-NULL empty
    * pipe_constant_buffer (buffer == NULL, user_buffer == NULL), leaving the
    * cb_mask bit set. That path must also land on batch->zero_sink (never GPU
    * VA 0x0) without marking the batch pool failed. */
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 1, &cb);
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] == bo_va);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[1] == 64);

   struct pipe_constant_buffer empty_cb = {0};
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 1, &empty_cb);
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(!batch->pool.failed);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[1] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] != 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[1] ==
         batch->zero_sink);

   /* 3. An out-of-range offset/size in st->cb[] must clamp to the resource
    * bounds (or zero sink when past the end). */
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 2, &cb);
   ctx->stage[MESA_SHADER_FRAGMENT].cb[2].buffer_offset = (unsigned)total_B + 32;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[2].buffer_size = 64;
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[2] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[2] ==
         batch->zero_sink);

   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 2, NULL);
   pipe_resource_reference(&ubo, NULL);
   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_ssbo_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   struct pipe_resource *buf =
      pipe_buffer_create(pscreen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                         64);
   CHECK(buf != NULL);
   struct agx_resource *rsrc = agx_resource(buf);
   const uint64_t bo_va = agx_map_gpu(rsrc);
   const uint64_t total_B =
      rsrc->layout.size_B - rsrc->layout.level_offsets_B[0];
   CHECK(total_B >= 64);

   /* 1. Positive control: valid SSBO range. */
   struct pipe_shader_buffer sb = {
      .buffer = buf,
      .buffer_offset = 16,
      .buffer_size = 32,
   };
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0);
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] == bo_va + 16);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 32);

   /* 2. Out-of-bounds offset past end of resource must redirect to zero sink
    * with size 0 rather than emitting an OOB GPU pointer. */
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_offset =
      (unsigned)total_B + 64;
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_size = 32;
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] ==
         batch->zero_sink);

   /* 3. Partially overlapping range must clamp ssbo_size to remaining bytes. */
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_offset =
      (unsigned)total_B - 16;
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_size = 128;
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] ==
         bo_va + (total_B - 16));
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 16);

   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pipe_resource_reference(&buf, NULL);
   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_vbo_user_and_index_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .instance_divisor = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *ve_state = pctx->create_vertex_elements_state(pctx, 1, &ve);
   CHECK(ve_state != NULL);
   pctx->bind_vertex_elements_state(pctx, ve_state);

   /* 1. A user-buffer flag set in ctx->vertex_buffers[] must NOT abort or
    * dereference vb.buffer.user as a struct agx_resource*. */
   static const uint32_t dummy_user[4] = {1, 2, 3, 4};
   ctx->vb_mask = BITFIELD_BIT(0);
   ctx->vertex_buffers[0] = (struct pipe_vertex_buffer){
      .is_user_buffer = true,
      .buffer_offset = 0,
      .buffer.user = dummy_user,
   };
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);
   ctx->vb_mask = 0;
   memset(&ctx->vertex_buffers[0], 0, sizeof(ctx->vertex_buffers[0]));

   /* 2. Out-of-range attribs->buffers[0] >= PIPE_MAX_ATTRIBS must NOT read
    * past stack buffers[]/buf_sizes[] arrays. */
   struct agx_vertex_elements *attribs = ctx->attributes;
   const unsigned saved_buf = attribs->buffers[0];
   attribs->buffers[0] = PIPE_MAX_ATTRIBS + 8;
   agx_upload_vbos(batch);
   attribs->buffers[0] = saved_buf;
   CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);

   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve_state);
   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_root_size_and_dirty(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pscreen);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   struct agx_compiled_shader vs = {0};
   struct agx_compiled_shader fs = {0};
   ctx->fs = &fs;
   ctx->gs = NULL;
   ctx->in_tess = false;
   ctx->linked.fs = NULL;

   /* 1. Oversized root_uniforms_upload_size (> sizeof(struct agx_draw_uniforms)
    * and != UINT16_MAX) must clamp to sizeof(batch->uniforms) rather than
    * overflowing batch->vs_root or reading past batch->uniforms. */
   vs.root_uniforms_upload_size =
      (uint16_t)(sizeof(struct agx_draw_uniforms) + 256u);
   fs.root_uniforms_upload_size = 16u;
   const uint32_t saved_draws = batch->draws;
   const bool saved_vs_root_valid = batch->vs_root_valid;
   batch->vs_root_valid = false;
   agx_upload_uniforms(batch, &vs);
   /* If memcpy(&batch->vs_root, ..., root_size) overflowed, neighboring fields
    * in batch (including vs_root_valid or pool state) would be corrupted. */
   CHECK(batch->draws == saved_draws);
   CHECK(batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT] != 0);
   (void)saved_vs_root_valid;

   /* 2. Out-of-bounds ROOT push range in hw_vs must NOT trigger assert() or
    * OOB memcmp in agx_upload_uniforms(). */
   vs.root_uniforms_upload_size = 64u;
   vs.push_range_count = 1;
   vs.push[0] = (struct agx_push_range){
      .table = AGX_SYSVAL_TABLE_ROOT,
      .offset = (uint16_t)sizeof(struct agx_draw_uniforms),
      .length = 4,
      .uniform = 0,
   };
   batch->draws = 1;
   batch->vs_root_valid = true;
   ctx->dirty = AGX_DIRTY_VS;
   agx_upload_uniforms(batch, &vs);
   ctx->dirty = 0;
   agx_upload_uniforms(batch, &vs);
   if (agx_chip_native_agx3(dev->chip))
      CHECK((ctx->dirty & AGX_DIRTY_VS) != 0);

   ctx->fs = NULL;
   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_root_dynamic_dirty(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pscreen);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* On native AGX3, when hw_vs reads the root table dynamically
    * (root_uniforms_upload_size == UINT16_MAX) with no ROOT push ranges, a root
    * upload while !(ctx->dirty & AGX_DIRTY_VS) must still flag AGX_DIRTY_VS so
    * the hardware VS sees the new root pointer / uniforms. */
   if (agx_chip_native_agx3(dev->chip)) {
      struct agx_compiled_shader vs = {0};
      struct agx_compiled_shader fs = {0};
      ctx->fs = &fs;
      ctx->gs = NULL;
      ctx->in_tess = false;
      ctx->linked.fs = NULL;
      vs.root_uniforms_upload_size = UINT16_MAX;
      vs.push_range_count = 0;
      batch->vs_root_valid = true;
      ctx->dirty = 0;
      ctx->sample_mask ^= 0x5u;
      agx_upload_uniforms(batch, &vs);
      CHECK((ctx->dirty & AGX_DIRTY_VS) != 0);
      ctx->fs = NULL;
   }

   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_sampler_null(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* valid_samplers bit with NULL samplers[s] must NOT SIGSEGV. */
   struct agx_stage *st = &ctx->stage[MESA_SHADER_FRAGMENT];
   st->valid_samplers = BITFIELD_BIT(0);
   st->samplers[0] = NULL;
   agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
   st->valid_samplers = 0;

   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_sampler_heap_full(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pscreen);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* On AGX2 (global sampler heap), a full sampler_heap must mark
    * batch->pool.failed rather than aborting in agx_sampler_heap_add(). */
   if (!agx_chip_agx3_path(dev->chip)) {
      struct agx_stage *st = &ctx->stage[MESA_SHADER_FRAGMENT];
      struct pipe_sampler_state sstate = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      };
      void *so = pctx->create_sampler_state(pctx, &sstate);
      CHECK(so != NULL);
      struct agx_uncompiled_shader fake_shader = {
         .uses_bindless_samplers = true,
      };
      st->shader = &fake_shader;
      st->samplers[0] = so;
      st->valid_samplers = BITFIELD_BIT(0);
      agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(batch->sampler_heap.bo != NULL);
      batch->sampler_heap.count = AGX_SAMPLER_HEAP_SIZE;
      batch->pool.failed = false;

      agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(batch->pool.failed);

      batch->sampler_heap.count = 1;
      batch->pool.failed = false;
      st->valid_samplers = 0;
      st->samplers[0] = NULL;
      st->shader = NULL;
      pctx->delete_sampler_state(pctx, so);
   }

   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_va_null_and_bounds(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   struct pipe_resource *buf =
      pipe_buffer_create(pscreen,
                         PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_SHADER_BUFFER |
                            PIPE_BIND_VERTEX_BUFFER,
                         PIPE_USAGE_DEFAULT, 64);
   CHECK(buf != NULL);
   struct agx_resource *rsrc = agx_resource(buf);
   CHECK(rsrc->bo != NULL && rsrc->bo->va != NULL);
   struct agx_va *const orig_va = rsrc->bo->va;
   const uint64_t orig_layout_size = rsrc->layout.size_B;
   CHECK(orig_layout_size >= 64);

   struct pipe_constant_buffer cb = {
      .buffer = buf,
      .buffer_offset = 0,
      .buffer_size = 64,
   };
   struct pipe_shader_buffer sb = {
      .buffer = buf,
      .buffer_offset = 0,
      .buffer_size = 64,
   };
   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .instance_divisor = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *ve_state = pctx->create_vertex_elements_state(pctx, 1, &ve);
   CHECK(ve_state != NULL);
   pctx->bind_vertex_elements_state(pctx, ve_state);

   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0);
   ctx->vb_mask = BITFIELD_BIT(0);
   ctx->vertex_buffers[0] = (struct pipe_vertex_buffer){
      .is_user_buffer = false,
      .buffer_offset = 0,
      .buffer.resource = buf,
   };

   /* 1. NULL bo->va must NOT SIGSEGV in UBO, SSBO, or VBO uniform setup; all
    * three paths must fall back cleanly to zero-sink / zero-page. */
   rsrc->bo->va = NULL;
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[0] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[0] ==
         batch->zero_sink);
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] ==
         batch->zero_sink);
   agx_upload_vbos(batch);
   CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
   CHECK(batch->uniforms.attrib_clamp[0] == 0);

   /* 2. Zero VA and >= 48-bit VA must fail closed to zero-sink / zero-page. */
   struct agx_va fake_va = *orig_va;
   const uint64_t bad_addrs[] = {0, UINT64_C(1) << 48, UINT64_MAX - 63};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_addrs); ++i) {
      fake_va.addr = bad_addrs[i];
      fake_va.size_B = 256;
      rsrc->bo->va = &fake_va;

      agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[0] == 0);
      CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[0] ==
            batch->zero_sink);

      agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
      CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 0);
      CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] ==
            batch->zero_sink);

      agx_upload_vbos(batch);
      CHECK(batch->uniforms.attrib_base[0] == AGX_ZERO_PAGE_ADDRESS);
      CHECK(batch->uniforms.attrib_clamp[0] == 0);
   }

   /* 3. VA span straddling the 48-bit ceiling must clamp to remaining bytes
    * below (1ULL << 48) and redirect offsets at/past that ceiling to sink. */
   fake_va.addr = (UINT64_C(1) << 48) - 32;
   fake_va.size_B = 256;
   rsrc->bo->va = &fake_va;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_offset = 0;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_size = 64;
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[0] ==
         fake_va.addr + rsrc->layout.level_offsets_B[0]);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[0] == 32);

   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_offset = 32;
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_size = 32;
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 0);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_base[0] ==
         batch->zero_sink);

   /* 4. layout.size_B > bo->va->size_B must clamp to bo->va->size_B so shaders
    * never read/write past the mapped GPU VA span. */
   fake_va.addr = orig_va->addr;
   fake_va.size_B = rsrc->layout.level_offsets_B[0] + 32;
   rsrc->bo->va = &fake_va;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_offset = 0;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_size = 64;
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[0] == 32);

   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_offset = 0;
   ctx->stage[MESA_SHADER_COMPUTE].ssbo[0].buffer_size = 64;
   agx_set_ssbo_uniforms(batch, MESA_SHADER_COMPUTE);
   CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].ssbo_size[0] == 32);

   /* 5. Positive control: exact max 48-bit boundary (va + 64 == 1ULL << 48)
    * binds the full in-bounds subrange cleanly. */
   fake_va.addr = (UINT64_C(1) << 48) - (rsrc->layout.level_offsets_B[0] + 64);
   fake_va.size_B = rsrc->layout.level_offsets_B[0] + 64;
   rsrc->bo->va = &fake_va;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_offset = 16;
   ctx->stage[MESA_SHADER_FRAGMENT].cb[0].buffer_size = 48;
   agx_set_cbuf_uniforms(batch, MESA_SHADER_FRAGMENT);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_base[0] ==
         fake_va.addr + rsrc->layout.level_offsets_B[0] + 16);
   CHECK(batch->stage_uniforms[MESA_SHADER_FRAGMENT].ubo_size[0] == 48);

   rsrc->bo->va = orig_va;
   ctx->vb_mask = 0;
   memset(&ctx->vertex_buffers[0], 0, sizeof(ctx->vertex_buffers[0]));
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vertex_elements_state(pctx, ve_state);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, NULL);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
   pipe_resource_reference(&buf, NULL);
   pctx->destroy(pctx);
   return true;
}

static bool
test_uniform_sampler_border_and_screen(struct pipe_screen *pscreen)
{
   struct pipe_context *pctx = pscreen->context_create(pscreen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pscreen);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch != NULL);

   /* 1. NULL ctx->base.screen must NOT SIGSEGV in agx_upload_uniforms() or
    * agx_set_sampler_uniforms(). Heap-allocate agx_context/agx_batch since
    * struct agx_context embeds 128 batch slots (~5.8+ MB). */
   struct agx_context *null_screen_ctx = calloc(1, sizeof(*null_screen_ctx));
   struct agx_batch *null_screen_batch = calloc(1, sizeof(*null_screen_batch));
   CHECK(null_screen_ctx != NULL && null_screen_batch != NULL);
   null_screen_batch->ctx = null_screen_ctx;
   agx_upload_uniforms(null_screen_batch, NULL);
   agx_set_sampler_uniforms(null_screen_batch, MESA_SHADER_FRAGMENT);
   free(null_screen_batch);
   free(null_screen_ctx);

   /* 2. On AGX3 custom-border paths, unbinding or replacing a sampler must
    * reset custom_border_compare_func[s] to 0 instead of leaking stale state. */
   if (agx_chip_agx3_path(dev->chip)) {
      struct agx_stage *st = &ctx->stage[MESA_SHADER_FRAGMENT];
      struct agx_stage_uniforms *unif =
         &batch->stage_uniforms[MESA_SHADER_FRAGMENT];
      unif->custom_border_compare_func[0] = 0xdeadbeefu;
      st->valid_samplers = 0;
      agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(unif->custom_border_compare_func[0] == 0);
   }

   /* 3. Out-of-range border_color_format (>= PIPE_FORMAT_COUNT) on a custom
    * border sampler must NOT SIGSEGV in util_format_description(), and
    * compare_func must be bounded to PIPE_FUNC_NEVER..PIPE_FUNC_ALWAYS. */
   if (agx_shadow_gather_custom_border(dev->chip)) {
      struct agx_stage *st = &ctx->stage[MESA_SHADER_FRAGMENT];
      struct agx_stage_uniforms *unif =
         &batch->stage_uniforms[MESA_SHADER_FRAGMENT];
      struct pipe_sampler_state sstate = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .compare_mode = PIPE_TEX_COMPARE_R_TO_TEXTURE,
         .compare_func = PIPE_FUNC_LESS,
         .border_color_format = PIPE_FORMAT_Z16_UNORM,
         .border_color.f = {0.25f, 0.5f, 0.75f, 1.0f},
      };
      struct agx_sampler_state *so = pctx->create_sampler_state(pctx, &sstate);
      CHECK(so != NULL);
      so->uses_custom_border = true;
      st->samplers[0] = so;
      st->valid_samplers = BITFIELD_BIT(0);

      /* Positive control: valid fixed-point depth border sets clamp bit. */
      agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(unif->custom_border_compare_func[0] ==
            (PIPE_FUNC_LESS | AGX_BORDER_COMPARE_CLAMP_REF));

      /* Negative control: OOB border_color_format enum with PIPE_FUNC_ALWAYS (0x7u). */
      so->base.border_color_format = (enum pipe_format)(PIPE_FORMAT_COUNT + 64);
      so->base.compare_func = PIPE_FUNC_ALWAYS;
      agx_set_sampler_uniforms(batch, MESA_SHADER_FRAGMENT);
      CHECK(unif->custom_border_compare_func[0] == PIPE_FUNC_ALWAYS);

      st->valid_samplers = 0;
      st->samplers[0] = NULL;
      pctx->delete_sampler_state(pctx, so);
   }

   pctx->destroy(pctx);
   return true;
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : NULL;
   int fd = -1;
   struct pipe_screen *pscreen = create_shim_screen(&fd);
   if (!pscreen) {
      fprintf(stderr, "Failed to create asahi shim screen\n");
      return 1;
   }

   bool ok = true;
   if (!mode || strcmp(mode, "vbo") == 0)
      ok &= test_vbo_offset_bounds(pscreen);
   if (!mode || strncmp(mode, "cache", 5) == 0)
      ok &= test_disk_cache_validation(
         pscreen, (mode && strcmp(mode, "cache") != 0) ? mode : NULL);
   if (!mode || strcmp(mode, "unif-null-args") == 0)
      ok &= test_uniform_null_args(pscreen);
   if (!mode || strcmp(mode, "unif-stage-bounds") == 0)
      ok &= test_uniform_stage_bounds(pscreen);
   if (!mode || strcmp(mode, "unif-cbuf-unbind") == 0)
      ok &= test_uniform_cbuf_unbind_and_bounds(pscreen);
   if (!mode || strcmp(mode, "unif-ssbo-bounds") == 0)
      ok &= test_uniform_ssbo_bounds(pscreen);
   if (!mode || strcmp(mode, "unif-vbo-bounds") == 0)
      ok &= test_uniform_vbo_user_and_index_bounds(pscreen);
   if (!mode || strcmp(mode, "unif-root-size") == 0)
      ok &= test_uniform_root_size_and_dirty(pscreen);
   if (!mode || strcmp(mode, "unif-root-dirty") == 0)
      ok &= test_uniform_root_dynamic_dirty(pscreen);
   if (!mode || strcmp(mode, "unif-sampler-null") == 0)
      ok &= test_uniform_sampler_null(pscreen);
   if (!mode || strcmp(mode, "unif-sampler-heap-full") == 0)
      ok &= test_uniform_sampler_heap_full(pscreen);
   if (!mode || strcmp(mode, "unif-va-bounds") == 0)
      ok &= test_uniform_va_null_and_bounds(pscreen);
   if (!mode || strcmp(mode, "unif-sampler-border") == 0)
      ok &= test_uniform_sampler_border_and_screen(pscreen);

   pscreen->destroy(pscreen);
   close(fd);
   if (!ok)
      return 1;

   printf("PASS: Gallium Asahi VBO, uniform upload, and disk-cache validation\n");
   return 0;
}
