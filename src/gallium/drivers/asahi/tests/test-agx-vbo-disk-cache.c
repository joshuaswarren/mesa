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
   rsrc->layout.size_B =
      (UINT64_C(1) << 32) + rsrc->layout.level_offsets_B[0];
   vb.buffer_offset = 0;
   pctx->set_vertex_buffers(pctx, 1, &vb);
   agx_upload_vbos(batch);
   rsrc->layout.size_B = saved_size_B;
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

   pscreen->destroy(pscreen);
   close(fd);
   if (!ok)
      return 1;

   printf("PASS: Gallium Asahi VBO bounds and disk-cache validation\n");
   return 0;
}
