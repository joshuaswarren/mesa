/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify hk_m5_rt_init() error propagation and cleanup: when rayTracingPipeline
 * is enabled on M5, intersector setup failures must return
 * VK_ERROR_OUT_OF_DEVICE_MEMORY rather than silently falling back with
 * rt->enabled == false.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx_bo.h"
#include "compiler/glsl_types.h"
#include "drm-uapi/asahi_drm.h"
#include "util/u_math.h"

#include "hk_device.h"
#include "hk_m5_rt.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #cond);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo {
   struct agx_bo bo;
   struct agx_va va;
   void *data;
   bool live;
};

static struct fake_bo fake_bos[16];
static unsigned fake_bo_calls;
static unsigned fake_bo_live;
static unsigned fail_alloc_at;
static unsigned fail_map_at;
static unsigned fail_va_at;
static unsigned high_va_at;
static uint64_t high_va_addr;
static unsigned zero_va_at;
static unsigned short_va_at;
static unsigned misalign_va_at;
static bool fail_compile;

enum fake_compile_mode {
   FAKE_COMPILE_REAL = 0,
   FAKE_COMPILE_FAIL,
   FAKE_COMPILE_WRAP_MAIN_OFFSET,
   FAKE_COMPILE_NULL_BINARY,
   FAKE_COMPILE_SYNTH_SIZE,
};
static enum fake_compile_mode compile_mode;
static uint32_t synth_main_size;
static uint16_t synth_nr_gprs = 4;

struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, size_t size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
bool __real_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);
bool __wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);

static void
reset_fakes(unsigned alloc_fail, unsigned map_fail, bool compile_fail)
{
   CHECK(fake_bo_live == 0);
   memset(fake_bos, 0, sizeof(fake_bos));
   fake_bo_calls = 0;
   fail_alloc_at = alloc_fail;
   fail_map_at = map_fail;
   fail_va_at = 0;
   high_va_at = 0;
   high_va_addr = (UINT64_C(1) << 48) - 32u;
   zero_va_at = 0;
   short_va_at = 0;
   misalign_va_at = 0;
   fail_compile = compile_fail;
   compile_mode = compile_fail ? FAKE_COMPILE_FAIL : FAKE_COMPILE_REAL;
   synth_main_size = 0;
   synth_nr_gprs = 4;
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, size_t size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   const unsigned call = ++fake_bo_calls;
   if (fail_alloc_at && call == fail_alloc_at)
      return NULL;

   CHECK(call <= ARRAY_SIZE(fake_bos));
   struct fake_bo *slot = &fake_bos[call - 1];
   memset(slot, 0, sizeof(*slot));

   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   uint64_t addr = (uint64_t)call * 0x1000000u;
   if (high_va_at && call == high_va_at)
      addr = high_va_addr;
   else if (zero_va_at && call == zero_va_at)
      addr = 0;
   else if (misalign_va_at && call == misalign_va_at)
      addr += 32u;
   slot->va.addr = addr;
   slot->va.size_B =
      (short_va_at && call == short_va_at) ? (alloc_size - 64u) : alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = (fail_va_at && call == fail_va_at) ? NULL : &slot->va;
   slot->bo.size = alloc_size;
   slot->bo.flags = flags | AGX_BO_HOST_PTR;
   if (!fail_map_at || call != fail_map_at) {
      slot->data = calloc(1, alloc_size);
      CHECK(slot->data != NULL);
      slot->bo._map = slot->data;
   }
   slot->live = true;
   fake_bo_live++;
   return &slot->bo;
}

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   if (!bo)
      return;

   for (unsigned i = 0; i < ARRAY_SIZE(fake_bos); ++i) {
      if (&fake_bos[i].bo == bo) {
         CHECK(fake_bos[i].live);
         free(fake_bos[i].data);
         fake_bos[i].data = NULL;
         fake_bos[i].live = false;
         fake_bo_live--;
         return;
      }
   }
   CHECK(!"unexpected agx_bo_unreference");
}

bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   if (fail_compile || compile_mode == FAKE_COMPILE_FAIL)
      return false;
   if (compile_mode == FAKE_COMPILE_WRAP_MAIN_OFFSET) {
      memset(out, 0, sizeof(*out));
      out->binary = calloc(1, 64);
      CHECK(out->binary != NULL);
      out->info.binary_size = 64;
      out->info.main_offset = 0xfffffff0u;
      out->info.main_size = 32;
      out->info.nr_gprs = 4;
      return true;
   }
   if (compile_mode == FAKE_COMPILE_NULL_BINARY) {
      memset(out, 0, sizeof(*out));
      out->binary = NULL;
      out->info.binary_size = 64;
      out->info.main_offset = 0;
      out->info.main_size = 64;
      out->info.nr_gprs = 4;
      return true;
   }
   if (compile_mode == FAKE_COMPILE_SYNTH_SIZE) {
      memset(out, 0, sizeof(*out));
      out->binary = calloc(1, synth_main_size);
      CHECK(out->binary != NULL);
      memset(out->binary, 0x5a, synth_main_size);
      out->info.binary_size = synth_main_size;
      out->info.main_offset = 0;
      out->info.main_size = synth_main_size;
      out->info.nr_gprs = synth_nr_gprs;
      out->info.agx3_staging_known = true;
      return true;
   }
   return __real_agx_compile_shader_nir(nir, key, out);
}

static void
init_m5_dev(struct hk_device *dev, bool compute_resources, bool rt_pipeline)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.num_clusters_total = 1;
   dev->dev.params.num_dies = 1;
   if (compute_resources)
      dev->dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_RESOURCES;
   dev->vk.enabled_features.rayTracingPipeline = rt_pipeline;
}

static void
check_m5_rt_upload_overflow(void)
{
   struct hk_device dev;
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, true, true);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(dev.m5_rt.enabled);

   uint8_t *code_map = agx_bo_map(dev.m5_rt.code);
   CHECK(code_map != NULL);
   uint8_t saved_head[64];
   memcpy(saved_head, code_map, sizeof(saved_head));

   /* 1. main_offset + main_size 32-bit wraparound must be rejected cleanly
    * without reading past part.binary. */
   nir_shader *nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   struct hk_m5_rt_program out = {.va = 0xdeadbeefULL, .size = 0x1234u};
   const uint32_t saved_used = dev.m5_rt.code_used;
   compile_mode = FAKE_COMPILE_WRAP_MAIN_OFFSET;
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == saved_used);
   CHECK(out.va == 0xdeadbeefULL && out.size == 0x1234u);
   ralloc_free(nop_nir);

   /* 2. Non-zero main_size with NULL part.binary must be rejected cleanly. */
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   compile_mode = FAKE_COMPILE_NULL_BINARY;
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == saved_used);
   CHECK(out.va == 0xdeadbeefULL && out.size == 0x1234u);
   ralloc_free(nop_nir);

   /* 3. code_used near UINT32_MAX must NOT wrap ALIGN_POT() to 0 and overwrite
    * existing intersection code at offset 0. */
   dev.m5_rt.code_used = UINT32_MAX - 16u;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   compile_mode = FAKE_COMPILE_SYNTH_SIZE;
   synth_main_size = 64;
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == UINT32_MAX - 16u);
   CHECK(memcmp(code_map, saved_head, sizeof(saved_head)) == 0);
   ralloc_free(nop_nir);

   /* 4. at + size 32-bit wraparound must NOT pass <= HK_M5_RT_CODE_B. */
   dev.m5_rt.code_used = 0xffffffc0u;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   compile_mode = FAKE_COMPILE_SYNTH_SIZE;
   synth_main_size = 0x80u;
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == 0xffffffc0u);
   ralloc_free(nop_nir);

   /* 5. hk_m5_rt_upload_entry() must reject wrapping/OOB code_used and never
    * overwrite offset 0. Compile a real nop body first so entry generation
    * succeeds on the valid path below. */
   dev.m5_rt.code_used = saved_used;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   compile_mode = FAKE_COMPILE_REAL;
   struct hk_m5_rt_program valid_body = {0};
   CHECK(hk_m5_rt_upload_program(&dev, nop_nir, &valid_body));
   ralloc_free(nop_nir);
   const uint32_t after_real_used = dev.m5_rt.code_used;
   memcpy(saved_head, code_map, sizeof(saved_head));

   dev.m5_rt.code_used = UINT32_MAX - 16u;
   CHECK(hk_m5_rt_upload_entry(&dev, &valid_body) == 0);
   CHECK(dev.m5_rt.code_used == UINT32_MAX - 16u);
   CHECK(memcmp(code_map, saved_head, sizeof(saved_head)) == 0);

   dev.m5_rt.code_used = HK_M5_RT_CODE_B;
   CHECK(hk_m5_rt_upload_entry(&dev, &valid_body) == 0);
   CHECK(dev.m5_rt.code_used == HK_M5_RT_CODE_B);

   /* 6. Positive boundary controls: exact fit at end of HK_M5_RT_CODE_B
    * succeeds; 1 byte tighter fails cleanly without moving code_used. */
   dev.m5_rt.code_used = HK_M5_RT_CODE_B - 64u;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   compile_mode = FAKE_COMPILE_SYNTH_SIZE;
   synth_main_size = 64;
   CHECK(hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == HK_M5_RT_CODE_B);
   CHECK(out.va == dev.m5_rt.code->va->addr + HK_M5_RT_CODE_B - 64u);
   CHECK(out.size == 64);
   ralloc_free(nop_nir);

   /* One more byte past the exact fit must be rejected. */
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   synth_main_size = 64;
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == HK_M5_RT_CODE_B);
   ralloc_free(nop_nir);

   /* 7. nr_gprs pre-narrowing / range checks: 0 and 257 must fail cleanly
    * without moving code_used; 256 must succeed without uint8_t truncation. */
   dev.m5_rt.code_used = after_real_used;
   compile_mode = FAKE_COMPILE_SYNTH_SIZE;
   synth_main_size = 64;

   synth_nr_gprs = 0;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == after_real_used);
   ralloc_free(nop_nir);

   synth_nr_gprs = 257;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   CHECK(!hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(dev.m5_rt.code_used == after_real_used);
   ralloc_free(nop_nir);

   synth_nr_gprs = 256;
   nop_nir = hk_m5_rt_build_nop_program(&dev.m5_rt);
   CHECK(nop_nir != NULL);
   CHECK(hk_m5_rt_upload_program(&dev, nop_nir, &out));
   CHECK(out.nr_gprs == 256);
   CHECK(hk_m5_rt_upload_entry(&dev, &out) != 0);
   ralloc_free(nop_nir);

   /* hk_m5_rt_upload_entry() rejects 0 VA, 48-bit VA span overflow, and
    * out-of-range nr_gprs. */
   struct hk_m5_rt_program bad_body = valid_body;
   bad_body.va = 0;
   CHECK(hk_m5_rt_upload_entry(&dev, &bad_body) == 0);
   bad_body = valid_body;
   bad_body.va = (UINT64_C(1) << 48) - 16u;
   bad_body.size = 64;
   CHECK(hk_m5_rt_upload_entry(&dev, &bad_body) == 0);
   bad_body = valid_body;
   bad_body.nr_gprs = 0;
   CHECK(hk_m5_rt_upload_entry(&dev, &bad_body) == 0);
   bad_body.nr_gprs = 257;
   CHECK(hk_m5_rt_upload_entry(&dev, &bad_body) == 0);

   /* Valid entry upload at exact remaining room. */
   dev.m5_rt.code_used = after_real_used;
   compile_mode = FAKE_COMPILE_REAL;
   synth_nr_gprs = 4;
   const uint64_t entry_va = hk_m5_rt_upload_entry(&dev, &valid_body);
   CHECK(entry_va == dev.m5_rt.code->va->addr +
                        ALIGN_POT(after_real_used, HK_M5_RT_CODE_ALIGN));
   CHECK(dev.m5_rt.code_used > ALIGN_POT(after_real_used, HK_M5_RT_CODE_ALIGN));

   hk_m5_rt_finish(&dev);
   CHECK(fake_bo_live == 0);
}

static void
check_m5_rt_init_va_and_nulls(void)
{
   struct hk_device dev;

   /* NULL pointer guards on public entry points. */
   CHECK(!hk_m5_rt_supported(NULL));
   CHECK(hk_m5_rt_init(NULL) == VK_ERROR_INITIALIZATION_FAILED);
   hk_m5_rt_finish(NULL);
   CHECK(hk_m5_rt_build_tri_program(NULL) == NULL);
   CHECK(hk_m5_rt_build_aabb_program(NULL) == NULL);
   CHECK(hk_m5_rt_build_nop_program(NULL) == NULL);

   struct hk_m5_rt_program prog = {0};
   CHECK(!hk_m5_rt_upload_program(NULL, NULL, &prog));
   CHECK(hk_m5_rt_upload_entry(NULL, &prog) == 0);

   struct drm_asahi_cmd_compute_with_prior cmd;
   memset(&cmd, 0xa5, sizeof(cmd));
   struct drm_asahi_cmd_compute_with_prior cmd_orig = cmd;
   hk_m5_rt_fill_compute(NULL, &cmd);
   CHECK(memcmp(&cmd, &cmd_orig, sizeof(cmd)) == 0);

   /* Disabled RT must not abort or corrupt cmd in hk_m5_rt_fill_compute(). */
   init_m5_dev(&dev, true, false);
   hk_m5_rt_fill_compute(&dev, &cmd);
   CHECK(memcmp(&cmd, &cmd_orig, sizeof(cmd)) == 0);
   hk_m5_rt_fill_compute(&dev, NULL);

   /* Upload helpers with uninitialized rt->code must fail cleanly. */
   CHECK(!hk_m5_rt_upload_program(&dev, NULL, &prog));
   CHECK(hk_m5_rt_upload_entry(&dev, &prog) == 0);
   CHECK(hk_m5_rt_upload_entry(&dev, NULL) == 0);

   /* BOs missing a VA mapping on any of the 3 allocations must fail cleanly
    * and release every allocated BO without crashing. */
   for (unsigned rt_pipe = 0; rt_pipe < 2; ++rt_pipe) {
      const VkResult expected =
         rt_pipe ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
      for (unsigned which = 1; which <= 3; ++which) {
         reset_fakes(0, 0, false);
         fail_va_at = which;
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);
      }

      /* BO VA near/past 48-bit GPU VA ceiling on ALL 3 BOs (pool, code, uniform). */
      const uint64_t bad_addrs[] = {
         (UINT64_C(1) << 48) - 32u,
         UINT64_C(1) << 48,
         UINT64_MAX - 32u,
      };
      for (unsigned a = 0; a < ARRAY_SIZE(bad_addrs); ++a) {
         for (unsigned which = 1; which <= 3; ++which) {
            reset_fakes(0, 0, false);
            high_va_at = which;
            high_va_addr = bad_addrs[a];
            init_m5_dev(&dev, true, rt_pipe != 0);
            CHECK(hk_m5_rt_init(&dev) == expected);
            CHECK(!dev.m5_rt.enabled);
            CHECK(fake_bo_live == 0);
         }
      }

      /* va->addr == 0, va->size_B < required, and misaligned va->addr on all 3 BOs. */
      for (unsigned which = 1; which <= 3; ++which) {
         reset_fakes(0, 0, false);
         zero_va_at = which;
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);

         reset_fakes(0, 0, false);
         short_va_at = which;
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);

         reset_fakes(0, 0, false);
         misalign_va_at = which;
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);
      }
   }

   /* Positive control: valid init populates cmd fields via fill_compute(). */
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, true, true);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(dev.m5_rt.enabled);
   memset(&cmd, 0, sizeof(cmd));
   hk_m5_rt_fill_compute(&dev, &cmd);
   CHECK(cmd.scs_layout == dev.m5_rt.scs_layout);
   CHECK(cmd.cdm_auxiliary_allocation == dev.m5_rt.auxiliary_pages);
   CHECK(cmd.intersection_pool == dev.m5_rt.pool->va->addr);
   CHECK(cmd.intersection_pool_bytes == HK_M5_RT_POOL_B);
   CHECK(cmd.intersection_first == HK_M5_RT_FIRST_BLOCK);
   CHECK(cmd.intersection_count == HK_M5_RT_BLOCKS);
   CHECK(cmd.intersection_default_program == dev.m5_rt.default_program);
   CHECK(cmd.intersection_default_control == HK_M5_RT_DEFAULT_CTRL);
   hk_m5_rt_finish(&dev);
   CHECK(fake_bo_live == 0);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   if (argc > 1 && !strcmp(argv[1], "--check-m5-rt-upload-overflow")) {
      check_m5_rt_upload_overflow();
      glsl_type_singleton_decref();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "--check-m5-rt-init-va-and-nulls")) {
      check_m5_rt_init_va_and_nulls();
      glsl_type_singleton_decref();
      return 0;
   }
   struct hk_device dev;

   /* Without COMPUTE_RESOURCES the M5 intersector is unsupported and init is a
    * clean no-op. */
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, false, false);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(!dev.m5_rt.enabled);
   CHECK(fake_bo_calls == 0);
   CHECK(fake_bo_live == 0);

   /* BO allocation and map failures on each of the three BOs. */
   for (unsigned rt_pipe = 0; rt_pipe < 2; ++rt_pipe) {
      const VkResult expected =
         rt_pipe ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;

      for (unsigned which = 1; which <= 3; ++which) {
         reset_fakes(which, 0, false);
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);

         reset_fakes(0, which, false);
         init_m5_dev(&dev, true, rt_pipe != 0);
         CHECK(hk_m5_rt_init(&dev) == expected);
         CHECK(!dev.m5_rt.enabled);
         CHECK(fake_bo_live == 0);
      }

      /* Intersection table compilation failure. */
      reset_fakes(0, 0, true);
      init_m5_dev(&dev, true, rt_pipe != 0);
      CHECK(hk_m5_rt_init(&dev) == expected);
      CHECK(!dev.m5_rt.enabled);
      CHECK(fake_bo_live == 0);
   }

   /* Happy path with real shader compilation and clean teardown. */
   reset_fakes(0, 0, false);
   init_m5_dev(&dev, true, true);
   CHECK(hk_m5_rt_init(&dev) == VK_SUCCESS);
   CHECK(dev.m5_rt.enabled);
   CHECK(fake_bo_live == 3);
   hk_m5_rt_finish(&dev);
   CHECK(!dev.m5_rt.enabled);
   CHECK(fake_bo_live == 0);

   check_m5_rt_upload_overflow();
   check_m5_rt_init_va_and_nulls();

   glsl_type_singleton_decref();
   printf("m5 rt init: ok\n");
   return 0;
}
