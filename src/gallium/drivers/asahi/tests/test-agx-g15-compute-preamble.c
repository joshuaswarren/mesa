/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gallium G15G compute native preambles and HAL200 spill-carrying
 * compute launches key on DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH
 * (agx_dev_native_compute_preamble / agx_dev_g15_spill_launch), while keeping
 * legacy G15 launches and fragment preambles unchanged. */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/hash_table.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static nir_shader *
build_ubo_ssbo_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g15_cs_preamble");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;
   b.shader->info.num_ssbos = 1;

   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *prod = nir_fmul(&b, u0, u1);
   nir_def *sum = nir_fadd(&b, prod, u0);

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *gid_f = nir_u2f32(&b, gid);
   nir_def *val = nir_fadd(&b, sum, gid_f);
   nir_def *off = nir_ishl_imm(&b, gid, 4);
   nir_store_ssbo(&b, val, nir_imm_int(&b, 0), off, .write_mask = 0xf,
                  .align_mul = 16);
   return b.shader;
}

static uint32_t
load_le32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, sizeof(v));
   return v;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   CHECK(dev->chip == AGX_CHIP_G15G);

   const char *env = getenv("ASAHI_SHIM_G15G_TI_SPILL_LAUNCH");
   const bool expect_spill = env && env[0] && strcmp(env, "0") != 0;
   CHECK(agx_dev_g15_spill_launch(dev) == expect_spill);
   CHECK(agx_dev_native_compute_preamble(dev) == expect_spill);
   /* Render-side preambles remain on agx_chip_native_preamble() (off on G15G). */
   CHECK(!agx_chip_native_preamble(dev->chip));

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource ubo_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 256,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_CONSTANT_BUFFER,
   };
   struct pipe_resource *ubo = screen->resource_create(screen, &ubo_templ);
   CHECK(ubo);

   struct pipe_resource ssbo_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHADER_BUFFER,
   };
   struct pipe_resource *ssbo = screen->resource_create(screen, &ssbo_templ);
   CHECK(ssbo);

   struct pipe_constant_buffer cb = {
      .buffer = ubo,
      .buffer_offset = 0,
      .buffer_size = 256,
   };
   struct pipe_shader_buffer sb = {
      .buffer = ssbo,
      .buffer_offset = 0,
      .buffer_size = 4096,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1u);

   struct pipe_compute_state cs_templ = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = build_ubo_ssbo_cs(),
   };
   void *cso = pctx->create_compute_state(pctx, &cs_templ);
   CHECK(cso);
   pctx->bind_compute_state(pctx, cso);

   const struct pipe_grid_info grid = {
      .block = {64, 1, 1},
      .grid = {4, 1, 1},
   };
   pctx->launch_grid(pctx, &grid);

   struct agx_uncompiled_shader *so = cso;
   CHECK(so->variants && _mesa_hash_table_num_entries(so->variants) == 1);
   struct hash_entry *entry = _mesa_hash_table_next_entry(so->variants, NULL);
   CHECK(entry);
   struct agx_compiled_shader *cs = entry->data;
   CHECK(cs && !cs->failed);
   CHECK(cs->b.info.has_preamble == expect_spill);

   struct agx_batch *batch = ctx->batch;
   CHECK(batch && !batch->native_rejected && batch->cdm.bo);
   const uint8_t *cdm_base = agx_bo_map(batch->cdm.bo);
   CHECK(cdm_base && batch->cdm.current > cdm_base);
   const size_t cdm_len = (size_t)(batch->cdm.current - cdm_base);
   CHECK(cdm_len >= 40);

   /* Word 3 of the packed direct CDM launch carries 0x40000000 | VA[47:40]
    * under the HAL200 spill-carrying layout, and bare 0x40 under the legacy
    * G15 layout. */
   const uint32_t word3 = load_le32(cdm_base + 12);
   if (expect_spill)
      CHECK((word3 & UINT32_C(0x40000000)) != 0);
   else
      CHECK(word3 == UINT32_C(0x40));

   pctx->flush(pctx, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
   pipe_resource_reference(&ssbo, NULL);
   pipe_resource_reference(&ubo, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS g15 compute preamble (spill_launch=%d, has_preamble=%d, word3=0x%08x)\n",
          (int)expect_spill, (int)expect_spill, word3);
   return 0;
}
