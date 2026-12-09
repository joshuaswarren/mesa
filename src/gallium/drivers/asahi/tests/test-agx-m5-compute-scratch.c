/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gallium M5 compute Ioto dispatch admits thread-private scratch
 * (including frames > 4 KiB up to 64 KiB) when
 * DRM_ASAHI_FEATURE_COMPUTE_RESOURCES is present, publishes the TPS frame size
 * in DRM_ASAHI_SET_COMPUTE_RESOURCES, and cleanly refuses non-zero TPS frames
 * when DRM_ASAHI_FEATURE_COMPUTE_RESOURCES is absent. */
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
build_plain_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_cs_plain");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *off = nir_ishl_imm(&b, gid, 2);
   nir_store_ssbo(&b, gid, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                  .align_mul = 4);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_scratch_cs(unsigned scratch_bytes)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5_cs_scratch");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;

   const unsigned count = scratch_bytes / 4;
   nir_variable *arr = nir_local_variable_create(
      b.impl, glsl_array_type(glsl_uint_type(), count, 4), "priv");

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *idx_w = nir_iand_imm(&b, gid, count - 1);
   nir_def *idx_r =
      nir_iand_imm(&b, nir_ixor(&b, gid, nir_imm_int(&b, 1)), count - 1);
   nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx_w),
                   gid, 0x1);
   nir_def *val = nir_load_deref(
      &b, nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx_r));
   nir_def *off = nir_ishl_imm(&b, gid, 2);
   nir_store_ssbo(&b, val, nir_imm_int(&b, 0), off, .write_mask = 0x1,
                  .align_mul = 4);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static struct agx_compiled_shader *
single_variant(void *cso)
{
   struct agx_uncompiled_shader *so = cso;
   CHECK(so->variants && _mesa_hash_table_num_entries(so->variants) == 1);
   struct hash_entry *entry = _mesa_hash_table_next_entry(so->variants, NULL);
   CHECK(entry);
   struct agx_compiled_shader *cs = entry->data;
   CHECK(cs && !cs->failed);
   return cs;
}

static void
run_case(struct pipe_context *pctx, struct agx_context *ctx,
         nir_shader *nir, const struct pipe_grid_info *grid,
         bool expect_admitted, unsigned min_scratch_bytes)
{
   struct pipe_compute_state cs_templ = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = nir,
   };
   void *cso = pctx->create_compute_state(pctx, &cs_templ);
   CHECK(cso);
   pctx->bind_compute_state(pctx, cso);
   pctx->launch_grid(pctx, grid);

   struct agx_compiled_shader *cs = single_variant(cso);
   const uint32_t expected_tps =
      MAX2(cs->b.info.scratch_size, cs->b.info.agx3_spectpr_scratch_size);
   if (min_scratch_bytes)
      CHECK(cs->b.info.scratch_size >= min_scratch_bytes);
   else
      CHECK(expected_tps == 0);

   struct agx_batch *batch = ctx->batch;
   CHECK(batch);
   if (expect_admitted) {
      CHECK(!batch->native_rejected);
      CHECK(util_dynarray_num_elements(&batch->cdm_dispatch,
                                       struct agx_cdm_dispatch) == 1);
      CHECK(util_dynarray_num_elements(&batch->m5_compute_programs,
                                       struct drm_asahi_compute_program) == 1);
      const struct drm_asahi_compute_program *p =
         util_dynarray_element(&batch->m5_compute_programs,
                               struct drm_asahi_compute_program, 0);
      CHECK(p->primary_bytes == expected_tps);
      CHECK(p->threads == grid->block[0] * grid->block[1] * grid->block[2]);
   } else {
      CHECK(batch->native_rejected);
   }

   pctx->flush(pctx, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);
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
   CHECK(agx_chip_g17_m5(dev->chip));
   const char *profile = getenv("ASAHI_SHIM_CHIP");
   CHECK(profile);
   const bool takes_scratch = strcmp(profile, "g17s-kernel") == 0;
   CHECK(agx_m5_compute_takes_scratch(dev) == takes_scratch);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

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

   struct pipe_shader_buffer sb = {
      .buffer = ssbo,
      .buffer_offset = 0,
      .buffer_size = 4096,
   };
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1u);

   const struct pipe_grid_info grid_32 = {
      .block = {32, 1, 1},
      .grid = {2, 1, 1},
   };
   const struct pipe_grid_info grid_32x4 = {
      .block = {32, 4, 1},
      .grid = {2, 1, 1},
   };

   /* Plain compute dispatch works regardless of COMPUTE_RESOURCES. */
   run_case(pctx, ctx, build_plain_cs(), &grid_32, true, 0);

   /* Small thread-private scratch (as in OpenCL register spills / private
    * arrays) requires COMPUTE_RESOURCES and carries primary_bytes = tps_size. */
   run_case(pctx, ctx, build_scratch_cs(512), &grid_32x4, takes_scratch, 512);

   /* Larger (> 4 KiB) thread-private scratch frame admitted up to 64 KiB when
    * COMPUTE_RESOURCES is present. */
   if (takes_scratch)
      run_case(pctx, ctx, build_scratch_cs(8192), &grid_32x4, true, 8192);

   pipe_resource_reference(&ssbo, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS m5 compute scratch (takes_scratch=%d)\n", (int)takes_scratch);
   return 0;
}
