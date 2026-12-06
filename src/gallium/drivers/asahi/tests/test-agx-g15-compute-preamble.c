/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gallium G15G native compute and graphics preambles, inline blend
 * retention, and HAL200 spill-carrying compute launches key on
 * DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH (agx_dev_native_compute_preamble /
 * agx_dev_native_graphics_preamble / agx_dev_g15_spill_launch), while keeping
 * legacy G15 launches without preambles unchanged. */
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

static nir_shader *
build_ubo_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "g15_fs_preamble");
   b.shader->info.internal = false;
   b.shader->info.num_ubos = 1;

   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *color = nir_fadd(&b, nir_fmul(&b, u0, u1), u0);
   nir_store_output(&b, color, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_simple_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "g15_vs");
   b.shader->info.internal = false;
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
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
   CHECK(agx_dev_native_graphics_preamble(dev) == expect_spill);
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

   /* Verify fragment shader constant program and inline-blend NIR retention
    * also follow agx_dev_native_graphics_preamble(). */
   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);
   struct pipe_shader_state vs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_simple_vs(),
   };
   struct pipe_shader_state fs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_ubo_fs(),
   };
   void *vs_cso = pctx->create_vs_state(pctx, &vs_templ);
   void *fs_cso = pctx->create_fs_state(pctx, &fs_templ);
   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   void *rast_cso = pctx->create_rasterizer_state(pctx, &rast);
   void *blend_cso = pctx->create_blend_state(pctx, &blend);
   void *depth_cso = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *ve_cso = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(vs_cso && fs_cso && rast_cso && blend_cso && depth_cso && ve_cso);
   pctx->bind_vs_state(pctx, vs_cso);
   pctx->bind_fs_state(pctx, fs_cso);
   pctx->bind_rasterizer_state(pctx, rast_cso);
   pctx->bind_blend_state(pctx, blend_cso);
   pctx->bind_depth_stencil_alpha_state(pctx, depth_cso);
   pctx->bind_vertex_elements_state(pctx, ve_cso);
   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs = {{.texture = rt, .format = rt_templ.format}},
   };
   struct pipe_viewport_state vp = {.scale = {8, 8, 0.5},
                                    .translate = {8, 8, 0.5}};
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
   struct pipe_draw_info dinfo = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 1};
   struct pipe_draw_start_count_bias dsc = {.count = 3};
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);

   struct agx_uncompiled_shader *fs_so = fs_cso;
   CHECK(fs_so->variants && _mesa_hash_table_num_entries(fs_so->variants) == 1);
   struct hash_entry *fentry = _mesa_hash_table_next_entry(fs_so->variants, NULL);
   CHECK(fentry);
   struct agx_compiled_shader *fs = fentry->data;
   CHECK(fs && !fs->failed);
   CHECK(fs->b.info.has_preamble == expect_spill);
   CHECK((fs->inline_blend_nir != NULL) == expect_spill);

   pctx->flush(pctx, NULL, 0);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs_cso);
   pctx->delete_fs_state(pctx, fs_cso);
   pctx->delete_rasterizer_state(pctx, rast_cso);
   pctx->delete_blend_state(pctx, blend_cso);
   pctx->delete_depth_stencil_alpha_state(pctx, depth_cso);
   pctx->delete_vertex_elements_state(pctx, ve_cso);
   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&ssbo, NULL);
   pipe_resource_reference(&ubo, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS g15 compute preamble (spill_launch=%d, has_preamble=%d, word3=0x%08x)\n",
          (int)expect_spill, (int)expect_spill, word3);
   return 0;
}
