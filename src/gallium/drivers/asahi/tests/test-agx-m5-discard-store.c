/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim with the M5 kernel's submission checks
 * (ASAHI_SHIM_M5_EXPECT_VALID=1): a draw with rasterization discarded is
 * recorded when its vertex shader writes memory and skipped when it does not.
 * This test does not execute GPU work.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

#define SIZE 64

static void *
create_vs(struct pipe_context *pipe, bool store)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "discard store VS");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   if (store) {
      b.shader->info.num_ssbos = 1;
      nir_store_ssbo(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                     nir_imm_int(&b, 0), .write_mask = 0x1, .align_mul = 4);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static unsigned
draws_recorded(struct pipe_context *pipe, void *vs)
{
   struct agx_context *ctx = agx_context(pipe);

   pipe->bind_vs_state(pipe, vs);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);

   const unsigned draws = ctx->batch ? ctx->batch->draws : 0;
   pipe->flush(pipe, NULL, 0);
   return draws;
}

int
main(void)
{
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip);

   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   CHECK(agx_chip_g17_m5(agx_device(screen)->chip));
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   void *plain_vs = create_vs(pipe, false);
   void *store_vs = create_vs(pipe, true);
   void *fs = util_make_empty_fragment_shader(pipe);
   CHECK(fs);
   pipe->bind_fs_state(pipe, fs);

   void *elements = pipe->create_vertex_elements_state(pipe, 0, NULL);
   struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zsa_state = pipe->create_depth_stencil_alpha_state(pipe, &zsa);
   struct pipe_rasterizer_state raster = {
      .rasterizer_discard = true, .depth_clip_near = true,
      .depth_clip_far = true, .clip_halfz = true,
   };
   void *raster_state = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(elements && blend_state && zsa_state && raster_state);
   pipe->bind_vertex_elements_state(pipe, elements);
   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, raster_state);
   pipe->set_sample_mask(pipe, ~0);
   struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 1}, .translate = {SIZE / 2, SIZE / 2, 0},
   };
   pipe->set_viewport_states(pipe, 0, 1, &viewport);

   struct pipe_resource *buffer = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, 4);
   CHECK(buffer);
   struct pipe_shader_buffer ssbo = {.buffer = buffer, .buffer_size = 4};
   pipe->set_shader_buffers(pipe, MESA_SHADER_VERTEX, 0, 1, &ssbo, 0x1);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE, .height0 = SIZE, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *colour = screen->resource_create(screen, &templ);
   CHECK(colour);
   struct pipe_framebuffer_state fb = {
      .width = SIZE, .height = SIZE, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = colour, .format = colour->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   CHECK(draws_recorded(pipe, plain_vs) == 0);
   CHECK(draws_recorded(pipe, store_vs) == 1);

   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->set_shader_buffers(pipe, MESA_SHADER_VERTEX, 0, 1, NULL, 0);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, plain_vs);
   pipe->delete_vs_state(pipe, store_vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, raster_state);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe_resource_reference(&buffer, NULL);
   pipe_resource_reference(&colour, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: M5 discarded draws with vertex memory writes ok\n", chip);
   return 0;
}
