/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim with the M5 kernel's submission checks
 * (ASAHI_SHIM_M5_EXPECT_VALID=1): verify CPU transform feedback capture
 * (agx_xfb_cpu.c) and guard against null state/buffers, constant-buffer
 * out-of-bounds clamping, dangling vertex shader/buffer references, failed
 * map state corruption, and vertex/streamout bounds violations.
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "draw/draw_context.h"
#include "draw/draw_private.h"
#include "draw/draw_vbuf.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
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

#define SIZE 64

struct test_env {
   int fd;
   struct pipe_screen *screen;
   struct pipe_context *pipe;
   struct agx_context *ctx;
   void *vs;
   void *vs_vid;
   void *fs;
   void *elements;
   void *elements_zero;
   void *blend;
   void *zsa;
   void *rast;
   struct pipe_resource *color;
};

static void *
create_xfb_vs(struct pipe_context *pipe, bool use_cb)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 xfb cpu VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 16;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   nir_def *pos = nir_load_var(&b, in_pos);
   if (use_cb) {
      b.shader->info.num_ubos = 1;
      nir_def *scale =
         nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                      .align_mul = 16, .range_base = 0, .range = 16);
      pos = nir_fmul(&b, pos, scale);
   }
   nir_store_var(&b, out_pos, pos, 0xf);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 4;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 1,
         .stride = {4, 0, 0, 0},
         .output = {
            {
               .register_index = 0,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
         },
      },
   };

   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void *
create_xfb_vs_vid(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 xfb cpu vid VS");

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 16;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   nir_def *pos = nir_vec4(&b, vid, nir_fadd_imm(&b, vid, 1.0f),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_var(&b, out_pos, pos, 0xf);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 4;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 1,
         .stride = {4, 0, 0, 0},
         .output = {
            {
               .register_index = 0,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
         },
      },
   };

   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void
env_init(struct test_env *e)
{
   memset(e, 0, sizeof(*e));
   e->fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(e->fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   e->screen = agx_screen_create(e->fd, NULL, &config);
   CHECK(e->screen);
   CHECK(agx_chip_g17_m5(agx_device(e->screen)->chip));
   e->pipe = e->screen->context_create(e->screen, NULL, 0);
   CHECK(e->pipe);
   e->ctx = agx_context(e->pipe);

   e->vs = create_xfb_vs(e->pipe, true);
   e->vs_vid = create_xfb_vs_vid(e->pipe);
   e->fs = util_make_empty_fragment_shader(e->pipe);
   CHECK(e->fs);

   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   e->elements = e->pipe->create_vertex_elements_state(e->pipe, 1, &ve);
   e->elements_zero = e->pipe->create_vertex_elements_state(e->pipe, 0, NULL);
   struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   e->blend = e->pipe->create_blend_state(e->pipe, &blend);
   struct pipe_depth_stencil_alpha_state zsa = {0};
   e->zsa = e->pipe->create_depth_stencil_alpha_state(e->pipe, &zsa);
   struct pipe_rasterizer_state rast = {
      .rasterizer_discard = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
   };
   e->rast = e->pipe->create_rasterizer_state(e->pipe, &rast);
   CHECK(e->elements && e->elements_zero && e->blend && e->zsa && e->rast);

   e->pipe->bind_vs_state(e->pipe, e->vs);
   e->pipe->bind_fs_state(e->pipe, e->fs);
   e->pipe->bind_vertex_elements_state(e->pipe, e->elements);
   e->pipe->bind_blend_state(e->pipe, e->blend);
   e->pipe->bind_depth_stencil_alpha_state(e->pipe, e->zsa);
   e->pipe->bind_rasterizer_state(e->pipe, e->rast);
   e->pipe->set_sample_mask(e->pipe, ~0u);
   struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 1},
      .translate = {SIZE / 2, SIZE / 2, 0},
   };
   e->pipe->set_viewport_states(e->pipe, 0, 1, &viewport);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   e->color = e->screen->resource_create(e->screen, &templ);
   CHECK(e->color);
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = e->color, .format = e->color->format},
   };
   e->pipe->set_framebuffer_state(e->pipe, &fb);
}

static void
env_destroy(struct test_env *e)
{
   struct pipe_framebuffer_state none = {0};
   e->pipe->set_framebuffer_state(e->pipe, &none);
   e->pipe->set_stream_output_targets(e->pipe, 0, NULL, NULL,
                                      MESA_PRIM_TRIANGLES);
   e->pipe->set_vertex_buffers(e->pipe, 0, NULL);
   e->pipe->set_constant_buffer(e->pipe, MESA_SHADER_VERTEX, 0, NULL);
   e->pipe->bind_vs_state(e->pipe, NULL);
   e->pipe->bind_fs_state(e->pipe, NULL);
   e->pipe->bind_blend_state(e->pipe, NULL);
   e->pipe->bind_depth_stencil_alpha_state(e->pipe, NULL);
   e->pipe->bind_rasterizer_state(e->pipe, NULL);
   e->pipe->bind_vertex_elements_state(e->pipe, NULL);
   if (e->vs)
      e->pipe->delete_vs_state(e->pipe, e->vs);
   if (e->vs_vid)
      e->pipe->delete_vs_state(e->pipe, e->vs_vid);
   e->pipe->delete_fs_state(e->pipe, e->fs);
   e->pipe->delete_blend_state(e->pipe, e->blend);
   e->pipe->delete_depth_stencil_alpha_state(e->pipe, e->zsa);
   e->pipe->delete_rasterizer_state(e->pipe, e->rast);
   e->pipe->delete_vertex_elements_state(e->pipe, e->elements);
   e->pipe->delete_vertex_elements_state(e->pipe, e->elements_zero);
   pipe_resource_reference(&e->color, NULL);
   e->pipe->destroy(e->pipe);
   e->screen->destroy(e->screen);
   close(e->fd);
}

static void
test_positive_capture_and_zero_elem(void)
{
   struct test_env e;
   env_init(&e);

   CHECK(agx_xfb_cpu_applies(e.ctx, NULL));

   const float verts[4][4] = {
      {1.0f, 2.0f, 3.0f, 1.0f},
      {4.0f, 5.0f, 6.0f, 1.0f},
      {7.0f, 8.0f, 9.0f, 1.0f},
      {10.0f, 11.0f, 12.0f, 1.0f},
   };
   struct pipe_resource *vb_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts), verts);
   CHECK(vb_rsrc);
   struct pipe_vertex_buffer vb = {.buffer.resource = vb_rsrc};
   e.pipe->set_vertex_buffers(e.pipe, 1, &vb);

   const float scale[4] = {2.0f, 3.0f, 4.0f, 1.0f};
   struct pipe_resource *cb_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(scale), scale);
   CHECK(cb_rsrc);
   struct pipe_constant_buffer cb = {
      .buffer = cb_rsrc,
      .buffer_offset = 0,
      .buffer_size = sizeof(scale),
   };
   e.pipe->set_constant_buffer(e.pipe, MESA_SHADER_VERTEX, 0, &cb);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 6 * 16);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 6 * 16);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);

   struct pipe_query *q_emitted =
      e.pipe->create_query(e.pipe, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
   struct pipe_query *q_overflow =
      e.pipe->create_query(e.pipe, PIPE_QUERY_SO_OVERFLOW_PREDICATE, 0);
   CHECK(q_emitted && q_overflow);
   CHECK(e.pipe->begin_query(e.pipe, q_emitted));
   CHECK(e.pipe->begin_query(e.pipe, q_overflow));

   /* Draw 1: non-indexed 3 vertices (1 triangle). */
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   e.pipe->draw_vbo(e.pipe, &info, 0, NULL, &range, 1);

   /* Draw 2: indexed 3 vertices (verts 3, 1, 0), appended. */
   const uint32_t idxs[3] = {3, 1, 0};
   struct pipe_resource *ib_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(idxs), idxs);
   CHECK(ib_rsrc);
   struct pipe_draw_info idx_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
      .index.resource = ib_rsrc,
   };
   e.pipe->draw_vbo(e.pipe, &idx_info, 0, NULL, &range, 1);

   CHECK(e.pipe->end_query(e.pipe, q_emitted));
   CHECK(e.pipe->end_query(e.pipe, q_overflow));

   union pipe_query_result res_emitted = {0}, res_overflow = {0};
   CHECK(e.pipe->get_query_result(e.pipe, q_emitted, true, &res_emitted));
   CHECK(e.pipe->get_query_result(e.pipe, q_overflow, true, &res_overflow));
   CHECK(res_emitted.u64 == 2);
   CHECK(res_overflow.u64 == 0);

   float captured[6][4] = {{0}};
   pipe_buffer_read(e.pipe, so_rsrc, 0, sizeof(captured), captured);
   const unsigned order[6] = {0, 1, 2, 3, 1, 0};
   for (unsigned v = 0; v < 6; ++v) {
      for (unsigned c = 0; c < 4; ++c) {
         const float exp = verts[order[v]][c] * scale[c];
         CHECK(fabsf(captured[v][c] - exp) < 1e-5f);
      }
   }

   /* Zero-element / zero-VB draw with vertex-ID VS must also capture cleanly. */
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);
   e.pipe->set_vertex_buffers(e.pipe, 0, NULL);
   e.pipe->set_constant_buffer(e.pipe, MESA_SHADER_VERTEX, 0, NULL);
   offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->draw_vbo(e.pipe, &info, 0, NULL, &range, 1);
   float vid_cap[3][4] = {{0}};
   pipe_buffer_read(e.pipe, so_rsrc, 0, sizeof(vid_cap), vid_cap);
   for (unsigned v = 0; v < 3; ++v) {
      CHECK(fabsf(vid_cap[v][0] - (float)v) < 1e-5f);
      CHECK(fabsf(vid_cap[v][1] - (float)(v + 1)) < 1e-5f);
   }

   e.pipe->destroy_query(e.pipe, q_emitted);
   e.pipe->destroy_query(e.pipe, q_overflow);
   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   pipe_resource_reference(&ib_rsrc, NULL);
   pipe_resource_reference(&cb_rsrc, NULL);
   pipe_resource_reference(&vb_rsrc, NULL);
   env_destroy(&e);
}

static void
check_null_rast(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);
   e.pipe->bind_rasterizer_state(e.pipe, NULL);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_xfb_cpu_draw(e.ctx, &info, &range);

   float cap[3][4] = {{0}};
   pipe_buffer_read(e.pipe, so_rsrc, 0, sizeof(cap), cap);
   CHECK(fabsf(cap[2][0] - 2.0f) < 1e-5f);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   env_destroy(&e);
}

static void
check_null_index_buffer(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);

   /* Non-user indexed draw with NULL index resource must skip cleanly. */
   struct pipe_draw_info info_null_res = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
      .has_user_indices = false,
      .index.resource = NULL,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_xfb_cpu_draw(e.ctx, &info_null_res, &range);
   CHECK(e.ctx->xfb_draw->pt.user.eltSize == 0);

   /* User indexed draw with NULL user pointer must also skip cleanly. */
   struct pipe_draw_info info_null_user = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
      .has_user_indices = true,
      .index.user = NULL,
   };
   agx_xfb_cpu_draw(e.ctx, &info_null_user, &range);
   CHECK(e.ctx->xfb_draw->pt.user.eltSize == 0);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   env_destroy(&e);
}

static void
check_null_so_target(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* NULL tgt->buffer must not dereference NULL in map_buffer(). */
   struct pipe_resource *saved_buf = tgt->buffer;
   tgt->buffer = NULL;
   agx_xfb_cpu_draw(e.ctx, &info, &range);
   tgt->buffer = saved_buf;

   /* NULL atgt->offset must not dereference NULL in pipe_buffer_read(). */
   struct agx_streamout_target *atgt = agx_so_target(tgt);
   struct pipe_resource *saved_off = atgt->offset;
   atgt->offset = NULL;
   agx_xfb_cpu_draw(e.ctx, &info, &range);
   atgt->offset = saved_off;

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   env_destroy(&e);
}

static void
check_cb_oob_clamp(void)
{
   struct test_env e;
   env_init(&e);

   const float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
   struct pipe_resource *cb_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(data), data);
   CHECK(cb_rsrc);
   struct pipe_constant_buffer cb = {
      .buffer = cb_rsrc,
      .buffer_offset = 0,
      .buffer_size = sizeof(data),
   };
   e.pipe->set_constant_buffer(e.pipe, MESA_SHADER_VERTEX, 0, &cb);

   /* Case A: buffer_offset >= width0 must bind (NULL, 0) instead of OOB ptr. */
   e.ctx->stage[MESA_SHADER_VERTEX].cb[0].buffer_offset = cb_rsrc->width0;
   e.ctx->stage[MESA_SHADER_VERTEX].cb[0].buffer_size = 16;
   struct pipe_transfer *xfer = NULL;
   CHECK(agx_cpu_bind_constant_buffer(e.ctx, e.ctx->xfb_draw,
                                      MESA_SHADER_VERTEX, 0, &xfer));
   CHECK(xfer == NULL);
   CHECK(e.ctx->xfb_draw->pt.user.constants[MESA_SHADER_VERTEX][0].ptr == NULL);
   CHECK(e.ctx->xfb_draw->pt.user.constants[MESA_SHADER_VERTEX][0].size == 0);

   /* Case B: buffer_offset + buffer_size > width0 must clamp to remaining bytes. */
   e.ctx->stage[MESA_SHADER_VERTEX].cb[0].buffer_offset = 12;
   e.ctx->stage[MESA_SHADER_VERTEX].cb[0].buffer_size = 16;
   CHECK(agx_cpu_bind_constant_buffer(e.ctx, e.ctx->xfb_draw,
                                      MESA_SHADER_VERTEX, 0, &xfer));
   CHECK(xfer != NULL);
   CHECK(e.ctx->xfb_draw->pt.user.constants[MESA_SHADER_VERTEX][0].size == 4);
   draw_set_mapped_constant_buffer(e.ctx->xfb_draw, MESA_SHADER_VERTEX, 0, NULL,
                                   0);
   pipe_buffer_unmap(e.pipe, xfer);

   e.pipe->set_constant_buffer(e.pipe, MESA_SHADER_VERTEX, 0, NULL);
   pipe_resource_reference(&cb_rsrc, NULL);
   env_destroy(&e);
}

static void
check_dangling_vs_and_vb_ref(void)
{
   struct test_env e;
   env_init(&e);

   const float verts[3][4] = {
      {1.0f, 0.0f, 0.0f, 1.0f},
      {0.0f, 1.0f, 0.0f, 1.0f},
      {0.0f, 0.0f, 1.0f, 1.0f},
   };
   struct pipe_resource *vb_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(verts), verts);
   CHECK(vb_rsrc);
   struct pipe_vertex_buffer vb = {.buffer.resource = vb_rsrc};
   e.pipe->set_vertex_buffers(e.pipe, 1, &vb);

   const float scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
   struct pipe_resource *cb_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_CONSTANT_BUFFER, PIPE_USAGE_DEFAULT, sizeof(scale), scale);
   CHECK(cb_rsrc);
   struct pipe_constant_buffer cb = {
      .buffer = cb_rsrc,
      .buffer_offset = 0,
      .buffer_size = sizeof(scale),
   };
   e.pipe->set_constant_buffer(e.pipe, MESA_SHADER_VERTEX, 0, &cb);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);

   const int refs_before = vb_rsrc->reference.count;
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_xfb_cpu_draw(e.ctx, &info, &range);

   /* draw_context must not retain a dangling VS/rasterizer pointer or extra VB ref. */
   CHECK(e.ctx->xfb_draw->vs.vertex_shader == NULL);
   CHECK(e.ctx->xfb_draw->rasterizer == NULL);
   CHECK(e.ctx->xfb_draw->pt.nr_vertex_buffers == 0);
   CHECK(vb_rsrc->reference.count == refs_before);

   /* Also verify agx_xfb_cpu_delete_vs() clears draw->vs.vertex_shader if still bound. */
   struct agx_uncompiled_shader *so = e.vs;
   draw_bind_vertex_shader(e.ctx->xfb_draw, so->xfb_cpu_vs);
   CHECK(e.ctx->xfb_draw->vs.vertex_shader == so->xfb_cpu_vs);
   e.pipe->bind_vs_state(e.pipe, NULL);
   e.pipe->delete_vs_state(e.pipe, e.vs);
   e.vs = NULL;
   CHECK(e.ctx->xfb_draw->vs.vertex_shader == NULL);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   pipe_resource_reference(&cb_rsrc, NULL);
   pipe_resource_reference(&vb_rsrc, NULL);
   env_destroy(&e);
}

static struct pipe_resource *g_fail_map_rsrc;
static void *(*g_orig_buffer_map)(struct pipe_context *, struct pipe_resource *,
                                  unsigned, unsigned, const struct pipe_box *,
                                  struct pipe_transfer **);

static void *
fail_one_buffer_map(struct pipe_context *pipe, struct pipe_resource *rsrc,
                    unsigned level, unsigned usage, const struct pipe_box *box,
                    struct pipe_transfer **transfer)
{
   if (rsrc == g_fail_map_rsrc) {
      *transfer = NULL;
      return NULL;
   }
   return g_orig_buffer_map(pipe, rsrc, level, usage, box, transfer);
}

static void
check_failed_map_preserves_so(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 16;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);

   struct agx_streamout_target *atgt = agx_so_target(tgt);
   atgt->stride = 999;

   const uint32_t idxs[3] = {0, 1, 2};
   struct pipe_resource *ib_rsrc = pipe_buffer_create_with_data(
      e.pipe, PIPE_BIND_INDEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(idxs), idxs);
   CHECK(ib_rsrc);

   /* Force index-buffer map failure so the draw is skipped (mapped == false). */
   g_fail_map_rsrc = ib_rsrc;
   g_orig_buffer_map = e.pipe->buffer_map;
   e.pipe->buffer_map = fail_one_buffer_map;

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
      .index.resource = ib_rsrc,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_xfb_cpu_draw(e.ctx, &info, &range);

   e.pipe->buffer_map = g_orig_buffer_map;
   g_fail_map_rsrc = NULL;

   /* Skipped draw must not overwrite atgt->stride or leak stale index size. */
   CHECK(atgt->stride == 999);
   CHECK(e.ctx->xfb_draw->pt.user.eltSize == 0);
   uint32_t off_after = 0;
   pipe_buffer_read(e.pipe, atgt->offset, 0, 4, &off_after);
   CHECK(off_after == 16);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&ib_rsrc, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   env_destroy(&e);
}

static void
check_bounds_and_zero_alloc(void)
{
   struct test_env e;
   env_init(&e);

   /* 1. Zero-size vertex allocation on fresh render must succeed. */
   CHECK(e.ctx->xfb_render->allocate_vertices(e.ctx->xfb_render, 0, 0));

   /* 2. Out-of-bounds stream index must not write past r->written/generated. */
   e.ctx->xfb_render->set_stream_output_info(e.ctx->xfb_render,
                                             PIPE_MAX_VERTEX_STREAMS, 7, 9);

   /* 3. agx_xfb_cpu_create_vs() must reject shaders using bindless/images. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "bindless xfb VS");
      nir_variable *out_pos = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;
      out_pos->data.driver_location = 0;
      nir_store_var(&b, out_pos, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
      b.shader->info.uses_bindless = true;

      struct agx_uncompiled_shader dummy_so = {0};
      struct pipe_shader_state st = {
         .type = PIPE_SHADER_IR_NIR,
         .stream_output = {.num_outputs = 1, .stride = {4, 0, 0, 0}},
      };
      agx_xfb_cpu_create_vs(e.ctx, &dummy_so, &st, b.shader);
      CHECK(dummy_so.xfb_cpu_vs == NULL);
      ralloc_free(b.shader);
   }

   /* 4. Excess num_attribs must be clamped instead of aborting in draw_set_vertex_elements(). */
   struct pipe_resource *so_rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(so_rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, so_rsrc, 0, 48);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   e.pipe->bind_vs_state(e.pipe, e.vs_vid);
   e.pipe->bind_vertex_elements_state(e.pipe, e.elements_zero);

   unsigned saved_attribs = e.ctx->attributes->num_attribs;
   e.ctx->attributes->num_attribs = PIPE_MAX_ATTRIBS + 1;
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_xfb_cpu_draw(e.ctx, &info, &range);
   e.ctx->attributes->num_attribs = saved_attribs;

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&so_rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_target_bounds(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 64);
   CHECK(rsrc);

   struct pipe_stream_output_target *tgts[PIPE_MAX_SO_BUFFERS + 1];
   unsigned offsets[PIPE_MAX_SO_BUFFERS + 1];
   for (unsigned i = 0; i < ARRAY_SIZE(tgts); ++i) {
      tgts[i] = e.pipe->create_stream_output_target(e.pipe, rsrc, 0, 64);
      CHECK(tgts[i]);
      offsets[i] = 0;
   }

   /* Exceeding PIPE_MAX_SO_BUFFERS must clamp instead of aborting/overflowing. */
   e.pipe->set_stream_output_targets(e.pipe, ARRAY_SIZE(tgts), tgts, offsets,
                                     MESA_PRIM_TRIANGLES);
   CHECK(e.ctx->streamout.num_targets == PIPE_MAX_SO_BUFFERS);
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; ++i)
      CHECK(e.ctx->streamout.targets[i] == tgts[i]);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   CHECK(e.ctx->streamout.num_targets == 0);
   for (unsigned i = 0; i < ARRAY_SIZE(tgts); ++i)
      pipe_so_target_reference(&tgts[i], NULL);
   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_set_targets_null(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 64);
   CHECK(rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, rsrc, 0, 64);
   CHECK(tgt);

   /* NULL offsets array with non-zero num_targets must not dereference NULL. */
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, NULL,
                                     MESA_PRIM_TRIANGLES);
   CHECK(e.ctx->streamout.num_targets == 1);
   CHECK(e.ctx->streamout.targets[0] == tgt);

   /* NULL targets array with non-zero num_targets must unbind cleanly. */
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, NULL, &offset0,
                                     MESA_PRIM_TRIANGLES);
   CHECK(e.ctx->streamout.num_targets == 0);

   /* Target with missing offset buffer must not crash tc_buffer_write. */
   struct agx_streamout_target *atgt = agx_so_target(tgt);
   struct pipe_resource *saved_offset = atgt->offset;
   atgt->offset = NULL;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   atgt->offset = saved_offset;

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_create_destroy_null(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 64);
   CHECK(rsrc);

   CHECK(e.pipe->create_stream_output_target(e.pipe, NULL, 0, 64) == NULL);
   CHECK(e.pipe->create_stream_output_target(NULL, rsrc, 0, 64) == NULL);
   e.pipe->stream_output_target_destroy(e.pipe, NULL);
   agx_init_streamout_functions(NULL);

   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_batch_addr_empty_oob(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 48);
   CHECK(rsrc);

   /* Offset past end of buffer clamps buffer_size to 0: must return VA 0. */
   struct pipe_stream_output_target *oob_tgt =
      e.pipe->create_stream_output_target(e.pipe, rsrc, 64, 32);
   CHECK(oob_tgt);
   CHECK(oob_tgt->buffer_size == 0);

   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &oob_tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);

   struct agx_batch *batch = agx_get_batch(e.ctx);
   CHECK(batch);
   agx_batch_init_state(batch);
   uint32_t size = 0xdeadbeefu;
   uint64_t addr = agx_batch_get_so_address(batch, 0, &size);
   CHECK(addr == 0);
   CHECK(size == 0);

   /* Zero-size target at valid offset must also return VA 0 / size 0. */
   struct pipe_stream_output_target *zero_tgt =
      e.pipe->create_stream_output_target(e.pipe, rsrc, 0, 0);
   CHECK(zero_tgt);
   e.pipe->set_stream_output_targets(e.pipe, 1, &zero_tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);
   size = 0xdeadbeefu;
   addr = agx_batch_get_so_address(batch, 0, &size);
   CHECK(addr == 0);
   CHECK(size == 0);

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&zero_tgt, NULL);
   pipe_so_target_reference(&oob_tgt, NULL);
   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_batch_addr_null(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 64);
   CHECK(rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, rsrc, 0, 64);
   CHECK(tgt);
   unsigned offset0 = 0;
   e.pipe->set_stream_output_targets(e.pipe, 1, &tgt, &offset0,
                                     MESA_PRIM_TRIANGLES);

   struct agx_batch *batch = agx_get_batch(e.ctx);
   CHECK(batch);
   agx_batch_init_state(batch);

   uint32_t size = 123;
   CHECK(agx_batch_get_so_address(NULL, 0, &size) == 0);
   CHECK(size == 0);
   CHECK(agx_batch_get_so_address(batch, 0, NULL) == 0);

   /* NULL target->buffer must fail closed instead of dereferencing NULL. */
   struct pipe_resource *saved_buf = tgt->buffer;
   tgt->buffer = NULL;
   size = 123;
   CHECK(agx_batch_get_so_address(batch, 0, &size) == 0);
   CHECK(size == 0);
   tgt->buffer = saved_buf;

   /* Unbacked BO must fail closed instead of crashing in agx_map_gpu(). */
   struct agx_resource *ar = agx_resource(rsrc);
   struct agx_bo *saved_bo = ar->bo;
   ar->bo = NULL;
   size = 123;
   CHECK(agx_batch_get_so_address(batch, 0, &size) == 0);
   CHECK(size == 0);
   ar->bo = saved_bo;

   e.pipe->set_stream_output_targets(e.pipe, 0, NULL, NULL,
                                     MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_draw_auto_null(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_indirect_info indirect = {0};

   agx_draw_vbo_from_xfb(NULL, &info, 0, &indirect);
   agx_draw_vbo_from_xfb(e.pipe, NULL, 0, &indirect);
   agx_draw_vbo_from_xfb(e.pipe, &info, 0, NULL);
   agx_draw_vbo_from_xfb(e.pipe, &info, 0, &indirect);

   struct pipe_resource *rsrc = pipe_buffer_create(
      e.screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 64);
   CHECK(rsrc);
   struct pipe_stream_output_target *tgt =
      e.pipe->create_stream_output_target(e.pipe, rsrc, 0, 64);
   CHECK(tgt);
   struct agx_streamout_target *atgt = agx_so_target(tgt);
   struct pipe_resource *saved_offset = atgt->offset;
   atgt->offset = NULL;
   indirect.count_from_stream_output = tgt;
   agx_draw_vbo_from_xfb(e.pipe, &info, 0, &indirect);
   atgt->offset = saved_offset;

   pipe_so_target_reference(&tgt, NULL);
   pipe_resource_reference(&rsrc, NULL);
   env_destroy(&e);
}

static void
check_so_prims_direct_precond(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.start = 0, .count = 6};

   /* Missing query / active GS / NULL arguments must return cleanly instead of
    * aborting or crashing. */
   agx_primitives_update_direct(e.ctx, &info, &draw);
   agx_primitives_update_direct(NULL, &info, &draw);
   agx_primitives_update_direct(e.ctx, NULL, &draw);
   agx_primitives_update_direct(e.ctx, &info, NULL);

   struct pipe_query *q =
      e.pipe->create_query(e.pipe, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(q);
   CHECK(e.pipe->begin_query(e.pipe, q));
   e.ctx->active_queries = true;

   struct agx_uncompiled_shader dummy_gs = {0};
   e.ctx->stage[MESA_SHADER_GEOMETRY].shader = &dummy_gs;
   agx_primitives_update_direct(e.ctx, &info, &draw);
   e.ctx->stage[MESA_SHADER_GEOMETRY].shader = NULL;

   CHECK(e.pipe->end_query(e.pipe, q));
   union pipe_query_result res = {0};
   CHECK(e.pipe->get_query_result(e.pipe, q, true, &res));
   CHECK(res.u64 == 0);

   e.pipe->destroy_query(e.pipe, q);
   env_destroy(&e);
}

static void
check_so_prims_direct_mode(void)
{
   struct test_env e;
   env_init(&e);

   struct pipe_query *q =
      e.pipe->create_query(e.pipe, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(q);
   CHECK(e.pipe->begin_query(e.pipe, q));
   e.ctx->active_queries = true;

   struct pipe_draw_start_count_bias draw = {.start = 0, .count = 6};

   /* Invalid signed-enum primitive modes must not hit UNREACHABLE(). */
   struct pipe_draw_info bad_hi = {.mode = MESA_PRIM_COUNT, .instance_count = 1};
   struct pipe_draw_info bad_neg = {
      .mode = (enum mesa_prim)-1, .instance_count = 1};
   agx_primitives_update_direct(e.ctx, &bad_hi, &draw);
   agx_primitives_update_direct(e.ctx, &bad_neg, &draw);

   /* Valid draws still count primitives accurately (6 verts * 3 inst = 6 tris;
    * 8 verts * 2 inst = 4 quads = 8 decomposed triangles). */
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 3,
   };
   draw.count = 6;
   agx_primitives_update_direct(e.ctx, &info, &draw);

   info.mode = MESA_PRIM_QUADS;
   info.instance_count = 2;
   draw.count = 8;
   agx_primitives_update_direct(e.ctx, &info, &draw);

   /* High vertex counts (> INT_MAX) must not sign-convert negative in int. */
   info.mode = MESA_PRIM_LINES;
   info.instance_count = 1;
   draw.count = 0x80000002u;
   agx_primitives_update_direct(e.ctx, &info, &draw);

   CHECK(e.pipe->end_query(e.pipe, q));
   union pipe_query_result res = {0};
   CHECK(e.pipe->get_query_result(e.pipe, q, true, &res));
   CHECK(res.u64 == 14ull + 0x40000001ull);

   e.pipe->destroy_query(e.pipe, q);
   env_destroy(&e);
}

int
main(int argc, char **argv)
{
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip);

   if (argc > 1) {
      if (strcmp(argv[1], "--check-null-rast") == 0) {
         check_null_rast();
      } else if (strcmp(argv[1], "--check-null-index-buffer") == 0) {
         check_null_index_buffer();
      } else if (strcmp(argv[1], "--check-null-so-target") == 0) {
         check_null_so_target();
      } else if (strcmp(argv[1], "--check-cb-oob-clamp") == 0) {
         check_cb_oob_clamp();
      } else if (strcmp(argv[1], "--check-dangling-vs-and-vb-ref") == 0) {
         check_dangling_vs_and_vb_ref();
      } else if (strcmp(argv[1], "--check-failed-map-preserves-so") == 0) {
         check_failed_map_preserves_so();
      } else if (strcmp(argv[1], "--check-bounds-and-zero-alloc") == 0) {
         check_bounds_and_zero_alloc();
      } else if (strcmp(argv[1], "--check-so-target-bounds") == 0) {
         check_so_target_bounds();
      } else if (strcmp(argv[1], "--check-so-set-targets-null") == 0) {
         check_so_set_targets_null();
      } else if (strcmp(argv[1], "--check-so-create-destroy-null") == 0) {
         check_so_create_destroy_null();
      } else if (strcmp(argv[1], "--check-so-batch-addr-empty-oob") == 0) {
         check_so_batch_addr_empty_oob();
      } else if (strcmp(argv[1], "--check-so-batch-addr-null") == 0) {
         check_so_batch_addr_null();
      } else if (strcmp(argv[1], "--check-so-draw-auto-null") == 0) {
         check_so_draw_auto_null();
      } else if (strcmp(argv[1], "--check-so-prims-direct-precond") == 0) {
         check_so_prims_direct_precond();
      } else if (strcmp(argv[1], "--check-so-prims-direct-mode") == 0) {
         check_so_prims_direct_mode();
      } else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         return 2;
      }
      printf("%s: PASS %s\n", chip, argv[1]);
      return 0;
   }

   test_positive_capture_and_zero_elem();
   check_null_rast();
   check_null_index_buffer();
   check_null_so_target();
   check_cb_oob_clamp();
   check_dangling_vs_and_vb_ref();
   check_failed_map_preserves_so();
   check_bounds_and_zero_alloc();
   check_so_target_bounds();
   check_so_set_targets_null();
   check_so_create_destroy_null();
   check_so_batch_addr_empty_oob();
   check_so_batch_addr_null();
   check_so_draw_auto_null();
   check_so_prims_direct_precond();
   check_so_prims_direct_mode();

   printf("%s: M5 CPU transform feedback ok\n", chip);
   return 0;
}
