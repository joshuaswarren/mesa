/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Under the no-op DRM shim with the M5 kernel's submission checks
 * (ASAHI_SHIM_M5_EXPECT_VALID=1): when transform feedback runs through a
 * passthrough geometry shader on M5 (because the vertex shader writes an SSBO,
 * so agx_xfb_cpu_draw() does not apply and agx_swtnl_draw() handles the stage
 * on the CPU), the passthrough GS must retain pipe_stream_output_info so the
 * draw module captures the transform feedback buffer alongside the SSBO
 * writes, and the inner flat-shaded render must compile and validate cleanly.
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "draw/draw_context.h"
#include "draw/draw_private.h"
#include "draw/draw_vbuf.h"
#include "tgsi/tgsi_exec.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/blob.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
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

static void *
create_vs_ssbo_xfb(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl xfb + ssbo VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *in_col = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_color");
   in_col->data.location = VERT_ATTRIB_GENERIC1;
   in_col->data.driver_location = 1;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 32;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   nir_variable *out_col = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
   out_col->data.location = VARYING_SLOT_VAR0;
   out_col->data.driver_location = 1;
   out_col->data.interpolation = INTERP_MODE_FLAT;
   out_col->data.explicit_xfb_buffer = 1;
   out_col->data.xfb.buffer = 0;
   out_col->data.xfb.stride = 32;
   out_col->data.explicit_offset = 1;
   out_col->data.offset = 16;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_def *col = nir_load_var(&b, in_col);
   nir_store_var(&b, out_pos, pos, 0xf);
   nir_store_var(&b, out_col, col, 0xf);

   b.shader->info.num_ssbos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *base = nir_imul_imm(&b, vid, 32);
   nir_store_ssbo(&b, pos, nir_imm_int(&b, 0), base,
                  .write_mask = 0xf, .align_mul = 16);
   nir_store_ssbo(&b, col, nir_imm_int(&b, 0), nir_iadd_imm(&b, base, 16),
                  .write_mask = 0xf, .align_mul = 16);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 8;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 2,
         .stride = {8, 0, 0, 0},
         .output = {
            {
               .register_index = 0,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
            {
               .register_index = 1,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 4,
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
create_fs_flat(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "m5 flat FS");

   nir_variable *in_col = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "color");
   in_col->data.location = VARYING_SLOT_VAR0;
   in_col->data.driver_location = 0;
   in_col->data.interpolation = INTERP_MODE_FLAT;

   nir_variable *out_col = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "g_color");
   out_col->data.location = FRAG_RESULT_DATA0;
   out_col->data.driver_location = 0;

   nir_store_var(&b, out_col, nir_load_var(&b, in_col), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void *
create_fs_const(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "m5 const FS");

   nir_variable *out_col = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "g_color");
   out_col->data.location = FRAG_RESULT_DATA0;
   out_col->data.driver_location = 0;

   nir_store_var(&b, out_col, nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void *
create_vs_clip8_viewport_ssbo_xfb(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl clip8 + viewport VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_variable *out_clip = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_float_type(), 8, 0), "gl_ClipDistance");
   out_clip->data.location = VARYING_SLOT_CLIP_DIST0;
   out_clip->data.driver_location = 1;
   out_clip->data.compact = 1;
   out_clip->data.explicit_xfb_buffer = 1;
   out_clip->data.xfb.buffer = 0;
   out_clip->data.xfb.stride = 36;
   out_clip->data.explicit_offset = 1;
   out_clip->data.offset = 0;

   nir_variable *out_vp = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_int_type(), "gl_ViewportIndex");
   out_vp->data.location = VARYING_SLOT_VIEWPORT;
   out_vp->data.driver_location = 3;
   out_vp->data.interpolation = INTERP_MODE_FLAT;
   out_vp->data.explicit_xfb_buffer = 1;
   out_vp->data.xfb.buffer = 0;
   out_vp->data.xfb.stride = 36;
   out_vp->data.explicit_offset = 1;
   out_vp->data.offset = 32;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_var(&b, out_pos, pos, 0xf);
   for (unsigned i = 0; i < 8; ++i) {
      nir_deref_instr *elem =
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, out_clip), i);
      nir_store_deref(&b, elem, nir_imm_float(&b, (float)(i + 1)), 0x1);
   }
   nir_store_var(&b, out_vp, nir_imm_int(&b, 7), 0x1);

   b.shader->info.num_ssbos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_store_ssbo(&b, pos, nir_imm_int(&b, 0), nir_imul_imm(&b, vid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 9;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 3,
         .stride = {9, 0, 0, 0},
         .output = {
            {
               .register_index = 1,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
            {
               .register_index = 2,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 4,
               .stream = 0,
            },
            {
               .register_index = 3,
               .start_component = 0,
               .num_components = 1,
               .output_buffer = 0,
               .dst_offset = 8,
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
create_vs_layer_user_ssbo_xfb(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl layer + var0 VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_variable *out_layer = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_int_type(), "gl_Layer");
   out_layer->data.location = VARYING_SLOT_LAYER;
   out_layer->data.driver_location = 1;
   out_layer->data.interpolation = INTERP_MODE_FLAT;
   out_layer->data.explicit_xfb_buffer = 1;
   out_layer->data.xfb.buffer = 0;
   out_layer->data.xfb.stride = 20;
   out_layer->data.explicit_offset = 1;
   out_layer->data.offset = 0;

   nir_variable *out_user = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "user_val");
   out_user->data.location = VARYING_SLOT_VAR0;
   out_user->data.driver_location = 2;
   out_user->data.interpolation = INTERP_MODE_FLAT;
   out_user->data.explicit_xfb_buffer = 1;
   out_user->data.xfb.buffer = 0;
   out_user->data.xfb.stride = 20;
   out_user->data.explicit_offset = 1;
   out_user->data.offset = 4;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_var(&b, out_pos, pos, 0xf);
   nir_store_var(&b, out_layer, nir_imm_int(&b, 5), 0x1);
   nir_store_var(&b, out_user,
                 nir_imm_vec4(&b, 11.0f, 22.0f, 33.0f, 44.0f), 0xf);

   b.shader->info.num_ssbos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_store_ssbo(&b, pos, nir_imm_int(&b, 0), nir_imul_imm(&b, vid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 5;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 2,
         .stride = {5, 0, 0, 0},
         .output = {
            {
               .register_index = 1,
               .start_component = 0,
               .num_components = 1,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
            {
               .register_index = 2,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 1,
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
create_vs_layer_clip_simple_xfb(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 simple layer + clip0 VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_variable *out_layer = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_int_type(), "gl_Layer");
   out_layer->data.location = VARYING_SLOT_LAYER;
   out_layer->data.driver_location = 1;
   out_layer->data.interpolation = INTERP_MODE_FLAT;
   out_layer->data.explicit_xfb_buffer = 1;
   out_layer->data.xfb.buffer = 0;
   out_layer->data.xfb.stride = 8;
   out_layer->data.explicit_offset = 1;
   out_layer->data.offset = 0;

   nir_variable *out_clip = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_float_type(), 1, 0), "gl_ClipDistance");
   out_clip->data.location = VARYING_SLOT_CLIP_DIST0;
   out_clip->data.driver_location = 2;
   out_clip->data.compact = 1;
   out_clip->data.explicit_xfb_buffer = 1;
   out_clip->data.xfb.buffer = 0;
   out_clip->data.xfb.stride = 8;
   out_clip->data.explicit_offset = 1;
   out_clip->data.offset = 4;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_var(&b, out_pos, pos, 0xf);
   nir_store_var(&b, out_layer, nir_imm_int(&b, 3), 0x1);
   nir_deref_instr *clip0 =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, out_clip), 0);
   nir_store_deref(&b, clip0, nir_imm_float(&b, -1.0f), 0x1);

   b.shader->info.clip_distance_array_size = 1;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 2;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 2,
         .stride = {2, 0, 0, 0},
         .output = {
            {
               .register_index = 1,
               .start_component = 0,
               .num_components = 1,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
            {
               .register_index = 2,
               .start_component = 0,
               .num_components = 1,
               .output_buffer = 0,
               .dst_offset = 1,
               .stream = 0,
            },
         },
      },
   };

   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static struct {
   void (*orig_draw_vbo)(struct pipe_context *, const struct pipe_draw_info *,
                         unsigned, const struct pipe_draw_indirect_info *,
                         const struct pipe_draw_start_count_bias *, unsigned);
   struct pipe_resource *ssbo;
   struct pipe_stream_output_target *so;
   const void *expected;
   size_t size;
   unsigned inner_calls;
   bool saw_vs_writes;
   uint32_t saw_so_offset;
} swtnl_order_probe;

static void
probe_inner_draw_vbo(struct pipe_context *pipe,
                     const struct pipe_draw_info *info, unsigned drawid_offset,
                     const struct pipe_draw_indirect_info *indirect,
                     const struct pipe_draw_start_count_bias *draws,
                     unsigned num_draws)
{
   struct agx_context *ctx = agx_context(pipe);
   if (ctx->swtnl_inner) {
      swtnl_order_probe.inner_calls++;
      uint32_t *ssbo_bo = agx_bo_map(agx_resource(swtnl_order_probe.ssbo)->bo);
      CHECK(ssbo_bo != NULL);
      swtnl_order_probe.saw_vs_writes =
         memcmp(ssbo_bo, swtnl_order_probe.expected, swtnl_order_probe.size) ==
         0;
      const uint32_t *off_bo = agx_bo_map(
         agx_resource(agx_so_target(swtnl_order_probe.so)->offset)->bo);
      CHECK(off_bo != NULL);
      swtnl_order_probe.saw_so_offset = *off_bo;
      /* Simulate a fragment-stage SSBO write to verify no late shadow
       * writeback runs after agx_swtnl_flush(). */
      ssbo_bo[0] = 0xdeadbeefu;
   }
   swtnl_order_probe.orig_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                                   num_draws);
}

static struct {
   void (*orig_draw_vbo)(struct pipe_context *, const struct pipe_draw_info *,
                         unsigned, const struct pipe_draw_indirect_info *,
                         const struct pipe_draw_start_count_bias *, unsigned);
   unsigned resolved_calls;
   unsigned last_count;
} draw_auto_probe;

static void
probe_draw_auto_vbo(struct pipe_context *pipe,
                    const struct pipe_draw_info *info, unsigned drawid_offset,
                    const struct pipe_draw_indirect_info *indirect,
                    const struct pipe_draw_start_count_bias *draws,
                    unsigned num_draws)
{
   if (!indirect && draws && num_draws == 1) {
      draw_auto_probe.resolved_calls++;
      draw_auto_probe.last_count = draws[0].count;
   }
   draw_auto_probe.orig_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                                 num_draws);
}

static unsigned
run_draw_auto_count(struct pipe_context *pipe,
                    struct pipe_stream_output_target *so)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_indirect_info indirect = {
      .count_from_stream_output = so,
   };
   struct pipe_draw_start_count_bias empty = {0};

   memset(&draw_auto_probe, 0, sizeof(draw_auto_probe));
   draw_auto_probe.orig_draw_vbo = pipe->draw_vbo;
   pipe->draw_vbo = probe_draw_auto_vbo;
   pipe->draw_vbo(pipe, &info, 0, &indirect, &empty, 1);
   pipe->draw_vbo = draw_auto_probe.orig_draw_vbo;
   pipe->flush(pipe, NULL, 0);
   CHECK(draw_auto_probe.resolved_calls == 1);
   return draw_auto_probe.last_count;
}

static void *
create_vs_many_varyings(struct pipe_context *pipe, unsigned nr_vars)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl many varyings VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_var(&b, out_pos, pos, 0xf);

   for (unsigned i = 0; i < nr_vars; ++i) {
      char name[16];
      snprintf(name, sizeof(name), "v%u", i);
      nir_variable *out_v = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vec4_type(), name);
      out_v->data.location = VARYING_SLOT_VAR0 + i;
      out_v->data.driver_location = i + 1;
      out_v->data.interpolation = INTERP_MODE_FLAT;
      nir_store_var(&b, out_v,
                    nir_imm_vec4(&b, (float)i, 1.0f, 2.0f, 3.0f), 0xf);
   }

   b.shader->info.num_ssbos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_store_ssbo(&b, pos, nir_imm_int(&b, 0), nir_imul_imm(&b, vid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void *
create_fs_many_varyings(struct pipe_context *pipe, unsigned nr_vars)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "m5 swtnl many varyings FS");

   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < nr_vars; ++i) {
      char name[16];
      snprintf(name, sizeof(name), "v%u", i);
      nir_variable *in_v = nir_variable_create(
         b.shader, nir_var_shader_in, glsl_vec4_type(), name);
      in_v->data.location = VARYING_SLOT_VAR0 + i;
      in_v->data.driver_location = i;
      in_v->data.interpolation = INTERP_MODE_FLAT;
      acc = nir_fadd(&b, acc, nir_load_var(&b, in_v));
   }

   nir_variable *out_col = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "g_color");
   out_col->data.location = FRAG_RESULT_DATA0;
   out_col->data.driver_location = 0;
   nir_store_var(&b, out_col, acc, 0xf);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pipe->create_fs_state(pipe, &state);
   CHECK(fs);
   return fs;
}

static void *
create_vs_strip16_vec(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl strip16 vec + bcsel VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_store_var(&b, out_pos, pos, 0xf);

   nir_def *hx = nir_f2f16(&b, nir_channel(&b, pos, 0));
   nir_def *hy = nir_f2f16(&b, nir_channel(&b, pos, 1));
   nir_def *hvec = nir_vec2(&b, hx, hy);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *cond = nir_ieq_imm(&b, vid, 0);
   nir_def *hconst = nir_imm_float16(&b, 1.0f);
   nir_def *hsel = nir_bcsel(&b, cond, hx, hconst);
   /* Two uses of hsel prevent nir_opt_algebraic from pushing f2f32 through
    * bcsel before agx_swtnl_strip_16bit() runs. */
   nir_def *sel_f = nir_f2f32(&b, hsel);
   nir_def *sel_i = nir_f2i32(&b, hsel);
   /* Live 16-bit nir_vec2 use (packed via bitcast/store) reaches
    * agx_swtnl_strip_16bit() directly. */
   nir_def *packed = nir_pack_32_2x16(&b, hvec);
   nir_def *out = nir_vec4(&b, sel_f, nir_i2f32(&b, sel_i), packed,
                           nir_channel(&b, pos, 1));

   b.shader->info.num_ssbos = 1;
   nir_store_ssbo(&b, out, nir_imm_int(&b, 0), nir_imul_imm(&b, vid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void *
create_vs_tex_sample(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl tex sample VS");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "g_position");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_def *pos = nir_load_var(&b, in_pos);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec3(&b, 0.5f, 0.5f, 0.0f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_var(&b, out_pos, pos, 0xf);
   b.shader->info.num_ssbos = 1;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_store_ssbo(&b, &tex->def, nir_imm_int(&b, 0), nir_imul_imm(&b, vid, 16),
                  .write_mask = 0xf, .align_mul = 16);

   BITSET_SET(b.shader->info.textures_used, 0);
   BITSET_SET(b.shader->info.samplers_used, 0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

static void
check_swtnl_many_varyings(struct pipe_context *pipe,
                          struct pipe_resource *ssbo_buf,
                          void *orig_vs, void *orig_fs, unsigned nr_vars)
{
   struct agx_context *ctx = agx_context(pipe);
   void *vs_many = create_vs_many_varyings(pipe, nr_vars);
   void *fs_many = create_fs_many_varyings(pipe, nr_vars);
   pipe->bind_vs_state(pipe, vs_many);
   pipe->bind_fs_state(pipe, fs_many);

   float zeros[3 * 4] = {0};
   pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_shader_wait_ready(fs_many);
   agx_swtnl_draw(ctx, &info, &range);
   pipe->flush(pipe, NULL, 0);

   if (nr_vars == 18) {
      /* Verify the cached passthrough VS assigned valid vertex attribute
       * locations (< VERT_ATTRIB_EDGEFLAG) rather than overflowing past
       * VERT_ATTRIB_GENERIC0 + 16. */
      CHECK(ctx->swtnl_vs != NULL);
      bool saw_18 = false;
      hash_table_foreach(&ctx->swtnl_vs->table, entry) {
         struct agx_uncompiled_shader *pt_vs = entry->data;
         CHECK(pt_vs != NULL);
         agx_shader_wait_ready(pt_vs);
         struct blob_reader reader;
         blob_reader_init(&reader, pt_vs->early_serialized_nir.data,
                          pt_vs->early_serialized_nir.size);
         nir_shader *pt_nir = nir_deserialize(NULL, &agx_nir_options, &reader);
         CHECK(pt_nir != NULL);
         CHECK((pt_nir->info.inputs_read &
                ~BITFIELD64_MASK(VERT_ATTRIB_EDGEFLAG)) == 0);
         if (util_bitcount64(pt_nir->info.inputs_read) == nr_vars + 1)
            saw_18 = true;
         ralloc_free(pt_nir);
      }
      CHECK(saw_18);
   }

   float out_pos[3 * 4] = {0};
   pipe_buffer_read(pipe, ssbo_buf, 0, sizeof(out_pos), out_pos);
   CHECK(out_pos[0] == -1.0f && out_pos[4] == 3.0f && out_pos[9] == 3.0f);

   pipe->bind_vs_state(pipe, orig_vs);
   pipe->bind_fs_state(pipe, orig_fs);
   pipe->delete_vs_state(pipe, vs_many);
   pipe->delete_fs_state(pipe, fs_many);
}

static void
check_swtnl_strip16_vec(struct pipe_context *pipe,
                        struct pipe_resource *ssbo_buf,
                        void *orig_vs, void *orig_fs)
{
   struct agx_context *ctx = agx_context(pipe);
   void *vs16 = create_vs_strip16_vec(pipe);
   void *fs_const = create_fs_const(pipe);
   pipe->bind_vs_state(pipe, vs16);
   pipe->bind_fs_state(pipe, fs_const);

   float zeros[3 * 4] = {0};
   pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_swtnl_draw(ctx, &info, &range);
   pipe->flush(pipe, NULL, 0);

   float out_f[3 * 4] = {0};
   pipe_buffer_read(pipe, ssbo_buf, 0, sizeof(out_f), out_f);
   /* v0 selects hx = -1.0; v1/v2 select hconst = 1.0. */
   CHECK(out_f[0] == -1.0f && out_f[1] == -1.0f);
   CHECK(out_f[4] == 1.0f && out_f[5] == 1.0f);
   CHECK(out_f[8] == 1.0f && out_f[9] == 1.0f);

   /* Also exercise agx_swtnl_lower_for_draw() directly on a live 16-bit
    * nir_vec2 (stored as 16-bit vec2 SSBO) so strip16_src() must preserve
    * per-source component counts for nir_vec* instead of aborting. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl strip16 nir_vec2");
      nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
      nir_def *hx = nir_f2f16(&b, vid);
      nir_def *hy = nir_f2f16(&b, nir_fadd_imm(&b, vid, 1.0f));
      nir_def *hvec = nir_vec2(&b, hx, hy);
      nir_store_ssbo(&b, hvec, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                     .write_mask = 0x3, .align_mul = 4);
      nir_validate_shader(b.shader, "before strip16 nir_vec2");
      agx_swtnl_lower_for_draw(b.shader);
      nir_validate_shader(b.shader, "after strip16 nir_vec2");
      ralloc_free(b.shader);
   }

   pipe->bind_vs_state(pipe, orig_vs);
   pipe->bind_fs_state(pipe, orig_fs);
   pipe->delete_vs_state(pipe, vs16);
   pipe->delete_fs_state(pipe, fs_const);
}

static void
check_swtnl_null_rast_and_velems(struct pipe_context *pipe,
                                 void *orig_rast, void *orig_velems)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* NULL rasterizer state must not SIGSEGV. */
   pipe->bind_rasterizer_state(pipe, NULL);
   agx_swtnl_draw(ctx, &info, &range);
   pipe->bind_rasterizer_state(pipe, orig_rast);

   /* NULL vertex elements state must not SIGSEGV. */
   pipe->bind_vertex_elements_state(pipe, NULL);
   agx_swtnl_draw(ctx, &info, &range);
   pipe->bind_vertex_elements_state(pipe, orig_velems);
   pipe->flush(pipe, NULL, 0);
}

static void
check_swtnl_null_index_resource(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
      .has_user_indices = false,
      .index.resource = NULL,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};
   agx_swtnl_draw(ctx, &info, &range);
   pipe->flush(pipe, NULL, 0);
}

static void
check_swtnl_bad_tex_view(struct pipe_context *pipe, struct pipe_screen *screen,
                         void *orig_vs, void *orig_fs)
{
   struct agx_context *ctx = agx_context(pipe);
   void *vs_tex = create_vs_tex_sample(pipe);
   void *fs_const = create_fs_const(pipe);
   pipe->bind_vs_state(pipe, vs_tex);
   pipe->bind_fs_state(pipe, fs_const);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D_ARRAY,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 2,
      .last_level = 0,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);

   struct pipe_sampler_state samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
   };
   void *samp_state = pipe->create_sampler_state(pipe, &samp);
   CHECK(samp_state);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1, &samp_state);

   struct pipe_sampler_view sv_tmpl;
   u_sampler_view_default_template(&sv_tmpl, tex, tex->format);
   struct pipe_sampler_view *sv =
      pipe->create_sampler_view(pipe, tex, &sv_tmpl);
   CHECK(sv);
   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 1, 0, &sv);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* Case A: inverted array layer range (first_layer > last_layer) underflows
    * unsigned layers count without bounds validation. */
   sv->u.tex.first_layer = 2;
   sv->u.tex.last_layer = 0;
   agx_swtnl_draw(ctx, &info, &range);

   /* Case B: out-of-range last_level >= PIPE_MAX_TEXTURE_LEVELS overflows
    * stack mip_offsets/row_stride/img_stride arrays without validation. */
   sv->u.tex.first_layer = 0;
   sv->u.tex.last_layer = 1;
   sv->u.tex.last_level = 64;
   agx_swtnl_draw(ctx, &info, &range);

   /* Restore valid bounds before releasing view. */
   sv->u.tex.last_level = 0;
   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 0, 1, NULL);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1,
                             (void *[]){NULL});
   pipe_sampler_view_reference(&sv, NULL);
   pipe->delete_sampler_state(pipe, samp_state);
   pipe_resource_reference(&tex, NULL);
   pipe->flush(pipe, NULL, 0);

   pipe->bind_vs_state(pipe, orig_vs);
   pipe->bind_fs_state(pipe, orig_fs);
   pipe->delete_vs_state(pipe, vs_tex);
   pipe->delete_fs_state(pipe, fs_const);
}

/* Negative control 1: agx_swtnl_draw() must unbind its stack-allocated
 * rasterizer, shaders, vertex buffers, and indexes on teardown, and
 * agx_swtnl_delete_shader() must unbind any shader still bound in swtnl_draw. */
static void
check_swtnl_dangling_draw_state(struct pipe_context *pipe, void *orig_vs)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   agx_swtnl_draw(ctx, &info, &range);
   CHECK(ctx->swtnl_draw != NULL);
   CHECK(ctx->swtnl_draw->rasterizer == NULL);
   CHECK(ctx->swtnl_draw->vs.vertex_shader == NULL);
   CHECK(ctx->swtnl_draw->tcs.tess_ctrl_shader == NULL);
   CHECK(ctx->swtnl_draw->tes.tess_eval_shader == NULL);
   CHECK(ctx->swtnl_draw->gs.geometry_shader == NULL);
   CHECK(ctx->swtnl_draw->pt.nr_vertex_buffers == 0);

   /* Also verify agx_swtnl_delete_shader() unbinds a still-bound shader. */
   void *tmp_vs = create_vs_ssbo_xfb(pipe);
   pipe->bind_vs_state(pipe, tmp_vs);
   agx_swtnl_draw(ctx, &info, &range);
   struct agx_uncompiled_shader *tmp_so = tmp_vs;
   CHECK(tmp_so->swtnl_shader != NULL);
   draw_bind_vertex_shader(ctx->swtnl_draw, tmp_so->swtnl_shader);
   CHECK(ctx->swtnl_draw->vs.vertex_shader == tmp_so->swtnl_shader);
   agx_swtnl_delete_shader(ctx, tmp_so);
   CHECK(ctx->swtnl_draw->vs.vertex_shader == NULL);
   CHECK(tmp_so->swtnl_shader == NULL);

   pipe->bind_vs_state(pipe, orig_vs);
   pipe->delete_vs_state(pipe, tmp_vs);
   pipe->flush(pipe, NULL, 0);
}

/* Negative control 2: SSBO bindings with buffer_offset + buffer_size past
 * buffer->width0 must be clamped via agx_buffer_range_in_resource(), not
 * copied past the end of the mapped BO. */
static void
check_swtnl_ssbo_clamp(struct pipe_context *pipe,
                       struct pipe_resource *ssbo_buf)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_stage *st = &ctx->stage[MESA_SHADER_VERTEX];
   struct pipe_shader_buffer saved = st->ssbo[0];
   uint32_t saved_mask = st->ssbo_mask;

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* Case A: offset == width0 with huge 64 MiB size -> 0 bytes in range. */
   st->ssbo[0].buffer = ssbo_buf;
   st->ssbo[0].buffer_offset = ssbo_buf->width0;
   st->ssbo[0].buffer_size = 64u * 1024u * 1024u;
   st->ssbo_mask = 0x1u;
   agx_swtnl_draw(ctx, &info, &range);

   /* Case B: partial tail (offset = width0 - 32, size = 64 MiB) -> clamped to 32 B. */
   st->ssbo[0].buffer_offset = ssbo_buf->width0 - 32u;
   st->ssbo[0].buffer_size = 64u * 1024u * 1024u;
   agx_swtnl_draw(ctx, &info, &range);

   st->ssbo[0] = saved;
   st->ssbo_mask = saved_mask;
   pipe->flush(pipe, NULL, 0);
}

/* Negative control 3: streamout targets in agx_swtnl_draw() must guard NULL
 * atgt->offset, clamp buffer_size to resource bounds, and avoid clobbering
 * atgt->stride when a draw is skipped due to a mapping failure. */
static void
check_swtnl_so_bounds_and_offset(struct pipe_context *pipe,
                                 struct pipe_screen *screen)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   struct pipe_resource *buf0 = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 96);
   CHECK(buf0);
   uint8_t fill[96];
   memset(fill, 0xa5, sizeof(fill));
   pipe_buffer_write(pipe, buf0, 0, sizeof(fill), fill);

   struct pipe_stream_output_target *so0 =
      pipe->create_stream_output_target(pipe, buf0, 0, 96);
   struct pipe_stream_output_target *so1 =
      pipe->create_stream_output_target(pipe, buf0, 0, 96);
   CHECK(so0 && so1);

   /* Case A: NULL atgt->offset must not SIGSEGV in pipe_buffer_read(). */
   struct pipe_resource *saved_offset = agx_so_target(so0)->offset;
   agx_so_target(so0)->offset = NULL;
   uint32_t zero = 0;
   pipe->set_stream_output_targets(pipe, 1, &so0, &zero, MESA_PRIM_TRIANGLES);
   agx_swtnl_draw(ctx, &info, &range);
   agx_so_target(so0)->offset = saved_offset;

   /* Case B: target 1 lacks a buffer (draw skipped) -> target 0's stride must
    * not be overwritten. */
   agx_so_target(so0)->stride = 0x1234u;
   struct pipe_resource *saved_buf1 = so1->buffer;
   so1->buffer = NULL;
   struct pipe_stream_output_target *pair[2] = {so0, so1};
   uint32_t offs[2] = {0, 0};
   pipe->set_stream_output_targets(pipe, 2, pair, offs, MESA_PRIM_TRIANGLES);
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(agx_so_target(so0)->stride == 0x1234u);
   so1->buffer = saved_buf1;

   /* Case C: unclamped buffer_offset=64, buffer_size=96 on a 96-byte buffer
    * leaves only 32 bytes in range (too small for a 3-vertex 96-byte triangle);
    * draw must clamp and write 0 bytes instead of writing 64 B past end. */
   pipe_buffer_write(pipe, buf0, 0, sizeof(fill), fill);
   so0->buffer_offset = 64;
   so0->buffer_size = 96;
   pipe->set_stream_output_targets(pipe, 1, &so0, &zero, MESA_PRIM_TRIANGLES);
   agx_swtnl_draw(ctx, &info, &range);

   uint32_t off_after = 0xdeadbeefu;
   pipe_buffer_read(pipe, agx_so_target(so0)->offset, 0, 4, &off_after);
   CHECK(off_after == 0);
   uint8_t after[96] = {0};
   pipe_buffer_read(pipe, buf0, 0, sizeof(after), after);
   CHECK(memcmp(after, fill, sizeof(fill)) == 0);

   pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&so0, NULL);
   pipe_so_target_reference(&so1, NULL);
   pipe_resource_reference(&buf0, NULL);
   pipe->flush(pipe, NULL, 0);
}

/* Negative control 4: invalid index_size (not 1/2/4) must fail closed instead
 * of aborting inside Gallium draw. */
static void
check_swtnl_bad_index_size(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   const uint32_t idx[3] = {0, 1, 2};
   struct pipe_draw_info bad_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .index_size = 3,
      .has_user_indices = true,
      .index.user = idx,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   agx_swtnl_draw(ctx, &bad_info, &range);
   pipe->flush(pipe, NULL, 0);
}

/* Negative control 5: NULL arguments to public agx_swtnl_* entry points must
 * fail closed cleanly without dereferencing NULL. */
static void
check_swtnl_null_guards(struct pipe_context *pipe, void *vs)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   CHECK(!agx_swtnl_applies(NULL));
   agx_swtnl_destroy(NULL);
   agx_swtnl_delete_shader(NULL, vs);
   agx_swtnl_delete_shader(ctx, NULL);
   agx_swtnl_draw(NULL, &info, &range);
   agx_swtnl_draw(ctx, NULL, &range);
   agx_swtnl_draw(ctx, &info, NULL);
   CHECK(!agx_swtnl_lower_for_draw(NULL));
}

/* Negative + positive control: swtnl_map_texture() must validate view->format
 * before indexing util_format_description() and reject PIPE_BUFFER vs
 * non-buffer target mismatches instead of union-aliasing u.buf / u.tex. */
static void
check_swtnl_tex_format_and_target(struct pipe_context *pipe,
                                  struct pipe_screen *screen,
                                  void *orig_vs, void *orig_fs)
{
   struct agx_context *ctx = agx_context(pipe);
   void *vs_tex = create_vs_tex_sample(pipe);
   void *fs_const = create_fs_const(pipe);
   pipe->bind_vs_state(pipe, vs_tex);
   pipe->bind_fs_state(pipe, fs_const);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4,
      .height0 = 4,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 0,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);

   struct pipe_sampler_state samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
   };
   void *samp_state = pipe->create_sampler_state(pipe, &samp);
   CHECK(samp_state);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1, &samp_state);

   struct pipe_sampler_view sv_tmpl;
   u_sampler_view_default_template(&sv_tmpl, tex, tex->format);
   struct pipe_sampler_view *sv =
      pipe->create_sampler_view(pipe, tex, &sv_tmpl);
   CHECK(sv);
   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 1, 0, &sv);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* Negative control A: out-of-range pipe_format must fail closed without
    * reading past util_format_descriptions[] (OOB / SIGSEGV). */
   pipe->flush(pipe, NULL, 0);
   sv->format = (enum pipe_format)PIPE_FORMAT_COUNT;
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(!ctx->batch || ctx->batch->draws == 0);

   /* Negative control B: PIPE_FORMAT_NONE must fail closed cleanly. */
   sv->format = PIPE_FORMAT_NONE;
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(!ctx->batch || ctx->batch->draws == 0);
   sv->format = PIPE_FORMAT_R8G8B8A8_UNORM;

   /* Negative control C: view->target == PIPE_BUFFER on a 2D texture resource
    * must fail closed instead of union-aliasing u.buf and mapping the 2D
    * texture through pipe_buffer_map_range(). */
   pipe->flush(pipe, NULL, 0);
   sv->target = PIPE_BUFFER;
   sv->u.buf.offset = 0;
   sv->u.buf.size = 64;
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(!ctx->batch || ctx->batch->draws == 0);

   /* Positive control: valid 2D texture view still maps and draws cleanly. */
   sv->target = PIPE_TEXTURE_2D;
   sv->u.tex.first_level = 0;
   sv->u.tex.last_level = 0;
   sv->u.tex.first_layer = 0;
   sv->u.tex.last_layer = 0;
   agx_swtnl_draw(ctx, &info, &range);
   CHECK(ctx->batch && ctx->batch->draws == 1);

   pipe->set_sampler_views(pipe, MESA_SHADER_VERTEX, 0, 0, 1, NULL);
   pipe->bind_sampler_states(pipe, MESA_SHADER_VERTEX, 0, 1,
                             (void *[]){NULL});
   pipe_sampler_view_reference(&sv, NULL);
   pipe->delete_sampler_state(pipe, samp_state);
   pipe_resource_reference(&tex, NULL);
   pipe->flush(pipe, NULL, 0);

   pipe->bind_vs_state(pipe, orig_vs);
   pipe->bind_fs_state(pipe, orig_fs);
   pipe->delete_vs_state(pipe, vs_tex);
   pipe->delete_fs_state(pipe, fs_const);
}

static unsigned vbuf_probe_calls;
static void (*vbuf_probe_orig_draw_vbo)(struct pipe_context *,
                                        const struct pipe_draw_info *,
                                        unsigned,
                                        const struct pipe_draw_indirect_info *,
                                        const struct pipe_draw_start_count_bias *,
                                        unsigned);

static void
vbuf_probe_draw_vbo(struct pipe_context *pipe,
                    const struct pipe_draw_info *info,
                    unsigned drawid_offset,
                    const struct pipe_draw_indirect_info *indirect,
                    const struct pipe_draw_start_count_bias *draws,
                    unsigned num_draws)
{
   vbuf_probe_calls++;
   vbuf_probe_orig_draw_vbo(pipe, info, drawid_offset, indirect, draws,
                            num_draws);
}

/* Negative + positive control: swtnl_collect() must reject wrapping
 * start + count ranges, out-of-range vertex indices, and NULL indices in
 * draw_elements(), and handle NULL r->vertices safely on primitive switches. */
static void
check_swtnl_vbuf_wrap_and_nulls(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 3};

   /* Prime ctx->swtnl_render and r->vinfo with one valid draw. */
   agx_swtnl_draw(ctx, &info, &range);
   pipe->flush(pipe, NULL, 0);
   CHECK(ctx->swtnl_render != NULL);

   struct vbuf_render *render = ctx->swtnl_render;
   vbuf_probe_calls = 0;
   vbuf_probe_orig_draw_vbo = pipe->draw_vbo;
   pipe->draw_vbo = vbuf_probe_draw_vbo;

   /* Allocate and unmap 3 vertices of 32 bytes each. */
   CHECK(render->allocate_vertices(render, 32, 3));
   void *vmap = render->map_vertices(render);
   CHECK(vmap != NULL);
   memset(vmap, 0, 32 * 3);
   render->unmap_vertices(render, 0, 2);

   /* Negative control A: wrapping start + count (UINT32_MAX - 1 + 3 wraps to 0)
    * must be rejected without emitting wrapped indices or flushing a draw. */
   render->set_primitive(render, MESA_PRIM_TRIANGLES);
   render->draw_arrays(render, UINT32_MAX - 1u, 3);
   render->set_primitive(render, MESA_PRIM_LINES);
   render->draw_arrays(render, UINT32_MAX - 1u, 2);
   CHECK(vbuf_probe_calls == 0);

   /* Negative control B: draw_elements() with NULL indices must be ignored,
    * not treated as draw_arrays(0, count). */
   render->set_primitive(render, MESA_PRIM_TRIANGLES);
   render->draw_elements(render, NULL, 3);
   render->set_primitive(render, MESA_PRIM_LINES);
   render->draw_arrays(render, 100, 2);
   CHECK(vbuf_probe_calls == 0);

   /* Positive control: valid in-bounds triangles flush cleanly when switching
    * to lines. */
   render->set_primitive(render, MESA_PRIM_TRIANGLES);
   render->draw_arrays(render, 0, 3);
   render->set_primitive(render, MESA_PRIM_LINES);
   render->draw_arrays(render, 0, 2);
   CHECK(vbuf_probe_calls == 1);

   /* Clear accumulated lines cleanly via a normal draw. */
   pipe->draw_vbo = vbuf_probe_orig_draw_vbo;
   agx_swtnl_draw(ctx, &info, &range);
   pipe->flush(pipe, NULL, 0);
}

static void *
create_vs_tgsi_sample_coord_attr(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5 swtnl tgsi sample coord VS");

   nir_variable *in_coord = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "coord");
   in_coord->data.location = VERT_ATTRIB_GENERIC0;
   in_coord->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 16;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   nir_def *coord = nir_load_var(&b, in_coord);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_trim_vector(&b, coord, 2));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_channel(&b, coord, 2));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   b.shader->info.num_textures = 1;
   BITSET_SET(b.shader->info.textures_used, 0);
   nir_store_var(&b, out_pos, &tex->def, 0xf);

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

/* Negative + positive control: non-LLVM TGSI linear texture sampling
 * (swtnl_sample_level / swtnl_tgsi_get_samples) must sanitize non-finite or
 * out-of-int-range coordinates and LODs instead of overflowing (int)floorf()
 * into INT_MIN and producing NaN or out-of-range linear interpolation weights. */
static void
check_swtnl_tgsi_linear_inf_and_nan(struct pipe_screen *screen)
{
   setenv("DRAW_USE_LLVM", "0", 1);
   struct pipe_context *tpipe = screen->context_create(screen, NULL, 0);
   CHECK(tpipe);
   struct agx_context *tctx = agx_context(tpipe);

   void *vs_samp = create_vs_tgsi_sample_coord_attr(tpipe);
   void *fs_const = create_fs_const(tpipe);
   tpipe->bind_vs_state(tpipe, vs_samp);
   tpipe->bind_fs_state(tpipe, fs_const);

   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
      .vertex_buffer_index = 0,
   };
   void *velems = tpipe->create_vertex_elements_state(tpipe, 1, &ve);
   struct pipe_rasterizer_state rast = {
      .rasterizer_discard = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
   };
   void *rast_state = tpipe->create_rasterizer_state(tpipe, &rast);
   CHECK(velems && rast_state);
   tpipe->bind_vertex_elements_state(tpipe, velems);
   tpipe->bind_rasterizer_state(tpipe, rast_state);

   /* 4x1 RGBA8 texture with distinct texels: R = 64/255, 128/255, 192/255, 255/255. */
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 4,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 0,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);
   const uint8_t pixels[4 * 4] = {
      64,  0, 0, 255,
      128, 0, 0, 255,
      192, 0, 0, 255,
      255, 0, 0, 255,
   };
   struct pipe_box box = {.x = 0, .y = 0, .z = 0, .width = 4, .height = 1, .depth = 1};
   tpipe->texture_subdata(tpipe, tex, 0, PIPE_MAP_WRITE, &box, pixels,
                          sizeof(pixels), sizeof(pixels));

   struct pipe_sampler_state samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_LINEAR,
      .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
      .min_mip_filter = PIPE_TEX_MIPFILTER_LINEAR,
      .min_lod = 0.0f,
      .max_lod = 4.0f,
   };
   void *samp_state = tpipe->create_sampler_state(tpipe, &samp);
   CHECK(samp_state);
   tpipe->bind_sampler_states(tpipe, MESA_SHADER_VERTEX, 0, 1, &samp_state);

   struct pipe_sampler_view sv_tmpl;
   u_sampler_view_default_template(&sv_tmpl, tex, tex->format);
   struct pipe_sampler_view *sv =
      tpipe->create_sampler_view(tpipe, tex, &sv_tmpl);
   CHECK(sv);
   tpipe->set_sampler_views(tpipe, MESA_SHADER_VERTEX, 0, 1, 0, &sv);

   /* 4 vertices (drawn as points):
    *   v0: +1e20f (huge positive -> must clamp to right edge 1.0f)
    *   v1: +INFINITY (must clamp to right edge 1.0f, never NaN)
    *   v2: NAN coord + NAN lod (must produce finite result in [0, 1])
    *   v3: 0.5f, 0.5f, 0.0f (positive control: exact midpoint (128+192)/(2*255)) */
   const float coords[4 * 4] = {
      1e20f,     0.5f, 0.0f, 0.0f,
      INFINITY,  0.5f, 0.0f, 0.0f,
      NAN,       NAN,  NAN,  0.0f,
      0.5f,      0.5f, 0.0f, 0.0f,
   };
   struct pipe_resource *vb_rsrc = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(coords));
   struct pipe_resource *xfb = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, sizeof(coords));
   CHECK(vb_rsrc && xfb);
   pipe_buffer_write(tpipe, vb_rsrc, 0, sizeof(coords), coords);
   const float zeros[4 * 4] = {0};
   pipe_buffer_write(tpipe, xfb, 0, sizeof(zeros), zeros);

   struct pipe_vertex_buffer vb = {.buffer.resource = vb_rsrc};
   tpipe->set_vertex_buffers(tpipe, 1, &vb);

   struct pipe_stream_output_target *so =
      tpipe->create_stream_output_target(tpipe, xfb, 0, sizeof(coords));
   CHECK(so);
   uint32_t off = 0;
   tpipe->set_stream_output_targets(tpipe, 1, &so, &off, MESA_PRIM_POINTS);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_POINTS,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 4};
   agx_swtnl_draw(tctx, &info, &range);
   CHECK(tctx->swtnl_draw != NULL && tctx->swtnl_draw->llvm == NULL);
   tpipe->flush(tpipe, NULL, 0);

   float out[4 * 4] = {0};
   pipe_buffer_read(tpipe, xfb, 0, sizeof(out), out);

   /* v0 (+1e20f) and v1 (+Inf) must clamp cleanly to right edge 1.0f. */
   CHECK(isfinite(out[0]) && fabsf(out[0] - 1.0f) < 0.01f);
   CHECK(isfinite(out[4]) && fabsf(out[4] - 1.0f) < 0.01f);
   /* v2 (NaN coord + NaN lod) must remain finite within [0, 1]. */
   CHECK(isfinite(out[8]) && out[8] >= 0.0f && out[8] <= 1.0f);
   /* v3 (0.5f positive control) must interpolate pixels 1 and 2 = 160/255. */
   CHECK(isfinite(out[12]) && fabsf(out[12] - (160.0f / 255.0f)) < 0.01f);

   tpipe->set_stream_output_targets(tpipe, 0, NULL, NULL, MESA_PRIM_POINTS);
   pipe_so_target_reference(&so, NULL);
   tpipe->set_sampler_views(tpipe, MESA_SHADER_VERTEX, 0, 0, 1, NULL);
   tpipe->bind_sampler_states(tpipe, MESA_SHADER_VERTEX, 0, 1, (void *[]){NULL});
   pipe_sampler_view_reference(&sv, NULL);
   tpipe->delete_sampler_state(tpipe, samp_state);
   pipe_resource_reference(&tex, NULL);
   pipe_resource_reference(&vb_rsrc, NULL);
   pipe_resource_reference(&xfb, NULL);
   tpipe->set_vertex_buffers(tpipe, 0, NULL);
   tpipe->bind_vertex_elements_state(tpipe, NULL);
   tpipe->bind_rasterizer_state(tpipe, NULL);
   tpipe->bind_vs_state(tpipe, NULL);
   tpipe->bind_fs_state(tpipe, NULL);
   tpipe->delete_vertex_elements_state(tpipe, velems);
   tpipe->delete_rasterizer_state(tpipe, rast_state);
   tpipe->delete_vs_state(tpipe, vs_samp);
   tpipe->delete_fs_state(tpipe, fs_const);
   tpipe->destroy(tpipe);
   unsetenv("DRAW_USE_LLVM");
}

/* Negative + positive control: an infinite explicit LOD, or a sampler with an
 * infinite max_lod, selects the smallest level like any large LOD; only a NaN
 * LOD falls back to the base level. */
static void
check_swtnl_tgsi_infinite_lod(struct pipe_screen *screen)
{
   setenv("DRAW_USE_LLVM", "0", 1);
   struct pipe_context *tpipe = screen->context_create(screen, NULL, 0);
   CHECK(tpipe);
   struct agx_context *tctx = agx_context(tpipe);

   void *vs_samp = create_vs_tgsi_sample_coord_attr(tpipe);
   void *fs_const = create_fs_const(tpipe);
   tpipe->bind_vs_state(tpipe, vs_samp);
   tpipe->bind_fs_state(tpipe, fs_const);

   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
      .vertex_buffer_index = 0,
   };
   void *velems = tpipe->create_vertex_elements_state(tpipe, 1, &ve);
   struct pipe_rasterizer_state rast = {
      .rasterizer_discard = true,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
   };
   void *rast_state = tpipe->create_rasterizer_state(tpipe, &rast);
   CHECK(velems && rast_state);
   tpipe->bind_vertex_elements_state(tpipe, velems);
   tpipe->bind_rasterizer_state(tpipe, rast_state);

   /* 2x1 RGBA8 texture with two levels: level 0 R = 64/255, level 1 R = 1. */
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 2,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &templ);
   CHECK(tex);
   const uint8_t level0[2 * 4] = {64, 0, 0, 255, 64, 0, 0, 255};
   const uint8_t level1[1 * 4] = {255, 0, 0, 255};
   struct pipe_box box0 = {.width = 2, .height = 1, .depth = 1};
   struct pipe_box box1 = {.width = 1, .height = 1, .depth = 1};
   tpipe->texture_subdata(tpipe, tex, 0, PIPE_MAP_WRITE, &box0, level0,
                          sizeof(level0), sizeof(level0));
   tpipe->texture_subdata(tpipe, tex, 1, PIPE_MAP_WRITE, &box1, level1,
                          sizeof(level1), sizeof(level1));

   struct pipe_sampler_state samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST,
      .min_lod = 0.0f,
      .max_lod = INFINITY,
   };
   void *samp_state = tpipe->create_sampler_state(tpipe, &samp);
   CHECK(samp_state);
   tpipe->bind_sampler_states(tpipe, MESA_SHADER_VERTEX, 0, 1, &samp_state);

   struct pipe_sampler_view sv_tmpl;
   u_sampler_view_default_template(&sv_tmpl, tex, tex->format);
   struct pipe_sampler_view *sv =
      tpipe->create_sampler_view(tpipe, tex, &sv_tmpl);
   CHECK(sv);
   tpipe->set_sampler_views(tpipe, MESA_SHADER_VERTEX, 0, 1, 0, &sv);

   /* (s, t, lod) per vertex, drawn as points:
    *   v0: lod +Inf -> level 1
    *   v1: lod 1.0 under max_lod +Inf -> level 1
    *   v2: lod 0.0 -> level 0 (positive control)
    *   v3: lod NaN -> level 0 */
   const float coords[4 * 4] = {
      0.5f, 0.5f, INFINITY, 0.0f,
      0.5f, 0.5f, 1.0f,     0.0f,
      0.5f, 0.5f, 0.0f,     0.0f,
      0.5f, 0.5f, NAN,      0.0f,
   };
   struct pipe_resource *vb_rsrc = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(coords));
   struct pipe_resource *xfb = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, sizeof(coords));
   CHECK(vb_rsrc && xfb);
   pipe_buffer_write(tpipe, vb_rsrc, 0, sizeof(coords), coords);
   const float zeros[4 * 4] = {0};
   pipe_buffer_write(tpipe, xfb, 0, sizeof(zeros), zeros);

   struct pipe_vertex_buffer vb = {.buffer.resource = vb_rsrc};
   tpipe->set_vertex_buffers(tpipe, 1, &vb);

   struct pipe_stream_output_target *so =
      tpipe->create_stream_output_target(tpipe, xfb, 0, sizeof(coords));
   CHECK(so);
   uint32_t off = 0;
   tpipe->set_stream_output_targets(tpipe, 1, &so, &off, MESA_PRIM_POINTS);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_POINTS,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 4};
   agx_swtnl_draw(tctx, &info, &range);
   CHECK(tctx->swtnl_draw != NULL && tctx->swtnl_draw->llvm == NULL);
   tpipe->flush(tpipe, NULL, 0);

   float out[4 * 4] = {0};
   pipe_buffer_read(tpipe, xfb, 0, sizeof(out), out);

   CHECK(fabsf(out[0] - 1.0f) < 0.01f);
   CHECK(fabsf(out[4] - 1.0f) < 0.01f);
   CHECK(fabsf(out[8] - 64.0f / 255.0f) < 0.01f);
   CHECK(fabsf(out[12] - 64.0f / 255.0f) < 0.01f);

   tpipe->set_stream_output_targets(tpipe, 0, NULL, NULL, MESA_PRIM_POINTS);
   pipe_so_target_reference(&so, NULL);
   tpipe->set_sampler_views(tpipe, MESA_SHADER_VERTEX, 0, 0, 1, NULL);
   tpipe->bind_sampler_states(tpipe, MESA_SHADER_VERTEX, 0, 1, (void *[]){NULL});
   pipe_sampler_view_reference(&sv, NULL);
   tpipe->delete_sampler_state(tpipe, samp_state);
   pipe_resource_reference(&tex, NULL);
   pipe_resource_reference(&vb_rsrc, NULL);
   pipe_resource_reference(&xfb, NULL);
   tpipe->set_vertex_buffers(tpipe, 0, NULL);
   tpipe->bind_vertex_elements_state(tpipe, NULL);
   tpipe->bind_rasterizer_state(tpipe, NULL);
   tpipe->bind_vs_state(tpipe, NULL);
   tpipe->bind_fs_state(tpipe, NULL);
   tpipe->delete_vertex_elements_state(tpipe, velems);
   tpipe->delete_rasterizer_state(tpipe, rast_state);
   tpipe->delete_vs_state(tpipe, vs_samp);
   tpipe->delete_fs_state(tpipe, fs_const);
   tpipe->destroy(tpipe);
   unsetenv("DRAW_USE_LLVM");
}

/* Negative control: non-LLVM TGSI sampler/buffer callbacks must guard NULL
 * arguments and signed integer offset overflow without crashing or UB. */
static void
check_swtnl_tgsi_null_guards(struct pipe_screen *screen)
{
   setenv("DRAW_USE_LLVM", "0", 1);
   struct pipe_context *tpipe = screen->context_create(screen, NULL, 0);
   CHECK(tpipe);
   struct agx_context *tctx = agx_context(tpipe);

   void *vs_samp = create_vs_tgsi_sample_coord_attr(tpipe);
   void *fs_const = create_fs_const(tpipe);
   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
      .vertex_buffer_index = 0,
   };
   void *velems = tpipe->create_vertex_elements_state(tpipe, 1, &ve);
   struct pipe_rasterizer_state rast = {.rasterizer_discard = true};
   void *rast_state = tpipe->create_rasterizer_state(tpipe, &rast);
   CHECK(velems && rast_state);
   tpipe->bind_vs_state(tpipe, vs_samp);
   tpipe->bind_fs_state(tpipe, fs_const);
   tpipe->bind_vertex_elements_state(tpipe, velems);
   tpipe->bind_rasterizer_state(tpipe, rast_state);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_POINTS,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.start = 0, .count = 0};
   agx_swtnl_draw(tctx, &info, &range);
   CHECK(tctx->swtnl_draw != NULL && tctx->swtnl_draw->llvm == NULL);

   struct tgsi_buffer *tb = tctx->swtnl_draw->vs.tgsi.buffer;
   struct tgsi_sampler *ts = tctx->swtnl_draw->vs.tgsi.sampler;
   CHECK(tb && ts);

   uint32_t sz = 0x5555u;
   CHECK(tb->lookup(NULL, 0, &sz) == NULL && sz == 0);
   CHECK(tb->lookup(tb, 0, NULL) == NULL);

   int dims[4] = {1, 2, 3, 4};
   ts->get_dims(NULL, 0, 0, dims);
   CHECK(dims[0] == 0 && dims[1] == 0 && dims[2] == 0 && dims[3] == 0);
   ts->get_dims(ts, 0, 0, NULL);

   int zi[TGSI_QUAD_SIZE] = {INT32_MAX, INT32_MIN, 0, 0};
   int8_t off[3] = {1, -1, 1};
   float zf[TGSI_QUAD_SIZE] = {0};
   float rgba[TGSI_NUM_CHANNELS][TGSI_QUAD_SIZE];
   memset(rgba, 0x7f, sizeof(rgba));
   ts->get_texel(NULL, 0, zi, zi, zi, zi, off, rgba);
   CHECK(rgba[0][0] == 0.0f && rgba[3][3] == 0.0f);
   ts->get_texel(ts, 0, NULL, zi, zi, zi, off, rgba);
   ts->get_texel(ts, 0, zi, zi, zi, zi, NULL, rgba);
   ts->get_texel(ts, 0, zi, zi, zi, zi, off, NULL);

   memset(rgba, 0x7f, sizeof(rgba));
   ts->get_samples(NULL, 0, 0, zf, zf, zf, NULL, NULL, NULL, off, 0, rgba);
   CHECK(rgba[0][0] == 0.0f && rgba[3][3] == 0.0f);
   ts->get_samples(ts, 0, 0, NULL, zf, zf, NULL, NULL, NULL, off, 0, rgba);
   ts->get_samples(ts, 0, 0, zf, zf, zf, NULL, NULL, NULL, NULL, 0, rgba);
   ts->get_samples(ts, 0, 0, zf, zf, zf, NULL, NULL, NULL, off, 0, NULL);

   ts->query_lod(ts, 0, 0, zf, zf, zf, NULL, 0, NULL, NULL);

   tpipe->bind_vertex_elements_state(tpipe, NULL);
   tpipe->bind_rasterizer_state(tpipe, NULL);
   tpipe->bind_vs_state(tpipe, NULL);
   tpipe->bind_fs_state(tpipe, NULL);
   tpipe->delete_vertex_elements_state(tpipe, velems);
   tpipe->delete_rasterizer_state(tpipe, rast_state);
   tpipe->delete_vs_state(tpipe, vs_samp);
   tpipe->delete_fs_state(tpipe, fs_const);
   tpipe->destroy(tpipe);
   unsetenv("DRAW_USE_LLVM");
}

int
main(int argc, char **argv)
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
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   CHECK(agx_chip_g17_m5(agx_device(screen)->chip));
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   void *vs = create_vs_ssbo_xfb(pipe);
   void *fs = create_fs_flat(pipe);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_vertex_element ve[2] = {
      {
         .src_offset = 0,
         .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .src_stride = 32,
         .vertex_buffer_index = 0,
      },
      {
         .src_offset = 16,
         .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .src_stride = 32,
         .vertex_buffer_index = 0,
      },
   };
   void *elements = pipe->create_vertex_elements_state(pipe, 2, ve);
   struct pipe_blend_state blend = {.rt[0].colormask = PIPE_MASK_RGBA};
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state zsa = {0};
   void *zsa_state = pipe->create_depth_stencil_alpha_state(pipe, &zsa);
   struct pipe_rasterizer_state raster = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .clip_halfz = true,
   };
   void *raster_state = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(elements && blend_state && zsa_state && raster_state);

   pipe->bind_vertex_elements_state(pipe, elements);
   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, raster_state);
   pipe->set_sample_mask(pipe, ~0);
   struct pipe_viewport_state viewport = {
      .scale = {SIZE / 2, SIZE / 2, 1},
      .translate = {SIZE / 2, SIZE / 2, 0},
   };
   pipe->set_viewport_states(pipe, 0, 1, &viewport);

   const float in_data[3 * 8] = {
      -1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
       3.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
      -1.0f,  3.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f,
   };
   struct pipe_resource *vbo = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(in_data));
   struct pipe_resource *ssbo_buf = pipe_buffer_create(
      screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT, sizeof(in_data));
   struct pipe_resource *xfb_buf = pipe_buffer_create(
      screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, sizeof(in_data));
   CHECK(vbo && ssbo_buf && xfb_buf);

   pipe_buffer_write(pipe, vbo, 0, sizeof(in_data), in_data);
   const float zeros[3 * 8] = {0};
   pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);
   pipe_buffer_write(pipe, xfb_buf, 0, sizeof(zeros), zeros);

   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};
   pipe->set_vertex_buffers(pipe, 1, &vb);

   struct pipe_shader_buffer ssbo = {
      .buffer = ssbo_buf,
      .buffer_size = sizeof(in_data),
   };
   pipe->set_shader_buffers(pipe, MESA_SHADER_VERTEX, 0, 1, &ssbo, 0x1);

   struct pipe_stream_output_target *so =
      pipe->create_stream_output_target(pipe, xfb_buf, 0, sizeof(in_data));
   CHECK(so);
   uint32_t offset = 0;
   pipe->set_stream_output_targets(pipe, 1, &so, &offset, MESA_PRIM_TRIANGLES);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = SIZE,
      .height0 = SIZE,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *colour = screen->resource_create(screen, &templ);
   CHECK(colour);
   struct pipe_framebuffer_state fb = {
      .width = SIZE,
      .height = SIZE,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = colour, .format = colour->format},
   };
   pipe->set_framebuffer_state(pipe, &fb);

   if (argc > 1) {
      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      pipe_so_target_reference(&so, NULL);
      if (!strcmp(argv[1], "--check-swtnl-18-varyings"))
         check_swtnl_many_varyings(pipe, ssbo_buf, vs, fs, 18);
      else if (!strcmp(argv[1], "--check-swtnl-32-varyings"))
         check_swtnl_many_varyings(pipe, ssbo_buf, vs, fs, 32);
      else if (!strcmp(argv[1], "--check-swtnl-strip16-vec"))
         check_swtnl_strip16_vec(pipe, ssbo_buf, vs, fs);
      else if (!strcmp(argv[1], "--check-swtnl-null-rast"))
         check_swtnl_null_rast_and_velems(pipe, raster_state, elements);
      else if (!strcmp(argv[1], "--check-swtnl-null-ib"))
         check_swtnl_null_index_resource(pipe);
      else if (!strcmp(argv[1], "--check-swtnl-bad-tex-view"))
         check_swtnl_bad_tex_view(pipe, screen, vs, fs);
      else if (!strcmp(argv[1], "--check-swtnl-dangling-draw-state"))
         check_swtnl_dangling_draw_state(pipe, vs);
      else if (!strcmp(argv[1], "--check-swtnl-ssbo-clamp"))
         check_swtnl_ssbo_clamp(pipe, ssbo_buf);
      else if (!strcmp(argv[1], "--check-swtnl-so-bounds-and-offset"))
         check_swtnl_so_bounds_and_offset(pipe, screen);
      else if (!strcmp(argv[1], "--check-swtnl-bad-index-size"))
         check_swtnl_bad_index_size(pipe);
      else if (!strcmp(argv[1], "--check-swtnl-null-guards"))
         check_swtnl_null_guards(pipe, vs);
      else if (!strcmp(argv[1], "--check-swtnl-tex-format-and-target"))
         check_swtnl_tex_format_and_target(pipe, screen, vs, fs);
      else if (!strcmp(argv[1], "--check-swtnl-vbuf-wrap-and-nulls"))
         check_swtnl_vbuf_wrap_and_nulls(pipe);
      else if (!strcmp(argv[1], "--check-swtnl-tgsi-linear-inf-and-nan"))
         check_swtnl_tgsi_linear_inf_and_nan(screen);
      else if (!strcmp(argv[1], "--check-swtnl-tgsi-null-guards"))
         check_swtnl_tgsi_null_guards(screen);
      else if (!strcmp(argv[1], "--check-swtnl-tgsi-infinite-lod"))
         check_swtnl_tgsi_infinite_lod(screen);
      else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         return 1;
      }
      printf("%s: %s ok\n", chip, argv[1]);
      goto cleanup;
   }

   struct pipe_draw_info draw_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};
   pipe->draw_vbo(pipe, &draw_info, 0, NULL, &range, 1);

   struct agx_context *ctx = agx_context(pipe);
   CHECK(ctx->batch && ctx->batch->draws == 1 && !ctx->batch->draws_refused);
   pipe->flush(pipe, NULL, 0);

   float ssbo_out[3 * 8] = {0};
   float xfb_out[3 * 8] = {0};
   pipe_buffer_read(pipe, ssbo_buf, 0, sizeof(ssbo_out), ssbo_out);
   pipe_buffer_read(pipe, xfb_buf, 0, sizeof(xfb_out), xfb_out);
   CHECK(memcmp(ssbo_out, in_data, sizeof(in_data)) == 0);
   CHECK(memcmp(xfb_out, in_data, sizeof(in_data)) == 0);

   uint32_t so_offset_B = 0;
   pipe_buffer_read(pipe, agx_so_target(so)->offset, 0, sizeof(so_offset_B),
                    &so_offset_B);
   CHECK(so_offset_B == sizeof(in_data));

   pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
   pipe_so_target_reference(&so, NULL);

   /* Case 2: compact gl_ClipDistance[8] (2 slots) + gl_ViewportIndex in XFB. */
   {
      void *vs_clip = create_vs_clip8_viewport_ssbo_xfb(pipe);
      pipe->bind_vs_state(pipe, vs_clip);

      const uint32_t stride_B = 9 * sizeof(uint32_t);
      struct pipe_resource *xfb_clip = pipe_buffer_create(
         screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 3 * stride_B);
      CHECK(xfb_clip);
      uint32_t zeros_clip[3 * 9] = {0};
      pipe_buffer_write(pipe, xfb_clip, 0, sizeof(zeros_clip), zeros_clip);
      pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);

      struct pipe_stream_output_target *so_clip =
         pipe->create_stream_output_target(pipe, xfb_clip, 0, 3 * stride_B);
      CHECK(so_clip);
      uint32_t off = 0;
      pipe->set_stream_output_targets(pipe, 1, &so_clip, &off,
                                      MESA_PRIM_TRIANGLES);
      pipe->draw_vbo(pipe, &draw_info, 0, NULL, &range, 1);
      pipe->flush(pipe, NULL, 0);

      uint32_t out_words[3 * 9] = {0};
      pipe_buffer_read(pipe, xfb_clip, 0, sizeof(out_words), out_words);
      for (unsigned v = 0; v < 3; ++v) {
         const float *clips = (const float *)&out_words[v * 9];
         for (unsigned c = 0; c < 8; ++c)
            CHECK(clips[c] == (float)(c + 1));
         CHECK(out_words[v * 9 + 8] == 7u);
      }

      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      pipe_so_target_reference(&so_clip, NULL);
      pipe_resource_reference(&xfb_clip, NULL);
      pipe->bind_vs_state(pipe, vs);
      pipe->delete_vs_state(pipe, vs_clip);
   }

   /* Case 3: distinct gl_Layer (5) + user varying captured alongside VS SSBO. */
   {
      void *vs_layer = create_vs_layer_user_ssbo_xfb(pipe);
      pipe->bind_vs_state(pipe, vs_layer);

      const uint32_t stride_B = 5 * sizeof(uint32_t);
      struct pipe_resource *xfb_layer = pipe_buffer_create(
         screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 3 * stride_B);
      CHECK(xfb_layer);
      uint32_t zeros_layer[3 * 5] = {0};
      pipe_buffer_write(pipe, xfb_layer, 0, sizeof(zeros_layer), zeros_layer);
      pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);

      struct pipe_stream_output_target *so_layer =
         pipe->create_stream_output_target(pipe, xfb_layer, 0, 3 * stride_B);
      CHECK(so_layer);
      uint32_t off = 0;
      pipe->set_stream_output_targets(pipe, 1, &so_layer, &off,
                                      MESA_PRIM_TRIANGLES);
      pipe->draw_vbo(pipe, &draw_info, 0, NULL, &range, 1);
      pipe->flush(pipe, NULL, 0);

      uint32_t out_words[3 * 5] = {0};
      pipe_buffer_read(pipe, xfb_layer, 0, sizeof(out_words), out_words);
      for (unsigned v = 0; v < 3; ++v) {
         CHECK(out_words[v * 5 + 0] == 5u);
         const float *user = (const float *)&out_words[v * 5 + 1];
         CHECK(user[0] == 11.0f && user[1] == 22.0f && user[2] == 33.0f &&
               user[3] == 44.0f);
      }

      float ssbo_pos[3 * 4] = {0};
      pipe_buffer_read(pipe, ssbo_buf, 0, sizeof(ssbo_pos), ssbo_pos);
      for (unsigned v = 0; v < 3; ++v)
         CHECK(memcmp(&ssbo_pos[v * 4], &in_data[v * 8], 4 * sizeof(float)) == 0);

      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      pipe_so_target_reference(&so_layer, NULL);
      pipe_resource_reference(&xfb_layer, NULL);
      pipe->bind_vs_state(pipe, vs);
      pipe->delete_vs_state(pipe, vs_layer);
   }

   /* Case 4: simple VS (no SSBO, vs->xfb_cpu_vs != NULL) writing gl_Layer +
    * gl_ClipDistance[0] on a single-layer FB with rasterization and user clip
    * plane 0 enabled must stay on the capture-only CPU path (preserving the
    * original GPU VS with clip-distance rasterization) and capture both. */
   {
      void *vs_simple = create_vs_layer_clip_simple_xfb(pipe);
      void *fs_const = create_fs_const(pipe);
      struct agx_uncompiled_shader *vs_simple_so = vs_simple;
      CHECK(vs_simple_so->xfb_cpu_vs != NULL);
      pipe->bind_vs_state(pipe, vs_simple);
      pipe->bind_fs_state(pipe, fs_const);

      struct pipe_rasterizer_state raster_clip = {
         .depth_clip_near = true,
         .depth_clip_far = true,
         .clip_halfz = true,
         .clip_plane_enable = 0x1,
         .rasterizer_discard = false,
      };
      void *raster_clip_state = pipe->create_rasterizer_state(pipe, &raster_clip);
      CHECK(raster_clip_state);
      pipe->bind_rasterizer_state(pipe, raster_clip_state);

      const uint32_t stride_B = 2 * sizeof(uint32_t);
      struct pipe_resource *xfb_simple = pipe_buffer_create(
         screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, 3 * stride_B);
      CHECK(xfb_simple);
      uint32_t zeros_simple[3 * 2] = {0};
      pipe_buffer_write(pipe, xfb_simple, 0, sizeof(zeros_simple), zeros_simple);

      struct pipe_stream_output_target *so_simple =
         pipe->create_stream_output_target(pipe, xfb_simple, 0, 3 * stride_B);
      CHECK(so_simple);
      uint32_t off = 0;
      pipe->set_stream_output_targets(pipe, 1, &so_simple, &off,
                                      MESA_PRIM_TRIANGLES);

      CHECK(!agx_swtnl_applies(ctx));
      pipe->draw_vbo(pipe, &draw_info, 0, NULL, &range, 1);
      CHECK(ctx->batch && ctx->batch->draws == 1 && !ctx->batch->draws_refused);
      CHECK(ctx->vs &&
            ctx->vs->uvs.size > ctx->vs->uvs.group_offs[UVS_CLIP_DIST] &&
            (ctx->vs->uvs.osel.opaque[0] & 0x1) != 0);
      pipe->flush(pipe, NULL, 0);

      uint32_t out_words[3 * 2] = {0};
      pipe_buffer_read(pipe, xfb_simple, 0, sizeof(out_words), out_words);
      for (unsigned v = 0; v < 3; ++v) {
         CHECK(out_words[v * 2 + 0] == 3u);
         float clip0 = 0.0f;
         memcpy(&clip0, &out_words[v * 2 + 1], sizeof(clip0));
         CHECK(clip0 == -1.0f);
      }

      uint32_t simple_offset_B = 0;
      pipe_buffer_read(pipe, agx_so_target(so_simple)->offset, 0,
                       sizeof(simple_offset_B), &simple_offset_B);
      CHECK(simple_offset_B == 3 * stride_B);
      CHECK(agx_so_target(so_simple)->stride == stride_B);

      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      CHECK(run_draw_auto_count(pipe, so_simple) == 3);
      pipe_so_target_reference(&so_simple, NULL);
      pipe_resource_reference(&xfb_simple, NULL);
      pipe->bind_rasterizer_state(pipe, raster_state);
      pipe->delete_rasterizer_state(pipe, raster_clip_state);
      pipe->bind_fs_state(pipe, fs);
      pipe->delete_fs_state(pipe, fs_const);
      pipe->bind_vs_state(pipe, vs);
      pipe->delete_vs_state(pipe, vs_simple);
   }

   /* Case 5: CPU vertex SSBO shadow writeback and XFB offset publication must
    * complete before agx_swtnl_flush() submits the inner GPU render draw so
    * fragment shaders observe VS SSBO writes and are not clobbered by a late
    * shadow copy. */
   {
      pipe_buffer_write(pipe, ssbo_buf, 0, sizeof(zeros), zeros);
      pipe_buffer_write(pipe, xfb_buf, 0, sizeof(zeros), zeros);

      struct pipe_stream_output_target *so_ord =
         pipe->create_stream_output_target(pipe, xfb_buf, 0, sizeof(in_data));
      CHECK(so_ord);
      uint32_t off = 0;
      pipe->set_stream_output_targets(pipe, 1, &so_ord, &off,
                                      MESA_PRIM_TRIANGLES);

      memset(&swtnl_order_probe, 0, sizeof(swtnl_order_probe));
      swtnl_order_probe.orig_draw_vbo = pipe->draw_vbo;
      swtnl_order_probe.ssbo = ssbo_buf;
      swtnl_order_probe.so = so_ord;
      swtnl_order_probe.expected = in_data;
      swtnl_order_probe.size = sizeof(in_data);
      pipe->draw_vbo = probe_inner_draw_vbo;

      pipe->draw_vbo(pipe, &draw_info, 0, NULL, &range, 1);

      pipe->draw_vbo = swtnl_order_probe.orig_draw_vbo;
      pipe->flush(pipe, NULL, 0);

      CHECK(swtnl_order_probe.inner_calls == 1);
      CHECK(swtnl_order_probe.saw_vs_writes);
      CHECK(swtnl_order_probe.saw_so_offset == sizeof(in_data));
      CHECK(agx_so_target(so_ord)->stride == 32);

      uint32_t ssbo_words[3 * 8] = {0};
      pipe_buffer_read(pipe, ssbo_buf, 0, sizeof(ssbo_words), ssbo_words);
      CHECK(ssbo_words[0] == 0xdeadbeefu);
      CHECK(memcmp(&ssbo_words[1], (const uint32_t *)in_data + 1,
                   sizeof(in_data) - sizeof(uint32_t)) == 0);

      pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      CHECK(run_draw_auto_count(pipe, so_ord) == 3);
      pipe_so_target_reference(&so_ord, NULL);
   }

   /* Case 6: DrawAuto on an untouched streamout target (stride == 0) must
    * resolve to 0 vertices instead of dividing by zero (SIGFPE). */
   {
      struct pipe_stream_output_target *so_empty =
         pipe->create_stream_output_target(pipe, xfb_buf, 0, sizeof(in_data));
      CHECK(so_empty);
      CHECK(agx_so_target(so_empty)->stride == 0);
      CHECK(run_draw_auto_count(pipe, so_empty) == 0);
      pipe_so_target_reference(&so_empty, NULL);
   }

   /* Case 7: Direct instanced draws with PRIMITIVES_GENERATED active must
    * scale the generated primitive count by info->instance_count. */
   {
      void *vs_simple = create_vs_layer_clip_simple_xfb(pipe);
      void *fs_const = create_fs_const(pipe);
      pipe->bind_vs_state(pipe, vs_simple);
      pipe->bind_fs_state(pipe, fs_const);

      struct pipe_query *pq =
         pipe->create_query(pipe, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
      CHECK(pq);
      CHECK(pipe->begin_query(pipe, pq));

      struct pipe_draw_info inst_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 4,
      };
      pipe->draw_vbo(pipe, &inst_info, 0, NULL, &range, 1);

      CHECK(pipe->end_query(pipe, pq));
      union pipe_query_result res = {0};
      CHECK(pipe->get_query_result(pipe, pq, true, &res));
      CHECK(res.u64 == 4);

      pipe->destroy_query(pipe, pq);
      pipe->flush(pipe, NULL, 0);
      pipe->bind_fs_state(pipe, fs);
      pipe->delete_fs_state(pipe, fs_const);
      pipe->bind_vs_state(pipe, vs);
      pipe->delete_vs_state(pipe, vs_simple);
   }
   /* Case 8: 18 user varyings (19 total attribs > VERT_ATTRIB_EDGEFLAG) must
    * use VERT_ATTRIB_POS + attrib rather than overflowing VERT_ATTRIB_MAX. */
   check_swtnl_many_varyings(pipe, ssbo_buf, vs, fs, 18);

   /* Case 9: 32 user varyings (33 total attribs > PIPE_MAX_ATTRIBS) must fail
    * closed instead of overflowing elements[PIPE_MAX_ATTRIBS] on the stack. */
   check_swtnl_many_varyings(pipe, ssbo_buf, vs, fs, 32);

   /* Case 10: 16-bit nir_vec2 and bcsel with fp16 load_const must not abort
    * or misconvert half-float constants in agx_swtnl_strip_16bit(). */
   check_swtnl_strip16_vec(pipe, ssbo_buf, vs, fs);

   /* Case 11: NULL rasterizer or vertex elements state must not SIGSEGV. */
   check_swtnl_null_rast_and_velems(pipe, raster_state, elements);

   /* Case 12: Indexed draw with NULL index resource must not SIGSEGV. */
   check_swtnl_null_index_resource(pipe);

   /* Case 13: Out-of-range texture view level/layer bounds must fail closed. */
   check_swtnl_bad_tex_view(pipe, screen, vs, fs);

   /* Case 14: Draw teardown must not leave dangling stack rasterizer or bound
    * shader pointers, and delete_shader must unbind from swtnl_draw. */
   check_swtnl_dangling_draw_state(pipe, vs);

   /* Case 15: Out-of-range SSBO offset/size must be clamped to BO width0. */
   check_swtnl_ssbo_clamp(pipe, ssbo_buf);

   /* Case 16: Streamout NULL offset, skipped-draw stride preservation, and
    * buffer_size clamping to BO width0. */
   check_swtnl_so_bounds_and_offset(pipe, screen);

   /* Case 17: Invalid index_size must fail closed without aborting draw. */
   check_swtnl_bad_index_size(pipe);

   /* Case 18: NULL guards across public agx_swtnl_* entry points. */
   check_swtnl_null_guards(pipe, vs);

   /* Case 19: Out-of-range view format and PIPE_BUFFER target mismatch. */
   check_swtnl_tex_format_and_target(pipe, screen, vs, fs);

   /* Case 20: vbuf_render draw_arrays wraparound and NULL draw_elements. */
   check_swtnl_vbuf_wrap_and_nulls(pipe);

   /* Case 21: Non-LLVM TGSI linear sampling with huge/Inf/NaN coordinates. */
   check_swtnl_tgsi_linear_inf_and_nan(screen);

   /* Case 22: Non-LLVM TGSI sampler/buffer NULL guards. */
   check_swtnl_tgsi_null_guards(screen);

   /* Case 23: Non-LLVM TGSI sampling with an infinite LOD or max_lod. */
   check_swtnl_tgsi_infinite_lod(screen);

cleanup:;
   struct pipe_framebuffer_state none = {0};
   pipe->set_framebuffer_state(pipe, &none);
   pipe->set_shader_buffers(pipe, MESA_SHADER_VERTEX, 0, 1, NULL, 0);
   pipe->set_vertex_buffers(pipe, 0, NULL);
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zsa_state);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, raster_state);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&ssbo_buf, NULL);
   pipe_resource_reference(&xfb_buf, NULL);
   pipe_resource_reference(&colour, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   printf("%s: M5 passthrough GS swtnl xfb + ssbo ok\n", chip);
   return 0;
}
