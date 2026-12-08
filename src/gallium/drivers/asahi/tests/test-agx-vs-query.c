/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Driver-level regression tests under the no-op DRM shim. Fence completion is
 * controlled here so that polling, submission and blocking remain distinct. */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/lib/agx_vdm_hal200_direct_draw_core.h"
#include "asahi/lib/agx_vdm_index_list_core.h"
#include "asahi/lib/agx_vdm_state_update_core.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_device.h"
#include "agx_public.h"
#include "agx_state.h"

static bool busy;
static bool busy_libdrm_errno;
static unsigned polls, waits, ready_polls;
static int wait_err_once;
static int wait_err_always;
static int wait_errno_once;
static int wait_errno_always;
static int wait_blocking_err_once;
static int wait_blocking_errno_once;
static bool wait_saw_zero_handle;

/* Interpose the libdrm entry point for this executable only. */
int
drmSyncobjWait(int fd, uint32_t *handles, unsigned count, int64_t timeout,
               unsigned flags, uint32_t *first_signaled)
{
   for (unsigned i = 0; i < count; ++i) {
      if (handles && handles[i] == 0)
         wait_saw_zero_handle = true;
   }
   if (wait_err_always) {
      if (wait_errno_always)
         errno = wait_errno_always;
      return wait_err_always;
   }
   if (timeout > 0 && wait_blocking_err_once) {
      int err = wait_blocking_err_once;
      int e = wait_blocking_errno_once;
      wait_blocking_err_once = 0;
      wait_blocking_errno_once = 0;
      if (e)
         errno = e;
      return err;
   }
   if (wait_err_once) {
      int err = wait_err_once;
      int e = wait_errno_once;
      wait_err_once = 0;
      wait_errno_once = 0;
      if (e)
         errno = e;
      return err;
   }
   if (timeout == 0) {
      polls++;
      if (busy && !ready_polls) {
         if (busy_libdrm_errno) {
            errno = ETIME;
            return -1;
         }
         return -ETIME;
      }
      if (ready_polls)
         ready_polls--;
   } else {
      waits++;
      busy = false;
   }
   if (first_signaled)
      *first_signaled = 0;
   return 0;
}

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         return false;                                                         \
      }                                                                        \
   } while (0)

struct draw_state {
   void *vs, *fs, *rast, *blend, *depth, *ve;
};

static void *
create_vs(struct pipe_context *pctx, bool vertex_id, bool draw_id,
          bool vertex_attr)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "VS dirty tracking");
   nir_def *pos = nir_imm_vec4(&b, 0, 0, 0, 1);
   if (vertex_id || draw_id || vertex_attr) {
      nir_def *acc = nir_imm_int(&b, 0);
      if (vertex_id)
         acc = nir_iadd(&b, nir_load_vertex_id(&b), nir_load_base_instance(&b));
      if (draw_id)
         acc = nir_iadd(&b, acc, nir_load_draw_id(&b));
      nir_def *id = nir_u2f32(&b, acc);
      if (vertex_attr) {
         nir_def *attr = nir_load_input(
            &b, 2, 32, nir_imm_int(&b, 0), .base = 0,
            .io_semantics.location = VERT_ATTRIB_GENERIC0,
            .io_semantics.num_slots = 1);
         id = nir_fadd(&b, id, nir_channel(&b, attr, 0));
      }
      pos = nir_vec4(&b, id, id, nir_imm_float(&b, 0), nir_imm_float(&b, 1));
   }
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return pctx->create_vs_state(pctx, &state);
}

static bool
setup_draw(struct pipe_context *pctx, struct draw_state *s)
{
   s->vs = create_vs(pctx, false, false, false);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "VS dirty tracking fragment");
   /* Exercise the application shader link, including inline blend epilogs. */
   b.shader->info.internal = false;
   nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state fs = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   s->fs = pctx->create_fs_state(pctx, &fs);
   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   s->rast = pctx->create_rasterizer_state(pctx, &rast);
   s->blend = pctx->create_blend_state(pctx, &blend);
   s->depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   s->ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(s->vs && s->fs && s->rast && s->blend && s->depth && s->ve);
   pctx->bind_vs_state(pctx, s->vs);
   pctx->bind_fs_state(pctx, s->fs);
   pctx->bind_rasterizer_state(pctx, s->rast);
   pctx->bind_blend_state(pctx, s->blend);
   pctx->bind_depth_stencil_alpha_state(pctx, s->depth);
   pctx->bind_vertex_elements_state(pctx, s->ve);
   struct pipe_framebuffer_state fb = {.width = 16, .height = 16, .layers = 1};
   struct pipe_viewport_state vp = {.scale = {8, 8, 0.5},
                                    .translate = {8, 8, 0.5}};
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   return true;
}

static void
finish_draw(struct pipe_context *pctx, struct draw_state *s)
{
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vs_state(pctx, s->vs);
   pctx->delete_fs_state(pctx, s->fs);
   pctx->delete_rasterizer_state(pctx, s->rast);
   pctx->delete_blend_state(pctx, s->blend);
   pctx->delete_depth_stencil_alpha_state(pctx, s->depth);
   pctx->delete_vertex_elements_state(pctx, s->ve);
}

static void
draw(struct pipe_context *pctx)
{
   struct pipe_draw_info info = {.mode = MESA_PRIM_TRIANGLES,
                                 .instance_count = 1};
   struct pipe_draw_start_count_bias d = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);
}

static bool
check_last_indexed_indirect_draw(struct agx_context *ctx,
                                 uint64_t expected_indirect_va,
                                 bool check_draw_params,
                                 unsigned expected_draw_id)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   const size_t body_len =
      AGX_VDM_HAL200_INDIRECT_INDEXED_DRAW_LENGTH -
      AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH;
   struct agx_vdm_index_list_indirect_indexed_info unpacked;

   CHECK(ctx->batch && ctx->batch->vdm.bo);
   CHECK((size_t)(ctx->batch->vdm.current - (uint8_t *)agx_bo_map(ctx->batch->vdm.bo)) >=
         body_len);
   CHECK(agx_vdm_index_list_indirect_indexed_unpack(
      dev->chip, ctx->batch->vdm.current - body_len, body_len, &unpacked));
   CHECK(unpacked.indirect_buffer == expected_indirect_va);
   if (check_draw_params) {
      CHECK(ctx->batch->uniforms.draw_id == expected_draw_id);
      CHECK(ctx->batch->uniforms.tables[AGX_SYSVAL_TABLE_PARAMS] ==
            expected_indirect_va + 12);
   }
   return true;
}

static bool
check_mdi_subdraw_offset_bounds(void)
{
   struct pipe_resource fake_buf = {0};
   struct pipe_draw_indirect_info info = {.buffer = &fake_buf};
   uint32_t out = 0;

   /* Exact fit on the last draw for both indexed (20 B) and non-indexed (16 B). */
   fake_buf.width0 = 256u + 1599u * 4096u + 20u;
   info.offset = 256u;
   info.stride = 4096u;
   CHECK(agx_mdi_subdraw_offset(&info, 1599u, 20u, &out) &&
         out == 256u + 1599u * 4096u);
   CHECK(!agx_mdi_subdraw_offset(&info, 1600u, 20u, &out));

   fake_buf.width0 = 256u + 1599u * 4096u + 16u;
   CHECK(!agx_mdi_subdraw_offset(&info, 1599u, 20u, &out));
   CHECK(agx_mdi_subdraw_offset(&info, 1599u, 16u, &out) &&
         out == 256u + 1599u * 4096u);

   /* 32-bit multiply wraparound (2 * 0x80000000u == 0 in uint32_t) must fail
    * before multiplying, even against a full 4 GiB logical buffer. */
   fake_buf.width0 = UINT32_MAX;
   info.offset = 0u;
   info.stride = 0x80000000u;
   CHECK(agx_mdi_subdraw_offset(&info, 0u, 20u, &out) && out == 0u);
   CHECK(agx_mdi_subdraw_offset(&info, 1u, 20u, &out) && out == 0x80000000u);
   CHECK(!agx_mdi_subdraw_offset(&info, 2u, 20u, &out));

   fake_buf.width0 = 64u;
   CHECK(agx_mdi_subdraw_offset(&info, 0u, 20u, &out) && out == 0u);
   CHECK(!agx_mdi_subdraw_offset(&info, 1u, 20u, &out));
   CHECK(!agx_mdi_subdraw_offset(&info, 2u, 20u, &out));

   /* 32-bit addition wraparound (offset + i * stride > UINT32_MAX). */
   fake_buf.width0 = UINT32_MAX;
   info.offset = 0xfffffff0u;
   info.stride = 20u;
   CHECK(!agx_mdi_subdraw_offset(&info, 0u, 20u, &out));
   CHECK(!agx_mdi_subdraw_offset(&info, 1u, 20u, &out));

   info.offset = 0xffffffc0u;
   CHECK(agx_mdi_subdraw_offset(&info, 0u, 20u, &out) && out == 0xffffffc0u);
   CHECK(agx_mdi_subdraw_offset(&info, 2u, 20u, &out) && out == 0xffffffe8u);
   CHECK(!agx_mdi_subdraw_offset(&info, 3u, 20u, &out));

   /* Zero stride repeats base offset when the single record fits. */
   fake_buf.width0 = 36u;
   info.offset = 16u;
   info.stride = 0u;
   CHECK(agx_mdi_subdraw_offset(&info, 0u, 20u, &out) && out == 16u);
   CHECK(agx_mdi_subdraw_offset(&info, 10000u, 20u, &out) && out == 16u);
   fake_buf.width0 = 32u;
   CHECK(!agx_mdi_subdraw_offset(&info, 0u, 20u, &out));

   /* Unaligned base offset or stride must be rejected. */
   fake_buf.width0 = 256u;
   info.offset = 2u;
   info.stride = 20u;
   CHECK(!agx_mdi_subdraw_offset(&info, 0u, 20u, &out));
   info.offset = 0u;
   info.stride = 18u;
   CHECK(!agx_mdi_subdraw_offset(&info, 0u, 20u, &out));

   return true;
}

static bool
check_vs(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct draw_state s;
   CHECK(setup_draw(pctx, &s));
   draw(pctx);
   CHECK(ctx->skipped_no_program == 0 && ctx->batch && ctx->batch->draws == 1);
   CHECK(ctx->perf.vs_emits == 1);
   for (unsigned i = 0; i < 8; ++i)
      draw(pctx);
   CHECK(ctx->perf.vs_emits == 1 && ctx->perf.draws == 9);

   /* A PPP-only update must still emit the native bind tail, but not VS. */
   uint8_t *before = ctx->batch->vdm.current;
   struct pipe_stencil_ref ref = {.ref_value = {1, 2}};
   pctx->set_stencil_ref(pctx, ref);
   draw(pctx);
   CHECK(ctx->perf.vs_emits == 1 && ctx->batch->vdm.current > before);
   if (agx_chip_native_agx3(agx_device(pctx->screen)->chip)) {
      struct agx_vdm_state_update_info update;
      CHECK(!agx_vdm_state_update_unpack(AGX_CHIP_G17P, before,
                                         AGX_VDM_STATE_UPDATE_LENGTH, &update));
   }
   struct pipe_viewport_state vp = {.scale = {4, 4, 0.5},
                                    .translate = {4, 4, 0.5}};
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   draw(pctx);
   CHECK(ctx->perf.vs_emits == 1);

   /* Fragment-only root relocation leaves the immutable VS snapshot valid. */
   uint64_t root = ctx->batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT];
   uint64_t emits = ctx->perf.vs_emits;
   struct pipe_blend_color color = {.color = {0.25, 0.5, 0.75, 1}};
   pctx->set_blend_color(pctx, &color);
   draw(pctx);
   CHECK(ctx->batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT] != root);
   CHECK(ctx->perf.vs_emits == emits);

   /* Occlusion queries change PPP state, not this VS's uniform inputs. */
   struct pipe_query *occlusion =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(occlusion && pctx->begin_query(pctx, occlusion));
   draw(pctx);
   CHECK(ctx->perf.vs_emits == emits && pctx->end_query(pctx, occlusion));
   draw(pctx);
   CHECK(ctx->perf.vs_emits == emits);

   /* A different shader and per-draw base parameters must refresh VS.
    * On HAL200, repeating the same VS with only VS uniform/param changes
    * elides the bind tail and selector until a VDM STREAM_LINK starts a new
    * chunk. */
   const bool native_agx3 =
      agx_chip_native_agx3(agx_device(pctx->screen)->chip);
   void *id_vs = create_vs(pctx, true, false, false);
   CHECK(id_vs);
   pctx->bind_vs_state(pctx, id_vs);
   emits = ctx->perf.vs_emits;
   draw(pctx);
   CHECK(ctx->perf.vs_emits == emits + 1 && ctx->skipped_no_program == 0);
   CHECK(ctx->linked.vs->uses_base_param);
   size_t scissor_before = ctx->batch->scissor.size;
   size_t zbias_before = ctx->batch->depth_bias.size;
   before = ctx->batch->vdm.current;
   draw(pctx);
   CHECK(ctx->perf.vs_emits == emits + 2);
   if (native_agx3) {
      CHECK(ctx->batch->scissor.size == scissor_before);
      CHECK(ctx->batch->depth_bias.size == zbias_before);
      CHECK((size_t)(ctx->batch->vdm.current - before) ==
            AGX_VDM_STATE_UPDATE_LENGTH +
               AGX_VDM_HAL200_DIRECT_DRAW_BODY_LENGTH);
   }

   /* Cross a 512 KiB VDM chunk boundary with VS-only updates to exercise
    * STREAM_LINK reset and bind-tail re-latching under the stream validator. */
   if (native_agx3) {
      struct agx_bo *start_vdm_bo = ctx->batch->vdm.bo;
      uint8_t *start_vdm_end = ctx->batch->vdm.end;
      bool linked = false;
      for (unsigned i = 0; i < 20000; ++i) {
         draw(pctx);
         if (ctx->batch->vdm.bo != start_vdm_bo ||
             ctx->batch->vdm.end != start_vdm_end) {
            linked = true;
            break;
         }
      }
      CHECK(linked);
      CHECK(ctx->batch->g17p_bind_tail_latched);
      CHECK(ctx->batch->g17p_have_latched_vs);
      /* The draw right after re-latching in the new chunk elides again. */
      scissor_before = ctx->batch->scissor.size;
      zbias_before = ctx->batch->depth_bias.size;
      before = ctx->batch->vdm.current;
      draw(pctx);
      CHECK(ctx->batch->scissor.size == scissor_before);
      CHECK(ctx->batch->depth_bias.size == zbias_before);
      CHECK((size_t)(ctx->batch->vdm.current - before) ==
            AGX_VDM_STATE_UPDATE_LENGTH +
               AGX_VDM_HAL200_DIRECT_DRAW_BODY_LENGTH);
   }
   /* With a colour attachment, the launched FS can include its blend
    * epilog. Its bind tail remains valid across vertex-only updates. */
   if (native_agx3 && agx_dev_native_graphics_preamble(agx_device(pctx->screen))) {
      const struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 16, .height0 = 16, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *rt = pctx->screen->resource_create(pctx->screen,
                                                                &templ);
      CHECK(rt);
      struct pipe_framebuffer_state fb = {
         .width = 16, .height = 16, .layers = 1, .nr_cbufs = 1,
         .cbufs = {{.texture = rt, .format = templ.format}},
      };
      pctx->set_framebuffer_state(pctx, &fb);
      draw(pctx);
      CHECK(ctx->linked.fs && ctx->linked.fs->inline_blend_fs);
      CHECK(ctx->batch->g17p_fragment_shader == ctx->linked.fs->inline_blend_fs);
      before = ctx->batch->vdm.current;
      draw(pctx);
      CHECK((size_t)(ctx->batch->vdm.current - before) ==
            AGX_VDM_STATE_UPDATE_LENGTH + AGX_VDM_HAL200_DIRECT_DRAW_BODY_LENGTH);
      fb.nr_cbufs = 0;
      fb.cbufs[0] = (struct pipe_surface){0};
      pctx->set_framebuffer_state(pctx, &fb);
      pipe_resource_reference(&rt, NULL);
   }
   pctx->bind_vs_state(pctx, s.vs);
   pctx->delete_vs_state(pctx, id_vs);

   draw(pctx);
   emits = ctx->perf.vs_emits;
   uint32_t args[] = {3, 1, 0, 0};
   struct pipe_resource *indirect_buffer =
      pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(args));
   CHECK(indirect_buffer);
   pipe_buffer_write(pctx, indirect_buffer, 0, sizeof(args), args);
   struct pipe_draw_info indirect_info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_indirect_info indirect = {
      .buffer = indirect_buffer,
      .draw_count = 1,
      .stride = sizeof(args),
   };
   struct pipe_draw_start_count_bias indirect_draw = {0};
   for (unsigned i = 0; i < 2; ++i) {
      scissor_before = ctx->batch->scissor.size;
      zbias_before = ctx->batch->depth_bias.size;
      before = ctx->batch->vdm.current;
      pctx->draw_vbo(pctx, &indirect_info, 0, &indirect, &indirect_draw, 1);
      CHECK(ctx->perf.vs_emits == emits);
      if (native_agx3) {
         CHECK(ctx->batch->scissor.size == scissor_before);
         CHECK(ctx->batch->depth_bias.size == zbias_before);
         CHECK((size_t)(ctx->batch->vdm.current - before) ==
               AGX_VDM_HAL200_INDIRECT_NONINDEXED_DRAW_LENGTH -
                  AGX_VDM_HAL200_DRAW_STATE_POINTER_LENGTH);
      }
   }
   pipe_resource_reference(&indirect_buffer, NULL);

   /* Indirect multi-draw: width/range guards, state-clean (body-only),
    * per-draw gl_DrawID + base-param across a 64 KiB VDM STREAM_LINK boundary,
    * large-stride last-draw addressing, and forced fallback after STREAM_LINK. */
   CHECK(check_mdi_subdraw_offset_bounds());
   {
      const uint16_t indices[3] = {0, 1, 2};
      struct pipe_resource *ib =
         pipe_buffer_create(pctx->screen, PIPE_BIND_INDEX_BUFFER,
                            PIPE_USAGE_DEFAULT, sizeof(indices));
      CHECK(ib);
      pipe_buffer_write(pctx, ib, 0, sizeof(indices), indices);

      const unsigned mdi_count = 1600;
      const unsigned mdi_clean_link_count = 2200;
      uint32_t (*mdi_args)[5] = calloc(mdi_clean_link_count, sizeof(*mdi_args));
      CHECK(mdi_args);
      for (unsigned i = 0; i < mdi_clean_link_count; ++i) {
         mdi_args[i][0] = 3;
         mdi_args[i][1] = 1;
         mdi_args[i][2] = 0;
         mdi_args[i][3] = 0;
         mdi_args[i][4] = i;
      }
      struct pipe_resource *mdi_buf =
         pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                            PIPE_USAGE_DEFAULT,
                            mdi_clean_link_count * sizeof(*mdi_args));
      CHECK(mdi_buf);
      pipe_buffer_write(pctx, mdi_buf, 0,
                        mdi_clean_link_count * sizeof(*mdi_args), mdi_args);
      free(mdi_args);

      struct pipe_draw_info mdi_info = {
         .mode = MESA_PRIM_TRIANGLES,
         .index_size = 2,
         .index.resource = ib,
         .instance_count = 1,
      };
      struct pipe_draw_indirect_info mdi_clean = {
         .buffer = mdi_buf,
         .draw_count = 8,
         .stride = 20,
      };
      emits = ctx->perf.vs_emits;
      uint64_t draws_before = ctx->perf.draws;
      scissor_before = ctx->batch->scissor.size;
      pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_clean, &indirect_draw, 1);
      CHECK(ctx->perf.draws == draws_before + 8);
      if (native_agx3) {
         CHECK(ctx->perf.vs_emits <= emits + 1);
         CHECK(ctx->batch->scissor.size <= scissor_before + AGX_SCISSOR_LENGTH);
         emits = ctx->perf.vs_emits;
         scissor_before = ctx->batch->scissor.size;
         pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_clean, &indirect_draw, 1);
         CHECK(ctx->perf.vs_emits == emits);
         CHECK(ctx->batch->scissor.size == scissor_before);
         CHECK(check_last_indexed_indirect_draw(
            ctx, agx_map_gpu(agx_resource(mdi_buf)) + 7u * 20u, false, 0));
      }

      /* Include a vertex attribute so draw 0 uploads AGX_SYSVAL_TABLE_VS into
       * batch->pool, verifying that per-draw draw_id slices stay isolated from
       * static pool tables and reuse the Ioto template cache across 1,600
       * sub-draws instead of thrashing it. */
      const float verts[6] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
      struct pipe_resource *vb =
         pipe_buffer_create(pctx->screen, PIPE_BIND_VERTEX_BUFFER,
                            PIPE_USAGE_DEFAULT, sizeof(verts));
      CHECK(vb);
      pipe_buffer_write(pctx, vb, 0, sizeof(verts), verts);
      struct pipe_vertex_buffer vbuf = {
         .buffer.resource = vb,
         .buffer_offset = 0,
      };
      struct pipe_vertex_element velem = {
         .src_offset = 0,
         .src_format = PIPE_FORMAT_R32G32_FLOAT,
         .src_stride = 2 * sizeof(float),
         .vertex_buffer_index = 0,
      };
      void *mdi_ve = pctx->create_vertex_elements_state(pctx, 1, &velem);
      CHECK(mdi_ve);
      pctx->set_vertex_buffers(pctx, 1, &vbuf);
      pctx->bind_vertex_elements_state(pctx, mdi_ve);

      void *mdi_vs = create_vs(pctx, true, true, true);
      CHECK(mdi_vs);
      pctx->bind_vs_state(pctx, mdi_vs);
      struct pipe_draw_indirect_info mdi_drawid = {
         .buffer = mdi_buf,
         .draw_count = mdi_count,
         .stride = 20,
      };
      emits = ctx->perf.vs_emits;
      draws_before = ctx->perf.draws;
      scissor_before = ctx->batch->scissor.size;
      struct agx_bo *start_vdm_bo = ctx->batch->vdm.bo;
      uint8_t *start_vdm_end = ctx->batch->vdm.end;
      pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_drawid, &indirect_draw, 1);
      CHECK(ctx->perf.draws == draws_before + mdi_count);
      CHECK(ctx->perf.vs_emits == emits + mdi_count);
      CHECK(ctx->vs->b.info.uses_draw_id && ctx->linked.vs->uses_base_param);
      if (native_agx3) {
         CHECK(ctx->batch->vdm.bo != start_vdm_bo ||
               ctx->batch->vdm.end != start_vdm_end);
         CHECK(ctx->batch->g17p_bind_tail_latched &&
               ctx->batch->g17p_have_latched_vs);
         /* Only draw 0 + the VDM STREAM_LINK re-latches emit bind tails. */
         CHECK((ctx->batch->scissor.size - scissor_before) <=
               4 * AGX_SCISSOR_LENGTH);
         /* Draw 0 + isolated draw_id shape must reuse templates across all
          * 1,600 sub-draws without thrashing. */
         CHECK(ctx->linked.vs->g17p_graphics_templates_generated >= 1 &&
               ctx->linked.vs->g17p_graphics_templates_generated <= 4);
         CHECK(check_last_indexed_indirect_draw(
            ctx,
            agx_map_gpu(agx_resource(mdi_buf)) + (uint64_t)(mdi_count - 1) * 20,
            true, mdi_count - 1));

         /* Large stride + non-zero base offset: verify exact last-draw
          * addressing on the fast path, a forced per-draw fallback starting in
          * an unlatched post-STREAM_LINK chunk and crossing another
          * STREAM_LINK, a mid-MDI fast -> STREAM_LINK -> flush fallback ->
          * fast recovery, and runtime overflow/range clipping. */
         const uint32_t large_offset = 256u;
         const uint32_t large_stride = 4096u;
         const unsigned large_count = 1600u;
         const uint32_t large_size =
            large_offset + (large_count - 1u) * large_stride + 20u;
         struct pipe_resource *large_buf =
            pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                               PIPE_USAGE_DEFAULT, large_size);
         CHECK(large_buf);
         struct pipe_transfer *large_xfer = NULL;
         uint8_t *large_map = pipe_buffer_map(
            pctx, large_buf, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_WHOLE_RESOURCE,
            &large_xfer);
         CHECK(large_map && large_xfer);
         for (unsigned i = 0; i < large_count; ++i) {
            const uint32_t cmd[5] = {3, 1, 0, 0, i};
            memcpy(large_map + large_offset + (size_t)i * large_stride, cmd,
                   sizeof(cmd));
         }
         pipe_buffer_unmap(pctx, large_xfer);
         const uint64_t large_base_va = agx_map_gpu(agx_resource(large_buf));
         const uint64_t large_last_va =
            large_base_va + large_offset +
            (uint64_t)(large_count - 1u) * large_stride;
         struct pipe_draw_indirect_info mdi_large = {
            .buffer = large_buf,
            .offset = large_offset,
            .draw_count = large_count,
            .stride = large_stride,
         };

         /* 1) Cross a 64 KiB VDM STREAM_LINK with state-clean body-only draws
          * so the new VDM chunk has g17p_bind_tail_latched == false, then
          * immediately run a forced per-draw fallback (AGX_DBG_DIRTY) in the
          * same batch across another STREAM_LINK. */
         pctx->bind_vs_state(pctx, s.vs);
         struct pipe_draw_indirect_info mdi_clean_link = {
            .buffer = mdi_buf,
            .draw_count = mdi_clean_link_count,
            .stride = 20,
         };
         start_vdm_bo = ctx->batch->vdm.bo;
         start_vdm_end = ctx->batch->vdm.end;
         draws_before = ctx->perf.draws;
         pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_clean_link, &indirect_draw, 1);
         CHECK(ctx->perf.draws == draws_before + mdi_clean_link_count);
         CHECK(ctx->batch->vdm.bo != start_vdm_bo ||
               ctx->batch->vdm.end != start_vdm_end);
         CHECK(!ctx->batch->g17p_bind_tail_latched);
         CHECK(check_last_indexed_indirect_draw(
            ctx,
            agx_map_gpu(agx_resource(mdi_buf)) +
               (uint64_t)(mdi_clean_link_count - 1u) * 20u,
            false, 0));

         pctx->bind_vs_state(pctx, mdi_vs);
         struct agx_device *dev = agx_device(pctx->screen);
         const unsigned saved_debug = dev->debug;
         struct agx_batch *same_batch = ctx->batch;
         start_vdm_bo = ctx->batch->vdm.bo;
         start_vdm_end = ctx->batch->vdm.end;
         emits = ctx->perf.vs_emits;
         draws_before = ctx->perf.draws;
         scissor_before = ctx->batch->scissor.size;
         dev->debug |= AGX_DBG_DIRTY;
         pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_large, &indirect_draw, 1);
         dev->debug = saved_debug;
         CHECK(ctx->batch == same_batch);
         CHECK(ctx->perf.draws == draws_before + large_count);
         CHECK(ctx->perf.vs_emits == emits + large_count);
         CHECK(ctx->batch->vdm.bo != start_vdm_bo ||
               ctx->batch->vdm.end != start_vdm_end);
         CHECK(ctx->batch->g17p_bind_tail_latched &&
               ctx->batch->g17p_have_latched_vs);
#ifndef NDEBUG
         CHECK(ctx->batch->scissor.size - scissor_before ==
               large_count * AGX_SCISSOR_LENGTH);
#else
         CHECK(ctx->batch->scissor.size - scissor_before >=
               2 * AGX_SCISSOR_LENGTH);
#endif
         CHECK(check_last_indexed_indirect_draw(ctx, large_last_va, true,
                                                large_count - 1u));

         /* 2) Large stride + non-zero offset on the fast path across a
          * STREAM_LINK, verifying last-draw parity with the fallback path. */
         start_vdm_bo = ctx->batch->vdm.bo;
         start_vdm_end = ctx->batch->vdm.end;
         emits = ctx->perf.vs_emits;
         draws_before = ctx->perf.draws;
         scissor_before = ctx->batch->scissor.size;
         pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_large, &indirect_draw, 1);
         CHECK(ctx->perf.draws == draws_before + large_count);
         CHECK(ctx->perf.vs_emits == emits + large_count);
         CHECK(ctx->batch->vdm.bo != start_vdm_bo ||
               ctx->batch->vdm.end != start_vdm_end);
         CHECK(ctx->batch->g17p_bind_tail_latched &&
               ctx->batch->g17p_have_latched_vs);
         CHECK((ctx->batch->scissor.size - scissor_before) <=
               4 * AGX_SCISSOR_LENGTH);
         CHECK(check_last_indexed_indirect_draw(ctx, large_last_va, true,
                                                large_count - 1u));

         /* 3) Mid-MDI fast path -> VDM STREAM_LINK -> forced fallback on batch
          * flush (> 100,000 draws) -> fast path recovery through the last draw. */
         CHECK(ctx->batch->draws < 98700u);
         struct agx_batch *pre_flush_batch = ctx->batch;
         const uint64_t pre_flush_generation =
            ctx->batches.generation[agx_batch_idx(pre_flush_batch)];
         ctx->batch->draws = 98700u;
         emits = ctx->perf.vs_emits;
         draws_before = ctx->perf.draws;
         pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_large, &indirect_draw, 1);
         CHECK(!ctx->any_faults);
         CHECK(ctx->batch &&
               (ctx->batch != pre_flush_batch ||
                ctx->batches.generation[agx_batch_idx(ctx->batch)] != pre_flush_generation));
         CHECK(ctx->batch->draws > 0 && ctx->batch->draws < large_count);
         CHECK(ctx->perf.draws == draws_before + large_count);
         CHECK(ctx->perf.vs_emits == emits + large_count);
         CHECK(ctx->batch->g17p_bind_tail_latched &&
               ctx->batch->g17p_have_latched_vs);
         CHECK(check_last_indexed_indirect_draw(ctx, large_last_va, true,
                                                large_count - 1u));

         /* 4) Runtime overflow and buffer-range clipping on both fast path and
          * forced fallback: 32-bit multiply wraparound (2 * 0x80000000u) and
          * trailing out-of-range draws must stop cleanly without emitting
          * wrapped or unowned addresses. */
         uint32_t small_args[3][5] = {
            {3, 1, 0, 0, 10},
            {3, 1, 0, 0, 11},
            {3, 1, 0, 0, 12},
         };
         struct pipe_resource *small_buf =
            pipe_buffer_create(pctx->screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                               PIPE_USAGE_DEFAULT, 64u);
         CHECK(small_buf);
         pipe_buffer_write(pctx, small_buf, 0, sizeof(small_args), small_args);
         const uint64_t small_va = agx_map_gpu(agx_resource(small_buf));

         struct pipe_draw_indirect_info mdi_wrap = {
            .buffer = small_buf,
            .offset = 0,
            .draw_count = 4,
            .stride = 0x80000000u,
         };
         struct pipe_draw_indirect_info mdi_oob = {
            .buffer = small_buf,
            .offset = 0,
            .draw_count = 5,
            .stride = 20u,
         };
         for (unsigned mode = 0; mode < 2; ++mode) {
            if (mode == 1)
               dev->debug |= AGX_DBG_DIRTY;
            draws_before = ctx->perf.draws;
            pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_wrap, &indirect_draw, 1);
            CHECK(ctx->perf.draws == draws_before + 1);
            CHECK(check_last_indexed_indirect_draw(ctx, small_va, true, 0));

            draws_before = ctx->perf.draws;
            pctx->draw_vbo(pctx, &mdi_info, 0, &mdi_oob, &indirect_draw, 1);
            CHECK(ctx->perf.draws == draws_before + 3);
            CHECK(check_last_indexed_indirect_draw(ctx, small_va + 40u, true,
                                                   2));
            dev->debug = saved_debug;
         }

         pipe_resource_reference(&small_buf, NULL);
         pipe_resource_reference(&large_buf, NULL);
      }
      pctx->bind_vs_state(pctx, s.vs);
      pctx->delete_vs_state(pctx, mdi_vs);
      pctx->bind_vertex_elements_state(pctx, s.ve);
      pctx->delete_vertex_elements_state(pctx, mdi_ve);
      pctx->set_vertex_buffers(pctx, 0, NULL);
      pipe_resource_reference(&vb, NULL);
      pipe_resource_reference(&mdi_buf, NULL);
      pipe_resource_reference(&ib, NULL);
   }

   /* Returning to an existing batch dirties state, including its VS. */
   struct agx_batch *first = ctx->batch;
   struct pipe_framebuffer_state fb = {.width = 32, .height = 16, .layers = 1};
   pctx->set_framebuffer_state(pctx, &fb);
   emits = ctx->perf.vs_emits;
   draw(pctx);
   CHECK(ctx->batch != first && ctx->perf.vs_emits == emits + 1);
   fb.width = 16;
   pctx->set_framebuffer_state(pctx, &fb);
   draw(pctx);
   CHECK(ctx->batch == first && ctx->perf.vs_emits == emits + 2);

   pctx->flush(pctx, NULL, PIPE_FLUSH_END_OF_FRAME);
   CHECK(!ctx->any_faults);
   CHECK(ctx->perf.frame == 1 && ctx->perf.draws == 0 &&
         ctx->perf.vs_emits == 0);
   draw(pctx);
   CHECK(ctx->perf.vs_emits == 1 && ctx->perf.draws == 1);
   pctx->destroy_query(pctx, occlusion);

   if (native_agx3) {
      /* Verify HAL200 compute Ioto loader template caching for both
       * precompiled clear_buffer dispatches and API compute dispatches. */
      struct agx_device *dev = agx_device(pctx->screen);
      const unsigned saved_debug = dev->debug;
      struct pipe_resource *cbuf =
         pipe_buffer_create(pctx->screen, PIPE_BIND_SHADER_BUFFER,
                            PIPE_USAGE_DEFAULT, 4096u);
      CHECK(cbuf);
      const uint32_t fill_val[4] = {0x11223344u, 0x55667788u, 0x99aabbcdu,
                                    0xdeadbeefu};
      const unsigned precomp_before = ctx->g17p_precomp_templates_generated;
      dev->debug |= AGX_DBG_VERIFY;
      for (unsigned k = 0; k < 16; ++k) {
         pctx->clear_buffer(pctx, cbuf, 0, 4096u, fill_val, sizeof(fill_val));
         pctx->flush(pctx, NULL, 0);
      }
      CHECK(ctx->g17p_precomp_templates_generated > precomp_before &&
            ctx->g17p_precomp_templates_generated <= precomp_before + 3);

      nir_builder cb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs-tpl");
      cb.shader->info.workgroup_size[0] = 32;
      cb.shader->info.workgroup_size[1] = 1;
      cb.shader->info.workgroup_size[2] = 1;
      cb.shader->info.num_ssbos = 1;
      nir_def *gid = nir_channel(&cb, nir_load_global_invocation_id(&cb, 32), 0);
      nir_store_ssbo(&cb, gid, nir_imm_int(&cb, 0),
                     nir_ishl_imm(&cb, gid, 2), .write_mask = 0x1,
                     .align_mul = 4);
      struct pipe_compute_state cs_state = {
         .ir_type = PIPE_SHADER_IR_NIR,
         .prog = cb.shader,
      };
      void *cs_cso = pctx->create_compute_state(pctx, &cs_state);
      CHECK(cs_cso);
      pctx->bind_compute_state(pctx, cs_cso);
      struct pipe_shader_buffer sb = {
         .buffer = cbuf,
         .buffer_offset = 0,
         .buffer_size = 4096u,
      };
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 0x1);
      struct pipe_grid_info grid = {
         .block = {32, 1, 1},
         .grid = {4, 1, 1},
      };
      for (unsigned k = 0; k < 16; ++k) {
         pctx->launch_grid(pctx, &grid);
         pctx->flush(pctx, NULL, 0);
      }
      struct agx_uncompiled_shader *cs_so = cs_cso;
      CHECK(cs_so->cached_cs[0] != NULL);
      CHECK(cs_so->cached_cs[0]->g17p_compute_templates_generated >= 1 &&
            cs_so->cached_cs[0]->g17p_compute_templates_generated <= 3);
      dev->debug = saved_debug;
      pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, NULL, 0);
      pctx->bind_compute_state(pctx, NULL);
      pctx->delete_compute_state(pctx, cs_cso);
      pipe_resource_reference(&cbuf, NULL);
   }

   finish_draw(pctx, &s);
   return true;
}

static bool
check_queries(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct draw_state s;
   CHECK(setup_draw(pctx, &s));
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(pq);
   struct agx_query *q = (void *)pq;
   union pipe_query_result result;
   CHECK(pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   CHECK(pctx->get_query_result(pctx, pq, false, &result) && result.u64 == 0);

   CHECK(pctx->begin_query(pctx, pq));
   draw(pctx);
   CHECK(pctx->end_query(pctx, pq));
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && agx_batch_is_active(batch));
   unsigned slot = agx_batch_idx(batch);
   uint64_t generation = ctx->batches.generation[slot];
   unsigned old_polls = polls, old_waits = waits;
   result.u64 = 0xdeadbeef;
   pctx->render_condition(pctx, pq, false, PIPE_RENDER_COND_NO_WAIT);
   CHECK(agx_render_condition_check_inner(ctx));
   pctx->render_condition(pctx, NULL, false, PIPE_RENDER_COND_WAIT);
   CHECK(agx_batch_is_active(batch) && waits == old_waits &&
         polls == old_polls);

   /* Availability must make progress even when the app never calls Flush.
    * Only the unsubmitted writer is submitted; the result stays untouched. */
   busy = true;
   CHECK(!pctx->get_query_result(pctx, pq, false, &result));
   CHECK(agx_batch_is_submitted(batch) && result.u64 == 0xdeadbeef);
   CHECK(waits == old_waits && ctx->batches.generation[slot] == generation);
   uint64_t seqid = ctx->flush_last_seqid;
   old_polls = polls;
   CHECK(!pctx->get_query_result(pctx, pq, false, &result));
   CHECK(result.u64 == 0xdeadbeef && polls == old_polls + 1 &&
         waits == old_waits && ctx->flush_last_seqid == seqid);
   CHECK(ctx->batches.generation[slot] == generation &&
         ctx->perf.query_waits == 0);

   /* The next poll retires the batch without a blocking wait. */
   *(uint64_t *)q->ptr.cpu = 7;
   busy = false;
   CHECK(pctx->get_query_result(pctx, pq, false, &result) && result.u64 == 7);
   CHECK(ctx->batches.generation[slot] != generation && waits == old_waits);
   CHECK(!agx_batch_is_submitted(batch) && ctx->perf.query_waits == 0);
   CHECK(pctx->get_query_result(pctx, pq, true, &result) && waits == old_waits);

   /* A reused slot must not make an already retired query busy again. */
   draw(pctx);
   CHECK(pctx->get_query_result(pctx, pq, false, &result) && result.u64 == 7);
   CHECK(ctx->batch && agx_batch_is_active(ctx->batch));

   /* A blocking read submits the active writer exactly when necessary. */
   CHECK(pctx->begin_query(pctx, pq));
   draw(pctx);
   CHECK(pctx->end_query(pctx, pq));
   busy = true;
   CHECK(pctx->get_query_result(pctx, pq, true, &result));
   CHECK(waits == old_waits + 1 && ctx->perf.query_waits == 1);
   CHECK(pctx->get_query_result(pctx, pq, true, &result));
   CHECK(waits == old_waits + 1 && ctx->perf.query_waits == 1);
   pctx->destroy_query(pctx, pq);

   /* Timer queries can have several writer batches. Retiring one must not
    * publish a partial CPU result or miss the remaining writer. */
   pq = pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq));
   draw(pctx);
   struct agx_batch *first = ctx->batch;
   unsigned first_slot = agx_batch_idx(first);
   uint64_t first_generation = ctx->batches.generation[first_slot];
   struct pipe_framebuffer_state fb = {.width = 32, .height = 16, .layers = 1};
   pctx->set_framebuffer_state(pctx, &fb);
   draw(pctx);
   struct agx_batch *second = ctx->batch;
   CHECK(second != first && pctx->end_query(pctx, pq));
   unsigned second_slot = agx_batch_idx(second);
   uint64_t second_generation = ctx->batches.generation[second_slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(first) && agx_batch_is_submitted(second));
   struct agx_timestamps *timestamps = agx_bo_map(ctx->timestamps);
   timestamps[first_slot].vtx_start = 100;
   timestamps[first_slot].frag_end = 200;
   timestamps[second_slot].vtx_start = 150;
   timestamps[second_slot].frag_end = 500;
   old_waits = waits;
   ready_polls = 1;
   result.u64 = 0xdeadbeef;
   CHECK(!pctx->get_query_result(pctx, pq, false, &result));
   CHECK(result.u64 == 0xdeadbeef && waits == old_waits);
   CHECK((ctx->batches.generation[first_slot] != first_generation) !=
         (ctx->batches.generation[second_slot] != second_generation));
   busy = false;
   CHECK(pctx->get_query_result(pctx, pq, false, &result));
   CHECK(ctx->batches.generation[first_slot] != first_generation &&
         ctx->batches.generation[second_slot] != second_generation);
   CHECK(waits == old_waits);
   CHECK(result.u64 == agx_gpu_timestamp_to_ns(agx_device(pctx->screen), 400));

   /* The CPU timer-query buffer fallback must also honor PIPE_QUERY_WAIT. */
   struct pipe_resource *buffer =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(buffer && pctx->begin_query(pctx, pq));
   draw(pctx);
   batch = ctx->batch;
   CHECK(pctx->end_query(pctx, pq));
   uint64_t marker = 0xdeadbeef, copied;
   pipe_buffer_write(pctx, buffer, 0, sizeof(marker), &marker);
   busy = true;
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0, buffer,
                                   0);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == marker && agx_batch_is_submitted(batch) &&
         waits == old_waits);
   seqid = ctx->flush_last_seqid;
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, -1, buffer,
                                   0);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == 0 && ctx->flush_last_seqid == seqid && waits == old_waits);
   timestamps[agx_batch_idx(batch)].vtx_start = 10;
   timestamps[agx_batch_idx(batch)].frag_end = 30;
   busy = false;
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, -1, buffer,
                                   0);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == 1 && waits == old_waits);
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0, buffer,
                                   0);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == agx_gpu_timestamp_to_ns(agx_device(pctx->screen), 20));
   CHECK(waits == old_waits);
   pipe_resource_reference(&buffer, NULL);
   pctx->destroy_query(pctx, pq);

   /* Empty TIME_ELAPSED query (no GPU batches recorded between begin/end) must
    * return 0 ns rather than underflowing (0 - UINT64_MAX) into 1 tick. */
   pq = pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   result.u64 = 0xdeadbeef;
   CHECK(pctx->get_query_result(pctx, pq, false, &result) && result.u64 == 0);
   pctx->destroy_query(pctx, pq);

   /* Non-timer get_query_result_resource() without PIPE_QUERY_WAIT must leave
    * the destination query buffer untouched while the writer batch is busy,
    * and write the result once available without queueing a GPU copy batch. */
   pq = pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   buffer = pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                               PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(pq && buffer && pctx->begin_query(pctx, pq));
   draw(pctx);
   batch = ctx->batch;
   CHECK(batch && pctx->end_query(pctx, pq));
   q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 123;
   marker = 0xfeedfacecafebeefULL;
   pipe_buffer_write(pctx, buffer, 0, sizeof(marker), &marker);
   busy = true;
   old_waits = waits;
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0, buffer,
                                   0);
   CHECK(agx_batch_is_submitted(batch) && waits == old_waits);
   CHECK(!ctx->batch);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == marker && waits == old_waits);
   busy = false;
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0, buffer,
                                   0);
   pipe_buffer_read(pctx, buffer, 0, sizeof(copied), &copied);
   CHECK(copied == 123 && waits == old_waits);
   pipe_resource_reference(&buffer, NULL);
   pctx->destroy_query(pctx, pq);

   /* GPU get_query_result_resource(PIPE_QUERY_WAIT) must pin the query BO on
    * the compute copy batch and track the copy as a reader (not writer) so
    * completed queries remain immediately available for availability checks
    * and no-wait reads while the copy is in flight, yet reusing or destroying
    * the query still syncs the copy before mutating or freeing storage. */
   pq = pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   buffer = pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                               PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   struct pipe_resource *avail_buf = pipe_buffer_create(
      pctx->screen, PIPE_BIND_QUERY_BUFFER, PIPE_USAGE_DEFAULT,
      sizeof(uint64_t));
   struct pipe_resource *nowait_buf = pipe_buffer_create(
      pctx->screen, PIPE_BIND_QUERY_BUFFER, PIPE_USAGE_DEFAULT,
      sizeof(uint64_t));
   CHECK(pq && buffer && avail_buf && nowait_buf);
   q = (void *)pq;
   CHECK(q->bo && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   *(uint64_t *)q->ptr.cpu = 777;
   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U64, 0, buffer, 0);
   struct agx_batch *copy_batch = ctx->batch;
   CHECK(copy_batch && agx_batch_is_compute(copy_batch));
   CHECK(agx_batch_uses_bo(copy_batch, q->bo));
   unsigned copy_slot = agx_batch_idx(copy_batch);
   uint64_t copy_gen = ctx->batches.generation[copy_slot];
   CHECK(q->reader_generation[copy_slot] == copy_gen);
   CHECK(q->writer_generation[copy_slot] != copy_gen);
   busy = true;
   old_waits = waits;
   /* Availability and no-wait retrieval must succeed while copy_batch is busy. */
   result.u64 = 0;
   CHECK(pctx->get_query_result(pctx, pq, false, &result) && result.u64 == 777);
   CHECK(waits == old_waits);
   copied = 0xdeadbeefULL;
   pipe_buffer_write(pctx, avail_buf, 0, sizeof(copied), &copied);
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, -1,
                                   avail_buf, 0);
   pipe_buffer_read(pctx, avail_buf, 0, sizeof(copied), &copied);
   CHECK(copied == 1 && waits == old_waits);
   copied = 0xdeadbeefULL;
   pipe_buffer_write(pctx, nowait_buf, 0, sizeof(copied), &copied);
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0,
                                   nowait_buf, 0);
   pipe_buffer_read(pctx, nowait_buf, 0, sizeof(copied), &copied);
   CHECK(copied == 777 && waits == old_waits);
   /* Reusing the query must still sync the pending copy batch before zeroing. */
   CHECK(pctx->begin_query(pctx, pq));
   CHECK(waits == old_waits + 1 &&
         ctx->batches.generation[copy_slot] != copy_gen);
   CHECK(pctx->end_query(pctx, pq));
   pipe_resource_reference(&nowait_buf, NULL);
   pipe_resource_reference(&avail_buf, NULL);
   pipe_resource_reference(&buffer, NULL);
   pctx->destroy_query(pctx, pq);

   /* Destroying an occlusion query with an in-flight GPU result copy must also
    * sync the reader copy batch before freeing its slot back to ctx->oq. */
   pq = pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   buffer = pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                               PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(pq && buffer && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   q = (void *)pq;
   busy = false;
   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U64, 0, buffer, 0);
   copy_batch = ctx->batch;
   CHECK(copy_batch && agx_batch_is_compute(copy_batch));
   copy_slot = agx_batch_idx(copy_batch);
   copy_gen = ctx->batches.generation[copy_slot];
   CHECK(q->reader_generation[copy_slot] == copy_gen);
   busy = true;
   old_waits = waits;
   pctx->destroy_query(pctx, pq);
   CHECK(waits == old_waits + 1 &&
         ctx->batches.generation[copy_slot] != copy_gen);
   pipe_resource_reference(&buffer, NULL);

   /* Reusing a PIPE_QUERY_TIMESTAMP query via end_query() while an earlier
    * writer batch is still unretired must sync that writer before overwriting
    * the CPU timestamp and attaching new batches. */
   pq = pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(pq);
   q = (void *)pq;
   draw(pctx);
   batch = ctx->batch;
   CHECK(batch);
   slot = agx_batch_idx(batch);
   generation = ctx->batches.generation[slot];
   CHECK(pctx->end_query(pctx, pq));
   CHECK(q->writer_generation[slot] == generation);
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));
   old_waits = waits;
   CHECK(pctx->end_query(pctx, pq));
   CHECK(waits == old_waits + 1 && ctx->batches.generation[slot] != generation);
   pctx->destroy_query(pctx, pq);

   finish_draw(pctx, &s);
   return true;
}

static bool
check_query_qbo_clamp(struct pipe_context *pctx)
{
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_resource *buffer =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(pq && buffer && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));

   struct agx_query *q = (void *)pq;
   const uint64_t high_vals[] = {
      (uint64_t)INT64_MAX + 1,
      UINT64_MAX,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(high_vals); ++i) {
      *(uint64_t *)q->ptr.cpu = high_vals[i];

      /* I32 must saturate unsigned 64-bit results > INT64_MAX to INT32_MAX,
       * not wrap negative and clamp to INT32_MIN. */
      int32_t i32 = 0;
      pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_I32, 0,
                                      buffer, 0);
      pipe_buffer_read(pctx, buffer, 0, sizeof(i32), &i32);
      CHECK(i32 == INT32_MAX);

      /* U32 must saturate to UINT32_MAX. */
      uint32_t u32 = 0;
      pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U32, 0,
                                      buffer, 0);
      pipe_buffer_read(pctx, buffer, 0, sizeof(u32), &u32);
      CHECK(u32 == UINT32_MAX);

      /* I64 must saturate unsigned 64-bit results > INT64_MAX to INT64_MAX. */
      int64_t i64 = 0;
      pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_I64, 0,
                                      buffer, 0);
      pipe_buffer_read(pctx, buffer, 0, sizeof(i64), &i64);
      CHECK(i64 == INT64_MAX);

      /* U64 must preserve the full unsigned 64-bit value. */
      uint64_t u64 = 0;
      pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U64, 0,
                                      buffer, 0);
      pipe_buffer_read(pctx, buffer, 0, sizeof(u64), &u64);
      CHECK(u64 == high_vals[i]);
   }

   pipe_resource_reference(&buffer, NULL);
   pctx->destroy_query(pctx, pq);
   return true;
}

static bool
check_query_oob_index(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   const struct {
      unsigned type;
      unsigned oob_index;
   } cases[] = {
      {PIPE_QUERY_PRIMITIVES_GENERATED, ARRAY_SIZE(ctx->prims_generated)},
      {PIPE_QUERY_PRIMITIVES_EMITTED, ARRAY_SIZE(ctx->tf_prims_generated)},
      {PIPE_QUERY_SO_OVERFLOW_PREDICATE, ARRAY_SIZE(ctx->tf_overflow)},
      {PIPE_QUERY_PIPELINE_STATISTICS_SINGLE,
       ARRAY_SIZE(ctx->pipeline_statistics)},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct pipe_query *pq =
         pctx->create_query(pctx, cases[i].type, cases[i].oob_index);
      if (pq)
         pctx->destroy_query(pctx, pq);
      CHECK(!pq);
   }

   return true;
}

static bool
check_query_oob_buffer(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_resource *buffer =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(pq && buffer && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   *(uint64_t *)((struct agx_query *)pq)->ptr.cpu = 99;

   const uint64_t sentinel = 0xdeadbeefcafebabeULL;
   pipe_buffer_write(pctx, buffer, 0, sizeof(sentinel), &sentinel);
   pctx->flush(pctx, NULL, 0);
   CHECK(!ctx->batch);

   /* Out-of-bounds offsets (including straddling the buffer end and 32-bit
    * offset + size wraparound) must be rejected without touching the buffer or
    * queueing a GPU copy batch. */
   const struct {
      enum pipe_query_flags flags;
      enum pipe_query_value_type type;
      unsigned offset;
   } oob[] = {
      {PIPE_QUERY_WAIT, PIPE_QUERY_TYPE_U32, 8},
      {PIPE_QUERY_WAIT, PIPE_QUERY_TYPE_U32, 6},
      {PIPE_QUERY_WAIT, PIPE_QUERY_TYPE_U64, 4},
      {PIPE_QUERY_WAIT, PIPE_QUERY_TYPE_U32, UINT32_MAX - 2},
      {0, PIPE_QUERY_TYPE_U32, 8},
      {0, PIPE_QUERY_TYPE_U32, 6},
      {0, PIPE_QUERY_TYPE_U64, 4},
      {0, PIPE_QUERY_TYPE_U32, UINT32_MAX - 2},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(oob); ++i) {
      pctx->get_query_result_resource(pctx, pq, oob[i].flags, oob[i].type, 0,
                                      buffer, oob[i].offset);
      CHECK(!ctx->batch);
   }

   uint64_t readback = 0;
   pipe_buffer_read(pctx, buffer, 0, sizeof(readback), &readback);
   CHECK(readback == sentinel);

   pipe_resource_reference(&buffer, NULL);
   pctx->destroy_query(pctx, pq);
   return true;
}

static bool
check_query_destroy_active(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct draw_state s = {0};
   CHECK(setup_draw(pctx, &s));

   struct pipe_query *oq =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   struct pipe_query *pg =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_query *te =
      pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
   struct pipe_query *ps =
      pctx->create_query(pctx, PIPE_QUERY_PIPELINE_STATISTICS_SINGLE, 0);
   CHECK(oq && pg && te && ps);

   CHECK(pctx->begin_query(pctx, oq) && pctx->begin_query(pctx, pg) &&
         pctx->begin_query(pctx, te) && pctx->begin_query(pctx, ps));
   pctx->render_condition(pctx, oq, false, PIPE_RENDER_COND_WAIT);
   CHECK(ctx->occlusion_query == (void *)oq &&
         ctx->prims_generated[0] == (void *)pg &&
         ctx->time_elapsed == (void *)te &&
         ctx->pipeline_statistics[0] == (void *)ps &&
         ctx->cond_query == oq);

   /* Destroying active / render-condition queries must clear context pointers
    * so subsequent draws cannot dereference freed query structs. */
   pctx->destroy_query(pctx, oq);
   pctx->destroy_query(pctx, pg);
   pctx->destroy_query(pctx, te);
   pctx->destroy_query(pctx, ps);
   CHECK(!ctx->occlusion_query && !ctx->prims_generated[0] &&
         !ctx->time_elapsed && !ctx->pipeline_statistics[0] &&
         !ctx->cond_query);

   draw(pctx);
   pctx->flush(pctx, NULL, 0);
   finish_draw(pctx, &s);
   return true;
}

static bool
check_query_cond_inverted(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));

   struct agx_query *q = (void *)pq;

   /* Multi-sample pass (count = 5) with inverted condition (condition = true):
    * must SKIP rendering (return false), not compare 5 != 1 -> true. */
   *(uint64_t *)q->ptr.cpu = 5;
   pctx->render_condition(pctx, pq, true, PIPE_RENDER_COND_WAIT);
   CHECK(!agx_render_condition_check(ctx));

   /* Non-inverted with count = 5 must RENDER (return true). */
   pctx->render_condition(pctx, pq, false, PIPE_RENDER_COND_WAIT);
   CHECK(agx_render_condition_check(ctx));

   /* Zero samples with inverted condition must RENDER (return true). */
   *(uint64_t *)q->ptr.cpu = 0;
   pctx->render_condition(pctx, pq, true, PIPE_RENDER_COND_WAIT);
   CHECK(agx_render_condition_check(ctx));

   /* Zero samples with non-inverted condition must SKIP (return false). */
   pctx->render_condition(pctx, pq, false, PIPE_RENDER_COND_WAIT);
   CHECK(!agx_render_condition_check(ctx));

   pctx->render_condition(pctx, NULL, false, 0);
   pctx->destroy_query(pctx, pq);
   return true;
}

static bool
check_query_unsupported_type(struct pipe_context *pctx)
{
   const unsigned unsupported[] = {
      PIPE_QUERY_GPU_FINISHED,
      PIPE_QUERY_PIPELINE_STATISTICS,
      PIPE_QUERY_TIMESTAMP_DISJOINT,
      PIPE_QUERY_DRIVER_SPECIFIC,
      999u,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(unsupported); ++i) {
      struct pipe_query *pq = pctx->create_query(pctx, unsupported[i], 0);
      if (pq)
         pctx->destroy_query(pctx, pq);
      CHECK(!pq);
   }
   return true;
}

static bool
check_query_end_mismatch(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *oq1 =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   struct pipe_query *oq2 =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   struct pipe_query *pg1 =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   struct pipe_query *pg2 =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(oq1 && oq2 && pg1 && pg2);

   CHECK(pctx->begin_query(pctx, oq1));
   CHECK(pctx->begin_query(pctx, pg1));
   CHECK(ctx->occlusion_query == (void *)oq1);
   CHECK(ctx->prims_generated[0] == (void *)pg1);

   /* Ending a different, inactive query must not clobber the active slot. */
   pctx->end_query(pctx, oq2);
   pctx->end_query(pctx, pg2);
   CHECK(ctx->occlusion_query == (void *)oq1);
   CHECK(ctx->prims_generated[0] == (void *)pg1);

   CHECK(pctx->end_query(pctx, oq1));
   CHECK(pctx->end_query(pctx, pg1));
   CHECK(!ctx->occlusion_query && !ctx->prims_generated[0]);

   pctx->destroy_query(pctx, oq1);
   pctx->destroy_query(pctx, oq2);
   pctx->destroy_query(pctx, pg1);
   pctx->destroy_query(pctx, pg2);
   return true;
}

static bool
check_query_qbo_nonbuffer(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   *(uint64_t *)((struct agx_query *)pq)->ptr.cpu = 0x12345678u;

   /* Non-PIPE_BUFFER target (2D texture) must be ignored without queueing a
    * GPU copy batch or calling buffer_subdata on a texture. */
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *tex = pctx->screen->resource_create(pctx->screen, &templ);
   CHECK(tex);
   pctx->flush(pctx, NULL, 0);
   CHECK(!ctx->batch);
   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U32, 0, tex, 0);
   CHECK(!ctx->batch);
   pctx->get_query_result_resource(pctx, pq, 0, PIPE_QUERY_TYPE_U32, 0, tex, 0);
   CHECK(!ctx->batch);
   pipe_resource_reference(&tex, NULL);

   /* Invalid result_type must be rejected without modifying the buffer. */
   struct pipe_resource *buf =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, 16);
   CHECK(buf);
   const uint64_t sentinel[2] = {0xdeadbeefcafebabeULL, 0x1122334455667788ULL};
   pipe_buffer_write(pctx, buf, 0, sizeof(sentinel), sentinel);
   pctx->flush(pctx, NULL, 0);
   CHECK(!ctx->batch);

   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   (enum pipe_query_value_type)99, 0, buf, 0);
   CHECK(!ctx->batch);
   uint64_t rb[2] = {0, 0};
   pipe_buffer_read(pctx, buf, 0, sizeof(rb), rb);
   CHECK(rb[0] == sentinel[0] && rb[1] == sentinel[1]);

   /* Unaligned offset (offset=2 for U32) must fall back to CPU instead of
    * issuing an unaligned GPU store. */
   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U32, 0, buf, 2);
   CHECK(!ctx->batch);
   uint32_t unaligned_val = 0;
   pipe_buffer_read(pctx, buf, 2, sizeof(unaligned_val), &unaligned_val);
   CHECK(unaligned_val == 0x12345678u);

   pipe_resource_reference(&buf, NULL);
   pctx->destroy_query(pctx, pq);
   return true;
}

static bool
check_query_null_args(struct pipe_context *pctx)
{
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq);
   struct pipe_resource *buf =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, 8);
   CHECK(buf);

   pctx->destroy_query(pctx, NULL);
   CHECK(!pctx->begin_query(pctx, NULL));
   CHECK(!pctx->end_query(pctx, NULL));
   union pipe_query_result res = {0};
   CHECK(!pctx->get_query_result(pctx, NULL, true, &res));
   CHECK(!pctx->get_query_result(pctx, pq, true, NULL));
   pctx->get_query_result_resource(pctx, NULL, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U32, 0, buf, 0);

   pipe_resource_reference(&buf, NULL);
   pctx->destroy_query(pctx, pq);
   return true;
}

static bool
check_query_flushed_wait_err(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   struct agx_query *q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 42;

   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   uint64_t saved_gen = ctx->batches.query_state[0].generation;
   bool saved_sub = ctx->batches.query_state[0].submitted;
   bool saved_quar = ctx->batches.query_state[0].quarantined;
   uint32_t saved_sync = ctx->batches.query_state[0].syncobj;

   ctx->tc = &fake_tc;
   q->base.flushed = true;
   q->writer_generation[0] = 777;
   ctx->batches.query_state[0].generation = 777;
   ctx->batches.query_state[0].submitted = true;
   ctx->batches.query_state[0].quarantined = false;
   ctx->batches.query_state[0].syncobj = 1;

   /* Transient -EINTR on zero-timeout poll must retry and succeed without
    * hitting assert(!ret || ret == -ETIME). */
   union pipe_query_result res = {0};
   wait_err_once = -EINTR;
   bool ok_eintr = pctx->get_query_result(pctx, pq, false, &res);

   /* Fatal syncobj error must fail cleanly (return false) without aborting or
    * spinning forever. */
   wait_err_always = -ENOENT;
   bool ok_err = pctx->get_query_result(pctx, pq, true, &res);
   wait_err_always = 0;

   ctx->tc = saved_tc;
   ctx->batches.query_state[0].generation = saved_gen;
   ctx->batches.query_state[0].submitted = saved_sub;
   ctx->batches.query_state[0].quarantined = saved_quar;
   ctx->batches.query_state[0].syncobj = saved_sync;
   q->writer_generation[0] = UINT64_MAX;
   q->base.flushed = false;

   pctx->destroy_query(pctx, pq);
   CHECK(ok_eintr && res.u64 == 42 && !ok_err);
   return true;
}

static void
fail_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *addr, size_t len)
{
   bo->_map = NULL;
}

static bool
check_query_flushed_null_ts(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);
   if (!pctx->screen->caps.query_timestamp)
      return true;

   struct pipe_query *pq = pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(pq);
   struct agx_query *q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 12345;

   struct agx_bo fake_ts = {.dev = dev, ._map = NULL};
   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   struct agx_bo *saved_ts = ctx->timestamps;
   void (*saved_mmap)(struct agx_device *, struct agx_bo *, void *, size_t) =
      dev->ops.bo_mmap;
   uint64_t saved_gen = ctx->batches.query_state[0].generation;
   bool saved_sub = ctx->batches.query_state[0].submitted;
   bool saved_quar = ctx->batches.query_state[0].quarantined;
   bool saved_vdm = ctx->batches.query_state[0].has_vdm;
   uint32_t saved_sync = ctx->batches.query_state[0].syncobj;

   ctx->tc = &fake_tc;
   ctx->timestamps = &fake_ts;
   dev->ops.bo_mmap = fail_bo_mmap;
   q->base.flushed = true;
   q->writer_generation[0] = 888;
   ctx->batches.query_state[0].generation = 888;
   ctx->batches.query_state[0].submitted = true;
   ctx->batches.query_state[0].quarantined = false;
   ctx->batches.query_state[0].has_vdm = true;
   ctx->batches.query_state[0].syncobj = 1;

   union pipe_query_result res = {0};
   bool ok = pctx->get_query_result(pctx, pq, false, &res);

   dev->ops.bo_mmap = saved_mmap;
   ctx->timestamps = saved_ts;
   ctx->tc = saved_tc;
   ctx->batches.query_state[0].generation = saved_gen;
   ctx->batches.query_state[0].submitted = saved_sub;
   ctx->batches.query_state[0].quarantined = saved_quar;
   ctx->batches.query_state[0].has_vdm = saved_vdm;
   ctx->batches.query_state[0].syncobj = saved_sync;
   q->writer_generation[0] = UINT64_MAX;
   q->base.flushed = false;

   pctx->destroy_query(pctx, pq);
   CHECK(ok);
   return true;
}

static bool
check_query_flushed_libdrm_etime(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   struct agx_query *q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 99;

   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   uint64_t saved_gen = ctx->batches.query_state[0].generation;
   bool saved_sub = ctx->batches.query_state[0].submitted;
   bool saved_quar = ctx->batches.query_state[0].quarantined;
   uint32_t saved_sync = ctx->batches.query_state[0].syncobj;

   ctx->tc = &fake_tc;
   q->base.flushed = true;
   q->writer_generation[0] = 778;
   ctx->batches.query_state[0].generation = 778;
   ctx->batches.query_state[0].submitted = true;
   ctx->batches.query_state[0].quarantined = false;
   ctx->batches.query_state[0].syncobj = 1;

   /* Standard libdrm returns -1 with errno == ETIME on a busy zero-timeout
    * poll; a blocking read must recognize ETIME and wait until completion. */
   union pipe_query_result res = {0};
   waits = 0;
   busy = true;
   busy_libdrm_errno = true;
   bool ok_wait = pctx->get_query_result(pctx, pq, true, &res);
   unsigned waited = waits;

   /* Non-blocking poll on -1 + errno == ETIME returns false cleanly. */
   busy = true;
   bool ok_nowait = pctx->get_query_result(pctx, pq, false, &res);
   busy = false;
   busy_libdrm_errno = false;

   ctx->tc = saved_tc;
   ctx->batches.query_state[0].generation = saved_gen;
   ctx->batches.query_state[0].submitted = saved_sub;
   ctx->batches.query_state[0].quarantined = saved_quar;
   ctx->batches.query_state[0].syncobj = saved_sync;
   q->writer_generation[0] = UINT64_MAX;
   q->base.flushed = false;

   pctx->destroy_query(pctx, pq);
   CHECK(ok_wait && waited >= 1 && res.u64 == 99 && !ok_nowait);
   return true;
}

static bool
check_query_flushed_libdrm_eintr(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   struct agx_query *q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 77;

   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   uint64_t saved_gen = ctx->batches.query_state[0].generation;
   bool saved_sub = ctx->batches.query_state[0].submitted;
   bool saved_quar = ctx->batches.query_state[0].quarantined;
   uint32_t saved_sync = ctx->batches.query_state[0].syncobj;

   ctx->tc = &fake_tc;
   q->base.flushed = true;
   q->writer_generation[0] = 779;
   ctx->batches.query_state[0].generation = 779;
   ctx->batches.query_state[0].submitted = true;
   ctx->batches.query_state[0].quarantined = false;
   ctx->batches.query_state[0].syncobj = 1;

   /* Standard libdrm -1 + errno == EINTR on zero-timeout poll must retry. */
   union pipe_query_result res_poll = {0};
   wait_err_once = -1;
   wait_errno_once = EINTR;
   bool ok_poll = pctx->get_query_result(pctx, pq, false, &res_poll);

   /* Standard libdrm -1 + errno == EINTR on blocking wait must retry. */
   union pipe_query_result res_wait = {0};
   waits = 0;
   busy = true;
   busy_libdrm_errno = true;
   wait_blocking_err_once = -1;
   wait_blocking_errno_once = EINTR;
   bool ok_wait = pctx->get_query_result(pctx, pq, true, &res_wait);
   unsigned waited = waits;

   /* Standard libdrm -1 + errno == ENOENT must fail cleanly without hanging. */
   union pipe_query_result res_err = {0};
   wait_err_always = -1;
   wait_errno_always = ENOENT;
   bool ok_err = pctx->get_query_result(pctx, pq, true, &res_err);
   wait_err_always = 0;
   wait_errno_always = 0;
   busy = false;
   busy_libdrm_errno = false;

   ctx->tc = saved_tc;
   ctx->batches.query_state[0].generation = saved_gen;
   ctx->batches.query_state[0].submitted = saved_sub;
   ctx->batches.query_state[0].quarantined = saved_quar;
   ctx->batches.query_state[0].syncobj = saved_sync;
   q->writer_generation[0] = UINT64_MAX;
   q->base.flushed = false;

   pctx->destroy_query(pctx, pq);
   CHECK(ok_poll && res_poll.u64 == 77);
   CHECK(ok_wait && waited >= 1 && res_wait.u64 == 77);
   CHECK(!ok_err);
   return true;
}

static bool
check_query_flushed_zero_syncobj(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   struct agx_query *q = (void *)pq;
   *(uint64_t *)q->ptr.cpu = 55;

   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   uint64_t saved_gen = ctx->batches.query_state[0].generation;
   bool saved_sub = ctx->batches.query_state[0].submitted;
   bool saved_quar = ctx->batches.query_state[0].quarantined;
   uint32_t saved_sync = ctx->batches.query_state[0].syncobj;

   ctx->tc = &fake_tc;
   q->base.flushed = true;
   q->writer_generation[0] = 780;
   ctx->batches.query_state[0].generation = 780;
   ctx->batches.query_state[0].submitted = true;
   ctx->batches.query_state[0].quarantined = false;
   ctx->batches.query_state[0].syncobj = 0;

   union pipe_query_result res = {0};
   wait_saw_zero_handle = false;
   bool ok = pctx->get_query_result(pctx, pq, true, &res);

   ctx->tc = saved_tc;
   ctx->batches.query_state[0].generation = saved_gen;
   ctx->batches.query_state[0].submitted = saved_sub;
   ctx->batches.query_state[0].quarantined = saved_quar;
   ctx->batches.query_state[0].syncobj = saved_sync;
   q->writer_generation[0] = UINT64_MAX;
   q->base.flushed = false;

   pctx->destroy_query(pctx, pq);
   CHECK(!ok && !wait_saw_zero_handle);
   return true;
}

static bool
check_query_fresh_zero_init(struct pipe_context *pctx)
{
   /* Recycled occlusion query slots must start zeroed before begin_query(). */
   struct pipe_query *oq1 =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(oq1);
   struct agx_query *q1 = (void *)oq1;
   uint64_t oq_gpu = q1->ptr.gpu;
   *(uint64_t *)q1->ptr.cpu = 0xdeadbeefcafebabeULL;
   pctx->destroy_query(pctx, oq1);

   struct pipe_query *oq2 =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(oq2);
   struct agx_query *q2 = (void *)oq2;
   CHECK(q2->ptr.gpu == oq_gpu);
   uint64_t oq2_val = *(uint64_t *)q2->ptr.cpu;
   pctx->destroy_query(pctx, oq2);
   CHECK(oq2_val == 0);

   /* Recycled non-occlusion query BOs must also initialize both words cleanly. */
   struct pipe_query *pg1 =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pg1);
   uint64_t *pg1_ptr = ((struct agx_query *)pg1)->ptr.cpu;
   pg1_ptr[0] = 0x1122334455667788ULL;
   pg1_ptr[1] = 0x99aabbccddeeff00ULL;
   pctx->destroy_query(pctx, pg1);

   struct pipe_query *pg2 =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pg2);
   uint64_t *pg2_ptr = ((struct agx_query *)pg2)->ptr.cpu;
   uint64_t pg2_w0 = pg2_ptr[0];
   uint64_t pg2_w1 = pg2_ptr[1];
   pctx->destroy_query(pctx, pg2);
   CHECK(pg2_w0 == 0 && pg2_w1 == 0);

   if (pctx->screen->caps.query_time_elapsed) {
      struct pipe_query *te1 =
         pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
      CHECK(te1);
      uint64_t *te1_ptr = ((struct agx_query *)te1)->ptr.cpu;
      te1_ptr[0] = 0xabcdef0123456789ULL;
      te1_ptr[1] = 0x1234ULL;
      pctx->destroy_query(pctx, te1);

      struct pipe_query *te2 =
         pctx->create_query(pctx, PIPE_QUERY_TIME_ELAPSED, 0);
      CHECK(te2);
      uint64_t *te2_ptr = ((struct agx_query *)te2)->ptr.cpu;
      uint64_t te2_w0 = te2_ptr[0];
      uint64_t te2_w1 = te2_ptr[1];
      pctx->destroy_query(pctx, te2);
      CHECK(te2_w0 == 0 && te2_w1 == UINT64_MAX);
   }

   return true;
}

static bool
check_query_qbo_batch_fallback(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);
   struct pipe_query *pq =
      pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_GENERATED, 0);
   CHECK(pq && pctx->begin_query(pctx, pq) && pctx->end_query(pctx, pq));
   *(uint64_t *)((struct agx_query *)pq)->ptr.cpu = 0x55aa1234u;

   struct pipe_resource *buf =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, 16);
   CHECK(buf);
   const uint32_t sentinel = 0xdeadbeefu;
   pipe_buffer_write(pctx, buf, 0, sizeof(sentinel), &sentinel);
   pctx->flush(pctx, NULL, 0);
   CHECK(!ctx->batch);

   /* Force agx_get_compute_batch() to return NULL by marking every batch slot
    * submitted + quarantined (with valid empty BO sets as real submitted slots
    * carry). QBO wait read must fall back to CPU instead of silently leaving
    * the destination buffer untouched. */
   struct set *empty_bo_set = _mesa_pointer_set_create(NULL);
   CHECK(empty_bo_set);
   BITSET_DECLARE(saved_submitted, AGX_MAX_BATCHES);
   bool saved_slot_quar[AGX_MAX_BATCHES];
   struct set *saved_bo_set[AGX_MAX_BATCHES];
   memcpy(saved_submitted, ctx->batches.submitted, sizeof(saved_submitted));
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      saved_slot_quar[i] = ctx->batches.slots[i].submit_quarantined;
      saved_bo_set[i] = ctx->batches.slots[i].bo_list.set;
      BITSET_SET(ctx->batches.submitted, i);
      ctx->batches.slots[i].submit_quarantined = true;
      if (!ctx->batches.slots[i].bo_list.set)
         ctx->batches.slots[i].bo_list.set = empty_bo_set;
   }
   bool saved_ctx_quar = ctx->submit_quarantined;
   bool saved_screen_quar = p_atomic_read(&screen->submit_quarantined);
   bool saved_faults = p_atomic_read(&ctx->any_faults);

   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U32, 0, buf, 0);

   memcpy(ctx->batches.submitted, saved_submitted, sizeof(saved_submitted));
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      ctx->batches.slots[i].submit_quarantined = saved_slot_quar[i];
      ctx->batches.slots[i].bo_list.set = saved_bo_set[i];
   }
   ctx->submit_quarantined = saved_ctx_quar;
   p_atomic_set(&screen->submit_quarantined, saved_screen_quar);
   p_atomic_set(&ctx->any_faults, saved_faults);
   _mesa_set_destroy(empty_bo_set, NULL);

   uint32_t got = 0;
   pipe_buffer_read(pctx, buf, 0, sizeof(got), &got);
   pipe_resource_reference(&buf, NULL);
   pctx->destroy_query(pctx, pq);
   CHECK(got == 0x55aa1234u);
   return true;
}

static bool
check_query_free_oq_no_heap(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct pipe_query *oq =
      pctx->create_query(pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   CHECK(oq && ctx->oq);

   /* Destroying an occlusion query after the OQ heap is torn down must not
    * allocate a new heap and index out of bounds / abort. */
   agx_destroy_oq_heap_ctx(ctx);
   CHECK(!ctx->oq);
   pctx->destroy_query(pctx, oq);
   CHECK(!ctx->oq);
   return true;
}

static int (*saved_simple_ioctl_for_ts)(struct agx_device *, unsigned int,
                                        void *);
static uint64_t fake_gpu_clock_next;
static uint64_t fake_gpu_clock_step;

static int
fake_get_time_ioctl(struct agx_device *dev, unsigned int request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GET_TIME) {
      struct drm_asahi_get_time *gt = arg;
      gt->gpu_timestamp = fake_gpu_clock_next;
      fake_gpu_clock_next += fake_gpu_clock_step;
      return 0;
   }
   return saved_simple_ioctl_for_ts(dev, request, arg);
}

static bool
check_query_timestamp_after_flush(struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);
   if (!pctx->screen->caps.query_timestamp || !ctx->timestamps)
      return true;

   struct draw_state s;
   CHECK(setup_draw(pctx, &s));
   struct agx_timestamps *timestamps = agx_bo_map(ctx->timestamps);
   CHECK(timestamps);

   struct pipe_query *pq = pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(pq && ctx->uses_timestamp_queries);
   struct agx_query *q = (void *)pq;

   /* 1. Render batch flushed before glQueryCounter(GL_TIMESTAMP) must record
    * frag_end and keep the query busy until that submitted batch completes. */
   draw(pctx);
   struct agx_batch *batch = ctx->batch;
   CHECK(batch && agx_batch_is_active(batch));
   unsigned slot = agx_batch_idx(batch);
   uint64_t gen = ctx->batches.generation[slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));
   CHECK(batch->has_vdm_end_ts && ctx->batches.query_state[slot].has_vdm_end_ts);

   CHECK(pctx->end_query(pctx, pq));
   CHECK(q->writer_generation[slot] == gen);
   union pipe_query_result res = {0};
   CHECK(!pctx->get_query_result(pctx, pq, false, &res));

   uint64_t expected_raw = *(uint64_t *)q->ptr.cpu + 500000ULL;
   timestamps[slot].frag_end = expected_raw;
   busy = false;
   CHECK(pctx->get_query_result(pctx, pq, false, &res));
   CHECK(res.u64 == agx_gpu_timestamp_to_ns(dev, expected_raw));
   CHECK(ctx->batches.generation[slot] != gen);

   /* 2. Compute-only batch flushed before glQueryCounter(GL_TIMESTAMP) must
    * record comp_end and fold it on completion. */
   struct pipe_resource *cbuf =
      pipe_buffer_create(pctx->screen, PIPE_BIND_SHADER_BUFFER,
                         PIPE_USAGE_DEFAULT, 256);
   CHECK(cbuf);
   const uint32_t fill = 0x12345678u;
   pctx->clear_buffer(pctx, cbuf, 0, 256, &fill, sizeof(fill));
   batch = ctx->batch;
   CHECK(batch && agx_batch_is_active(batch));
   slot = agx_batch_idx(batch);
   gen = ctx->batches.generation[slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));
   CHECK(batch->has_cdm_end_ts && ctx->batches.query_state[slot].has_cdm_end_ts);

   CHECK(pctx->end_query(pctx, pq));
   CHECK(q->writer_generation[slot] == gen);
   CHECK(!pctx->get_query_result(pctx, pq, false, &res));

   expected_raw = *(uint64_t *)q->ptr.cpu + 750000ULL;
   timestamps[slot].comp_end = expected_raw;
   busy = false;
   CHECK(pctx->get_query_result(pctx, pq, false, &res));
   CHECK(res.u64 == agx_gpu_timestamp_to_ns(dev, expected_raw));
   pipe_resource_reference(&cbuf, NULL);

   /* 3. Flushed TC app-thread fast path must observe the late-attached writer,
    * stay busy until signaled, and fold frag_end before driver retirement. */
   draw(pctx);
   batch = ctx->batch;
   CHECK(batch);
   slot = agx_batch_idx(batch);
   gen = ctx->batches.generation[slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));
   CHECK(pctx->end_query(pctx, pq));
   CHECK(q->writer_generation[slot] == gen);

   struct threaded_context fake_tc = {0};
   struct threaded_context *saved_tc = ctx->tc;
   ctx->tc = &fake_tc;
   q->base.flushed = true;
   CHECK(!pctx->get_query_result(pctx, pq, false, &res));

   expected_raw = *(uint64_t *)q->ptr.cpu + 900000ULL;
   timestamps[slot].frag_end = expected_raw;
   busy = false;
   CHECK(pctx->get_query_result(pctx, pq, false, &res));
   CHECK(res.u64 == agx_gpu_timestamp_to_ns(dev, expected_raw));

   ctx->tc = saved_tc;
   q->base.flushed = false;
   while (agx_cleanup_batches(ctx) >= 0)
      ;
   CHECK(ctx->batches.generation[slot] != gen);

   /* 4. First-ever GL_TIMESTAMP issued after a batch was already flushed
    * without hardware timestamps still waits for completion, ignores any
    * unwritten timestamp slot contents, and latches a single fallback GPU
    * completion timestamp shared across repeated flushed TC reads and
    * subsequent driver-thread retirement / QBO reads. */
   ctx->uses_timestamp_queries = false;
   draw(pctx);
   batch = ctx->batch;
   CHECK(batch);
   slot = agx_batch_idx(batch);
   gen = ctx->batches.generation[slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));
   CHECK(!batch->has_vdm_end_ts &&
         !ctx->batches.query_state[slot].has_vdm_end_ts);
   timestamps[slot].frag_end = 0xfeedfaceULL;

   CHECK(pctx->end_query(pctx, pq));
   CHECK(ctx->uses_timestamp_queries);
   CHECK(q->writer_generation[slot] == gen);
   *(uint64_t *)q->ptr.cpu = 100;

   saved_simple_ioctl_for_ts = dev->ops.simple_ioctl;
   dev->ops.simple_ioctl = fake_get_time_ioctl;
   fake_gpu_clock_next = 200;
   fake_gpu_clock_step = 100;

   ctx->tc = &fake_tc;
   q->base.flushed = true;
   CHECK(!pctx->get_query_result(pctx, pq, false, &res));

   busy = false;
   union pipe_query_result res1 = {0}, res2 = {0}, res3 = {0};
   CHECK(pctx->get_query_result(pctx, pq, false, &res1));
   CHECK(pctx->get_query_result(pctx, pq, false, &res2));
   CHECK(res1.u64 == agx_gpu_timestamp_to_ns(dev, 200));
   CHECK(res2.u64 == res1.u64);

   /* Retirement must fold the exact same latched timestamp (200), not sample
    * the advancing GPU clock (300/400), so post-retirement and QBO reads agree
    * with the earlier flushed TC reads. */
   ctx->tc = saved_tc;
   q->base.flushed = false;
   while (agx_cleanup_batches(ctx) >= 0)
      ;
   CHECK(ctx->batches.generation[slot] != gen);
   CHECK(*(uint64_t *)q->ptr.cpu == 200);
   CHECK(pctx->get_query_result(pctx, pq, false, &res3));
   CHECK(res3.u64 == res1.u64);

   struct pipe_resource *qbo =
      pipe_buffer_create(pctx->screen, PIPE_BIND_QUERY_BUFFER,
                         PIPE_USAGE_DEFAULT, sizeof(uint64_t));
   CHECK(qbo);
   uint64_t qbo_val = 0;
   pctx->get_query_result_resource(pctx, pq, PIPE_QUERY_WAIT,
                                   PIPE_QUERY_TYPE_U64, 0, qbo, 0);
   pipe_buffer_read(pctx, qbo, 0, sizeof(qbo_val), &qbo_val);
   pipe_resource_reference(&qbo, NULL);
   CHECK(qbo_val == res1.u64);

   dev->ops.simple_ioctl = saved_simple_ioctl_for_ts;

   /* 5. Destroying a timestamp query while its late-attached submitted batch
    * is still in flight must keep the query BO alive until batch retirement. */
   draw(pctx);
   batch = ctx->batch;
   CHECK(batch);
   slot = agx_batch_idx(batch);
   gen = ctx->batches.generation[slot];
   busy = true;
   pctx->flush(pctx, NULL, 0);
   CHECK(agx_batch_is_submitted(batch));

   struct pipe_query *pq2 = pctx->create_query(pctx, PIPE_QUERY_TIMESTAMP, 0);
   CHECK(pq2 && pctx->end_query(pctx, pq2));
   struct agx_query *q2 = (void *)pq2;
   CHECK(q2->writer_generation[slot] == gen);
   CHECK(q2->bo && p_atomic_read(&q2->bo->refcnt) >= 2);
   pctx->destroy_query(pctx, pq2);

   timestamps[slot].frag_end = 0x9999999ULL;
   busy = false;
   while (agx_cleanup_batches(ctx) >= 0)
      ;
   CHECK(ctx->batches.generation[slot] != gen);

   pctx->destroy_query(pctx, pq);
   finish_draw(pctx, &s);
   return true;
}

int
main(int argc, char **argv)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return 77;
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache,
                                       .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   if (!screen)
      return 77;
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   if (!pctx)
      return 1;
   glsl_type_singleton_init_or_ref();
   bool ok = false;
   if (argc == 2) {
      if (strcmp(argv[1], "vs") == 0) {
         ok = check_vs(pctx);
      } else if (strcmp(argv[1], "query") == 0) {
         ok = check_queries(pctx) && check_query_qbo_clamp(pctx) &&
              check_query_oob_index(pctx) && check_query_oob_buffer(pctx) &&
              check_query_destroy_active(pctx) &&
              check_query_cond_inverted(pctx) &&
              check_query_unsupported_type(pctx) &&
              check_query_end_mismatch(pctx) &&
              check_query_qbo_nonbuffer(pctx) &&
              check_query_null_args(pctx) &&
              check_query_flushed_wait_err(pctx) &&
              check_query_flushed_libdrm_etime(pctx) &&
              check_query_flushed_libdrm_eintr(pctx) &&
              check_query_flushed_zero_syncobj(pctx) &&
              check_query_fresh_zero_init(pctx) &&
              check_query_qbo_batch_fallback(pctx) &&
              check_query_flushed_null_ts(pctx) &&
              check_query_free_oq_no_heap(pctx) &&
              check_query_timestamp_after_flush(pctx);
      } else if (strcmp(argv[1], "query-qbo-clamp") == 0) {
         ok = check_query_qbo_clamp(pctx);
      } else if (strcmp(argv[1], "query-oob-index") == 0) {
         ok = check_query_oob_index(pctx);
      } else if (strcmp(argv[1], "query-oob-buffer") == 0) {
         ok = check_query_oob_buffer(pctx);
      } else if (strcmp(argv[1], "query-destroy-active") == 0) {
         ok = check_query_destroy_active(pctx);
      } else if (strcmp(argv[1], "query-cond-inverted") == 0) {
         ok = check_query_cond_inverted(pctx);
      } else if (strcmp(argv[1], "query-unsupported-type") == 0) {
         ok = check_query_unsupported_type(pctx);
      } else if (strcmp(argv[1], "query-end-mismatch") == 0) {
         ok = check_query_end_mismatch(pctx);
      } else if (strcmp(argv[1], "query-qbo-nonbuffer") == 0) {
         ok = check_query_qbo_nonbuffer(pctx);
      } else if (strcmp(argv[1], "query-null-args") == 0) {
         ok = check_query_null_args(pctx);
      } else if (strcmp(argv[1], "query-flushed-wait-err") == 0) {
         ok = check_query_flushed_wait_err(pctx);
      } else if (strcmp(argv[1], "query-flushed-libdrm-etime") == 0) {
         ok = check_query_flushed_libdrm_etime(pctx);
      } else if (strcmp(argv[1], "query-flushed-libdrm-eintr") == 0) {
         ok = check_query_flushed_libdrm_eintr(pctx);
      } else if (strcmp(argv[1], "query-flushed-zero-syncobj") == 0) {
         ok = check_query_flushed_zero_syncobj(pctx);
      } else if (strcmp(argv[1], "query-fresh-zero-init") == 0) {
         ok = check_query_fresh_zero_init(pctx);
      } else if (strcmp(argv[1], "query-qbo-batch-fallback") == 0) {
         ok = check_query_qbo_batch_fallback(pctx);
      } else if (strcmp(argv[1], "query-flushed-null-ts") == 0) {
         ok = check_query_flushed_null_ts(pctx);
      } else if (strcmp(argv[1], "query-free-oq-no-heap") == 0) {
         ok = check_query_free_oq_no_heap(pctx);
      } else if (strcmp(argv[1], "query-timestamp-after-flush") == 0) {
         ok = check_query_timestamp_after_flush(pctx);
      }
   }
   busy = false;
   pctx->flush(pctx, NULL, 0);
   ok &= !agx_context(pctx)->any_faults;
   pctx->destroy(pctx);
   screen->destroy(screen);
   glsl_type_singleton_decref();
   close(fd);
   return ok ? 0 : 1;
}
