/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Exercise the real Gallium draw path under the compiler-only DRM shim.
 * Inspect encoded state changes; this test does not execute GPU work or
 * compare rendered pixels.
 */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
#include "util/u_math.h"
#include "util/xmlconfig.h"
#include "asahi/lib/agx_m5_va.h"
#include "asahi/lib/agx_ppp_hal300_depth_bias_scissor_core.h"
#include "asahi/lib/agx_ppp_viewport_payload_core.h"
#include "asahi/lib/agx_vdm_ppp_state_core.h"
#include "asahi/lib/agx_vdm_state_update_core.h"
#include "agx_bo.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr) do { \
   if (!(expr)) { \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
      exit(1); \
   } \
} while (0)

struct expected_raster {
   unsigned minx, miny, maxx, maxy;
   float translate_x, translate_z, scale_z;
};

static const void *
batch_data(struct agx_batch *batch, uint64_t address, size_t size)
{
   util_dynarray_foreach(&batch->pool.bos, struct agx_bo *, bo) {
      if (address >= (*bo)->va->addr && address - (*bo)->va->addr <= (*bo)->size &&
          size <= (*bo)->size - (address - (*bo)->va->addr)) {
         const uint8_t *data = agx_bo_map(*bo);
         CHECK(data);
         return data + (address - (*bo)->va->addr);
      }
   }
   CHECK(!"raster state must remain owned by its batch");
   return NULL;
}

static void
draw_and_check(struct pipe_context *pipe, const char *label,
               const struct expected_raster *raster)
{
   struct agx_context *ctx = agx_context(pipe);
   struct agx_batch *batch = agx_get_batch(ctx);
   const unsigned draws_before = batch->draws;
   const unsigned refused_before = ctx->skipped_no_program;
   uint8_t *start = batch->vdm.current;
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};
   pipe->draw_vbo(pipe, &info, 0, NULL, &draw, 1);
   CHECK(ctx->batch == batch && batch->draws == draws_before + 1);
   CHECK(ctx->skipped_no_program == refused_before);

   /* A new batch has fixed initial records before the first vertex update.
    * Find that update and decode the following PPP pointers using the
    * native packet decoder, rather than assuming a total byte count.
    */
   uint8_t *end = batch->vdm.current;
   uint8_t *cursor = start;
   for (; cursor + 4 <= end; cursor += 4) {
      uint32_t word;
      memcpy(&word, cursor, sizeof(word));
      if (word == AGX_VDM_STATE_UPDATE_HEADER)
         break;
   }
   CHECK(cursor + AGX_VDM_STATE_UPDATE_LENGTH <= end);
   cursor += AGX_VDM_STATE_UPDATE_LENGTH;
   unsigned records = 0;
   for (; cursor + AGX_VDM_PPP_STATE_CORE_LENGTH <= end;
        cursor += AGX_VDM_PPP_STATE_CORE_LENGTH) {
      uint64_t address;
      uint32_t words;
      if (!agx_vdm_ppp_state_core_unpack(AGX_CHIP_G18G, cursor,
                                        AGX_VDM_PPP_STATE_CORE_LENGTH,
                                        &address, &words))
         break;
      CHECK(address && words);
      if (raster && records == 0) {
         struct agx_ppp_viewport_payload_fields viewport;
         CHECK(agx_ppp_viewport_payload_core_unpack(
            AGX_CHIP_G18G, batch_data(batch, AGX_M5_DRIVER_BASE + address, words * 4),
            words * 4, &viewport));
         CHECK(viewport.viewport_count == 1);
         CHECK(viewport.viewports[0].translate_x == fui(raster->translate_x));
         CHECK(viewport.viewports[0].translate_y == fui(32.0f));
         CHECK(viewport.viewports[0].scale_x == fui(32.0f));
         CHECK(viewport.viewports[0].scale_y == fui(32.0f));
         CHECK(viewport.viewports[0].translate_z == fui(raster->translate_z));
         CHECK(viewport.viewports[0].scale_z == fui(raster->scale_z));
      }
      if (raster && records == 1) {
         struct agx_ppp_hal300_depth_bias_scissor_bases_fields bases;
         CHECK(agx_ppp_hal300_depth_bias_scissor_bases_unpack(
            AGX_CHIP_G18G, batch_data(batch, AGX_M5_DRIVER_BASE + address, words * 4),
            words * 4, &bases));
         struct agx_ppp_hal300_scissor_record_fields scissor;
         CHECK(agx_ppp_hal300_scissor_record_unpack(
            AGX_CHIP_G18G, batch_data(batch, bases.scissor_base,
                                     AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH),
            AGX_PPP_HAL300_SCISSOR_RECORD_LENGTH, &scissor));
         CHECK(scissor.min_x == raster->minx && scissor.min_y == raster->miny);
         CHECK(scissor.max_x == raster->maxx && scissor.max_y == raster->maxy);
         CHECK(scissor.min_z_raw == fui(raster->translate_z));
         CHECK(scissor.max_z_raw == fui(raster->translate_z + raster->scale_z));
         struct agx_ppp_hal300_depth_bias_record_fields bias;
         CHECK(agx_ppp_hal300_depth_bias_record_unpack(
            AGX_CHIP_G18G, batch_data(batch, bases.depth_bias_base,
                                     AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH),
            AGX_PPP_HAL300_DEPTH_BIAS_RECORD_LENGTH, &bias));
         CHECK(!bias.depth_bias_raw && !bias.slope_scale_raw && !bias.clamp_raw);
      }
      records++;
   }
   printf("%s: %u PPP records, %zu stream bytes, %u draws in batch\n",
          label, records, (size_t)(end - start), batch->draws);
   CHECK(records == (raster ? 11 : 9));
}

int
main(void)
{
   const char *chip = getenv("ASAHI_SHIM_CHIP");
   CHECK(chip && !strcmp(chip, "g18g"));
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {.options = &options, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   struct pipe_resource texture_template = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *texture = screen->resource_create(screen, &texture_template);
   CHECK(texture);
   struct pipe_framebuffer_state framebuffer = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = texture, .format = texture_template.format},
   };
   pipe->set_framebuffer_state(pipe, &framebuffer);

   const float vertices[3][8] = {
      {-1, -1, 0, 1, 1, 0, 0, 1},
      { 1, -1, 0, 1, 0, 1, 0, 1},
      { 0,  1, 0, 1, 0, 0, 1, 1},
   };
   struct pipe_resource *buffer = pipe_buffer_create(
      screen, PIPE_BIND_VERTEX_BUFFER, PIPE_USAGE_DEFAULT, sizeof(vertices));
   CHECK(buffer);
   pipe_buffer_write(pipe, buffer, 0, sizeof(vertices), vertices);
   struct pipe_vertex_buffer vertex_buffer = {
      .buffer.resource = buffer,
   };
   pipe->set_vertex_buffers(pipe, 1, &vertex_buffer);
   struct pipe_vertex_element elements[2] = {
      {.src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
      {.src_offset = 16, .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 32},
   };
   void *vertex_elements = pipe->create_vertex_elements_state(pipe, 2, elements);
   CHECK(vertex_elements);
   pipe->bind_vertex_elements_state(pipe, vertex_elements);
   const enum tgsi_semantic semantics[] = {TGSI_SEMANTIC_POSITION, TGSI_SEMANTIC_GENERIC};
   const unsigned indices[] = {0, 0};
   void *vs = util_make_vertex_passthrough_shader(pipe, 2, semantics, indices, false);
   void *fs = util_make_fragment_passthrough_shader(
      pipe, TGSI_SEMANTIC_GENERIC, TGSI_INTERPOLATE_PERSPECTIVE, false);
   CHECK(vs && fs);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_blend_state blend = {
      .rt[0] = {
         .blend_enable = true, .rgb_func = PIPE_BLEND_ADD, .alpha_func = PIPE_BLEND_ADD,
         .rgb_src_factor = PIPE_BLENDFACTOR_CONST_COLOR, .rgb_dst_factor = PIPE_BLENDFACTOR_ZERO,
         .alpha_src_factor = PIPE_BLENDFACTOR_ONE, .alpha_dst_factor = PIPE_BLENDFACTOR_ZERO,
         .colormask = PIPE_MASK_RGBA,
      },
   };
   void *blend_state = pipe->create_blend_state(pipe, &blend);
   struct pipe_depth_stencil_alpha_state zs = {0};
   void *zs_state = pipe->create_depth_stencil_alpha_state(pipe, &zs);
   struct pipe_rasterizer_state raster = {
      .front_ccw = true, .depth_clip_near = true, .depth_clip_far = true,
      .clip_halfz = true,
   };
   void *raster_state = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(blend_state && zs_state && raster_state);
   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_rasterizer_state(pipe, raster_state);
   struct pipe_viewport_state viewport = {
      .scale = {32, 32, 1}, .translate = {32, 32, 0},
   };
   pipe->set_viewport_states(pipe, 0, 1, &viewport);
   struct pipe_blend_color colour = {.color = {1, 1, 1, 1}};
   pipe->set_blend_color(pipe, &colour);
   const struct expected_raster initial = {0, 0, 64, 64, 32, 0, 1};
   const struct expected_raster moved = {0, 0, 56, 64, 24, 0, 1};
   const struct expected_raster clipped = {8, 12, 40, 48, 24, 0, 1};
   const struct expected_raster full_z = {8, 12, 40, 48, 24, -1, 2};
   const struct expected_raster small = {8, 12, 32, 32, 24, -1, 2};
   draw_and_check(pipe, "initial", &initial);

   colour.color[0] = 0.5f;
   pipe->set_blend_color(pipe, &colour);
   draw_and_check(pipe, "fragment uniform", NULL);
   viewport.translate[0] = 24;
   pipe->set_viewport_states(pipe, 0, 1, &viewport);
   draw_and_check(pipe, "viewport", &moved);
   struct pipe_scissor_state scissor = {.minx = 8, .miny = 12, .maxx = 40, .maxy = 48};
   pipe->set_scissor_states(pipe, 0, 1, &scissor);
   draw_and_check(pipe, "scissor", &moved);
   raster.scissor = true;
   void *scissored = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(scissored);
   pipe->bind_rasterizer_state(pipe, scissored);
   draw_and_check(pipe, "enable scissor", &clipped);
   colour.color[1] = 0.25f;
   pipe->set_blend_color(pipe, &colour);
   draw_and_check(pipe, "fragment uniform with scissor", NULL);

   raster.clip_halfz = false;
   void *full_depth = pipe->create_rasterizer_state(pipe, &raster);
   CHECK(full_depth);
   pipe->bind_rasterizer_state(pipe, full_depth);
   draw_and_check(pipe, "depth clip convention", &full_z);

   /* A different framebuffer creates a new batch, then returning to the old
    * framebuffer must republish state even though that batch already existed.
    */
   texture_template.width0 = texture_template.height0 = 32;
   struct pipe_resource *other = screen->resource_create(screen, &texture_template);
   CHECK(other);
   struct pipe_framebuffer_state other_framebuffer = framebuffer;
   other_framebuffer.width = other_framebuffer.height = 32;
   other_framebuffer.cbufs[0].texture = other;
   pipe->set_framebuffer_state(pipe, &other_framebuffer);
   draw_and_check(pipe, "new batch", &small);
   pipe->set_framebuffer_state(pipe, &framebuffer);
   draw_and_check(pipe, "return to previous batch", &full_z);

   /* Destination-only blending may become a no-op, but any remaining tile
    * read must use the translucent pass. In particular, sRGB transfer
    * lowering can retain a load/decode/encode/store even for ZERO,ONE.
    */
   blend.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_ZERO;
   blend.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
   blend.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ZERO;
   blend.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
   void *preserve_blend = pipe->create_blend_state(pipe, &blend);
   CHECK(preserve_blend);
   pipe->bind_blend_state(pipe, preserve_blend);
   draw_and_check(pipe, "destination-only UNORM", NULL);
   struct agx_linked_shader *linked = agx_context(pipe)->linked.fs;
   unsigned pass = linked->fragment_control.opaque[0] >> 29;
   printf("destination-only UNORM: pass=%u no_op=%u\n", pass, linked->no_op);
   CHECK(linked->no_op || pass == AGX_PASS_TYPE_TRANSLUCENT);

   texture_template.width0 = texture_template.height0 = 64;
   texture_template.format = PIPE_FORMAT_R8G8B8A8_SRGB;
   struct pipe_resource *srgb = screen->resource_create(screen, &texture_template);
   CHECK(srgb);
   struct pipe_framebuffer_state srgb_framebuffer = framebuffer;
   srgb_framebuffer.cbufs[0].texture = srgb;
   srgb_framebuffer.cbufs[0].format = texture_template.format;
   pipe->set_framebuffer_state(pipe, &srgb_framebuffer);
   draw_and_check(pipe, "destination-only sRGB", &full_z);
   linked = agx_context(pipe)->linked.fs;
   pass = linked->fragment_control.opaque[0] >> 29;
   printf("destination-only sRGB: pass=%u no_op=%u\n", pass, linked->no_op);
   CHECK(linked->no_op || pass == AGX_PASS_TYPE_TRANSLUCENT);

   /* Regression checks: offscreen scissor extents beyond framebuffer/uint16
    * bounds and non-finite/huge viewport coordinates must clamp cleanly without
    * float-to-int UB, uint16 truncation, or REGION_CLIP pack aborts.
    */
   pipe->set_framebuffer_state(pipe, &framebuffer);
   pipe->bind_blend_state(pipe, blend_state);
   pipe->bind_rasterizer_state(pipe, scissored);
   struct pipe_scissor_state offscreen_scissor = {
      .minx = 100000, .miny = 100000, .maxx = 200000, .maxy = 200000,
   };
   pipe->set_scissor_states(pipe, 0, 1, &offscreen_scissor);
   const struct expected_raster clamped_offscreen = {56, 64, 56, 64, 24, 0, 1};
   draw_and_check(pipe, "offscreen scissor clamped", &clamped_offscreen);

   struct pipe_viewport_state extreme_vp = {
      .scale = {1e30f, 32.0f, 1.0f}, .translate = {32.0f, 32.0f, 0.0f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &extreme_vp);
   pipe->set_scissor_states(pipe, 0, 1, &scissor);
   {
      struct agx_batch *ext_batch = agx_get_batch(agx_context(pipe));
      const unsigned draws_before = ext_batch->draws;
      struct pipe_draw_info ext_info = {
         .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
      };
      struct pipe_draw_start_count_bias ext_draw = {.count = 3};
      pipe->draw_vbo(pipe, &ext_info, 0, NULL, &ext_draw, 1);
      CHECK(ext_batch->draws == draws_before + 1);
   }

   struct pipe_viewport_state nan_vp = {
      .scale = {NAN, INFINITY, 1.0f}, .translate = {NAN, -INFINITY, 0.0f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &nan_vp);
   {
      struct agx_batch *nan_batch = agx_get_batch(agx_context(pipe));
      const unsigned draws_before = nan_batch->draws;
      struct pipe_draw_info nan_info = {
         .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
      };
      struct pipe_draw_start_count_bias nan_draw = {.count = 3};
      pipe->draw_vbo(pipe, &nan_info, 0, NULL, &nan_draw, 1);
      CHECK(nan_batch->draws == draws_before + 1);
   }

   /* Restore valid viewport/scissor before state-binding bounds checks. */
   pipe->set_viewport_states(pipe, 0, 1, &viewport);
   pipe->set_scissor_states(pipe, 0, 1, &scissor);

   /* Out-of-bounds state bindings, shift-width edges, non-zero sampler-view
    * start slots, and invalid descriptor/vertex-element inputs.
    */
   struct agx_context *ctx = agx_context(pipe);

   /* SSBO bounds & writable_bitmask masking beyond count. */
   struct pipe_shader_buffer sb = {
      .buffer = buffer, .buffer_offset = 0, .buffer_size = 16,
   };
   pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, 0, 1, &sb, 0xffu);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].ssbo_writable_mask == 0x1u);
   pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, PIPE_MAX_SHADER_BUFFERS,
                            1, &sb, 0x1u);
   pipe->set_shader_buffers(pipe, MESA_SHADER_STAGES, 0, 1, &sb, 0x1u);
   pipe->set_shader_buffers(pipe, MESA_SHADER_FRAGMENT, 0, 1, NULL, 0u);

   /* Shader image bounds, shift-width guard, and invalid buffer-image format. */
   pipe->set_shader_images(pipe, MESA_SHADER_FRAGMENT, 64, 1, 1, NULL);
   pipe->set_shader_images(pipe, MESA_SHADER_STAGES, 0, 1, 0, NULL);
   struct pipe_image_view bad_buf_img = {
      .resource = buffer,
      .format = PIPE_FORMAT_COUNT,
      .u.buf.offset = 0,
      .u.buf.size = 16,
   };
   pipe->set_shader_images(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &bad_buf_img);
   CHECK((ctx->stage[MESA_SHADER_FRAGMENT].image_mask & 1u) == 0);
   struct pipe_image_view bad_tex_img = {
      .resource = texture,
      .format = PIPE_FORMAT_COUNT,
   };
   pipe->set_shader_images(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &bad_tex_img);
   CHECK((ctx->stage[MESA_SHADER_FRAGMENT].image_mask & 1u) == 0);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].images[0].resource == NULL);

   /* Sampler state creation guards and out-of-range binding slots. */
   CHECK(!pipe->create_sampler_state(pipe, NULL));
   struct pipe_sampler_state bad_samp = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_BORDER,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .border_color_format = PIPE_FORMAT_COUNT,
   };
   CHECK(!pipe->create_sampler_state(pipe, &bad_samp));
   struct pipe_sampler_state hi_aniso = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .max_anisotropy = 31,
   };
   struct pipe_sampler_state max_aniso = hi_aniso;
   max_aniso.max_anisotropy = 16;
   struct agx_sampler_state *hi_aniso_so =
      pipe->create_sampler_state(pipe, &hi_aniso);
   struct agx_sampler_state *max_aniso_so =
      pipe->create_sampler_state(pipe, &max_aniso);
   CHECK(hi_aniso_so && max_aniso_so);
   CHECK(memcmp(&hi_aniso_so->desc, &max_aniso_so->desc,
                sizeof(hi_aniso_so->desc)) == 0);
   CHECK(hi_aniso_so->native_packed == max_aniso_so->native_packed);
   CHECK(memcmp(hi_aniso_so->native, max_aniso_so->native,
                sizeof(hi_aniso_so->native)) == 0);
   void *hi_aniso_state = hi_aniso_so;
   pipe->bind_sampler_states(pipe, MESA_SHADER_FRAGMENT, PIPE_MAX_SAMPLERS, 1,
                             &hi_aniso_state);
   pipe->bind_sampler_states(pipe, MESA_SHADER_STAGES, 0, 1, &hi_aniso_state);
   pipe->delete_sampler_state(pipe, max_aniso_so);
   pipe->delete_sampler_state(pipe, hi_aniso_state);

   /* Sampler view creation validation and non-zero start slot preservation. */
   struct pipe_sampler_view sv_templ = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   CHECK(!pipe->create_sampler_view(pipe, NULL, &sv_templ));
   CHECK(!pipe->create_sampler_view(pipe, texture, NULL));
   struct pipe_sampler_view bad_sv_templ = sv_templ;
   bad_sv_templ.format = PIPE_FORMAT_COUNT;
   CHECK(!pipe->create_sampler_view(pipe, texture, &bad_sv_templ));

   struct pipe_sampler_view *sv0 =
      pipe->create_sampler_view(pipe, texture, &sv_templ);
   struct pipe_sampler_view *sv1 =
      pipe->create_sampler_view(pipe, other, &sv_templ);
   CHECK(sv0 && sv1);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv0);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 1, 1, 0, &sv1);
   CHECK(&ctx->stage[MESA_SHADER_FRAGMENT].textures[0]->base == sv0);
   CHECK(&ctx->stage[MESA_SHADER_FRAGMENT].textures[1]->base == sv1);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].texture_count == 2);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT,
                           PIPE_MAX_SHADER_SAMPLER_VIEWS, 1, 0, &sv0);
   pipe->set_sampler_views(pipe, MESA_SHADER_FRAGMENT, 0, 0, 2, NULL);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].texture_count == 0);
   pipe_sampler_view_reference(&sv0, NULL);
   pipe_sampler_view_reference(&sv1, NULL);

   /* Constant buffer, vertex buffer, viewport, scissor, framebuffer, and
    * vertex-element bounds/format/NULL guards.
    */
   struct pipe_constant_buffer cb = {
      .buffer = buffer, .buffer_offset = 0, .buffer_size = 16,
   };
   pipe->set_constant_buffer(pipe, MESA_SHADER_FRAGMENT,
                             PIPE_MAX_CONSTANT_BUFFERS, &cb);
   pipe->set_constant_buffer(pipe, MESA_SHADER_STAGES, 0, &cb);

   struct pipe_vertex_buffer many_vbs[PIPE_MAX_ATTRIBS + 2];
   memset(many_vbs, 0, sizeof(many_vbs));
   many_vbs[0].buffer.resource = buffer;
   pipe->set_vertex_buffers(pipe, PIPE_MAX_ATTRIBS + 2, many_vbs);
   pipe->set_vertex_buffers(pipe, 1, &vertex_buffer);

   pipe->set_viewport_states(pipe, AGX_MAX_VIEWPORTS, 1, &viewport);
   pipe->set_viewport_states(pipe, 0, 1, NULL);
   pipe->set_scissor_states(pipe, AGX_MAX_VIEWPORTS, 1, &scissor);
   pipe->set_scissor_states(pipe, 0, 1, NULL);

   struct pipe_framebuffer_state bad_fb = framebuffer;
   bad_fb.nr_cbufs = PIPE_MAX_COLOR_BUFS + 1;
   pipe->set_framebuffer_state(pipe, &bad_fb);
   CHECK(ctx->framebuffer.nr_cbufs == 1);

   /* 16384x16384 framebuffer with offscreen scissor (minx = maxx = 16384)
    * must clamp REGION_CLIP::min_x/min_y to 511 (<= max_x - 1) without
    * aborting agx_genxml_validate_bounds. */
   struct pipe_framebuffer_state big_fb = {
      .width = 16384,
      .height = 16384,
      .layers = 1,
      .nr_cbufs = 0,
   };
   struct pipe_scissor_state offscreen_16k = {
      .minx = 16384, .miny = 16384, .maxx = 16384, .maxy = 16384,
   };
   pipe->set_framebuffer_state(pipe, &big_fb);
   pipe->bind_rasterizer_state(pipe, scissored);
   pipe->set_scissor_states(pipe, 0, 1, &offscreen_16k);
   {
      struct agx_batch *big_batch = agx_get_batch(ctx);
      const unsigned draws_before = big_batch->draws;
      struct pipe_draw_info big_info = {
         .mode = MESA_PRIM_TRIANGLES, .instance_count = 1,
      };
      struct pipe_draw_start_count_bias big_draw = {.count = 3};
      pipe->draw_vbo(pipe, &big_info, 0, NULL, &big_draw, 1);
      CHECK(big_batch->draws == draws_before + 1);
   }
   pipe->set_framebuffer_state(pipe, &framebuffer);
   pipe->set_scissor_states(pipe, 0, 1, &scissor);
   pipe->bind_rasterizer_state(pipe, raster_state);

   CHECK(!pipe->create_vertex_elements_state(pipe, AGX_MAX_ATTRIBS + 1,
                                             elements));
   CHECK(!pipe->create_vertex_elements_state(pipe, 1, NULL));
   struct pipe_vertex_element bad_vbi_ve = {
      .src_format = PIPE_FORMAT_R32_FLOAT,
      .vertex_buffer_index = PIPE_MAX_ATTRIBS,
      .src_stride = 4,
   };
   CHECK(!pipe->create_vertex_elements_state(pipe, 1, &bad_vbi_ve));
   /* Zero-width channel format (PIPE_FORMAT_NONE: channel[0].size == 0) with
    * non-zero src_offset must not underflow (chan_size - 1) and abort. */
   struct pipe_vertex_element subbyte_ve = {
      .src_offset = 4, .src_format = PIPE_FORMAT_NONE, .src_stride = 4,
   };
   void *subbyte_ve_state =
      pipe->create_vertex_elements_state(pipe, 1, &subbyte_ve);
   CHECK(subbyte_ve_state);
   pipe->delete_vertex_elements_state(pipe, subbyte_ve_state);

   CHECK(!pipe->create_blend_state(pipe, NULL));
   CHECK(!pipe->create_depth_stencil_alpha_state(pipe, NULL));
   CHECK(!pipe->create_rasterizer_state(pipe, NULL));
   pipe->set_tess_state(pipe, NULL, NULL);
   pipe->set_polygon_stipple(pipe, NULL);

   /* The shim rejects any cleanup submission. No GPU result is claimed. */
   pipe->bind_vs_state(pipe, NULL);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, vertex_elements);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_state);
   pipe->delete_blend_state(pipe, preserve_blend);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, zs_state);
   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, raster_state);
   pipe->delete_rasterizer_state(pipe, scissored);
   pipe->delete_rasterizer_state(pipe, full_depth);
   pipe_resource_reference(&other, NULL);
   pipe_resource_reference(&srgb, NULL);
   pipe_resource_reference(&texture, NULL);
   pipe_resource_reference(&buffer, NULL);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionInfo(&info);
   close(fd);
   puts("G18G raster state emission checks passed (no GPU execution)");
   return 0;
}
