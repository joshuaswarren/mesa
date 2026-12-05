/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify HAL200/AGX3B image_copy_buffer format mapping, alignment/tiling
 * geometry planners, and both upload paths under drm-shim. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asahi/layout/layout.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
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

static void
check_block_buf2img_formats(void)
{
   /* Supported 8-bit 1/4-channel (UINT8 PBE matching imgwblk AGX_FORMAT_I8
    * lane_class 0) and 32-bit 1-channel (R32_UINT PBE matching AGX_FORMAT_I32
    * lane_class 2) formats map to their canonical integer PBE view format. */
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8_UNORM) ==
         PIPE_FORMAT_R8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8_UINT) ==
         PIPE_FORMAT_R8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8_SNORM) ==
         PIPE_FORMAT_R8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8_SINT) ==
         PIPE_FORMAT_R8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_UNORM) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_SRGB) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_B8G8R8A8_UNORM) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_SNORM) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_SINT) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_UINT) ==
         PIPE_FORMAT_R8G8B8A8_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R32_FLOAT) ==
         PIPE_FORMAT_R32_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R32_SINT) ==
         PIPE_FORMAT_R32_UINT);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R32_UINT) ==
         PIPE_FORMAT_R32_UINT);

   /* Every selected PBE format must carry the same ISA format class as the
    * compute block store shader (I8 for 8-bit formats, I32 for 32-bit). */
   CHECK(ail_pixel_format[agx_g17p_block_buf2img_format(PIPE_FORMAT_R8_UNORM)]
            .renderable == (enum pipe_format)AIL_ISA_FORMAT_I8);
   CHECK(ail_pixel_format[agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8B8A8_UNORM)]
            .renderable == (enum pipe_format)AIL_ISA_FORMAT_I8);
   CHECK(ail_pixel_format[agx_g17p_block_buf2img_format(PIPE_FORMAT_R32_FLOAT)]
            .renderable == (enum pipe_format)AIL_ISA_FORMAT_I32);

   /* Formats without an AGX3B explicit tile-store encoding, depth/stencil,
    * block-compressed, 16-byte, and packed formats decline cleanly. */
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R8G8_UNORM) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R16_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R16G16_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R16G16B16A16_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R32G32_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_Z32_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_S8_UINT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_DXT1_RGBA) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R32G32B32A32_FLOAT) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_R10G10B10A2_UNORM) ==
         PIPE_FORMAT_NONE);
   CHECK(agx_g17p_block_buf2img_format(PIPE_FORMAT_B5G6R5_UNORM) ==
         PIPE_FORMAT_NONE);
}

static void
check_alignment_and_tiled_plan(void)
{
   struct pipe_box full_2048 = {.x = 0, .y = 0, .z = 0, .width = 2048, .height = 2048, .depth = 1};
   CHECK(agx_g17p_block_buf2img_aligned(&full_2048, 2048, 2048));

   struct pipe_box full_npot = {.x = 0, .y = 0, .z = 0, .width = 300, .height = 200, .depth = 1};
   CHECK(agx_g17p_block_buf2img_aligned(&full_npot, 300, 200));

   struct pipe_box sub_aligned = {.x = 32, .y = 64, .z = 0, .width = 96, .height = 64, .depth = 1};
   CHECK(agx_g17p_block_buf2img_aligned(&sub_aligned, 256, 256));

   struct pipe_box sub_edge = {.x = 256, .y = 128, .z = 0, .width = 44, .height = 72, .depth = 1};
   CHECK(agx_g17p_block_buf2img_aligned(&sub_edge, 300, 200));

   struct pipe_box sub_unaligned_x = {.x = 5, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1};
   CHECK(!agx_g17p_block_buf2img_aligned(&sub_unaligned_x, 256, 256));

   struct pipe_box sub_unaligned_w = {.x = 0, .y = 0, .z = 0, .width = 50, .height = 64, .depth = 1};
   CHECK(!agx_g17p_block_buf2img_aligned(&sub_unaligned_w, 256, 256));

   /* Uncompressed GPU-tiled 2048x2048 RGBA8 layout. */
   struct ail_layout layout = {
      .width_px = 2048,
      .height_px = 2048,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&layout);

   uint32_t groups[3] = {0};
   uint32_t per_thread = 0;
   CHECK(agx_g17p_tiled_buf2img_plan(&layout, 0, &full_2048, 0, 2048 * 4,
                                     2048 * 2048 * 4, groups, &per_thread));
   CHECK(per_thread == 4);
   CHECK(groups[0] > 0 && groups[1] > 0 && groups[2] > 0);

   /* Unaligned buffer offset for 4B format is rejected cleanly. */
   CHECK(!agx_g17p_tiled_buf2img_plan(&layout, 0, &full_2048, 2, 2048 * 4,
                                      2048 * 2048 * 4, groups, &per_thread));

   /* Compressed level declines the uncompressed tiled planner. */
   struct ail_layout comp = layout;
   comp.compressed = true;
   ail_make_miptree(&comp);
   CHECK(!agx_g17p_tiled_buf2img_plan(&comp, 0, &full_2048, 0, 2048 * 4,
                                      2048 * 2048 * 4, groups, &per_thread));
}

static void
check_shim_paths(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {
      .options = &cache,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);
   struct agx_device *dev = agx_device(screen);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);
   struct agx_context *ctx = agx_context(pctx);

   /* Verify compressed and uncompressed uploads on native AGX3. */
   if (agx_chip_native_agx3(dev->chip)) {
      CHECK(pctx->image_copy_buffer != NULL);

      struct pipe_resource tex_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 256,
         .height0 = 256,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *tex = screen->resource_create(screen, &tex_templ);
      CHECK(tex != NULL);
      CHECK(agx_resource(tex)->layout.compressed);

      struct pipe_resource buf_templ = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256 * 256 * 4,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *pbo = screen->resource_create(screen, &buf_templ);
      CHECK(pbo != NULL);

      /* A18 Pro stages compressed uploads through a render blit. The other
       * native AGX3B test chip still uses an imageblock compute dispatch. */
      const bool staging = dev->params.chip_id == AGX_CHIP_ID_A18_PRO;
      struct pipe_box full = {.width = 256, .height = 256, .depth = 1};
      pctx->image_copy_buffer(pctx, tex, pbo, 0, 256 * 4, 0, 0, &full);
      struct agx_batch *writer = agx_writer_get(ctx, agx_resource(tex)->bo->handle);
      CHECK(writer != NULL);
      uint8_t *cdm_after_full = NULL;
      if (staging) {
         CHECK(!agx_batch_is_compute(writer) && writer->draws > 0);
         pctx->flush(pctx, NULL, 0);
      } else {
         CHECK(agx_batch_is_compute(writer));
         cdm_after_full = writer->cdm.current;
         CHECK(cdm_after_full > (uint8_t *)agx_bo_map(writer->cdm.bo));
      }
      CHECK(agx_resource_valid(agx_resource(tex), 0));

      /* Partial unaligned sub-rect upload into valid compressed texture */
      struct pipe_box partial = {.x = 7, .y = 9, .width = 45, .height = 37, .depth = 1};
      pctx->image_copy_buffer(pctx, tex, pbo, 0, 45 * 4, 0, 0, &partial);
      writer = agx_writer_get(ctx, agx_resource(tex)->bo->handle);
      CHECK(writer != NULL);
      if (staging) {
         CHECK(!agx_batch_is_compute(writer) && writer->draws > 0);
      } else {
         CHECK(agx_batch_is_compute(writer));
         CHECK(!writer->native_rejected);
         CHECK(writer->cdm.current > cdm_after_full);
      }
      CHECK(agx_resource_valid(agx_resource(tex), 0));
      CHECK(agx_resource(tex)->layout.compressed);
      pctx->flush(pctx, NULL, 0);

      /* Also verify 1-channel 8-bit compressed upload (R8_UNORM -> R8_UINT PBE). */
      struct pipe_resource tex_r8_templ = tex_templ;
      tex_r8_templ.format = PIPE_FORMAT_R8_UNORM;
      struct pipe_resource *tex_r8 = screen->resource_create(screen, &tex_r8_templ);
      CHECK(tex_r8 != NULL);
      CHECK(agx_resource(tex_r8)->layout.compressed);
      pctx->image_copy_buffer(pctx, tex_r8, pbo, 0, 256, 0, 0, &full);
      writer = agx_writer_get(ctx, agx_resource(tex_r8)->bo->handle);
      CHECK(writer != NULL);
      if (staging) {
         CHECK(!agx_batch_is_compute(writer) && writer->draws > 0);
      } else {
         CHECK(agx_batch_is_compute(writer));
         CHECK(!writer->native_rejected);
         CHECK(writer->cdm.current > (uint8_t *)agx_bo_map(writer->cdm.bo));
      }
      CHECK(agx_resource_valid(agx_resource(tex_r8), 0));
      pctx->flush(pctx, NULL, 0);
      pipe_resource_reference(&tex_r8, NULL);

      /* A 3D texture also bound as a shader image stays uncompressed and
       * GPU-tiled, so it takes the Morton compute path. */
      struct pipe_resource tex3d_templ = {
         .target = PIPE_TEXTURE_3D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 2,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      };
      struct pipe_resource *tex3d = screen->resource_create(screen, &tex3d_templ);
      CHECK(tex3d != NULL);
      CHECK(agx_resource(tex3d)->layout.tiling == AIL_TILING_GPU);
      CHECK(!agx_resource(tex3d)->layout.compressed);
      struct pipe_box box3d = {.width = 64, .height = 64, .depth = 2};
      pctx->image_copy_buffer(pctx, tex3d, pbo, 0, 64 * 4, 64 * 64 * 4, 0, &box3d);
      CHECK(ctx->batch != NULL && agx_batch_is_compute(ctx->batch));
      CHECK(ctx->batch->cdm.current >
            (uint8_t *)agx_bo_map(ctx->batch->cdm.bo));
      CHECK(agx_resource_valid(agx_resource(tex3d), 0));

      pctx->flush(pctx, NULL, 0);
      pipe_resource_reference(&tex3d, NULL);
      pipe_resource_reference(&pbo, NULL);
      pipe_resource_reference(&tex, NULL);
   }

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
}

static void
check_tiled_plan_bounds(void)
{
   struct ail_layout layout_2d = {
      .width_px = 256,
      .height_px = 256,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 2,
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&layout_2d);

   uint32_t groups[3] = {0};
   uint32_t per_thread = 0;

   /* Box extending past mip width, height, or layer count must be rejected. */
   struct pipe_box oob_x = {.x = 200, .y = 0, .z = 0, .width = 128, .height = 16, .depth = 1};
   CHECK(!agx_g17p_tiled_buf2img_plan(&layout_2d, 0, &oob_x, 0, 128 * 4,
                                      128 * 16 * 4, groups, &per_thread));

   struct pipe_box oob_y = {.x = 0, .y = 200, .z = 0, .width = 16, .height = 128, .depth = 1};
   CHECK(!agx_g17p_tiled_buf2img_plan(&layout_2d, 0, &oob_y, 0, 16 * 4,
                                      16 * 128 * 4, groups, &per_thread));

   struct pipe_box oob_z = {.x = 0, .y = 0, .z = 0, .width = 16, .height = 16, .depth = 2};
   CHECK(!agx_g17p_tiled_buf2img_plan(&layout_2d, 0, &oob_z, 0, 16 * 4,
                                      16 * 16 * 4, groups, &per_thread));

   /* 3D mip level 1 has minified depth 1 (not depth0 == 2). */
   struct ail_layout layout_3d = {
      .width_px = 64,
      .height_px = 64,
      .depth_px = 2,
      .sample_count_sa = 1,
      .levels = 2,
      .mipmapped_z = true,
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&layout_3d);

   struct pipe_box oob_3d_z = {.x = 0, .y = 0, .z = 1, .width = 16, .height = 16, .depth = 1};
   CHECK(!agx_g17p_tiled_buf2img_plan(&layout_3d, 1, &oob_3d_z, 0, 16 * 4,
                                      16 * 16 * 4, groups, &per_thread));

   /* In-bounds level-1 3D box must still succeed. */
   struct pipe_box ok_3d = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1};
   CHECK(agx_g17p_tiled_buf2img_plan(&layout_3d, 1, &ok_3d, 0, 32 * 4,
                                     32 * 32 * 4, groups, &per_thread));
}

static struct pipe_context *
open_shim_ctx(int *fd_out, struct pipe_screen **screen_out,
              driOptionCache *info_out, driOptionCache *cache_out)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driParseOptionInfo(info_out, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {
      .options = cache_out,
      .options_info = info_out,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);

   *fd_out = fd;
   *screen_out = screen;
   return pctx;
}

static void
check_compute_state_leaks(void)
{
   int fd = -1;
   struct pipe_screen *screen = NULL;
   driOptionCache info, cache;
   struct pipe_context *pctx = open_shim_ctx(&fd, &screen, &info, &cache);
   struct agx_device *dev = agx_device(screen);
   struct agx_context *ctx = agx_context(pctx);

   /* Bind a compute constant buffer and sampler view, leaving compute sampler
    * states unbound. Internal compute blits / image_copy_buffer / mipmaps must
    * preserve exact refcounts and leave compute sampler slot 0 unbound. */
   struct pipe_resource cb_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 256,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_CONSTANT_BUFFER,
   };
   struct pipe_resource *cb_rsrc = screen->resource_create(screen, &cb_templ);
   CHECK(cb_rsrc != NULL);

   struct pipe_resource tex_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 0,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *sv_tex = screen->resource_create(screen, &tex_templ);
   CHECK(sv_tex != NULL);

   struct pipe_sampler_view sv_templ;
   u_sampler_view_default_template(&sv_templ, sv_tex, sv_tex->format);
   struct pipe_sampler_view *sv = pctx->create_sampler_view(pctx, sv_tex, &sv_templ);
   CHECK(sv != NULL);

   struct pipe_constant_buffer cb = {
      .buffer = cb_rsrc,
      .buffer_offset = 0,
      .buffer_size = 256,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
   pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &sv);

   const int cb_ref_before = cb_rsrc->reference.count;
   const int sv_ref_before = sv->reference.count;
   CHECK(ctx->stage[MESA_SHADER_COMPUTE].sampler_count == 0);
   CHECK(ctx->stage[MESA_SHADER_COMPUTE].valid_samplers == 0);

   if (agx_chip_command_stream_generation(dev->chip) == AGX_CS_GENERATION_AGX2) {
      struct pipe_resource *src = screen->resource_create(screen, &tex_templ);
      struct pipe_resource *dst = screen->resource_create(screen, &tex_templ);
      CHECK(src && dst);

      struct pipe_blit_info blit = {
         .src = {
            .resource = src,
            .level = 0,
            .format = src->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1},
         },
         .dst = {
            .resource = dst,
            .level = 0,
            .format = dst->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 64, .height = 64, .depth = 1},
         },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      pctx->blit(pctx, &blit);
      pctx->flush(pctx, NULL, 0);

      CHECK(cb_rsrc->reference.count == cb_ref_before);
      CHECK(sv->reference.count == sv_ref_before);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].sampler_count == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].valid_samplers == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].samplers[0] == NULL);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].cb[0].buffer == cb_rsrc);
      CHECK(&ctx->stage[MESA_SHADER_COMPUTE].textures[0]->base == sv);

      pipe_resource_reference(&dst, NULL);
      pipe_resource_reference(&src, NULL);
   } else if (agx_chip_native_agx3(dev->chip)) {
      struct pipe_resource buf_templ = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 256 * 256 * 4,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *pbo = screen->resource_create(screen, &buf_templ);
      CHECK(pbo != NULL);

      struct pipe_resource tex_big = tex_templ;
      tex_big.width0 = 256;
      tex_big.height0 = 256;
      tex_big.last_level = 2;
      struct pipe_resource *tex = screen->resource_create(screen, &tex_big);
      CHECK(tex != NULL);

      struct pipe_box full = {.width = 256, .height = 256, .depth = 1};
      pctx->image_copy_buffer(pctx, tex, pbo, 0, 256 * 4, 0, 0, &full);
      pctx->flush(pctx, NULL, 0);

      CHECK(cb_rsrc->reference.count == cb_ref_before);
      CHECK(sv->reference.count == sv_ref_before);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].sampler_count == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].valid_samplers == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].samplers[0] == NULL);

      struct pipe_resource tex3d_templ = {
         .target = PIPE_TEXTURE_3D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 2,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      };
      struct pipe_resource *tex3d = screen->resource_create(screen, &tex3d_templ);
      CHECK(tex3d != NULL);
      struct pipe_box box3d = {.width = 64, .height = 64, .depth = 2};
      pctx->image_copy_buffer(pctx, tex3d, pbo, 0, 64 * 4, 64 * 64 * 4, 0, &box3d);
      pctx->flush(pctx, NULL, 0);

      CHECK(cb_rsrc->reference.count == cb_ref_before);
      CHECK(sv->reference.count == sv_ref_before);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].sampler_count == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].valid_samplers == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].samplers[0] == NULL);

      /* Also verify agx_generate_mipmap_sampled() preserves exact refcounts
       * and leaves compute sampler slot 0 unbound. */
      CHECK(pctx->generate_mipmap(pctx, tex, tex->format, 0, 2, 0, 0));
      pctx->flush(pctx, NULL, 0);

      CHECK(cb_rsrc->reference.count == cb_ref_before);
      CHECK(sv->reference.count == sv_ref_before);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].sampler_count == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].valid_samplers == 0);
      CHECK(ctx->stage[MESA_SHADER_COMPUTE].samplers[0] == NULL);

      pipe_resource_reference(&tex3d, NULL);
      pipe_resource_reference(&tex, NULL);
      pipe_resource_reference(&pbo, NULL);
   }

   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, NULL);
   pctx->set_sampler_views(pctx, MESA_SHADER_COMPUTE, 0, 0, 1, NULL);
   pipe_sampler_view_reference(&sv, NULL);
   pipe_resource_reference(&sv_tex, NULL);
   pipe_resource_reference(&cb_rsrc, NULL);

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
}

static void
check_compute_blit_bounds(void)
{
   int fd = -1;
   struct pipe_screen *screen = NULL;
   driOptionCache info, cache;
   struct pipe_context *pctx = open_shim_ctx(&fd, &screen, &info, &cache);
   struct agx_device *dev = agx_device(screen);
   struct agx_context *ctx = agx_context(pctx);

   if (agx_chip_command_stream_generation(dev->chip) == AGX_CS_GENERATION_AGX2) {
      struct pipe_resource tex_templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *src = screen->resource_create(screen, &tex_templ);
      struct pipe_resource *dst = screen->resource_create(screen, &tex_templ);
      CHECK(src && dst);

      /* 1. Flipped destination box (negative dst width/height) must decline
       * asahi_compute_blit() instead of underflowing expanded_x1 - expanded_x0,
       * falling back to u_blitter's render path. */
      struct pipe_blit_info flipped = {
         .src = {
            .resource = src,
            .level = 0,
            .format = src->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1},
         },
         .dst = {
            .resource = dst,
            .level = 0,
            .format = dst->format,
            .box = {.x = 64, .y = 64, .z = 0, .width = -32, .height = -32, .depth = 1},
         },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      pctx->blit(pctx, &flipped);
      struct agx_batch *writer = agx_writer_get(ctx, agx_resource(dst)->bo->handle);
      CHECK(writer != NULL);
      CHECK(!agx_batch_is_compute(writer));
      pctx->flush(pctx, NULL, 0);

      /* 2. Zero-depth blit must not enter asahi_compute_blit() and underflow
       * last_layer = z + depth - 1 or emit a compute batch. */
      struct pipe_resource *dst0 = screen->resource_create(screen, &tex_templ);
      CHECK(dst0 != NULL);
      struct pipe_blit_info zero_depth = {
         .src = {
            .resource = src,
            .level = 0,
            .format = src->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 0},
         },
         .dst = {
            .resource = dst0,
            .level = 0,
            .format = dst0->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 0},
         },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      pctx->blit(pctx, &zero_depth);
      CHECK(agx_writer_get(ctx, agx_resource(dst0)->bo->handle) == NULL);
      pctx->flush(pctx, NULL, 0);

      /* 3. Out-of-bounds dst.box.x past mip width must decline compute blit
       * instead of underflowing expanded_x1 - expanded_x0. */
      struct pipe_resource *dst_oob = screen->resource_create(screen, &tex_templ);
      CHECK(dst_oob != NULL);
      struct pipe_blit_info oob_dst = {
         .src = {
            .resource = src,
            .level = 0,
            .format = src->format,
            .box = {.x = 0, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1},
         },
         .dst = {
            .resource = dst_oob,
            .level = 0,
            .format = dst_oob->format,
            .box = {.x = 96, .y = 0, .z = 0, .width = 32, .height = 32, .depth = 1},
         },
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };
      pctx->blit(pctx, &oob_dst);
      writer = agx_writer_get(ctx, agx_resource(dst_oob)->bo->handle);
      CHECK(!writer || !agx_batch_is_compute(writer));
      pctx->flush(pctx, NULL, 0);

      pipe_resource_reference(&dst_oob, NULL);
      pipe_resource_reference(&dst0, NULL);
      pipe_resource_reference(&dst, NULL);
      pipe_resource_reference(&src, NULL);
   }

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
}

static void
check_image_copy_bounds(void)
{
   int fd = -1;
   struct pipe_screen *screen = NULL;
   driOptionCache info, cache;
   struct pipe_context *pctx = open_shim_ctx(&fd, &screen, &info, &cache);
   struct agx_device *dev = agx_device(screen);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource buf_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 64 * 64 * 4,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *pbo = screen->resource_create(screen, &buf_templ);
   struct pipe_resource *dst_buf = screen->resource_create(screen, &buf_templ);
   CHECK(pbo && dst_buf);

   /* 1. Out-of-bounds destination box in image_copy_buffer must be ignored
    * without marking the texture valid or emitting a GPU write. */
   if (pctx->image_copy_buffer) {
      struct pipe_resource tex3d_templ = {
         .target = PIPE_TEXTURE_3D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 2,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      };
      struct pipe_resource *tex3d = screen->resource_create(screen, &tex3d_templ);
      CHECK(tex3d != NULL);
      CHECK(!agx_resource_valid(agx_resource(tex3d), 0));

      struct pipe_box oob_box = {
         .x = 40, .y = 0, .z = 0, .width = 32, .height = 4, .depth = 1
      };
      pctx->image_copy_buffer(pctx, tex3d, pbo, 0, 32 * 4, 0, 0, &oob_box);
      CHECK(!agx_resource_valid(agx_resource(tex3d), 0));
      CHECK(agx_writer_get(ctx, agx_resource(tex3d)->bo->handle) == NULL);
      pipe_resource_reference(&tex3d, NULL);
   }

   /* 2. Negative width or OOB offset in buffer-to-buffer resource_copy_region
    * must be ignored instead of wrapping unsigned byte count. */
   if (!agx_chip_g17_m5(dev->chip)) {
      struct pipe_box neg_box = {
         .x = 0, .y = 0, .z = 0, .width = -4, .height = 1, .depth = 1
      };
      pctx->resource_copy_region(pctx, dst_buf, 0, 0, 0, 0, pbo, 0, &neg_box);
      CHECK(agx_writer_get(ctx, agx_resource(dst_buf)->bo->handle) == NULL);

      struct pipe_box oob_src = {
         .x = (int)pbo->width0, .y = 0, .z = 0, .width = 16, .height = 1, .depth = 1
      };
      pctx->resource_copy_region(pctx, dst_buf, 0, 0, 0, 0, pbo, 0, &oob_src);
      CHECK(agx_writer_get(ctx, agx_resource(dst_buf)->bo->handle) == NULL);
   }

   pctx->flush(pctx, NULL, 0);
   pipe_resource_reference(&dst_buf, NULL);
   pipe_resource_reference(&pbo, NULL);

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
}

static void
check_image_copy_stride_wrap(void)
{
   int fd = -1;
   struct pipe_screen *screen = NULL;
   driOptionCache info, cache;
   struct pipe_context *pctx = open_shim_ctx(&fd, &screen, &info, &cache);
   struct agx_context *ctx = agx_context(pctx);

   if (pctx->image_copy_buffer) {
      struct pipe_resource buf_templ = {
         .target = PIPE_BUFFER,
         .format = PIPE_FORMAT_R8_UNORM,
         .width0 = 64 * 64 * 4,
         .height0 = 1,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *pbo = screen->resource_create(screen, &buf_templ);
      CHECK(pbo != NULL);

      struct pipe_resource tex3d_templ = {
         .target = PIPE_TEXTURE_3D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 2,
         .array_size = 1,
         .last_level = 0,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
      };
      struct pipe_resource *tex3d = screen->resource_create(screen, &tex3d_templ);
      CHECK(tex3d != NULL);
      CHECK(!agx_resource_valid(agx_resource(tex3d), 0));

      /* 32-bit layer_stride multiplication overflow (nblocksy * row_stride ==
       * 2 * 0x80000000u wraps to 0) must NOT bypass the buf->width0 check. */
      const unsigned saved_width0 = pbo->width0;
      pbo->width0 = 0x80000010u;
      struct pipe_box wrap_box = {
         .x = 0, .y = 0, .z = 0, .width = 1, .height = 2, .depth = 2
      };
      pctx->image_copy_buffer(pctx, tex3d, pbo, 0, 0x80000000u, 0, 0, &wrap_box);
      pbo->width0 = saved_width0;
      CHECK(!agx_resource_valid(agx_resource(tex3d), 0));
      CHECK(agx_writer_get(ctx, agx_resource(tex3d)->bo->handle) == NULL);

      pctx->flush(pctx, NULL, 0);
      pipe_resource_reference(&tex3d, NULL);
      pipe_resource_reference(&pbo, NULL);
   }

   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);
}

int
main(int argc, char **argv)
{
   if (argc > 1 && !strcmp(argv[1], "--check-tiled-plan-bounds")) {
      check_tiled_plan_bounds();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "--check-compute-state-leaks")) {
      check_compute_state_leaks();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "--check-compute-blit-bounds")) {
      check_compute_blit_bounds();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "--check-image-copy-bounds")) {
      check_image_copy_bounds();
      return 0;
   }
   if (argc > 1 && !strcmp(argv[1], "--check-image-copy-stride-wrap")) {
      check_image_copy_stride_wrap();
      return 0;
   }

   check_block_buf2img_formats();
   check_alignment_and_tiled_plan();
   check_tiled_plan_bounds();

   if (argc > 1 && !strcmp(argv[1], "--unit-only"))
      return 0;

   check_shim_paths();
   check_compute_state_leaks();
   check_compute_blit_bounds();
   check_image_copy_bounds();
   check_image_copy_stride_wrap();
   return 0;
}
