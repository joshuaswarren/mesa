/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "pipe/p_defines.h"
#include "util/u_draw.h"
#include "util/u_dump.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
#include "agx_state.h"

static struct pipe_stream_output_target *
agx_create_stream_output_target(struct pipe_context *pctx,
                                struct pipe_resource *prsc,
                                unsigned buffer_offset, unsigned buffer_size)
{
   if (!pctx || !pctx->screen || !prsc)
      return NULL;

   struct agx_streamout_target *target = CALLOC_STRUCT(agx_streamout_target);

   if (!target)
      return NULL;

   pipe_reference_init(&target->base.reference, 1);
   pipe_resource_reference(&target->base.buffer, prsc);

   target->base.context = pctx;
   target->base.buffer_offset = buffer_offset;
   target->base.buffer_size =
      agx_buffer_range_in_resource(prsc, buffer_offset, buffer_size);

   /* Called directly on the frontend thread under u_threaded_context: allocate
    * the offset buffer via screen and initialize its fresh BO map directly
    * without touching pctx.
    */
   target->offset = pipe_buffer_create(pctx->screen, PIPE_BIND_GLOBAL,
                                       PIPE_USAGE_DEFAULT, 4);
   if (!target->offset) {
      pipe_resource_reference(&target->base.buffer, NULL);
      FREE(target);
      return NULL;
   }

   struct agx_resource *offset_rsrc = agx_resource(target->offset);
   uint32_t *offset_map = offset_rsrc->bo ? agx_bo_map(offset_rsrc->bo) : NULL;
   if (!offset_map) {
      pipe_resource_reference(&target->offset, NULL);
      pipe_resource_reference(&target->base.buffer, NULL);
      FREE(target);
      return NULL;
   }
   *offset_map = 0;
   BITSET_SET(offset_rsrc->data_valid, 0);
   agx_valid_buffer_range_add(offset_rsrc, 0, 4);

   return &target->base;
}

static void
agx_stream_output_target_destroy(struct pipe_context *pctx,
                                 struct pipe_stream_output_target *target)
{
   if (!target)
      return;

   struct agx_streamout_target *tgt = agx_so_target(target);

   pipe_resource_reference(&tgt->base.buffer, NULL);
   pipe_resource_reference(&tgt->offset, NULL);
   FREE(target);
}

static void
agx_set_stream_output_targets(struct pipe_context *pctx, unsigned num_targets,
                              struct pipe_stream_output_target **targets,
                              const unsigned *offsets,
                              enum mesa_prim output_prim)
{
   if (!pctx)
      return;

   struct agx_context *ctx = agx_context(pctx);
   struct agx_streamout *so = &ctx->streamout;

   if (num_targets > ARRAY_SIZE(so->targets))
      num_targets = ARRAY_SIZE(so->targets);
   if (num_targets > 0 && !targets)
      num_targets = 0;

   for (unsigned i = 0; i < num_targets; i++) {
      /* From the Gallium documentation:
       *
       *    -1 means the buffer should be appended to, and everything else sets
       *    the internal offset.
       *
       * We append regardless, so just check for != -1. Yes, using a negative
       * sentinel value with an unsigned type is bananas. But it's in the
       * Gallium contract and it will work out fine. Probably should be
       * redefined to be ~0 instead of -1 but it doesn't really matter.
       */
      if (offsets && offsets[i] != ~0u && targets[i] != NULL) {
         struct pipe_resource *offset_buf = agx_so_target(targets[i])->offset;
         if (offset_buf)
            tc_buffer_write(pctx, offset_buf, 0, 4, &offsets[i]);
      }

      pipe_so_target_reference(&so->targets[i], targets[i]);
   }

   for (unsigned i = num_targets; i < so->num_targets; i++)
      pipe_so_target_reference(&so->targets[i], NULL);

   so->num_targets = num_targets;
}

static struct pipe_stream_output_target *
get_target(struct agx_context *ctx, unsigned buffer)
{
   if (buffer < ctx->streamout.num_targets)
      return ctx->streamout.targets[buffer];
   else
      return NULL;
}

/*
 * Return the address of the indexed streamout buffer. This will be
 * pushed into the streamout shader.
 */
uint64_t
agx_batch_get_so_address(struct agx_batch *batch, unsigned buffer,
                         uint32_t *size)
{
   if (!size)
      return 0;

   if (!batch || !batch->ctx) {
      *size = 0;
      return 0;
   }

   struct pipe_stream_output_target *target = get_target(batch->ctx, buffer);

   /* If there's no target or no in-bounds storage, don't write anything */
   if (!target || !target->buffer) {
      *size = 0;
      return 0;
   }

   const uint32_t clamped_size = agx_buffer_range_in_resource(
      target->buffer, target->buffer_offset, target->buffer_size);
   struct agx_resource *rsrc = agx_resource(target->buffer);
   if (!clamped_size || !rsrc->bo || !rsrc->bo->va) {
      *size = 0;
      return 0;
   }

   /* Otherwise, write the target */
   agx_batch_writes_range(batch, rsrc, target->buffer_offset, clamped_size);

   *size = clamped_size;
   return agx_map_gpu(rsrc) + target->buffer_offset;
}

void
agx_draw_vbo_from_xfb(struct pipe_context *pctx,
                      const struct pipe_draw_info *info, unsigned drawid_offset,
                      const struct pipe_draw_indirect_info *indirect)
{
   if (!pctx || !info || !indirect || !indirect->count_from_stream_output ||
       !pctx->draw_vbo)
      return;

   perf_debug_ctx(agx_context(pctx), "draw auto");

   struct agx_streamout_target *so =
      agx_so_target(indirect->count_from_stream_output);
   if (!so->offset)
      return;

   unsigned offset_B = 0;
   pipe_buffer_read(pctx, so->offset, 0, 4, &offset_B);

   unsigned count = so->stride ? (offset_B / so->stride) : 0;

   struct pipe_draw_start_count_bias draw = {
      .start = 0,
      .count = count,
   };

   pctx->draw_vbo(pctx, info, drawid_offset, NULL, &draw, 1);
}

static uint64_t
xfb_prims_for_vertices(enum mesa_prim mode, unsigned verts)
{
   uint64_t v = verts;

   switch (mode) {
   case MESA_PRIM_POINTS:
      return v;
   case MESA_PRIM_LINES:
      return v / 2;
   case MESA_PRIM_LINE_LOOP:
      return v >= 2 ? v : 0;
   case MESA_PRIM_LINE_STRIP:
      return v >= 2 ? v - 1 : 0;
   case MESA_PRIM_TRIANGLES:
      return v / 3;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return v >= 3 ? v - 2 : 0;
   case MESA_PRIM_LINES_ADJACENCY:
      return v / 4;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return v >= 4 ? v - 3 : 0;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return v / 6;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return v >= 6 ? 1 + (v - 6) / 2 : 0;
   /* The GL spec isn't super clear about this, but it implies that quads are
    * supposed to be tessellated into primitives and piglit
    * (ext_transform_feedback-tessellation quads) checks this.
    */
   case MESA_PRIM_QUADS:
      return (v / 4) * 2;
   case MESA_PRIM_QUAD_STRIP:
      return v >= 4 ? ((v - 2) / 2) * 2 : 0;
   case MESA_PRIM_POLYGON:
      return v >= 3 ? 1 : 0;
   default:
      return 0;
   }
}

/*
 * Count generated primitives on the CPU for transform feedback. This only works
 * in the absence of indirect draws, geometry shaders, or tessellation.
 */
void
agx_primitives_update_direct(struct agx_context *ctx,
                             const struct pipe_draw_info *info,
                             const struct pipe_draw_start_count_bias *draw)
{
   if (!ctx || !info || !draw || !ctx->active_queries ||
       !ctx->prims_generated[0] || ctx->stage[MESA_SHADER_GEOMETRY].shader)
      return;

   agx_query_increment_cpu(
      ctx, ctx->prims_generated[0],
      xfb_prims_for_vertices(info->mode, draw->count) * info->instance_count);
}

void
agx_init_streamout_functions(struct pipe_context *ctx)
{
   if (!ctx)
      return;

   ctx->create_stream_output_target = agx_create_stream_output_target;
   ctx->stream_output_target_destroy = agx_stream_output_target_destroy;
   ctx->set_stream_output_targets = agx_set_stream_output_targets;
}
