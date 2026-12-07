/*
 * Copyright 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */
#include <stdio.h>
#include <stdlib.h>
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/macros.h"
#include "agx_device.h"
#include "agx_state.h"
#include "pool.h"

/* 32 zero bytes, uploaded once per batch, for a constant or storage buffer
 * binding with nothing in range. Robust access redirects an out-of-bounds
 * load to offset 0 instead of dropping it, so the sink must hold the widest
 * load, a dvec4.
 */
static uint64_t
agx_batch_zero_sink(struct agx_batch *batch)
{
   if (!batch->zero_sink) {
      static const uint32_t zeroes[8] = {0};
      batch->zero_sink =
         agx_pool_upload_aligned(&batch->pool, zeroes, sizeof(zeroes), 16);
   }

   return batch->zero_sink;
}

#define AGX_UNIFORMS_VA_LIMIT (UINT64_C(1) << 48)

static uint64_t
agx_resource_buffer_bytes(const struct agx_resource *rsrc)
{
   if (!rsrc || !rsrc->bo || !rsrc->bo->va)
      return 0;

   const uint64_t va_addr = rsrc->bo->va->addr;
   if (!va_addr || va_addr >= AGX_UNIFORMS_VA_LIMIT)
      return 0;

   uint64_t limit_B = MIN2((uint64_t)rsrc->layout.size_B, rsrc->bo->va->size_B);
   limit_B = MIN2(limit_B, (uint64_t)rsrc->bo->size);
   limit_B = MIN2(limit_B, AGX_UNIFORMS_VA_LIMIT - va_addr);
   if (limit_B <= rsrc->layout.level_offsets_B[0])
      return 0;

   return limit_B - rsrc->layout.level_offsets_B[0];
}

static uint32_t
agx_clamp_buffer_binding(struct pipe_resource *prsc, unsigned offset,
                         unsigned size)
{
   if (!prsc || !size)
      return 0;

   const uint64_t total_B = agx_resource_buffer_bytes(agx_resource(prsc));
   if (offset >= total_B)
      return 0;

   return (uint32_t)MIN2((uint64_t)size, total_B - offset);
}

static uint64_t
agx_const_buffer_ptr(struct agx_batch *batch, mesa_shader_stage stage,
                     struct pipe_constant_buffer *cb, uint32_t *size_out)
{
   if (cb->buffer) {
      /* Clamp to the portion of the range inside the resource so out-of-range
       * offsets read the zero sink rather than past the end of the BO.
       */
      const uint32_t clamped_size =
         agx_clamp_buffer_binding(cb->buffer, cb->buffer_offset,
                                  cb->buffer_size);
      *size_out = clamped_size;
      if (clamped_size == 0)
         return agx_batch_zero_sink(batch);

      struct agx_resource *rsrc = agx_resource(cb->buffer);
      agx_batch_reads_range(batch, rsrc, cb->buffer_offset, clamped_size);
      if (stage != MESA_SHADER_FRAGMENT && stage != MESA_SHADER_COMPUTE)
         agx_batch_note_vtx_read(batch, rsrc);
      return agx_map_gpu(rsrc) + cb->buffer_offset;
   }

   /* agx_set_constant_buffer() could not upload a user buffer: the shader
    * would read address 0, so drop the batch (agx_batch_alloc_failed).
    * Otherwise (e.g. OpenGL st_bind_ubos() unbinding a UBO by passing a
    * non-NULL empty pipe_constant_buffer), point the slot at the zero sink
    * so robust_buffer_access_behavior never faults GPU VA 0x0.
    */
   *size_out = 0;
   if (cb->user_buffer) {
      batch->pool.failed = true;
      return 0;
   }

   return agx_batch_zero_sink(batch);
}

static bool
agx_vs_root_changed(const struct agx_batch *batch,
                    const struct agx_compiled_shader *hw_vs)
{
   if (hw_vs->root_uniforms_upload_size == UINT16_MAX ||
       hw_vs->push_range_count > ARRAY_SIZE(hw_vs->push))
      return true;

   for (unsigned i = 0; i < hw_vs->push_range_count; ++i) {
      const struct agx_push_range *push = &hw_vs->push[i];
      if (push->table != AGX_SYSVAL_TABLE_ROOT)
         continue;

      const size_t range_B = (size_t)push->length * 2;
      if ((size_t)push->offset > sizeof(batch->uniforms) ||
          range_B > sizeof(batch->uniforms) - push->offset)
         return true;

      if (memcmp((const uint8_t *)&batch->vs_root + push->offset,
                 (const uint8_t *)&batch->uniforms + push->offset,
                 range_B) != 0)
         return true;
   }

   return false;
}

void
agx_upload_vbos(struct agx_batch *batch)
{
   if (!batch || !batch->ctx)
      return;

   struct agx_context *ctx = batch->ctx;
   struct agx_vertex_elements *attribs = ctx->attributes;
   const unsigned max_attribs =
      MIN2(ARRAY_SIZE(batch->uniforms.attrib_base),
           ARRAY_SIZE(batch->uniforms.attrib_clamp));

   if (!attribs) {
      const unsigned prev = MIN2(batch->uploaded_attribs, max_attribs);
      for (unsigned i = 0; i < prev; ++i) {
         batch->uniforms.attrib_base[i] = 0;
         batch->uniforms.attrib_clamp[i] = 0;
      }
      batch->uploaded_attribs = 0;
      return;
   }

   uint64_t buffers[PIPE_MAX_ATTRIBS] = {0};
   size_t buf_sizes[PIPE_MAX_ATTRIBS] = {0};
   const unsigned max_vbs =
      MIN2(ARRAY_SIZE(buffers), ARRAY_SIZE(ctx->vertex_buffers));

   u_foreach_bit(vbo, ctx->vb_mask) {
      if ((unsigned)vbo >= max_vbs)
         continue;

      struct pipe_vertex_buffer vb = ctx->vertex_buffers[vbo];
      if (vb.is_user_buffer) {
         batch->pool.failed = true;
         continue;
      }

      if (vb.buffer.resource) {
         struct agx_resource *rsrc = agx_resource(vb.buffer.resource);
         const uint64_t total_B = agx_resource_buffer_bytes(rsrc);
         if (vb.buffer_offset >= total_B)
            continue;

         agx_batch_reads(batch, rsrc);
         agx_batch_note_vtx_read(batch, rsrc);

         buffers[vbo] = agx_map_gpu(rsrc) + vb.buffer_offset;
         buf_sizes[vbo] =
            MIN2(total_B - vb.buffer_offset, (uint64_t)UINT32_MAX);
      }
   }

   const unsigned attribs_cap =
      MIN2(max_attribs,
           MIN2(ARRAY_SIZE(attribs->buffers),
                MIN2(ARRAY_SIZE(attribs->key),
                     ARRAY_SIZE(attribs->src_offsets))));
   const unsigned count = MIN2(attribs->num_attribs, attribs_cap);
   for (unsigned i = 0; i < count; ++i) {
      unsigned buf = attribs->buffers[i];
      uint64_t base = buf < max_vbs ? buffers[buf] : 0;
      size_t size = buf < max_vbs ? buf_sizes[buf] : 0;
      uint64_t addr;

      batch->uniforms.attrib_clamp[i] = agx_calculate_vbo_clamp(
         base, attribs->key[i].format, size, attribs->key[i].stride,
         attribs->src_offsets[i], &addr);

      batch->uniforms.attrib_base[i] = addr;
   }

   const unsigned prev = MIN2(batch->uploaded_attribs, max_attribs);
   for (unsigned i = count; i < prev; ++i) {
      batch->uniforms.attrib_base[i] = 0;
      batch->uniforms.attrib_clamp[i] = 0;
   }
   batch->uploaded_attribs = count;
}

void
agx_upload_uniforms(struct agx_batch *batch,
                    struct agx_compiled_shader *hw_vs)
{
   if (!batch || !batch->ctx || !batch->ctx->base.screen)
      return;

   struct agx_context *ctx = batch->ctx;
   struct agx_device *dev = agx_device(ctx->base.screen);
   size_t root_size = sizeof(struct agx_draw_uniforms);

   batch->uniforms.sample_mask = ctx->sample_mask;

   assert(_mesa_float_to_half(0.5) == 0x3800);
   batch->uniforms.clip_z_coeff =
      (ctx->rast && !ctx->rast->base.clip_halfz) ? 0x3800 : 0x0;

   batch->uniforms.sprite_mask =
      (batch->reduced_prim == MESA_PRIM_POINTS && ctx->rast)
         ? ctx->rast->base.sprite_coord_enable
         : 0;

   /* Graphics draws without geometry/tessellation read only the pushed prefix
    * of agx_draw_uniforms unless a shader loads the root table address itself
    * (root_uniforms_upload_size == UINT16_MAX). On incremental encoders, a
    * vertex-only update after the first draw reuses the latched fragment
    * program, so only hw_vs consumes the root upload. When only VS stage
    * descriptors changed (e.g. a dynamic UBO binding) and none of hw_vs's
    * pushed root ranges changed since batch->vs_root, reuse the existing root
    * upload directly. */
   if (hw_vs && !ctx->gs && !ctx->in_tess && ctx->fs) {
      const bool vs_only_update =
         batch->draws > 0 && !agx_chip_hal300_path(dev->chip) &&
         !(ctx->dirty & ~(AGX_DIRTY_VS | AGX_DIRTY_VERTEX));
      if (vs_only_update && !(ctx->dirty & AGX_DIRTY_VERTEX) &&
          batch->vs_root_valid &&
          batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT] &&
          !agx_vs_root_changed(batch, hw_vs))
         return;

      uint16_t max_upload = hw_vs->root_uniforms_upload_size;
      if (!vs_only_update) {
         const struct agx_compiled_shader *fs =
            (ctx->linked.fs && ctx->linked.fs->inline_blend_fs)
               ? ctx->linked.fs->inline_blend_fs
               : ctx->fs;
         max_upload = MAX2(max_upload, fs->root_uniforms_upload_size);
      }
      if (max_upload != UINT16_MAX) {
         root_size =
            CLAMP((size_t)max_upload, 16u, sizeof(struct agx_draw_uniforms));
      }
   }

   struct agx_ptr root_ptr = agx_pool_alloc_aligned(&batch->pool, root_size, 16);

   batch->uniforms.tables[AGX_SYSVAL_TABLE_ROOT] = root_ptr.gpu;

   if (hw_vs && agx_chip_native_agx3(dev->chip)) {
      /* Keep the old immutable upload for unchanged vertex inputs, including
       * fragment-only root updates. The unconditional native VS update used
       * to cover root inputs not represented by VS dirty bits. Compare the
       * ranges actually consumed by the hardware VS so query/statistic and
       * indirect table pointer changes cannot leave it reading stale data.
       * Use cached CPU memory: GPU pool mappings are write-combined. */
      if (!(ctx->dirty & AGX_DIRTY_VS) && batch->vs_root_valid &&
          agx_vs_root_changed(batch, hw_vs))
         ctx->dirty |= AGX_DIRTY_VS;

      if (root_ptr.gpu && root_ptr.gpu < AGX_UNIFORMS_VA_LIMIT &&
          root_size <= AGX_UNIFORMS_VA_LIMIT - root_ptr.gpu) {
         memcpy(&batch->vs_root, &batch->uniforms, sizeof(batch->vs_root));
         batch->vs_root_valid = true;
      } else {
         batch->vs_root_valid = false;
      }
   }

   if (root_ptr.cpu)
      memcpy(root_ptr.cpu, &batch->uniforms, root_size);
}

void
agx_set_sampler_uniforms(struct agx_batch *batch, mesa_shader_stage stage)
{
   if (!batch || !batch->ctx || !batch->ctx->base.screen ||
       (unsigned)stage >= MIN2(ARRAY_SIZE(batch->ctx->stage),
                               ARRAY_SIZE(batch->stage_uniforms)))
      return;

   struct agx_context *ctx = batch->ctx;
   struct agx_stage *st = &ctx->stage[stage];
   struct agx_stage_uniforms *unif = &batch->stage_uniforms[stage];
   struct agx_device *dev = agx_device(ctx->base.screen);
   const unsigned max_samplers = MIN2(
      ARRAY_SIZE(st->samplers),
      MIN2(ARRAY_SIZE(unif->lod_bias),
           MIN2(ARRAY_SIZE(unif->custom_border_sampler_handle),
                MIN2(ARRAY_SIZE(unif->custom_border),
                     MIN2(ARRAY_SIZE(unif->custom_border_compare_func),
                          MIN2(ARRAY_SIZE(unif->custom_border_compare),
                               ARRAY_SIZE(unif->sampler_handle)))))));

   const bool custom_border = agx_chip_agx3_path(dev->chip);
   if (custom_border) {
      for (unsigned s = 0; s < max_samplers; ++s) {
         unif->custom_border_sampler_handle[s] = -1;
         memset(unif->custom_border[s], 0, sizeof(unif->custom_border[s]));
         unif->custom_border_compare_func[s] = 0;
         if (dev->chip == AGX_CHIP_G18G)
            unif->custom_border_compare[s] = 0;
      }
   }

   u_foreach_bit(s, st->valid_samplers) {
      if ((unsigned)s >= max_samplers || !st->samplers[s])
         continue;

      unif->lod_bias[s] = st->samplers[s]->lod_bias_as_fp16;

      if (custom_border && st->samplers[s]->uses_custom_border) {
         uint16_t handle;
         if (!agx_gallium_g17p_custom_border_handle(dev->chip, s, &handle)) {
            batch->pool.failed = true;
            continue;
         }

         unif->custom_border_sampler_handle[s] = handle;
         memcpy(unif->custom_border[s], st->samplers[s]->custom_border,
                sizeof(unif->custom_border[s]));

         if (agx_shadow_gather_custom_border(dev->chip)) {
            const struct pipe_sampler_state *sampler = &st->samplers[s]->base;
            const unsigned cmp = sampler->compare_func & 0x7u;
            unif->custom_border_compare_func[s] = cmp;
            if ((unsigned)sampler->border_color_format < PIPE_FORMAT_COUNT) {
               const struct util_format_description *desc =
                  util_format_description(sampler->border_color_format);
               if (desc && util_format_has_depth(desc) &&
                   desc->channel[0].type != UTIL_FORMAT_TYPE_FLOAT)
                  unif->custom_border_compare_func[s] |=
                     AGX_BORDER_COMPARE_CLAMP_REF;
            }
         }

         if (dev->chip == AGX_CHIP_G18G) {
            const struct pipe_sampler_state *state = &st->samplers[s]->base;
            const unsigned cmp = state->compare_func & 0x7u;
            const bool fixed_depth =
               (unsigned)state->border_color_format < PIPE_FORMAT_COUNT &&
               util_format_is_depth_or_stencil(state->border_color_format) &&
               state->border_color_format != PIPE_FORMAT_Z32_FLOAT &&
               state->border_color_format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
            unif->custom_border_compare[s] =
               (uint16_t)(cmp | (fixed_depth ? 8u : 0u));
         }
      }
   }

   /* Materialize indirect sampler handles. AGX2 uses its global heap; G17P
    * and G17G index the native per-stage table uploaded with the graphics
    * program (G17G's sixteenth API sampler, handle 16, is past the
    * immediate field and read the heap handle's empty entry instead:
    * GLES3 texture.units.all_units). */
   if (st->shader && st->shader->uses_bindless_samplers) {
      u_foreach_bit(s, st->valid_samplers) {
         if ((unsigned)s >= max_samplers || !st->samplers[s])
            continue;

         if (agx_chip_agx3_path(dev->chip)) {
            /* The G17P graphics Ioto program publishes the per-stage HAL200
             * table directly. Indirect operands therefore name the same
             * i+1 entries as immediate operands; the old 28+index handle
             * belongs to AGX2's separate 8-byte global heap. */
            uint16_t native_handle;
            if (!agx_gallium_g17p_sampler_handle(dev->chip, s,
                                                  &native_handle)) {
               batch->pool.failed = true;
               unif->sampler_handle[s] = 0;
               continue;
            }
            unif->sampler_handle[s] = native_handle;
         } else if (batch->sampler_heap.count >= AGX_SAMPLER_HEAP_SIZE) {
            batch->pool.failed = true;
            unif->sampler_handle[s] = 0;
         } else {
            const unsigned idx = agx_sampler_heap_add(
               dev, &batch->sampler_heap,
               &st->samplers[s]->desc_without_custom_border);
            if (!batch->sampler_heap.bo || idx > UINT16_MAX - 28u) {
               batch->pool.failed = true;
               unif->sampler_handle[s] = 0;
            } else {
               unif->sampler_handle[s] = (uint16_t)(28u + idx);
            }
         }
      }
   }
}

void
agx_set_cbuf_uniforms(struct agx_batch *batch, mesa_shader_stage stage)
{
   if (!batch || !batch->ctx ||
       (unsigned)stage >= MIN2(ARRAY_SIZE(batch->ctx->stage),
                               ARRAY_SIZE(batch->stage_uniforms)))
      return;

   struct agx_stage *st = &batch->ctx->stage[stage];
   struct agx_stage_uniforms *unif = &batch->stage_uniforms[stage];
   const unsigned max_cbs =
      MIN2(ARRAY_SIZE(st->cb),
           MIN2(ARRAY_SIZE(unif->ubo_base), ARRAY_SIZE(unif->ubo_size)));

   for (unsigned cb = 0; cb < max_cbs; ++cb) {
      if (cb < 32u && (st->cb_mask & BITFIELD_BIT(cb))) {
         uint32_t clamped_size = 0;
         unif->ubo_base[cb] =
            agx_const_buffer_ptr(batch, stage, &st->cb[cb], &clamped_size);
         unif->ubo_size[cb] = clamped_size;
      } else {
         unif->ubo_base[cb] = agx_batch_zero_sink(batch);
         unif->ubo_size[cb] = 0;
      }
   }

   /* st/mesa binds constant buffer 0 whenever the program reads it, unless
    * uploading it ran out of memory. The unbound slot points at the batch's
    * 32-byte zero sink, which the default uniform block reads past, so drop
    * the batch (agx_batch_alloc_failed).
    */
   if (st->shader && st->shader->info.reads_cb0 &&
       !(st->cb_mask & BITFIELD_BIT(0)))
      batch->pool.failed = true;
}

void
agx_set_ssbo_uniforms(struct agx_batch *batch, mesa_shader_stage stage)
{
   if (!batch || !batch->ctx ||
       (unsigned)stage >= MIN2(ARRAY_SIZE(batch->ctx->stage),
                               ARRAY_SIZE(batch->stage_uniforms)))
      return;

   struct agx_stage *st = &batch->ctx->stage[stage];
   struct agx_stage_uniforms *unif = &batch->stage_uniforms[stage];
   const unsigned max_ssbos =
      MIN2(ARRAY_SIZE(st->ssbo),
           MIN2(ARRAY_SIZE(unif->ssbo_base), ARRAY_SIZE(unif->ssbo_size)));

   /* TODO: Optimize the sink with soft fault. */
   uint64_t sink = agx_batch_zero_sink(batch);

   const bool pre_frag =
      stage != MESA_SHADER_FRAGMENT && stage != MESA_SHADER_COMPUTE;

   /* Consider all shader buffers, needed to avoid faults with
    * e.g. arb_shader_storage_buffer_object-array-ssbo-binding.
    */
   for (unsigned cb = 0; cb < max_ssbos; ++cb) {
      struct pipe_shader_buffer *sb = &st->ssbo[cb];
      const uint32_t clamped_size =
         agx_clamp_buffer_binding(sb->buffer, sb->buffer_offset,
                                  sb->buffer_size);

      if (clamped_size) {
         struct agx_resource *rsrc = agx_resource(sb->buffer);

         if (cb < 32u && (st->ssbo_writable_mask & BITFIELD_BIT(cb))) {
            agx_batch_writes_storage_range(batch, rsrc, sb->buffer_offset,
                                           clamped_size);
            batch->incoherent_writes = true;
            if (pre_frag)
               batch->vtx_needs_render_barrier = true;
         } else {
            agx_batch_reads_range(batch, rsrc, sb->buffer_offset, clamped_size);
            if (pre_frag)
               agx_batch_note_vtx_read(batch, rsrc);
         }

         unif->ssbo_base[cb] = agx_map_gpu(rsrc) + sb->buffer_offset;
         unif->ssbo_size[cb] = clamped_size;
      } else {
         /* Invalid, so use the sink */
         unif->ssbo_base[cb] = sink;
         unif->ssbo_size[cb] = 0;
      }
   }
}
