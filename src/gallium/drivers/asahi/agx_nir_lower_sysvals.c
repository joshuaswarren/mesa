/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "pipe/p_defines.h"
#include "poly/nir/poly_nir.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"
#include "agx_abi.h"
#include "agx_state.h"
#include "nir.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"

/*
 * Lower all system values to uniform loads. This pass tries to compact ranges
 * of contiguous uploaded uniforms to reduce the draw-time overhead of uploading
 * many tiny ranges. To do so, it works in 4 steps:
 *
 * 1. Lower NIR sysvals to loads from the system value buffers.
 * 2. Walk the NIR, recording loads from system value buffers.
 * 2. Walk the ranges of uniforms needed, compacting into contiguous ranges.
 * 3. Fill in the load_preamble instructions with the real uniforms.
 */

#define MAX_TABLE_SIZE sizeof(struct agx_stage_uniforms)
static_assert(sizeof(struct agx_draw_uniforms) <= MAX_TABLE_SIZE, "packed");
static_assert(2 * sizeof(uint32_t) <= MAX_TABLE_SIZE, "params table fits");
static_assert(3 * sizeof(uint32_t) <= MAX_TABLE_SIZE, "grid table fits");
static_assert(sizeof(struct agx_draw_uniforms) % 4 == 0,
              "agx_draw_uniforms must be dword-sized for dword push padding");
static_assert(sizeof(struct agx_stage_uniforms) % 4 == 0,
              "agx_stage_uniforms must be dword-sized for dword push padding");
static_assert(MAX_TABLE_SIZE <= UINT16_MAX,
              "sysval table byte offsets must fit in uint16_t");

static size_t
sysval_table_size(unsigned table)
{
   switch (table) {
   case AGX_SYSVAL_TABLE_ROOT:
      return sizeof(struct agx_draw_uniforms);
   case AGX_SYSVAL_TABLE_PARAMS:
      return 2 * sizeof(uint32_t);
   case AGX_SYSVAL_TABLE_GRID:
      return 3 * sizeof(uint32_t);
   case AGX_SYSVAL_TABLE_VS:
   case AGX_SYSVAL_TABLE_TCS:
   case AGX_SYSVAL_TABLE_TES:
   case AGX_SYSVAL_TABLE_GS:
   case AGX_SYSVAL_TABLE_FS:
   case AGX_SYSVAL_TABLE_CS:
      return sizeof(struct agx_stage_uniforms);
   default:
      return 0;
   }
}

static bool
ranges_overlap(const void *a, size_t a_size, const void *b, size_t b_size)
{
   if (!a || !b || !a_size || !b_size)
      return false;

   const uintptr_t a_start = (uintptr_t)a;
   const uintptr_t b_start = (uintptr_t)b;
   if (a_start == b_start)
      return true;
   if (a_start < b_start)
      return b_start - a_start < a_size;
   return a_start - b_start < b_size;
}

struct table_state {
   /* Bitset of 16-bit uniforms pushed */
   BITSET_DECLARE(pushed, MAX_TABLE_SIZE / 2);

   /* Element size in 16-bit units, so we may split ranges of different sizes
    * to guarantee natural alignment.
    */
   uint8_t element_size[MAX_TABLE_SIZE / 2];

   /* Maximum length (in 16-bit half-words) of any single load starting at each
    * half-word, so range splitting does not cut across an individual load.
    */
   uint8_t load_span[MAX_TABLE_SIZE / 2];
};

struct state {
   mesa_shader_stage stage, hw_stage;
   unsigned uniform_base;

   /* Array of nir_intrinsic_instr's to fix up at the end */
   struct util_dynarray loads;

   struct table_state tables[AGX_NUM_SYSVAL_TABLES];
};

static nir_def *
load_sysval(nir_builder *b, unsigned dim, unsigned bitsize, uint8_t table,
            uint16_t offset)
{
   return nir_load_sysval_agx(b, dim, bitsize, .desc_set = table,
                              .binding = offset);
}

static nir_def *
load_sysval_root(nir_builder *b, unsigned dim, unsigned bitsize, void *ptr)
{
   return load_sysval(b, dim, bitsize, AGX_SYSVAL_TABLE_ROOT, (uintptr_t)ptr);
}

static nir_def *
load_sysval_indirect(nir_builder *b, unsigned dim, unsigned bitsize,
                     uint8_t table, void *base, nir_def *offset_el)
{
   nir_scalar scalar = {offset_el, 0};
   unsigned stride = (dim * bitsize) / 8;

   if (nir_scalar_is_const(scalar)) {
      /* Load the sysval directly */
      return load_sysval(
         b, dim, bitsize, table,
         (uintptr_t)base + (nir_scalar_as_uint(scalar) * stride));
   } else {
      /* Load the base address of the table */
      struct agx_draw_uniforms *u = NULL;
      nir_def *table_base = load_sysval_root(b, 1, 64, &u->tables[table]);

      /* Load address of the array in the table */
      nir_def *array_base = nir_iadd_imm(b, table_base, (uintptr_t)base);

      /* Index into the table and load */
      nir_def *address = nir_iadd(
         b, array_base, nir_u2u64(b, nir_imul_imm(b, offset_el, stride)));
      return nir_load_global_constant(b, dim, bitsize, address);
   }
}

static nir_def *
clamp_index_u32(nir_builder *b, nir_def *offset_el, unsigned max_val)
{
   if (offset_el->bit_size > 32) {
      return nir_u2u32(
         b, nir_umin(b, offset_el,
                     nir_imm_intN_t(b, max_val, offset_el->bit_size)));
   }
   return nir_umin(b, nir_u2u32(b, offset_el), nir_imm_int(b, max_val));
}

static nir_def *
load_sysval_indirect_clamped(nir_builder *b, unsigned dim, unsigned bitsize,
                             uint8_t table, void *base, nir_def *offset_el,
                             unsigned count)
{
   assert(count > 0);
   nir_scalar scalar = nir_scalar_resolved(offset_el, 0);
   unsigned stride = (dim * bitsize) / 8;

   if (nir_scalar_is_const(scalar)) {
      const unsigned slot =
         (unsigned)MIN2(nir_scalar_as_uint(scalar), (uint64_t)(count - 1));
      return load_sysval(b, dim, bitsize, table,
                         (uintptr_t)base + (slot * stride));
   }

   nir_def *clamped = clamp_index_u32(b, offset_el, count - 1);
   return load_sysval_indirect(b, dim, bitsize, table, base, clamped);
}

static unsigned
stage_table(nir_builder *b)
{
   mesa_shader_stage stage = b->shader->info.stage;
   if (stage == MESA_SHADER_VERTEX && b->shader->info.vs.tes_poly)
      stage = MESA_SHADER_TESS_EVAL;

   assert((unsigned)stage <= MESA_SHADER_COMPUTE);
   return AGX_SYSVAL_STAGE(stage);
}

static nir_def *
load_ubo(nir_builder *b, nir_intrinsic_instr *intr, void *bases)
{
   nir_def *base = load_sysval_indirect_clamped(
      b, 1, 64, stage_table(b), bases, intr->src[0].ssa,
      PIPE_MAX_CONSTANT_BUFFERS);

   nir_def *address = nir_iadd(b, base, nir_u2u64(b, intr->src[1].ssa));

   return nir_load_global_constant(b, intr->num_components, intr->def.bit_size,
                                   address,
                                   .align_mul = nir_intrinsic_align(intr));
}

static nir_def *
load_texture_handle(nir_builder *b, nir_intrinsic_instr *intr, void *base,
                    unsigned texture_descriptor_size)
{
   nir_def *offs_B =
      nir_imul_imm(b, nir_u2u32(b, intr->src[0].ssa),
                   texture_descriptor_size);

   nir_load_sysval_agx(b, 1, 64, .desc_set = stage_table(b),
                       .binding = (uintptr_t)base, .flags = ~0);
   return nir_bindless_image_agx(b, offs_B);
}

static nir_def *
load_provoking_vtx(nir_builder *b)
{
   struct agx_draw_uniforms *u = NULL;
   return load_sysval_root(b, 1, 16, &u->provoking_vertex);
}

static nir_def *
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                bool lower_draw_params, unsigned texture_descriptor_size)
{
   struct agx_draw_uniforms *u = NULL;
   struct agx_stage_uniforms *s = NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
      return load_ubo(b, intr, s->ubo_base);
   case nir_intrinsic_load_texture_handle_agx:
      return load_texture_handle(b, intr, &s->texture_base,
                                 texture_descriptor_size);
   case nir_intrinsic_load_sampler_handle_agx:
      return load_sysval_indirect_clamped(b, 1, 16, stage_table(b),
                                          &s->sampler_handle,
                                          intr->src[0].ssa, PIPE_MAX_SAMPLERS);
   case nir_intrinsic_load_vbo_base_agx:
      return load_sysval_indirect_clamped(b, 1, 64, AGX_SYSVAL_TABLE_ROOT,
                                          &u->attrib_base, intr->src[0].ssa,
                                          PIPE_MAX_ATTRIBS);
   case nir_intrinsic_load_attrib_clamp_agx:
      return load_sysval_indirect_clamped(b, 1, 32, AGX_SYSVAL_TABLE_ROOT,
                                          &u->attrib_clamp, intr->src[0].ssa,
                                          PIPE_MAX_ATTRIBS);
   case nir_intrinsic_load_blend_const_color_r_float:
      return load_sysval_root(b, 1, 32, &u->blend_constant[0]);
   case nir_intrinsic_load_blend_const_color_g_float:
      return load_sysval_root(b, 1, 32, &u->blend_constant[1]);
   case nir_intrinsic_load_blend_const_color_b_float:
      return load_sysval_root(b, 1, 32, &u->blend_constant[2]);
   case nir_intrinsic_load_blend_const_color_a_float:
      return load_sysval_root(b, 1, 32, &u->blend_constant[3]);
   case nir_intrinsic_load_api_sample_mask_agx:
      return load_sysval_root(b, 1, 16, &u->sample_mask);
   case nir_intrinsic_load_sample_positions_agx:
      return load_sysval_root(b, 1, 32, &u->ppp_multisamplectl);
   case nir_intrinsic_load_stat_query_address_poly: {
      const unsigned slot =
         MIN2(nir_intrinsic_base(intr), ARRAY_SIZE(u->pipeline_statistics) - 1);
      return load_sysval_root(b, 1, 64, &u->pipeline_statistics[slot]);
   }
   case nir_intrinsic_load_ssbo_address: {
      nir_def *base = load_sysval_indirect_clamped(
         b, 1, 64, stage_table(b), &s->ssbo_base, intr->src[0].ssa,
         PIPE_MAX_SHADER_BUFFERS);
      if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != 0)
         base = nir_iadd(b, base, nir_u2u64(b, intr->src[1].ssa));
      return base;
   }
   case nir_intrinsic_get_ubo_size:
      return load_sysval_indirect_clamped(b, 1, 32, stage_table(b),
                                          &s->ubo_size, intr->src[0].ssa,
                                          PIPE_MAX_CONSTANT_BUFFERS);
   case nir_intrinsic_get_ssbo_size:
      return load_sysval_indirect_clamped(b, 1, 32, stage_table(b),
                                          &s->ssbo_size, intr->src[0].ssa,
                                          PIPE_MAX_SHADER_BUFFERS);
   case nir_intrinsic_load_vertex_param_buffer_poly:
      return load_sysval_root(b, 1, 64, &u->vertex_params);
   case nir_intrinsic_load_geometry_param_buffer_poly:
      return load_sysval_root(b, 1, 64, &u->geometry_params);
   case nir_intrinsic_load_vs_outputs_poly:
      return load_sysval_root(b, 1, 64, &u->vertex_outputs);
   case nir_intrinsic_load_tess_param_buffer_poly:
      return load_sysval_root(b, 1, 64, &u->tess_params);
   case nir_intrinsic_load_fixed_point_size_agx:
      return load_sysval_root(b, 1, 32, &u->fixed_point_size);
   case nir_intrinsic_load_tex_sprite_mask_agx:
      return load_sysval_root(b, 1, 16, &u->sprite_mask);
   case nir_intrinsic_load_shader_part_tests_zs_agx:
      return load_sysval_root(b, 1, 16, &u->no_epilog_discard);
   case nir_intrinsic_load_clip_z_coeff:
      return nir_f2f32(b, load_sysval_root(b, 1, 16, &u->clip_z_coeff));
   case nir_intrinsic_load_rasterization_stream:
      return nir_imm_int(b, 0);
   case nir_intrinsic_load_depth_never_agx:
      /* TODO: Do we need this workaround for anything in GL? */
      return nir_imm_intN_t(b, 0, 16);
   case nir_intrinsic_load_uvs_index_agx: {
      const unsigned loc =
         MIN2(nir_intrinsic_io_semantics(intr).location,
              ARRAY_SIZE(u->uvs_index) - 1);
      return load_sysval_root(b, 1, 16, &u->uvs_index[loc]);
   }
   case nir_intrinsic_load_is_first_fan_agx:
      return nir_ieq_imm(b, load_provoking_vtx(b), 1);
   case nir_intrinsic_load_provoking_last:
      return nir_b2b32(b, nir_ieq_imm(b, load_provoking_vtx(b), 2));
   default:
      break;
   }

   if (!lower_draw_params)
      return NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_num_workgroups:
      return load_sysval(b, 3, 32, AGX_SYSVAL_TABLE_GRID, 0);
   case nir_intrinsic_load_first_vertex:
      return load_sysval(b, 1, 32, AGX_SYSVAL_TABLE_PARAMS, 0);
   case nir_intrinsic_load_base_instance:
      return load_sysval(b, 1, 32, AGX_SYSVAL_TABLE_PARAMS, 4);
   case nir_intrinsic_load_base_vertex:
      /* first vertex if indexed, 0 otherwise. More efficient for our hw than
       * the lowering in NIR.
       */
      return nir_bcsel(
         b, nir_i2b(b, load_sysval_root(b, 1, 16, &u->is_indexed_draw)),
         load_sysval(b, 1, 32, AGX_SYSVAL_TABLE_PARAMS, 0), nir_imm_int(b, 0));
   case nir_intrinsic_load_draw_id:
      return load_sysval_root(b, 1, 32, &u->draw_id);
   default:
      return NULL;
   }
}

/* Step 1. Lower NIR sysvals */
struct lower_sysvals_config {
   bool lower_draw_params;
   unsigned texture_descriptor_size;
};

static nir_def *
lod_bias_sampler_index(nir_builder *b, nir_tex_instr *tex)
{
   const int offset_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   if (offset_idx >= 0) {
      nir_def *raw = tex->src[offset_idx].src.ssa;
      nir_scalar scalar = nir_scalar_resolved(raw, 0);
      if (nir_scalar_is_const(scalar)) {
         const uint64_t val = nir_scalar_as_uint(scalar);
         const uint32_t clamped =
            val > (uint64_t)(UINT32_MAX - tex->sampler_index)
               ? UINT32_MAX
               : (uint32_t)val + tex->sampler_index;
         return nir_imm_int(b, clamped);
      }

      nir_def *idx = raw->bit_size > 32
                        ? clamp_index_u32(b, raw, UINT32_MAX)
                        : nir_u2u32(b, raw);
      if (tex->sampler_index)
         idx = nir_uadd_sat(b, idx, nir_imm_int(b, tex->sampler_index));
      return idx;
   }

   const int handle_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (handle_idx >= 0) {
      nir_scalar handle = nir_scalar_chase_movs(
         nir_get_scalar(tex->src[handle_idx].src.ssa, 0));
      if (nir_scalar_is_alu(handle) &&
          nir_scalar_alu_op(handle) == nir_op_u2u64)
         handle = nir_scalar_chase_alu_src(handle, 0);

      nir_intrinsic_instr *load = nir_def_as_intrinsic_or_null(handle.def);
      if (handle.comp == 0 && load &&
          load->intrinsic == nir_intrinsic_load_sampler_handle_agx)
         return load->src[0].ssa;
   }

   return nir_imm_int(b, tex->sampler_index);
}

static bool
lower_lod_bias(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->op != nir_texop_lod_bias)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   struct agx_stage_uniforms *s = NULL;
   nir_def *idx = lod_bias_sampler_index(b, tex);
   nir_def *replacement = load_sysval_indirect_clamped(
      b, 1, 16, stage_table(b), s->lod_bias, idx, PIPE_MAX_SAMPLERS);
   nir_def_replace(&tex->def, replacement);
   return true;
}

static bool
lower_sysvals(nir_builder *b, nir_instr *instr, void *data)
{
   const struct lower_sysvals_config *config = data;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   nir_def *replacement = lower_intrinsic(b, intr, config->lower_draw_params,
                                          config->texture_descriptor_size);
   if (replacement != NULL) {
      nir_def_rewrite_uses(&intr->def, replacement);
      return true;
   }
   return false;
}

/* Step 2: Record system value loads */
static bool
record_loads(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_sysval_agx)
      return false;

   if (intr->def.bit_size < 16 || (intr->def.bit_size % 16) != 0)
      return false;

   unsigned dim = intr->def.num_components;
   unsigned element_size = intr->def.bit_size / 16;
   unsigned length = dim * element_size;

   struct state *state = data;
   const unsigned desc_set = nir_intrinsic_desc_set(intr);
   const size_t table_size = sysval_table_size(desc_set);
   if (!table_size)
      return false;

   const unsigned table_halfs = (unsigned)(table_size / 2);
   const unsigned offset = nir_intrinsic_binding(intr);
   const unsigned start_half = offset / 2;
   if (length == 0 || (offset % 2) != 0 ||
       start_half > table_halfs || length > table_halfs - start_half)
      return false;

   const unsigned align_halfs = MAX2(element_size, 2u);
   const unsigned aligned_start = ROUND_DOWN_TO(start_half, align_halfs);
   const unsigned padded_end = ALIGN_POT(start_half + length, 2u);
   if (padded_end > table_halfs || padded_end - aligned_start > 64)
      return false;

   struct table_state *table = &state->tables[desc_set];

   BITSET_SET_COUNT(table->pushed, start_half, length);
   table->load_span[start_half] =
      MAX2(table->load_span[start_half], (uint8_t)length);

   for (unsigned i = 0; i < length; ++i) {
      table->element_size[start_half + i] =
         MAX2(table->element_size[start_half + i], (uint8_t)element_size);
   }

   util_dynarray_append(&state->loads, intr);
   return false;
}

/* Step 3: Decide where to push the system values */
static struct agx_push_range *
find_push_range_containing(struct agx_compiled_shader *shader, uint8_t table,
                           uint16_t offset, uint16_t load_length_B,
                           unsigned align_halfs)
{
   struct agx_push_range *fallback = NULL;
   const bool naturally_aligned =
      align_halfs > 1 && (offset % (align_halfs * 2u)) == 0;

   const unsigned count =
      MIN2(shader->push_range_count, (unsigned)ARRAY_SIZE(shader->push));
   for (unsigned i = 0; i < count; ++i) {
      struct agx_push_range *range = &shader->push[i];

      if (range->table != table)
         continue;

      /* range->length is 16-bit words, need to convert. offset is bytes. */
      const uint32_t range_end_B =
         (uint32_t)range->offset + (uint32_t)range->length * 2u;

      if (range->offset <= offset &&
          (uint32_t)offset + load_length_B <= range_end_B) {
         const unsigned base = range->uniform + ((offset - range->offset) / 2);
         if (!naturally_aligned || (base & (align_halfs - 1u)) == 0)
            return range;
         if (!fallback)
            fallback = range;
      }
   }

   return fallback;
}

static bool
push_range_append(struct agx_compiled_shader *shader, unsigned uniform,
                  unsigned table, unsigned offset_B, unsigned length)
{
   const size_t table_size = sysval_table_size(table);
   if (shader->push_range_count >= ARRAY_SIZE(shader->push) || !table_size ||
       length == 0 || length > 64 || (offset_B & 1u) ||
       offset_B > table_size || (size_t)length * 2 > table_size - offset_B ||
       uniform > AGX_MAX_PUSH_RANGES ||
       length > AGX_MAX_PUSH_RANGES - uniform)
      return false;

   shader->push[shader->push_range_count++] = (struct agx_push_range){
      .uniform = (uint16_t)uniform,
      .table = (uint8_t)table,
      .offset = (uint16_t)offset_B,
      .length = (uint8_t)length,
   };
   return true;
}

static unsigned
lay_out_table(struct agx_compiled_shader *shader, struct table_state *state,
              unsigned table_index, unsigned uniform, bool dword_ranges)
{
   const size_t table_size = sysval_table_size(table_index);
   if (!table_size)
      return uniform;

   const unsigned table_halfs = (unsigned)(table_size / 2);
   unsigned start, end;
   BITSET_FOREACH_RANGE(start, end, state->pushed, table_halfs) {
      unsigned range_start = start;

      do {
         /* Offsets must be aligned to at least 4 bytes (2 halfs) and to the
          * maximum element size in the range (4 halfs / 8 bytes when 64-bit
          * loads are present) so every naturally-aligned load keeps its
          * natural alignment in the destination uniform file. Account for that
          * alignment before capping the run so neither rounding start down nor
          * dword-padding end up can push length past the 64-half hardware
          * limit.
          */
         uint8_t size = MAX2(1u, state->element_size[range_start]);
         unsigned aligned_start = ROUND_DOWN_TO(range_start, MAX2(size, 2u));
         unsigned max_end = MIN2(end, aligned_start + 64);
         unsigned min_end =
            MIN2(max_end, range_start + MAX2(1u, state->load_span[range_start]));
         unsigned next_start = 0;

         /* Find a range within [range_start, max_end) without splitting an
          * individual recorded load across ranges. If an overlapping load
          * starting inside (range_start, min_end) extends past max_end (or
          * would require alignment widening that shrinks max_end below
          * min_end), record next_start so the next iteration begins there and
          * covers it cleanly.
          */
         unsigned range_end = range_start;
         while (range_end < max_end) {
            const uint8_t cur_size = state->element_size[range_end];
            const uint8_t new_size = MAX2(size, cur_size);
            const unsigned new_aligned_start =
               ROUND_DOWN_TO(range_start, MAX2(new_size, 2u));
            const unsigned new_max_end = MIN2(end, new_aligned_start + 64);
            const unsigned span_end =
               state->load_span[range_end]
                  ? range_end + state->load_span[range_end]
                  : 0;

            if (range_end >= min_end) {
               if (cur_size != size)
                  break;
               if (span_end > new_max_end)
                  break;
            } else if (span_end > new_max_end ||
                       (new_size != size && min_end > new_max_end)) {
               if (!next_start && range_end > range_start)
                  next_start = range_end;
               ++range_end;
               continue;
            }

            if (new_size != size) {
               size = new_size;
               aligned_start = new_aligned_start;
               max_end = new_max_end;
            }
            if (span_end > min_end && span_end <= max_end)
               min_end = span_end;
            ++range_end;
         }

         /* Now make the range with the given size (naturally aligned).
          *
          * G17P/G18G Ioto loaders move uniform dwords, so on those chips a range
          * must also start at an even half and cover an even number of them.
          * The natural alignment of a 16-bit run is one half, which put the
          * run after a three-texture handle range at an odd uniform and had
          * the draw refused ("a pushed uniform range is not dword aligned").
          * Align the destination to a dword and pad the length to one; the
          * extra half is a harmless copy of the neighbouring table byte pair.
          */
         const unsigned align =
            dword_ranges ? MAX2((unsigned)size, 2u) : (unsigned)size;
         if (uniform > AGX_MAX_PUSH_RANGES ||
             align - 1u > AGX_MAX_PUSH_RANGES - uniform)
            return uniform;
         const unsigned aligned_uniform = ALIGN_POT(uniform, align);

         /* Every table is a packed struct of a dword-aligned size, so padding
          * the pushed run to a dword never reads past the uploaded table. */
         unsigned pushed_end = range_end;
         if (dword_ranges) {
            pushed_end = ALIGN_POT(range_end, 2);
            assert(pushed_end <= table_halfs);
         }

         const unsigned length = pushed_end - aligned_start;
         assert(length > 0 && length <= 64);

         if (aligned_uniform > AGX_MAX_PUSH_RANGES ||
             length > AGX_MAX_PUSH_RANGES - aligned_uniform)
            return uniform;

         if (!push_range_append(shader, aligned_uniform, table_index,
                                aligned_start * 2 /* bytes, not elements */,
                                length))
            return uniform;

         uniform = aligned_uniform + length;
         range_start = next_start ? next_start : range_end;
      } while (range_start < end);
   }

   return uniform;
}

static unsigned
lay_out_uniforms(struct agx_compiled_shader *shader, struct state *state,
                 bool dword_ranges)
{
   unsigned uniform = state->uniform_base;

   if (state->stage == MESA_SHADER_VERTEX ||
       state->stage == MESA_SHADER_TESS_EVAL) {
      unsigned count =
         MIN2(DIV_ROUND_UP(BITSET_LAST_BIT(shader->attrib_components_read), 4),
              AGX_MAX_ATTRIBS);

      struct agx_draw_uniforms *u = NULL;

      if (count) {
         for (unsigned off = 0; off < 4 * count; off += 64) {
            push_range_append(
               shader, state->uniform_base + AGX_ABI_VUNI_VBO_BASE(0) + off,
               AGX_SYSVAL_TABLE_ROOT, (unsigned)((uintptr_t)&u->attrib_base + off * 2),
               MIN2(64u, 4 * count - off));
         }

         push_range_append(
            shader, state->uniform_base + AGX_ABI_VUNI_VBO_CLAMP(count, 0),
            AGX_SYSVAL_TABLE_ROOT, (unsigned)(uintptr_t)&u->attrib_clamp,
            2 * count);
      }

      push_range_append(
         shader, state->uniform_base + AGX_ABI_VUNI_FIRST_VERTEX(count),
         AGX_SYSVAL_TABLE_PARAMS, 0, 4);

      bool sw = state->hw_stage == MESA_SHADER_COMPUTE;
      if (sw) {
         push_range_append(
            shader, state->uniform_base + AGX_ABI_VUNI_VERTEX_PARAMS(count),
            AGX_SYSVAL_TABLE_ROOT, (unsigned)(uintptr_t)&u->vertex_params, 4);
      }

      uniform = state->uniform_base + AGX_ABI_VUNI_COUNT_GL(count, sw);
   } else if (state->stage == MESA_SHADER_FRAGMENT) {
      struct agx_draw_uniforms *u = NULL;
      struct agx_stage_uniforms *s = NULL;
      push_range_append(shader, AGX_ABI_FUNI_EMRT_HEAP, AGX_SYSVAL_TABLE_FS,
                        (unsigned)(uintptr_t)&s->texture_base, 4);

      push_range_append(shader, AGX_ABI_FUNI_BLEND_R, AGX_SYSVAL_TABLE_ROOT,
                        (unsigned)(uintptr_t)&u->blend_constant, 8);

      push_range_append(
         shader, AGX_ABI_FUNI_ROOT, AGX_SYSVAL_TABLE_ROOT,
         (unsigned)(uintptr_t)&u->tables[AGX_SYSVAL_TABLE_ROOT], 4);

      uniform = AGX_ABI_FUNI_COUNT;
   }

   /* Lay out each system value table. We do this backwards to ensure the first
    * uniform goes to the bindless texture base.
    */
   for (int t = AGX_NUM_SYSVAL_TABLES - 1; t >= 0; --t)
      uniform = lay_out_table(shader, &state->tables[t], t, uniform,
                              dword_ranges);

   /* Step 4: Fill in the loads */
   util_dynarray_foreach(&state->loads, nir_intrinsic_instr *, intr_) {
      nir_intrinsic_instr *intr = *intr_;
      uint8_t table = nir_intrinsic_desc_set(intr);
      uint16_t offset = nir_intrinsic_binding(intr);
      uint16_t load_length_B =
         (uint16_t)(intr->def.num_components * (intr->def.bit_size / 8));
      bool bindless_image = nir_intrinsic_flags(intr);

      struct agx_push_range *range = find_push_range_containing(
         shader, table, offset, load_length_B, MAX2(1u, intr->def.bit_size / 16u));
      if (!range)
         continue;
      unsigned base = range->uniform + ((offset - range->offset) / 2);

      nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));

      if (bindless_image) {
         nir_instr *next = nir_instr_next(&intr->instr);
         if (next && next->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *nintr = nir_instr_as_intrinsic(next);
            if (nintr->intrinsic == nir_intrinsic_bindless_image_agx)
               nir_intrinsic_set_desc_set(nintr, base);
         }
      } else {
         nir_def *repl = nir_load_preamble(&b, intr->def.num_components,
                                           intr->def.bit_size, .base = base);
         nir_def_replace(&intr->def, repl);
      }
   }

   return uniform;
}

bool
agx_nir_lower_sysvals(nir_shader *shader, mesa_shader_stage desc_stage,
                      bool lower_draw_params,
                      unsigned texture_descriptor_size)
{
   if (!shader || (unsigned)desc_stage > MESA_SHADER_COMPUTE)
      return false;

   if (texture_descriptor_size != AGX_GALLIUM_DESCRIPTOR_AGX2_SIZE &&
       texture_descriptor_size != AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE)
      return false;

   /* override stage for the duration on the pass. XXX: should refactor, but
    * it's annoying!
    */
   mesa_shader_stage phys_stage = shader->info.stage;
   shader->info.stage = desc_stage;

   struct lower_sysvals_config config = {
      .lower_draw_params = lower_draw_params,
      .texture_descriptor_size = texture_descriptor_size,
   };

   /* Lower nir_texop_lod_bias before lowering intrinsics so sampler handles
    * originating from nir_intrinsic_load_sampler_handle_agx are still visible.
    */
   bool progress = nir_shader_tex_pass(shader, lower_lod_bias,
                                       nir_metadata_control_flow, NULL);
   progress |= nir_shader_instructions_pass(
      shader, lower_sysvals, nir_metadata_control_flow, &config);

   shader->info.stage = phys_stage;
   return progress;
}

bool
agx_nir_layout_uniforms(nir_shader *shader,
                        struct agx_compiled_shader *compiled,
                        unsigned *push_size, unsigned uniform_base,
                        bool dword_ranges)
{
   if (!shader || !compiled ||
       compiled->push_range_count > ARRAY_SIZE(compiled->push) ||
       ranges_overlap(push_size, sizeof(*push_size), compiled,
                      sizeof(*compiled)))
      return false;

   if (compiled->stage != MESA_SHADER_FRAGMENT) {
      if (uniform_base > AGX_MAX_PUSH_RANGES)
         return false;

      if (compiled->stage == MESA_SHADER_VERTEX ||
          compiled->stage == MESA_SHADER_TESS_EVAL) {
         const unsigned count = MIN2(
            DIV_ROUND_UP(BITSET_LAST_BIT(compiled->attrib_components_read), 4),
            AGX_MAX_ATTRIBS);
         const bool sw = shader->info.stage == MESA_SHADER_COMPUTE;
         const unsigned abi_count = AGX_ABI_VUNI_COUNT_GL(count, sw);
         if (abi_count > AGX_MAX_PUSH_RANGES - uniform_base)
            return false;
      }
   }

   struct state state = {
      .stage = compiled->stage,
      .hw_stage = shader->info.stage,
      .uniform_base = uniform_base,
   };

   nir_shader_intrinsics_pass(shader, record_loads, nir_metadata_control_flow,
                              &state);

   unsigned total = lay_out_uniforms(compiled, &state, dword_ranges);
   if (push_size)
      *push_size = total;

   util_dynarray_fini(&state.loads);

   /* Make sure texture handles have constants associated */
   nir_opt_constant_folding(shader);

   return true;
}
