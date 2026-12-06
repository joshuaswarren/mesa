/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_nir_forward_image_stores.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_format_convert.h"
#include "util/format/u_format.h"

/*
 * G17P image reads do not observe writes issued earlier in the same shader
 * invocation, whereas Vulkan requires intra-invocation read-after-write
 * visibility. Forward each image's latest store to subsequent loads of the same
 * coordinate and sample via function-local variables (converted through the
 * image format) while leaving the store itself intact.
 */

#define MAX_TRACKED_IMAGES 8

struct tracked_image {
   nir_variable *image;
   enum pipe_format format;
   enum glsl_sampler_dim dim;
   bool array;
   nir_alu_type type;
   bool indexed;
   bool has_lod;
   bool loaded, stored, unsupported;

   nir_variable *valid, *coord, *index, *sample, *lod, *value;
};

struct forward_state {
   struct tracked_image images[MAX_TRACKED_IMAGES];
   unsigned count;
   bool overflow;
};

static bool
dim_supported(enum glsl_sampler_dim dim, bool array)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_CUBE:
   case GLSL_SAMPLER_DIM_MS:
      return true;
   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_BUF:
      return !array;
   default:
      return false;
   }
}

static unsigned
dim_coordinate_count(enum glsl_sampler_dim dim, bool array)
{
   const unsigned coords = glsl_get_sampler_dim_coordinate_components(dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      return coords;

   return coords + (array ? 1 : 0);
}

static bool
format_round_trips(enum pipe_format format)
{
   if (format == PIPE_FORMAT_NONE || (unsigned)format >= PIPE_FORMAT_COUNT)
      return false;

   if (format == PIPE_FORMAT_R11G11B10_FLOAT ||
       format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return true;

   const struct util_format_description *desc =
      util_format_description(format);
   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       desc->block.width != 1 || desc->block.height != 1 ||
       desc->block.depth != 1 || desc->nr_channels == 0 ||
       desc->nr_channels > 4)
      return false;

   for (unsigned c = 0; c < desc->nr_channels; ++c) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->size == 0 || ch->size > 32)
         return false;

      switch (ch->type) {
      case UTIL_FORMAT_TYPE_VOID:
      case UTIL_FORMAT_TYPE_UNSIGNED:
      case UTIL_FORMAT_TYPE_SIGNED:
         break;
      case UTIL_FORMAT_TYPE_FLOAT:
         if (ch->size != 16 && ch->size != 32)
            return false;
         break;
      default:
         return false;
      }

      if (c == 0) {
         if (ch->shift != 0)
            return false;
      } else if (ch->shift != desc->channel[c - 1].shift +
                                 desc->channel[c - 1].size) {
         return false;
      }
   }

   if (desc->block.bits > 32) {
      const unsigned bits = desc->channel[0].size;
      if (bits != 8 && bits != 16 && bits != 32)
         return false;
      for (unsigned c = 1; c < desc->nr_channels; ++c) {
         if (desc->channel[c].size != bits)
            return false;
      }
   }

   return true;
}

static bool
format_matches_type(enum pipe_format format, nir_alu_type type)
{
   const nir_alu_type base = nir_alu_type_get_base_type(type);
   if (format == PIPE_FORMAT_R11G11B10_FLOAT ||
       format == PIPE_FORMAT_R9G9B9E5_FLOAT)
      return base == nir_type_float;

   const struct util_format_description *desc =
      util_format_description(format);
   bool has_int = false, has_uint = false, has_float = false;
   for (unsigned c = 0; c < desc->nr_channels; ++c) {
      const struct util_format_channel_description *ch = &desc->channel[c];
      if (ch->type == UTIL_FORMAT_TYPE_VOID)
         continue;
      if (ch->pure_integer) {
         if (ch->type == UTIL_FORMAT_TYPE_SIGNED)
            has_int = true;
         else if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
            has_uint = true;
         else
            return false;
      } else {
         has_float = true;
      }
   }

   if (has_int + has_uint + has_float != 1)
      return false;
   if (has_int)
      return base == nir_type_int;
   if (has_uint)
      return base == nir_type_uint;
   return base == nir_type_float;
}

/* The image variable and, for an array of images, the index into it. Deeper
 * chains are left alone. */
static nir_variable *
image_access_variable(nir_intrinsic_instr *intr, nir_def **index)
{
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   *index = NULL;
   if (!deref)
      return NULL;

   if (deref->deref_type == nir_deref_type_var)
      return deref->var;

   if (deref->deref_type != nir_deref_type_array)
      return NULL;

   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   if (!parent || parent->deref_type != nir_deref_type_var)
      return NULL;

   *index = deref->arr.index.ssa;
   return parent->var;
}

static struct tracked_image *
track_image(struct forward_state *state, nir_variable *image)
{
   for (unsigned i = 0; i < state->count; ++i) {
      if (state->images[i].image == image)
         return &state->images[i];
   }

   if (state->count == MAX_TRACKED_IMAGES) {
      state->overflow = true;
      return NULL;
   }

   state->images[state->count] = (struct tracked_image){.image = image};
   return &state->images[state->count++];
}

static void
gather_access(struct forward_state *state, nir_intrinsic_instr *intr)
{
   nir_def *index;
   nir_variable *image = image_access_variable(intr, &index);
   if (!image) {
      /* An access this pass cannot name may alias a tracked image. */
      state->overflow = true;
      return;
   }

   struct tracked_image *t = track_image(state, image);
   if (!t)
      return;

   const bool load = intr->intrinsic == nir_intrinsic_image_deref_load;
   const bool store = intr->intrinsic == nir_intrinsic_image_deref_store;
   if (!load && !store) {
      /* Atomics read and write the image memory directly. */
      t->unsupported = true;
      return;
   }

   /* Volatile image reads must reach memory, not a remembered store. */
   if (load && (nir_intrinsic_access(intr) & ACCESS_VOLATILE))
      t->unsupported = true;

   const enum pipe_format format = nir_intrinsic_format(intr);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool array = nir_intrinsic_image_array(intr);
   const nir_alu_type type = load ? nir_intrinsic_dest_type(intr)
                                  : nir_intrinsic_src_type(intr);
   const nir_def *coord = intr->src[1].ssa;
   const nir_def *sample = intr->src[2].ssa;
   const unsigned lod_src = load ? 3 : 4;
   const nir_def *lod = intr->src[lod_src].ssa;
   const nir_def *value = load ? &intr->def : intr->src[3].ssa;

   if (!dim_supported(dim, array) || value->num_components != 4 ||
       value->bit_size != 32 || nir_alu_type_get_type_size(type) != 32 ||
       (index && (index->num_components != 1 || index->bit_size != 32)) ||
       coord->bit_size != 32 ||
       coord->num_components < dim_coordinate_count(dim, array) ||
       (dim == GLSL_SAMPLER_DIM_MS &&
        (sample->num_components != 1 || sample->bit_size != 32)) ||
       lod->num_components != 1 || lod->bit_size != 32)
      t->unsupported = true;

   if (!t->loaded && !t->stored) {
      t->format = format;
      t->dim = dim;
      t->array = array;
      t->type = type;
      t->indexed = index != NULL;
   } else if (t->format != format || t->dim != dim || t->array != array ||
              t->type != type || t->indexed != (index != NULL)) {
      t->unsupported = true;
   }

   if (!format_round_trips(format) || !format_matches_type(format, type))
      t->unsupported = true;

   if (!t->unsupported && (!nir_src_is_const(intr->src[lod_src]) ||
                           nir_src_as_uint(intr->src[lod_src]) != 0))
      t->has_lod = true;

   t->loaded |= load;
   t->stored |= store;
}

static unsigned
coordinate_count(const struct tracked_image *t)
{
   return dim_coordinate_count(t->dim, t->array);
}

static const struct glsl_type *
value_type(const struct tracked_image *t)
{
   switch (nir_alu_type_get_base_type(t->type)) {
   case nir_type_int:
      return glsl_ivec4_type();
   case nir_type_uint:
      return glsl_uvec4_type();
   default:
      return glsl_vec4_type();
   }
}

static nir_def *
in_bounds(nir_builder *b, const struct tracked_image *t,
          nir_intrinsic_instr *intr, nir_def *coord)
{
   const unsigned n = coordinate_count(t);
   unsigned size_components = n;
   if (t->dim == GLSL_SAMPLER_DIM_CUBE && !t->array)
      size_components -= 1;

   nir_def *deref = intr->src[0].ssa;
   const unsigned lod_src =
      intr->intrinsic == nir_intrinsic_image_deref_load ? 3 : 4;
   nir_def *size = nir_image_deref_size(b, size_components, 32, deref,
                                        intr->src[lod_src].ssa,
                                        .image_dim = t->dim,
                                        .image_array = t->array);

   if (t->dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *z = t->array ? nir_imul_imm(b, nir_channel(b, size, 2), 6)
                            : nir_imm_int(b, 6);
      size = nir_vec3(b, nir_channel(b, size, 0), nir_channel(b, size, 1), z);
   }

   nir_def *result = nir_ball(b, nir_ult(b, coord, size));
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b, 32, deref,
                                                 .image_dim = t->dim,
                                                 .image_array = t->array);
      result = nir_iand(b, result, nir_ult(b, intr->src[2].ssa, samples));
   }

   return result;
}

static void
record_store(nir_builder *b, const struct tracked_image *t,
             nir_intrinsic_instr *intr, nir_def *index, bool robust_images)
{
   b->cursor = nir_after_instr(&intr->instr);

   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coordinate_count(t));
   nir_def *value = nir_format_unpack_rgba(
      b, nir_format_pack_rgba(b, t->format, intr->src[3].ssa), t->format);

   /* A robust store outside the view writes nothing, so it leaves the
    * previous record in place. */
   nir_def *write = robust_images ? in_bounds(b, t, intr, coord)
                                  : nir_imm_true(b);

   nir_store_var(b, t->valid, nir_ior(b, write, nir_load_var(b, t->valid)),
                 0x1);
   nir_store_var(b, t->coord,
                 nir_bcsel(b, write, coord, nir_load_var(b, t->coord)),
                 BITFIELD_MASK(coordinate_count(t)));
   nir_store_var(b, t->value,
                 nir_bcsel(b, write, value, nir_load_var(b, t->value)), 0xf);
   if (t->indexed) {
      nir_store_var(b, t->index,
                    nir_bcsel(b, write, index, nir_load_var(b, t->index)),
                    0x1);
   }
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      nir_store_var(b, t->sample,
                    nir_bcsel(b, write, intr->src[2].ssa,
                              nir_load_var(b, t->sample)),
                    0x1);
   }
   if (t->has_lod) {
      nir_store_var(b, t->lod,
                    nir_bcsel(b, write, intr->src[4].ssa,
                              nir_load_var(b, t->lod)),
                    0x1);
   }
}

static void
forward_load(nir_builder *b, const struct tracked_image *t,
             nir_intrinsic_instr *intr, nir_def *index)
{
   b->cursor = nir_after_instr(&intr->instr);

   nir_def *coord = nir_trim_vector(b, intr->src[1].ssa, coordinate_count(t));
   nir_def *match = nir_iand(
      b, nir_load_var(b, t->valid),
      nir_ball(b, nir_ieq(b, coord, nir_load_var(b, t->coord))));
   if (t->indexed)
      match = nir_iand(b, match, nir_ieq(b, index, nir_load_var(b, t->index)));
   if (t->dim == GLSL_SAMPLER_DIM_MS) {
      match = nir_iand(b, match,
                       nir_ieq(b, intr->src[2].ssa,
                               nir_load_var(b, t->sample)));
   }
   if (t->has_lod) {
      match = nir_iand(b, match,
                       nir_ieq(b, intr->src[3].ssa, nir_load_var(b, t->lod)));
   }

   nir_def *result = nir_bcsel(b, match, nir_load_var(b, t->value),
                               &intr->def);
   nir_def_rewrite_uses_after(&intr->def, result);
}

static bool
forward_impl(nir_function_impl *impl, bool robust_images)
{
   struct forward_state state = {0};

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_call)
            return false;
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_image_deref_load:
         case nir_intrinsic_image_deref_store:
         case nir_intrinsic_image_deref_atomic:
         case nir_intrinsic_image_deref_atomic_swap:
         case nir_intrinsic_image_deref_store_block_agx:
         case nir_intrinsic_image_deref_texel_address:
            gather_access(&state, intr);
            break;
         case nir_intrinsic_image_store:
         case nir_intrinsic_image_atomic:
         case nir_intrinsic_image_atomic_swap:
         case nir_intrinsic_image_store_block_agx:
         case nir_intrinsic_image_texel_address:
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_bindless_image_atomic:
         case nir_intrinsic_bindless_image_atomic_swap:
         case nir_intrinsic_bindless_image_store_block_agx:
         case nir_intrinsic_bindless_image_texel_address:
         case nir_intrinsic_image_heap_store:
         case nir_intrinsic_image_heap_atomic:
         case nir_intrinsic_image_heap_atomic_swap:
         case nir_intrinsic_image_heap_store_block_agx:
         case nir_intrinsic_image_heap_texel_address:
            /* Non-deref image writes or address-taking ops may alias any
             * tracked image variable. */
            return false;
         default:
            break;
         }
      }
   }

   if (state.overflow)
      return false;

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   bool any = false;
   for (unsigned i = 0; i < state.count; ++i) {
      struct tracked_image *t = &state.images[i];
      if (t->unsupported || !t->loaded || !t->stored)
         continue;

      t->valid = nir_local_variable_create(impl, glsl_bool_type(),
                                           "image_store_valid");
      t->coord = nir_local_variable_create(
         impl, glsl_vector_type(GLSL_TYPE_INT, coordinate_count(t)),
         "image_store_coord");
      t->value = nir_local_variable_create(impl, value_type(t),
                                           "image_store_value");
      if (t->indexed) {
         t->index = nir_local_variable_create(impl, glsl_uint_type(),
                                              "image_store_index");
      }
      if (t->dim == GLSL_SAMPLER_DIM_MS) {
         t->sample = nir_local_variable_create(impl, glsl_uint_type(),
                                               "image_store_sample");
      }
      if (t->has_lod) {
         t->lod = nir_local_variable_create(impl, glsl_uint_type(),
                                            "image_store_lod");
      }
      nir_store_var(&b, t->valid, nir_imm_false(&b), 0x1);
      any = true;
   }

   if (!any)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         /* An image barrier can publish another invocation's writes, or
          * a write through an aliased descriptor. The remembered value is
          * no longer authoritative. Shared-only barriers leave it intact.
          * Do not invalidate at unrelated image writes: forwarding is a
          * correctness workaround for G17P, not just an optimization. */
         if (intr->intrinsic == nir_intrinsic_barrier &&
             (nir_intrinsic_memory_modes(intr) & nir_var_image)) {
            b.cursor = nir_before_instr(instr);
            for (unsigned i = 0; i < state.count; ++i) {
               if (state.images[i].valid)
                  nir_store_var(&b, state.images[i].valid,
                                nir_imm_false(&b), 0x1);
            }
            continue;
         }

         if (intr->intrinsic != nir_intrinsic_image_deref_load &&
             intr->intrinsic != nir_intrinsic_image_deref_store)
            continue;

         nir_def *index;
         nir_variable *image = image_access_variable(intr, &index);
         struct tracked_image *t = NULL;
         for (unsigned i = 0; i < state.count; ++i) {
            if (state.images[i].image == image && state.images[i].valid)
               t = &state.images[i];
         }
         if (!t)
            continue;

         if (intr->intrinsic == nir_intrinsic_image_deref_store)
            record_store(&b, t, intr, index, robust_images);
         else
            forward_load(&b, t, intr, index);
      }
   }

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

bool
hk_nir_forward_image_stores(nir_shader *nir, bool robust_images)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir)
      progress |= forward_impl(impl, robust_images);

   if (progress)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   return progress;
}
