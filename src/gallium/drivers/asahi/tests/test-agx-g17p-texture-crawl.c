/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir.h"
#include "agx_state.h"
#include "nir_builder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Two predicates have to agree about which texel fetches need a descriptor.
 *
 * agx_nir_lower_texture() predicates a G17P integer fetch explicitly: it reads
 * the texture's size, and its level count when the level is not zero, so it can
 * select the robustness zero after the fetch. Both of those are texture crawls,
 * and a crawl is lowered through the texture's descriptor -- which only exists
 * when the fetch was made bindless first.
 *
 * Making it bindless is agx_nir_lower_bindings()' job, and it decides from its
 * own copy of the same condition. The two drifted: the fetch lowering takes a
 * two- or three-dimensional fetch, the binding lowering only a two-dimensional
 * one. A texelFetch from a sampler3D therefore reached the crawl with no
 * descriptor to crawl, and the compiler asserted "must be bindless".
 *
 * KHR-GL33.texture_size_promotion.functional is the conformance case: it
 * fetches from every sampler type in turn, sampler3D among them. The assert
 * aborts the process, so it takes the whole conformance session with it.
 *
 * Run the driver's own sequence over a fetch of each shape and check that
 * every fetch the lowering will crawl carries a handle by the time it gets
 * there.
 */

struct shape {
   const char *name;
   enum glsl_sampler_dim dim;
   bool array;
   unsigned coord_components;
};

static const struct shape shapes[] = {
   {"sampler1D", GLSL_SAMPLER_DIM_1D, false, 1},
   {"sampler2D", GLSL_SAMPLER_DIM_2D, false, 2},
   {"sampler3D", GLSL_SAMPLER_DIM_3D, false, 3},
   {"sampler2DRect", GLSL_SAMPLER_DIM_RECT, false, 2},
   {"sampler1DArray", GLSL_SAMPLER_DIM_1D, true, 2},
   {"sampler2DArray", GLSL_SAMPLER_DIM_2D, true, 3},
};

/* texelFetch(sampler, coord, 0) -- the shape the conformance case compiles. */
static nir_shader *
build(const struct shape *shape)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "texel fetch");

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = shape->dim;
   tex->is_array = shape->array;
   tex->coord_components = shape->coord_components;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;

   tex->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_coord,
      nir_imm_zero(&b, shape->coord_components, 32));
   tex->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));

   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .write_mask = 0xf, .src_type = nir_type_float32);

   nir_shader *shader = b.shader;
   shader->info.num_textures = 1;
   BITSET_SET(shader->info.textures_used, 0);
   BITSET_SET(shader->info.samplers_used, 0);
   nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));
   return shader;
}

/* The fetch lowering's own condition, kept here so the test states what it is
 * checking rather than restating a number. */
static bool
lowering_will_crawl(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_txf &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_3D) &&
          nir_tex_instr_src_index((nir_tex_instr *)tex,
                                  nir_tex_src_min_lod) < 0 &&
          !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP);
}

static bool
check(const struct shape *shape)
{
   nir_shader *shader = build(shape);

   bool uses_bindless_samplers = false;
   struct agx_lower_bindings_options options = {
      .uses_bindless_samplers = &uses_bindless_samplers,
      .g17p_plain_txf_crawl = true,
      .g17p_native_sampler_handles = true,
      .bindful_sampler_count = 0,
   };
   NIR_PASS(_, shader, agx_nir_lower_bindings, &options);

   bool crawled = false, bindless = true;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (!lowering_will_crawl(tex))
               continue;

            crawled = true;
            bindless &= nir_tex_instr_src_index(
                           tex, nir_tex_src_texture_handle) >= 0;
         }
      }
   }

   /* Say what happened before going any further: the crawl lowering below
    * asserts rather than returns on a fetch with no descriptor, so running it
    * first would take the report down with it. */
   const bool ok = !crawled || bindless;
   printf("%-16s %-9s %s\n", shape->name, crawled ? "crawled" : "plain",
          ok ? "ok" : "NO DESCRIPTOR");

   /* And the sequence itself must survive. */
   if (ok) {
      NIR_PASS(_, shader, agx_nir_lower_texture_for_generation,
               AGX_DESCRIPTOR_GENERATION_9);
      NIR_PASS(_, shader, agx_nir_rebind_g17p_texture_crawls);
      nir_validate_shader(shader, "after the G17P texture sequence");
   }

   ralloc_free(shader);
   return ok;
}

/* Custom border lowering runs on the preprocessed shader variant. It invokes
 * binding lowering again, which must not leave an AGX2 descriptor address on
 * either sample used to interpolate the custom border.
 */
static bool
check_custom_border(void)
{
   const struct shape shape = {
      "custom border array", GLSL_SAMPLER_DIM_2D, true, 3,
   };
   nir_shader *shader = build(&shape);
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            tex->op = nir_texop_tex;
            nir_steal_tex_src(tex, nir_tex_src_lod);
         }
      }
   }

   bool uses_bindless_samplers = false;
   struct agx_lower_bindings_options options = {
      .uses_bindless_samplers = &uses_bindless_samplers,
      .g17p_plain_txf_crawl = true,
      .g17p_native_sampler_handles = true,
      .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
   };
   NIR_PASS(_, shader, agx_nir_lower_bindings, &options);
   NIR_PASS(_, shader, agx_nir_lower_texture_for_generation,
            AGX_DESCRIPTOR_GENERATION_9);
   NIR_PASS(_, shader, agx_nir_rebind_g17p_texture_crawls);
   agx_preprocess_nir(shader);
   NIR_PASS(_, shader, agx_nir_lower_custom_border_g17p, true);
   nir_validate_shader(shader, "after custom border variant lowering");

   unsigned samples = 0;
   bool ok = true;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            samples++;
            ok &= nir_tex_instr_src_index(tex, nir_tex_src_texture_handle) < 0;
         }
      }
   }
   ok &= samples == 2;
   printf("custom border array %s (%u samples)\n",
          ok ? "native table" : "BAD HANDLE", samples);
   ralloc_free(shader);
   return ok;
}

static void
fold_all(nir_shader *shader)
{
   bool progress;
   do {
      progress = nir_opt_constant_folding(shader);
      progress |= nir_opt_copy_prop(shader);
      progress |= nir_opt_algebraic(shader);
      progress |= nir_opt_dce(shader);
   } while (progress);
}

static bool
check_bindings_null_guards(void)
{
   bool uses_bindless = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &uses_bindless,
      .image_records = 2,
   };
   bool ok = true;
   ok &= !agx_nir_lower_bindings(NULL, &opts);

   const struct shape s = {"null-opts", GLSL_SAMPLER_DIM_2D, false, 2};
   nir_shader *shader = build(&s);
   ok &= !agx_nir_lower_bindings(shader, NULL);
   ralloc_free(shader);

   bool supported = true;
   ok &= !agx_nir_lower_custom_border_native(NULL, true, false, &supported);
   ok &= !supported;
   ok &= !agx_nir_lower_custom_border_g17g(NULL);
   ok &= !agx_nir_lower_custom_border_g17p(NULL, true);
   ok &= !agx_nir_rebind_g17g_image_loads(NULL);
   ok &= !agx_nir_rebind_g17p_texture_crawls(NULL);
   ok &= !agx_nir_lower_g17p_storage_records(NULL, 32);

   if (!ok)
      fprintf(stderr, "null guards failed\n");
   return ok;
}

static bool
check_storage_records_bad_size(void)
{
   const struct shape s = {"bad-record-size", GLSL_SAMPLER_DIM_2D, false, 2};
   nir_shader *shader = build(&s);
   bool ok = true;
   ok &= !agx_nir_lower_g17p_storage_records(shader, 0);
   ok &= !agx_nir_lower_g17p_storage_records(shader, 24);
   ralloc_free(shader);
   if (!ok)
      fprintf(stderr, "bad record_size_B accepted\n");
   return ok;
}

static bool
check_bindings_invalid_stage(void)
{
   bool ok = true;
   const mesa_shader_stage bad_stages[] = {MESA_SHADER_NONE, MESA_SHADER_STAGES};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_stages); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bad stage");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 0);
      tex->op = nir_texop_has_custom_border_color_agx;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_bool1;
      tex->sampler_index = 0;
      nir_def_init(&tex->instr, &tex->def, 1, 1);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, nir_b2i32(&b, &tex->def), nir_imm_int64(&b, 0x10000),
                       .align_mul = 4);
      b.shader->info.stage = bad_stages[i];

      bool uses_bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless,
         .image_records = 2,
      };
      ok &= !agx_nir_lower_bindings(b.shader, &opts);
      ok &= !agx_nir_rebind_g17p_texture_crawls(b.shader);

      bool supported = true;
      ok &= !agx_nir_lower_custom_border_native(b.shader, true, false, &supported);
      ok &= !supported;
      ok &= !agx_nir_lower_custom_border_g17g(b.shader);
      ralloc_free(b.shader);
   }
   if (!ok)
      fprintf(stderr, "invalid shader stage accepted\n");
   return ok;
}

static bool
check_sampler_handle_duplicate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "dup sampler handle");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   /* Already carries a sampler handle while sampler_index >= bindful_sampler_count. */
   tex->sampler_index = AGX_GALLIUM_G17P_API_SAMPLERS;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_sampler_handle,
      nir_u2u64(&b, nir_load_sampler_handle_agx(&b, nir_imm_int(&b, 5))));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .write_mask = 0xf, .src_type = nir_type_float32);
   b.shader->info.num_textures = 1;
   BITSET_SET(b.shader->info.textures_used, 0);

   bool uses_bindless = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &uses_bindless,
      .g17p_native_sampler_handles = true,
      .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
      .image_records = 3,
   };
   agx_nir_lower_bindings(b.shader, &opts);
   nir_validate_shader(b.shader, "after lowering existing sampler handle");

   unsigned handle_srcs = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; ++i) {
               if (t->src[i].src_type == nir_tex_src_sampler_handle)
                  handle_srcs++;
            }
         }
      }
   }
   ralloc_free(b.shader);
   if (handle_srcs != 1) {
      fprintf(stderr, "expected 1 sampler_handle src, got %u\n", handle_srcs);
      return false;
   }
   return true;
}

static bool
check_buffer_metadata_duplicate(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dup buffer metadata");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->coord_components = 1;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->backend_flags = AGX_TEXTURE_FLAG_NO_CLAMP;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(&b, 0));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x20000), .align_mul = 16);
   b.shader->info.num_textures = 1;
   BITSET_SET(b.shader->info.textures_used, 0);

   bool uses_bindless = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &uses_bindless,
      .native_buffer_metadata = true,
      .image_records = 3,
   };
   /* Run binding lowering, strip texture_handle via rebind (the real AGX3
    * sequence), then run binding lowering again: the second pass must not
    * assert or duplicate backend2. */
   agx_nir_lower_bindings(b.shader, &opts);
   agx_nir_rebind_g17p_texture_crawls(b.shader);
   agx_nir_lower_bindings(b.shader, &opts);
   nir_validate_shader(b.shader, "after repeated native_buffer_metadata pass");

   unsigned backend2_srcs = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < t->num_srcs; ++i) {
               if (t->src[i].src_type == nir_tex_src_backend2)
                  backend2_srcs++;
            }
         }
      }
   }
   ralloc_free(b.shader);
   if (backend2_srcs != 1) {
      fprintf(stderr, "expected 1 backend2 src, got %u\n", backend2_srcs);
      return false;
   }
   return true;
}

static bool
check_narrow_index_and_offset_wrap(void)
{
   bool ok = true;

   /* (a) 8-bit dynamic image index in image_texel_address must widen to 32-bit
    * before adding offsetof(struct agx_stage_uniforms, image_address_metadata). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "narrow image index");
      nir_def *idx8 = nir_u2u8(&b, nir_load_local_invocation_index(&b));
      nir_def *addr = nir_image_texel_address(
         &b, 64, idx8, nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32_UINT);
      nir_store_global(&b, addr, nir_imm_int64(&b, 0x30000), .align_mul = 8);
      b.shader->info.num_images = 2;
      BITSET_SET(b.shader->info.images_used, 0);
      BITSET_SET(b.shader->info.images_used, 1);

      uint64_t image_addr_mask = 0;
      bool uses_bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless,
         .image_address_mask = &image_addr_mask,
         .image_records = 3,
      };
      agx_nir_lower_bindings(b.shader, &opts);
      nir_validate_shader(b.shader, "after 8-bit image_texel_address lowering");

      /* Substitute invocation index = 0 and table_base = 0x100000, then fold. */
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               nir_builder ib = nir_builder_at(nir_before_instr(instr));
               if (intr->intrinsic == nir_intrinsic_load_local_invocation_index)
                  nir_def_replace(&intr->def, nir_imm_int(&ib, 0));
               else if (intr->intrinsic == nir_intrinsic_load_sysval_agx)
                  nir_def_replace(&intr->def, nir_imm_int64(&ib, 0x100000));
            }
         }
      }
      fold_all(b.shader);

      const uint64_t want_addr =
         UINT64_C(0x100000) +
         offsetof(struct agx_stage_uniforms, image_address_metadata);
      bool found_exact = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                   intr->def.num_components == 4 &&
                   nir_src_is_const(intr->src[0]) &&
                   nir_src_as_uint(intr->src[0]) == want_addr) {
                  found_exact = true;
               }
            }
         }
      }
      if (!found_exact) {
         fprintf(stderr, "8-bit image index truncated metadata offset (want 0x%llx)\n",
                 (unsigned long long)want_addr);
         ok = false;
      }
      ralloc_free(b.shader);
   }

   /* (b) Dynamic texture_offset = 0xFFFFFFFF + static texture_index = 2 must
    * saturate and clamp to max_tex_slot (3), not wrap around to slot 1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "tex offset wrap");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->texture_index = 2;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(
         nir_tex_src_texture_offset, nir_load_local_invocation_index(&b));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x40000), .align_mul = 16);
      b.shader->info.num_textures = 4;
      BITSET_SET(b.shader->info.textures_used, 0);
      BITSET_SET(b.shader->info.textures_used, 3);

      bool uses_bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless,
         .image_records = 2,
      };
      agx_nir_lower_bindings(b.shader, &opts);
      nir_validate_shader(b.shader, "after dynamic texture_offset lowering");

      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
                  nir_builder ib = nir_builder_at(nir_before_instr(instr));
                  nir_def_replace(&intr->def, nir_imm_int(&ib, UINT32_MAX));
               }
            }
         }
      }
      fold_all(b.shader);

      uint64_t got_slot = UINT64_MAX;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_texture_handle_agx &&
                   nir_src_is_const(intr->src[0])) {
                  got_slot = nir_src_as_uint(intr->src[0]);
               }
            }
         }
      }
      if (got_slot != 3) {
         fprintf(stderr, "texture_offset wraparound: got slot %llu, want 3\n",
                 (unsigned long long)got_slot);
         ok = false;
      }
      ralloc_free(b.shader);
   }

   /* (c) Native sampler handle 0 must clamp to slot 0, not underflow to 0xFFFF
    * and read slot PIPE_MAX_SAMPLERS - 1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "native handle zero");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_has_custom_border_color_agx;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_bool1;
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_sampler_handle, nir_imm_int64(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 1, 1);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, nir_b2i32(&b, &tex->def), nir_imm_int64(&b, 0x50000),
                       .align_mul = 4);

      bool uses_bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless,
         .g17p_shadow_gather = true,
         .image_records = 3,
      };
      agx_nir_lower_bindings(b.shader, &opts);
      nir_validate_shader(b.shader, "after native handle 0 lowering");

      const unsigned want_binding =
         offsetof(struct agx_stage_uniforms, custom_border_sampler_handle);
      unsigned got_binding = UINT32_MAX;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_sysval_agx)
                  got_binding = nir_intrinsic_binding(intr);
            }
         }
      }
      if (got_binding != want_binding) {
         fprintf(stderr, "native handle 0 underflowed: binding %u, want %u\n",
                 got_binding, want_binding);
         ok = false;
      }
      ralloc_free(b.shader);
   }

   return ok;
}

static bool
check_invalid_image_format(void)
{
   /* Out-of-range enum pipe_format in image_texel_address must not index
    * util_format_descriptions[] out of bounds; fall back to metadata block size. */
   const enum pipe_format bad_formats[] = {
      (enum pipe_format)PIPE_FORMAT_COUNT,
      (enum pipe_format)-1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_formats); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "bad image format");
      nir_def *addr = nir_image_texel_address(
         &b, 64, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
         .format = bad_formats[i]);
      nir_store_global(&b, addr, nir_imm_int64(&b, 0x60000), .align_mul = 8);
      b.shader->info.num_images = 1;
      BITSET_SET(b.shader->info.images_used, 0);

      uint64_t image_addr_mask = 0;
      bool uses_bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless,
         .image_address_mask = &image_addr_mask,
         .image_records = 3,
      };
      agx_nir_lower_bindings(b.shader, &opts);
      nir_validate_shader(b.shader, "after out-of-range image format lowering");
      ralloc_free(b.shader);
   }
   return true;
}

static bool
check_rebind_duplicate_offset(void)
{
   /* agx_nir_rebind_g17p_texture_crawls() on a tex carrying both a
    * load_texture_handle_agx handle (>= 16) and an existing texture_offset
    * must not leave duplicate nir_tex_src_texture_offset sources. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "dup texture offset rebind");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0, 0));
   tex->src[1] = nir_tex_src_for_ssa(
      nir_tex_src_texture_handle,
      nir_load_texture_handle_agx(&b, nir_imm_int(&b, AGX_NUM_TEXTURE_STATE_REGS)));
   tex->src[2] = nir_tex_src_for_ssa(
      nir_tex_src_texture_offset, nir_load_local_invocation_index(&b));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x70000), .align_mul = 16);

   agx_nir_rebind_g17p_texture_crawls(b.shader);
   nir_validate_shader(b.shader, "after rebind with pre-existing texture_offset");
   ralloc_free(b.shader);
   return true;
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   bool ok = true;

   if (argc > 1) {
      if (!strcmp(argv[1], "--check-bindings-null-guards")) {
         ok = check_bindings_null_guards();
      } else if (!strcmp(argv[1], "--check-storage-records-bad-size")) {
         ok = check_storage_records_bad_size();
      } else if (!strcmp(argv[1], "--check-bindings-invalid-stage")) {
         ok = check_bindings_invalid_stage();
      } else if (!strcmp(argv[1], "--check-sampler-handle-duplicate")) {
         ok = check_sampler_handle_duplicate();
      } else if (!strcmp(argv[1], "--check-buffer-metadata-duplicate")) {
         ok = check_buffer_metadata_duplicate();
      } else if (!strcmp(argv[1], "--check-narrow-index-and-offset-wrap")) {
         ok = check_narrow_index_and_offset_wrap();
      } else if (!strcmp(argv[1], "--check-invalid-image-format")) {
         ok = check_invalid_image_format();
      } else if (!strcmp(argv[1], "--check-rebind-duplicate-offset")) {
         ok = check_rebind_duplicate_offset();
      } else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         glsl_type_singleton_decref();
         return 2;
      }
      glsl_type_singleton_decref();
      return ok ? 0 : 1;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(shapes); ++i)
      ok &= check(&shapes[i]);

   ok &= check_custom_border();
   ok &= check_bindings_null_guards();
   ok &= check_storage_records_bad_size();
   ok &= check_bindings_invalid_stage();
   ok &= check_sampler_handle_duplicate();
   ok &= check_buffer_metadata_duplicate();
   ok &= check_narrow_index_and_offset_wrap();
   ok &= check_invalid_image_format();
   ok &= check_rebind_duplicate_offset();

   glsl_type_singleton_decref();
   return ok ? 0 : 1;
}
