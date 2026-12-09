/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_state.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "util/u_math.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%d: %s\n", __LINE__, #x); abort(); \
} } while (0)

static nir_shader *
build(float ref, unsigned sampler, bool dynamic)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shadow gather custom border");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, dynamic ? 3 : 2);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->sampler_index = dynamic ? 0 : sampler;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                    nir_imm_vec2(&b, -0.1, 0.6));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                    nir_imm_float(&b, ref));
   if (dynamic)
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset,
         nir_channel(&b, nir_load_local_invocation_id(&b), 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, sampler);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;
   bool bindless = false;
   struct agx_lower_bindings_options options = {
      .uses_bindless_samplers = &bindless,
      .g17p_native_sampler_handles = true,
      .bindful_sampler_count = AGX_GALLIUM_G17P_IMMEDIATE_API_SAMPLERS,
   };
   agx_nir_lower_bindings(b.shader, &options);
   agx_nir_lower_texture_for_generation(b.shader, AGX_DESCRIPTOR_GENERATION_9);
   agx_nir_rebind_g17p_texture_crawls(b.shader);
   agx_preprocess_nir(b.shader);
   return b.shader;
}

static void
optimize(nir_shader *s)
{
   bool progress;
   do {
      progress = nir_opt_constant_folding(s);
      progress |= nir_opt_copy_prop(s);
      progress |= nir_opt_dead_cf(s);
      progress |= nir_opt_dce(s);
      progress |= nir_opt_algebraic(s);
   } while (progress);
}

/* Inject sampler sysvals and synthetic texture results into the driver's
 * actual lowered NIR. No GPU is required. Taps 0/1 are interior (including
 * an identical NaN payload); taps 2/3 hit the border. */
static void
evaluate(nir_shader *s, float border, unsigned func, bool clamp, bool custom,
         unsigned sampler, float expected)
{
   unsigned samples = 0, white = 0, zero = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *value = NULL;
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               CHECK(tex->op == nir_texop_tg4);
               bool raw = !tex->is_shadow;
               unsigned flags = tex->backend_flags;
               white += !!(flags & AGX_TEXTURE_FLAG_BORDER_NONCOMPARE);
               zero += !!(flags & AGX_TEXTURE_FLAG_CLAMP_TO_0);
               ++samples;
               if (raw) {
                  CHECK(nir_tex_instr_src_index(tex, nir_tex_src_comparator) < 0);
                  float edge = (flags & AGX_TEXTURE_FLAG_CLAMP_TO_0) ? 0 : 1;
                  value = nir_vec4(&b, nir_imm_int(&b, 0x7fc12345),
                     nir_imm_float(&b, 0.4), nir_imm_float(&b, edge),
                     nir_imm_float(&b, edge));
               } else {
                  value = nir_imm_vec4(&b, 0, 1, 0, 1);
               }
               nir_def_replace(&tex->def, value);
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
               if (i->intrinsic == nir_intrinsic_load_local_invocation_id)
                  value = nir_imm_ivec3(&b, sampler, 0, 0);
               if (i->intrinsic == nir_intrinsic_load_sampler_handle_agx)
                  value = nir_imm_intN_t(&b, sampler + 1, 16);
               if (i->intrinsic == nir_intrinsic_load_sysval_agx &&
                   nir_intrinsic_desc_set(i) == AGX_SYSVAL_TABLE_ROOT)
                  value = nir_imm_int64(&b, 0x100000);
               if (value)
                  nir_def_replace(&i->def, value);
            }
         }
      }
   }
   CHECK(samples == 3 && white == 1 && zero == 1);
   optimize(s);
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            unsigned offset;
            if (i->intrinsic == nir_intrinsic_load_sysval_agx) {
               CHECK(nir_intrinsic_desc_set(i) == AGX_SYSVAL_STAGE(MESA_SHADER_COMPUTE));
               offset = nir_intrinsic_binding(i);
            } else if (i->intrinsic == nir_intrinsic_load_global_constant) {
               CHECK(nir_src_is_const(i->src[0]));
               offset = nir_src_as_uint(i->src[0]) - 0x100000;
            } else {
               continue;
            }
            nir_builder b = nir_builder_at(nir_before_instr(instr));
            nir_def *value = NULL;
            if (offset == offsetof(struct agx_stage_uniforms,
                                   custom_border_sampler_handle) + 2 * sampler)
               value = nir_imm_intN_t(&b, custom ? 33 + sampler : -1, 16);
            if (offset == offsetof(struct agx_stage_uniforms,
                                   custom_border_compare_func) + 4 * sampler)
               value = nir_imm_intN_t(&b, func | (clamp ? AGX_BORDER_COMPARE_CLAMP_REF : 0), 16);
            if (offset == offsetof(struct agx_stage_uniforms,
                                   custom_border) + 16 * sampler)
               value = nir_imm_vec4(&b, border, 0, 0, 0);
            CHECK(value);
            nir_def_replace(&i->def, value);
         }
      }
   }
   optimize(s);
   nir_validate_shader(s, "evaluated custom shadow gather");
   unsigned stores = 0;
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic != nir_intrinsic_store_global)
               continue;
            CHECK(nir_src_is_const(i->src[0]));
            CHECK(nir_src_comp_as_float(i->src[0], 0) == 0);
            CHECK(nir_src_comp_as_float(i->src[0], 1) == 1);
            CHECK(nir_src_comp_as_float(i->src[0], 2) == (custom ? expected : 0));
            CHECK(nir_src_comp_as_float(i->src[0], 3) == (custom ? expected : 1));
            ++stores;
         }
      }
   }
   CHECK(stores == 1);
}

static bool
compare(unsigned func, float ref, float depth)
{
   switch (func) {
   case PIPE_FUNC_NEVER: return false;
   case PIPE_FUNC_LESS: return ref < depth;
   case PIPE_FUNC_EQUAL: return ref == depth;
   case PIPE_FUNC_LEQUAL: return ref <= depth;
   case PIPE_FUNC_GREATER: return ref > depth;
   case PIPE_FUNC_NOTEQUAL: return ref != depth;
   case PIPE_FUNC_GEQUAL: return ref >= depth;
   case PIPE_FUNC_ALWAYS: return true;
   }
   abort();
}

static void
check_compile(enum agx_chip chip, unsigned sampler, bool dynamic,
              bool fragment)
{
   nir_shader *s = build(-0.5, sampler, dynamic);
   if (fragment)
      s->info.stage = MESA_SHADER_FRAGMENT;
   CHECK(agx_nir_lower_custom_border_g17p(s, true));
   struct agx_compiled_shader compiled = {0};
   struct agx_shader_key key = {
      .dev = {.chip = chip, .encoding = AGX_ISA_ENCODING_AGX3B},
      .no_preamble = true,
   };
   key.fs.nr_samples = 1;
   agx_nir_lower_sysvals(s, s->info.stage, true, 32);
   agx_nir_layout_uniforms(s, &compiled, &key.reserved_preamble, 8, true);
   struct agx_shader_part part = {0};
   CHECK(agx_compile_shader_nir(s, &key, &part));
   CHECK(part.info.binary_size > 0);
   free(part.binary);
   ralloc_free(s);
}

static void
check_opt_out(void)
{
   for (unsigned mode = 0; mode < 3; ++mode) {
      nir_shader *s = build(1.25, mode == 0 ? 0 : mode == 1 ? 7 : 31, mode != 0);
      struct blob before, after;
      blob_init(&before);
      blob_init(&after);
      nir_serialize(&before, s, false);
      CHECK(!agx_nir_lower_custom_border_g17p(s, false));
      nir_serialize(&after, s, false);
      CHECK(before.size == after.size);
      CHECK(!memcmp(before.data, after.data, before.size));
      blob_finish(&before);
      blob_finish(&after);
      ralloc_free(s);
   }
}

static void
check_uniforms(void)
{
   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G,
      AGX_CHIP_G15G, AGX_CHIP_G15S, AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P};
   const enum pipe_format formats[] = {PIPE_FORMAT_Z16_UNORM,
      PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_Z32_FLOAT,
      PIPE_FORMAT_Z32_FLOAT_S8X24_UINT};
   struct agx_screen *screen = calloc(1, sizeof(*screen));
   struct agx_context *ctx = calloc(1, sizeof(*ctx));
   struct agx_batch *batch = calloc(1, sizeof(*batch));
   CHECK(screen && ctx && batch);
   ctx->base.screen = &screen->pscreen;
   batch->ctx = ctx;
   struct agx_sampler_state sampler = {
      .uses_custom_border = true,
      .base.compare_func = PIPE_FUNC_GREATER,
   };
   ctx->stage[MESA_SHADER_COMPUTE].samplers[31] = &sampler;
   ctx->stage[MESA_SHADER_COMPUTE].valid_samplers = BITFIELD_BIT(31);
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      screen->dev.chip = chips[c];
      for (unsigned f = 0; f < ARRAY_SIZE(formats); ++f) {
         sampler.base.border_color_format = formats[f];
         batch->stage_uniforms[MESA_SHADER_COMPUTE].custom_border_compare_func[31] = 0xdeadbeef;
         agx_set_sampler_uniforms(batch, MESA_SHADER_COMPUTE);
         const bool emulates = chips[c] != AGX_CHIP_G13G &&
                               chips[c] != AGX_CHIP_G14G;
         unsigned expected = emulates
            ? PIPE_FUNC_GREATER | (f < 2 ? AGX_BORDER_COMPARE_CLAMP_REF : 0)
            : 0xdeadbeef;
         CHECK(batch->stage_uniforms[MESA_SHADER_COMPUTE].custom_border_compare_func[31] == expected);
      }
   }
   free(batch);
   free(ctx);
   free(screen);
}

static void
check_g18_fp16_shadow(void)
{
   /* GLES 3.1 mediump sampler2DShadow textureGather() produces a 16-bit
    * (nir_type_float16) 4-component nir_texop_tg4 with a 32-bit float
    * comparator. G18G custom_border_shadow_gather() must convert the border
    * depth to ref->bit_size before comparison and emit a tex->def.bit_size
    * border vector matching ordinary. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g18 fp16 shadow gather border");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->dest_type = nir_type_float16;
   tex->sampler_index = 0;
   tex->texture_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, -0.1f, 0.6f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                     nir_imm_float(&b, 0.5f));
   nir_def_init(&tex->instr, &tex->def, 4, 16);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_global(&b, nir_f2f32(&b, &tex->def), nir_imm_int64(&b, 0x200000),
                    .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, 0);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;

   bool bindless = false;
   struct agx_lower_bindings_options options = {
      .uses_bindless_samplers = &bindless,
      .g17p_native_sampler_handles = true,
      .g18 = true,
      .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
   };
   agx_nir_lower_bindings(b.shader, &options);
   agx_nir_lower_texture_for_generation(b.shader, AGX_DESCRIPTOR_GENERATION_10);
   agx_preprocess_nir_g18g(b.shader);

   bool fully_supported = false;
   CHECK(agx_nir_lower_custom_border_native(b.shader, true, true,
                                            &fully_supported));
   CHECK(fully_supported);
   nir_validate_shader(b.shader, "G18G fp16 shadow gather custom border");

   /* Custom border query for fp32 comparator must stay fp32 (no fp16 precision
    * loss or >65504 overflow before comparison). After lower_custom_border_query
    * replaces nir_texop_custom_border_color_agx with load_preamble, there must
    * be no f2f16 conversion on the border value and shadow comparison must
    * operate on 32-bit floats directly. */
   bool saw_f2f16 = false;
   bool saw_fp32_shadow_cmp = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                alu->op == nir_op_f2f16_rtz)
               saw_f2f16 = true;
            if ((alu->op == nir_op_flt || alu->op == nir_op_fge ||
                 alu->op == nir_op_feq || alu->op == nir_op_fneu) &&
                alu->src[0].src.ssa->bit_size == 32 &&
                alu->src[1].src.ssa->bit_size == 32)
               saw_fp32_shadow_cmp = true;
         }
      }
   }
   CHECK(!saw_f2f16);
   CHECK(saw_fp32_shadow_cmp);
   ralloc_free(b.shader);

   /* G18G fp16 filtered shadow (nir_texop_tex) must also query custom border
    * at fp32 without an f2f16 round-trip. */
   {
      nir_builder fb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g18 fp16 shadow filtered border");
      fb.shader->info.workgroup_size[0] = 32;
      fb.shader->info.workgroup_size[1] = 1;
      fb.shader->info.workgroup_size[2] = 1;

      nir_tex_instr *ftex = nir_tex_instr_create(fb.shader, 2);
      ftex->op = nir_texop_tex;
      ftex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      ftex->coord_components = 2;
      ftex->is_shadow = true;
      ftex->is_new_style_shadow = true;
      ftex->dest_type = nir_type_float16;
      ftex->sampler_index = 0;
      ftex->texture_index = 0;
      ftex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                         nir_imm_vec2(&fb, -0.1f, 0.6f));
      ftex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                         nir_imm_float(&fb, 0.5f));
      nir_def_init(&ftex->instr, &ftex->def, 1, 16);
      nir_builder_instr_insert(&fb, &ftex->instr);
      nir_store_global(&fb, nir_f2f32(&fb, &ftex->def),
                       nir_imm_int64(&fb, 0x200000), .align_mul = 4);
      BITSET_SET(fb.shader->info.samplers_used, 0);
      BITSET_SET(fb.shader->info.textures_used, 0);
      fb.shader->info.num_textures = 1;

      bool fbindless = false;
      struct agx_lower_bindings_options fopts = {
         .uses_bindless_samplers = &fbindless,
         .g17p_native_sampler_handles = true,
         .g18 = true,
         .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
      };
      agx_nir_lower_bindings(fb.shader, &fopts);
      agx_nir_lower_texture_for_generation(fb.shader, AGX_DESCRIPTOR_GENERATION_10);
      agx_preprocess_nir_g18g(fb.shader);

      bool fsupported = false;
      CHECK(agx_nir_lower_custom_border_native(fb.shader, true, true, &fsupported));
      CHECK(fsupported);
      nir_validate_shader(fb.shader, "G18G fp16 shadow filtered custom border");

      bool f_f2f16 = false;
      bool f_fp32_cmp = false;
      nir_foreach_function_impl(impl, fb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                   alu->op == nir_op_f2f16_rtz)
                  f_f2f16 = true;
               if ((alu->op == nir_op_flt || alu->op == nir_op_fge ||
                    alu->op == nir_op_feq || alu->op == nir_op_fneu) &&
                   alu->src[0].src.ssa->bit_size == 32 &&
                   alu->src[1].src.ssa->bit_size == 32)
                  f_fp32_cmp = true;
            }
         }
      }
      CHECK(!f_f2f16);
      CHECK(f_fp32_cmp);
      ralloc_free(fb.shader);
   }

   /* G17G (M5) fp16 shadow gather must also query custom border directly at
    * fp32 so |border| > 65504 does not overflow to inf/NaN in shifted_ref. */
   {
      nir_builder gb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "g17g fp16 shadow gather border");
      gb.shader->info.workgroup_size[0] = 32;
      gb.shader->info.workgroup_size[1] = 1;
      gb.shader->info.workgroup_size[2] = 1;

      nir_tex_instr *gtex = nir_tex_instr_create(gb.shader, 2);
      gtex->op = nir_texop_tg4;
      gtex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      gtex->coord_components = 2;
      gtex->is_shadow = true;
      gtex->dest_type = nir_type_float16;
      gtex->sampler_index = 0;
      gtex->texture_index = 0;
      gtex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                         nir_imm_vec2(&gb, -0.1f, 0.6f));
      gtex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                         nir_imm_float(&gb, 0.5f));
      nir_def_init(&gtex->instr, &gtex->def, 4, 16);
      nir_builder_instr_insert(&gb, &gtex->instr);
      nir_store_global(&gb, nir_f2f32(&gb, &gtex->def),
                       nir_imm_int64(&gb, 0x200000), .align_mul = 16);
      BITSET_SET(gb.shader->info.samplers_used, 0);
      BITSET_SET(gb.shader->info.textures_used, 0);
      gb.shader->info.num_textures = 1;

      bool gbindless = false;
      struct agx_lower_bindings_options gopts = {
         .uses_bindless_samplers = &gbindless,
         .g17p_native_sampler_handles = true,
         .table_index_crawls = true,
         .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
      };
      agx_nir_lower_bindings(gb.shader, &gopts);
      agx_nir_lower_texture_for_generation(gb.shader, AGX_DESCRIPTOR_GENERATION_9);
      agx_preprocess_nir(gb.shader);

      CHECK(agx_nir_lower_custom_border_g17g(gb.shader));
      nir_validate_shader(gb.shader, "G17G fp16 shadow gather custom border");

      bool g_f2f16 = false;
      bool g_fp32_shift = false;
      nir_foreach_function_impl(impl, gb.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                   alu->op == nir_op_f2f16_rtz)
                  g_f2f16 = true;
               if (alu->op == nir_op_fadd && alu->def.bit_size == 32)
                  g_fp32_shift = true;
            }
         }
      }
      CHECK(!g_f2f16);
      CHECK(g_fp32_shift);
      ralloc_free(gb.shader);
   }
}

static void
check_oob_stage_array(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "oob constant image buffer size");
   b.shader->info.num_images = 1;
   BITSET_SET(b.shader->info.images_used, 0);

   nir_def *sz = nir_image_size(&b, 1, 32,
                                nir_imm_int(&b, PIPE_MAX_SHADER_IMAGES + 3),
                                nir_imm_int(&b, 0),
                                .image_dim = GLSL_SAMPLER_DIM_BUF);
   nir_store_global(&b, sz, nir_imm_int64(&b, 0x200000), .align_mul = 4);

   bool bindless = false;
   struct agx_lower_bindings_options options = {
      .uses_bindless_samplers = &bindless,
      .native_buffer_metadata = true,
      .image_records = 2,
   };
   CHECK(agx_nir_lower_bindings(b.shader, &options));
   nir_validate_shader(b.shader, "oob constant stage array clamp");

   struct agx_stage_uniforms *s = NULL;
   const unsigned expected_binding =
      (uintptr_t)&s->image_buffer_size[PIPE_MAX_SHADER_IMAGES - 1];
   unsigned found = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                nir_intrinsic_desc_set(intr) ==
                   AGX_SYSVAL_STAGE(MESA_SHADER_COMPUTE)) {
               CHECK(nir_intrinsic_binding(intr) == expected_binding);
               found++;
            }
         }
      }
   }
   CHECK(found == 1);
   ralloc_free(b.shader);
}

static void
check_oob_g17p_tex_index_const(void)
{
   struct agx_stage_uniforms *s = NULL;

   /* Constant OOB slot must clamp to PIPE_MAX_SAMPLERS - 1 instead of
    * asserting / reading past agx_stage_uniforms::texture_handle[]. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "oob const g17p tex index");
   nir_def *handle =
      nir_load_texture_handle_agx(&b, nir_imm_int(&b, PIPE_MAX_SAMPLERS + 2));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.25f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000),
                    .align_mul = 16);

   CHECK(agx_nir_rebind_g17p_texture_crawls(b.shader));
   nir_validate_shader(b.shader, "oob const g17p tex index");

   const unsigned expected_binding =
      (uintptr_t)&s->texture_handle[PIPE_MAX_SAMPLERS - 1];
   unsigned found = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                nir_intrinsic_desc_set(intr) ==
                   AGX_SYSVAL_STAGE(MESA_SHADER_COMPUTE)) {
               CHECK(nir_intrinsic_binding(intr) == expected_binding);
               found++;
            }
         }
      }
   }
   CHECK(found == 1);
   ralloc_free(b.shader);
}

static void
check_oob_g17p_tex_index_dyn(void)
{
   /* Dynamic index must be clamped to PIPE_MAX_SAMPLERS - 1 before indexing
    * agx_stage_uniforms::texture_handle[]. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "oob dyn g17p tex index");
   nir_def *dyn = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *handle = nir_load_texture_handle_agx(&b, dyn);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.25f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000),
                    .align_mul = 16);

   CHECK(agx_nir_rebind_g17p_texture_crawls(b.shader));
   nir_validate_shader(b.shader, "oob dyn g17p tex index");

   bool saw_umin_clamp = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_umin &&
                nir_src_is_const(alu->src[1].src) &&
                nir_src_as_uint(alu->src[1].src) == PIPE_MAX_SAMPLERS - 1) {
               saw_umin_clamp = true;
            }
         }
      }
   }
   CHECK(saw_umin_clamp);
   ralloc_free(b.shader);
}

static void
check_oob_image_mask(void)
{
   /* Constant OOB image slot (>= PIPE_MAX_SHADER_IMAGES) in both
    * image_texel_address (image_address_mask) and image_store (image_pbe_mask)
    * must clamp cleanly rather than asserting, shifting >= 64, or reading
    * out-of-bounds image_address_metadata[]. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "oob const image masks");
      b.shader->info.num_images = 2;
      BITSET_SET(b.shader->info.images_used, 0);
      BITSET_SET(b.shader->info.images_used, 1);

      nir_def *oob = nir_imm_int(&b, PIPE_MAX_SHADER_IMAGES + 5);
      nir_def *addr = nir_image_texel_address(
         &b, 64, oob, nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32_UINT);
      nir_store_global(&b, addr, nir_imm_int64(&b, 0x200000), .align_mul = 8);
      nir_image_store(&b, oob, nir_imm_ivec4(&b, 0, 0, 0, 0),
                      nir_imm_int(&b, 0), nir_imm_ivec4(&b, 1, 0, 0, 0),
                      nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                      .format = PIPE_FORMAT_R32_UINT);

      bool bindless = false;
      uint64_t addr_mask = 0;
      uint64_t pbe_mask = 0;
      struct agx_lower_bindings_options options = {
         .uses_bindless_samplers = &bindless,
         .image_records = 2,
         .image_address_mask = &addr_mask,
         .image_pbe_mask = &pbe_mask,
         .g17p_bindless_storage = true,
      };
      CHECK(agx_nir_lower_bindings(b.shader, &options));
      nir_validate_shader(b.shader, "oob const image masks");
      CHECK(addr_mask == BITFIELD64_BIT(1));
      CHECK(pbe_mask == BITFIELD64_BIT(1));
      ralloc_free(b.shader);
   }

   /* num_images == 0 / num_textures == 0 must not underflow (count - 1) to
    * UINT32_MAX when clamping dynamic bindless indices. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "zero count clamp");
      b.shader->info.num_images = 0;
      b.shader->info.num_textures = 0;

      nir_def *dyn = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *v = nir_image_load(&b, 4, 32, dyn,
                                  nir_imm_ivec4(&b, 0, 0, 0, 0),
                                  nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .dest_type = nir_type_uint32);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x200000), .align_mul = 16);

      bool bindless = false;
      struct agx_lower_bindings_options options = {
         .uses_bindless_samplers = &bindless,
         .image_records = 2,
      };
      CHECK(agx_nir_lower_bindings(b.shader, &options));
      nir_validate_shader(b.shader, "zero num_images clamp");

      bool saw_underflow = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_umin &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) == UINT32_MAX) {
                  saw_underflow = true;
               }
            }
         }
      }
      CHECK(!saw_underflow);
      ralloc_free(b.shader);
   }

   /* Post-nir_shader_gather_info / sparse bindings where num_textures==0 and
    * num_images==0 while *_used bitsets mark higher slots must preserve valid
    * slots >= 1 and clamp OOB indices to BITSET_LAST_BIT(*_used) - 1. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sparse used bitset slots");
      b.shader->info.num_images = 0;
      b.shader->info.num_textures = 0;
      BITSET_SET(b.shader->info.images_used, 3);
      BITSET_SET(b.shader->info.textures_used, 5);

      nir_def *valid_img = nir_imm_int(&b, 3);
      nir_def *oob_img = nir_imm_int(&b, PIPE_MAX_SHADER_IMAGES + 5);
      nir_def *addr = nir_image_texel_address(
         &b, 64, valid_img, nir_imm_ivec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32_UINT);
      nir_store_global(&b, addr, nir_imm_int64(&b, 0x200000), .align_mul = 8);
      nir_image_store(&b, oob_img, nir_imm_ivec4(&b, 0, 0, 0, 0),
                      nir_imm_int(&b, 0), nir_imm_ivec4(&b, 1, 0, 0, 0),
                      nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                      .format = PIPE_FORMAT_R32_UINT);

      nir_def *dyn = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, 0.25f, 0.25f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, dyn);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200010),
                       .align_mul = 16);

      bool bindless = false;
      uint64_t addr_mask = 0;
      uint64_t pbe_mask = 0;
      struct agx_lower_bindings_options options = {
         .uses_bindless_samplers = &bindless,
         .image_records = 2,
         .image_address_mask = &addr_mask,
         .image_pbe_mask = &pbe_mask,
         .g17p_bindless_storage = true,
      };
      CHECK(agx_nir_lower_bindings(b.shader, &options));
      nir_validate_shader(b.shader, "sparse used bitset slots");
      CHECK(addr_mask == BITFIELD64_BIT(3));
      CHECK(pbe_mask == BITFIELD64_BIT(3));

      bool saw_tex_clamp_5 = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_umin &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) == 5) {
                  saw_tex_clamp_5 = true;
               }
            }
         }
      }
      CHECK(saw_tex_clamp_5);
      ralloc_free(b.shader);
   }
}

static void
check_sparse_custom_border(void)
{
   /* Sparse textures append a 5th residency code component (4 color + 1
    * residency). Custom-border lowering across float tex, integer tex, and tg4
    * must preserve the residency channel directly from clamp_to_one rather
    * than blending or selecting it against border color. */
   const struct {
      nir_texop op;
      nir_alu_type dest_type;
   } cases[] = {
      { nir_texop_tex, nir_type_float32 },
      { nir_texop_tex, nir_type_uint32 },
      { nir_texop_tg4, nir_type_float32 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned target = 0; target < 3; ++target) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "sparse custom border");
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = cases[i].op;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->coord_components = 2;
         tex->is_sparse = true;
         tex->dest_type = cases[i].dest_type;
         tex->sampler_index = 0;
         tex->texture_index = 0;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_imm_vec2(&b, -0.1f, 0.5f));
         nir_def_init(&tex->instr, &tex->def, 5, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_store_global(&b, nir_channel(&b, &tex->def, 4),
                          nir_imm_int64(&b, 0x200000), .align_mul = 4);
         nir_store_global(&b, nir_channel(&b, &tex->def, 0),
                          nir_imm_int64(&b, 0x200010), .align_mul = 4);
         BITSET_SET(b.shader->info.samplers_used, 0);
         BITSET_SET(b.shader->info.textures_used, 0);
         b.shader->info.num_textures = 1;
         nir_validate_shader(b.shader, "sparse custom border input");

         bool bindless = false;
         struct agx_lower_bindings_options opts = {
            .uses_bindless_samplers = &bindless,
            .g17p_native_sampler_handles = true,
            .g18 = target == 2,
            .table_index_crawls = target == 1,
            .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
         };
         agx_nir_lower_bindings(b.shader, &opts);

         if (target == 0) {
            CHECK(agx_nir_lower_custom_border_g17p(b.shader, true));
         } else if (target == 1) {
            CHECK(agx_nir_lower_custom_border_g17g(b.shader));
         } else {
            bool supported = false;
            CHECK(agx_nir_lower_custom_border_native(b.shader, true, true,
                                                     &supported));
            CHECK(supported);
         }
         nir_validate_shader(b.shader, "sparse custom border");

         /* Residency store must come directly from the ordinary tex's
          * residency channel (no flrp/bcsel blending with border color). */
         bool residency_from_tex = false;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
                  if (st->intrinsic != nir_intrinsic_store_global ||
                      !nir_src_is_const(st->src[1]) ||
                      nir_src_as_uint(st->src[1]) != 0x200000)
                     continue;
                  nir_scalar res = nir_scalar_chase_movs(
                     nir_get_scalar(st->src[0].ssa, 0));
                  if (nir_def_is_phi(res.def)) {
                     nir_phi_instr *phi = nir_def_as_phi(res.def);
                     bool all_tex_res = true;
                     nir_foreach_phi_src(ps, phi) {
                        nir_scalar s = nir_scalar_chase_movs(
                           nir_get_scalar(ps->src.ssa, 0));
                        if (nir_def_instr(s.def)->type != nir_instr_type_tex ||
                            s.comp != 4)
                           all_tex_res = false;
                     }
                     residency_from_tex = all_tex_res;
                  } else if (nir_def_instr(res.def)->type == nir_instr_type_tex &&
                             res.comp == 4) {
                     residency_from_tex = true;
                  }
               }
            }
         }
         CHECK(residency_from_tex);
         ralloc_free(b.shader);
      }
   }
}

static void
check_sparse_shadow_custom_border(void)
{
   /* Sparse shadow gather (5 comps: 4 taps + residency) on G17P/G17G/G18G and
    * sparse new-style filtered shadow (2 comps: 1 depth + residency) on G18G
    * must lower and preserve the residency channel directly from ordinary. */
   const struct {
      unsigned target; /* 0=G17P, 1=G17G, 2=G18G */
      nir_texop op;
      bool new_style;
      unsigned total_comps;
   } cases[] = {
      { 0, nir_texop_tg4, false, 5 },
      { 1, nir_texop_tg4, false, 5 },
      { 2, nir_texop_tg4, false, 5 },
      { 2, nir_texop_tex, true,  2 },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const unsigned total = cases[i].total_comps;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sparse shadow custom border");
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = cases[i].op;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->is_shadow = true;
      tex->is_new_style_shadow = cases[i].new_style;
      tex->is_sparse = true;
      tex->dest_type = nir_type_float32;
      tex->sampler_index = 0;
      tex->texture_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_vec2(&b, -0.1f, 0.5f));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                        nir_imm_float(&b, 0.5f));
      nir_def_init(&tex->instr, &tex->def, total, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, nir_channel(&b, &tex->def, total - 1),
                       nir_imm_int64(&b, 0x200000), .align_mul = 4);
      nir_store_global(&b, nir_channel(&b, &tex->def, 0),
                       nir_imm_int64(&b, 0x200010), .align_mul = 4);
      BITSET_SET(b.shader->info.samplers_used, 0);
      BITSET_SET(b.shader->info.textures_used, 0);
      b.shader->info.num_textures = 1;
      nir_validate_shader(b.shader, "sparse shadow custom border input");

      bool bindless = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &bindless,
         .g17p_native_sampler_handles = true,
         .g18 = cases[i].target == 2,
         .table_index_crawls = cases[i].target == 1,
         .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
      };
      agx_nir_lower_bindings(b.shader, &opts);

      if (cases[i].target == 0) {
         CHECK(agx_nir_lower_custom_border_g17p(b.shader, true));
      } else if (cases[i].target == 1) {
         CHECK(agx_nir_lower_custom_border_g17g(b.shader));
      } else {
         bool supported = false;
         CHECK(agx_nir_lower_custom_border_native(b.shader, true, true,
                                                  &supported));
         CHECK(supported);
      }
      nir_validate_shader(b.shader, "sparse shadow custom border");

      bool residency_from_tex = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
               if (st->intrinsic != nir_intrinsic_store_global ||
                   !nir_src_is_const(st->src[1]) ||
                   nir_src_as_uint(st->src[1]) != 0x200000)
                  continue;
               nir_scalar res = nir_scalar_chase_movs(
                  nir_get_scalar(st->src[0].ssa, 0));
               if (nir_def_is_phi(res.def)) {
                  nir_phi_instr *phi = nir_def_as_phi(res.def);
                  bool all_tex_res = true;
                  nir_foreach_phi_src(ps, phi) {
                     nir_scalar s = nir_scalar_chase_movs(
                        nir_get_scalar(ps->src.ssa, 0));
                     if (nir_def_instr(s.def)->type != nir_instr_type_tex ||
                         s.comp != total - 1)
                        all_tex_res = false;
                  }
                  residency_from_tex = all_tex_res;
               } else if (nir_def_instr(res.def)->type == nir_instr_type_tex &&
                          res.comp == total - 1) {
                  residency_from_tex = true;
               }
            }
         }
      }
      CHECK(residency_from_tex);
      ralloc_free(b.shader);
   }
}

static void
check_stage_array_16bit_index(void)
{
   /* sampler_index(..., native=true) derives a 16-bit index from a dynamic
    * native sampler handle. load_stage_array() must widen narrow indices to
    * 32 bits before byte-offset multiplication/addition instead of emitting
    * 16-bit imul/iadd offset arithmetic. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "stage array 16bit index");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *dyn = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *handle = nir_u2u64(&b, nir_iadd_imm(&b, nir_u2u16(&b, dyn), 1));
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, -0.1f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, 0);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;
   nir_validate_shader(b.shader, "stage array 16bit index input");

   CHECK(agx_nir_lower_custom_border_g17p(b.shader, true));
   nir_validate_shader(b.shader, "stage array 16bit index");

   const uint64_t border_off =
      offsetof(struct agx_stage_uniforms, custom_border);
   bool saw_16bit_border_off_add = false;
   bool saw_32bit_border_off_add = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iadd)
               continue;
            const bool adds_border_off =
               (nir_src_is_const(alu->src[0].src) &&
                nir_src_as_uint(alu->src[0].src) == border_off) ||
               (nir_src_is_const(alu->src[1].src) &&
                nir_src_as_uint(alu->src[1].src) == border_off);
            if (!adds_border_off)
               continue;
            if (alu->def.bit_size < 32)
               saw_16bit_border_off_add = true;
            else if (alu->def.bit_size == 32)
               saw_32bit_border_off_add = true;
         }
      }
   }
   CHECK(!saw_16bit_border_off_add);
   CHECK(saw_32bit_border_off_add);
   ralloc_free(b.shader);
}

static void
check_g17g_shadow_gather_nan(void)
{
   /* G17G shadow gather border detection must use bit-exact integer inequality
    * (nir_op_ine) rather than nir_op_fneu so an interior NaN depth texel is
    * not mistaken for a border tap. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17g shadow gather nan");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->sampler_index = 0;
   tex->texture_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, -0.1f, 0.6f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator,
                                     nir_imm_float(&b, 0.5f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, 0);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;

   bool bindless = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &bindless,
      .g17p_native_sampler_handles = true,
      .table_index_crawls = true,
      .bindful_sampler_count = AGX_GALLIUM_G17P_API_SAMPLERS,
   };
   agx_nir_lower_bindings(b.shader, &opts);
   CHECK(agx_nir_lower_custom_border_g17g(b.shader));
   nir_validate_shader(b.shader, "g17g shadow gather nan");

   bool saw_fneu = false, saw_ine = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_fneu)
               saw_fneu = true;
            if (alu->op == nir_op_ine)
               saw_ine = true;
         }
      }
   }
   CHECK(!saw_fneu);
   CHECK(saw_ine);
   ralloc_free(b.shader);
}

static void
check_g17p_shadow_missing_comparator(void)
{
   /* A shadow tg4 missing nir_tex_src_comparator must fail closed instead of
    * indexing tex->src[-1] in shadow_gather_border(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "shadow missing comparator");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tg4;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->is_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->sampler_index = 0;
   tex->texture_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.25f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);

   CHECK(!agx_nir_lower_custom_border_g17p(b.shader, true));
   ralloc_free(b.shader);
}

static void
check_tex_nonzero_base_offset(void)
{
   /* When a texture carries both a non-zero sampler_index and a dynamic
    * nir_tex_src_sampler_offset, sampler_index() must add sampler_index to the
    * offset instead of dropping it. Verify by setting dyn = 0 and checking
    * that the lowered stage offset selects slot 2 (not slot 0). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nonzero sampler base + offset");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *dyn = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, -0.1f, 0.5f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, dyn);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, 2);
   BITSET_SET(b.shader->info.samplers_used, 3);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;

   CHECK(agx_nir_lower_custom_border_g17p(b.shader, true));
   nir_validate_shader(b.shader, "nonzero sampler base + offset");

   /* Replace local_invocation_id.x with 0 and constant-fold; the custom border
    * load address must resolve to slot 2, not slot 0. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_builder rb = nir_builder_at(nir_before_instr(instr));
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
               nir_def_replace(&intr->def, nir_imm_ivec3(&rb, 0, 0, 0));
            } else if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                       nir_intrinsic_desc_set(intr) == AGX_SYSVAL_TABLE_ROOT) {
               nir_def_replace(&intr->def, nir_imm_int64(&rb, 0x100000));
            }
         }
      }
   }
   optimize(b.shader);

   const uint64_t expected_border_addr =
      0x100000 + offsetof(struct agx_stage_uniforms, custom_border) + 2 * 16;
   bool saw_slot2_border = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                nir_src_is_const(intr->src[0]) &&
                nir_src_as_uint(intr->src[0]) == expected_border_addr) {
               saw_slot2_border = true;
            }
         }
      }
   }
   CHECK(saw_slot2_border);
   ralloc_free(b.shader);
}

static void
check_null_bindless_out(void)
{
   /* Passing uses_bindless_samplers = NULL must not dereference NULL when
    * lowering an out-of-range sampler. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "null uses_bindless_samplers");
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 20;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec2(&b, 0.25f, 0.25f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000), .align_mul = 16);
   BITSET_SET(b.shader->info.samplers_used, 20);
   BITSET_SET(b.shader->info.textures_used, 0);
   b.shader->info.num_textures = 1;

   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = NULL,
      .bindful_sampler_count = 16,
   };
   CHECK(agx_nir_lower_bindings(b.shader, &opts));
   nir_validate_shader(b.shader, "null uses_bindless_samplers");
   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   const enum agx_chip native_chips[] = {AGX_CHIP_G15G, AGX_CHIP_G15S,
      AGX_CHIP_G15C, AGX_CHIP_G16G, AGX_CHIP_G17P};
   glsl_type_singleton_init_or_ref();

   if (argc > 1) {
      if (!strcmp(argv[1], "--check-g18-fp16-shadow")) {
         check_g18_fp16_shadow();
      } else if (!strcmp(argv[1], "--check-oob-stage-array")) {
         check_oob_stage_array();
      } else if (!strcmp(argv[1], "--check-oob-g17p-tex-index-const")) {
         check_oob_g17p_tex_index_const();
      } else if (!strcmp(argv[1], "--check-oob-g17p-tex-index-dyn")) {
         check_oob_g17p_tex_index_dyn();
      } else if (!strcmp(argv[1], "--check-oob-image-mask")) {
         check_oob_image_mask();
      } else if (!strcmp(argv[1], "--check-sparse-custom-border")) {
         check_sparse_custom_border();
      } else if (!strcmp(argv[1], "--check-sparse-shadow-custom-border")) {
         check_sparse_shadow_custom_border();
      } else if (!strcmp(argv[1], "--check-stage-array-16bit-index")) {
         check_stage_array_16bit_index();
      } else if (!strcmp(argv[1], "--check-g17g-shadow-gather-nan")) {
         check_g17g_shadow_gather_nan();
      } else if (!strcmp(argv[1], "--check-g17p-shadow-missing-comparator")) {
         check_g17p_shadow_missing_comparator();
      } else if (!strcmp(argv[1], "--check-tex-nonzero-base-offset")) {
         check_tex_nonzero_base_offset();
      } else if (!strcmp(argv[1], "--check-null-bindless-out")) {
         check_null_bindless_out();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      glsl_type_singleton_decref();
      return 0;
   }

   check_g18_fp16_shadow();
   check_oob_stage_array();
   check_oob_g17p_tex_index_const();
   check_oob_g17p_tex_index_dyn();
   check_oob_image_mask();
   check_sparse_custom_border();
   check_sparse_shadow_custom_border();
   check_stage_array_16bit_index();
   check_g17g_shadow_gather_nan();
   check_g17p_shadow_missing_comparator();
   check_tex_nonzero_base_offset();
   check_null_bindless_out();
   check_opt_out();
   check_uniforms();
   const float borders[] = {0.7, 1.5, -0.5, INFINITY, -INFINITY, 0, 1, NAN};
   const float refs[] = {-0.5, 0, 0.5, 1, 1.25};
   unsigned cases = 0;
   for (unsigned f = PIPE_FUNC_NEVER; f <= PIPE_FUNC_ALWAYS; ++f) {
      for (unsigned z = 0; z < ARRAY_SIZE(borders); ++z) {
         for (unsigned r = 0; r < ARRAY_SIZE(refs); ++r) {
            for (unsigned mode = 0; mode < 3; ++mode) {
               unsigned sampler = mode == 0 ? 0 : mode == 1 ? 7 : 31;
               nir_shader *s = build(refs[r], sampler, mode != 0);
               CHECK(agx_nir_lower_custom_border_g17p(s, true));
               evaluate(s, borders[z], f, false, true, sampler,
                        compare(f, refs[r], borders[z]));
               ralloc_free(s);
               ++cases;
            }
         }
      }
   }
   for (unsigned mode = 0; mode < 3; ++mode) {
      unsigned sampler = mode == 0 ? 0 : mode == 1 ? 7 : 31;
      for (unsigned custom = 0; custom < 2; ++custom) {
         nir_shader *s = build(-0.5, sampler, mode != 0);
         CHECK(agx_nir_lower_custom_border_g17p(s, true));
         evaluate(s, 0, PIPE_FUNC_LESS, true, custom, sampler, 0);
         ralloc_free(s);
         ++cases;
      }
      for (unsigned c = 0; c < ARRAY_SIZE(native_chips); ++c)
         check_compile(native_chips[c], sampler, mode != 0, false);
   }
   for (unsigned c = 0; c < ARRAY_SIZE(native_chips); ++c)
      check_compile(native_chips[c], 0, false, true);
   printf("PASS: %u shadow border NIR evaluations; 20 native Gen9 encodings; "
          "3 byte-identical opt-outs; 28 uniform generation/format controls\n", cases);
   glsl_type_singleton_decref();
   return 0;
}
