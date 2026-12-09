/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify that zero sampler LOD bias folding only touches direct fixed-slot
 * nir_texop_lod_bias queries after binding lowering (leaving offset, handle,
 * deref, and backend-source queries untouched even when sampler_index == 0),
 * and that rebinding a sampler between zero and nonzero bias at unchanged draw
 * state switches fragment variants cleanly on both G14G and G17P. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/xmlconfig.h"
#include "agx_device.h"
#include "agx_native_descriptor.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static nir_tex_instr *
emit_lod_bias_query(nir_builder *b, unsigned sampler_index,
                    bool has_src, nir_tex_src_type src_type, nir_def *src_def)
{
   nir_tex_instr *q = nir_tex_instr_create(b->shader, has_src ? 1 : 0);
   q->op = nir_texop_lod_bias;
   q->sampler_dim = GLSL_SAMPLER_DIM_2D;
   q->dest_type = nir_type_float16;
   q->texture_index = sampler_index;
   q->sampler_index = sampler_index;
   if (has_src)
      q->src[0] = nir_tex_src_for_ssa(src_type, src_def);
   nir_def_init(&q->instr, &q->def, 1, 16);
   nir_builder_instr_insert(b, &q->instr);
   return q;
}

static unsigned
count_tex_op(nir_shader *nir, nir_texop op)
{
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_instr_as_tex(instr)->op == op)
               count++;
         }
      }
   }
   return count;
}

/* Pair a direct slot-0 lod_bias query with every non-direct source shape
 * (offsets, handles, derefs, backend sources) all carrying sampler_index == 0,
 * plus an out-of-range direct slot 32. Only the direct slot-0 query may be
 * recorded and folded. */
static void
check_direct_and_nondirect_pair(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "zero lod bias direct vs non-direct");

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *coord = nir_trim_vector(&b, fc, 2);
   nir_def *dyn_idx = nir_f2u32(&b, nir_channel(&b, fc, 0));
   nir_def *dyn_handle = nir_u2u64(&b, dyn_idx);

   nir_variable *samp_var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "s_deref");
   nir_def *deref = &nir_build_deref_var(&b, samp_var)->def;

   /* Direct slot 0 feeding txb -> must fold to constant 0 and txb -> tex. */
   nir_tex_instr *direct_q = emit_lod_bias_query(&b, 0, false, 0, NULL);
   nir_tex_instr *sample = nir_tex_instr_create(b.shader, 2);
   sample->op = nir_texop_txb;
   sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   sample->coord_components = 2;
   sample->dest_type = nir_type_float32;
   sample->texture_index = 0;
   sample->sampler_index = 0;
   sample->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   sample->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, &direct_q->def);
   nir_def_init(&sample->instr, &sample->def, 4, 32);
   nir_builder_instr_insert(&b, &sample->instr);

   /* Non-direct queries with sampler_index == 0 and out-of-range slot 32. */
   nir_def *acc = nir_channel(&b, &sample->def, 0);
   const struct {
      nir_tex_src_type type;
      nir_def *def;
   } nondirect[] = {
      {nir_tex_src_sampler_offset, dyn_idx},
      {nir_tex_src_texture_offset, dyn_idx},
      {nir_tex_src_sampler_handle, dyn_handle},
      {nir_tex_src_texture_handle, dyn_handle},
      {nir_tex_src_sampler_deref, deref},
      {nir_tex_src_texture_deref, deref},
      {nir_tex_src_backend1, dyn_idx},
      {nir_tex_src_backend2, dyn_idx},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(nondirect); ++i) {
      nir_tex_instr *q =
         emit_lod_bias_query(&b, 0, true, nondirect[i].type, nondirect[i].def);
      acc = nir_fadd(&b, acc, nir_f2f32(&b, &q->def));
   }
   nir_tex_instr *oob_q = emit_lod_bias_query(&b, 32, false, 0, NULL);
   acc = nir_fadd(&b, acc, nir_f2f32(&b, &oob_q->def));

   nir_store_output(&b, nir_replicate(&b, acc, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_validate_shader(b.shader, "zero lod bias pair before fold");

   CHECK(count_tex_op(b.shader, nir_texop_lod_bias) == 10);
   CHECK(count_tex_op(b.shader, nir_texop_txb) == 1);
   CHECK(count_tex_op(b.shader, nir_texop_tex) == 0);
   CHECK(agx_lod_bias_samplers(b.shader) == BITFIELD_BIT(0));

   CHECK(agx_nir_fold_zero_lod_bias(b.shader, BITFIELD_BIT(0)));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "zero lod bias pair after fold");

   /* Direct slot 0 folded and txb(0) collapsed back to implicit-level tex;
    * all 8 non-direct queries and slot 32 remain untouched. */
   CHECK(count_tex_op(b.shader, nir_texop_lod_bias) == 9);
   CHECK(count_tex_op(b.shader, nir_texop_txb) == 0);
   CHECK(count_tex_op(b.shader, nir_texop_tex) == 1);
   CHECK(agx_lod_bias_samplers(b.shader) == 0);
   CHECK(!agx_nir_fold_zero_lod_bias(b.shader, ~0u));

   ralloc_free(b.shader);
}

/* Build a fragment shader mixing a direct slot-0 sample, a dynamically indexed
 * sampler array spanning past the bindful sampler bank (forcing binding
 * lowering to rewrite offsets into handles with sampler_index == 0), and an
 * optional bindless-handle sample. */
static nir_shader *
build_mixed_fs(bool include_bindless)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "mixed direct and dynamic fs");

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *coord = nir_trim_vector(&b, fc, 2);
   nir_def *dyn_idx = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 1);

   /* Direct slot 0. */
   nir_tex_instr *t_direct = nir_tex_instr_create(b.shader, 1);
   t_direct->op = nir_texop_tex;
   t_direct->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t_direct->coord_components = 2;
   t_direct->dest_type = nir_type_float32;
   t_direct->texture_index = 0;
   t_direct->sampler_index = 0;
   t_direct->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&t_direct->instr, &t_direct->def, 4, 32);
   nir_builder_instr_insert(&b, &t_direct->instr);

   /* Dynamic array starting at slot 1, with samplers_used reaching slot 17 so
    * agx_nir_lower_bindings lowers both texture_offset and sampler_offset to
    * handles on both AGX2 (bindful=16) and AGX3 (bindful=15). */
   nir_tex_instr *t_dyn = nir_tex_instr_create(b.shader, 3);
   t_dyn->op = nir_texop_tex;
   t_dyn->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t_dyn->coord_components = 2;
   t_dyn->dest_type = nir_type_float32;
   t_dyn->texture_index = 1;
   t_dyn->sampler_index = 1;
   t_dyn->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   t_dyn->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, dyn_idx);
   t_dyn->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, dyn_idx);
   nir_def_init(&t_dyn->instr, &t_dyn->def, 4, 32);
   nir_builder_instr_insert(&b, &t_dyn->instr);

   nir_def *color = nir_fadd(&b, &t_direct->def, &t_dyn->def);

   if (include_bindless) {
      nir_def *handle = nir_u2u64(&b, nir_iadd_imm(&b, dyn_idx, 100));
      nir_tex_instr *t_bindless = nir_tex_instr_create(b.shader, 3);
      t_bindless->op = nir_texop_tex;
      t_bindless->sampler_dim = GLSL_SAMPLER_DIM_2D;
      t_bindless->coord_components = 2;
      t_bindless->dest_type = nir_type_float32;
      t_bindless->texture_index = 0;
      t_bindless->sampler_index = 0;
      t_bindless->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      t_bindless->src[1] =
         nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      t_bindless->src[2] =
         nir_tex_src_for_ssa(nir_tex_src_sampler_handle, handle);
      nir_def_init(&t_bindless->instr, &t_bindless->def, 4, 32);
      nir_builder_instr_insert(&b, &t_bindless->instr);
      color = nir_fadd(&b, color, &t_bindless->def);
   }

   nir_store_output(&b, color, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   for (unsigned s = 0; s < 18; ++s) {
      BITSET_SET(b.shader->info.textures_used, s);
      BITSET_SET(b.shader->info.samplers_used, s);
   }
   b.shader->info.num_textures = 18;
   return b.shader;
}

/* Prove the direct-slot invariant across the actual early texture lowering +
 * agx_nir_lower_bindings (+ agx_nir_rebind_g17p_texture_crawls on AGX3) pass
 * sequence for both AGX2 (G14G) and AGX3 (G17P). */
static void
check_post_binding_lowering(bool agx3)
{
   nir_shader *nir = build_mixed_fs(true);

   if (agx3)
      agx_nir_lower_g17p_texture_early(nir, true, false);
   else
      agx_nir_lower_texture_early(nir, true);

   bool uses_bindless_samplers = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &uses_bindless_samplers,
      .g17p_plain_txf_crawl = agx3,
      .g17p_native_sampler_handles = agx3,
      .g17p_bindless_storage = agx3,
      .image_records = agx3 ? 3 : 2,
      .bindful_sampler_count =
         agx3 ? AGX_GALLIUM_G17P_IMMEDIATE_API_SAMPLERS : 16,
   };
   agx_nir_lower_bindings(nir, &opts);
   if (agx3)
      agx_nir_rebind_g17p_texture_crawls(nir);
   nir_validate_shader(nir, "post binding lowering");

   CHECK(uses_bindless_samplers);
   CHECK(count_tex_op(nir, nir_texop_lod_bias) == 3);
   /* Binding lowering rewrote the dynamic array's offsets into handles with
    * sampler_index == 0, and left the bindless handles intact with
    * sampler_index == 0. Only the direct slot-0 query has zero sources. */
   CHECK(agx_lod_bias_samplers(nir) == BITFIELD_BIT(0));

   CHECK(agx_nir_fold_zero_lod_bias(nir, BITFIELD_BIT(0)));
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_validate_shader(nir, "post binding lowering after fold");

   CHECK(count_tex_op(nir, nir_texop_lod_bias) == 2);
   CHECK(count_tex_op(nir, nir_texop_tex) == 1);
   CHECK(count_tex_op(nir, nir_texop_txb) == 2);
   CHECK(agx_lod_bias_samplers(nir) == 0);
   CHECK(!agx_nir_fold_zero_lod_bias(nir, ~0u));

   ralloc_free(nir);
}

static const struct asahi_fs_shader_key *
find_fs_key(struct agx_uncompiled_shader *so, struct agx_compiled_shader *cs)
{
   hash_table_foreach(so->variants, ent) {
      if (ent->data == cs)
         return (const struct asahi_fs_shader_key *)ent->key;
   }
   return NULL;
}

static void *
create_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "zero lod bias vs");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   return pctx->create_vs_state(pctx, &state);
}

static void *
create_sampler(struct pipe_context *pctx, float lod_bias)
{
   struct pipe_sampler_state state = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST,
      .max_lod = 4.0f,
      .lod_bias = lod_bias,
   };
   return pctx->create_sampler_state(pctx, &state);
}

static void
draw_tri(struct pipe_context *pctx)
{
   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias d = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &d, 1);
}

/* Under the no-op DRM shim (G14G and G17P), verify variant keying and
 * sampler rebind from +0 -> -0 -> nonzero -> +0 at unchanged draw state. */
static void
check_rebind_and_draw(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);
   CHECK(ctx->support_lod_bias);

   void *vs = create_vs(pctx);
   struct pipe_shader_state fs_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_mixed_fs(false),
   };
   struct agx_uncompiled_shader *fs_so = pctx->create_fs_state(pctx, &fs_state);
   CHECK(vs && fs_so);
   agx_shader_wait_ready(fs_so);
   CHECK(fs_so->info.lod_bias_samplers == BITFIELD_BIT(0));

   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   void *cso_rast = pctx->create_rasterizer_state(pctx, &rast);
   void *cso_blend = pctx->create_blend_state(pctx, &blend);
   void *cso_depth = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *cso_ve = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(cso_rast && cso_blend && cso_depth && cso_ve);

   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   struct pipe_resource tex_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 4,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *tex = screen->resource_create(screen, &tex_templ);
   CHECK(rt && tex);

   struct pipe_sampler_view sv_templ;
   u_sampler_view_default_template(&sv_templ, tex, tex->format);
   struct pipe_sampler_view *views[18];
   for (unsigned i = 0; i < ARRAY_SIZE(views); ++i) {
      views[i] = pctx->create_sampler_view(pctx, tex, &sv_templ);
      CHECK(views[i]);
   }

   void *samp_zero = create_sampler(pctx, 0.0f);
   void *samp_neg_zero = create_sampler(pctx, -0.0f);
   void *samp_nonzero = create_sampler(pctx, 2.0f);
   CHECK(samp_zero && samp_neg_zero && samp_nonzero);

   void *samplers[18];
   samplers[0] = samp_zero;
   for (unsigned i = 1; i < ARRAY_SIZE(samplers); ++i)
      samplers[i] = samp_nonzero;

   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs_so);
   pctx->bind_rasterizer_state(pctx, cso_rast);
   pctx->bind_blend_state(pctx, cso_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->bind_vertex_elements_state(pctx, cso_ve);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, ARRAY_SIZE(views), 0,
                           views);
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0,
                             ARRAY_SIZE(samplers), samplers);

   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   struct pipe_viewport_state vp = {
      .scale = {8, 8, 0.5},
      .translate = {8, 8, 0.5},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);

   /* 1. Direct slot 0 has +0.0 bias, dynamic slots 1..17 have +2.0 bias. */
   draw_tri(pctx);
   struct agx_compiled_shader *fs_zero = ctx->fs;
   CHECK(fs_zero && !fs_zero->failed && ctx->batch);
   const struct asahi_fs_shader_key *k_zero = find_fs_key(fs_so, fs_zero);
   CHECK(k_zero && k_zero->zero_lod_bias == BITFIELD_BIT(0));
   CHECK(ctx->batch->stage_uniforms[MESA_SHADER_FRAGMENT].lod_bias[1] ==
         _mesa_float_to_half(2.0f));

   /* 2. Rebind slot 0 to -0.0 at unchanged draw state: reuses zero variant. */
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1, &samp_neg_zero);
   CHECK(ctx->dirty & AGX_DIRTY_FS_PROG);
   draw_tri(pctx);
   CHECK(ctx->fs == fs_zero);

   /* 3. Rebind slot 0 from zero to nonzero (+2.0) at unchanged draw state:
    * must dirty FS and switch to the general unfolded variant. */
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1, &samp_nonzero);
   CHECK(ctx->dirty & AGX_DIRTY_FS_PROG);
   draw_tri(pctx);
   struct agx_compiled_shader *fs_nonzero = ctx->fs;
   CHECK(fs_nonzero && !fs_nonzero->failed && fs_nonzero != fs_zero);
   const struct asahi_fs_shader_key *k_nonzero = find_fs_key(fs_so, fs_nonzero);
   CHECK(k_nonzero && k_nonzero->zero_lod_bias == 0);
   CHECK(ctx->batch->stage_uniforms[MESA_SHADER_FRAGMENT].lod_bias[0] ==
         _mesa_float_to_half(2.0f));

   /* 4. Rebind slot 0 back to +0.0 at unchanged draw state: reuses fs_zero. */
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1, &samp_zero);
   CHECK(ctx->dirty & AGX_DIRTY_FS_PROG);
   draw_tri(pctx);
   CHECK(ctx->fs == fs_zero);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 0, NULL);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, ARRAY_SIZE(views),
                           NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(views); ++i)
      pipe_sampler_view_reference(&views[i], NULL);
   pctx->delete_sampler_state(pctx, samp_zero);
   pctx->delete_sampler_state(pctx, samp_neg_zero);
   pctx->delete_sampler_state(pctx, samp_nonzero);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs_so);
   pctx->delete_rasterizer_state(pctx, cso_rast);
   pctx->delete_blend_state(pctx, cso_blend);
   pctx->delete_depth_stencil_alpha_state(pctx, cso_depth);
   pctx->delete_vertex_elements_state(pctx, cso_ve);
   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&tex, NULL);
   pctx->destroy(pctx);

   /* Contexts without GL LOD bias (PIPE_CONTEXT_NO_LOD_BIAS) emit no queries. */
   struct pipe_context *no_bias =
      screen->context_create(screen, NULL, PIPE_CONTEXT_NO_LOD_BIAS);
   CHECK(no_bias && !agx_context(no_bias)->support_lod_bias);
   struct pipe_shader_state fs_no_bias_state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_mixed_fs(false),
   };
   struct agx_uncompiled_shader *fs_no_bias =
      no_bias->create_fs_state(no_bias, &fs_no_bias_state);
   CHECK(fs_no_bias);
   agx_shader_wait_ready(fs_no_bias);
   CHECK(fs_no_bias->info.lod_bias_samplers == 0);
   no_bias->delete_fs_state(no_bias, fs_no_bias);
   no_bias->destroy(no_bias);
}

static bool
def_depends_on_offset(const nir_def *def, unsigned target_offset, unsigned depth)
{
   if (!def || depth > 16)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
          nir_intrinsic_binding(intr) == target_offset)
         return true;
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; ++i) {
         if (def_depends_on_offset(intr->src[i].ssa, target_offset, depth + 1))
            return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_iadd) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar s = nir_scalar_resolved(alu->src[i].src.ssa, 0);
            if (nir_scalar_is_const(s) && nir_scalar_as_uint(s) == target_offset)
               return true;
         }
      }
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (def_depends_on_offset(alu->src[i].src.ssa, target_offset, depth + 1))
            return true;
      }
   }
   return false;
}

static bool
def_has_umin_bound(const nir_def *def, uint64_t bound, unsigned depth)
{
   if (!def || depth > 16)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_umin) {
         for (unsigned i = 0; i < 2; ++i) {
            nir_scalar s = nir_scalar_resolved(alu->src[i].src.ssa, 0);
            if (nir_scalar_is_const(s) && nir_scalar_as_uint(s) == bound)
               return true;
         }
      }
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (def_has_umin_bound(alu->src[i].src.ssa, bound, depth + 1))
            return true;
      }
   }
   return false;
}

/* Verify that AGX2 dynamic sampler arrays (both inside and past the bindful
 * sampler bank) lower nir_texop_lod_bias to an indirect clamped load from
 * s->lod_bias[], rather than falling back to constant s->lod_bias[0] after
 * agx_nir_lower_bindings() steals nir_tex_src_texture_offset. */
static void
check_dynamic_lod_bias_sysvals_agx2(void)
{
   const struct agx_stage_uniforms *s = NULL;
   const unsigned lod_bias_base = (uintptr_t)&s->lod_bias[0];
   const unsigned lod_bias_end =
      lod_bias_base + sizeof(s->lod_bias);

   for (unsigned pass = 0; pass < 2; ++pass) {
      const bool exceed_bindful = pass == 1;
      const unsigned num_samplers = exceed_bindful ? 18 : 4;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options,
         exceed_bindful ? "agx2 dyn lod_bias bindless" : "agx2 dyn lod_bias bindful");
      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *coord = nir_trim_vector(&b, fc, 2);
      nir_def *dyn_idx = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 1);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->texture_index = 1;
      tex->sampler_index = 1;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, dyn_idx);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, dyn_idx);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .base = 0,
                       .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      for (unsigned i = 0; i < num_samplers; ++i) {
         BITSET_SET(b.shader->info.textures_used, i);
         BITSET_SET(b.shader->info.samplers_used, i);
      }
      b.shader->info.num_textures = num_samplers;

      agx_nir_lower_texture_early(b.shader, true);
      bool uses_bindless_samplers = false;
      struct agx_lower_bindings_options opts = {
         .uses_bindless_samplers = &uses_bindless_samplers,
         .image_records = 2,
         .bindful_sampler_count = 16,
      };
      agx_nir_lower_bindings(b.shader, &opts);
      agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                            AGX_GALLIUM_DESCRIPTOR_AGX2_SIZE);
      NIR_PASS(_, b.shader, nir_opt_dce);
      nir_validate_shader(b.shader, "agx2 dynamic lod_bias sysvals");

      CHECK(count_tex_op(b.shader, nir_texop_lod_bias) == 0);

      unsigned direct_lod_bias_loads = 0;
      unsigned indirect_lod_bias_loads = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                   nir_intrinsic_desc_set(intr) == AGX_SYSVAL_STAGE(MESA_SHADER_FRAGMENT) &&
                   nir_intrinsic_binding(intr) >= lod_bias_base &&
                   nir_intrinsic_binding(intr) < lod_bias_end) {
                  direct_lod_bias_loads++;
               } else if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                          intr->def.bit_size == 16 &&
                          def_depends_on_offset(intr->src[0].ssa, lod_bias_base, 0)) {
                  CHECK(def_has_umin_bound(intr->src[0].ssa,
                                           PIPE_MAX_SAMPLERS - 1, 0));
                  indirect_lod_bias_loads++;
               }
            }
         }
      }
      CHECK(direct_lod_bias_loads == 0);
      CHECK(indirect_lod_bias_loads == 1);

      ralloc_free(b.shader);
   }
}

/* Verify that AGX3 dynamic lod_bias sysval lowering uses the sampler index
 * rather than the rebound 64-bit texture handle in nir_tex_src_texture_offset,
 * even when texture and sampler indices differ. */
static void
check_dynamic_lod_bias_sysvals_agx3(void)
{
   const struct agx_stage_uniforms *s = NULL;
   const unsigned lod_bias_base = (uintptr_t)&s->lod_bias[0];
   const unsigned tex_handle_base = (uintptr_t)&s->texture_handle[0];

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3 separate tex/sampler lod_bias");
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *coord = nir_trim_vector(&b, fc, 2);
   nir_def *dyn_tex = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 0)), 1);
   nir_def *dyn_samp = nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, fc, 1)), 1);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->texture_index = 0;
   tex->sampler_index = 3;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_offset, dyn_tex);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_offset, dyn_samp);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   for (unsigned i = 0; i < 18; ++i) {
      BITSET_SET(b.shader->info.textures_used, i);
      BITSET_SET(b.shader->info.samplers_used, i);
   }
   b.shader->info.num_textures = 18;

   agx_nir_lower_g17p_texture_early(b.shader, true, false);
   bool uses_bindless_samplers = false;
   struct agx_lower_bindings_options opts = {
      .uses_bindless_samplers = &uses_bindless_samplers,
      .g17p_plain_txf_crawl = true,
      .g17p_native_sampler_handles = true,
      .g17p_bindless_storage = true,
      .image_records = 3,
      .bindful_sampler_count = AGX_GALLIUM_G17P_IMMEDIATE_API_SAMPLERS,
   };
   agx_nir_lower_bindings(b.shader, &opts);
   agx_nir_rebind_g17p_texture_crawls(b.shader);
   agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                         AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "agx3 dynamic lod_bias sysvals");

   CHECK(count_tex_op(b.shader, nir_texop_lod_bias) == 0);

   unsigned indirect_lod_bias_loads = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                intr->def.bit_size == 16 &&
                def_depends_on_offset(intr->src[0].ssa, lod_bias_base, 0)) {
               /* Must not index lod_bias[] via texture_handle[]. */
               CHECK(!def_depends_on_offset(intr->src[0].ssa, tex_handle_base, 0));
               CHECK(def_has_umin_bound(intr->src[0].ssa,
                                        PIPE_MAX_SAMPLERS - 1, 0));
               indirect_lod_bias_loads++;
            }
         }
      }
   }
   CHECK(indirect_lod_bias_loads == 1);

   ralloc_free(b.shader);
}

/* Verify that out-of-range direct lod_bias slots and load_sampler_handle_agx
 * indices clamp to PIPE_MAX_SAMPLERS - 1 rather than reading past the fixed
 * stage-uniform arrays. */
static void
check_oob_sampler_sysval_clamp(void)
{
   const struct agx_stage_uniforms *s = NULL;
   const unsigned lod_bias_max =
      (uintptr_t)&s->lod_bias[PIPE_MAX_SAMPLERS - 1];
   const unsigned sampler_handle_base = (uintptr_t)&s->sampler_handle[0];
   const unsigned sampler_handle_max =
      (uintptr_t)&s->sampler_handle[PIPE_MAX_SAMPLERS - 1];

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "oob sampler sysval clamp");
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *dyn_idx = nir_f2u32(&b, nir_channel(&b, fc, 0));

   nir_tex_instr *oob_bias =
      emit_lod_bias_query(&b, PIPE_MAX_SAMPLERS + 4, false, 0, NULL);
   nir_def *oob_const_handle =
      nir_load_sampler_handle_agx(&b, nir_imm_int(&b, PIPE_MAX_SAMPLERS + 2));
   nir_def *dyn_handle = nir_load_sampler_handle_agx(&b, dyn_idx);

   nir_def *sum = nir_fadd(
      &b, nir_f2f32(&b, &oob_bias->def),
      nir_u2f32(&b, nir_u2u32(&b, nir_iadd(&b, oob_const_handle, dyn_handle))));
   nir_store_output(&b, nir_replicate(&b, sum, 4), nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                         AGX_GALLIUM_DESCRIPTOR_AGX2_SIZE);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "oob sampler sysval clamp");

   bool saw_clamped_bias = false;
   bool saw_clamped_const_handle = false;
   bool saw_clamped_dyn_handle = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                nir_intrinsic_desc_set(intr) ==
                   AGX_SYSVAL_STAGE(MESA_SHADER_FRAGMENT)) {
               const unsigned off = nir_intrinsic_binding(intr);
               if (off == lod_bias_max)
                  saw_clamped_bias = true;
               else if (off == sampler_handle_max)
                  saw_clamped_const_handle = true;
               else {
                  /* Must not emit an out-of-range offset past either array. */
                  CHECK(off != (uintptr_t)&s->lod_bias[PIPE_MAX_SAMPLERS + 4]);
                  CHECK(off !=
                        (uintptr_t)&s->sampler_handle[PIPE_MAX_SAMPLERS + 2]);
               }
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                       intr->def.bit_size == 16 &&
                       def_depends_on_offset(intr->src[0].ssa,
                                             sampler_handle_base, 0)) {
               CHECK(def_has_umin_bound(intr->src[0].ssa,
                                        PIPE_MAX_SAMPLERS - 1, 0));
               saw_clamped_dyn_handle = true;
            }
         }
      }
   }
   CHECK(saw_clamped_bias);
   CHECK(saw_clamped_const_handle);
   CHECK(saw_clamped_dyn_handle);

   ralloc_free(b.shader);
}

static void
check_sysval_odd_64(void)
{
   /* Load 64 consecutive 16-bit sysvals starting at an odd half-word offset:
    * provoking_vertex (odd half) + layer_id + uvs_index[0..61]. Rounding the
    * start down to a 4-byte boundary (and rounding the end up for dword_ranges)
    * must still keep every push range <= 64 halfs (hardware agx_usc_uniform
    * limit) and dword-aligned when dword_ranges is set. */
   for (unsigned dr = 0; dr < 2; ++dr) {
      const bool dword_ranges = dr != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "odd-start 64-half sysvals");

      struct agx_draw_uniforms *u = NULL;
      const unsigned start_B = (uintptr_t)&u->provoking_vertex;
      CHECK((start_B & 3) == 2);

      nir_def *acc = nir_imm_intN_t(&b, 0, 16);
      for (unsigned i = 0; i < 64; ++i) {
         nir_def *v = nir_load_sysval_agx(&b, 1, 16,
                                          .desc_set = AGX_SYSVAL_TABLE_ROOT,
                                          .binding = start_B + i * 2);
         acc = nir_iadd(&b, acc, v);
      }
      nir_store_output(&b, nir_replicate(&b, nir_u2u32(&b, acc), 4),
                       nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
      unsigned push_size = 0;
      agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, dword_ranges);
      nir_validate_shader(b.shader, "odd-start 64-half sysvals");

      for (unsigned i = 0; i < compiled.push_range_count; ++i) {
         const struct agx_push_range *r = &compiled.push[i];
         CHECK(r->length > 0 && r->length <= 64);
         CHECK((r->offset & 3) == 0);
         if (dword_ranges) {
            CHECK((r->uniform & 1) == 0);
            CHECK((r->length & 1) == 0);
         }
         if (r->table == AGX_SYSVAL_TABLE_ROOT) {
            CHECK((size_t)r->offset + (size_t)r->length * 2 <=
                  sizeof(struct agx_draw_uniforms));
         }
      }
      ralloc_free(b.shader);
   }
}

static void
check_sysval_root_tail(void)
{
   /* Loading the last 16-bit field of agx_draw_uniforms (uvs_index[MAX - 1])
    * with dword_ranges=true must never produce a push range that extends past
    * sizeof(struct agx_draw_uniforms), as asserted in agx_upload_uniforms(). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "root tail dword push");

   nir_def *last = nir_load_uvs_index_agx(
      &b, .io_semantics.location = VARYING_SLOT_MAX - 1);
   nir_store_output(&b, nir_replicate(&b, nir_u2u32(&b, last), 4),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);

   agx_nir_lower_sysvals(b.shader, MESA_SHADER_VERTEX, true,
                         AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE);

   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_VERTEX};
   unsigned push_size = 0;
   agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true);
   nir_validate_shader(b.shader, "root tail dword push");

   bool found_tail = false;
   const unsigned tail_off =
      offsetof(struct agx_draw_uniforms, uvs_index[VARYING_SLOT_MAX - 1]);
   for (unsigned i = 0; i < compiled.push_range_count; ++i) {
      const struct agx_push_range *r = &compiled.push[i];
      CHECK(r->length > 0 && r->length <= 64);
      CHECK((r->uniform & 1) == 0);
      CHECK((r->length & 1) == 0);
      if (r->table == AGX_SYSVAL_TABLE_ROOT) {
         CHECK((size_t)r->offset + (size_t)r->length * 2 <=
               sizeof(struct agx_draw_uniforms));
         if (r->offset <= tail_off && tail_off < r->offset + r->length * 2)
            found_tail = true;
      }
   }
   CHECK(found_tail);
   ralloc_free(b.shader);
}

static void
check_sysval_vbo_split(void)
{
   /* Vertex shaders reading attributes 16..31 (count > 16, up to
    * AGX_MAX_ATTRIBS = 32) need 4 * count > 64 halfs of attrib_base uniforms.
    * lay_out_uniforms() must split the attrib_base push into <= 64-half chunks
    * while preserving the exact ABI register mapping. */
   const unsigned attrib_counts[] = {17, AGX_MAX_ATTRIBS};
   for (unsigned ci = 0; ci < ARRAY_SIZE(attrib_counts); ++ci) {
      const unsigned count = attrib_counts[ci];
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "wide vbo attrib_base split");
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_VERTEX};
      BITSET_SET(compiled.attrib_components_read, (count - 1) * 4);
      unsigned push_size = 0;
      agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true);

      const unsigned base_off = offsetof(struct agx_draw_uniforms, attrib_base);
      unsigned covered = 0;
      for (unsigned i = 0; i < compiled.push_range_count; ++i) {
         const struct agx_push_range *r = &compiled.push[i];
         CHECK(r->length > 0 && r->length <= 64);
         if (r->table == AGX_SYSVAL_TABLE_ROOT &&
             r->offset >= base_off && r->offset < base_off + count * 8) {
            CHECK(r->offset == base_off + covered * 2);
            CHECK(r->uniform == covered);
            covered += r->length;
         }
      }
      CHECK(covered == count * 4);
      ralloc_free(b.shader);
   }
}

static void
check_sysval_oob_indices(void)
{
   /* Out-of-bounds constant and dynamic UBO, SSBO, VBO, attrib_clamp,
    * pipeline-statistics, and UVS indices must be clamped inside their
    * respective uniform-table arrays rather than aliasing adjacent fields or
    * overflowing record_loads()'s table_state arrays on the stack. */
   const struct agx_stage_uniforms *s = NULL;
   const struct agx_draw_uniforms *u = NULL;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "oob sysval index clamps");
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *dyn_idx = nir_f2u32(&b, nir_channel(&b, fc, 0));

   /* Constant out-of-range indices (large enough to exceed MAX_TABLE_SIZE if
    * unclamped, plus near-OOB indices that would alias neighboring fields). */
   nir_def *oob_ubo = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, PIPE_MAX_CONSTANT_BUFFERS + 200),
      nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *oob_ubo_sz = nir_get_ubo_size(
      &b, 32, nir_imm_int(&b, PIPE_MAX_CONSTANT_BUFFERS + 5));
   nir_def *oob_ssbo = nir_load_ssbo_address(
      &b, 1, 64, nir_imm_int(&b, PIPE_MAX_SHADER_BUFFERS + 200),
      nir_imm_int(&b, 0));
   nir_def *oob_ssbo_sz = nir_get_ssbo_size(
      &b, 32, nir_imm_int(&b, PIPE_MAX_SHADER_BUFFERS + 5));
   nir_def *oob_vbo =
      nir_load_vbo_base_agx(&b, nir_imm_int(&b, PIPE_MAX_ATTRIBS + 100));
   nir_def *oob_clamp =
      nir_load_attrib_clamp_agx(&b, nir_imm_int(&b, PIPE_MAX_ATTRIBS + 100));
   nir_def *oob_stat = nir_load_stat_query_address_poly(
      &b, .base = PIPE_STAT_QUERY_MS_INVOCATIONS + 50);
   nir_def *oob_uvs = nir_load_uvs_index_agx(
      &b, .io_semantics.location = VARYING_SLOT_MAX + 50);

   /* Dynamic indices must all receive explicit umin clamps. */
   nir_def *dyn_ubo = nir_load_ubo(&b, 1, 32, dyn_idx, nir_imm_int(&b, 0),
                                   .align_mul = 4);
   nir_def *dyn_ubo_sz = nir_get_ubo_size(&b, 32, dyn_idx);
   nir_def *dyn_ssbo =
      nir_load_ssbo_address(&b, 1, 64, dyn_idx, nir_imm_int(&b, 0));
   nir_def *dyn_ssbo_sz = nir_get_ssbo_size(&b, 32, dyn_idx);
   nir_def *dyn_vbo = nir_load_vbo_base_agx(&b, dyn_idx);
   nir_def *dyn_clamp = nir_load_attrib_clamp_agx(&b, dyn_idx);

   nir_def *acc = nir_iadd(&b, oob_ubo, oob_ubo_sz);
   acc = nir_iadd(&b, acc, nir_u2u32(&b, oob_ssbo));
   acc = nir_iadd(&b, acc, oob_ssbo_sz);
   acc = nir_iadd(&b, acc, nir_u2u32(&b, oob_vbo));
   acc = nir_iadd(&b, acc, oob_clamp);
   acc = nir_iadd(&b, acc, nir_u2u32(&b, oob_stat));
   acc = nir_iadd(&b, acc, nir_u2u32(&b, oob_uvs));
   acc = nir_iadd(&b, acc, dyn_ubo);
   acc = nir_iadd(&b, acc, dyn_ubo_sz);
   acc = nir_iadd(&b, acc, nir_u2u32(&b, dyn_ssbo));
   acc = nir_iadd(&b, acc, dyn_ssbo_sz);
   acc = nir_iadd(&b, acc, nir_u2u32(&b, dyn_vbo));
   acc = nir_iadd(&b, acc, dyn_clamp);
   nir_store_output(&b, nir_replicate(&b, acc, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                         AGX_GALLIUM_DESCRIPTOR_AGX2_SIZE);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "oob sysval index clamps lowered");

   bool saw_ubo_max = false, saw_ubo_sz_max = false;
   bool saw_ssbo_max = false, saw_ssbo_sz_max = false;
   bool saw_vbo_max = false, saw_clamp_max = false;
   bool saw_stat_max = false, saw_uvs_max = false;
   bool saw_dyn_ubo = false, saw_dyn_ubo_sz = false;
   bool saw_dyn_ssbo = false, saw_dyn_ssbo_sz = false;
   bool saw_dyn_vbo = false, saw_dyn_clamp = false;

   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx) {
               const unsigned set = nir_intrinsic_desc_set(intr);
               const unsigned off = nir_intrinsic_binding(intr);
               if (set == AGX_SYSVAL_STAGE(MESA_SHADER_FRAGMENT)) {
                  if (off == (uintptr_t)&s->ubo_base[PIPE_MAX_CONSTANT_BUFFERS - 1])
                     saw_ubo_max = true;
                  else if (off == (uintptr_t)&s->ubo_size[PIPE_MAX_CONSTANT_BUFFERS - 1])
                     saw_ubo_sz_max = true;
                  else if (off == (uintptr_t)&s->ssbo_base[PIPE_MAX_SHADER_BUFFERS - 1])
                     saw_ssbo_max = true;
                  else if (off == (uintptr_t)&s->ssbo_size[PIPE_MAX_SHADER_BUFFERS - 1])
                     saw_ssbo_sz_max = true;
               } else if (set == AGX_SYSVAL_TABLE_ROOT) {
                  if (off == (uintptr_t)&u->attrib_base[PIPE_MAX_ATTRIBS - 1])
                     saw_vbo_max = true;
                  else if (off == (uintptr_t)&u->attrib_clamp[PIPE_MAX_ATTRIBS - 1])
                     saw_clamp_max = true;
                  else if (off == (uintptr_t)&u->pipeline_statistics[PIPE_STAT_QUERY_MS_INVOCATIONS - 1])
                     saw_stat_max = true;
                  else if (off == (uintptr_t)&u->uvs_index[VARYING_SLOT_MAX - 1])
                     saw_uvs_max = true;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_global_constant) {
               nir_def *addr = intr->src[0].ssa;
               if (intr->def.bit_size == 64 &&
                   def_depends_on_offset(addr, (uintptr_t)&s->ubo_base[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_CONSTANT_BUFFERS - 1, 0));
                  saw_dyn_ubo = true;
               } else if (intr->def.bit_size == 32 &&
                          def_depends_on_offset(addr, (uintptr_t)&s->ubo_size[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_CONSTANT_BUFFERS - 1, 0));
                  saw_dyn_ubo_sz = true;
               } else if (intr->def.bit_size == 64 &&
                          def_depends_on_offset(addr, (uintptr_t)&s->ssbo_base[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_SHADER_BUFFERS - 1, 0));
                  saw_dyn_ssbo = true;
               } else if (intr->def.bit_size == 32 &&
                          def_depends_on_offset(addr, (uintptr_t)&s->ssbo_size[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_SHADER_BUFFERS - 1, 0));
                  saw_dyn_ssbo_sz = true;
               } else if (intr->def.bit_size == 64 &&
                          def_depends_on_offset(addr, (uintptr_t)&u->attrib_base[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_ATTRIBS - 1, 0));
                  saw_dyn_vbo = true;
               } else if (intr->def.bit_size == 32 &&
                          def_depends_on_offset(addr, (uintptr_t)&u->attrib_clamp[0], 0)) {
                  CHECK(def_has_umin_bound(addr, PIPE_MAX_ATTRIBS - 1, 0));
                  saw_dyn_clamp = true;
               }
            }
         }
      }
   }

   CHECK(saw_ubo_max && saw_ubo_sz_max);
   CHECK(saw_ssbo_max && saw_ssbo_sz_max);
   CHECK(saw_vbo_max && saw_clamp_max);
   CHECK(saw_stat_max && saw_uvs_max);
   CHECK(saw_dyn_ubo && saw_dyn_ubo_sz);
   CHECK(saw_dyn_ssbo && saw_dyn_ssbo_sz);
   CHECK(saw_dyn_vbo && saw_dyn_clamp);

   /* Must also survive agx_nir_layout_uniforms() cleanly with all push ranges
    * strictly in bounds of their uniform tables. */
   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
   unsigned push_size = 0;
   agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true);
   nir_validate_shader(b.shader, "oob sysval index clamps laid out");
   for (unsigned i = 0; i < compiled.push_range_count; ++i) {
      const struct agx_push_range *r = &compiled.push[i];
      CHECK(r->length > 0 && r->length <= 64);
      const size_t max_B = r->table == AGX_SYSVAL_TABLE_ROOT
                              ? sizeof(struct agx_draw_uniforms)
                              : sizeof(struct agx_stage_uniforms);
      CHECK((size_t)r->offset + (size_t)r->length * 2 <= max_B);
   }

   ralloc_free(b.shader);
}

static void
check_sysval_null_and_stage(void)
{
   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
   unsigned push_size = 0;

   /* NULL shader / compiled / push_size guards. */
   CHECK(!agx_nir_lower_sysvals(NULL, MESA_SHADER_FRAGMENT, true,
                                AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   CHECK(!agx_nir_layout_uniforms(NULL, &compiled, &push_size, 0, true));

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "null and invalid stage");
   nir_def *sz = nir_get_ubo_size(&b, 32, nir_imm_int(&b, 0));
   nir_store_output(&b, nir_replicate(&b, sz, 4), nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   /* NULL compiled must fail closed; NULL push_size is allowed. */
   CHECK(!agx_nir_layout_uniforms(b.shader, NULL, &push_size, 0, true));

   /* Negative signed enum MESA_SHADER_NONE (-1) and non-Gallium stages
    * (>= MESA_SHADER_TASK) must be rejected instead of aliasing
    * AGX_SYSVAL_TABLE_GRID or writing past AGX_NUM_SYSVAL_TABLES. */
   CHECK(!agx_nir_lower_sysvals(b.shader, MESA_SHADER_NONE, true,
                                AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   CHECK(!agx_nir_lower_sysvals(b.shader, MESA_SHADER_TASK, true,
                                AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   CHECK(!agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true, 16));
   CHECK(b.shader->info.stage == MESA_SHADER_FRAGMENT);

   /* Valid lowering + layout with push_size == NULL must succeed cleanly. */
   CHECK(agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                               AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   CHECK(agx_nir_layout_uniforms(b.shader, &compiled, NULL, 0, true));
   nir_validate_shader(b.shader, "null push_size layout");
   ralloc_free(b.shader);
}

static void
check_sysval_ssbo_offset(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "ssbo address offsets");

   nir_def *dyn_off = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                     .io_semantics.location = VARYING_SLOT_VAR0,
                                     .io_semantics.num_slots = 1);
   nir_def *a_const =
      nir_load_ssbo_address(&b, 1, 64, nir_imm_int(&b, 0), nir_imm_int(&b, 16));
   nir_def *a_dyn =
      nir_load_ssbo_address(&b, 1, 64, nir_imm_int(&b, 1), dyn_off);
   nir_def *sum = nir_iadd(&b, a_const, a_dyn);
   nir_store_output(&b, nir_replicate(&b, nir_u2u32(&b, sum), 4),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                               AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   nir_validate_shader(b.shader, "ssbo offsets lowered");

   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
   unsigned push_size = 0;
   CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
   nir_validate_shader(b.shader, "ssbo offsets laid out");

   /* Verify the constant offset 16 was added to the SSBO base address. */
   bool saw_add16 = false;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op == nir_op_iadd && alu->def.bit_size == 64) {
               for (unsigned s = 0; s < 2; ++s) {
                  if (nir_src_is_const(alu->src[s].src) &&
                      nir_src_as_uint(alu->src[s].src) == 16)
                     saw_add16 = true;
               }
            }
         }
      }
   }
   CHECK(saw_add16);
   ralloc_free(b.shader);
}

static void
check_sysval_index_wrap_trunc(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "index wrap and 64-bit trunc");

   /* Case A: sampler_index=4 + offset=0xffffffffu wraps to 3 in 32-bit iadd;
    * saturating addition must clamp to lod_bias[PIPE_MAX_SAMPLERS - 1]. */
   nir_tex_instr *wrap_q = emit_lod_bias_query(
      &b, 4, true, nir_tex_src_sampler_offset, nir_imm_int(&b, 0xffffffffu));

   /* Case B: 64-bit sampler_offset 0x100000000ULL must not truncate to 0. */
   nir_tex_instr *trunc_q = emit_lod_bias_query(
      &b, 0, true, nir_tex_src_sampler_offset,
      nir_imm_int64(&b, UINT64_C(1) << 32));

   /* Case C: 64-bit dynamic UBO index must be clamped before narrowing to u32,
    * so a runtime value >= 2^32 clamps to PIPE_MAX_CONSTANT_BUFFERS - 1. */
   nir_def *dyn_lo = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0),
                                    .io_semantics.location = VARYING_SLOT_VAR0,
                                    .io_semantics.num_slots = 1);
   nir_def *dyn64 = nir_ior_imm(&b, nir_u2u64(&b, dyn_lo), UINT64_C(1) << 32);
   nir_def *ubo_sz = nir_get_ubo_size(&b, 32, dyn64);

   nir_def *sum = nir_iadd(&b, nir_u2u32(&b, &wrap_q->def),
                           nir_iadd(&b, nir_u2u32(&b, &trunc_q->def), ubo_sz));
   nir_store_output(&b, nir_replicate(&b, sum, 4), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   CHECK(agx_nir_lower_sysvals(b.shader, MESA_SHADER_FRAGMENT, true,
                               AGX_GALLIUM_DESCRIPTOR_AGX3_SIZE));
   nir_opt_constant_folding(b.shader);
   nir_validate_shader(b.shader, "index wrap and 64-bit trunc");

   struct agx_stage_uniforms *s = NULL;
   const unsigned max_bias_off =
      (uintptr_t)&s->lod_bias[PIPE_MAX_SAMPLERS - 1];
   unsigned max_bias_loads = 0;
   bool saw_64bit_umin = false;

   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_sysval_agx &&
                   nir_intrinsic_desc_set(intr) == AGX_SYSVAL_TABLE_FS &&
                   nir_intrinsic_binding(intr) == max_bias_off)
                  max_bias_loads++;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_umin && alu->def.bit_size == 64 &&
                   nir_src_is_const(alu->src[1].src) &&
                   nir_src_as_uint(alu->src[1].src) ==
                      PIPE_MAX_CONSTANT_BUFFERS - 1)
                  saw_64bit_umin = true;
            }
         }
      }
   }
   CHECK(max_bias_loads == 2);
   CHECK(saw_64bit_umin);
   ralloc_free(b.shader);
}

static void
check_sysval_cross_range_load(void)
{
   /* Case A: 30 consecutive 32-bit loads (halfs 0..60) followed by a vec4
    * 32-bit load (halfs 60..68). Splitting at the 64-half cap must break
    * before half 60 so the 8-half load lies completely within one push range. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cross-64-half vec4 sysval");

      nir_def *acc = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 30; ++i) {
         nir_def *v = nir_load_sysval_agx(&b, 1, 32,
                                          .desc_set = AGX_SYSVAL_TABLE_CS,
                                          .binding = i * 4);
         acc = nir_iadd(&b, acc, v);
      }
      nir_def *v4 = nir_load_sysval_agx(&b, 4, 32,
                                        .desc_set = AGX_SYSVAL_TABLE_CS,
                                        .binding = 30 * 4);
      acc = nir_iadd(&b, acc, nir_channel(&b, v4, 3));
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      nir_validate_shader(b.shader, "cross-64-half vec4 sysval");

      bool saw_vec4_preamble = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_preamble)
                  continue;
               const unsigned base = nir_intrinsic_base(intr);
               const unsigned len_halfs =
                  intr->def.num_components * (intr->def.bit_size / 16);
               bool covered = false;
               for (unsigned i = 0; i < compiled.push_range_count; ++i) {
                  const struct agx_push_range *r = &compiled.push[i];
                  if (r->uniform <= base &&
                      base + len_halfs <= r->uniform + r->length) {
                     covered = true;
                     break;
                  }
               }
               CHECK(covered);
               if (intr->def.num_components == 4 && intr->def.bit_size == 32)
                  saw_vec4_preamble = true;
            }
         }
      }
      CHECK(saw_vec4_preamble);
      ralloc_free(b.shader);
   }

   /* Case B: In a fragment shader, a wider 8-half sysval load at offset 0 of
    * AGX_SYSVAL_TABLE_FS overlaps the 4-half ABI pre-pushed range at
    * AGX_ABI_FUNI_EMRT_HEAP. find_push_range_containing() must skip the
    * 4-half prefix and pick a range covering all 8 halfs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "fs prefix range overlap");

      nir_def *v4 = nir_load_sysval_agx(&b, 4, 32,
                                        .desc_set = AGX_SYSVAL_TABLE_FS,
                                        .binding = 0);
      nir_store_output(&b, v4, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      nir_validate_shader(b.shader, "fs prefix range overlap");

      bool saw_vec4 = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_preamble)
                  continue;
               const unsigned base = nir_intrinsic_base(intr);
               const unsigned len_halfs =
                  intr->def.num_components * (intr->def.bit_size / 16);
               bool covered = false;
               for (unsigned i = 0; i < compiled.push_range_count; ++i) {
                  const struct agx_push_range *r = &compiled.push[i];
                  if (r->table == AGX_SYSVAL_TABLE_FS && r->offset == 0 &&
                      r->uniform <= base &&
                      base + len_halfs <= r->uniform + r->length) {
                     covered = true;
                     break;
                  }
               }
               CHECK(covered);
               saw_vec4 = true;
            }
         }
      }
      CHECK(saw_vec4);
      ralloc_free(b.shader);
   }
}

static void
check_sysval_mixed_elem_and_invalid(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "mixed element sizes and invalid");

   /* Overlapping 32-bit (2-half) and 64-bit (4-half) sysvals at offset 0/4. */
   nir_def *u32_0 = nir_load_sysval_agx(&b, 2, 32,
                                        .desc_set = AGX_SYSVAL_TABLE_CS,
                                        .binding = 0);
   nir_def *u64_4 = nir_load_sysval_agx(&b, 1, 64,
                                        .desc_set = AGX_SYSVAL_TABLE_CS,
                                        .binding = 4);
   /* Invalid sysval shapes (8-bit, odd byte offset, OOB desc_set) must be
    * ignored cleanly instead of aborting. */
   nir_def *bad8 = nir_load_sysval_agx(&b, 1, 8,
                                       .desc_set = AGX_SYSVAL_TABLE_CS,
                                       .binding = 16);
   nir_def *odd = nir_load_sysval_agx(&b, 1, 16,
                                      .desc_set = AGX_SYSVAL_TABLE_CS,
                                      .binding = 3);
   nir_def *oob = nir_load_sysval_agx(&b, 1, 32,
                                      .desc_set = AGX_NUM_SYSVAL_TABLES,
                                      .binding = 0);

   nir_def *acc = nir_iadd(&b, nir_channel(&b, u32_0, 0),
                           nir_iadd(&b, nir_u2u32(&b, u64_4),
                                    nir_iadd(&b, nir_u2u32(&b, bad8),
                                             nir_iadd(&b, nir_u2u32(&b, odd),
                                                      oob))));
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x1000));

   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
   unsigned push_size = 0;
   CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
   nir_validate_shader(b.shader, "mixed element sizes and invalid");

   /* Both valid overlapping loads must be lowered to load_preamble inside a
    * single covering range. */
   unsigned lowered = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_preamble)
               continue;
            const unsigned base = nir_intrinsic_base(intr);
            const unsigned len_halfs =
               intr->def.num_components * (intr->def.bit_size / 16);
            bool covered = false;
            for (unsigned i = 0; i < compiled.push_range_count; ++i) {
               const struct agx_push_range *r = &compiled.push[i];
               if (r->uniform <= base &&
                   base + len_halfs <= r->uniform + r->length) {
                  covered = true;
                  break;
               }
            }
            CHECK(covered);
            lowered++;
         }
      }
   }
   CHECK(lowered == 2);
   ralloc_free(b.shader);
}

static void
check_sysval_orphan_bindless(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "orphan bindless sysval");

   /* A bindless-flagged load_sysval_agx at the end of a block has
    * nir_instr_next() == NULL and must not crash. */
   nir_load_sysval_agx(&b, 1, 64, .desc_set = AGX_SYSVAL_TABLE_CS, .binding = 0,
                       .flags = ~0u);

   struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
   unsigned push_size = 0;
   CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
   nir_validate_shader(b.shader, "orphan bindless sysval");
   ralloc_free(b.shader);
}

static void
check_sysval_push_cap(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "push range cap");

   nir_def *v = nir_load_sysval_agx(&b, 1, 32,
                                    .desc_set = AGX_SYSVAL_TABLE_FS,
                                    .binding = 16);
   nir_store_output(&b, nir_replicate(&b, v, 4), nir_imm_int(&b, 0), .base = 0,
                    .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);

   struct agx_compiled_shader compiled = {
      .stage = MESA_SHADER_FRAGMENT,
      .push_range_count = AGX_MAX_PUSH_RANGES,
   };
   unsigned push_size = 0;
   CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
   CHECK(compiled.push_range_count == AGX_MAX_PUSH_RANGES);
   nir_validate_shader(b.shader, "push range cap");
   ralloc_free(b.shader);
}

static void
check_sysval_mixed_64_align_and_straddle(void)
{
   /* Case 1: 4x16-bit load at byte 4 overlapping an 8-byte-aligned 64-bit load
    * at byte 8 must assign the 64-bit load a 4-half-aligned uniform base so
    * agx_pack_memory_base() ((base & 3) == 0) is preserved.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sysval_mixed_64_align");
      nir_def *v16 = nir_load_sysval_agx(&b, 4, 16,
                                         .desc_set = AGX_SYSVAL_TABLE_FS,
                                         .binding = 4);
      nir_def *v64 = nir_load_sysval_agx(&b, 1, 64,
                                         .desc_set = AGX_SYSVAL_TABLE_FS,
                                         .binding = 8);
      nir_def *lo = nir_unpack_64_2x32_split_x(&b, v64);
      nir_def *sum = nir_iadd(&b, nir_u2u32(&b, nir_channel(&b, v16, 0)), lo);
      nir_store_output(&b, nir_replicate(&b, sum, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));

      unsigned sysvals_left = 0, preambles_64 = 0, preambles_16 = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx) {
               sysvals_left++;
            } else if (intr->intrinsic == nir_intrinsic_load_preamble) {
               if (intr->def.bit_size == 64) {
                  CHECK((nir_intrinsic_base(intr) & 3u) == 0);
                  preambles_64++;
               } else if (intr->def.bit_size == 16) {
                  preambles_16++;
               }
            }
         }
      }
      CHECK(sysvals_left == 0 && preambles_64 == 1 && preambles_16 == 1);
      nir_validate_shader(b.shader, "mixed 64-bit alignment");
      ralloc_free(b.shader);
   }

   /* Case 2: Overlapping loads straddling the 64-half range cap:
    * 28 scalar 32-bit loads at halfs [0, 56), vec4 32-bit at [56, 64), and
    * overlapping vec4 32-bit at [60, 68). All loads must be lowered to
    * load_preamble with zero unlowered load_sysval_agx and every push range
    * length <= 64.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "sysval_straddle_64");
      nir_def *acc = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < 28; ++i) {
         nir_def *s = nir_load_sysval_agx(&b, 1, 32,
                                          .desc_set = AGX_SYSVAL_TABLE_FS,
                                          .binding = i * 4);
         acc = nir_iadd(&b, acc, s);
      }
      nir_def *x = nir_load_sysval_agx(&b, 4, 32,
                                       .desc_set = AGX_SYSVAL_TABLE_FS,
                                       .binding = 56 * 2);
      nir_def *y = nir_load_sysval_agx(&b, 4, 32,
                                       .desc_set = AGX_SYSVAL_TABLE_FS,
                                       .binding = 60 * 2);
      acc = nir_iadd(&b, acc, nir_channel(&b, x, 0));
      acc = nir_iadd(&b, acc, nir_channel(&b, y, 3));
      nir_store_output(&b, nir_replicate(&b, acc, 4), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_FRAGMENT};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));

      unsigned sysvals_left = 0, preambles = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_sysval_agx)
               sysvals_left++;
            else if (intr->intrinsic == nir_intrinsic_load_preamble)
               preambles++;
         }
      }
      CHECK(sysvals_left == 0 && preambles == 30);
      for (unsigned i = 0; i < compiled.push_range_count; ++i)
         CHECK(compiled.push[i].length > 0 && compiled.push[i].length <= 64);
      nir_validate_shader(b.shader, "straddle 64-half cap");
      ralloc_free(b.shader);
   }
}

static void
check_sysval_table_bounds_and_64_align(void)
{
   /* Case 1: OOB loads against PARAMS (8B), GRID (12B), and ROOT
    * (sizeof(struct agx_draw_uniforms)) must be rejected instead of emitting
    * OOB push ranges, while exact-boundary loads still lower cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_table_bounds");

      nir_def *ok_params = nir_load_sysval_agx(&b, 1, 32,
                                               .desc_set = AGX_SYSVAL_TABLE_PARAMS,
                                               .binding = 4);
      nir_def *bad_params = nir_load_sysval_agx(&b, 1, 32,
                                                .desc_set = AGX_SYSVAL_TABLE_PARAMS,
                                                .binding = 8);
      nir_def *ok_grid = nir_load_sysval_agx(&b, 1, 32,
                                             .desc_set = AGX_SYSVAL_TABLE_GRID,
                                             .binding = 8);
      nir_def *bad_grid = nir_load_sysval_agx(&b, 1, 32,
                                              .desc_set = AGX_SYSVAL_TABLE_GRID,
                                              .binding = 12);
      nir_def *ok_root = nir_load_sysval_agx(
         &b, 1, 32, .desc_set = AGX_SYSVAL_TABLE_ROOT,
         .binding = sizeof(struct agx_draw_uniforms) - 4);
      nir_def *bad_root = nir_load_sysval_agx(
         &b, 1, 32, .desc_set = AGX_SYSVAL_TABLE_ROOT,
         .binding = sizeof(struct agx_draw_uniforms));

      nir_def *sum = nir_iadd(&b, ok_params, bad_params);
      sum = nir_iadd(&b, sum, ok_grid);
      sum = nir_iadd(&b, sum, bad_grid);
      sum = nir_iadd(&b, sum, ok_root);
      sum = nir_iadd(&b, sum, bad_root);
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      nir_validate_shader(b.shader, "sysval_table_bounds");

      for (unsigned i = 0; i < compiled.push_range_count; ++i) {
         const struct agx_push_range *r = &compiled.push[i];
         size_t limit = sizeof(struct agx_stage_uniforms);
         if (r->table == AGX_SYSVAL_TABLE_PARAMS)
            limit = 2 * sizeof(uint32_t);
         else if (r->table == AGX_SYSVAL_TABLE_GRID)
            limit = 3 * sizeof(uint32_t);
         else if (r->table == AGX_SYSVAL_TABLE_ROOT)
            limit = sizeof(struct agx_draw_uniforms);
         CHECK((size_t)r->offset + (size_t)r->length * 2 <= limit);
      }

      unsigned preambles = 0, sysvals = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble)
               preambles++;
            else if (intr->intrinsic == nir_intrinsic_load_sysval_agx)
               sysvals++;
         }
      }
      CHECK(preambles == 3 && sysvals == 3);
      ralloc_free(b.shader);
   }

   /* Case 2: A 16x64-bit (64-half) load at 4-byte-aligned offset 4 (half 2)
    * widens to aligned_start=0 under 8-byte alignment (span 66 halfs > 64).
    * record_loads() must reject it cleanly instead of emitting split ranges
    * that leave it unlowered. An 8-byte-aligned 16x64-bit load at offset 8
    * (half 4) must still succeed in one 64-half range. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_64_align_overflow");
      nir_def *bad64 = nir_load_sysval_agx(&b, 16, 64,
                                           .desc_set = AGX_SYSVAL_TABLE_CS,
                                           .binding = 4);
      nir_store_global(&b, nir_channel(&b, bad64, 0), nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      CHECK(compiled.push_range_count == 0);
      ralloc_free(b.shader);
   }

   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_64_align_valid");
      nir_def *ok64 = nir_load_sysval_agx(&b, 16, 64,
                                          .desc_set = AGX_SYSVAL_TABLE_CS,
                                          .binding = 8);
      nir_store_global(&b, nir_channel(&b, ok64, 15), nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      CHECK(compiled.push_range_count == 1);
      CHECK(compiled.push[0].offset == 8 && compiled.push[0].length == 64);

      unsigned preambles = 0, sysvals = 0;
      nir_foreach_block(block, b.impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_preamble)
               preambles++;
            else if (intr->intrinsic == nir_intrinsic_load_sysval_agx)
               sysvals++;
         }
      }
      CHECK(preambles == 1 && sysvals == 0);
      ralloc_free(b.shader);
   }
}

static void
check_sysval_uniform_overflow_and_aliasing(void)
{
   /* Case 1: uniform_base >= 65536 or near UINT_MAX must not wrap/truncate
    * into uint16_t push->uniform or exceed AGX_MAX_PUSH_RANGES (512). */
   const unsigned bad_bases[] = {
      AGX_MAX_PUSH_RANGES - 2,
      AGX_MAX_PUSH_RANGES,
      65536u,
      UINT32_MAX - 1u,
   };
   for (unsigned k = 0; k < ARRAY_SIZE(bad_bases); ++k) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_uniform_overflow");
      nir_def *v = nir_load_sysval_agx(&b, 1, 64,
                                       .desc_set = AGX_SYSVAL_TABLE_CS,
                                       .binding = 0);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0xdeadbeefu;
      const bool ok = agx_nir_layout_uniforms(b.shader, &compiled, &push_size,
                                              bad_bases[k], true);
      for (unsigned i = 0; i < compiled.push_range_count; ++i) {
         CHECK((uint32_t)compiled.push[i].uniform +
                  (uint32_t)compiled.push[i].length <=
               AGX_MAX_PUSH_RANGES);
      }
      CHECK(compiled.push_range_count == 0);
      if (!ok)
         CHECK(push_size == 0xdeadbeefu);
      ralloc_free(b.shader);
   }

   /* Vertex shader with oversized uniform_base must also fail closed without
    * truncating ABI uniform offsets to uint16_t. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "sysval_vs_uniform_overflow");
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                       .base = 0, .write_mask = 0xf,
                       .io_semantics.location = VARYING_SLOT_POS);

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_VERTEX};
      unsigned push_size = 0x12345678u;
      CHECK(!agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 65536u,
                                     true));
      CHECK(compiled.push_range_count == 0);
      CHECK(push_size == 0x12345678u);
      ralloc_free(b.shader);
   }

   /* Positive control: exact top of 512-half uniform file (base=508, len=4)
    * succeeds and lowers cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_uniform_exact_512");
      nir_def *v = nir_load_sysval_agx(&b, 1, 64,
                                       .desc_set = AGX_SYSVAL_TABLE_CS,
                                       .binding = 0);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {.stage = MESA_SHADER_COMPUTE};
      unsigned push_size = 0;
      CHECK(agx_nir_layout_uniforms(b.shader, &compiled, &push_size,
                                    AGX_MAX_PUSH_RANGES - 4, true));
      CHECK(compiled.push_range_count == 1);
      CHECK(compiled.push[0].uniform == AGX_MAX_PUSH_RANGES - 4);
      CHECK(compiled.push[0].length == 4);
      CHECK(push_size == AGX_MAX_PUSH_RANGES);
      ralloc_free(b.shader);
   }

   /* Case 2: Pre-populated OOB compiled->push_range_count > ARRAY_SIZE(push)
    * must fail closed without OOB reads in find_push_range_containing(). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_oob_push_count");
      nir_def *v = nir_load_sysval_agx(&b, 1, 32,
                                       .desc_set = AGX_SYSVAL_TABLE_CS,
                                       .binding = 0);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x1000));

      struct agx_compiled_shader compiled = {
         .stage = MESA_SHADER_COMPUTE,
         .push_range_count = AGX_MAX_PUSH_RANGES + 4,
      };
      unsigned push_size = 0xfeedfaceu;
      CHECK(!agx_nir_layout_uniforms(b.shader, &compiled, &push_size, 0, true));
      CHECK(push_size == 0xfeedfaceu);
      ralloc_free(b.shader);
   }

   /* Case 3: push_size aliasing compiled must fail closed without clobbering
    * compiled. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sysval_push_size_alias");
      nir_def *v = nir_load_sysval_agx(&b, 1, 32,
                                       .desc_set = AGX_SYSVAL_TABLE_CS,
                                       .binding = 0);
      nir_store_global(&b, v, nir_imm_int64(&b, 0x1000));

      union {
         struct agx_compiled_shader compiled;
         unsigned aliased_push_size;
      } u;
      memset(&u, 0, sizeof(u));
      u.compiled.stage = MESA_SHADER_COMPUTE;
      u.aliased_push_size = 0x5a5a5a5au;
      const struct agx_compiled_shader before = u.compiled;

      CHECK(!agx_nir_layout_uniforms(b.shader, &u.compiled,
                                     &u.aliased_push_size, 0, true));
      CHECK(memcmp(&u.compiled, &before, sizeof(before)) == 0);
      ralloc_free(b.shader);
   }
}

int
main(int argc, char **argv)
{
   bool nir_only = argc > 1 && strcmp(argv[1], "--nir-only") == 0;
   const char *single = (argc > 1 && !nir_only) ? argv[1] : NULL;

   glsl_type_singleton_init_or_ref();
   if (single) {
      if (strcmp(single, "--check-dynamic-agx2") == 0) {
         check_dynamic_lod_bias_sysvals_agx2();
      } else if (strcmp(single, "--check-dynamic-agx3") == 0) {
         check_dynamic_lod_bias_sysvals_agx3();
      } else if (strcmp(single, "--check-oob-clamp") == 0) {
         check_oob_sampler_sysval_clamp();
      } else if (strcmp(single, "--check-sysval-odd-64") == 0) {
         check_sysval_odd_64();
      } else if (strcmp(single, "--check-sysval-root-tail") == 0) {
         check_sysval_root_tail();
      } else if (strcmp(single, "--check-sysval-vbo-split") == 0) {
         check_sysval_vbo_split();
      } else if (strcmp(single, "--check-sysval-oob-indices") == 0) {
         check_sysval_oob_indices();
      } else if (strcmp(single, "--check-sysval-null-and-stage") == 0) {
         check_sysval_null_and_stage();
      } else if (strcmp(single, "--check-sysval-ssbo-offset") == 0) {
         check_sysval_ssbo_offset();
      } else if (strcmp(single, "--check-sysval-index-wrap-trunc") == 0) {
         check_sysval_index_wrap_trunc();
      } else if (strcmp(single, "--check-sysval-cross-range-load") == 0) {
         check_sysval_cross_range_load();
      } else if (strcmp(single, "--check-sysval-mixed-elem-and-invalid") == 0) {
         check_sysval_mixed_elem_and_invalid();
      } else if (strcmp(single, "--check-sysval-orphan-bindless") == 0) {
         check_sysval_orphan_bindless();
      } else if (strcmp(single, "--check-sysval-push-cap") == 0) {
         check_sysval_push_cap();
      } else if (strcmp(single, "--check-sysval-mixed-64-align-and-straddle") == 0) {
         check_sysval_mixed_64_align_and_straddle();
      } else if (strcmp(single, "--check-sysval-table-bounds-and-64-align") == 0) {
         check_sysval_table_bounds_and_64_align();
      } else if (strcmp(single, "--check-sysval-uniform-overflow-and-aliasing") == 0) {
         check_sysval_uniform_overflow_and_aliasing();
      } else {
         fprintf(stderr, "unknown option: %s\n", single);
         return 2;
      }
      glsl_type_singleton_decref();
      return 0;
   }

   check_direct_and_nondirect_pair();
   check_post_binding_lowering(false);
   check_post_binding_lowering(true);
   check_dynamic_lod_bias_sysvals_agx2();
   check_dynamic_lod_bias_sysvals_agx3();
   check_oob_sampler_sysval_clamp();
   check_sysval_odd_64();
   check_sysval_root_tail();
   check_sysval_vbo_split();
   check_sysval_oob_indices();
   check_sysval_null_and_stage();
   check_sysval_ssbo_offset();
   check_sysval_index_wrap_trunc();
   check_sysval_cross_range_load();
   check_sysval_mixed_elem_and_invalid();
   check_sysval_orphan_bindless();
   check_sysval_push_cap();
   check_sysval_mixed_64_align_and_straddle();
   check_sysval_table_bounds_and_64_align();
   check_sysval_uniform_overflow_and_aliasing();

   if (nir_only) {
      glsl_type_singleton_decref();
      printf("nir: zero lod bias ok\n");
      return 0;
   }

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

   check_rebind_and_draw(screen);

   screen->destroy(screen);
   glsl_type_singleton_decref();
   printf("%s: zero lod bias ok\n", chip);
   return 0;
}
