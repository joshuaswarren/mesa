/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_nir_forward_image_stores.h"
#include "nir_builder.h"
#include "compiler/glsl_types.h"
#include <stdio.h>
#include <string.h>

enum event { NONE, ALIAS_STORE, IMAGE_BARRIER, SHARED_BARRIER, ATOMIC, VOLATILE,
             ROBUST_ALIAS_STORE, ROBUST_ALIAS_OOB, ROBUST_ATOMIC_OOB, INDEPENDENT_STORE,
             VOLATILE_STORE };

static bool
check(enum event event, bool expect_forwarded)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                 "image-store-forward");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   nir_variable *a = nir_variable_create(b.shader, nir_var_image, type, "a");
   nir_variable *alias = nir_variable_create(b.shader, nir_var_image, type, "alias");
   if (event == INDEPENDENT_STORE) {
      a->data.access = ACCESS_RESTRICT;
      alias->data.access = ACCESS_RESTRICT;
   }
   a->data.binding = 0;
   alias->data.binding = 1;
   nir_def *da = &nir_build_deref_var(&b, a)->def;
   nir_def *db = &nir_build_deref_var(&b, alias)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, da, coord, zero, nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                        .image_dim = GLSL_SAMPLER_DIM_2D,
                        .format = PIPE_FORMAT_R32_SINT, .src_type = nir_type_int32,
                        .access = event == VOLATILE_STORE ? ACCESS_VOLATILE : 0);
   nir_def *other_coord = (event == ROBUST_ALIAS_OOB || event == ROBUST_ATOMIC_OOB)
      ? nir_imm_ivec4(&b, -1, 0, 0, 0) : coord;
   if (event == ALIAS_STORE || event == ROBUST_ALIAS_STORE || event == ROBUST_ALIAS_OOB || event == INDEPENDENT_STORE)
      nir_image_deref_store(&b, db, other_coord, zero, nir_imm_ivec4(&b, 7, 0, 0, 0), zero,
                           .image_dim = GLSL_SAMPLER_DIM_2D,
                           .format = PIPE_FORMAT_R32_SINT, .src_type = nir_type_int32);
   if (event == IMAGE_BARRIER || event == SHARED_BARRIER)
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = event == IMAGE_BARRIER ? nir_var_image : nir_var_mem_shared);
   if (event == ATOMIC || event == ROBUST_ATOMIC_OOB)
      nir_image_deref_atomic(&b, 32, db, other_coord, zero, nir_imm_int(&b, 7),
                             .image_dim = GLSL_SAMPLER_DIM_2D,
                             .format = PIPE_FORMAT_R32_SINT,
                             .atomic_op = nir_atomic_op_iadd);
   /* The alias overwrite tests publish the write through the second
    * binding before reading through the first one. */
   if (event == ALIAS_STORE || event == ROBUST_ALIAS_STORE || event == ATOMIC)
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_image);
   nir_def *value = nir_image_deref_load(&b, 4, 32, da, coord, zero, zero,
                                        .image_dim = GLSL_SAMPLER_DIM_2D,
                                        .format = PIPE_FORMAT_R32_SINT,
                                        .dest_type = nir_type_int32,
                                        .access = event == VOLATILE ? ACCESS_VOLATILE : 0);
   nir_intrinsic_instr *out = nir_store_ssbo(&b, value, zero, zero,
                                            .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before image forwarding");
   hk_nir_forward_image_stores(b.shader, event == ROBUST_ALIAS_STORE ||
                                event == ROBUST_ALIAS_OOB || event == ROBUST_ATOMIC_OOB);
   /* Resolve the fixture's image dimensions so the test checks the value
    * selected by robust in/out-of-bounds writes, not a particular IR shape. */
   nir_foreach_function_impl(impl, b.shader) {
      nir_builder sizes = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_image_deref_size) {
               sizes.cursor = nir_after_instr(instr);
               nir_def_rewrite_uses(&intr->def, nir_imm_ivec2(&sizes, 4, 4));
               nir_instr_remove(instr);
            }
         }
      }
   }
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_validate_shader(b.shader, "after image forwarding");
   bool forwarded = nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
   bool ok = forwarded == expect_forwarded;
   if (event == VOLATILE_STORE) {
      bool kept = false;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               kept |= intr->intrinsic == nir_intrinsic_image_deref_store &&
                       (nir_intrinsic_access(intr) & ACCESS_VOLATILE);
            }
         }
      }
      ok &= kept;
   }
   printf("%s event=%u forwarded=%u expected=%u\n", ok ? "PASS" : "FAIL", event,
          forwarded, expect_forwarded);
   ralloc_free(b.shader);
   return ok;
}

static void
fold_shader(nir_shader *shader)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, shader, nir_opt_constant_folding);
      NIR_PASS(progress, shader, nir_opt_algebraic);
      NIR_PASS(progress, shader, nir_opt_dce);
   } while (progress);
}

static void
replace_image_sizes(nir_shader *shader, unsigned comps, const int dims[4])
{
   nir_foreach_function_impl(impl, shader) {
      nir_builder sizes = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_image_deref_size) {
               if (intr->def.num_components != comps)
                  continue;
               sizes.cursor = nir_after_instr(instr);
               nir_const_value vals[4] = {0};
               for (unsigned i = 0; i < comps; ++i)
                  vals[i].i32 = dims[i];
               nir_def *c = nir_build_imm(&sizes, comps, 32, vals);
               nir_def_rewrite_uses(&intr->def, c);
               nir_instr_remove(instr);
            }
         }
      }
   }
}

/* Negative control 1: imageCubeArray uses 3 coordinate components (x, y,
 * face_layer), not 4. With robust_images=true the old code emitted a 4-comp
 * image_deref_size and compared a 4-comp coord against a 3-comp size (SIGABRT);
 * with robust_images=false it compared the unused 4th component coord.w. */
static bool
check_cube_array(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   for (unsigned r = 0; r < 2; ++r) {
      const bool robust = r != 0;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cube-array-forward");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_CUBE, true, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "cube");
      img->data.binding = 0;
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *zero = nir_imm_int(&b, 0);
      /* Same (x, y, face_layer) = (1, 2, 11), different unused w component. */
      nir_def *store_coord = nir_imm_ivec4(&b, 1, 2, 11, 100);
      nir_def *load_coord = nir_imm_ivec4(&b, 1, 2, 11, 200);
      nir_image_deref_store(&b, d, store_coord, zero,
                            nir_imm_ivec4(&b, 789, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_CUBE,
                            .image_array = true,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, load_coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_CUBE,
                                          .image_array = true,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before cube-array forward");
      bool progress = hk_nir_forward_image_stores(b.shader, robust);
      nir_validate_shader(b.shader, "after cube-array forward");

      if (robust) {
         const int dims[4] = {4, 4, 2, 0}; /* 2 cubes = 12 faces, face 11 in bounds */
         replace_image_sizes(b.shader, 3, dims);
      }
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cube-array fold");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 789;
      bool case_ok = progress && forwarded;
      printf("%s cube_array robust=%u progress=%u forwarded=%u\n",
             case_ok ? "PASS" : "FAIL", robust, progress, forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Out-of-bounds cube-array face (>= cubes * 6) must not forward under robust. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "cube-array-oob");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_CUBE, true, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "cube");
      img->data.binding = 0;
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *coord = nir_imm_ivec4(&b, 1, 2, 12, 0); /* face 12 >= 2 * 6 */
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 789, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_CUBE,
                            .image_array = true,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_CUBE,
                                          .image_array = true,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      hk_nir_forward_image_stores(b.shader, true);
      const int dims[4] = {4, 4, 2, 0};
      replace_image_sizes(b.shader, 3, dims);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after cube-array oob");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 789;
      bool case_ok = !forwarded;
      printf("%s cube_array_oob forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 2: non-deref src[0] on image_deref_* (nir_src_as_deref == NULL)
 * must fail closed instead of dereferencing NULL / type-confusing the source. */
static bool
check_null_deref(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* Case A: non-deref constant src[0] (value 1 matches nir_deref_type_array
    * at the same struct offset, crashing via UB/type-confusion even at -O2). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "null-deref-const");
      nir_def *not_a_deref = nir_imm_int(&b, 1);
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, not_a_deref, coord, zero,
                            nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, not_a_deref, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before null-deref-const");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      bool case_ok = !progress;
      printf("%s null_deref_const progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Case B: bcsel between two image derefs (valid NIR, nir_src_as_deref == NULL). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "null-deref-bcsel");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *a = nir_variable_create(b.shader, nir_var_image, type, "a");
      nir_variable *c = nir_variable_create(b.shader, nir_var_image, type, "c");
      nir_def *da = &nir_build_deref_var(&b, a)->def;
      nir_def *dc = &nir_build_deref_var(&b, c)->def;
      nir_def *cond = nir_load_local_invocation_index(&b);
      nir_def *sel = nir_bcsel(&b, nir_ieq_imm(&b, cond, 0), da, dc);
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, sel, coord, zero,
                            nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, sel, coord, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before null-deref-bcsel");

      bool progress = hk_nir_forward_image_stores(b.shader, false);
      bool case_ok = !progress;
      printf("%s null_deref_bcsel progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   return ok;
}

/* Negative control 3: 64-bit array deref index must fail closed rather than
 * aborting on 64-bit vs 32-bit bcsel/ieq mismatch. */
static bool
check_index_bitsize(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "index-bitsize");
   const struct glsl_type *elem =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   const struct glsl_type *arr_t = glsl_array_type(elem, 4, 0);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, arr_t, "imgs");
   nir_deref_instr *base = nir_build_deref_var(&b, img);
   base->def.bit_size = 64;
   nir_def *idx64 = nir_imm_int64(&b, 1);
   nir_def *d = &nir_build_deref_array(&b, base, idx64)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 321, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_SINT,
                         .src_type = nir_type_int32);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R32_SINT,
                                       .dest_type = nir_type_int32);
   nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before index-bitsize");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   nir_validate_shader(b.shader, "after index-bitsize");
   bool ok = !progress;
   printf("%s index_bitsize progress=%u\n", ok ? "PASS" : "FAIL", progress);
   ralloc_free(b.shader);
   return ok;
}

/* Negative control 4: 16-bit coord or sample operand must fail closed rather
 * than aborting on bit-size mismatch in nir_bcsel/nir_ieq. */
static bool
check_coord_sample_bitsize(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* 16-bit coord */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "coord-16bit");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord16 = nir_imm_zero(&b, 4, 16);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord16, zero,
                            nir_imm_ivec4(&b, 111, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord16, zero, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after coord-16bit");
      bool case_ok = !progress;
      printf("%s coord_16bit progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* 16-bit sample index on MS image */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "sample-16bit");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_MS, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "ms");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *sample16 = nir_imm_intN_t(&b, 1, 16);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_image_deref_store(&b, d, coord, sample16,
                            nir_imm_ivec4(&b, 222, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_MS,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, sample16, zero,
                                          .image_dim = GLSL_SAMPLER_DIM_MS,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      bool progress = hk_nir_forward_image_stores(b.shader, false);
      nir_validate_shader(b.shader, "after sample-16bit");
      bool case_ok = !progress;
      printf("%s sample_16bit progress=%u\n", case_ok ? "PASS" : "FAIL", progress);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 5: storing at LOD 0 and loading at LOD 1 must NOT forward
 * across different LODs, while matching non-zero LODs still forward. */
static bool
check_lod_mismatch(void)
{
   static const nir_shader_compiler_options options = {0};
   bool ok = true;

   /* Different LODs (store LOD 0, load LOD 1) -> must not forward. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "lod-mismatch");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, one,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      nir_validate_shader(b.shader, "before lod-mismatch");
      hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after lod-mismatch");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool case_ok = !forwarded;
      printf("%s lod_mismatch forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }

   /* Matching non-zero LOD (store LOD 1, load LOD 1) -> forwards 456. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &options, "lod-match");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
      nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
      nir_def *d = &nir_build_deref_var(&b, img)->def;
      nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *one = nir_imm_int(&b, 1);
      nir_image_deref_store(&b, d, coord, zero,
                            nir_imm_ivec4(&b, 456, 0, 0, 0), one,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_SINT,
                            .src_type = nir_type_int32);
      nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, one,
                                          .image_dim = GLSL_SAMPLER_DIM_2D,
                                          .format = PIPE_FORMAT_R32_SINT,
                                          .dest_type = nir_type_int32);
      nir_intrinsic_instr *out =
         nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
      hk_nir_forward_image_stores(b.shader, false);
      fold_shader(b.shader);
      nir_validate_shader(b.shader, "after lod-match");

      bool forwarded =
         nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
      bool case_ok = forwarded;
      printf("%s lod_match forwarded=%u\n", case_ok ? "PASS" : "FAIL", forwarded);
      ok &= case_ok;
      ralloc_free(b.shader);
   }
   return ok;
}

/* Negative control 6: ALU type / format base-type mismatch (e.g. UNORM format
 * with nir_type_uint32) must not forward through float-to-unorm conversion. */
static bool
check_format_type_mismatch(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "format-type-mismatch");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
   nir_def *d = &nir_build_deref_var(&b, img)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 123, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                         .src_type = nir_type_uint32);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                                       .dest_type = nir_type_uint32);
   nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before format-type-mismatch");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   nir_validate_shader(b.shader, "after format-type-mismatch");
   bool ok = !progress;
   printf("%s format_type_mismatch progress=%u\n", ok ? "PASS" : "FAIL", progress);
   ralloc_free(b.shader);
   return ok;
}

/* Negative control 7: image_deref_store_block_agx overwriting the tracked
 * image must disable forwarding so stale pre-overwrite values are not read. */
static bool
check_store_block_agx(void)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &options, "store-block-agx");
   const struct glsl_type *type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_INT);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
   nir_def *d = &nir_build_deref_var(&b, img)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 0, 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_image_deref_store(&b, d, coord, zero,
                         nir_imm_ivec4(&b, 456, 0, 0, 0), zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_SINT,
                         .src_type = nir_type_int32);
   nir_image_deref_store_block_agx(&b, d, zero, nir_imm_ivec2(&b, 0, 0),
                                   .image_dim = GLSL_SAMPLER_DIM_2D,
                                   .format = PIPE_FORMAT_R32_SINT);
   nir_def *val = nir_image_deref_load(&b, 4, 32, d, coord, zero, zero,
                                       .image_dim = GLSL_SAMPLER_DIM_2D,
                                       .format = PIPE_FORMAT_R32_SINT,
                                       .dest_type = nir_type_int32);
   nir_intrinsic_instr *out =
      nir_store_ssbo(&b, val, zero, zero, .align_mul = 4, .write_mask = 0xf);
   nir_validate_shader(b.shader, "before store-block-agx");

   bool progress = hk_nir_forward_image_stores(b.shader, false);
   fold_shader(b.shader);
   nir_validate_shader(b.shader, "after store-block-agx");
   bool forwarded =
      nir_src_is_const(out->src[0]) && nir_src_comp_as_int(out->src[0], 0) == 456;
   bool ok = !progress && !forwarded;
   printf("%s store_block_agx progress=%u forwarded=%u\n",
          ok ? "PASS" : "FAIL", progress, forwarded);
   ralloc_free(b.shader);
   return ok;
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   unsigned failed = 0;

   if (argc > 1) {
      if (!strcmp(argv[1], "--check-cube-array"))
         failed += !check_cube_array();
      else if (!strcmp(argv[1], "--check-null-deref"))
         failed += !check_null_deref();
      else if (!strcmp(argv[1], "--check-index-bitsize"))
         failed += !check_index_bitsize();
      else if (!strcmp(argv[1], "--check-coord-sample-bitsize"))
         failed += !check_coord_sample_bitsize();
      else if (!strcmp(argv[1], "--check-lod-mismatch"))
         failed += !check_lod_mismatch();
      else if (!strcmp(argv[1], "--check-format-type-mismatch"))
         failed += !check_format_type_mismatch();
      else if (!strcmp(argv[1], "--check-store-block-agx"))
         failed += !check_store_block_agx();
      else {
         fprintf(stderr, "unknown check: %s\n", argv[1]);
         failed = 1;
      }
      glsl_type_singleton_decref();
      return failed != 0;
   }

   failed += !check(NONE, true);
   failed += !check(ALIAS_STORE, false);
   failed += !check(IMAGE_BARRIER, false);
   failed += !check(SHARED_BARRIER, true);
   failed += !check(ATOMIC, false);
   failed += !check(VOLATILE, false);
   failed += !check(ROBUST_ALIAS_STORE, false);
   failed += !check(ROBUST_ALIAS_OOB, true);
   failed += !check(ROBUST_ATOMIC_OOB, true);
   failed += !check(INDEPENDENT_STORE, true);
   failed += !check(VOLATILE_STORE, true);
   failed += !check_cube_array();
   failed += !check_null_deref();
   failed += !check_index_bitsize();
   failed += !check_coord_sample_bitsize();
   failed += !check_lod_mismatch();
   failed += !check_format_type_mismatch();
   failed += !check_store_block_agx();
   glsl_type_singleton_decref();
   printf("image-store forwarding: %u failures\n", failed);
   return failed != 0;
}
