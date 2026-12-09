/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "hk_shader.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct store_counts {
   unsigned store_derefs;
   unsigned store_global_vec;
   unsigned store_global_scalar;
   unsigned ifs;
   unsigned usub_sat;
   unsigned uge;
};

static struct store_counts
count_stores(nir_shader *nir)
{
   struct store_counts c = {0};
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            c.ifs++;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_deref)
                  c.store_derefs++;
               else if (in->intrinsic == nir_intrinsic_store_global) {
                  if (in->num_components > 1)
                     c.store_global_vec++;
                  else
                     c.store_global_scalar++;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_usub_sat)
                  c.usub_sat++;
               else if (alu->op == nir_op_uge)
                  c.uge++;
            }
         }
      }
   }
   return c;
}

static nir_def *
make_ssbo_desc(nir_builder *b, unsigned preamble_base)
{
   nir_def *base_lo = nir_load_preamble(b, 1, 32, .base = preamble_base);
   nir_def *base_hi = nir_load_preamble(b, 1, 32, .base = preamble_base + 2);
   nir_def *bound = nir_load_preamble(b, 1, 32, .base = preamble_base + 4);
   return nir_vec4(b, base_lo, base_hi, bound, nir_imm_int(b, 0));
}

static bool
compile_agx3(nir_shader *nir, enum agx_isa_encoding enc, enum agx_chip chip)
{
   nir_shader *clone = nir_shader_clone(NULL, nir);
   agx_preprocess_nir(clone);
   struct agx_shader_key key = {
      .dev =
         {
            .encoding = enc,
            .chip = chip,
         },
      .reserved_preamble = 32,
   };
   struct agx_shader_part part = {0};
   bool ok = agx_compile_shader_nir(clone, &key, &part);
   free(part.binary);
   ralloc_free(clone);
   return ok;
}

static void
test_null_only_vec4_and_scalar_merge(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "null_only_ssbo_stores");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *d0 = nir_build_deref_array(&b, root, tid);
   nir_deref_instr *d1 =
      nir_build_deref_array(&b, root, nir_iadd_imm(&b, tid, 1));
   nir_def *val = nir_vec4(&b, tid, nir_iadd_imm(&b, tid, 1),
                           nir_iadd_imm(&b, tid, 2), nir_iadd_imm(&b, tid, 3));
   nir_store_deref(&b, d0, val, 0xf);
   nir_store_deref(&b, d1, val, 0x1);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after null_only lower");

   /* Preprocessing + nir_opt_if_merge (as run by agx_optimize_nir) merges both
    * identical `if (bound != 0)` guards into one single uniform branch. */
   agx_preprocess_nir(b.shader);
   NIR_PASS(_, b.shader, nir_opt_if_merge);

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 1);
   CHECK(c.ifs == 1);
   CHECK(c.usub_sat == 0);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);
}

static void
test_robust2_vec4_fast_path_and_partial_tail(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec4_ssbo_store");
   nir_def *desc = make_ssbo_desc(&b, 0);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
   nir_def *val = nir_vec4(&b, tid, nir_iadd_imm(&b, tid, 1),
                           nir_iadd_imm(&b, tid, 2), nir_iadd_imm(&b, tid, 3));
   nir_store_deref(&b, elem, val, 0xf);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   nir_validate_shader(b.shader, "after robust2 vec4 lower");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.store_global_scalar == 3);
   CHECK(c.ifs == 4);
   CHECK(c.usub_sat == 4);

   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
   CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
   ralloc_free(b.shader);
}

static void
test_robust2_vec2_f16_and_vec4_u8(void)
{
   /* vec2 16-bit */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec2_f16_store");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_UINT16, 2);
      const struct glsl_type *arr_type = glsl_array_type(vec2_type, 0, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
      nir_def *t16 = nir_u2u16(&b, tid);
      nir_store_deref(&b, elem, nir_vec2(&b, t16, nir_iadd_imm(&b, t16, 1)),
                      0x3);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "after vec2 f16");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_derefs == 0);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 1);
      CHECK(c.ifs == 2);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }

   /* vec4 8-bit */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_vec4_u8_store");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

      const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT8, 4);
      const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 4);
      nir_deref_instr *root =
         nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
      nir_deref_instr *elem = nir_build_deref_array(&b, root, tid);
      nir_def *t8 = nir_u2u8(&b, tid);
      nir_store_deref(
         &b, elem,
         nir_vec4(&b, t8, nir_iadd_imm(&b, t8, 1), nir_iadd_imm(&b, t8, 2),
                  nir_iadd_imm(&b, t8, 3)),
         0xf);

      CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
         b.shader,
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         nir_address_format_64bit_bounded_global));
      nir_validate_shader(b.shader, "after vec4 u8");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_derefs == 0);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      /* j=0 uses offset < bound (bytes == 1, no usub_sat), j=1,2,total use usub_sat. */
      CHECK(c.usub_sat == 3);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16S));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }
}

static void
test_robust2_const_offset_and_overflow(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "robust2_const_offset");
   nir_def *desc = make_ssbo_desc(&b, 0);
   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *e0 = nir_build_deref_array_imm(&b, root, 1);
   nir_store_deref(&b, e0, nir_imm_ivec4(&b, 1, 2, 3, 4), 0xf);

   CHECK(hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after const offset");

   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 0);
   CHECK(c.store_global_vec == 1);
   CHECK(c.usub_sat == 0);
   CHECK(c.uge == 4);
   ralloc_free(b.shader);
}

static void
test_non_contiguous_mask_and_unbounded_skipped(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "skipped_stores");
   nir_def *desc = make_ssbo_desc(&b, 0);
   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_UINT, 4);
   const struct glsl_type *arr_type = glsl_array_type(vec4_type, 0, 16);
   nir_deref_instr *root =
      nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, arr_type, 0);
   nir_deref_instr *e0 = nir_build_deref_array_imm(&b, root, 0);
   nir_store_deref(&b, e0, nir_imm_ivec4(&b, 1, 2, 3, 4), 0x5); /* x,z */

   CHECK(!hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      nir_address_format_64bit_bounded_global));
   CHECK(!hk_nir_lower_bounded_ssbo_vector_stores(
      b.shader, VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      nir_address_format_64bit_global_32bit_offset));
   struct store_counts c = count_stores(b.shader);
   CHECK(c.store_derefs == 1);
   ralloc_free(b.shader);
}

static void
test_merge_bounded_scalar_stores(void)
{
   /* 1. Four consecutive scalar bounded store_global ifs (using algebraic-folded
    * offsets and a swizzled descriptor bound channel) merge into a fast-path
    * vec4 store guarded by off0 < usub_sat(bound, 15) with scalar fallbacks. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);

      for (unsigned k = 0; k < 4; k++) {
         nir_def *offk = k ? nir_iadd_imm(&b, off0, k * 4) : off0;
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, offk));
         nir_def *end_m1 = nir_iadd_imm(&b, off0, k * 4 + 3);
         nir_def *val = nir_iadd_imm(&b, tid, k + 1);
         nir_push_if(&b, nir_ult(&b, end_m1, bound));
         nir_store_global(&b, val, addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 4);
      CHECK(c.usub_sat == 1);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }

   /* 2. An intervening memory load prevents merging across the load. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_barrier");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);
      nir_def *off4 = nir_iadd_imm(&b, off0, 4);

      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off0, 3), bound));
      nir_store_global(&b, tid, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      nir_def *mid = nir_load_global(&b, 1, 32, nir_iadd(&b, base, nir_u2u64(&b, off0)),
                                     .align_mul = 4);

      nir_push_if(&b, nir_ult(&b, nir_iadd_imm(&b, off4, 3), bound));
      nir_store_global(&b, mid, nir_iadd(&b, base, nir_u2u64(&b, off4)),
                       .write_mask = 1, .align_mul = 4);
      nir_pop_if(&b, NULL);

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(!progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores_barrier");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 0);
      CHECK(c.store_global_scalar == 2);
      ralloc_free(b.shader);
   }

   /* 3. Three consecutive scalar bounded store_global ifs merge into a
    * fast-path vec3 store guarded by off0 < usub_sat(bound, 11) with three
    * scalar fallback ifs. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "merge_scalar_stores_vec3");
      nir_def *desc = make_ssbo_desc(&b, 0);
      nir_def *base = nir_pack_64_2x32(&b, nir_trim_vector(&b, desc, 2));
      nir_def *bound = nir_channel(&b, desc, 2);
      nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off0 = nir_ishl_imm(&b, tid, 4);

      for (unsigned k = 0; k < 3; k++) {
         nir_def *offk = k ? nir_iadd_imm(&b, off0, k * 4) : off0;
         nir_def *addr = nir_iadd(&b, base, nir_u2u64(&b, offk));
         nir_def *end_m1 = nir_iadd_imm(&b, off0, k * 4 + 3);
         nir_def *val = nir_iadd_imm(&b, tid, k + 10);
         nir_push_if(&b, nir_ult(&b, end_m1, bound));
         nir_store_global(&b, val, addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }

      bool progress = false;
      NIR_PASS(progress, b.shader, hk_nir_merge_bounded_scalar_stores);
      CHECK(progress);
      nir_validate_shader(b.shader, "after merge_scalar_stores_vec3");

      struct store_counts c = count_stores(b.shader);
      CHECK(c.store_global_vec == 1);
      CHECK(c.store_global_scalar == 3);
      CHECK(c.usub_sat == 1);

      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P));
      CHECK(compile_agx3(b.shader, AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S));
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_null_only_vec4_and_scalar_merge();
   test_robust2_vec4_fast_path_and_partial_tail();
   test_robust2_vec2_f16_and_vec4_u8();
   test_robust2_const_offset_and_overflow();
   test_non_contiguous_mask_and_unbounded_skipped();
   test_merge_bounded_scalar_stores();
   glsl_type_singleton_decref();
   return 0;
}
