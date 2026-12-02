/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_shader.h"
#include "asahi/lib/agx_abi.h"
#include "compiler/glsl_types.h"
#include "nir_builder.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond)                                                          \
   do {                                                                      \
      if (!(cond)) {                                                         \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);          \
         exit(1);                                                            \
      }                                                                      \
   } while (0)

#define RECORD    HK_MIN_UBO_ALIGNMENT
#define MAX_RANGE AGX_ZERO_PAGE_SIZE
#define BASE      UINT64_C(0x1234500000)

static bool
shader_has_element_mask(nir_shader *nir)
{
   const uint32_t mask = MAX_RANGE / 16 - 1;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_iand)
               continue;
            for (unsigned s = 0; s < 2; s++) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_uint(alu->src[s].src) == mask)
                  return true;
            }
         }
      }
   }
   return false;
}

/* Struct-wrapped vec4 UBO array (layout(std140) uniform U { uvec4 a[4096]; }):
 * exercises the element-bounds fast path when field_offset == 0,
 * initial_offset == 0, index == UINT64_MAX, and !constant_bound, and the
 * fallback paths otherwise. */
static uint64_t
lower_struct_vec4(uint32_t bound, bool constant_bound, uint32_t initial_offset,
                  int field_offset, uint64_t index, uint32_t value,
                  bool *used_element_path)
{
   static const nir_shader_compiler_options options = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "aligned-ubo-vec4");
   nir_def *dynamic = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                             .base = 0, .range = 4);
   nir_def *loaded_bound = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, 0), .base = 4, .range = 4);
   nir_def *desc_bound = constant_bound ? nir_imm_int(&b, bound) : loaded_bound;
   nir_def *desc = nir_vec4(&b, nir_imm_int(&b, (uint32_t)BASE),
                            nir_imm_int(&b, (uint32_t)(BASE >> 32)), desc_bound,
                            nir_imm_int(&b, initial_offset));
   const struct glsl_type *arr = glsl_array_type(
      glsl_vector_type(GLSL_TYPE_UINT, 4), MAX_RANGE / 16, 16);
   struct glsl_struct_field field = {
      .type = arr,
      .name = "a",
      .offset = field_offset,
   };
   const struct glsl_type *block =
      glsl_struct_type(&field, 1, "Ubo", false);
   nir_deref_instr *deref =
      nir_build_deref_cast(&b, desc, nir_var_mem_ubo, block, 0);
   deref->cast.align_mul = RECORD;
   deref->cast.align_offset = 0;
   deref = nir_build_deref_struct(&b, deref, 0);
   deref = nir_build_deref_array(
      &b, deref, index == UINT64_MAX ? dynamic : nir_imm_int(&b, index));
   nir_def *value_def = nir_load_deref(&b, deref);
   nir_store_global(&b, value_def, nir_imm_int64(&b, 0x8000), .align_mul = 16,
                    .write_mask = 0xf);
   nir_validate_shader(b.shader, "before hk_lower_aligned_ubo_nir");

   uint64_t address = 0;
   if (used_element_path)
      *used_element_path = false;
   if (hk_lower_aligned_ubo_nir(b.shader, 0)) {
      nir_validate_shader(b.shader, "after hk_lower_aligned_ubo_nir");
      if (used_element_path)
         *used_element_path = shader_has_element_mask(b.shader);
      b.cursor = nir_after_instr(nir_def_instr(loaded_bound));
      nir_def_rewrite_uses(dynamic, nir_imm_int(&b, value));
      nir_def_rewrite_uses(loaded_bound, nir_imm_int(&b, bound));
      bool progress;
      do {
         progress = false;
         NIR_PASS(progress, b.shader, nir_opt_copy_prop);
         NIR_PASS(progress, b.shader, nir_opt_constant_folding);
         NIR_PASS(progress, b.shader, nir_opt_algebraic);
         NIR_PASS(progress, b.shader, nir_opt_dce);
      } while (progress);

      unsigned loads = 0;
      nir_foreach_function_impl(impl, b.shader) {
         nir_foreach_block(block_bb, impl) {
            nir_foreach_instr(instr, block_bb) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               CHECK(intr->intrinsic != nir_intrinsic_load_deref);
               if (intr->intrinsic != nir_intrinsic_load_global_constant)
                  continue;
               CHECK(intr->def.num_components == 4);
               CHECK(nir_src_is_const(intr->src[0]));
               address = nir_src_as_uint(intr->src[0]);
               loads++;
            }
         }
      }
      CHECK(loads == 1);
   }
   ralloc_free(b.shader);
   return address;
}

static uint64_t
struct_vec4(uint32_t bound, uint32_t index)
{
   bool used_element_path = false;
   uint64_t addr = lower_struct_vec4(bound, false, 0, 0, UINT64_MAX, index,
                                     &used_element_path);
   CHECK(used_element_path);
   return addr;
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   const uint64_t zero = AGX_ZERO_PAGE_ADDRESS;

   /* Vec4 element-bounds fast path: null descriptor and every tail 0..64. */
   for (uint32_t bound = 0; bound <= 64; bound++) {
      const uint32_t elems = ((bound + 63u) / 64u) * 4u;
      if (elems == 0) {
         CHECK(struct_vec4(bound, 0) == zero);
         CHECK(struct_vec4(bound, 1) == zero + 16);
      } else {
         CHECK(struct_vec4(bound, 0) == BASE);
         CHECK(struct_vec4(bound, elems - 1) == BASE + (elems - 1) * 16u);
      }
      CHECK(struct_vec4(bound, elems) == zero + ((elems & 4095u) * 16u));
      CHECK(struct_vec4(bound, 4095) == zero + 4095u * 16u);
      CHECK(struct_vec4(bound, 4096) == zero);
      CHECK(struct_vec4(bound, 4097) == zero + 16u);
      CHECK(struct_vec4(bound, UINT32_MAX) == zero + 4095u * 16u);
   }

   /* Non-64-byte-aligned bounds above 64, full 64 KiB range, and oversized
    * descriptors (> 64 KiB clamped to 4096 elements), including indices
    * >= 4096 that must select the zero page before masking. */
   const uint32_t bounds[] = {65, 80, 127, 128, 129, 65472, 65473, 65520,
                              65535, 65536};
   const uint32_t high_indices[] = {4096, 4097, 8191, 8192, 1u << 28,
                                    0x80000000u, UINT32_MAX};
   for (unsigned i = 0; i < ARRAY_SIZE(bounds); i++) {
      const uint32_t bound = bounds[i];
      const uint32_t elems = ((bound + 63u) / 64u) * 4u;
      CHECK(struct_vec4(bound, 0) == BASE);
      CHECK(struct_vec4(bound, elems - 1) == BASE + (elems - 1) * 16u);
      CHECK(struct_vec4(bound, elems) == zero + ((elems & 4095u) * 16u));
      for (unsigned j = 0; j < ARRAY_SIZE(high_indices); j++) {
         const uint32_t idx = high_indices[j];
         CHECK(struct_vec4(bound, idx) == zero + ((idx & 4095u) * 16u));
      }
   }

   const uint32_t oversized[] = {65537, 131072, UINT32_MAX};
   for (unsigned i = 0; i < ARRAY_SIZE(oversized); i++) {
      const uint32_t bound = oversized[i];
      CHECK(struct_vec4(bound, 0) == BASE);
      CHECK(struct_vec4(bound, 4095) == BASE + 4095u * 16u);
      for (unsigned j = 0; j < ARRAY_SIZE(high_indices); j++) {
         const uint32_t idx = high_indices[j];
         CHECK(struct_vec4(bound, idx) == zero + ((idx & 4095u) * 16u));
      }
   }

   /* Fast-path exclusions fall back to the record path or leave the load
    * untouched. */
   bool used_element_path = true;
   CHECK(lower_struct_vec4(128, false, 16, 0, UINT64_MAX, 2,
                           &used_element_path) == 0);
   CHECK(!used_element_path);
   CHECK(lower_struct_vec4(128, false, 0, 16, UINT64_MAX, 2,
                           &used_element_path) == BASE + 48);
   CHECK(!used_element_path);
   CHECK(lower_struct_vec4(128, false, 0, 0, 2, 0, &used_element_path) == 0);
   CHECK(!used_element_path);
   CHECK(lower_struct_vec4(64, true, 0, 0, UINT64_MAX, 0,
                           &used_element_path) == 0);
   CHECK(!used_element_path);
   CHECK(lower_struct_vec4(65537, true, 0, 0, UINT64_MAX, 0,
                           &used_element_path) == 0);
   CHECK(!used_element_path);

   /* Record bounds sharing: sibling loads in a 64-byte (4-element) record or
    * 32-byte (2-element even-stride) group must share bounds checks/selects
    * after CSE while keeping exact addresses across bounds and 32-bit wrap. */
   {
      enum record_case {
         CASE_SHIFT3_OR,
         CASE_WRAP_IOR_IADD,
         CASE_STRIDE6_PAIR,
         CASE_NONDISJOINT_IOR,
      };
      const struct {
         enum record_case kind;
         unsigned num_loads;
         unsigned expected_checks;
      } cases[] = {
         {CASE_SHIFT3_OR, 4, 1},
         {CASE_WRAP_IOR_IADD, 4, 1},
         {CASE_STRIDE6_PAIR, 6, 3},
         {CASE_NONDISJOINT_IOR, 1, 1},
      };

      const uint32_t test_bounds[] = {0, 1, 64, 65, 128, 4160, 65536, 131072};
      const uint32_t test_xs[] = {0u, 1u, 2u, 3u, 511u, 512u, 0x1fffffffu,
                                  0x2aaaaaaau, 0x3fffffffu, 0xffffffffu};

      for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ci++) {
         static const nir_shader_compiler_options options = {0};
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &options, "aligned-ubo-record-share");
         nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                             .base = 0, .range = 4);
         nir_def *loaded_bound = nir_load_push_constant(
            &b, 1, 32, nir_imm_int(&b, 0), .base = 4, .range = 4);
         nir_def *desc = nir_vec4(&b, nir_imm_int(&b, (uint32_t)BASE),
                                  nir_imm_int(&b, (uint32_t)(BASE >> 32)),
                                  loaded_bound, nir_imm_int(&b, 0));
         const struct glsl_type *arr = glsl_array_type(
            glsl_vector_type(GLSL_TYPE_UINT, 4), MAX_RANGE / 16, 16);
         struct glsl_struct_field field = {.type = arr, .name = "a", .offset = 0};
         const struct glsl_type *block =
            glsl_struct_type(&field, 1, "Ubo", false);
         nir_deref_instr *root =
            nir_build_deref_cast(&b, desc, nir_var_mem_ubo, block, 0);
         root->cast.align_mul = RECORD;
         root->cast.align_offset = 0;
         nir_deref_instr *member = nir_build_deref_struct(&b, root, 0);

         nir_def *idxs[6] = {NULL};
         switch (cases[ci].kind) {
         case CASE_SHIFT3_OR: {
            nir_def *s = nir_ishl_imm(&b, x, 3);
            idxs[0] = nir_ior_imm(&b, s, 4);
            idxs[1] = nir_ior_imm(&b, s, 5);
            idxs[2] = nir_ior_imm(&b, s, 6);
            idxs[3] = nir_ior_imm(&b, s, 7);
            break;
         }
         case CASE_WRAP_IOR_IADD: {
            nir_def *s = nir_ishl_imm(&b, x, 2);
            idxs[0] = nir_iadd_imm(&b, nir_ior_imm(&b, s, 3), 1);
            idxs[1] = nir_iadd_imm(&b, nir_ior_imm(&b, s, 1), 4);
            idxs[2] = nir_iadd_imm(&b, nir_ior_imm(&b, s, 1), 5);
            idxs[3] = nir_iadd_imm(&b, nir_ior_imm(&b, s, 3), 4);
            break;
         }
         case CASE_STRIDE6_PAIR: {
            nir_def *s = nir_imul_imm(&b, x, 6);
            for (unsigned k = 0; k < 6; k++)
               idxs[k] = nir_iadd_imm(&b, s, 256 + k);
            break;
         }
         case CASE_NONDISJOINT_IOR: {
            /* tz(x << 2) == 2, so | 5 is NOT disjoint from bit 2 and must not
             * peel as + 5. */
            idxs[0] = nir_ior_imm(&b, nir_ishl_imm(&b, x, 2), 5);
            break;
         }
         }

         for (unsigned k = 0; k < cases[ci].num_loads; k++) {
            nir_deref_instr *d = nir_build_deref_array(&b, member, idxs[k]);
            nir_def *v = nir_load_deref(&b, d);
            nir_store_global(&b, v, nir_imm_int64(&b, 0x8000 + k * 16),
                             .align_mul = 16, .write_mask = 0xf);
         }

         CHECK(hk_lower_aligned_ubo_nir(b.shader, 0));
         nir_validate_shader(b.shader, "after record-share hk_lower_aligned_ubo_nir");

         bool cse_progress;
         do {
            cse_progress = false;
            NIR_PASS(cse_progress, b.shader, nir_opt_copy_prop);
            NIR_PASS(cse_progress, b.shader, nir_opt_cse);
            NIR_PASS(cse_progress, b.shader, nir_opt_dce);
         } while (cse_progress);

         unsigned ults = 0, masks = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(bb, impl) {
               nir_foreach_instr(instr, bb) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_ult)
                     ults++;
                  if (alu->op == nir_op_iand) {
                     for (unsigned s = 0; s < 2; s++) {
                        if (nir_src_is_const(alu->src[s].src) &&
                            nir_src_as_uint(alu->src[s].src) ==
                               MAX_RANGE / 16 - 1)
                           masks++;
                     }
                  }
               }
            }
         }
         CHECK(ults == cases[ci].expected_checks);
         CHECK(masks == cases[ci].expected_checks);

         for (unsigned bi = 0; bi < ARRAY_SIZE(test_bounds); bi++) {
            const uint32_t bound = test_bounds[bi];
            uint32_t elems = ((bound + 63u) / 64u) * 4u;
            if (elems > MAX_RANGE / 16)
               elems = MAX_RANGE / 16;

            for (unsigned xi = 0; xi < ARRAY_SIZE(test_xs); xi++) {
               const uint32_t xv = test_xs[xi];
               nir_shader *clone = nir_shader_clone(NULL, b.shader);
               nir_function_impl *cimpl = nir_shader_get_entrypoint(clone);
               nir_builder cb = nir_builder_at(nir_before_impl(cimpl));
               nir_foreach_block(bb, cimpl) {
                  nir_foreach_instr_safe(instr, bb) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic != nir_intrinsic_load_push_constant)
                        continue;
                     uint32_t imm = nir_intrinsic_base(intr) == 0 ? xv : bound;
                     nir_def_rewrite_uses(&intr->def, nir_imm_int(&cb, imm));
                     nir_instr_remove(instr);
                  }
               }
               bool p;
               do {
                  p = false;
                  NIR_PASS(p, clone, nir_opt_copy_prop);
                  NIR_PASS(p, clone, nir_opt_constant_folding);
                  NIR_PASS(p, clone, nir_opt_algebraic);
                  NIR_PASS(p, clone, nir_opt_dce);
               } while (p);

               uint32_t expected_idxs[6] = {0};
               switch (cases[ci].kind) {
               case CASE_SHIFT3_OR:
                  for (unsigned k = 0; k < 4; k++)
                     expected_idxs[k] = (xv << 3) | (4u + k);
                  break;
               case CASE_WRAP_IOR_IADD:
                  expected_idxs[0] = ((xv << 2) | 3u) + 1u;
                  expected_idxs[1] = ((xv << 2) | 1u) + 4u;
                  expected_idxs[2] = ((xv << 2) | 1u) + 5u;
                  expected_idxs[3] = ((xv << 2) | 3u) + 4u;
                  break;
               case CASE_STRIDE6_PAIR:
                  for (unsigned k = 0; k < 6; k++)
                     expected_idxs[k] = xv * 6u + 256u + k;
                  break;
               case CASE_NONDISJOINT_IOR:
                  expected_idxs[0] = (xv << 2) | 5u;
                  break;
               }

               unsigned k = 0;
               nir_foreach_block(bb, cimpl) {
                  nir_foreach_instr(instr, bb) {
                     if (instr->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                     if (intr->intrinsic != nir_intrinsic_load_global_constant)
                        continue;
                     CHECK(k < cases[ci].num_loads);
                     CHECK(nir_src_is_const(intr->src[0]));
                     const uint32_t idx = expected_idxs[k];
                     const uint64_t expected_addr =
                        (idx < elems ? BASE : zero) + ((idx & 4095u) * 16u);
                     CHECK(nir_src_as_uint(intr->src[0]) == expected_addr);
                     k++;
                  }
               }
               CHECK(k == cases[ci].num_loads);
               ralloc_free(clone);
            }
         }
         ralloc_free(b.shader);
      }
   }

   glsl_type_singleton_decref();
   printf("brl_aligned_ubo: OK\n");
   return 0;
}
