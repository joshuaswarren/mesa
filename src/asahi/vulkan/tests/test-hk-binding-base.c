/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "hk_shader.h"
#include "asahi/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool
lower_offset_loads(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_constant_offset &&
       intr->intrinsic != nir_intrinsic_load_global_constant_bounded)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *addr = nir_iadd(b, intr->src[0].ssa, nir_u2u64(b, intr->src[1].ssa));
   enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_def *val;
   if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
      val = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size, addr,
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr),
         .access = access | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   } else {
      val = nir_load_global_constant(
         b, intr->def.num_components, intr->def.bit_size, addr,
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr), .access = access);
   }
   nir_def_replace(&intr->def, val);
   return true;
}

static bool
lower_root_and_sets(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_root_agx &&
       intr->intrinsic != nir_intrinsic_load_descriptor_set_agx)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   unsigned base =
      intr->intrinsic == nir_intrinsic_load_root_agx
         ? 0
         : 4 + 4 * nir_intrinsic_desc_set(intr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = base));
   return true;
}

static void
lower_for_agx_passes(nir_shader *s, struct hk_descriptor_set_layout *layout)
{
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   CHECK(hk_nir_lower_descriptors(s, &vk_robustness_disabled, 1, layouts, false,
                                  false, 0, false, false, false, false, false,
                                  false, false));
   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_ssbo,
            hk_buffer_addr_format(
               VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false,
               true));
   NIR_PASS(_, s, nir_lower_explicit_io, nir_var_mem_ubo,
            hk_ubo_addr_format(
               VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT));
   NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_offset_loads,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_root_and_sets,
            nir_metadata_control_flow, NULL);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_dce);
   } while (progress);
   nir_validate_shader(s, "after descriptor and io lowering");
}

static struct hk_descriptor_set_layout *
make_layout(VkDescriptorType type)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_10;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = type,
      .array_size = 2,
      .stride = 16,
      .offset = 0,
      .dynamic_buffer_index = 0,
   };
   if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
       type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
      layout->vk.dynamic_descriptor_count = 1;
   return layout;
}

static nir_def *
make_binding_desc(nir_builder *b, bool is_ssbo, bool complex)
{
   const nir_descriptor_type dt = is_ssbo ? nir_descriptor_type_storage_buffer
                                          : nir_descriptor_type_uniform_buffer;
   const nir_resource_type rt = is_ssbo
                                   ? nir_resource_type_read_write_storage_buffer
                                   : nir_resource_type_uniform_buffer;
   const unsigned comps = is_ssbo ? 5 : 4;
   nir_def *idx = nir_vulkan_resource_index(b, comps, 32, nir_imm_int(b, 0),
                                            .desc_set = 0, .binding = 0,
                                            .desc_type = dt,
                                            .resource_type = rt);
   if (complex) {
      nir_def *idx1 = nir_vulkan_resource_index(b, comps, 32, nir_imm_int(b, 1),
                                                .desc_set = 0, .binding = 0,
                                                .desc_type = dt,
                                                .resource_type = rt);
      nir_def *cond = nir_ine_imm(
         b, nir_load_push_constant(b, 1, 32, nir_imm_int(b, 4), .range = 32), 0);
      idx = nir_bcsel(b, cond, idx, idx1);
   }
   return nir_load_vulkan_descriptor(b, comps, 32, idx, .desc_type = dt);
}

/* Verify that hk_nir_lower_descriptors marks real buffer bindings (UBO, SSBO,
 * dynamic UBO/SSBO, complex SSBO) so both agx_nir_merge_global_words and
 * agx_nir_fold_m5_offsets match them. */
static void
check_binding_accepted(VkDescriptorType type, bool is_ssbo, bool complex)
{
   struct hk_descriptor_set_layout *layout = make_layout(type);
   const nir_variable_mode mode = is_ssbo ? nir_var_mem_ssbo : nir_var_mem_ubo;
   const enum gl_access_qualifier ro =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   /* Merge consecutive words */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-binding-merge");
      nir_def *desc = make_binding_desc(&b, is_ssbo, complex);
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 32);
      nir_deref_instr *root = nir_build_deref_cast_with_alignment(
         &b, desc, mode, glsl_uint_type(), 4, 4, 0);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 4; ++k) {
         nir_deref_instr *elem = nir_build_deref_ptr_as_array(
            &b, root, nir_iadd_imm(&b, x, k));
         nir_def *v = nir_load_deref_with_access(&b, elem, ro);
         sum = nir_iadd(&b, sum, v);
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x100000), .align_mul = 4);
      lower_for_agx_passes(b.shader, layout);
      CHECK(agx_nir_merge_global_words(b.shader));
      nir_validate_shader(b.shader, "after hk binding merge");
      ralloc_free(b.shader);
   }

   /* Fold byte siblings */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-binding-fold");
      nir_def *desc = make_binding_desc(&b, is_ssbo, complex);
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 32);
      nir_deref_instr *root = nir_build_deref_cast(
         &b, desc, mode, glsl_uint8_t_type(), 1);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 3; ++k) {
         nir_deref_instr *elem = nir_build_deref_ptr_as_array(
            &b, root, nir_iadd_imm(&b, x, k));
         nir_def *v = nir_load_deref_with_access(&b, elem, ro);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, v));
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x100000), .align_mul = 4);
      lower_for_agx_passes(b.shader, layout);
      NIR_PASS(_, b.shader, nir_lower_pack);
      CHECK(agx_nir_fold_m5_offsets(b.shader, false));
      nir_validate_shader(b.shader, "after hk binding fold");
      ralloc_free(b.shader);
   }

   free(layout);
}

/* Verify that a BDA pointer packed from a push-constant uvec4 or a UBO uvec4
 * after real hk_nir_lower_descriptors lowering is refused by both passes. */
static void
check_packed_uvec4_refused(bool from_ubo)
{
   struct hk_descriptor_set_layout *layout =
      make_layout(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   const enum gl_access_qualifier ro =
      ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   /* Merge refusal */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-uvec4-merge-refuse");
      nir_def *v;
      if (from_ubo) {
         nir_def *desc = make_binding_desc(&b, false, false);
         nir_deref_instr *root = nir_build_deref_cast(
            &b, desc, nir_var_mem_ubo, glsl_vector_type(GLSL_TYPE_UINT, 4), 16);
         v = nir_load_deref_with_access(&b, root, ro);
      } else {
         v = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 16), .range = 32);
      }
      nir_def *ptr = nir_pack_64_2x32(&b, nir_trim_vector(&b, v, 2));
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 32);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 2; ++k) {
         nir_def *addr = nir_iadd(&b, ptr, nir_u2u64(&b, nir_iadd_imm(&b, x, 4 * k)));
         sum = nir_iadd(&b, sum,
                        nir_load_global(&b, 1, 32, addr, .access = ro,
                                        .align_mul = 4));
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x100000), .align_mul = 4);
      lower_for_agx_passes(b.shader, layout);
      CHECK(!agx_nir_merge_global_words(b.shader));
      ralloc_free(b.shader);
   }

   /* Fold refusal */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-uvec4-fold-refuse");
      nir_def *v;
      if (from_ubo) {
         nir_def *desc = make_binding_desc(&b, false, false);
         nir_deref_instr *root = nir_build_deref_cast(
            &b, desc, nir_var_mem_ubo, glsl_vector_type(GLSL_TYPE_UINT, 4), 16);
         v = nir_load_deref_with_access(&b, root, ro);
      } else {
         v = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 16), .range = 32);
      }
      nir_def *ptr = nir_pack_64_2x32(&b, nir_trim_vector(&b, v, 2));
      nir_def *x = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 32);
      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned k = 1; k <= 3; ++k) {
         nir_def *addr = nir_iadd(&b, ptr, nir_u2u64(&b, nir_iadd_imm(&b, x, k)));
         nir_def *byte = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
         sum = nir_iadd(&b, sum, nir_u2u32(&b, byte));
      }
      nir_store_global(&b, sum, nir_imm_int64(&b, 0x100000), .align_mul = 4);
      lower_for_agx_passes(b.shader, layout);
      NIR_PASS(_, b.shader, nir_lower_pack);
      CHECK(!agx_nir_fold_m5_offsets(b.shader, false));
      ralloc_free(b.shader);
   }

   free(layout);
}

static void
check_ssbo_addr_format_matches_descriptor_gen(void)
{
   /* G17P and Gen10 parts (M5 and G18G) use the 5-component SSBO address format
    * with the map slot, matching hk_nir_lower_descriptors_ex(). */
   CHECK(hk_ssbo_addr_has_map(AGX_CHIP_G17G));
   CHECK(hk_ssbo_addr_has_map(AGX_CHIP_G17S));
   CHECK(hk_ssbo_addr_has_map(AGX_CHIP_G17C));
   CHECK(hk_ssbo_addr_has_map(AGX_CHIP_G18G));
   CHECK(hk_ssbo_addr_has_map(AGX_CHIP_G17P));
   CHECK(!hk_ssbo_addr_has_map(AGX_CHIP_G16G));
   CHECK(!hk_ssbo_addr_has_map(AGX_CHIP_G13G));

   const nir_address_format g18_fmt = hk_buffer_addr_format(
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT, false,
      hk_ssbo_addr_has_map(AGX_CHIP_G18G));
   CHECK(g18_fmt == nir_address_format_64bit_global_32bit_offset_map);
   CHECK(nir_address_format_num_components(g18_fmt) == 5);
}


/* Verify that Gen10 (M5) static and dynamic buffer descriptors are tagged with
 * ACCESS_BUFFER_DESCRIPTOR_AGX when not partially bound, matching Gen9 so
 * speculative preamble buffer hoisting can optimize Vulkan buffer reads on M5. */
static void
check_mutable_and_complex_ssbo_zero_offset(void)
{
   /* Mutable and complex SSBO descriptors carry no byte offset in .w; unless
    * Gen 9/10 sparse buffer residency reads .w as sparse_map_page, descriptor
    * lowering must insert 0 into channel 3 so explicit-IO lowering folds
    * constant/aligned offsets without an opaque descriptor .w addend. */
   const unsigned gens[] = {AGX_DESCRIPTOR_GENERATION_8,
                            AGX_DESCRIPTOR_GENERATION_9};
   const VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
                                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};

   for (unsigned g = 0; g < ARRAY_SIZE(gens); g++) {
      for (unsigned t = 0; t < ARRAY_SIZE(types); t++) {
         for (unsigned complex = 0; complex < 2; complex++) {
            for (unsigned sparse = 0; sparse < 2; sparse++) {
               struct hk_descriptor_set_layout *layout = make_layout(types[t]);
               layout->descriptor_generation = gens[g];

               nir_builder b = nir_builder_init_simple_shader(
                  MESA_SHADER_COMPUTE, &agx_nir_options,
                  "hk-mutable-complex-ssbo-zero-w");
               nir_def *idx = nir_vulkan_resource_index(
                  &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
                  .desc_type = nir_descriptor_type_storage_buffer,
                  .resource_type = nir_resource_type_read_write_storage_buffer);
               if (complex) {
                  nir_def *idx1 = nir_vulkan_resource_index(
                     &b, 4, 32, nir_imm_int(&b, 1), .desc_set = 0, .binding = 0,
                     .desc_type = nir_descriptor_type_storage_buffer,
                     .resource_type =
                        nir_resource_type_read_write_storage_buffer);
                  nir_def *cond = nir_ine_imm(
                     &b,
                     nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4),
                                            .range = 32),
                     0);
                  idx = nir_bcsel(&b, cond, idx, idx1);
               }
               nir_def *desc = nir_load_vulkan_descriptor(
                  &b, 4, 32, idx,
                  .desc_type = nir_descriptor_type_storage_buffer);
               nir_deref_instr *root = nir_build_deref_cast(
                  &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4);
               nir_deref_instr *elem =
                  nir_build_deref_ptr_as_array(&b, root, nir_imm_int(&b, 4));
               nir_store_global(&b, nir_load_deref(&b, elem),
                                nir_imm_int64(&b, 0x100000), .align_mul = 4);

               struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
               rs.storage_buffers =
                  VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
               struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
               CHECK(hk_nir_lower_descriptors(
                  b.shader, &rs, 1, layouts, sparse != 0, false, 0, false,
                  false, false, false, false, false, false));
               NIR_PASS(_, b.shader, nir_lower_explicit_io, nir_var_mem_ssbo,
                        nir_address_format_64bit_bounded_global);
               bool progress;
               do {
                  progress = false;
                  NIR_PASS(progress, b.shader, nir_opt_copy_prop);
                  NIR_PASS(progress, b.shader, nir_opt_constant_folding);
                  NIR_PASS(progress, b.shader, nir_opt_algebraic);
                  NIR_PASS(progress, b.shader, nir_opt_dce);
               } while (progress);
               nir_validate_shader(b.shader, "mutable/complex ssbo zero .w");

               unsigned bounded_loads = 0;
               unsigned sparse_ifs = 0;
               nir_foreach_function_impl(impl, b.shader) {
                  nir_foreach_block(block, impl) {
                     if (block->cf_node.parent &&
                         block->cf_node.parent->type == nir_cf_node_if)
                        sparse_ifs++;
                     nir_foreach_instr(instr, block) {
                        if (instr->type != nir_instr_type_intrinsic)
                           continue;
                        nir_intrinsic_instr *intr =
                           nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic ==
                            nir_intrinsic_load_global_bounded) {
                           nir_scalar off =
                              nir_scalar_resolved(intr->src[1].ssa, 0);
                           CHECK(nir_scalar_is_const(off));
                           CHECK(nir_scalar_as_uint(off) == 16);
                           bounded_loads++;
                        }
                     }
                  }
               }
               CHECK(bounded_loads >= 1);
               /* When Gen 9 sparse residency is enabled, .w must remain live
                * for lower_sparse_buffer_deref() rather than folding away the
                * residency check. */
               if (sparse && gens[g] == AGX_DESCRIPTOR_GENERATION_9)
                  CHECK(sparse_ifs > 0);
               else
                  CHECK(sparse_ifs == 0);

               ralloc_free(b.shader);
               free(layout);
            }
         }
      }
   }
}


static void
check_gen10_buffer_descriptor_access(VkDescriptorType type, bool is_ssbo,
                                     VkDescriptorBindingFlags flags,
                                     VkDescriptorSetLayoutCreateFlags set_flags)
{
   struct hk_descriptor_set_layout *layout = make_layout(type);
   layout->binding[0].flags = flags;
   layout->vk.flags = set_flags;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-gen10-desc-access");
   nir_def *desc = make_binding_desc(&b, is_ssbo, false);
   nir_deref_instr *root = nir_build_deref_cast_with_alignment(
      &b, desc, is_ssbo ? nir_var_mem_ssbo : nir_var_mem_ubo, glsl_uint_type(),
      4, 4, 0);
   nir_def *v = nir_load_deref_with_access(
      &b, root, ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_store_global(&b, v, nir_imm_int64(&b, 0x100000), .align_mul = 4);

   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1, layouts,
                                  false, false, 0, false, false, false, false,
                                  false, false, false));

   unsigned tagged = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_load_global_constant_offset ||
                 intr->intrinsic == nir_intrinsic_load_global_constant) &&
                (nir_intrinsic_access(intr) & ACCESS_BUFFER_DESCRIPTOR_AGX)) {
               tagged++;
            }
         }
      }
   }

   /* Partially bound, updated while pending or in a descriptor buffer: the
    * descriptor may be invalid where the shader does not use it. */
   if (flags || set_flags)
      CHECK(tagged == 0);
   else
      CHECK(tagged > 0);

   ralloc_free(b.shader);
   free(layout);
}

static void
check_gap_binding(void)
{
   /* A sparse layout with bindings {0, 2} has binding_count == 3 and an
    * all-zero gap slot at binding[1] (array_size == 0, stride == 0).
    * hk_nir_layout_has_descriptors() must reject shaders referencing the gap
    * slot before hk_nir_lower_descriptors() aborts on stride == 0 or an
    * incompatible binding type. */
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 3 * sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = AGX_DESCRIPTOR_GENERATION_10;
   layout->binding_count = 3;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .array_size = 1,
      .stride = 16,
      .offset = 0,
   };
   /* binding[1] intentionally left zero-initialized (gap / descriptorCount==0). */
   layout->binding[2] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .array_size = 1,
      .stride = 16,
      .offset = 16,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   /* SSBO referencing gap binding 1 */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-gap-ssbo");
      nir_def *idx = nir_vulkan_resource_index(
         &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
         .desc_type = nir_descriptor_type_storage_buffer,
         .resource_type = nir_resource_type_read_write_storage_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *root = nir_build_deref_cast(
         &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4);
      nir_store_global(&b, nir_load_deref(&b, root), nir_imm_int64(&b, 0x100000),
                       .align_mul = 4);
      CHECK(!hk_nir_layout_has_descriptors(b.shader, 1, layouts));
      ralloc_free(b.shader);
   }

   /* Sampled image deref referencing gap binding 1 */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-gap-tex");
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
      var->data.descriptor_set = 0;
      var->data.binding = 1;
      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txs;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_int32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x100000),
                       .align_mul = 8);
      CHECK(!hk_nir_layout_has_descriptors(b.shader, 1, layouts));
      ralloc_free(b.shader);
   }

   free(layout);
}

static void
check_type_mismatch(void)
{
   /* SSBO resource_index targeting a SAMPLER binding would hit
    * UNREACHABLE("Not an SSBO descriptor") in lower_ssbo_resource_index(). */
   struct hk_descriptor_set_layout *samp_layout =
      make_layout(VK_DESCRIPTOR_TYPE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-mismatch-ssbo-on-sampler");
      nir_def *desc = make_binding_desc(&b, true, true);
      nir_deref_instr *root = nir_build_deref_cast(
         &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4);
      nir_store_global(&b, nir_load_deref(&b, root), nir_imm_int64(&b, 0x100000),
                       .align_mul = 4);
      CHECK(!hk_nir_layout_has_descriptors(b.shader, 1, samp_layouts));
      ralloc_free(b.shader);
   }
   free(samp_layout);

   /* Sampled image deref targeting a dynamic SSBO binding (stride == 0) would
    * abort in load_image_handle() / load_descriptor(). */
   struct hk_descriptor_set_layout *dyn_layout =
      make_layout(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
   dyn_layout->binding[0].stride = 0;
   struct vk_descriptor_set_layout *dyn_layouts[1] = {&dyn_layout->vk};
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-mismatch-tex-on-dyn");
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
      var->data.descriptor_set = 0;
      var->data.binding = 0;
      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txs;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_int32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x100000),
                       .align_mul = 8);
      CHECK(!hk_nir_layout_has_descriptors(b.shader, 1, dyn_layouts));
      ralloc_free(b.shader);
   }
   free(dyn_layout);
}

static void
check_set_oob(void)
{
   /* set >= HK_MAX_SETS must be rejected even if set_layout_count > HK_MAX_SETS. */
   struct hk_descriptor_set_layout *layout =
      make_layout(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   struct vk_descriptor_set_layout *layouts[HK_MAX_SETS + 1] = {0};
   layouts[HK_MAX_SETS] = &layout->vk;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-set-oob");
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = HK_MAX_SETS, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *root = nir_build_deref_cast(
      &b, desc, nir_var_mem_ubo, glsl_uint_type(), 4);
   nir_store_global(&b, nir_load_deref(&b, root), nir_imm_int64(&b, 0x100000),
                    .align_mul = 4);

   CHECK(!hk_nir_layout_has_descriptors(b.shader, HK_MAX_SETS + 1, layouts));
   ralloc_free(b.shader);

   /* set_layout_count > HK_MAX_SETS must also be rejected when the shader only
    * references set = 0 (otherwise hk_nir_lower_descriptors_ex() overflows
    * ctx.set_layouts[HK_MAX_SETS]). */
   layouts[0] = &layout->vk;
   {
      nir_builder b0 = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-set-count-oob-set0");
      nir_def *idx0 = nir_vulkan_resource_index(
         &b0, 4, 32, nir_imm_int(&b0, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_uniform_buffer,
         .resource_type = nir_resource_type_uniform_buffer);
      nir_def *desc0 = nir_load_vulkan_descriptor(
         &b0, 4, 32, idx0, .desc_type = nir_descriptor_type_uniform_buffer);
      nir_deref_instr *root0 = nir_build_deref_cast(
         &b0, desc0, nir_var_mem_ubo, glsl_uint_type(), 4);
      nir_store_global(&b0, nir_load_deref(&b0, root0),
                       nir_imm_int64(&b0, 0x100000), .align_mul = 4);

      CHECK(!hk_nir_layout_has_descriptors(b0.shader, HK_MAX_SETS + 1, layouts));
      CHECK(!hk_nir_layout_has_descriptors(b0.shader, 1, NULL));
      ralloc_free(b0.shader);
   }

   /* Even a descriptor-free shader must reject set_layout_count > HK_MAX_SETS
    * or NULL set_layouts with set_layout_count > 0. */
   {
      nir_builder be = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-set-count-oob-empty");
      nir_store_global(&be, nir_imm_int(&be, 1), nir_imm_int64(&be, 0x100000),
                       .align_mul = 4);

      CHECK(!hk_nir_layout_has_descriptors(be.shader, HK_MAX_SETS + 1, layouts));
      CHECK(!hk_nir_layout_has_descriptors(be.shader, 1, NULL));
      CHECK(hk_nir_layout_has_descriptors(be.shader, 0, NULL));
      ralloc_free(be.shader);
   }

   free(layout);
}

static void
check_zero_array_clamp(void)
{
   /* With clamp_desc_array_bounds enabled and array_size == 0, descriptor
    * lowering must clamp dynamic indices to 0 rather than underflowing
    * (array_size - 1) to UINT32_MAX. */
   struct hk_descriptor_set_layout *layout =
      make_layout(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   layout->binding[0].array_size = 0;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-zero-array-clamp");
   nir_def *dyn = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                         .range = 32);
   nir_def *idx = nir_vulkan_resource_index(
      &b, 4, 32, dyn, .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 4, 32, idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *root = nir_build_deref_cast(
      &b, desc, nir_var_mem_ubo, glsl_uint_type(), 4);
   nir_store_global(&b, nir_load_deref(&b, root), nir_imm_int64(&b, 0x100000),
                    .align_mul = 4);

   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   rs.uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   CHECK(hk_nir_lower_descriptors(b.shader, &rs, 1, layouts, false, false, 0,
                                  false, false, false, false, false, false,
                                  false));
   nir_validate_shader(b.shader, "zero array_size clamp");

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
   free(layout);
}

static void
check_ssbo_binding_size_wrap(void)
{
   /* array_size * stride == 0x10000000 * 16 == 2^32 wrapped to 0 in uint32_t
    * inside lower_ssbo_resource_index(), producing a zero-sized bounded
    * descriptor load. Saturate to UINT32_MAX instead. */
   struct hk_descriptor_set_layout *layout =
      make_layout(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   layout->binding[0].array_size = 0x10000000u;
   layout->binding[0].stride = 16;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-ssbo-size-wrap");
   nir_def *desc = make_binding_desc(&b, true, true);
   nir_deref_instr *root = nir_build_deref_cast(
      &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4);
   nir_store_global(&b, nir_load_deref(&b, root), nir_imm_int64(&b, 0x100000),
                    .align_mul = 4);

   struct vk_pipeline_robustness_state rs = vk_robustness_disabled;
   rs.storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT;
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   CHECK(hk_nir_lower_descriptors(b.shader, &rs, 1, layouts, false, false, 0,
                                  false, false, false, false, false, false,
                                  false));
   NIR_PASS(_, b.shader, nir_lower_alu_to_scalar, NULL, NULL);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, b.shader, nir_opt_constant_folding);
      NIR_PASS(progress, b.shader, nir_opt_algebraic);
      NIR_PASS(progress, b.shader, nir_opt_copy_prop);
      NIR_PASS(progress, b.shader, nir_opt_cse);
      NIR_PASS(progress, b.shader, nir_opt_dce);
   } while (progress);
   nir_validate_shader(b.shader, "ssbo binding size saturation");

   unsigned bounded_loads = 0;
   nir_foreach_function_impl(impl, b.shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
               nir_scalar sz = nir_scalar_resolved(intr->src[2].ssa, 0);
               CHECK(nir_scalar_is_const(sz));
               CHECK(nir_scalar_as_uint(sz) == UINT32_MAX);
               bounded_loads++;
            }
         }
      }
   }
   CHECK(bounded_loads == 1);
   ralloc_free(b.shader);
   free(layout);
}

static void
check_valid_layouts_accepted(void)
{
   /* Verify valid UBO, dynamic UBO, inline UBO, SSBO, dynamic SSBO,
    * acceleration structure, sampled/storage image, sampler, and mutable
    * bindings are all accepted by hk_nir_layout_has_descriptors(). */
   const struct {
      VkDescriptorType vk_type;
      nir_descriptor_type nir_type;
      nir_resource_type res_type;
      uint32_t stride;
   } buf_cases[] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nir_descriptor_type_uniform_buffer,
       nir_resource_type_uniform_buffer, 16},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
       nir_descriptor_type_uniform_buffer, nir_resource_type_uniform_buffer, 0},
      {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
       nir_descriptor_type_uniform_buffer, nir_resource_type_uniform_buffer, 1},
      {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, nir_descriptor_type_uniform_buffer,
       nir_resource_type_uniform_buffer, 64},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nir_descriptor_type_storage_buffer,
       nir_resource_type_read_write_storage_buffer, 16},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
       nir_descriptor_type_storage_buffer,
       nir_resource_type_read_write_storage_buffer, 0},
      {VK_DESCRIPTOR_TYPE_MUTABLE_EXT, nir_descriptor_type_storage_buffer,
       nir_resource_type_read_write_storage_buffer, 64},
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
       nir_descriptor_type_acceleration_structure,
       nir_resource_type_acceleration_structure, 8},
      {VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
       nir_descriptor_type_acceleration_structure,
       nir_resource_type_acceleration_structure, 64},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(buf_cases); i++) {
      struct hk_descriptor_set_layout *layout =
         make_layout(buf_cases[i].vk_type);
      layout->binding[0].stride = buf_cases[i].stride;
      struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-valid-buf");
      nir_def *idx = nir_vulkan_resource_index(
         &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = buf_cases[i].nir_type,
         .resource_type = buf_cases[i].res_type);
      nir_store_global(&b, nir_channel(&b, idx, 0), nir_imm_int64(&b, 0x100000),
                       .align_mul = 4);
      CHECK(hk_nir_layout_has_descriptors(b.shader, 1, layouts));
      ralloc_free(b.shader);
      free(layout);
   }

   const VkDescriptorType img_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(img_types); i++) {
      struct hk_descriptor_set_layout *layout = make_layout(img_types[i]);
      layout->binding[0].stride = 64;
      struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "hk-valid-img");
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_uniform,
         glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "tex");
      var->data.descriptor_set = 0;
      var->data.binding = 0;
      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txs;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_int32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      nir_def_init(&tex->instr, &tex->def, 2, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x100000),
                       .align_mul = 8);
      CHECK(hk_nir_layout_has_descriptors(b.shader, 1, layouts));
      ralloc_free(b.shader);
      free(layout);
   }
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   if (argc > 1) {
      if (!strcmp(argv[1], "--check-gap-binding")) {
         check_gap_binding();
      } else if (!strcmp(argv[1], "--check-type-mismatch")) {
         check_type_mismatch();
      } else if (!strcmp(argv[1], "--check-set-oob")) {
         check_set_oob();
      } else if (!strcmp(argv[1], "--check-zero-array-clamp")) {
         check_zero_array_clamp();
      } else if (!strcmp(argv[1], "--check-ssbo-binding-size-wrap")) {
         check_ssbo_binding_size_wrap();
      } else {
         fprintf(stderr, "unknown option: %s\n", argv[1]);
         return 2;
      }
      glsl_type_singleton_decref();
      return 0;
   }

   check_valid_layouts_accepted();
   check_gap_binding();
   check_type_mismatch();
   check_set_oob();
   check_zero_array_clamp();
   check_ssbo_binding_size_wrap();
   check_ssbo_addr_format_matches_descriptor_gen();
   const VkDescriptorBindingFlags pb = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, false, 0, 0);
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, true, 0, 0);
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, false, 0, 0);
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, true, 0, 0);
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, false, pb, 0);
   check_gen10_buffer_descriptor_access(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, true, pb, 0);
   check_gen10_buffer_descriptor_access(
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, false, 0,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);
   check_gen10_buffer_descriptor_access(
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, true,
      VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, 0);
   check_binding_accepted(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, true, false);
   check_binding_accepted(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, false, false);
   check_binding_accepted(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, true, false);
   check_binding_accepted(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, false, false);
   check_binding_accepted(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, true, true);
   check_packed_uvec4_refused(false);
   check_packed_uvec4_refused(true);
   check_mutable_and_complex_ssbo_zero_offset();
   glsl_type_singleton_decref();
   return 0;
}
