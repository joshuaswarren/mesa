/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "pipe/p_defines.h"
#include "vulkan/vulkan_core.h"
#include "agx_abi.h"
#include "agx_nir_texture.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "layout/layout.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"
#include "nir_builder_opcodes.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"
#include "vk_pipeline.h"

struct lower_descriptors_ctx {
   const struct hk_descriptor_set_layout *set_layouts[HK_MAX_SETS];

   bool clamp_desc_array_bounds;
   bool sparse_buffer_residency;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
   uint64_t sparse_ro_offset;
   unsigned descriptor_generation;
   bool scaled_sampling;
   mesa_shader_stage stage;
};

static const struct hk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_descriptors_ctx *ctx)
{
   assert(set < HK_MAX_SETS);
   assert(ctx->set_layouts[set] != NULL);

   const struct hk_descriptor_set_layout *set_layout = ctx->set_layouts[set];

   assert(binding < set_layout->binding_count);
   return &set_layout->binding[binding];
}

static bool
layout_has_binding(uint32_t set, uint32_t binding, uint32_t set_layout_count,
                   struct vk_descriptor_set_layout *const *set_layouts)
{
   return set < set_layout_count && set_layouts[set] != NULL &&
          binding <
             vk_to_hk_descriptor_set_layout(set_layouts[set])->binding_count;
}

/* Every descriptor the shader reaches must exist in the pipeline layout.
 * Vulkan makes the opposite invalid usage, but descriptor lowering would
 * dereference the missing set layout and kill the process. */
bool
hk_nir_layout_has_descriptors(const nir_shader *nir, uint32_t set_layout_count,
                              struct vk_descriptor_set_layout *const *set_layouts)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_vulkan_resource_index &&
                   !layout_has_binding(nir_intrinsic_desc_set(intr),
                                       nir_intrinsic_binding(intr),
                                       set_layout_count, set_layouts))
                  return false;
            } else if (instr->type == nir_instr_type_deref) {
               const nir_deref_instr *deref = nir_instr_as_deref(instr);
               if (deref->deref_type != nir_deref_type_var ||
                   !(deref->var->data.mode & (nir_var_uniform | nir_var_image)))
                  continue;
               const struct glsl_type *type = glsl_without_array(deref->type);
               if ((glsl_type_is_image(type) || glsl_type_is_sampler(type) ||
                    glsl_type_is_texture(type)) &&
                   !layout_has_binding(deref->var->data.descriptor_set,
                                       deref->var->data.binding,
                                       set_layout_count, set_layouts))
                  return false;
            }
         }
      }
   }
   return true;
}

static nir_def *
load_speculatable(nir_builder *b, unsigned num_components, unsigned bit_size,
                  nir_def *addr, unsigned align)
{
   return nir_load_global_constant(b, num_components, bit_size, addr,
                                   .align_mul = align,
                                   .access = ACCESS_CAN_SPECULATE);
}

static nir_def *
load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
          nir_def *offset, unsigned align)
{
   __auto_type _ao26 = nir_load_root_agx(b);
   __auto_type _ao27 = nir_u2u64(b, offset);
   nir_def *addr = nir_iadd(b, _ao26, _ao27);

   return load_speculatable(b, num_components, bit_size, addr, align);
}

static bool
lower_load_constant(nir_builder *b, nir_intrinsic_instr *load,
                    const struct lower_descriptors_ctx *ctx)
{
   assert(load->intrinsic == nir_intrinsic_load_constant);

   unsigned root_offset;
   switch (ctx->stage) {
   case MESA_SHADER_COMPUTE:
      root_offset = hk_root_descriptor_offset(cs.constant_data_addr);
      break;
   case MESA_SHADER_VERTEX:
      root_offset = hk_root_descriptor_offset(draw.vs_constant_data_addr);
      break;
   case MESA_SHADER_FRAGMENT:
      root_offset = hk_root_descriptor_offset(draw.fs_constant_data_addr);
      break;
   default:
      return false;
   }

   uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *constant_data =
      load_root(b, 1, 64, nir_imm_int(b, root_offset), 8);
   nir_def *offset = nir_iadd_imm(b, load->src[0].ssa, base);
   nir_def *addr = nir_iadd(b, constant_data, nir_u2u64(b, offset));
   nir_def *data = nir_load_global_constant(
      b, load->def.num_components, load->def.bit_size, addr,
      .align_mul = nir_intrinsic_align_mul(load),
      .align_offset = nir_intrinsic_align_offset(load),
      .access = ACCESS_CAN_SPECULATE);

   nir_def_rewrite_uses(&load->def, data);

   return true;
}

static nir_def *
load_dynamic_buffer_start(nir_builder *b, uint32_t set,
                          const struct lower_descriptors_ctx *ctx)
{
   int dynamic_buffer_start_imm = 0;
   for (uint32_t s = 0; s < set; s++) {
      if (ctx->set_layouts[s] == NULL) {
         dynamic_buffer_start_imm = -1;
         break;
      }

      dynamic_buffer_start_imm += ctx->set_layouts[s]->vk.dynamic_descriptor_count;
   }

   if (dynamic_buffer_start_imm >= 0) {
      return nir_imm_int(b, dynamic_buffer_start_imm);
   } else {
      uint32_t root_offset =
         hk_root_descriptor_offset(set_dynamic_buffer_start) + set;

      return nir_u2u32(b, load_root(b, 1, 8, nir_imm_int(b, root_offset), 1));
   }
}

static nir_def *
load_descriptor(nir_builder *b, unsigned num_components, unsigned bit_size,
                uint32_t set, uint32_t binding, nir_def *index,
                unsigned offset_B, const struct lower_descriptors_ctx *ctx)
{
   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      /* Get the index in the root descriptor table dynamic_buffers array. */
      nir_def *dynamic_buffer_start = load_dynamic_buffer_start(b, set, ctx);

      index = nir_iadd(b, index,
                       nir_iadd_imm(b, dynamic_buffer_start,
                                    binding_layout->dynamic_buffer_index));

      nir_def *root_desc_offset = nir_iadd_imm(
         b, nir_amul_imm(b, index, sizeof(struct hk_buffer_address)),
         hk_root_descriptor_offset(dynamic_buffers));

      assert(num_components == 4 && bit_size == 32);
      nir_def *desc = load_root(b, 4, 32, root_desc_offset, 16);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
          ctx->sparse_buffer_residency && ctx->descriptor_generation == 9)
         return desc;

      /* We know a priori that the .w component (offset) is zero. */
      return nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
   }

   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
      nir_def *base_addr = nir_iadd_imm(b, nir_load_descriptor_set_agx(b, set),
                                        binding_layout->offset);

      assert(binding_layout->stride == 1);
      const uint32_t binding_size = binding_layout->array_size;

      /* Convert it to nir_address_format_64bit_bounded_global */
      assert(num_components == 4 && bit_size == 32);
      __auto_type _ao45 = nir_unpack_64_2x32_split_x(b, base_addr);
      __auto_type _ao46 = nir_unpack_64_2x32_split_y(b, base_addr);
      __auto_type _ao47 = nir_imm_int(b, binding_size);
      __auto_type _ao48 = nir_imm_int(b, 0);
      return nir_vec4(b, _ao45,
                      _ao46,
                      _ao47, _ao48);
   }

   default: {
      assert(binding_layout->stride > 0);
      nir_def *desc_ubo_offset =
         nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                      binding_layout->offset + offset_B);

      unsigned desc_align_mul = (1 << (ffs(binding_layout->stride) - 1));
      desc_align_mul = MIN2(desc_align_mul, 16);
      unsigned desc_align_offset = binding_layout->offset + offset_B;
      desc_align_offset %= desc_align_mul;

      nir_def *desc;
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      desc = nir_load_global_constant_offset(
         b, num_components, bit_size, set_addr, desc_ubo_offset,
         .align_mul = desc_align_mul, .align_offset = desc_align_offset,
         .access = ACCESS_CAN_SPECULATE);

      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         assert(num_components == 4 && bit_size == 32);
         if (!(binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
               ctx->sparse_buffer_residency &&
               ctx->descriptor_generation == 9)) {
            /* We know a priori that the .w component (offset) is zero. */
            desc = nir_vector_insert_imm(b, desc, nir_imm_int(b, 0), 3);
         }
      }
      return desc;
   }
   }
}

static bool
is_idx_intrin(nir_intrinsic_instr *intrin)
{
   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      intrin = nir_src_as_intrinsic(intrin->src[0]);
      if (intrin == NULL)
         return false;
   }

   return intrin->intrinsic == nir_intrinsic_vulkan_resource_index;
}

static nir_def *
load_descriptor_for_idx_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                               const struct lower_descriptors_ctx *ctx)
{
   nir_def *index = nir_imm_int(b, 0);

   while (intrin->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
      index = nir_iadd(b, index, intrin->src[1].ssa);
      intrin = nir_src_as_intrinsic(intrin->src[0]);
   }

   assert(intrin->intrinsic == nir_intrinsic_vulkan_resource_index);
   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   index = nir_iadd(b, index, intrin->src[0].ssa);

   /* A buffer descriptor is a vec4 (address, size, ...); an acceleration
    * structure is a bare 64-bit BVH address, and rq_initialize consumes it
    * as one.  Loading it as a vec4 would both read past the descriptor and
    * hand the ray-query lowering the wrong-shaped value. */
   if (nir_intrinsic_desc_type(intrin) ==
       nir_descriptor_type_acceleration_structure)
      return load_descriptor(b, 1, 64, set, binding, index, 0, ctx);

   return load_descriptor(b, 4, 32, set, binding, index, 0, ctx);
}

static bool
try_lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                                 const struct lower_descriptors_ctx *ctx)
{
   ASSERTED const nir_descriptor_type desc_type =
      nir_intrinsic_desc_type(intrin);
   b->cursor = nir_before_instr(&intrin->instr);

   nir_intrinsic_instr *idx_intrin = nir_src_as_intrinsic(intrin->src[0]);
   if (idx_intrin == NULL || !is_idx_intrin(idx_intrin)) {
      assert(desc_type == nir_descriptor_type_storage_buffer);
      return false;
   }

   nir_def *desc = load_descriptor_for_idx_intrin(b, idx_intrin, ctx);

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset)
{
   b->cursor = nir_instr_remove(&intrin->instr);
   assert((root_table_offset & 3) == 0 && "aligned");

   nir_def *val = load_root(b, intrin->def.num_components, intrin->def.bit_size,
                            nir_imm_int(b, root_table_offset), 4);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member)                          \
   _lower_sysval_to_root_table(b, intrin, hk_root_descriptor_offset(member))

static bool
lower_load_push_constant(nir_builder *b, nir_intrinsic_instr *load,
                         const struct lower_descriptors_ctx *ctx)
{
   const uint32_t push_region_offset = hk_root_descriptor_offset(push);
   const uint32_t base = nir_intrinsic_base(load);

   b->cursor = nir_before_instr(&load->instr);

   nir_def *offset =
      nir_iadd_imm(b, load->src[0].ssa, push_region_offset + base);

   nir_def *val = load_root(b, load->def.num_components, load->def.bit_size,
                            offset, load->def.bit_size / 8);

   nir_def_rewrite_uses(&load->def, val);

   return true;
}

static void
get_resource_deref_binding(nir_builder *b, nir_deref_instr *deref,
                           uint32_t *set, uint32_t *binding, nir_def **index)
{
   if (deref->deref_type == nir_deref_type_array) {
      *index = deref->arr.index.ssa;
      deref = nir_deref_instr_parent(deref);
   } else {
      *index = nir_imm_int(b, 0);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

static nir_def *
load_resource_deref_desc(nir_builder *b, unsigned num_components,
                         unsigned bit_size, nir_deref_instr *deref,
                         unsigned offset_B,
                         const struct lower_descriptors_ctx *ctx)
{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, deref, &set, &binding, &index);
   return load_descriptor(b, num_components, bit_size, set, binding, index,
                          offset_B, ctx);
}

static nir_def *
load_image_handle(nir_builder *b, const struct lower_descriptors_ctx *ctx,
                  nir_src src, unsigned offset_B)

{
   uint32_t set, binding;
   nir_def *index;
   get_resource_deref_binding(b, nir_src_as_deref(src), &set, &binding, &index);

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   if (ctx->clamp_desc_array_bounds)
      index =
         nir_umin(b, index, nir_imm_int(b, binding_layout->array_size - 1));

   assert(binding_layout->stride > 0);
   nir_def *desc_offs_B =
      nir_iadd_imm(b, nir_amul_imm(b, index, binding_layout->stride),
                   binding_layout->offset + offset_B);

   return nir_bindless_image_agx(b, desc_offs_B, .desc_set = set);
}

static bool
lower_image_intrin(nir_builder *b, nir_intrinsic_instr *intr,
                   const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);

   /* Reads and queries use the texture descriptor; writes and atomics PBE. */
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   unsigned offs;
   if (intr->intrinsic != nir_intrinsic_image_deref_load &&
       intr->intrinsic != nir_intrinsic_image_deref_sparse_load &&
       intr->intrinsic != nir_intrinsic_image_deref_size &&
       intr->intrinsic != nir_intrinsic_image_deref_samples) {

      offs = native.pbe;
   } else {
      offs = native.texture;
   }

   nir_rewrite_image_intrinsic(intr,
                               load_image_handle(b, ctx, intr->src[0], offs),
                               nir_image_intrinsic_type_bindless);

   return true;
}

static VkQueryPipelineStatisticFlagBits
translate_pipeline_stat_bit(enum pipe_statistics_query_index pipe)
{
   switch (pipe) {
   case PIPE_STAT_QUERY_IA_VERTICES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT;
   case PIPE_STAT_QUERY_IA_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_VS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_GS_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_C_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_C_PRIMITIVES:
      return VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT;
   case PIPE_STAT_QUERY_PS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_HS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT;
   case PIPE_STAT_QUERY_DS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_CS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
   case PIPE_STAT_QUERY_TS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT;
   case PIPE_STAT_QUERY_MS_INVOCATIONS:
      return VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT;
   default:
      UNREACHABLE("invalid statistic");
   }
}

struct lower_uvs_args {
   mesa_shader_stage sw_stage;
   unsigned nr_vbos;
   unsigned uniform_base;
};

static bool
lower_uvs_index(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_uvs_args *args = data;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_uvs_index_agx: {
      gl_varying_slot slot = nir_intrinsic_io_semantics(intrin).location;
      unsigned offset = hk_root_descriptor_offset(draw.uvs_index[slot]);
      b->cursor = nir_instr_remove(&intrin->instr);

      nir_def *val = load_root(b, 1, 8, nir_imm_int(b, offset), 1);
      nir_def_rewrite_uses(&intrin->def, nir_u2u16(b, val));
      return true;
   }

   case nir_intrinsic_load_shader_part_tests_zs_agx:
      return lower_sysval_to_root_table(b, intrin, draw.no_epilog_discard);

   case nir_intrinsic_load_api_sample_mask_agx:
      return lower_sysval_to_root_table(b, intrin, draw.api_sample_mask);

   case nir_intrinsic_load_alpha_to_coverage_agx:
      return lower_sysval_to_root_table(b, intrin, draw.alpha_to_coverage);

   case nir_intrinsic_load_sample_positions_agx:
      return lower_sysval_to_root_table(b, intrin, draw.ppp_multisamplectl);

   case nir_intrinsic_load_depth_never_agx:
      return lower_sysval_to_root_table(b, intrin, draw.force_never_in_shader);

   case nir_intrinsic_load_geometry_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.geometry_params);

   case nir_intrinsic_load_vs_outputs_poly:
      return lower_sysval_to_root_table(b, intrin, draw.vertex_outputs);

   case nir_intrinsic_load_tess_param_buffer_poly:
      return lower_sysval_to_root_table(b, intrin, draw.tess_params);

   case nir_intrinsic_load_vertex_param_buffer_poly:
      if (args->sw_stage == MESA_SHADER_VERTEX) {
         b->cursor = nir_instr_remove(&intrin->instr);

         unsigned base = args->uniform_base +
                         AGX_ABI_VUNI_VERTEX_PARAMS(args->nr_vbos);
         nir_def *val = nir_load_preamble(b, 1, 64, .base = base);
         nir_def_rewrite_uses(&intrin->def, val);

         return true;
      } else {
         return lower_sysval_to_root_table(b, intrin, draw.vertex_params);
      }

   case nir_intrinsic_load_rasterization_stream:
      return lower_sysval_to_root_table(b, intrin, draw.rasterization_stream);

   case nir_intrinsic_load_vbo_stride_agx:
      return lower_sysval_to_root_table(
         b, intrin, draw.attrib_strides[nir_src_as_uint(intrin->src[0])]);

   case nir_intrinsic_load_is_first_fan_agx: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_ieq_imm(b, val, 1));
      return true;
   }

   case nir_intrinsic_load_provoking_last: {
      unsigned offset = hk_root_descriptor_offset(draw.provoking);
      b->cursor = nir_instr_remove(&intrin->instr);
      nir_def *val = load_root(b, 1, 16, nir_imm_int(b, offset), 2);
      nir_def_rewrite_uses(&intrin->def, nir_b2b32(b, nir_ieq_imm(b, val, 2)));
      return true;
   }

   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_draw_id: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned base = args->uniform_base +
                      AGX_ABI_VUNI_FIRST_VERTEX(args->nr_vbos);
      unsigned size = 32;

      if (intrin->intrinsic == nir_intrinsic_load_base_instance) {
         base = args->uniform_base +
                AGX_ABI_VUNI_BASE_INSTANCE(args->nr_vbos);
      } else if (intrin->intrinsic == nir_intrinsic_load_draw_id) {
         base = args->uniform_base + AGX_ABI_VUNI_DRAW_ID(args->nr_vbos);
         size = 16;
      }

      nir_def *val = nir_load_preamble(b, 1, size, .base = base);
      nir_def_rewrite_uses(&intrin->def,
                           nir_u2uN(b, val, intrin->def.bit_size));
      return true;
   }

   case nir_intrinsic_load_stat_query_address_poly: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned off1 = hk_root_descriptor_offset(draw.pipeline_stats);
      unsigned off2 = hk_root_descriptor_offset(draw.pipeline_stats_flags);
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats) == 368,
                    "pipeline-statistics compiler oracle ABI");
      static_assert(hk_root_descriptor_offset(draw.pipeline_stats_flags) ==
                       376,
                    "pipeline-statistics compiler oracle ABI");

      nir_def *base = load_root(b, 1, 64, nir_imm_int(b, off1), 8);
      /* Keep the VkFlags field at its native 32-bit width. Besides preserving
       * every public statistic bit, G17P has an exact live-source U32 popcount
       * form for the compact report index. A U16 load instead leaves this
       * value live across both the popcount and presence test and requires an
       * unwitnessed cached-half popcount. */
      nir_def *flags = load_root(b, 1, 32, nir_imm_int(b, off2), 4);

      unsigned query = nir_intrinsic_base(intrin);
      VkQueryPipelineStatisticFlagBits bit = translate_pipeline_stat_bit(query);

      /* Prefix sum to find the compacted offset */
      nir_def *idx = nir_bit_count(b, nir_iand_imm(b, flags, bit - 1));
      nir_def *addr = nir_iadd(
         b, base, nir_amul_imm(b, nir_u2u64(b, idx), sizeof(uint64_t)));

      /* The above returns garbage if the query isn't actually enabled, handle
       * that case.
       *
       * TODO: Optimize case where we *know* the query is present?
       */
      nir_def *present = nir_ine_imm(b, nir_iand_imm(b, flags, bit), 0);

      /* Sometimes we insert a GS internally, it should not contribute to GS
       * statistics. This is not strictly needed for Vulkan but vkd3d-proton
       * tests it and we should avoid the surprising behaviour.
       */
      if (query == PIPE_STAT_QUERY_GS_INVOCATIONS ||
          query == PIPE_STAT_QUERY_GS_PRIMITIVES) {

         unsigned api_gs_offset = hk_root_descriptor_offset(draw.api_gs);
         nir_def *api_gs =
            load_root(b, 1, 16, nir_imm_int(b, api_gs_offset), 4);

         present = nir_iand(b, present, nir_ine_imm(b, api_gs, 0));
      }

      addr = nir_bcsel(b, present, addr,
                       nir_imm_int64(b, AGX_SCRATCH_PAGE_ADDRESS));

      nir_def_rewrite_uses(&intrin->def, addr);
      return true;
   }

   default:
      return false;
   }
}

bool
hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage, unsigned nr_vbos,
                   unsigned uniform_base)
{
   struct lower_uvs_args args = {
      .sw_stage = sw_stage,
      .nr_vbos = nr_vbos,
      .uniform_base = uniform_base,
   };
   return nir_shader_intrinsics_pass(s, lower_uvs_index,
                                     nir_metadata_control_flow, &args);
}

static bool
try_lower_intrin(nir_builder *b, nir_intrinsic_instr *intrin,
                 const struct lower_descriptors_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_constant:
      return lower_load_constant(b, intrin, ctx);

   case nir_intrinsic_load_vulkan_descriptor:
      return try_lower_load_vulkan_descriptor(b, intrin, ctx);

   case nir_intrinsic_load_workgroup_size:
      UNREACHABLE("Should have been lowered by nir_lower_cs_intrinsics()");

   case nir_intrinsic_load_base_workgroup_id:
      return lower_sysval_to_root_table(b, intrin, cs.base_group);

   case nir_intrinsic_load_push_constant:
      return lower_load_push_constant(b, intrin, ctx);

   case nir_intrinsic_load_view_index:
      return lower_sysval_to_root_table(b, intrin, draw.view_index);

   case nir_intrinsic_load_printf_buffer_address:
      return lower_sysval_to_root_table(b, intrin, printf_buffer_address);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_store_block_agx:
      return lower_image_intrin(b, intrin, ctx);

   case nir_intrinsic_load_image_descriptor_word_agx: {
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_storage_image_descriptor_layout native =
         hk_storage_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_texture_descriptor_word_agx: {
      /* First word of the (plane 0) texture descriptor of a sampled image. */
      b->cursor = nir_instr_remove(&intrin->instr);
      const struct hk_sampled_image_descriptor_layout native =
         hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
      nir_def *word = load_resource_deref_desc(
         b, 1, 32, nir_src_as_deref(intrin->src[0]), native.texture, ctx);
      nir_def_rewrite_uses(&intrin->def, word);
      return true;
   }

   case nir_intrinsic_load_num_workgroups: {
      b->cursor = nir_instr_remove(&intrin->instr);

      unsigned offset = hk_root_descriptor_offset(cs.group_count_addr);
      nir_def *ptr = load_root(b, 1, 64, nir_imm_int(b, offset), 4);
      nir_def *val = load_speculatable(b, 3, 32, ptr, 4);

      nir_def_rewrite_uses(&intrin->def, val);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex,
          const struct lower_descriptors_ctx *ctx)
{
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture) {
      assert(!sampler);
      return false;
   }

   nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
   const uint32_t plane =
      plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(ctx->descriptor_generation);
   assert(native.stride);
   const uint64_t plane_offset_B = plane * native.stride;

   /* LOD bias is passed in the descriptor set, rather than embedded into
    * the sampler descriptor. There's no spot in the hardware descriptor,
    * plus this saves on precious sampler heap spots.
    */
   if (tex->op == nir_texop_lod_bias) {
      /* G17P carries API LOD bias in its native sampler word. Avoid a
       * redundant software load, including for dynamically indexed sets. */
      if (ctx->descriptor_generation == 9) {
         nir_def_replace(&tex->def, nir_imm_float16(b, 0.0));
         return true;
      }
      unsigned offs = native.lod_bias;

      nir_def *bias = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, bias);
      return true;
   }

   if (tex->op == nir_texop_image_min_lod_agx) {
      assert(tex->dest_type == nir_type_float16 ||
             tex->dest_type == nir_type_uint16);

      unsigned offs = tex->dest_type == nir_type_float16
                         ? native.min_lod
                         : native.min_lod_uint;

      nir_def *min = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, min);
      return true;
   }

   if (tex->op == nir_texop_has_custom_border_color_agx) {
      unsigned offs = native.clamp_0_sampler_index;

      nir_def *res = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_def_replace(&tex->def, nir_ige_imm(b, res, 0));
      return true;
   }

   if (tex->op == nir_texop_custom_border_color_agx) {
      unsigned offs = native.border;

      nir_def *border = load_resource_deref_desc(
         b, 4, 32, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);

      nir_alu_type T = nir_alu_type_get_base_type(tex->dest_type);
      nir_def *kind = NULL;
      if (ctx->descriptor_generation == 9 && T == nir_type_float) {
         /* An integer border (INT_OPAQUE_*, INT_CUSTOM) sampled as float
          * names the texel value, so it is converted rather than
          * reinterpreted; on a scaled view that is before the scale
          * division below. */
         nir_def *clamp_0 = load_resource_deref_desc(
            b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
            plane_offset_B + native.clamp_0_sampler_index, ctx);
         nir_def *is_int = nir_ine_imm(
            b, nir_iand_imm(b, clamp_0, HK_BORDER_IS_INT_BIT), 0);
         nir_def *as_int = nir_u2f32(b, border);

         /* Only a scaled view has a nonzero scaled_conversion kind. Without
          * sampleable scaled formats it is zero in every valid descriptor. */
         if (ctx->scaled_sampling) {
            /* Look up the image independently: separate samplers have no
             * format. */
            kind = load_resource_deref_desc(
               b, 1, 16, nir_src_as_deref(nir_src_for_ssa(texture)),
               plane_offset_B + native.texture + 32 +
                  offsetof(struct hk_sampled_image_descriptor_sw, scaled_conversion), ctx);
            __auto_type _ao32 = nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 1);
            __auto_type _ao33 = nir_i2f32(b, border);
            as_int = nir_bcsel(b, _ao32,
                               _ao33, as_int);
         }
         border = nir_bcsel(b, is_int, as_int, border);
      }
      if (kind && !(tex->backend_flags & AGX_TEXTURE_FLAG_BORDER_UNFILTERED)) {
         /* Scaled samples rescale the zero/one border probes as well as
          * interior texels. Divide only their interpolation coefficient. */
         nir_def *normalized = nir_ieq_imm(b, nir_iand_imm(b, kind, 3), 3);
         __auto_type _ao36 = nir_ine_imm(b, nir_iand_imm(b, kind, 4), 0);
         __auto_type _ao37 = nir_imm_float(b, 1.0 / 65535.0);
         __auto_type _ao38 = nir_imm_float(b, 1.0 / 255.0);
         nir_def *reciprocal = nir_bcsel(b,
            _ao36,
            _ao37, _ao38);
         __auto_type _ao34 = nir_ine_imm(b, nir_iand_imm(b, kind, 128), 0);
         __auto_type _ao35 = nir_imm_float(b, 1.0 / 1023.0);
         reciprocal = nir_bcsel(b, _ao34,
                                  _ao35, reciprocal);
         nir_def *channels[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *scaled = nir_iand(b, normalized,
               nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(3 + c)), 0));
            __auto_type _ao39 = nir_ine_imm(b, nir_iand_imm(b, kind, BITFIELD_BIT(8 + c)), 0);
            __auto_type _ao40 = nir_imm_float(b, 1.0 / 3.0);
            __auto_type _ao52 = nir_bcsel(b, _ao39,
                                _ao40, reciprocal);
            __auto_type _ao53 = nir_imm_float(b, 1);
            __auto_type _ao54 = nir_channel(b, border, c);
            __auto_type _ao55 = nir_bcsel(b, scaled,
                  _ao52,
                  _ao53);
            channels[c] = nir_fmul(b, _ao54,
               _ao55);
         }
         border = nir_vec(b, channels, 4);
      }
      border = nir_convert_to_bit_size(b, border, T, tex->def.bit_size);

      nir_def_replace(&tex->def, border);
      return true;
   }

   {
      unsigned offset_B = plane_offset_B + native.texture;

      nir_def *handle =
         load_image_handle(b, ctx, nir_src_for_ssa(texture), offset_B);

      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
   }

   if (sampler != NULL) {
      unsigned offs = native.sampler_index;
      bool clamp_to_0 = tex->backend_flags & AGX_TEXTURE_FLAG_CLAMP_TO_0;

      if (clamp_to_0) {
         offs = native.clamp_0_sampler_index;
      }

      nir_def *index = load_resource_deref_desc(
         b, 1, 16, nir_src_as_deref(nir_src_for_ssa(sampler)),
         plane_offset_B + offs, ctx);
      if (clamp_to_0)
         index = nir_iand_imm(b, index, HK_BORDER_IS_INT_BIT - 1);

      if (!clamp_to_0) {
         uint32_t set, binding;
         nir_def *idx;
         get_resource_deref_binding(b,
                                    nir_src_as_deref(nir_src_for_ssa(sampler)),
                                    &set, &binding, &idx);

         const struct hk_descriptor_set_binding_layout *binding_layout =
            get_binding_layout(set, binding, ctx);

         if (ctx->clamp_desc_array_bounds)
            idx =
               nir_umin(b, idx, nir_imm_int(b, binding_layout->array_size - 1));

         assert(binding_layout->stride > 0);
         nir_def *desc_offs_B = nir_iadd_imm(
            b, nir_amul_imm(b, idx, binding_layout->stride),
            binding_layout->offset + plane_offset_B + native.sampler);

         index =
            nir_bindless_sampler_agx(b, desc_offs_B, index, .desc_set = set);
      }

      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, index);
   }

   return true;
}

static bool
try_lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return try_lower_intrin(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static bool
lower_ssbo_resource_index(nir_builder *b, nir_intrinsic_instr *intrin,
                          const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   uint32_t set = nir_intrinsic_desc_set(intrin);
   uint32_t binding = nir_intrinsic_binding(intrin);
   nir_def *index = intrin->src[0].ssa;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      get_binding_layout(set, binding, ctx);

   nir_def *binding_addr;
   uint8_t binding_stride;
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      nir_def *set_addr = nir_load_descriptor_set_agx(b, set);
      binding_addr = nir_iadd_imm(b, set_addr, binding_layout->offset);
      binding_stride = binding_layout->stride;
      break;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      const uint32_t root_desc_addr_offset =
         hk_root_descriptor_offset(root_desc_addr);

      nir_def *root_desc_addr =
         load_root(b, 1, 64, nir_imm_int(b, root_desc_addr_offset), 8);

      nir_def *dynamic_buffer_start =
         nir_iadd_imm(b, load_dynamic_buffer_start(b, set, ctx),
                      binding_layout->dynamic_buffer_index);

      nir_def *dynamic_binding_offset =
         nir_iadd_imm(b,
                      nir_amul_imm(b, dynamic_buffer_start,
                                   sizeof(struct hk_buffer_address)),
                      hk_root_descriptor_offset(dynamic_buffers));

      binding_addr =
         nir_iadd(b, root_desc_addr, nir_u2u64(b, dynamic_binding_offset));
      binding_stride = sizeof(struct hk_buffer_address);
      break;
   }

   default:
      UNREACHABLE("Not an SSBO descriptor");
   }

   /* Tuck the stride in the top 8 bits of the binding address */
   binding_addr = nir_ior_imm(b, binding_addr, (uint64_t)binding_stride << 56);

   const uint32_t binding_size = binding_layout->array_size * binding_stride;
   nir_def *offset_in_binding = nir_amul_imm(b, index, binding_stride);

   __auto_type _ao49 = nir_unpack_64_2x32_split_x(b, binding_addr);
   __auto_type _ao50 = nir_unpack_64_2x32_split_y(b, binding_addr);
   __auto_type _ao51 = nir_imm_int(b, binding_size);
   nir_def *addr = nir_vec4(b, _ao49,
                            _ao50,
                            _ao51, offset_in_binding);

   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_ssbo_resource_reindex(nir_builder *b, nir_intrinsic_instr *intrin,
                            const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   nir_def *addr_high32 = nir_channel(b, addr, 1);
   nir_def *stride = nir_ushr_imm(b, addr_high32, 24);
   nir_def *offset = nir_imul(b, index, stride);

   addr = nir_build_addr_iadd(b, addr, ctx->ssbo_addr_format, nir_var_mem_ssbo,
                              offset);
   nir_def_rewrite_uses(&intrin->def, addr);

   return true;
}

static bool
lower_load_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intrin,
                           const struct lower_descriptors_ctx *ctx)
{
   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   if (desc_type != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *addr = intrin->src[0].ssa;

   nir_def *desc;
   switch (ctx->ssbo_addr_format) {
   case nir_address_format_64bit_global_32bit_offset: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_offset(b, 4, 32, base, offset,
                                             .align_mul = 16, .align_offset = 0,
                                             .access = ACCESS_CAN_SPECULATE);
      break;
   }

   case nir_address_format_64bit_bounded_global: {
      nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
      nir_def *size = nir_channel(b, addr, 2);
      nir_def *offset = nir_channel(b, addr, 3);
      /* Mask off the binding stride */
      base = nir_iand_imm(b, base, BITFIELD64_MASK(56));
      desc = nir_load_global_constant_bounded(
         b, 4, 32, base, offset, size, .align_mul = 16, .align_offset = 0,
         .access = ACCESS_CAN_SPECULATE);
      break;
   }

   default:
      UNREACHABLE("Unknown address mode");
   }

   nir_def_rewrite_uses(&intrin->def, desc);

   return true;
}

static bool
lower_ssbo_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      return lower_ssbo_resource_index(b, intr, ctx);
   case nir_intrinsic_vulkan_resource_reindex:
      return lower_ssbo_resource_reindex(b, intr, ctx);
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_load_ssbo_descriptor(b, intr, ctx);
   default:
      return false;
   }
}

static bool
is_buffer_deref_access(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_load_deref_block_intel:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_store_deref_block_intel:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_deref_buffer_array_length:
      return true;
   default:
      return false;
   }
}

static bool
is_buffer_deref_atomic(nir_intrinsic_op op)
{
   return op == nir_intrinsic_deref_atomic ||
          op == nir_intrinsic_deref_atomic_swap;
}

static bool
lower_sparse_buffer_deref(nir_builder *b, nir_intrinsic_instr *intr,
                          void *_data)
{
   const struct lower_descriptors_ctx *ctx = _data;
   if (!is_buffer_deref_access(intr->intrinsic))
      return false;

   nir_deref_instr *leaf = nir_src_as_deref(intr->src[0]);
   if (!leaf || !(leaf->modes & nir_var_mem_ssbo))
      return false;

   nir_deref_path path;
   nir_deref_path_init(&path, leaf, NULL);
   nir_deref_instr *root = path.path[0];
   if (root->deref_type != nir_deref_type_cast ||
       root->parent.ssa->num_components != 4 ||
       root->parent.ssa->bit_size != 32) {
      nir_deref_path_finish(&path);
      return false;
   }

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *addr = root->parent.ssa;
   nir_def *base = nir_pack_64_2x32(b, nir_trim_vector(b, addr, 2));
   nir_def *resident = NULL;

   if (intr->intrinsic == nir_intrinsic_load_deref ||
       intr->intrinsic == nir_intrinsic_load_deref_block_intel ||
       is_buffer_deref_atomic(intr->intrinsic)) {
      static_assert(AIL_PAGESIZE == (1u << 14), "update shader lookup");

      nir_def *map_page = nir_channel(b, addr, 3);
      nir_def *has_map = nir_ine_imm(b, map_page, 0);
      nir_def *map_base =
         nir_ishl_imm(b, nir_u2u64(b, map_page), 14);
      nir_def *safe_map_base = nir_bcsel(
         b, has_map, map_base, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *resource_base = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, safe_map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               resource_base)),
         .align_mul = alignof(uint64_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *page_count = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, safe_map_base,
                      offsetof(struct hk_sparse_buffer_map_header,
                               page_count)),
         .align_mul = alignof(uint32_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      nir_def *byte_offset =
         nir_build_deref_offset(b, leaf, glsl_get_natural_size_align_bytes);
      nir_def *rw_base = nir_iand_imm(b, base, ~ctx->sparse_ro_offset);
      nir_def *access_addr =
         nir_iadd(b, rw_base, nir_u2u64(b, byte_offset));
      nir_def *resource_offset = nir_isub(b, access_addr, resource_base);
      nir_def *page = nir_ushr_imm(b, resource_offset, 14);
      nir_def *page_in_range = nir_ult(b, page, nir_u2u64(b, page_count));
      nir_def *valid_map = nir_iand(b, has_map, page_in_range);
      nir_def *word = nir_ushr_imm(b, page, 5);
      nir_def *map_addr = nir_iadd_imm(
         b, nir_iadd(b, map_base,
                     nir_imul_imm(b, word, sizeof(uint32_t))),
         sizeof(struct hk_sparse_buffer_map_header));
      nir_def *safe_map_addr = nir_bcsel(
         b, valid_map, map_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
      nir_def *resident_word = nir_load_global_constant(
         b, 1, 32, safe_map_addr, .align_mul = sizeof(uint32_t),
         .access = ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE);
      /* A variable MASK, not `(word >> (page & 31)) & 1`: that shape folds
       * into a one-bit ubitfield_extract whose offset never gets AGX's shift
       * mask back, so a buffer past the first bitmap word (512 KB) reads its
       * residency from the raw page number.  See the same note in
       * agx_nir_lower_texture.c's lower_sparse_buffer_texture(). */
      __auto_type _ao28 = nir_imm_int(b, 1);
      __auto_type _ao29 = nir_iand_imm(b, nir_u2u32(b, page), 31);
      nir_def *resident_bit = nir_iand(
         b, resident_word,
         nir_ishl(b, _ao28,
                  _ao29));
      __auto_type _ao30 = nir_inot(b, has_map);
      __auto_type _ao31 = nir_iand(b, page_in_range, nir_ine_imm(b, resident_bit, 0));
      resident = nir_ior(
         b, _ao30,
         _ao31);

      if (!is_buffer_deref_atomic(intr->intrinsic)) {
         nir_def *zero_base = nir_ior_imm(b, base, ctx->sparse_ro_offset);
         base = nir_bcsel(b, resident, base, zero_base);
      }
   }

   __auto_type _ao41 = nir_unpack_64_2x32_split_x(b, base);
   __auto_type _ao42 = nir_unpack_64_2x32_split_y(b, base);
   __auto_type _ao43 = nir_channel(b, addr, 2);
   __auto_type _ao44 = nir_imm_int(b, 0);
   nir_def *lowered_addr =
      nir_vec4(b, _ao41,
               _ao42, _ao43,
               _ao44);
   nir_deref_instr *lowered = nir_build_deref_cast_with_alignment(
      b, lowered_addr, root->modes, root->type, root->cast.ptr_stride,
      root->cast.align_mul, root->cast.align_offset);

   for (unsigned i = 1; path.path[i] != NULL; ++i)
      lowered = nir_build_deref_follower(b, lowered, path.path[i]);

   nir_src_rewrite(&intr->src[0], &lowered->def);
   nir_deref_path_finish(&path);

   if (is_buffer_deref_atomic(intr->intrinsic)) {
      assert(resident != NULL);
      const bool return_value = !nir_def_is_unused(&intr->def);
      nir_def old_result;

      if (return_value) {
         old_result = intr->def;
         list_replace(&intr->def.uses, &old_result.uses);
         nir_def_init(&intr->instr, &intr->def, old_result.num_components,
                      old_result.bit_size);
      }

      nir_if *nif = nir_push_if(b, resident);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);

      if (return_value) {
         nir_push_else(b, nif);
         nir_def *zero =
            nir_imm_zero(b, old_result.num_components, old_result.bit_size);
         nir_pop_if(b, nif);
         nir_def *result = nir_if_phi(b, &intr->def, zero);
         result->divergent = old_result.divergent;
         nir_def_rewrite_uses(&old_result, result);
      } else {
         nir_pop_if(b, nif);
      }
   }

   return true;
}

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_buffer_residency,
                         uint64_t sparse_ro_offset, bool scaled_sampling)
{
   struct lower_descriptors_ctx ctx = {
      .stage = nir->info.stage,
      .scaled_sampling = scaled_sampling,
      .sparse_buffer_residency = sparse_buffer_residency,
      .sparse_ro_offset = sparse_ro_offset,
      .clamp_desc_array_bounds =
         rs->storage_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||

         rs->uniform_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||

         rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,

      .ssbo_addr_format = hk_buffer_addr_format(
         rs->storage_buffers, rs->null_storage_buffer_descriptor),
      .ubo_addr_format = hk_ubo_addr_format(rs->uniform_buffers),
   };

   assert(set_layout_count <= HK_MAX_SETS);
   for (uint32_t s = 0; s < set_layout_count; s++) {
      if (set_layouts[s] != NULL) {
         ctx.set_layouts[s] = vk_to_hk_descriptor_set_layout(set_layouts[s]);
         const unsigned generation =
            ctx.set_layouts[s]->descriptor_generation;
         assert(!ctx.descriptor_generation ||
                ctx.descriptor_generation == generation);
         ctx.descriptor_generation = generation;
      }
   }

   /* First lower everything but complex SSBOs, then lower complex SSBOs.
    *
    * TODO: See if we can unify this, not sure if the fast path matters on
    * Apple. This is inherited from NVK.
    */
   bool pass_lower_descriptors = nir_shader_instructions_pass(
      nir, try_lower_descriptors_instr, nir_metadata_control_flow, &ctx);

   bool pass_lower_ssbo = nir_shader_intrinsics_pass(
      nir, lower_ssbo_descriptor, nir_metadata_control_flow, &ctx);

   bool pass_sparse_buffers = false;
   if (ctx.sparse_buffer_residency && ctx.descriptor_generation == 9) {
      pass_sparse_buffers = nir_shader_intrinsics_pass(
         nir, lower_sparse_buffer_deref, nir_metadata_control_flow, &ctx);
   }

   return pass_lower_descriptors || pass_lower_ssbo || pass_sparse_buffers;
}
